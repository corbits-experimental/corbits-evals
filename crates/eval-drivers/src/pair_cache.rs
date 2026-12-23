//! Atomic OS-locked `(golden, candidate)` judge pair cache with fail-closed
//! `RateLimited`/`InfraError` rejection.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use eval_core::grade::TrialStatus;
use eval_core::keys::{ContentHash, sha256_parts};
use eval_core::protocol::PortError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::store::{acquire_advisory_lock, atomic_write_file, read_file_bounded};

/// Errors produced when accessing or mutating [`PairCache`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PairCacheError {
    #[error("pair cache error: {0}")]
    Cache(String),
    #[error("storage error: {0}")]
    Port(#[from] PortError),
}

/// Cached `(golden, candidate)` judge verdict (only completed outcomes are persisted).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairJudgeEntry {
    pub matched: bool,
    pub confidence: f64,
    pub reasoning: String,
    pub model: String,
    pub status: TrialStatus,
}

/// Atomic OS-lock-guarded on-disk cache mapping `sha256(model, golden, candidate)` -> [`PairJudgeEntry`].
#[derive(Debug, Clone)]
pub struct PairCache {
    path: PathBuf,
    lock_path: PathBuf,
}

const PAIR_CACHE_DOMAIN: &[u8] = b"corbits.eval.pair_cache.v1";
const MAX_PAIR_CACHE_BYTES: u64 = 64 * 1024 * 1024;

impl PairCache {
    /// Opens (or prepares) an atomic locked pair cache file on disk.
    #[must_use]
    pub fn open(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let mut lock_os = path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        Self { path, lock_path }
    }

    /// Computes the collision-free length-prefixed SHA-256 key for `(model, golden, candidate)`.
    #[must_use]
    pub fn pair_key(model: &str, golden: &str, candidate: &str) -> ContentHash {
        sha256_parts(&[
            PAIR_CACHE_DOMAIN,
            model.as_bytes(),
            golden.as_bytes(),
            candidate.as_bytes(),
        ])
    }

    /// Looks up a cached completed pair entry.
    ///
    /// # Errors
    /// Returns [`PairCacheError`] if the cache file is corrupt or unreadable.
    pub fn get(
        &self,
        model: &str,
        golden: &str,
        candidate: &str,
    ) -> Result<Option<PairJudgeEntry>, PairCacheError> {
        if !self.path.exists() {
            return Ok(None);
        }
        let map = load_cache_map(&self.path)?;
        let key = Self::pair_key(model, golden, candidate);
        Ok(map.get(key.as_str()).cloned())
    }

    /// Async wrapper running [`Self::get`] inside `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    /// Returns [`PairCacheError`] if reading, parsing, or task joining fails.
    pub async fn get_async(
        &self,
        model: String,
        golden: String,
        candidate: String,
    ) -> Result<Option<PairJudgeEntry>, PairCacheError> {
        let cache = self.clone();
        tokio::task::spawn_blocking(move || cache.get(&model, &golden, &candidate))
            .await
            .map_err(|err| PairCacheError::Cache(format!("pair cache task join error: {err}")))?
    }

    /// Atomically inserts a completed [`PairJudgeEntry`] under an OS kernel advisory lock.
    ///
    /// Fail-closed invariant: refuses to cache `RateLimited`, `Timeout`, or `InfraError`
    /// entries so transient failures are never memorized as false negatives.
    ///
    /// # Errors
    /// Returns [`PairCacheError::Cache`] if `entry.status` is not [`TrialStatus::Completed`]
    /// or lock/write fails.
    pub fn put(
        &self,
        model: &str,
        golden: &str,
        candidate: &str,
        entry: PairJudgeEntry,
    ) -> Result<ContentHash, PairCacheError> {
        if !entry.status.is_completed() {
            return Err(PairCacheError::Cache(format!(
                "fail-closed pair cache refuses non-completed status {:?}",
                entry.status
            )));
        }
        let _lock = acquire_advisory_lock(&self.lock_path)?;
        let mut map = if self.path.exists() {
            load_cache_map(&self.path)?
        } else {
            BTreeMap::new()
        };
        let key = Self::pair_key(model, golden, candidate);
        map.insert(key.as_str().to_owned(), entry);
        let bytes = serde_json::to_vec_pretty(&map)
            .map_err(|err| PairCacheError::Cache(err.to_string()))?;
        atomic_write_file(&self.path, &bytes)?;
        Ok(key)
    }

    /// Async wrapper running [`Self::put`] inside `tokio::task::spawn_blocking` so OS file
    /// locks never block Tokio worker threads.
    ///
    /// # Errors
    /// Returns [`PairCacheError`] if `entry.status` is non-completed or lock/write fails.
    pub async fn put_async(
        &self,
        model: String,
        golden: String,
        candidate: String,
        entry: PairJudgeEntry,
    ) -> Result<ContentHash, PairCacheError> {
        let cache = self.clone();
        tokio::task::spawn_blocking(move || cache.put(&model, &golden, &candidate, entry))
            .await
            .map_err(|err| PairCacheError::Cache(format!("pair cache task join error: {err}")))?
    }
}

fn load_cache_map(path: &Path) -> Result<BTreeMap<String, PairJudgeEntry>, PairCacheError> {
    let bytes = read_file_bounded(path, MAX_PAIR_CACHE_BYTES)?;
    serde_json::from_slice(&bytes)
        .map_err(|err| PairCacheError::Cache(format!("corrupt pair cache: {err}")))
}
