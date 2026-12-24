//! Layer-3 pluggable filesystem `FsLogStore` and `FsBlobStore`.
//!
//! Stores append-only JSONL runs and content-addressed immutable blobs using
//! atomic `.tmp` + rename writes and strict bounded reads with zero external
//! databases required.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use eval_core::keys::{ContentHash, RunId, StepSeq, sha256_bytes};
use eval_core::protocol::{BlobStore, LogEntry, LogStore, PortError};

/// Filesystem-backed append-only JSONL [`LogStore`] with atomic `.tmp` + rename writes
/// and OS kernel advisory file locking.
#[derive(Debug, Clone)]
pub struct FsLogStore {
    root: PathBuf,
    max_log_bytes: u64,
    max_entries: usize,
    read_only: bool,
}

/// Filesystem-backed content-addressed [`BlobStore`] with atomic writes and SHA-256 verification.
#[derive(Debug, Clone)]
pub struct FsBlobStore {
    root: PathBuf,
    max_blob_bytes: u64,
}

/// Default maximum JSONL log size read into memory (64 MiB).
pub const DEFAULT_MAX_LOG_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum number of log entries read per run.
pub const DEFAULT_MAX_LOG_ENTRIES: usize = 100_000;

/// Default maximum blob size accepted for read/write (64 MiB).
pub const DEFAULT_MAX_BLOB_BYTES: u64 = 64 * 1024 * 1024;

static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

impl FsLogStore {
    /// Opens or initializes a filesystem log store under `root` (`<root>/runs/*.jsonl`).
    ///
    /// # Errors
    /// Returns [`PortError::Backend`] if the directory cannot be created.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, PortError> {
        let root = root.into();
        let runs_dir = root.join("runs");
        fs::create_dir_all(&runs_dir).map_err(|err| {
            PortError::Backend(format!(
                "failed to create runs dir {}: {err}",
                runs_dir.display()
            ))
        })?;
        Ok(Self {
            root,
            max_log_bytes: DEFAULT_MAX_LOG_BYTES,
            max_entries: DEFAULT_MAX_LOG_ENTRIES,
            read_only: false,
        })
    }

    /// Opens an existing filesystem log store in strictly read-only mode.
    ///
    /// Never calls `create_dir_all` or creates files anywhere on disk.
    ///
    /// # Errors
    /// Returns [`PortError::NotFound`] if `root` does not exist or is not a directory.
    pub fn open_existing(root: impl Into<PathBuf>) -> Result<Self, PortError> {
        let root = root.into();
        if !root.is_dir() {
            return Err(PortError::NotFound(format!(
                "store root does not exist: {}",
                root.display()
            )));
        }
        Ok(Self {
            root,
            max_log_bytes: DEFAULT_MAX_LOG_BYTES,
            max_entries: DEFAULT_MAX_LOG_ENTRIES,
            read_only: true,
        })
    }

    /// Overrides read bounds for testing or constrained environments.
    #[must_use]
    pub const fn with_bounds(mut self, max_log_bytes: u64, max_entries: usize) -> Self {
        self.max_log_bytes = max_log_bytes;
        self.max_entries = max_entries;
        self
    }

    /// Returns the store root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the canonical JSONL path for a validated run identifier.
    ///
    /// # Errors
    /// Returns [`PortError::InvalidData`] if the run ID contains path-traversal segments.
    pub fn run_path(&self, run_id: &RunId) -> Result<PathBuf, PortError> {
        validate_safe_run_id(run_id)?;
        Ok(self.root.join("runs").join(format!("{run_id}.jsonl")))
    }

    fn lock_path(&self, run_id: &RunId) -> Result<PathBuf, PortError> {
        validate_safe_run_id(run_id)?;
        Ok(self.root.join("runs").join(format!(".{run_id}.lock")))
    }

    /// Appends a single entry off the async executor thread pool under an OS kernel advisory lock.
    ///
    /// # Errors
    /// Returns [`PortError`] on read-only store, sequence conflict, or I/O failure.
    pub async fn append_async(&self, run_id: RunId, entry: LogEntry) -> Result<(), PortError> {
        let mut store = self.clone();
        tokio::task::spawn_blocking(move || store.append(&run_id, entry))
            .await
            .map_err(|err| PortError::Backend(format!("append task join error: {err}")))?
    }

    /// Atomically writes a complete ordered run log (used for forked or imported runs).
    ///
    /// # Errors
    /// Returns [`PortError`] if read-only, sequence numbers are non-contiguous, or disk write fails.
    pub fn write_run_atomic(
        &mut self,
        run_id: &RunId,
        entries: &[LogEntry],
    ) -> Result<(), PortError> {
        if self.read_only {
            return Err(PortError::Backend(
                "cannot write to read-only FsLogStore".to_owned(),
            ));
        }
        let lock_path = self.lock_path(run_id)?;
        let _lock = acquire_advisory_lock(&lock_path)?;
        self.write_run_unlocked(run_id, entries)
    }

    fn write_run_unlocked(&self, run_id: &RunId, entries: &[LogEntry]) -> Result<(), PortError> {
        let path = self.run_path(run_id)?;
        if entries.len() > self.max_entries {
            return Err(PortError::InvalidData(format!(
                "run {run_id} exceeds max entries ({})",
                self.max_entries
            )));
        }
        let mut buf = Vec::new();
        for (idx, entry) in entries.iter().enumerate() {
            let expected = u64::try_from(idx)
                .map_err(|_| PortError::InvalidData("entry index overflow".to_owned()))?;
            if entry.seq.value() != expected {
                return Err(PortError::Conflict(format!(
                    "expected seq {expected}, got {}",
                    entry.seq
                )));
            }
            let line = serde_json::to_string(entry)
                .map_err(|err| PortError::InvalidData(format!("serialize entry failed: {err}")))?;
            buf.extend_from_slice(line.as_bytes());
            buf.push(b'\n');
        }
        if u64::try_from(buf.len()).unwrap_or(u64::MAX) > self.max_log_bytes {
            return Err(PortError::InvalidData(format!(
                "run {run_id} exceeds max log bytes ({})",
                self.max_log_bytes
            )));
        }
        atomic_write_file(&path, &buf)
    }
}

impl LogStore for FsLogStore {
    fn append(&mut self, run_id: &RunId, entry: LogEntry) -> Result<(), PortError> {
        if self.read_only {
            return Err(PortError::Backend(
                "cannot append to read-only FsLogStore".to_owned(),
            ));
        }
        let lock_path = self.lock_path(run_id)?;
        let _lock = acquire_advisory_lock(&lock_path)?;
        let path = self.run_path(run_id)?;
        let mut entries = if path.exists() {
            read_jsonl_bounded(&path, self.max_log_bytes, self.max_entries)?
        } else {
            Vec::new()
        };

        let expected = u64::try_from(entries.len())
            .map_err(|_| PortError::Conflict("run log length overflow".to_owned()))?;
        if entry.seq.value() != expected {
            return Err(PortError::Conflict(format!(
                "expected seq {expected}, got {}",
                entry.seq
            )));
        }
        entries.push(entry);
        self.write_run_unlocked(run_id, &entries)
    }

    fn read_log(&self, run_id: &RunId) -> Result<Vec<LogEntry>, PortError> {
        let path = self.run_path(run_id)?;
        if !path.exists() {
            return Err(PortError::NotFound(format!("run {run_id}")));
        }
        read_jsonl_bounded(&path, self.max_log_bytes, self.max_entries)
    }

    fn read_prefix(
        &self,
        run_id: &RunId,
        through_seq: StepSeq,
    ) -> Result<Vec<LogEntry>, PortError> {
        let entries = self.read_log(run_id)?;
        let end_exclusive = usize::try_from(through_seq.value())
            .ok()
            .and_then(|idx| idx.checked_add(1))
            .ok_or_else(|| PortError::InvalidData("step sequence overflow".to_owned()))?;
        let slice = entries.get(..end_exclusive).ok_or_else(|| {
            PortError::NotFound(format!(
                "run {run_id} has only {} entries, cannot read through step {through_seq}",
                entries.len()
            ))
        })?;
        Ok(slice.to_vec())
    }

    fn list_runs(&self) -> Result<Vec<RunId>, PortError> {
        let runs_dir = self.root.join("runs");
        if self.read_only && !runs_dir.exists() {
            return Ok(Vec::new());
        }
        let dir = fs::read_dir(&runs_dir).map_err(|err| {
            PortError::Backend(format!(
                "failed to read runs dir {}: {err}",
                runs_dir.display()
            ))
        })?;
        let mut ids = Vec::new();
        for item in dir {
            let entry = item.map_err(|err| PortError::Backend(err.to_string()))?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("jsonl") {
                continue;
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && let Ok(run_id) = RunId::new(stem)
            {
                ids.push(run_id);
            }
        }
        ids.sort();
        Ok(ids)
    }
}

impl FsBlobStore {
    /// Opens or initializes a content-addressed blob store under `root` (`<root>/blobs/`).
    ///
    /// # Errors
    /// Returns [`PortError::Backend`] if the directory cannot be created.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, PortError> {
        let root = root.into();
        let blobs_dir = root.join("blobs");
        fs::create_dir_all(&blobs_dir).map_err(|err| {
            PortError::Backend(format!(
                "failed to create blobs dir {}: {err}",
                blobs_dir.display()
            ))
        })?;
        Ok(Self {
            root,
            max_blob_bytes: DEFAULT_MAX_BLOB_BYTES,
        })
    }

    /// Overrides the maximum blob size bound.
    #[must_use]
    pub const fn with_max_bytes(mut self, max_blob_bytes: u64) -> Self {
        self.max_blob_bytes = max_blob_bytes;
        self
    }

    fn blob_path(&self, hash: &ContentHash) -> PathBuf {
        let hex = hash.as_str();
        let shard = hex.get(..2).unwrap_or("00");
        self.root.join("blobs").join(shard).join(hex)
    }
}

impl BlobStore for FsBlobStore {
    fn put(&mut self, bytes: &[u8]) -> Result<ContentHash, PortError> {
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > self.max_blob_bytes {
            return Err(PortError::InvalidData(format!(
                "blob length {} exceeds max {}",
                bytes.len(),
                self.max_blob_bytes
            )));
        }
        let hash = sha256_bytes(bytes);
        let path = self.blob_path(&hash);
        if path.exists() {
            return Ok(hash);
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|err| {
                PortError::Backend(format!(
                    "failed to create blob shard dir {}: {err}",
                    parent.display()
                ))
            })?;
        }
        atomic_write_file(&path, bytes)?;
        Ok(hash)
    }

    fn get(&self, hash: &ContentHash) -> Result<Vec<u8>, PortError> {
        let path = self.blob_path(hash);
        if !path.exists() {
            return Err(PortError::NotFound(format!("blob {hash}")));
        }
        let bytes = read_file_bounded(&path, self.max_blob_bytes)?;
        let actual = sha256_bytes(&bytes);
        if &actual != hash {
            return Err(PortError::InvalidData(format!(
                "blob corruption detected for {hash}: actual digest {actual}"
            )));
        }
        Ok(bytes)
    }

    fn exists(&self, hash: &ContentHash) -> Result<bool, PortError> {
        Ok(self.blob_path(hash).exists())
    }
}

/// Reads an arbitrary JSONL run file directly from disk with strict byte and line limits.
///
/// # Errors
/// Returns [`PortError`] if the file cannot be read, exceeds bounds, or contains invalid JSON.
pub fn read_jsonl_bounded(
    path: &Path,
    max_bytes: u64,
    max_entries: usize,
) -> Result<Vec<LogEntry>, PortError> {
    let meta = fs::metadata(path)
        .map_err(|err| PortError::Backend(format!("failed to stat {}: {err}", path.display())))?;
    if meta.len() > max_bytes {
        return Err(PortError::InvalidData(format!(
            "log file {} size {} exceeds bound {max_bytes}",
            path.display(),
            meta.len()
        )));
    }

    let file = File::open(path)
        .map_err(|err| PortError::Backend(format!("failed to open {}: {err}", path.display())))?;
    let bounded = file.take(max_bytes.saturating_add(1));
    let reader = BufReader::new(bounded);
    let mut entries = Vec::new();
    let mut bytes_seen = 0u64;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|err| {
            PortError::Backend(format!("failed to read {}: {err}", path.display()))
        })?;
        bytes_seen = bytes_seen.saturating_add(
            u64::try_from(line.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1),
        );
        if bytes_seen > max_bytes.saturating_add(1) {
            return Err(PortError::InvalidData(format!(
                "log file {} exceeded byte bound {max_bytes}",
                path.display()
            )));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if entries.len() >= max_entries {
            return Err(PortError::InvalidData(format!(
                "log file {} exceeded entry bound {max_entries}",
                path.display()
            )));
        }
        let parsed: LogEntry = serde_json::from_str(trimmed).map_err(|err| {
            PortError::InvalidData(format!(
                "invalid JSONL entry at {}:{}: {err}",
                path.display(),
                line_idx.saturating_add(1)
            ))
        })?;
        entries.push(parsed);
    }

    Ok(entries)
}

/// Atomically writes bytes to `target` using a sibling `.tmp` file, `sync_all`, and rename.
///
/// # Errors
/// Returns [`PortError::Backend`] if writing, syncing, or renaming fails.
pub fn atomic_write_file(target: &Path, bytes: &[u8]) -> Result<(), PortError> {
    let parent = target.parent().ok_or_else(|| {
        PortError::InvalidData(format!("target path has no parent: {}", target.display()))
    })?;
    fs::create_dir_all(parent).map_err(|err| {
        PortError::Backend(format!(
            "failed to create directory {}: {err}",
            parent.display()
        ))
    })?;

    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{nonce}"));

    let write_res = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(PortError::Backend(format!(
            "failed to write temp file {}: {err}",
            tmp_path.display()
        )));
    }

    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(PortError::Backend(format!(
            "failed to rename {} -> {}: {err}",
            tmp_path.display(),
            target.display()
        )));
    }
    Ok(())
}

/// Reads a file from disk while enforcing a strict maximum byte limit.
///
/// # Errors
/// Returns [`PortError`] on I/O failure or if the file exceeds `max_bytes`.
pub fn read_file_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, PortError> {
    let meta = fs::metadata(path)
        .map_err(|err| PortError::Backend(format!("failed to stat {}: {err}", path.display())))?;
    if meta.len() > max_bytes {
        return Err(PortError::InvalidData(format!(
            "file {} size {} exceeds bound {max_bytes}",
            path.display(),
            meta.len()
        )));
    }
    let file = File::open(path)
        .map_err(|err| PortError::Backend(format!("failed to open {}: {err}", path.display())))?;
    let mut out = Vec::new();
    let limit = max_bytes.saturating_add(1);
    file.take(limit)
        .read_to_end(&mut out)
        .map_err(|err| PortError::Backend(format!("failed to read {}: {err}", path.display())))?;
    if u64::try_from(out.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(PortError::InvalidData(format!(
            "file {} exceeded bound {max_bytes}",
            path.display()
        )));
    }
    Ok(out)
}

/// Acquires an OS kernel exclusive advisory file lock (`File::lock`).
///
/// The kernel releases the lock automatically when the returned [`File`] is dropped
/// or if the owning process terminates abruptly (`SIGKILL`).
pub(crate) fn acquire_advisory_lock(lock_path: &Path) -> Result<File, PortError> {
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).map_err(|err| {
            PortError::Backend(format!(
                "failed to create lock directory {}: {err}",
                parent.display()
            ))
        })?;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .map_err(|err| {
            PortError::Backend(format!(
                "failed to open lock file {}: {err}",
                lock_path.display()
            ))
        })?;
    file.lock().map_err(|err| {
        PortError::Backend(format!(
            "failed to acquire advisory lock {}: {err}",
            lock_path.display()
        ))
    })?;
    Ok(file)
}

fn validate_safe_run_id(run_id: &RunId) -> Result<(), PortError> {
    let raw = run_id.as_str();
    if raw == "." || raw == ".." || raw.contains("..") {
        return Err(PortError::InvalidData(format!(
            "unsafe run_id for filesystem storage: {raw}"
        )));
    }
    Ok(())
}
