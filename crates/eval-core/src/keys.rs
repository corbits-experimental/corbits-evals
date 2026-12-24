//! Validated identifier newtypes and collision-free length-prefixed SHA-256 helpers.

use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use thiserror::Error;

/// Errors returned when validating identifiers or content hashes.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KeyError {
    #[error("{kind} must not be empty")]
    Empty { kind: &'static str },
    #[error("{kind} length {got} exceeds max {max}")]
    TooLong {
        kind: &'static str,
        max: usize,
        got: usize,
    },
    #[error("{kind} contains invalid characters: {value}")]
    InvalidChar { kind: &'static str, value: String },
    #[error("content hash must be {expected} lowercase hex chars, got {got}")]
    InvalidHexLength { expected: usize, got: usize },
    #[error("content hash contains non-lowercase-hex characters: {value}")]
    InvalidHexChar { value: String },
}

/// Validated unique identifier for an evaluation run.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RunId(String);

/// Validated unique identifier for an evaluation case or task.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct CaseId(String);

/// Validated unique identifier for an adapter or plugin.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct PluginId(String);

/// Lowercase 64-character hexadecimal SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ContentHash(String);

/// Canonical hash of an evaluation [`crate::waterfall::Setup`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SetupHash(ContentHash);

/// Zero-based monotonically increasing sequence number within a run log.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct StepSeq(u64);

const MAX_KEY_LEN: usize = 128;
const SHA256_HEX_LEN: usize = 64;
const HEX_ALPHABET: &[u8; 16] = b"0123456789abcdef";

impl RunId {
    /// Parses and validates a run identifier.
    ///
    /// # Errors
    /// Returns [`KeyError`] if empty, longer than 128 bytes, or containing invalid characters.
    pub fn new(value: impl Into<String>) -> Result<Self, KeyError> {
        let raw = value.into();
        validate_id("RunId", &raw, false)?;
        Ok(Self(raw))
    }

    /// Returns the raw identifier string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for RunId {
    type Error = KeyError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<RunId> for String {
    fn from(value: RunId) -> Self {
        value.0
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl CaseId {
    /// Parses and validates a case identifier.
    ///
    /// # Errors
    /// Returns [`KeyError`] if empty, longer than 128 bytes, or containing invalid characters.
    pub fn new(value: impl Into<String>) -> Result<Self, KeyError> {
        let raw = value.into();
        validate_id("CaseId", &raw, true)?;
        Ok(Self(raw))
    }

    /// Returns the raw identifier string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for CaseId {
    type Error = KeyError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<CaseId> for String {
    fn from(value: CaseId) -> Self {
        value.0
    }
}

impl fmt::Display for CaseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl PluginId {
    /// Parses and validates a plugin identifier.
    ///
    /// # Errors
    /// Returns [`KeyError`] if empty, longer than 128 bytes, or containing invalid characters.
    pub fn new(value: impl Into<String>) -> Result<Self, KeyError> {
        let raw = value.into();
        validate_id("PluginId", &raw, true)?;
        Ok(Self(raw))
    }

    /// Returns the raw identifier string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for PluginId {
    type Error = KeyError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<PluginId> for String {
    fn from(value: PluginId) -> Self {
        value.0
    }
}

impl fmt::Display for PluginId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl ContentHash {
    /// Parses and validates a 64-character lowercase hexadecimal SHA-256 digest.
    ///
    /// # Errors
    /// Returns [`KeyError`] if the length is not 64 or contains non-lowercase-hex characters.
    pub fn parse(value: impl Into<String>) -> Result<Self, KeyError> {
        let raw = value.into();
        if raw.len() != SHA256_HEX_LEN {
            return Err(KeyError::InvalidHexLength {
                expected: SHA256_HEX_LEN,
                got: raw.len(),
            });
        }
        if !raw
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(KeyError::InvalidHexChar { value: raw });
        }
        Ok(Self(raw))
    }

    /// Converts a raw 32-byte SHA-256 digest into a validated [`ContentHash`].
    #[must_use]
    pub fn from_digest(bytes: [u8; 32]) -> Self {
        let mut out = String::with_capacity(SHA256_HEX_LEN);
        for byte in bytes {
            let hi = usize::from(byte >> 4);
            let lo = usize::from(byte & 0x0f);
            if let Some(&ch) = HEX_ALPHABET.get(hi) {
                out.push(char::from(ch));
            }
            if let Some(&ch) = HEX_ALPHABET.get(lo) {
                out.push(char::from(ch));
            }
        }
        Self(out)
    }

    /// Returns the canonical lowercase hexadecimal digest string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ContentHash {
    type Error = KeyError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl From<ContentHash> for String {
    fn from(value: ContentHash) -> Self {
        value.0
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl SetupHash {
    /// Wraps a content hash as a setup hash.
    #[must_use]
    pub const fn new(hash: ContentHash) -> Self {
        Self(hash)
    }

    /// Returns the underlying content hash.
    #[must_use]
    pub const fn as_content_hash(&self) -> &ContentHash {
        &self.0
    }

    /// Returns the hex string representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl fmt::Display for SetupHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0.as_str())
    }
}

impl StepSeq {
    /// Creates a new step sequence number.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the raw sequence number.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Returns the next sequence number, or `None` on overflow.
    #[must_use]
    pub const fn next(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(next) => Some(Self(next)),
            None => None,
        }
    }
}

impl fmt::Display for StepSeq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Computes the SHA-256 content hash of raw bytes.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> ContentHash {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest: [u8; 32] = hasher.finalize().into();
    ContentHash::from_digest(digest)
}

/// Computes a collision-free length-prefixed SHA-256 hash across ordered byte slices.
///
/// Prefixes the digest with the part count and each part's big-endian byte length so
/// boundaries like `["ab", "c"]` and `["a", "bc"]` can never collide.
#[must_use]
pub fn sha256_parts(parts: &[&[u8]]) -> ContentHash {
    let mut hasher = Sha256::new();
    let count = u64::try_from(parts.len()).unwrap_or(u64::MAX);
    hasher.update(count.to_be_bytes());
    for part in parts {
        let len = u64::try_from(part.len()).unwrap_or(u64::MAX);
        hasher.update(len.to_be_bytes());
        hasher.update(part);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    ContentHash::from_digest(digest)
}

/// Computes a domain-separated SHA-256 hash over canonical JSON (recursively sorted object keys).
///
/// # Errors
/// Returns [`serde_json::Error`] if serialization fails.
pub fn sha256_json<T: Serialize>(
    domain: &str,
    value: &T,
) -> Result<ContentHash, serde_json::Error> {
    let raw = serde_json::to_value(value)?;
    let canonical = canonicalize_json(raw);
    let bytes = serde_json::to_vec(&canonical)?;
    Ok(sha256_parts(&[domain.as_bytes(), &bytes]))
}

/// Recursively sorts JSON object keys so serialized output is deterministic.
#[must_use]
pub fn canonicalize_json(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(canonicalize_json).collect())
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(String, serde_json::Value)> = map.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                sorted.insert(k, canonicalize_json(v));
            }
            serde_json::Value::Object(sorted)
        }
        other => other,
    }
}

fn validate_id(kind: &'static str, value: &str, allow_slash: bool) -> Result<(), KeyError> {
    if value.is_empty() {
        return Err(KeyError::Empty { kind });
    }
    if value.len() > MAX_KEY_LEN {
        return Err(KeyError::TooLong {
            kind,
            max: MAX_KEY_LEN,
            got: value.len(),
        });
    }
    if value == "."
        || value == ".."
        || value.starts_with('/')
        || value.ends_with('/')
        || value
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(KeyError::InvalidChar {
            kind,
            value: value.to_owned(),
        });
    }
    let valid = value.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b':')
            || (allow_slash && b == b'/')
    });
    if !valid {
        return Err(KeyError::InvalidChar {
            kind,
            value: value.to_owned(),
        });
    }
    Ok(())
}
