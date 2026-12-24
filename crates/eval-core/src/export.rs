//! Static portable eval manifest compilation and `ceval1_` token encoding.
//!
//! Uses pure-Rust RFC 4648 base64url encoding with a strict 1 MiB cap, 4-byte
//! SHA-256 checksum verification, and deterministic `protocol::replay`
//! state-hash proof.

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use thiserror::Error;

use crate::keys::{CaseId, ContentHash, KeyError, RunId, canonicalize_json};
use crate::protocol::{CheckRecord, ReduceError, RunLog, replay};

/// Errors produced while compiling, encoding, or decoding `ceval1_` static eval tokens.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ExportError {
    #[error("token must begin with prefix '{CEVAL_TOKEN_PREFIX}'")]
    InvalidPrefix,
    #[error("token size {got} bytes exceeds strict {max} byte cap")]
    PayloadTooLarge { got: usize, max: usize },
    #[error("invalid base64url token encoding: {0}")]
    InvalidBase64(String),
    #[error("token SHA-256 checksum mismatch (corrupted or tampered token)")]
    ChecksumMismatch,
    #[error("invalid static eval manifest JSON: {0}")]
    InvalidManifestJson(String),
    #[error("unsupported static eval schema version {0}; expected {STATIC_EVAL_SCHEMA_VERSION}")]
    UnsupportedSchemaVersion(u32),
    #[error("replayed state hash mismatch: manifest recorded {expected}, replay computed {got}")]
    StateHashMismatch {
        expected: ContentHash,
        got: ContentHash,
    },
    #[error("manifest field '{field}' does not match replayed run state: {detail}")]
    ManifestMismatch { field: &'static str, detail: String },
    #[error("manifest run log failed replay: {0}")]
    Replay(#[from] ReduceError),
    #[error("key validation failed: {0}")]
    Key(#[from] KeyError),
    #[error("serialization failed: {0}")]
    Serialization(String),
}

/// Self-contained portable static evaluation manifest serialized into a `ceval1_` token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaticEvalManifest {
    pub schema_version: u32,
    pub case_id: CaseId,
    pub source_run_id: RunId,
    pub source_state_hash: ContentHash,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
    pub run_log: RunLog,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<CheckRecord>,
}

/// Canonical token prefix for version 1 static eval manifests.
pub const CEVAL_TOKEN_PREFIX: &str = "ceval1_";

/// Strict upper bound (1 MiB) enforced on both encoding and decoding of `ceval1_` tokens.
pub const MAX_CEVAL_TOKEN_BYTES: usize = 1024 * 1024;

/// Current [`StaticEvalManifest`] schema version.
pub const STATIC_EVAL_SCHEMA_VERSION: u32 = 1;

const CHECKSUM_LEN: usize = 4;
const BASE64URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Compiles a verified [`StaticEvalManifest`] from a [`RunLog`] and semantic labels.
///
/// Replays `log.entries` to prove protocol validity and stamp `source_state_hash`.
///
/// # Errors
/// Returns [`ExportError`] if replay fails or a fallback [`CaseId`] cannot be constructed.
pub fn compile_static_eval(
    log: &RunLog,
    labels: Vec<String>,
) -> Result<StaticEvalManifest, ExportError> {
    let state = replay(&log.entries)?;
    let case_id = match state.case_id {
        Some(id) => id,
        None => CaseId::new("exported/case")?,
    };
    Ok(StaticEvalManifest {
        schema_version: STATIC_EVAL_SCHEMA_VERSION,
        case_id,
        source_run_id: log.run_id.clone(),
        source_state_hash: state.state_hash,
        labels,
        run_log: log.clone(),
        checks: state.checks,
    })
}

/// Encodes a [`StaticEvalManifest`] into a self-verifying `ceval1_` base64url token
/// with a 4-byte SHA-256 checksum prefix and strict 1 MiB cap.
///
/// # Errors
/// Returns [`ExportError`] if schema version or `source_state_hash` fails verification,
/// JSON serialization fails, or the encoded token exceeds [`MAX_CEVAL_TOKEN_BYTES`].
pub fn encode_ceval_token(manifest: &StaticEvalManifest) -> Result<String, ExportError> {
    verify_manifest_against_replay(manifest)?;

    let raw_val = serde_json::to_value(manifest)
        .map_err(|err| ExportError::Serialization(err.to_string()))?;
    let canonical = canonicalize_json(raw_val);
    let payload = serde_json::to_vec(&canonical)
        .map_err(|err| ExportError::Serialization(err.to_string()))?;

    let checksum = sha256_prefix4(&payload);
    let mut framed = Vec::with_capacity(CHECKSUM_LEN.saturating_add(payload.len()));
    framed.extend_from_slice(&checksum);
    framed.extend_from_slice(&payload);

    let encoded = base64url_encode(&framed);
    let mut token = String::with_capacity(CEVAL_TOKEN_PREFIX.len().saturating_add(encoded.len()));
    token.push_str(CEVAL_TOKEN_PREFIX);
    token.push_str(&encoded);

    if token.len() > MAX_CEVAL_TOKEN_BYTES {
        return Err(ExportError::PayloadTooLarge {
            got: token.len(),
            max: MAX_CEVAL_TOKEN_BYTES,
        });
    }
    Ok(token)
}

/// Decodes and cryptographically verifies a `ceval1_` static eval token.
///
/// Enforces the 1 MiB byte cap before decoding, validates RFC 4648 base64url bytes,
/// verifies the 4-byte SHA-256 checksum, and re-runs `protocol::replay` to confirm
/// `source_state_hash`.
///
/// # Errors
/// Returns [`ExportError`] on cap violation, bad prefix/encoding, checksum failure,
/// invalid JSON, unsupported schema version, or replay state hash mismatch.
pub fn decode_ceval_token(token: &str) -> Result<StaticEvalManifest, ExportError> {
    let trimmed = token.trim();
    if trimmed.len() > MAX_CEVAL_TOKEN_BYTES {
        return Err(ExportError::PayloadTooLarge {
            got: trimmed.len(),
            max: MAX_CEVAL_TOKEN_BYTES,
        });
    }
    let Some(body) = trimmed.strip_prefix(CEVAL_TOKEN_PREFIX) else {
        return Err(ExportError::InvalidPrefix);
    };
    let framed = base64url_decode(body)?;
    if framed.len() < CHECKSUM_LEN {
        return Err(ExportError::ChecksumMismatch);
    }
    let (checksum_bytes, payload) = framed.split_at(CHECKSUM_LEN);
    let expected = sha256_prefix4(payload);
    if checksum_bytes != expected {
        return Err(ExportError::ChecksumMismatch);
    }

    let manifest: StaticEvalManifest = serde_json::from_slice(payload)
        .map_err(|err| ExportError::InvalidManifestJson(err.to_string()))?;
    verify_manifest_against_replay(&manifest)?;
    Ok(manifest)
}

fn verify_manifest_against_replay(manifest: &StaticEvalManifest) -> Result<(), ExportError> {
    if manifest.schema_version != STATIC_EVAL_SCHEMA_VERSION {
        return Err(ExportError::UnsupportedSchemaVersion(
            manifest.schema_version,
        ));
    }
    let state = replay(&manifest.run_log.entries)?;
    if state.state_hash != manifest.source_state_hash {
        return Err(ExportError::StateHashMismatch {
            expected: manifest.source_state_hash.clone(),
            got: state.state_hash,
        });
    }
    if manifest.source_run_id != manifest.run_log.run_id {
        return Err(ExportError::ManifestMismatch {
            field: "source_run_id",
            detail: format!(
                "manifest source_run_id '{}' differs from run_log.run_id '{}'",
                manifest.source_run_id, manifest.run_log.run_id
            ),
        });
    }
    if let Some(replayed_run_id) = &state.run_id
        && replayed_run_id != &manifest.source_run_id
    {
        return Err(ExportError::ManifestMismatch {
            field: "source_run_id",
            detail: format!(
                "manifest recorded '{}', replay computed '{replayed_run_id}'",
                manifest.source_run_id
            ),
        });
    }
    let expected_case_id = match state.case_id {
        Some(id) => id,
        None => CaseId::new("exported/case")?,
    };
    if manifest.case_id != expected_case_id {
        return Err(ExportError::ManifestMismatch {
            field: "case_id",
            detail: format!(
                "manifest recorded '{}', replay computed '{expected_case_id}'",
                manifest.case_id
            ),
        });
    }
    if manifest.checks != state.checks {
        return Err(ExportError::ManifestMismatch {
            field: "checks",
            detail: format!(
                "manifest recorded {} check(s) that do not match {} replayed check(s)",
                manifest.checks.len(),
                state.checks.len()
            ),
        });
    }
    Ok(())
}

fn sha256_prefix4(bytes: &[u8]) -> [u8; CHECKSUM_LEN] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; CHECKSUM_LEN];
    for (slot, byte) in out.iter_mut().zip(digest.iter().copied()) {
        *slot = byte;
    }
    out
}

fn base64url_encode(input: &[u8]) -> String {
    let out_len = input.len().div_ceil(3).saturating_mul(4);
    let mut out = String::with_capacity(out_len);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk.first().copied().unwrap_or(0));
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let triple = (b0 << 16) | (b1 << 8) | b2;

        push_b64_char(&mut out, ((triple >> 18) & 0x3f) as usize);
        push_b64_char(&mut out, ((triple >> 12) & 0x3f) as usize);
        if chunk.len() > 1 {
            push_b64_char(&mut out, ((triple >> 6) & 0x3f) as usize);
        }
        if chunk.len() > 2 {
            push_b64_char(&mut out, (triple & 0x3f) as usize);
        }
    }
    out
}

fn push_b64_char(out: &mut String, idx: usize) {
    if let Some(&ch) = BASE64URL_ALPHABET.get(idx) {
        out.push(char::from(ch));
    }
}

fn base64url_decode(input: &str) -> Result<Vec<u8>, ExportError> {
    let bytes = input.as_bytes();
    if bytes.len() % 4 == 1 {
        return Err(ExportError::InvalidBase64(
            "invalid base64url length (mod 4 == 1)".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4).saturating_mul(3).saturating_add(2));
    for chunk in bytes.chunks(4) {
        let mut vals = [0u8; 4];
        for (idx, &ch) in chunk.iter().enumerate() {
            let decoded = decode_b64_byte(ch)
                .ok_or_else(|| ExportError::InvalidBase64(format!("unexpected byte 0x{ch:02x}")))?;
            if let Some(slot) = vals.get_mut(idx) {
                *slot = decoded;
            }
        }
        let [v0, v1, v2, v3] = vals;
        match chunk.len() {
            4 => {
                let triple = (u32::from(v0) << 18)
                    | (u32::from(v1) << 12)
                    | (u32::from(v2) << 6)
                    | u32::from(v3);
                let [_, b0, b1, b2] = triple.to_be_bytes();
                out.push(b0);
                out.push(b1);
                out.push(b2);
            }
            3 => {
                if (v2 & 0x03) != 0 {
                    return Err(ExportError::InvalidBase64(
                        "non-zero trailing padding bits".to_owned(),
                    ));
                }
                let triple = (u32::from(v0) << 18) | (u32::from(v1) << 12) | (u32::from(v2) << 6);
                let [_, b0, b1, _] = triple.to_be_bytes();
                out.push(b0);
                out.push(b1);
            }
            2 => {
                if (v1 & 0x0f) != 0 {
                    return Err(ExportError::InvalidBase64(
                        "non-zero trailing padding bits".to_owned(),
                    ));
                }
                let triple = (u32::from(v0) << 18) | (u32::from(v1) << 12);
                let [_, b0, _, _] = triple.to_be_bytes();
                out.push(b0);
            }
            _ => {
                return Err(ExportError::InvalidBase64(
                    "invalid base64url quantum".to_owned(),
                ));
            }
        }
    }
    Ok(out)
}

const fn decode_b64_byte(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b.saturating_sub(b'A')),
        b'a'..=b'z' => Some(b.saturating_sub(b'a').saturating_add(26)),
        b'0'..=b'9' => Some(b.saturating_sub(b'0').saturating_add(52)),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}
