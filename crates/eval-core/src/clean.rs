//! Pure linear-time secret and PII redaction plus consecutive retry-turn collapsing
//! for recorded Corbits Core [`RunLog`] transcripts.
//!
//! Zero regex engines are used so cleaning runs in strict `O(n)` time without `ReDoS` risk
//! and stays 100% WASM-clean.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::keys::{ContentHash, StepSeq, sha256_json};
use crate::protocol::{
    InferenceContentPart, InferenceMessage, InferenceRequest, LogEntry, LogEvent, ModelOutcome,
    Override, ReduceError, RunLog, replay,
};

/// Errors produced while cleaning and re-validating a [`RunLog`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CleanError {
    #[error("cleaned run log failed deterministic replay: {0}")]
    ReplayFailed(#[from] ReduceError),
}

/// Configuration controlling secret/PII redaction and retry-turn collapsing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanOptions {
    #[serde(default = "default_true")]
    pub redact_secrets: bool,
    #[serde(default = "default_true")]
    pub redact_emails: bool,
    #[serde(default = "default_true")]
    pub collapse_retries: bool,
    #[serde(default)]
    pub custom_literals: Vec<String>,
}

/// Verified result returned by [`clean_run_log`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CleanReport {
    pub run_log: RunLog,
    pub state_hash: ContentHash,
    pub redactions: u64,
    pub collapsed_entries: usize,
}

const REDACTED_LITERAL: &str = "[REDACTED]";
const REDACTED_PEM: &str = "[REDACTED_PEM_KEY]";
const REDACTED_BEARER: &str = "[REDACTED_TOKEN]";
const REDACTED_SECRET: &str = "[REDACTED_SECRET]";
const REDACTED_JWT: &str = "[REDACTED_JWT]";
const REDACTED_EMAIL: &str = "[REDACTED_EMAIL]";

const SECRET_PREFIXES: &[(&str, usize)] = &[
    ("github_pat_", 16),
    ("sk_live_", 16),
    ("sk-ant-", 14),
    ("sk-proj-", 14),
    ("sk-", 12),
    ("glpat-", 12),
    ("ghp_", 12),
    ("gho_", 12),
    ("ghs_", 12),
    ("hf_", 12),
    ("npm_", 12),
    ("AIza", 20),
    ("AKIA", 16),
    ("ASIA", 16),
    ("xoxb-", 12),
    ("xoxp-", 12),
    ("phc_", 12),
    ("phx_", 12),
];

const COLLAPSE_MODEL_DOMAIN: &str = "corbits.eval.clean.model_turn.v1";
const COLLAPSE_TOOL_DOMAIN: &str = "corbits.eval.clean.tool_turn.v1";

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            redact_secrets: true,
            redact_emails: true,
            collapse_retries: true,
            custom_literals: Vec::new(),
        }
    }
}

/// Redacts secrets, tokens, PEM blocks, JWTs, emails, and custom literals from a string
/// in strict linear time without regular expressions.
#[must_use]
pub fn redact_text(input: &str, opts: &CleanOptions) -> (String, u64) {
    let mut current = input.to_owned();
    let mut total = 0u64;

    for literal in &opts.custom_literals {
        if literal.is_empty() {
            continue;
        }
        let (next, count) = replace_literal(&current, literal, REDACTED_LITERAL);
        current = next;
        total = total.saturating_add(count);
    }

    if opts.redact_secrets {
        let (next, count) = redact_pem_blocks(&current);
        current = next;
        total = total.saturating_add(count);

        let (next, count) = redact_bearer_tokens(&current);
        current = next;
        total = total.saturating_add(count);

        let (next, count) = redact_prefixed_secrets(&current);
        current = next;
        total = total.saturating_add(count);

        let (next, count) = redact_jwts(&current);
        current = next;
        total = total.saturating_add(count);
    }

    if opts.redact_emails {
        let (next, count) = redact_emails(&current);
        current = next;
        total = total.saturating_add(count);
    }

    (current, total)
}

/// Cleans a [`RunLog`] by redacting sensitive fields, optionally collapsing consecutive
/// identical retry turns, re-sequencing `StepSeq(0..N)`, and proving `protocol::replay`.
///
/// # Errors
/// Returns [`CleanError::ReplayFailed`] if the resulting log fails deterministic replay.
pub fn clean_run_log(log: &RunLog, opts: &CleanOptions) -> Result<CleanReport, CleanError> {
    let mut redactions = 0u64;
    let mut entries: Vec<LogEntry> = log
        .entries
        .iter()
        .map(|entry| {
            let mut cloned = entry.clone();
            redact_event(&mut cloned.event, opts, &mut redactions);
            cloned
        })
        .collect();

    let collapsed_entries = if opts.collapse_retries {
        let (collapsed, removed) = collapse_consecutive_retries(&entries);
        entries = collapsed;
        removed
    } else {
        0
    };

    for (idx, entry) in entries.iter_mut().enumerate() {
        entry.seq = StepSeq::new(u64::try_from(idx).unwrap_or(u64::MAX));
    }

    let state = replay(&entries)?;
    Ok(CleanReport {
        run_log: RunLog {
            run_id: log.run_id.clone(),
            entries,
        },
        state_hash: state.state_hash,
        redactions,
        collapsed_entries,
    })
}

const fn default_true() -> bool {
    true
}

fn replace_literal(input: &str, needle: &str, replacement: &str) -> (String, u64) {
    if !input.contains(needle) {
        return (input.to_owned(), 0);
    }
    let mut out = String::with_capacity(input.len());
    let mut count = 0u64;
    let mut rest = input;
    while let Some(pos) = rest.find(needle) {
        if let Some(prefix) = rest.get(..pos) {
            out.push_str(prefix);
        }
        out.push_str(replacement);
        count = count.saturating_add(1);
        rest = rest.get(pos.saturating_add(needle.len())..).unwrap_or("");
    }
    out.push_str(rest);
    (out, count)
}

fn redact_pem_blocks(input: &str) -> (String, u64) {
    const BEGIN_PREFIX: &str = "-----BEGIN ";
    const END_PREFIX: &str = "-----END ";
    const DASHES: &str = "-----";

    if !input.contains(BEGIN_PREFIX) {
        return (input.to_owned(), 0);
    }
    let mut out = String::with_capacity(input.len());
    let mut count = 0u64;
    let mut cursor = 0usize;

    while let Some(rel_start) = input.get(cursor..).and_then(|s| s.find(BEGIN_PREFIX)) {
        let start = cursor.saturating_add(rel_start);
        let header_start = start.saturating_add(BEGIN_PREFIX.len());
        let header_slice = input.get(header_start..).unwrap_or("");
        let Some(header_end_rel) = header_slice.find(DASHES) else {
            break;
        };
        let header_label = header_slice.get(..header_end_rel).unwrap_or("");
        let after_header = header_start
            .saturating_add(header_end_rel)
            .saturating_add(DASHES.len());
        if header_label.contains('\n')
            || header_label.contains('\r')
            || !header_label.contains("PRIVATE KEY")
        {
            if let Some(chunk) = input.get(cursor..after_header) {
                out.push_str(chunk);
            }
            cursor = after_header;
            continue;
        }
        let body_start = after_header;
        let end_marker = format!("{END_PREFIX}{header_label}{DASHES}");
        if let Some(prefix) = input.get(cursor..start) {
            out.push_str(prefix);
        }
        out.push_str(REDACTED_PEM);
        count = count.saturating_add(1);
        if let Some(end_rel) = input.get(body_start..).and_then(|s| s.find(&end_marker)) {
            cursor = body_start
                .saturating_add(end_rel)
                .saturating_add(end_marker.len());
        } else {
            // Unterminated PEM private key block: redact through the end of the input.
            cursor = input.len();
            break;
        }
    }
    if let Some(tail) = input.get(cursor..) {
        out.push_str(tail);
    }
    (out, count)
}

fn redact_bearer_tokens(input: &str) -> (String, u64) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut count = 0u64;
    let mut i = 0usize;

    while i < bytes.len() {
        let starts_bearer = bytes
            .get(i..i.saturating_add(7))
            .is_some_and(|w| w.eq_ignore_ascii_case(b"bearer "));
        let prev_ok = i == 0
            || bytes
                .get(i.saturating_sub(1))
                .is_none_or(|&b| !b.is_ascii_alphanumeric() && b != b'_');

        if starts_bearer && prev_ok {
            let mut tok_start = i.saturating_add(7);
            while bytes.get(tok_start).is_some_and(|&b| b == b' ') {
                tok_start = tok_start.saturating_add(1);
            }
            let mut tok_end = tok_start;
            while bytes.get(tok_end).is_some_and(|&b| is_bearer_token_byte(b)) {
                tok_end = tok_end.saturating_add(1);
            }
            let tok_len = tok_end.saturating_sub(tok_start);
            let is_already_redacted = input
                .get(tok_start..tok_end)
                .is_some_and(|s| s.starts_with("[REDACTED"));
            if tok_len >= 8 && !is_already_redacted {
                if let Some(prefix) = input.get(i..tok_start) {
                    out.push_str(prefix);
                }
                out.push_str(REDACTED_BEARER);
                count = count.saturating_add(1);
                i = tok_end;
                continue;
            }
        }
        if let Some(ch) = input.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i = i.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    (out, count)
}

fn redact_prefixed_secrets(input: &str) -> (String, u64) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut count = 0u64;
    let mut i = 0usize;

    while i < bytes.len() {
        let boundary = i == 0
            || bytes
                .get(i.saturating_sub(1))
                .is_none_or(|&b| !b.is_ascii_alphanumeric() && b != b'_' && b != b'-');

        if boundary && let Some(end) = match_secret_prefix(input, i) {
            out.push_str(REDACTED_SECRET);
            count = count.saturating_add(1);
            i = end;
            continue;
        }
        if let Some(ch) = input.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i = i.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    (out, count)
}

fn match_secret_prefix(input: &str, start: usize) -> Option<usize> {
    let slice = input.get(start..)?;
    let bytes = input.as_bytes();
    for &(prefix, min_len) in SECRET_PREFIXES {
        if slice.starts_with(prefix) {
            let mut end = start.saturating_add(prefix.len());
            while bytes.get(end).is_some_and(|&b| is_secret_token_byte(b)) {
                end = end.saturating_add(1);
            }
            if end.saturating_sub(start) >= min_len {
                return Some(end);
            }
        }
    }
    None
}

fn redact_jwts(input: &str) -> (String, u64) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut count = 0u64;
    let mut i = 0usize;

    while i < bytes.len() {
        let boundary = i == 0
            || bytes
                .get(i.saturating_sub(1))
                .is_none_or(|&b| !is_base64url_byte(b) && b != b'.');
        if boundary
            && input.get(i..).is_some_and(|s| s.starts_with("eyJ"))
            && let Some(end) = match_jwt_span(bytes, i)
        {
            out.push_str(REDACTED_JWT);
            count = count.saturating_add(1);
            i = end;
            continue;
        }
        if let Some(ch) = input.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i = i.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    (out, count)
}

fn match_jwt_span(bytes: &[u8], start: usize) -> Option<usize> {
    let seg1_end = scan_base64url(bytes, start);
    if seg1_end.saturating_sub(start) < 4 || bytes.get(seg1_end) != Some(&b'.') {
        return None;
    }
    let seg2_start = seg1_end.saturating_add(1);
    let seg2_end = scan_base64url(bytes, seg2_start);
    if seg2_end.saturating_sub(seg2_start) < 4 || bytes.get(seg2_end) != Some(&b'.') {
        return None;
    }
    let seg3_start = seg2_end.saturating_add(1);
    let seg3_end = scan_base64url(bytes, seg3_start);
    if seg3_end.saturating_sub(seg3_start) < 4 {
        return None;
    }
    Some(seg3_end)
}

fn scan_base64url(bytes: &[u8], mut idx: usize) -> usize {
    while bytes.get(idx).is_some_and(|&b| is_base64url_byte(b)) {
        idx = idx.saturating_add(1);
    }
    idx
}

fn redact_emails(input: &str) -> (String, u64) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut count = 0u64;
    let mut i = 0usize;

    while i < bytes.len() {
        let prev_ok = i == 0
            || bytes
                .get(i.saturating_sub(1))
                .is_none_or(|&b| !is_email_local_byte(b) && b != b'@');
        if prev_ok
            && bytes.get(i).is_some_and(|&b| b.is_ascii_alphanumeric())
            && let Some(end) = match_email_span(bytes, i)
        {
            out.push_str(REDACTED_EMAIL);
            count = count.saturating_add(1);
            i = end;
            continue;
        }
        if let Some(ch) = input.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i = i.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    (out, count)
}

fn match_email_span(bytes: &[u8], start: usize) -> Option<usize> {
    let mut idx = start;
    while bytes.get(idx).is_some_and(|&b| is_email_local_byte(b)) {
        idx = idx.saturating_add(1);
    }
    if idx == start || bytes.get(idx) != Some(&b'@') {
        return None;
    }
    let domain_start = idx.saturating_add(1);
    idx = domain_start;
    let mut label_len = 0usize;

    while let Some(&b) = bytes.get(idx) {
        if b.is_ascii_alphanumeric() || b == b'-' {
            label_len = label_len.saturating_add(1);
            idx = idx.saturating_add(1);
        } else if b == b'.' && label_len > 0 {
            label_len = 0;
            idx = idx.saturating_add(1);
        } else {
            break;
        }
    }

    // Preserve sentence-ending punctuation outside the redacted email span.
    while idx > domain_start && bytes.get(idx.saturating_sub(1)) == Some(&b'.') {
        idx = idx.saturating_sub(1);
    }

    let domain = bytes.get(domain_start..idx)?;
    let last_dot = domain.iter().rposition(|&b| b == b'.')?;
    if last_dot == 0 {
        return None;
    }
    let tld = domain.get(last_dot.saturating_add(1)..)?;
    if tld.len() < 2 || !tld.iter().all(u8::is_ascii_alphabetic) {
        return None;
    }
    Some(idx)
}

const fn is_bearer_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
}

const fn is_secret_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
}

const fn is_base64url_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')
}

const fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

fn redact_string_in_place(text: &mut String, opts: &CleanOptions, redactions: &mut u64) {
    let (cleaned, count) = redact_text(text, opts);
    if count > 0 {
        *text = cleaned;
        *redactions = redactions.saturating_add(count);
    }
}

fn redact_json_value(value: &mut serde_json::Value, opts: &CleanOptions, redactions: &mut u64) {
    match value {
        serde_json::Value::String(s) => redact_string_in_place(s, opts, redactions),
        serde_json::Value::Array(items) => {
            for item in items {
                redact_json_value(item, opts, redactions);
            }
        }
        serde_json::Value::Object(map) => {
            for val in map.values_mut() {
                redact_json_value(val, opts, redactions);
            }
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

fn redact_message(msg: &mut InferenceMessage, opts: &CleanOptions, redactions: &mut u64) {
    for part in &mut msg.content {
        match part {
            InferenceContentPart::Text { text } => {
                redact_string_in_place(text, opts, redactions);
            }
            InferenceContentPart::ToolCall { arguments, .. } => {
                redact_json_value(arguments, opts, redactions);
            }
            InferenceContentPart::ToolResult { content, .. } => {
                redact_string_in_place(content, opts, redactions);
            }
        }
    }
}

fn redact_request(req: &mut InferenceRequest, opts: &CleanOptions, redactions: &mut u64) {
    if let Some(sys) = &mut req.system {
        redact_string_in_place(sys, opts, redactions);
    }
    for msg in &mut req.messages {
        redact_message(msg, opts, redactions);
    }
    for val in req.metadata.values_mut() {
        redact_json_value(val, opts, redactions);
    }
}

fn redact_override(item: &mut Override, opts: &CleanOptions, redactions: &mut u64) {
    match item {
        Override::SystemPrompt { prompt } => redact_string_in_place(prompt, opts, redactions),
        Override::EditTurn { message, .. } | Override::InjectTurn { message, .. } => {
            redact_message(message, opts, redactions);
        }
        Override::Model { .. }
        | Override::AddTool { .. }
        | Override::RemoveTool { .. }
        | Override::RenameTool { .. }
        | Override::AdapterSwap { .. }
        | Override::InferenceParams { .. }
        | Override::DropTurn { .. } => {}
    }
}

fn redact_event(event: &mut LogEvent, opts: &CleanOptions, redactions: &mut u64) {
    match event {
        LogEvent::RunStarted { overrides, .. } => {
            for item in overrides {
                redact_override(item, opts, redactions);
            }
        }
        LogEvent::ModelCalled { request, .. } => {
            redact_request(request, opts, redactions);
        }
        LogEvent::ModelReplied { outcome, .. } => match outcome {
            ModelOutcome::Ok { response } => {
                redact_message(&mut response.message, opts, redactions);
            }
            ModelOutcome::Err { failure } => {
                redact_string_in_place(&mut failure.message, opts, redactions);
            }
        },
        LogEvent::ToolCalled { arguments, .. } => {
            redact_json_value(arguments, opts, redactions);
        }
        LogEvent::ToolReplied { output, .. } => {
            redact_json_value(output, opts, redactions);
        }
        LogEvent::CheckEvaluated { detail, .. } => {
            redact_string_in_place(detail, opts, redactions);
        }
        LogEvent::RunFinished { summary, .. } => {
            redact_string_in_place(summary, opts, redactions);
        }
        LogEvent::ClockRead { .. } | LogEvent::RandomDrawn { .. } => {}
    }
}

fn collapse_consecutive_retries(entries: &[LogEntry]) -> (Vec<LogEntry>, usize) {
    let mut out: Vec<LogEntry> = Vec::with_capacity(entries.len());
    let mut removed = 0usize;
    let mut last_pair_sig: Option<ContentHash> = None;
    let mut i = 0usize;

    while i < entries.len() {
        if let (Some(first), Some(second)) = (entries.get(i), entries.get(i.saturating_add(1)))
            && let Some(sig) = paired_turn_signature(&first.event, &second.event)
        {
            if last_pair_sig.as_ref() == Some(&sig) {
                removed = removed.saturating_add(2);
                i = i.saturating_add(2);
                continue;
            }
            last_pair_sig = Some(sig);
            out.push(first.clone());
            out.push(second.clone());
            i = i.saturating_add(2);
            continue;
        }
        if let Some(item) = entries.get(i) {
            last_pair_sig = None;
            out.push(item.clone());
        }
        i = i.saturating_add(1);
    }

    (out, removed)
}

fn paired_turn_signature(first: &LogEvent, second: &LogEvent) -> Option<ContentHash> {
    match (first, second) {
        (
            LogEvent::ModelCalled {
                call_id: c1,
                request,
            },
            LogEvent::ModelReplied {
                call_id: c2,
                outcome: outcome @ ModelOutcome::Err { .. },
            },
        ) if c1 == c2 => sha256_json(COLLAPSE_MODEL_DOMAIN, &(request, outcome)).ok(),
        (
            LogEvent::ToolCalled {
                call_id: c1,
                tool_name: t1,
                arguments,
            },
            LogEvent::ToolReplied {
                call_id: c2,
                tool_name: t2,
                output,
                is_error: true,
            },
        ) if c1 == c2 && t1 == t2 => {
            sha256_json(COLLAPSE_TOOL_DOMAIN, &(t1, arguments, output, true)).ok()
        }
        _ => None,
    }
}
