//! Pure Sans-I/O `vercel-labs/emulate`-compatible GitHub REST simulator.
//!
//! Zero HTTP framework coupling: callers pass [`SimRequest`] into [`GitHubSim::handle`]
//! and receive a deterministic [`SimResponse`]. Supports RFC 5988 `Link` pagination,
//! rate-limit headers, `strict_scopes` auth, real precomputed git patches on
//! `/pulls/:n/files` and `Accept: application/vnd.github.diff`, `/_emulate/*` control
//! plane, strict ISO-8601 temporal cutoffs, and canonical `state_hash()`.

mod checks;
mod control;
mod issues;
mod pulls;
mod router;
mod store;

use std::collections::BTreeMap;

use eval_core::keys::{ContentHash, sha256_bytes, sha256_json};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{EmulateConfig, SimConfigError, TokenGrant};
use crate::time::{TimeError, format_iso8601_utc, parse_iso8601_ms};

/// Errors produced when constructing or reconfiguring [`GitHubSim`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SimError {
    #[error("configuration error: {0}")]
    Config(#[from] SimConfigError),
    #[error("timestamp error: {0}")]
    Time(#[from] TimeError),
    #[error("serialization error: {0}")]
    Serialization(String),
}

/// HTTP verb accepted by the Sans-I/O simulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum HttpMethod {
    Get,
    Post,
    Patch,
    Put,
    Delete,
}

/// Framework-agnostic HTTP request passed into [`GitHubSim::handle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRequest {
    pub method: HttpMethod,
    pub path: String,
    #[serde(default)]
    pub query: BTreeMap<String, String>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub body: Option<Vec<u8>>,
}

/// Framework-agnostic HTTP response returned by [`GitHubSim::handle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

/// Simulated GitHub user object serialized in REST responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimUser {
    pub id: u64,
    pub login: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
}

/// Simulated repository stored inside [`GitHubSim`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRepo {
    pub id: u64,
    pub owner: String,
    pub name: String,
    pub full_name: String,
    pub description: Option<String>,
    pub private: bool,
    pub default_branch: String,
    pub branches: BTreeMap<String, String>,
    pub files: BTreeMap<String, String>,
    pub next_number: u64,
    pub issues: BTreeMap<u64, SimIssue>,
    pub pulls: BTreeMap<u64, SimPull>,
    pub comments: Vec<SimComment>,
    pub reviews: Vec<SimReview>,
    pub check_runs: BTreeMap<u64, SimCheckRun>,
}

/// Simulated GitHub issue record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimIssue {
    pub id: u64,
    pub number: u64,
    pub title: String,
    pub body: String,
    pub state: String,
    pub user: String,
    pub labels: Vec<String>,
    pub assignees: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
    pub closed_at: Option<String>,
}

/// Simulated pull request file diff entry carrying a real precomputed git patch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimPullFile {
    pub sha: String,
    pub filename: String,
    pub status: String,
    pub additions: u32,
    pub deletions: u32,
    pub changes: u32,
    pub patch: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_filename: Option<String>,
}

/// Simulated pull request record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimPull {
    pub id: u64,
    pub number: u64,
    pub title: String,
    pub body: String,
    pub state: String,
    pub draft: bool,
    pub user: String,
    pub head_ref: String,
    pub head_sha: String,
    pub base_ref: String,
    pub base_sha: String,
    pub labels: Vec<String>,
    pub files: Vec<SimPullFile>,
    pub created_at: String,
    pub updated_at: String,
    pub closed_at: Option<String>,
    pub merged_at: Option<String>,
}

/// Simulated issue or pull-request review comment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimComment {
    pub id: u64,
    pub issue_number: u64,
    pub is_pull_review_comment: bool,
    pub user: String,
    pub body: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit_id: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// Simulated pull request review record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimReview {
    pub id: u64,
    pub pull_number: u64,
    pub user: String,
    pub body: String,
    pub state: String,
    pub commit_id: String,
    pub submitted_at: String,
}

/// Simulated GitHub Check Run record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimCheckRun {
    pub id: u64,
    pub name: String,
    pub head_sha: String,
    pub status: String,
    pub conclusion: Option<String>,
    pub summary: Option<String>,
    pub started_at: String,
    pub completed_at: Option<String>,
}

/// Serializable mutable state snapshot returned by `GET /_emulate/snapshot`
/// and accepted by `POST /_emulate/restore`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimSnapshot {
    pub logical_clock_ms: i64,
    pub next_global_id: u64,
    pub users: BTreeMap<String, SimUser>,
    pub repos: BTreeMap<String, SimRepo>,
    pub rate_used: BTreeMap<String, u32>,
    pub state_hash: ContentHash,
}

/// Pure Sans-I/O GitHub REST state machine.
#[derive(Debug, Clone)]
pub struct GitHubSim {
    initial_config: EmulateConfig,
    base_url: String,
    strict_scopes: bool,
    rate_limit: u32,
    tokens: BTreeMap<String, TokenGrant>,
    cutoff_iso: Option<String>,
    cutoff_ms: Option<i64>,
    logical_clock_ms: i64,
    next_global_id: u64,
    users: BTreeMap<String, SimUser>,
    repos: BTreeMap<String, SimRepo>,
    rate_used: BTreeMap<String, u32>,
}

#[derive(Debug, Clone)]
struct AuthContext {
    principal: String,
    rate_key: String,
    scopes: Vec<String>,
    authenticated: bool,
}

#[derive(Debug, Clone, Copy)]
struct Pagination {
    page: usize,
    per_page: usize,
}

const DEFAULT_CLOCK_MS: i64 = 1_767_225_600_000; // 2026-01-01T00:00:00Z
const CLOCK_STEP_MS: i64 = 1_000;
const RATE_RESET_EPOCH_SECS: i64 = 1_893_456_000;
const DEFAULT_PER_PAGE: usize = 30;
const MAX_PER_PAGE: usize = 100;
const GITHUB_DOCS_URL: &str = "https://docs.github.com/rest";
const STATE_HASH_DOMAIN: &str = "corbits.eval.sim.github.state.v1";
const UPPER_HEX: &[u8; 16] = b"0123456789ABCDEF";

impl SimRequest {
    /// Creates a GET request, splitting any inline query string into `query`.
    #[must_use]
    pub fn get(path: impl Into<String>) -> Self {
        Self::new(HttpMethod::Get, path)
    }

    /// Creates a POST request.
    #[must_use]
    pub fn post(path: impl Into<String>) -> Self {
        Self::new(HttpMethod::Post, path)
    }

    /// Creates a PATCH request.
    #[must_use]
    pub fn patch(path: impl Into<String>) -> Self {
        Self::new(HttpMethod::Patch, path)
    }

    /// Creates a request for an explicit [`HttpMethod`].
    #[must_use]
    pub fn new(method: HttpMethod, path: impl Into<String>) -> Self {
        let raw = path.into();
        let (clean_path, query) = split_path_and_query(&raw);
        Self {
            method,
            path: clean_path,
            query,
            headers: BTreeMap::new(),
            body: None,
        }
    }

    /// Inserts a request header.
    #[must_use]
    pub fn with_header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(key.into(), value.into());
        self
    }

    /// Inserts a `Bearer` authorization header.
    #[must_use]
    pub fn with_bearer(self, token: &str) -> Self {
        self.with_header("Authorization", format!("Bearer {token}"))
    }

    /// Inserts a query parameter.
    #[must_use]
    pub fn with_query(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.query.insert(key.into(), value.into());
        self
    }

    /// Serializes a JSON request body and sets `Content-Type: application/json`.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if serialization fails.
    pub fn with_json<T: Serialize>(mut self, value: &T) -> Result<Self, serde_json::Error> {
        self.body = Some(serde_json::to_vec(value)?);
        self.headers
            .insert("Content-Type".to_owned(), "application/json".to_owned());
        Ok(self)
    }
}

impl SimResponse {
    /// Decodes the response body as JSON.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if decoding fails.
    pub fn json<T: for<'de> Deserialize<'de>>(&self) -> Result<T, serde_json::Error> {
        serde_json::from_slice(&self.body)
    }

    /// Decodes the response body as UTF-8 text.
    ///
    /// # Errors
    /// Returns [`std::string::FromUtf8Error`] if the body is not valid UTF-8.
    pub fn text(&self) -> Result<String, std::string::FromUtf8Error> {
        String::from_utf8(self.body.clone())
    }

    /// Performs a case-insensitive header lookup.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

impl GitHubSim {
    /// Constructs a new [`GitHubSim`] seeded from an [`EmulateConfig`].
    ///
    /// # Errors
    /// Returns [`SimError`] if any seeded repository coordinates or cutoff timestamps are invalid.
    pub fn from_config(config: EmulateConfig) -> Result<Self, SimError> {
        let cutoff_ms = match config.cutoff.as_deref() {
            Some(ts) => Some(parse_iso8601_ms(ts)?),
            None => None,
        };
        let mut sim = Self {
            base_url: config.base_url.clone(),
            strict_scopes: config.strict_scopes,
            rate_limit: config.rate_limit,
            tokens: config.tokens.clone(),
            cutoff_iso: config.cutoff.clone(),
            cutoff_ms,
            logical_clock_ms: DEFAULT_CLOCK_MS,
            next_global_id: 1,
            users: BTreeMap::new(),
            repos: BTreeMap::new(),
            rate_used: BTreeMap::new(),
            initial_config: config,
        };
        sim.seed_from_initial()?;
        Ok(sim)
    }

    /// Applies or clears the temporal cutoff (`--cutoff <ISO-8601>`).
    ///
    /// When `None`, the simulator behaves identically to `emulate`. When `Some`,
    /// hides entities created/submitted at or after `cutoff` and reopens entities
    /// closed at or after `cutoff`.
    ///
    /// # Errors
    /// Returns [`SimError::Time`] if the ISO-8601 timestamp is invalid.
    pub fn set_cutoff(&mut self, cutoff: Option<String>) -> Result<(), SimError> {
        self.cutoff_ms = match cutoff.as_deref() {
            Some(ts) => Some(parse_iso8601_ms(ts)?),
            None => None,
        };
        self.cutoff_iso = cutoff;
        Ok(())
    }

    /// Builder-style variant of [`Self::set_cutoff`].
    ///
    /// # Errors
    /// Returns [`SimError::Time`] if the ISO-8601 timestamp is invalid.
    pub fn with_cutoff(mut self, cutoff: Option<String>) -> Result<Self, SimError> {
        self.set_cutoff(cutoff)?;
        Ok(self)
    }

    /// Overrides the deterministic logical clock (Unix epoch milliseconds).
    pub const fn set_clock_ms(&mut self, unix_ms: i64) {
        self.logical_clock_ms = unix_ms;
    }

    /// Resets mutable repository and rate-limit state back to the initial seeded config.
    ///
    /// # Errors
    /// Returns [`SimError`] if re-seeding fails.
    pub fn reset(&mut self) -> Result<(), SimError> {
        self.logical_clock_ms = DEFAULT_CLOCK_MS;
        self.next_global_id = 1;
        self.users.clear();
        self.repos.clear();
        self.rate_used.clear();
        self.seed_from_initial()
    }

    /// Captures a complete serializable snapshot of the simulator state.
    #[must_use]
    pub fn snapshot(&self) -> SimSnapshot {
        SimSnapshot {
            logical_clock_ms: self.logical_clock_ms,
            next_global_id: self.next_global_id,
            users: self.users.clone(),
            repos: self.repos.clone(),
            rate_used: self.rate_used.clone(),
            state_hash: self.state_hash(),
        }
    }

    /// Restores simulator state from a previously captured [`SimSnapshot`].
    pub fn restore(&mut self, snapshot: SimSnapshot) {
        self.logical_clock_ms = snapshot.logical_clock_ms;
        self.next_global_id = snapshot.next_global_id;
        self.users = snapshot.users;
        self.repos = snapshot.repos;
        self.rate_used = snapshot.rate_used;
    }

    /// Computes a canonical SHA-256 hash over all repository, branch, PR, issue, comment,
    /// review, and check-run state for deterministic verification.
    #[must_use]
    pub fn state_hash(&self) -> ContentHash {
        self.protected_state_hash(None)
    }

    /// Computes a canonical SHA-256 hash over all protected simulator state, optionally
    /// excluding a single target pull request `(owner, repo, pull_number)` so Gate 1
    /// collateral-damage checks detect unintended mutations anywhere else.
    #[must_use]
    pub fn protected_state_hash(&self, excluded_pr: Option<(&str, &str, u64)>) -> ContentHash {
        let excluded_key = excluded_pr.map(|(o, r, n)| (repo_key(o, r), n));
        let mut projected: BTreeMap<String, serde_json::Value> = BTreeMap::new();

        for (key, repo) in &self.repos {
            let mut cloned = repo.clone();
            if let Some((ref target_repo, pr_num)) = excluded_key
                && target_repo == key
            {
                cloned.pulls.remove(&pr_num);
                cloned
                    .comments
                    .retain(|comment| comment.issue_number != pr_num);
                cloned.reviews.retain(|review| review.pull_number != pr_num);
            }
            if let Ok(val) = serde_json::to_value(&cloned) {
                projected.insert(key.clone(), val);
            }
        }

        sha256_json(STATE_HASH_DOMAIN, &projected)
            .unwrap_or_else(|_| sha256_bytes(STATE_HASH_DOMAIN.as_bytes()))
    }

    /// Processes a single HTTP request against the pure in-memory GitHub state machine.
    pub fn handle(&mut self, req: SimRequest) -> SimResponse {
        let (clean_path, inline_query) = split_path_and_query(&req.path);
        let mut query = inline_query;
        for (k, v) in req.query {
            query.insert(k, v);
        }

        if clean_path.starts_with("/_emulate/") {
            return self.handle_control_plane(req.method, &clean_path, req.body.as_deref());
        }

        let auth = match self.authenticate(req.method, &req.headers) {
            Ok(ctx) => ctx,
            Err(resp) => return resp,
        };

        let used = self.rate_used.entry(auth.rate_key.clone()).or_insert(0);
        if *used >= self.rate_limit {
            let mut resp = error_response(403, "API rate limit exceeded");
            attach_rate_headers(&mut resp, self.rate_limit, *used);
            return resp;
        }
        *used = used.saturating_add(1);
        let current_used = *used;

        let mut resp = self.route_rest(
            req.method,
            &clean_path,
            &query,
            &req.headers,
            req.body.as_deref(),
            &auth,
        );
        attach_rate_headers(&mut resp, self.rate_limit, current_used);
        if auth.authenticated {
            resp.headers
                .insert("X-OAuth-Scopes".to_owned(), auth.scopes.join(", "));
        }
        resp
    }

    fn entity_visible(&self, repo: &SimRepo, number: u64) -> bool {
        if let Some(issue) = repo.issues.get(&number) {
            return timestamp_visible(&issue.created_at, self.cutoff_ms);
        }
        if let Some(pull) = repo.pulls.get(&number) {
            return timestamp_visible(&pull.created_at, self.cutoff_ms);
        }
        false
    }

    const fn alloc_id(&mut self) -> u64 {
        let id = self.next_global_id;
        self.next_global_id = self.next_global_id.saturating_add(1);
        id
    }

    fn tick_iso(&mut self) -> String {
        let ts = format_iso8601_utc(self.logical_clock_ms);
        self.logical_clock_ms = self.logical_clock_ms.saturating_add(CLOCK_STEP_MS);
        ts
    }
}

fn timestamp_visible(timestamp: &str, cutoff_ms: Option<i64>) -> bool {
    let Some(cutoff) = cutoff_ms else {
        return true;
    };
    parse_iso8601_ms(timestamp).is_ok_and(|ts| ts < cutoff)
}

fn parse_pagination(query: &BTreeMap<String, String>) -> Pagination {
    let page = query
        .get("page")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&p| p >= 1)
        .unwrap_or(1);
    let per_page = query
        .get("per_page")
        .and_then(|s| s.parse::<usize>().ok())
        .map_or(DEFAULT_PER_PAGE, |v| v.clamp(1, MAX_PER_PAGE));
    Pagination { page, per_page }
}

fn paginated_json_response(
    items: &[serde_json::Value],
    pag: Pagination,
    base_url: &str,
    path: &str,
    query: &BTreeMap<String, String>,
) -> SimResponse {
    let (slice, link) = slice_page(items, pag, base_url, path, query);
    let mut resp = json_response(200, &slice);
    if let Some(link_header) = link {
        resp.headers.insert("Link".to_owned(), link_header);
    }
    resp
}

fn slice_page(
    items: &[serde_json::Value],
    pag: Pagination,
    base_url: &str,
    path: &str,
    query: &BTreeMap<String, String>,
) -> (Vec<serde_json::Value>, Option<String>) {
    let total = items.len();
    let total_pages = total.div_ceil(pag.per_page).max(1);
    let start = pag.page.saturating_sub(1).saturating_mul(pag.per_page);
    let end = start.saturating_add(pag.per_page).min(total);
    let slice = if start < total {
        items.get(start..end).unwrap_or_default().to_vec()
    } else {
        Vec::new()
    };

    if total_pages <= 1 {
        return (slice, None);
    }

    let mut links = Vec::new();
    if pag.page < total_pages {
        links.push(format!(
            "<{}>; rel=\"next\"",
            build_page_url(
                base_url,
                path,
                query,
                pag.page.saturating_add(1),
                pag.per_page,
            )
        ));
        links.push(format!(
            "<{}>; rel=\"last\"",
            build_page_url(base_url, path, query, total_pages, pag.per_page)
        ));
    }
    if pag.page > 1 {
        links.push(format!(
            "<{}>; rel=\"first\"",
            build_page_url(base_url, path, query, 1, pag.per_page)
        ));
        links.push(format!(
            "<{}>; rel=\"prev\"",
            build_page_url(
                base_url,
                path,
                query,
                pag.page.saturating_sub(1),
                pag.per_page,
            )
        ));
    }

    let header = if links.is_empty() {
        None
    } else {
        Some(links.join(", "))
    };
    (slice, header)
}

fn build_page_url(
    base_url: &str,
    path: &str,
    query: &BTreeMap<String, String>,
    page: usize,
    per_page: usize,
) -> String {
    let mut params = query.clone();
    params.insert("page".to_owned(), page.to_string());
    params.insert("per_page".to_owned(), per_page.to_string());
    let qs: Vec<String> = params
        .into_iter()
        .map(|(k, v)| {
            format!(
                "{}={}",
                percent_encode_query_component(&k),
                percent_encode_query_component(&v)
            )
        })
        .collect();
    format!("{base_url}{path}?{}", qs.join("&"))
}

fn percent_encode_query_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push('%');
            let hi = usize::from(byte >> 4);
            let lo = usize::from(byte & 0x0f);
            if let Some(&ch) = UPPER_HEX.get(hi) {
                out.push(char::from(ch));
            }
            if let Some(&ch) = UPPER_HEX.get(lo) {
                out.push(char::from(ch));
            }
        }
    }
    out
}

fn split_path_and_query(raw: &str) -> (String, BTreeMap<String, String>) {
    let mut query = BTreeMap::new();
    let Some((path, qs)) = raw.split_once('?') else {
        return (raw.to_owned(), query);
    };
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        match pair.split_once('=') {
            Some((k, v)) => {
                query.insert(percent_decode_basic(k), percent_decode_basic(v));
            }
            None => {
                query.insert(percent_decode_basic(pair), String::new());
            }
        }
    }
    (path.to_owned(), query)
}

fn percent_decode_basic(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0usize;
    while let Some(&b) = bytes.get(idx) {
        if b == b'+' {
            out.push(b' ');
            idx = idx.saturating_add(1);
            continue;
        }
        if b == b'%'
            && let (Some(&hi), Some(&lo)) = (
                bytes.get(idx.saturating_add(1)),
                bytes.get(idx.saturating_add(2)),
            )
            && let (Some(h), Some(l)) = (hex_nibble(hi), hex_nibble(lo))
        {
            out.push((h << 4) | l);
            idx = idx.saturating_add(3);
            continue;
        }
        out.push(b);
        idx = idx.saturating_add(1);
    }
    String::from_utf8(out).unwrap_or_else(|_| input.to_owned())
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b.saturating_sub(b'0')),
        b'a'..=b'f' => Some(b.saturating_sub(b'a').saturating_add(10)),
        b'A'..=b'F' => Some(b.saturating_sub(b'A').saturating_add(10)),
        _ => None,
    }
}

fn repo_key(owner: &str, name: &str) -> String {
    format!(
        "{}/{}",
        owner.to_ascii_lowercase(),
        name.to_ascii_lowercase()
    )
}

fn synthetic_sha(seed: &str) -> String {
    let full = sha256_bytes(seed.as_bytes());
    full.as_str().get(..40).unwrap_or(full.as_str()).to_owned()
}

fn lookup_header<'a>(headers: &'a BTreeMap<String, String>, name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn parse_json_body<T: for<'de> Deserialize<'de>>(body: Option<&[u8]>) -> Option<T> {
    let raw = body?;
    serde_json::from_slice(raw).ok()
}

fn attach_rate_headers(resp: &mut SimResponse, limit: u32, used: u32) {
    let remaining = limit.saturating_sub(used);
    resp.headers
        .insert("X-RateLimit-Limit".to_owned(), limit.to_string());
    resp.headers
        .insert("X-RateLimit-Remaining".to_owned(), remaining.to_string());
    resp.headers
        .insert("X-RateLimit-Used".to_owned(), used.to_string());
    resp.headers.insert(
        "X-RateLimit-Reset".to_owned(),
        RATE_RESET_EPOCH_SECS.to_string(),
    );
}

fn json_response<T: Serialize>(status: u16, value: &T) -> SimResponse {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    let mut headers = BTreeMap::new();
    headers.insert(
        "Content-Type".to_owned(),
        "application/json; charset=utf-8".to_owned(),
    );
    SimResponse {
        status,
        headers,
        body,
    }
}

fn error_response(status: u16, message: &str) -> SimResponse {
    json_response(
        status,
        &serde_json::json!({
            "message": message,
            "documentation_url": GITHUB_DOCS_URL,
        }),
    )
}
