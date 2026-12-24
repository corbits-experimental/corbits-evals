//! `vercel-labs/emulate`-compatible YAML and JSON configuration loader.
//!
//! Supports both flat (`tokens` + `github`) and structured (`services.github`)
//! layouts, default tokens, and declarative issues, pulls, comments, reviews,
//! and real patches.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned while loading or normalizing an emulate configuration.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SimConfigError {
    #[error("failed to parse YAML emulate config: {0}")]
    Yaml(String),
    #[error("failed to parse JSON emulate config: {0}")]
    Json(String),
    #[error("invalid repository reference '{0}'; expected 'owner/name'")]
    InvalidRepoRef(String),
}

/// Token grant mapping a bearer/token secret to a simulated GitHub user and OAuth scopes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenGrant {
    pub user: String,
    #[serde(default)]
    pub scopes: Vec<String>,
}

/// Token map entry format supporting both map (`{ tok: { user, scopes } }`) and list styles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TokensInput {
    Map(BTreeMap<String, TokenGrant>),
    List(Vec<TokenListItem>),
}

/// List item representation for token configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenListItem {
    pub token: String,
    pub user: String,
    #[serde(default)]
    pub scopes: Vec<String>,
}

/// Seeded GitHub user record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserSeed {
    pub login: String,
    #[serde(default)]
    pub id: Option<u64>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub email: Option<String>,
}

/// Seeded GitHub organization record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrgSeed {
    pub login: String,
    #[serde(default)]
    pub id: Option<u64>,
    #[serde(default)]
    pub description: Option<String>,
}

/// Seeded GitHub repository record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoSeed {
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, alias = "fullName", alias = "full_name")]
    pub full_name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub private: bool,
    #[serde(
        default = "default_branch_name",
        alias = "defaultBranch",
        alias = "default_branch"
    )]
    pub default_branch: String,
    #[serde(default)]
    pub branches: BTreeMap<String, String>,
    #[serde(default)]
    pub files: BTreeMap<String, String>,
}

/// Seeded GitHub issue record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IssueSeed {
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub number: Option<u64>,
    pub title: String,
    #[serde(default)]
    pub body: String,
    #[serde(default = "default_open_state")]
    pub state: String,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub assignees: Vec<String>,
    #[serde(default, alias = "createdAt")]
    pub created_at: Option<String>,
    #[serde(default, alias = "updatedAt")]
    pub updated_at: Option<String>,
    #[serde(default, alias = "closedAt")]
    pub closed_at: Option<String>,
}

/// Seeded precomputed git diff file entry for a pull request (real patches, never stubs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PullFileSeed {
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, alias = "pullNumber")]
    pub pull_number: Option<u64>,
    pub filename: String,
    #[serde(default = "default_modified_status")]
    pub status: String,
    #[serde(default)]
    pub additions: u32,
    #[serde(default)]
    pub deletions: u32,
    #[serde(default)]
    pub changes: Option<u32>,
    #[serde(default)]
    pub patch: String,
    #[serde(default)]
    pub sha: Option<String>,
    #[serde(default, alias = "previousFilename")]
    pub previous_filename: Option<String>,
}

/// Seeded pull request record supporting inline or top-level real git patches, comments, and reviews.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PullSeed {
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub number: Option<u64>,
    pub title: String,
    #[serde(default)]
    pub body: String,
    #[serde(default = "default_open_state")]
    pub state: String,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default = "default_head_ref")]
    pub head: String,
    #[serde(default = "default_branch_name")]
    pub base: String,
    #[serde(default, alias = "headSha")]
    pub head_sha: Option<String>,
    #[serde(default, alias = "baseSha")]
    pub base_sha: Option<String>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub files: Vec<PullFileSeed>,
    #[serde(default)]
    pub comments: Vec<CommentSeed>,
    #[serde(default)]
    pub reviews: Vec<ReviewSeed>,
    #[serde(default, alias = "createdAt")]
    pub created_at: Option<String>,
    #[serde(default, alias = "updatedAt")]
    pub updated_at: Option<String>,
    #[serde(default, alias = "closedAt")]
    pub closed_at: Option<String>,
    #[serde(default, alias = "mergedAt")]
    pub merged_at: Option<String>,
}

/// Seeded issue or pull-request comment record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommentSeed {
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(
        default,
        alias = "issueNumber",
        alias = "pullNumber",
        alias = "pull_number"
    )]
    pub issue_number: Option<u64>,
    #[serde(default)]
    pub user: Option<String>,
    pub body: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub line: Option<u32>,
    #[serde(default, alias = "commitId")]
    pub commit_id: Option<String>,
    #[serde(default, alias = "createdAt")]
    pub created_at: Option<String>,
    #[serde(default, alias = "updatedAt")]
    pub updated_at: Option<String>,
}

/// Seeded pull request review record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewSeed {
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, alias = "pullNumber")]
    pub pull_number: Option<u64>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub body: String,
    #[serde(default = "default_review_state")]
    pub state: String,
    #[serde(default, alias = "commitId")]
    pub commit_id: Option<String>,
    #[serde(
        default,
        alias = "submittedAt",
        alias = "createdAt",
        alias = "created_at"
    )]
    pub submitted_at: Option<String>,
}

/// Seeded commit check-run record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckRunSeed {
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub owner: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    pub check_name: String,
    #[serde(alias = "headSha")]
    pub head_sha: String,
    #[serde(default = "default_check_status")]
    pub status: String,
    #[serde(default)]
    pub conclusion: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
}

/// GitHub emulator seed block (works both under top-level `github:` and `services.github.seed:`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GitHubSeed {
    #[serde(default, alias = "strictScopes")]
    pub strict_scopes: bool,
    #[serde(default, alias = "rateLimit")]
    pub rate_limit: Option<u32>,
    #[serde(default)]
    pub tokens: Option<TokensInput>,
    #[serde(default)]
    pub users: Vec<UserSeed>,
    #[serde(default)]
    pub organizations: Vec<OrgSeed>,
    #[serde(default)]
    pub repositories: Vec<RepoSeed>,
    #[serde(default)]
    pub issues: Vec<IssueSeed>,
    #[serde(default)]
    pub pulls: Vec<PullSeed>,
    #[serde(default)]
    pub comments: Vec<CommentSeed>,
    #[serde(default)]
    pub reviews: Vec<ReviewSeed>,
    #[serde(default)]
    pub files: Vec<PullFileSeed>,
    #[serde(default, alias = "checkRuns")]
    pub check_runs: Vec<CheckRunSeed>,
}

/// Structured `services.github` block used by `vercel-labs/emulate`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GitHubServiceBlock {
    #[serde(default)]
    pub emulator: Option<String>,
    #[serde(default)]
    pub port: Option<u16>,
    #[serde(default, alias = "baseUrl")]
    pub base_url: Option<String>,
    #[serde(default, alias = "strictScopes")]
    pub strict_scopes: Option<bool>,
    #[serde(default, alias = "rateLimit")]
    pub rate_limit: Option<u32>,
    #[serde(default)]
    pub seed: Option<GitHubSeed>,
}

/// Structured `services` container.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ServicesBlock {
    #[serde(default)]
    pub github: Option<GitHubServiceBlock>,
}

/// Raw configuration supporting both flat and structured `vercel-labs/emulate` layouts.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RawEmulateConfig {
    #[serde(default)]
    pub tokens: Option<TokensInput>,
    #[serde(default, alias = "baseUrl")]
    pub base_url: Option<String>,
    #[serde(default)]
    pub cutoff: Option<String>,
    #[serde(default)]
    pub github: Option<GitHubSeed>,
    #[serde(default)]
    pub services: Option<ServicesBlock>,
}

/// Normalized configuration consumed by [`crate::github::GitHubSim`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmulateConfig {
    pub base_url: String,
    pub port: u16,
    pub strict_scopes: bool,
    pub rate_limit: u32,
    pub cutoff: Option<String>,
    pub tokens: BTreeMap<String, TokenGrant>,
    pub seed: GitHubSeed,
}

/// Default admin token matching `vercel-labs/emulate` `DEFAULT_TOKENS`.
pub const DEFAULT_ADMIN_TOKEN: &str = "test_token_admin";

/// Default regular user token matching `vercel-labs/emulate` `DEFAULT_TOKENS`.
pub const DEFAULT_USER1_TOKEN: &str = "test_token_user1";

/// Default simulated GitHub REST API rate limit per hour.
pub const DEFAULT_RATE_LIMIT: u32 = 5_000;

/// Default emulator base URL used for RFC 5988 `Link` headers.
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:4000";

/// Default emulator port.
pub const DEFAULT_PORT: u16 = 4000;

impl Default for EmulateConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_owned(),
            port: DEFAULT_PORT,
            strict_scopes: false,
            rate_limit: DEFAULT_RATE_LIMIT,
            cutoff: None,
            tokens: default_tokens(),
            seed: GitHubSeed::default(),
        }
    }
}

/// Returns the built-in `DEFAULT_TOKENS` (`test_token_admin` and `test_token_user1`).
#[must_use]
pub fn default_tokens() -> BTreeMap<String, TokenGrant> {
    let mut tokens = BTreeMap::new();
    tokens.insert(
        DEFAULT_ADMIN_TOKEN.to_owned(),
        TokenGrant {
            user: "admin".to_owned(),
            scopes: vec![
                "repo".to_owned(),
                "admin:org".to_owned(),
                "workflow".to_owned(),
                "write:packages".to_owned(),
                "read:user".to_owned(),
            ],
        },
    );
    tokens.insert(
        DEFAULT_USER1_TOKEN.to_owned(),
        TokenGrant {
            user: "user1".to_owned(),
            scopes: vec!["repo".to_owned(), "read:user".to_owned()],
        },
    );
    tokens
}

/// Parses a YAML `emulate` configuration (flat or structured `services.github` layout).
///
/// # Errors
/// Returns [`SimConfigError::Yaml`] if YAML deserialization fails.
pub fn load_config_yaml(raw: &str) -> Result<EmulateConfig, SimConfigError> {
    let parsed: RawEmulateConfig =
        serde_yml::from_str(raw).map_err(|err| SimConfigError::Yaml(err.to_string()))?;
    Ok(normalize_config(parsed))
}

/// Parses a JSON `emulate` configuration (flat or structured `services.github` layout).
///
/// # Errors
/// Returns [`SimConfigError::Json`] if JSON deserialization fails.
pub fn load_config_json(raw: &str) -> Result<EmulateConfig, SimConfigError> {
    let parsed: RawEmulateConfig =
        serde_json::from_str(raw).map_err(|err| SimConfigError::Json(err.to_string()))?;
    Ok(normalize_config(parsed))
}

/// Parses either JSON (when trimmed input begins with `{`) or YAML automatically.
///
/// # Errors
/// Returns [`SimConfigError`] if parsing fails.
pub fn load_config_auto(raw: &str) -> Result<EmulateConfig, SimConfigError> {
    if raw.trim_start().starts_with('{') {
        return load_config_json(raw);
    }
    load_config_yaml(raw)
}

/// Resolves `(owner, name)` from either `repo: "owner/name"` or explicit `owner`/`name` fields.
///
/// # Errors
/// Returns [`SimConfigError::InvalidRepoRef`] if no valid repository coordinates exist.
pub fn resolve_repo_coords(
    repo: Option<&str>,
    owner: Option<&str>,
    name: Option<&str>,
) -> Result<(String, String), SimConfigError> {
    if let Some(full) = repo {
        let Some((o, n)) = full.split_once('/') else {
            return Err(SimConfigError::InvalidRepoRef(full.to_owned()));
        };
        if o.is_empty() || n.is_empty() || n.contains('/') {
            return Err(SimConfigError::InvalidRepoRef(full.to_owned()));
        }
        return Ok((o.to_owned(), n.to_owned()));
    }
    match (owner, name) {
        (Some(o), Some(n)) if !o.is_empty() && !n.is_empty() => Ok((o.to_owned(), n.to_owned())),
        _ => Err(SimConfigError::InvalidRepoRef(
            "<missing repo or owner/name>".to_owned(),
        )),
    }
}

fn normalize_config(raw: RawEmulateConfig) -> EmulateConfig {
    let mut tokens = default_tokens();
    if let Some(top_tokens) = raw.tokens {
        merge_tokens(&mut tokens, top_tokens);
    }

    let service_block = raw.services.and_then(|s| s.github);
    let port = service_block
        .as_ref()
        .and_then(|s| s.port)
        .unwrap_or(DEFAULT_PORT);
    let base_url = service_block
        .as_ref()
        .and_then(|s| s.base_url.clone())
        .or(raw.base_url)
        .unwrap_or_else(|| format!("http://127.0.0.1:{port}"));

    let mut seed = raw.github.unwrap_or_default();
    let mut strict_scopes = seed.strict_scopes;
    let mut rate_limit = seed.rate_limit.unwrap_or(DEFAULT_RATE_LIMIT);

    if let Some(svc) = service_block {
        if let Some(strict) = svc.strict_scopes {
            strict_scopes = strict;
        }
        if let Some(limit) = svc.rate_limit {
            rate_limit = limit;
        }
        if let Some(svc_seed) = svc.seed {
            if svc_seed.strict_scopes {
                strict_scopes = true;
            }
            if let Some(limit) = svc_seed.rate_limit {
                rate_limit = limit;
            }
            merge_seed(&mut seed, svc_seed);
        }
    }

    if let Some(seed_tokens) = seed.tokens.take() {
        merge_tokens(&mut tokens, seed_tokens);
    }

    EmulateConfig {
        base_url: base_url.trim_end_matches('/').to_owned(),
        port,
        strict_scopes,
        rate_limit,
        cutoff: raw.cutoff,
        tokens,
        seed,
    }
}

fn merge_tokens(target: &mut BTreeMap<String, TokenGrant>, incoming: TokensInput) {
    match incoming {
        TokensInput::Map(map) => {
            for (token, grant) in map {
                target.insert(token, grant);
            }
        }
        TokensInput::List(list) => {
            for item in list {
                target.insert(
                    item.token,
                    TokenGrant {
                        user: item.user,
                        scopes: item.scopes,
                    },
                );
            }
        }
    }
}

fn merge_seed(target: &mut GitHubSeed, extra: GitHubSeed) {
    if extra.tokens.is_some() {
        target.tokens = extra.tokens;
    }
    target.users.extend(extra.users);
    target.organizations.extend(extra.organizations);
    target.repositories.extend(extra.repositories);
    target.issues.extend(extra.issues);
    target.pulls.extend(extra.pulls);
    target.comments.extend(extra.comments);
    target.reviews.extend(extra.reviews);
    target.files.extend(extra.files);
    target.check_runs.extend(extra.check_runs);
}

fn default_branch_name() -> String {
    "main".to_owned()
}

fn default_head_ref() -> String {
    "feature".to_owned()
}

fn default_open_state() -> String {
    "open".to_owned()
}

fn default_modified_status() -> String {
    "modified".to_owned()
}

fn default_review_state() -> String {
    "COMMENTED".to_owned()
}

fn default_check_status() -> String {
    "queued".to_owned()
}
