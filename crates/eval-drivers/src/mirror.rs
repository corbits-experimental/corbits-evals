//! Safe `--dry-run`-by-default GitHub `SaaS` mirror planner with strict sandbox-org
//! confirmation guards, private-first defaults, Actions disabled, `#1..#M` remapping,
//! and `@mention` neutralization.

use std::collections::BTreeMap;

use eval_sim::config::GitHubSeed;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised when mirror apply guards or seed inputs are invalid.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MirrorError {
    #[error("apply refused: --org <sandbox-org> must be specified and non-empty")]
    MissingSandboxOrg,
    #[error(
        "apply refused: --confirm-sandbox-org must exactly match --org '{expected}', got '{got}'"
    )]
    ConfirmOrgMismatch { expected: String, got: String },
    #[error("sandbox org '{0}' contains invalid characters")]
    InvalidOrgName(String),
}

/// Mirror execution options (`dry_run` is always safe by default).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirrorOptions {
    pub apply: bool,
    pub sandbox_org: String,
    pub confirm_sandbox_org: Option<String>,
    pub private_repos: bool,
    pub disable_actions: bool,
}

/// Planned mirrored repository configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedRepoMirror {
    pub source_repo: String,
    pub target_repo: String,
    pub private: bool,
    pub actions_enabled: bool,
    pub number_remap: BTreeMap<u64, u64>,
    pub neutralized_mentions: usize,
}

/// Deterministic dry-run or guarded apply plan for mirroring a GitHub seed into a sandbox org.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirrorPlan {
    pub dry_run: bool,
    pub sandbox_org: String,
    pub repos: Vec<PlannedRepoMirror>,
    pub total_items_remapped: usize,
    pub total_mentions_neutralized: usize,
}

impl Default for MirrorOptions {
    fn default() -> Self {
        Self {
            apply: false,
            sandbox_org: "corbits-eval-sandbox".to_owned(),
            confirm_sandbox_org: None,
            private_repos: true,
            disable_actions: true,
        }
    }
}

/// Validates that `--apply` is only allowed when `--confirm-sandbox-org` matches `--org`.
///
/// # Errors
/// Returns [`MirrorError`] if the org name is invalid or confirmation does not match.
pub fn validate_apply_guard(options: &MirrorOptions) -> Result<(), MirrorError> {
    let org = options.sandbox_org.trim();
    if org.is_empty() {
        return Err(MirrorError::MissingSandboxOrg);
    }
    let valid_org = org
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    if !valid_org {
        return Err(MirrorError::InvalidOrgName(org.to_owned()));
    }
    if !options.apply {
        return Ok(());
    }
    let confirmed = options.confirm_sandbox_org.as_deref().unwrap_or("");
    if confirmed != org {
        return Err(MirrorError::ConfirmOrgMismatch {
            expected: org.to_owned(),
            got: confirmed.to_owned(),
        });
    }
    Ok(())
}

/// Builds a deterministic, safe [`MirrorPlan`] from a [`GitHubSeed`].
///
/// Enforces private-first creation, disabled GitHub Actions, sequential `#1..#M` remapping,
/// and `@mention` neutralization across all issue, PR, comment, and review bodies.
///
/// # Errors
/// Returns [`MirrorError`] if apply safety guards fail.
pub fn plan_mirror(seed: &GitHubSeed, options: &MirrorOptions) -> Result<MirrorPlan, MirrorError> {
    validate_apply_guard(options)?;

    let mut repos = Vec::with_capacity(seed.repositories.len());
    let mut total_items_remapped = 0usize;
    let mut total_mentions_neutralized = 0usize;

    for repo in &seed.repositories {
        let source_repo = repo.full_name.clone().unwrap_or_else(|| {
            let owner = repo.owner.as_deref().unwrap_or("unknown");
            let name = repo.name.as_deref().unwrap_or("repo");
            format!("{owner}/{name}")
        });
        let slug = source_repo.replace('/', "__");
        let target_repo = format!("{}/{slug}", options.sandbox_org);

        let mut source_numbers: Vec<u64> = Vec::new();
        let mut mentions = 0usize;

        for issue in &seed.issues {
            if matches_repo(
                issue.repo.as_deref(),
                issue.owner.as_deref(),
                issue.name.as_deref(),
                &source_repo,
            ) {
                if let Some(num) = issue.number {
                    source_numbers.push(num);
                }
                let (_, count) = neutralize_mentions(&issue.body);
                mentions = mentions.saturating_add(count);
            }
        }
        for pull in &seed.pulls {
            if matches_repo(
                pull.repo.as_deref(),
                pull.owner.as_deref(),
                pull.name.as_deref(),
                &source_repo,
            ) {
                if let Some(num) = pull.number {
                    source_numbers.push(num);
                }
                let (_, count) = neutralize_mentions(&pull.body);
                mentions = mentions.saturating_add(count);
                for comment in &pull.comments {
                    let (_, c) = neutralize_mentions(&comment.body);
                    mentions = mentions.saturating_add(c);
                }
                for review in &pull.reviews {
                    let (_, c) = neutralize_mentions(&review.body);
                    mentions = mentions.saturating_add(c);
                }
            }
        }
        for comment in &seed.comments {
            if matches_repo(
                comment.repo.as_deref(),
                comment.owner.as_deref(),
                comment.name.as_deref(),
                &source_repo,
            ) {
                let (_, count) = neutralize_mentions(&comment.body);
                mentions = mentions.saturating_add(count);
            }
        }
        for review in &seed.reviews {
            if matches_repo(
                review.repo.as_deref(),
                review.owner.as_deref(),
                review.name.as_deref(),
                &source_repo,
            ) {
                let (_, count) = neutralize_mentions(&review.body);
                mentions = mentions.saturating_add(count);
            }
        }

        source_numbers.sort_unstable();
        source_numbers.dedup();
        let mut number_remap = BTreeMap::new();
        for (idx, original) in source_numbers.iter().enumerate() {
            let mapped = u64::try_from(idx).unwrap_or(u64::MAX).saturating_add(1);
            number_remap.insert(*original, mapped);
        }

        total_items_remapped = total_items_remapped.saturating_add(number_remap.len());
        total_mentions_neutralized = total_mentions_neutralized.saturating_add(mentions);

        repos.push(PlannedRepoMirror {
            source_repo,
            target_repo,
            private: options.private_repos,
            actions_enabled: !options.disable_actions,
            number_remap,
            neutralized_mentions: mentions,
        });
    }

    Ok(MirrorPlan {
        dry_run: !options.apply,
        sandbox_org: options.sandbox_org.clone(),
        repos,
        total_items_remapped,
        total_mentions_neutralized,
    })
}

/// Neutralizes GitHub `@mentions` (wrapping `@handle` in inline code backticks) so
/// mirrored fixtures never ping real GitHub accounts, while leaving email addresses untouched.
#[must_use]
pub fn neutralize_mentions(text: &str) -> (String, usize) {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut count = 0usize;

    while let Some(&b) = bytes.get(i) {
        if b == b'@' {
            let preceded_by_ident = i
                .checked_sub(1)
                .and_then(|prev| bytes.get(prev))
                .is_some_and(|&p| {
                    p.is_ascii_alphanumeric() || matches!(p, b'.' | b'_' | b'-' | b'`')
                });
            if !preceded_by_ident {
                let start = i.saturating_add(1);
                let mut end = start;
                while let Some(&ch) = bytes.get(end) {
                    if ch.is_ascii_alphanumeric() || matches!(ch, b'-' | b'_') {
                        end = end.saturating_add(1);
                    } else {
                        break;
                    }
                }
                if end > start
                    && let Some(handle) = text.get(start..end)
                {
                    out.push('`');
                    out.push('@');
                    out.push_str(handle);
                    out.push('`');
                    count = count.saturating_add(1);
                    i = end;
                    continue;
                }
            }
        }
        if let Some(ch) = text.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i = i.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }

    (out, count)
}

fn matches_repo(
    repo: Option<&str>,
    owner: Option<&str>,
    name: Option<&str>,
    target_full: &str,
) -> bool {
    if let Some(r) = repo {
        return r.eq_ignore_ascii_case(target_full);
    }
    if let (Some(o), Some(n)) = (owner, name) {
        return format!("{o}/{n}").eq_ignore_ascii_case(target_full);
    }
    false
}
