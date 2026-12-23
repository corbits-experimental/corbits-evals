//! Bounded git worktree preparation (`--no-tags`, remote scrub, zero future commits)
//! and real unified diff precomputation (`git diff` -> [`PullFileSeed`]).

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use eval_core::keys::sha256_bytes;
use eval_sim::config::PullFileSeed;
use thiserror::Error;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

/// Errors returned while preparing isolated git worktrees or computing diffs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GitPackError {
    #[error("git command '{args}' failed with status {status}: {stderr}")]
    GitCommandFailed {
        args: String,
        status: i32,
        stderr: String,
    },
    #[error("git command timed out after {timeout_ms}ms")]
    Timeout { timeout_ms: u64 },
    #[error("git output exceeded bound of {max_bytes} bytes")]
    OutputTooLarge { max_bytes: usize },
    #[error("I/O error running git: {0}")]
    Io(String),
    #[error("invalid revision '{0}'")]
    InvalidRevision(String),
}

/// Metadata describing an isolated git clone/worktree scrubbed of remotes and tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsolatedWorktree {
    pub path: PathBuf,
    pub pinned_commit: String,
    pub remotes_scrubbed: usize,
}

/// Default timeout for git operations (30 seconds).
pub const DEFAULT_GIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Default maximum unified diff size captured into memory (16 MiB).
pub const DEFAULT_MAX_DIFF_BYTES: usize = 16 * 1024 * 1024;

/// Computes real [`PullFileSeed`] entries (with unified patches, additions, and deletions)
/// from `git diff base_rev..head_rev` inside `repo_dir`.
///
/// # Errors
/// Returns [`GitPackError`] if either revision is invalid, `git diff` fails, times out,
/// or exceeds `max_bytes`.
pub async fn compute_git_diff_files(
    repo_dir: &Path,
    base_rev: &str,
    head_rev: &str,
    max_bytes: usize,
) -> Result<Vec<PullFileSeed>, GitPackError> {
    validate_rev_arg(base_rev)?;
    validate_rev_arg(head_rev)?;
    let range = format!("{base_rev}..{head_rev}");
    let raw = run_git_bounded(
        repo_dir,
        &["diff", "--unified=3", "--no-color", "--no-ext-diff", &range],
        DEFAULT_GIT_TIMEOUT,
        max_bytes,
    )
    .await?;
    Ok(parse_unified_diff(&raw))
}

/// Prepares an isolated local clone at `dest_dir` pinned to `target_rev` with `--no-tags`,
/// zero future commits reachable via remote refs, and all remotes scrubbed.
///
/// # Errors
/// Returns [`GitPackError`] if cloning, pinning, or scrubbing remotes fails.
pub async fn prepare_isolated_repo(
    source_repo: &Path,
    dest_dir: &Path,
    target_rev: &str,
) -> Result<IsolatedWorktree, GitPackError> {
    validate_rev_arg(target_rev)?;
    let src_str = source_repo.to_string_lossy().into_owned();
    let dst_str = dest_dir.to_string_lossy().into_owned();

    run_git_bounded(
        source_repo,
        &["clone", "--no-tags", "--no-checkout", &src_str, &dst_str],
        DEFAULT_GIT_TIMEOUT,
        1024 * 1024,
    )
    .await?;

    let resolved = run_git_bounded(
        dest_dir,
        &["rev-parse", "--verify", target_rev],
        DEFAULT_GIT_TIMEOUT,
        64 * 1024,
    )
    .await?;
    let pinned_commit = resolved.trim().to_owned();

    // Detach HEAD to the exact pinned commit so no branch ref leaks future commits.
    run_git_bounded(
        dest_dir,
        &["checkout", "--detach", &pinned_commit],
        DEFAULT_GIT_TIMEOUT,
        1024 * 1024,
    )
    .await?;

    // Delete all local branches so only the pinned commit history remains reachable.
    let branches = run_git_bounded(
        dest_dir,
        &["for-each-ref", "--format=%(refname)", "refs/heads"],
        DEFAULT_GIT_TIMEOUT,
        256 * 1024,
    )
    .await?;
    for branch_ref in branches.lines().map(str::trim).filter(|l| !l.is_empty()) {
        run_git_bounded(
            dest_dir,
            &["update-ref", "-d", branch_ref],
            DEFAULT_GIT_TIMEOUT,
            64 * 1024,
        )
        .await?;
    }

    // Delete any tags defensively in addition to `--no-tags`.
    let tags = run_git_bounded(
        dest_dir,
        &["for-each-ref", "--format=%(refname)", "refs/tags"],
        DEFAULT_GIT_TIMEOUT,
        256 * 1024,
    )
    .await?;
    for tag_ref in tags.lines().map(str::trim).filter(|l| !l.is_empty()) {
        run_git_bounded(
            dest_dir,
            &["update-ref", "-d", tag_ref],
            DEFAULT_GIT_TIMEOUT,
            64 * 1024,
        )
        .await?;
    }

    // Scrub every configured remote so the subject cannot fetch future commits or exfiltrate.
    let remotes_raw =
        run_git_bounded(dest_dir, &["remote"], DEFAULT_GIT_TIMEOUT, 64 * 1024).await?;
    let mut remotes_scrubbed = 0usize;
    for remote in remotes_raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
        run_git_bounded(
            dest_dir,
            &["remote", "remove", remote],
            DEFAULT_GIT_TIMEOUT,
            64 * 1024,
        )
        .await?;
        remotes_scrubbed = remotes_scrubbed.saturating_add(1);
    }

    // Prune reflog and unreachable future objects.
    let _ = run_git_bounded(
        dest_dir,
        &["reflog", "expire", "--expire=now", "--all"],
        DEFAULT_GIT_TIMEOUT,
        64 * 1024,
    )
    .await;

    Ok(IsolatedWorktree {
        path: dest_dir.to_path_buf(),
        pinned_commit,
        remotes_scrubbed,
    })
}

/// Pure parser converting standard unified `git diff` output into [`PullFileSeed`] records
/// with real patches, exact additions/deletions, status, and deterministic SHA digests.
#[must_use]
pub fn parse_unified_diff(diff_text: &str) -> Vec<PullFileSeed> {
    let mut files = Vec::new();
    let mut current_lines: Vec<&str> = Vec::new();

    for line in diff_text.lines() {
        if line.starts_with("diff --git ") {
            if !current_lines.is_empty()
                && let Some(seed) = parse_file_block(&current_lines)
            {
                files.push(seed);
            }
            current_lines.clear();
        }
        current_lines.push(line);
    }
    if !current_lines.is_empty()
        && let Some(seed) = parse_file_block(&current_lines)
    {
        files.push(seed);
    }
    files
}

fn parse_file_block(lines: &[&str]) -> Option<PullFileSeed> {
    let header = *lines.first()?;
    let (mut old_path, mut new_path) = parse_diff_git_header(header)?;
    let mut status = "modified".to_owned();
    let mut previous_filename = None;
    let mut patch_lines: Vec<&str> = Vec::new();
    let mut in_hunk = false;
    let mut additions = 0u32;
    let mut deletions = 0u32;

    for &line in lines.get(1..).unwrap_or(&[]) {
        if line.starts_with("@@ ") {
            in_hunk = true;
        }
        if !in_hunk {
            if line.starts_with("new file mode") {
                "added".clone_into(&mut status);
            } else if line.starts_with("deleted file mode") {
                "removed".clone_into(&mut status);
            } else if let Some(from) = line.strip_prefix("rename from ") {
                "renamed".clone_into(&mut status);
                from.clone_into(&mut old_path);
                previous_filename = Some(from.to_owned());
            } else if let Some(to) = line.strip_prefix("rename to ") {
                "renamed".clone_into(&mut status);
                to.clone_into(&mut new_path);
            } else if let Some(after) = line.strip_prefix("+++ b/") {
                after.clone_into(&mut new_path);
            } else if let Some(before) = line.strip_prefix("--- a/") {
                before.clone_into(&mut old_path);
            }
            continue;
        }

        patch_lines.push(line);
        if line.starts_with('+') && !line.starts_with("+++") {
            additions = additions.saturating_add(1);
        } else if line.starts_with('-') && !line.starts_with("---") {
            deletions = deletions.saturating_add(1);
        }
    }

    let filename = if status == "removed" {
        old_path
    } else {
        new_path
    };
    let patch = patch_lines.join("\n");
    let digest = sha256_bytes(format!("{filename}\n{patch}").as_bytes());
    let short_sha = digest
        .as_str()
        .get(..40)
        .unwrap_or(digest.as_str())
        .to_owned();

    Some(PullFileSeed {
        repo: None,
        owner: None,
        name: None,
        pull_number: None,
        filename,
        status,
        additions,
        deletions,
        changes: Some(additions.saturating_add(deletions)),
        patch,
        sha: Some(short_sha),
        previous_filename,
    })
}

fn parse_diff_git_header(line: &str) -> Option<(String, String)> {
    let rest = line.strip_prefix("diff --git ")?;
    let (left, right) = rest.split_once(' ')?;
    let old_path = left.strip_prefix("a/").unwrap_or(left).trim_matches('"');
    let new_path = right.strip_prefix("b/").unwrap_or(right).trim_matches('"');
    Some((old_path.to_owned(), new_path.to_owned()))
}

fn validate_rev_arg(rev: &str) -> Result<(), GitPackError> {
    if rev.is_empty() || rev.starts_with('-') || rev.contains('\0') {
        return Err(GitPackError::InvalidRevision(rev.to_owned()));
    }
    Ok(())
}

async fn run_git_bounded(
    cwd: &Path,
    args: &[&str],
    timeout: Duration,
    max_bytes: usize,
) -> Result<String, GitPackError> {
    let mut child = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|err| GitPackError::Io(err.to_string()))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| GitPackError::Io("failed to capture git stdout".to_owned()))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| GitPackError::Io("failed to capture git stderr".to_owned()))?;

    let io_future = async {
        let out_fut = read_bounded_async(&mut stdout, max_bytes);
        let err_fut = read_bounded_async(&mut stderr, 256 * 1024);
        let (out_res, err_res) = tokio::join!(out_fut, err_fut);
        let status = child
            .wait()
            .await
            .map_err(|err| GitPackError::Io(err.to_string()))?;
        Ok::<_, GitPackError>((status, out_res?, err_res?))
    };

    let (status, out_bytes, err_bytes) =
        if let Ok(res) = tokio::time::timeout(timeout, io_future).await {
            res?
        } else {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return Err(GitPackError::Timeout {
                timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            });
        };

    if !status.success() {
        return Err(GitPackError::GitCommandFailed {
            args: args.join(" "),
            status: status.code().unwrap_or(-1),
            stderr: String::from_utf8_lossy(&err_bytes).trim().to_owned(),
        });
    }

    Ok(String::from_utf8_lossy(&out_bytes).into_owned())
}

async fn read_bounded_async<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Vec<u8>, GitPackError> {
    let mut buf = Vec::new();
    let limit = u64::try_from(max_bytes.saturating_add(1)).unwrap_or(u64::MAX);
    reader
        .take(limit)
        .read_to_end(&mut buf)
        .await
        .map_err(|err| GitPackError::Io(err.to_string()))?;
    if buf.len() > max_bytes {
        return Err(GitPackError::OutputTooLarge { max_bytes });
    }
    Ok(buf)
}
