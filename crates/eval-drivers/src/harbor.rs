//! 1-command Harbor task directory importer and local verifier executor.
//!
//! Converts `instruction.md`, `task.toml`, and `tests/test.sh` into a Corbits
//! Eval [`CaseSpec`], and runs the verifier inside an isolated temporary
//! sandbox directory with a scrubbed host environment.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use eval_core::grade::TrialStatus;
use eval_core::harbor::{CaseSpec, HarborError, parse_harbor_toml};
use eval_core::keys::{CaseId, ContentHash, sha256_bytes};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::store::read_file_bounded;
use crate::subject::{SubjectCommand, SubjectError, run_subject};

/// Errors produced when importing or executing a Harbor task directory.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HarborDriverError {
    #[error("Harbor task directory does not exist: {0}")]
    MissingTaskDir(String),
    #[error("missing required Harbor file: {0}")]
    MissingFile(String),
    #[error("unsafe relative path outside task directory: {0}")]
    PathTraversal(String),
    #[error("Harbor schema error: {0}")]
    Schema(#[from] HarborError),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("verifier execution error: {0}")]
    Verifier(#[from] SubjectError),
    #[error("invalid reward payload: {0}")]
    InvalidReward(String),
}

/// Imported Harbor task bundle with validated [`CaseSpec`] and content digests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportedHarborTask {
    pub task_dir: PathBuf,
    pub case_spec: CaseSpec,
    pub instruction_markdown: String,
    pub verifier_script_path: PathBuf,
    pub toml_hash: ContentHash,
    pub instruction_hash: ContentHash,
    pub verifier_hash: ContentHash,
}

/// Result of executing a Harbor task's verifier script locally in a temp sandbox directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarborVerificationResult {
    pub status: TrialStatus,
    pub passed: bool,
    pub reward: Option<f64>,
    pub reward_source: Option<String>,
    pub reward_details: Option<serde_json::Value>,
    pub exit_code: Option<i32>,
    pub duration_ms: u64,
    pub stdout: String,
    pub stderr: String,
}

const MAX_HARBOR_FILE_BYTES: u64 = 8 * 1024 * 1024;
const DEFAULT_SANDBOX_PATH: &str = "/usr/bin:/bin";

/// Imports a Harbor task directory (`task.toml`, `instruction.md`, `tests/test.sh`)
/// into a validated Corbits Eval [`ImportedHarborTask`].
///
/// # Errors
/// Returns [`HarborDriverError`] if required files are missing, paths or symlinks escape
/// `task_dir`, or `task.toml` fails Harbor `1.4` validation.
pub fn import_harbor_dir(task_dir: &Path) -> Result<ImportedHarborTask, HarborDriverError> {
    if !task_dir.is_dir() {
        return Err(HarborDriverError::MissingTaskDir(
            task_dir.display().to_string(),
        ));
    }

    let toml_path = safe_join_relative(task_dir, "task.toml")?;
    if !toml_path.is_file() {
        return Err(HarborDriverError::MissingFile(
            toml_path.display().to_string(),
        ));
    }
    let toml_bytes = read_file_bounded(&toml_path, MAX_HARBOR_FILE_BYTES)
        .map_err(|err| HarborDriverError::Io(err.to_string()))?;
    let toml_raw = String::from_utf8(toml_bytes.clone())
        .map_err(|err| HarborDriverError::Io(format!("task.toml is not UTF-8: {err}")))?;
    let toml_hash = sha256_bytes(&toml_bytes);

    let fallback_id = task_dir
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|name| CaseId::new(name).ok());
    let parsed = parse_harbor_toml(&toml_raw)?;
    let case_spec = parsed.into_case_spec(fallback_id)?;

    let instr_path = safe_join_relative(task_dir, &case_spec.instruction_ref)?;
    if !instr_path.is_file() {
        return Err(HarborDriverError::MissingFile(
            instr_path.display().to_string(),
        ));
    }
    let instr_bytes = read_file_bounded(&instr_path, MAX_HARBOR_FILE_BYTES)
        .map_err(|err| HarborDriverError::Io(err.to_string()))?;
    let instruction_markdown = String::from_utf8(instr_bytes.clone())
        .map_err(|err| HarborDriverError::Io(format!("instruction.md is not UTF-8: {err}")))?;
    let instruction_hash = sha256_bytes(&instr_bytes);

    let verifier_path = safe_join_relative(task_dir, &case_spec.verifier_ref)?;
    if !verifier_path.is_file() {
        return Err(HarborDriverError::MissingFile(
            verifier_path.display().to_string(),
        ));
    }
    let verifier_bytes = read_file_bounded(&verifier_path, MAX_HARBOR_FILE_BYTES)
        .map_err(|err| HarborDriverError::Io(err.to_string()))?;
    let verifier_hash = sha256_bytes(&verifier_bytes);

    Ok(ImportedHarborTask {
        task_dir: task_dir.to_path_buf(),
        case_spec,
        instruction_markdown,
        verifier_script_path: verifier_path,
        toml_hash,
        instruction_hash,
        verifier_hash,
    })
}

/// Runs the imported Harbor verifier (`tests/test.sh`) in an isolated sandbox.
///
/// Uses a [`tempfile::TempDir`] with a scrubbed host environment allowlist
/// (`PATH`, `HOME`, `TMPDIR`, `VERIFIER_LOGS_DIR`, plus task `verifier_env`),
/// respecting the script shebang (`bash` vs `sh`).
///
/// # Errors
/// Returns [`HarborDriverError`] if sandbox setup or script execution fails.
pub async fn run_harbor_verifier(
    task: &ImportedHarborTask,
    workspace_dir: Option<&Path>,
) -> Result<HarborVerificationResult, HarborDriverError> {
    let start = Instant::now();
    let sandbox = tempfile::Builder::new()
        .prefix("corbits-harbor-")
        .tempdir()
        .map_err(|err| HarborDriverError::Io(err.to_string()))?;
    let sandbox_root = sandbox.path();
    let verifier_logs_dir = sandbox_root.join("logs").join("verifier");
    let sandbox_tmp_dir = sandbox_root.join("tmp");
    fs::create_dir_all(&verifier_logs_dir).map_err(|err| HarborDriverError::Io(err.to_string()))?;
    fs::create_dir_all(&sandbox_tmp_dir).map_err(|err| HarborDriverError::Io(err.to_string()))?;

    let script_bytes = read_file_bounded(&task.verifier_script_path, MAX_HARBOR_FILE_BYTES)
        .map_err(|err| HarborDriverError::Io(err.to_string()))?;
    let script_raw = String::from_utf8_lossy(&script_bytes);
    let shell_program = detect_shell(&script_raw);
    let logs_dir_str = verifier_logs_dir.to_string_lossy().into_owned();
    let adapted_script = script_raw.replace("/logs/verifier", &logs_dir_str);

    let runner_script = sandbox_root.join("run_verifier.sh");
    fs::write(&runner_script, adapted_script.as_bytes())
        .map_err(|err| HarborDriverError::Io(err.to_string()))?;

    let env = build_scrubbed_verifier_env(
        sandbox_root,
        &sandbox_tmp_dir,
        &logs_dir_str,
        &task.task_dir,
        &task.case_spec.verifier_env,
    );
    let cwd = workspace_dir.map_or_else(|| task.task_dir.clone(), Path::to_path_buf);

    let cmd = SubjectCommand {
        program: shell_program.to_owned(),
        args: vec![runner_script.to_string_lossy().into_owned()],
        cwd: Some(cwd),
        env,
        clear_env: true,
        timeout_ms: task.case_spec.verifier_timeout_sec.saturating_mul(1_000),
        max_output_bytes: 2 * 1024 * 1024,
    };

    let output = run_subject(&cmd).await?;
    let reward_capture = read_reward_artifact(&verifier_logs_dir);
    drop(sandbox);

    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    if !output.status.is_completed() {
        return Ok(HarborVerificationResult {
            status: output.status,
            passed: false,
            reward: None,
            reward_source: None,
            reward_details: None,
            exit_code: output.exit_code,
            duration_ms,
            stdout: output.stdout,
            stderr: output.stderr,
        });
    }

    let (reward, reward_source, reward_details) = match reward_capture {
        Ok(Some(captured)) => (Some(captured.0), Some(captured.1), captured.2),
        Ok(None) => (None, None, None),
        Err(err) => {
            return Ok(HarborVerificationResult {
                status: TrialStatus::InfraError,
                passed: false,
                reward: None,
                reward_source: None,
                reward_details: None,
                exit_code: output.exit_code,
                duration_ms,
                stdout: output.stdout,
                stderr: format!("{}\nreward parse error: {err}", output.stderr),
            });
        }
    };

    let passed = reward.is_some_and(|val| val > 0.0);
    Ok(HarborVerificationResult {
        status: TrialStatus::Completed,
        passed,
        reward,
        reward_source,
        reward_details,
        exit_code: output.exit_code,
        duration_ms,
        stdout: output.stdout,
        stderr: output.stderr,
    })
}

fn build_scrubbed_verifier_env(
    sandbox_root: &Path,
    sandbox_tmp_dir: &Path,
    logs_dir_str: &str,
    task_dir: &Path,
    verifier_env: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    let host_path = std::env::var("PATH").unwrap_or_else(|_| DEFAULT_SANDBOX_PATH.to_owned());
    env.insert("PATH".to_owned(), host_path);
    env.insert(
        "HOME".to_owned(),
        sandbox_root.to_string_lossy().into_owned(),
    );
    env.insert(
        "TMPDIR".to_owned(),
        sandbox_tmp_dir.to_string_lossy().into_owned(),
    );
    for (k, v) in verifier_env {
        env.insert(k.clone(), v.clone());
    }
    env.insert(
        "LOGS_DIR".to_owned(),
        sandbox_root.join("logs").to_string_lossy().into_owned(),
    );
    env.insert("VERIFIER_LOGS_DIR".to_owned(), logs_dir_str.to_owned());
    env.insert(
        "HARBOR_TASK_DIR".to_owned(),
        task_dir.to_string_lossy().into_owned(),
    );
    env
}

fn detect_shell(script: &str) -> &'static str {
    let Some(first_line) = script.lines().next() else {
        return "sh";
    };
    let Some(shebang) = first_line.strip_prefix("#!") else {
        return "sh";
    };
    let lower = shebang.trim().to_ascii_lowercase();
    if lower.ends_with("/bash")
        || lower.ends_with(" bash")
        || lower.contains("/bash ")
        || lower.contains(" bash ")
    {
        "bash"
    } else {
        "sh"
    }
}

fn safe_join_relative(base: &Path, rel: &str) -> Result<PathBuf, HarborDriverError> {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(HarborDriverError::PathTraversal(rel.to_owned()));
    }
    for comp in rel_path.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(HarborDriverError::PathTraversal(rel.to_owned()));
        }
    }
    let canonical_base = fs::canonicalize(base).map_err(|err| {
        HarborDriverError::Io(format!("failed to canonicalize {}: {err}", base.display()))
    })?;
    let joined = base.join(rel_path);
    let meta = fs::symlink_metadata(&joined)
        .map_err(|_| HarborDriverError::MissingFile(joined.display().to_string()))?;
    let canonical_target = fs::canonicalize(&joined).map_err(|_| {
        if meta.file_type().is_symlink() {
            HarborDriverError::PathTraversal(rel.to_owned())
        } else {
            HarborDriverError::MissingFile(joined.display().to_string())
        }
    })?;
    if !canonical_target.starts_with(&canonical_base) {
        return Err(HarborDriverError::PathTraversal(rel.to_owned()));
    }
    Ok(canonical_target)
}

fn read_reward_artifact(
    logs_dir: &Path,
) -> Result<Option<(f64, String, Option<serde_json::Value>)>, HarborDriverError> {
    let json_path = logs_dir.join("reward.json");
    if json_path.is_file() {
        let bytes = read_file_bounded(&json_path, 1024 * 1024)
            .map_err(|err| HarborDriverError::Io(err.to_string()))?;
        let val: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|err| HarborDriverError::InvalidReward(err.to_string()))?;
        let reward = val
            .get("reward")
            .or_else(|| val.get("score"))
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                HarborDriverError::InvalidReward(
                    "reward.json missing numeric 'reward' or 'score' field".to_owned(),
                )
            })?;
        if !reward.is_finite() {
            return Err(HarborDriverError::InvalidReward(
                "reward must be finite".to_owned(),
            ));
        }
        return Ok(Some((reward, "reward.json".to_owned(), Some(val))));
    }

    let txt_path = logs_dir.join("reward.txt");
    if txt_path.is_file() {
        let bytes = read_file_bounded(&txt_path, 64 * 1024)
            .map_err(|err| HarborDriverError::Io(err.to_string()))?;
        let raw = String::from_utf8_lossy(&bytes);
        let trimmed = raw.trim();
        let reward: f64 = trimmed.parse().map_err(|err| {
            HarborDriverError::InvalidReward(format!(
                "reward.txt '{trimmed}' is not a float: {err}"
            ))
        })?;
        if !reward.is_finite() {
            return Err(HarborDriverError::InvalidReward(
                "reward must be finite".to_owned(),
            ));
        }
        return Ok(Some((reward, "reward.txt".to_owned(), None)));
    }

    Ok(None)
}
