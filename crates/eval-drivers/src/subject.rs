//! Subprocess subject runner (clean timeout + child kill, zero nested Seatbelt).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};

use eval_core::grade::TrialStatus;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncReadExt as _;
use tokio::process::Command;

/// Errors raised while running a subject subprocess.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SubjectError {
    #[error("subprocess I/O error: {0}")]
    Io(String),
}

/// Command specification for running an agent/subject subprocess directly without nested sandboxes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubjectCommand {
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub clear_env: bool,
    pub timeout_ms: u64,
    pub max_output_bytes: usize,
}

/// Captured subprocess execution outcome with fail-closed [`TrialStatus`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubjectOutput {
    pub status: TrialStatus,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u64,
    pub truncated: bool,
}

/// Executes a subject command with strict timeout, child kill, and bounded stdout/stderr capture.
///
/// # Errors
/// Returns [`SubjectError::Io`] if the process cannot be spawned.
pub async fn run_subject(spec: &SubjectCommand) -> Result<SubjectOutput, SubjectError> {
    let start = Instant::now();
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = &spec.cwd {
        cmd.current_dir(dir);
    }
    if spec.clear_env {
        cmd.env_clear();
    }
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }

    let mut child = cmd
        .spawn()
        .map_err(|err| SubjectError::Io(format!("failed to spawn '{}': {err}", spec.program)))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| SubjectError::Io("failed to pipe stdout".to_owned()))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| SubjectError::Io("failed to pipe stderr".to_owned()))?;

    let limit = spec.max_output_bytes.max(1024);
    let wait_fut = async {
        let out_fut = read_capped(&mut stdout, limit);
        let err_fut = read_capped(&mut stderr, limit);
        let (out_res, err_res) = tokio::join!(out_fut, err_fut);
        let status = child
            .wait()
            .await
            .map_err(|err| SubjectError::Io(err.to_string()))?;
        Ok::<_, SubjectError>((status, out_res?, err_res?))
    };

    let timeout = Duration::from_millis(spec.timeout_ms.max(1));
    let elapsed_ms = || u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

    if let Ok(result) = tokio::time::timeout(timeout, wait_fut).await {
        let (exit, (out_bytes, out_trunc), (err_bytes, err_trunc)) = result?;
        let status = if exit.success() {
            TrialStatus::Completed
        } else {
            TrialStatus::InfraError
        };
        Ok(SubjectOutput {
            status,
            exit_code: exit.code(),
            stdout: String::from_utf8_lossy(&out_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&err_bytes).into_owned(),
            duration_ms: elapsed_ms(),
            truncated: out_trunc || err_trunc,
        })
    } else {
        let _ = child.kill().await;
        let _ = child.wait().await;
        Ok(SubjectOutput {
            status: TrialStatus::Timeout,
            exit_code: None,
            stdout: String::new(),
            stderr: format!("subject timed out after {}ms", spec.timeout_ms),
            duration_ms: elapsed_ms(),
            truncated: false,
        })
    }
}

async fn read_capped<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<(Vec<u8>, bool), SubjectError> {
    let mut buf = Vec::new();
    let limit = u64::try_from(max_bytes.saturating_add(1)).unwrap_or(u64::MAX);
    reader
        .take(limit)
        .read_to_end(&mut buf)
        .await
        .map_err(|err| SubjectError::Io(err.to_string()))?;
    let truncated = buf.len() > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
    }
    Ok((buf, truncated))
}
