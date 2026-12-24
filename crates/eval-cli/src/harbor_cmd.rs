//! `ceval import-harbor`: imports a Harbor `schema_version = "1.4"` task directory
//! into a Corbits Eval `CaseSpec` and optionally runs its verifier locally.

use std::path::PathBuf;

use clap::Args;
use eval_drivers::harbor::{
    HarborVerificationResult, ImportedHarborTask, import_harbor_dir, run_harbor_verifier,
};
use eval_drivers::store::atomic_write_file;
use serde::Serialize;

/// CLI arguments for `ceval import-harbor`.
#[derive(Debug, Args)]
pub(crate) struct ImportHarborArgs {
    /// Path to the Harbor task directory containing `task.toml`, `instruction.md`, and `tests/test.sh`.
    pub task_dir: PathBuf,
    /// Optional path to write the converted `CaseSpec` JSON.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Execute the task verifier script (`tests/test.sh`) locally in a temp sandbox directory.
    #[arg(long)]
    pub run: bool,
    /// Optional working directory passed to the verifier when `--run` is set.
    #[arg(long)]
    pub workspace: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct ImportHarborOutput {
    imported: ImportedHarborTask,
    out_path: Option<PathBuf>,
    verification: Option<HarborVerificationResult>,
}

/// Executes `ceval import-harbor`.
///
/// # Errors
/// Returns an error if importing, writing `--out`, or running the verifier fails.
pub(crate) async fn run(args: ImportHarborArgs) -> Result<(), String> {
    let imported = import_harbor_dir(&args.task_dir).map_err(|e| e.to_string())?;

    if let Some(out_path) = &args.out {
        let bytes = serde_json::to_vec_pretty(&imported.case_spec).map_err(|e| e.to_string())?;
        atomic_write_file(out_path, &bytes).map_err(|e| e.to_string())?;
    }

    let verification = if args.run {
        Some(
            run_harbor_verifier(&imported, args.workspace.as_deref())
                .await
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    let output = ImportHarborOutput {
        imported,
        out_path: args.out,
        verification,
    };

    if args.json {
        let rendered = serde_json::to_string_pretty(&output).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        crate::output::write_stdout_line(&format!(
            "Imported Harbor task: {} ({})",
            output.imported.case_spec.case_id, output.imported.case_spec.title
        ));
        crate::output::write_stdout_line(&format!(
            "Digests             : toml={} instr={} verifier={}",
            short_hash(output.imported.toml_hash.as_str()),
            short_hash(output.imported.instruction_hash.as_str()),
            short_hash(output.imported.verifier_hash.as_str())
        ));
        if let Some(path) = &output.out_path {
            crate::output::write_stdout_line(&format!("Wrote CaseSpec      : {}", path.display()));
        }
        if let Some(ver) = &output.verification {
            crate::output::write_stdout_line(&format!(
                "Verifier Result     : status={:?} passed={} reward={:?} source={:?} ({}ms)",
                ver.status, ver.passed, ver.reward, ver.reward_source, ver.duration_ms
            ));
        }
    }

    Ok(())
}

fn short_hash(hex: &str) -> &str {
    hex.get(..12).unwrap_or(hex)
}
