//! `ceval capture`: extracts prompt and event context up to step `k` from a recorded
//! `RunLog` and emits a ready-to-edit `SuiteCase` JSON stub.

use std::path::PathBuf;

use clap::Args;
use eval_core::keys::{CaseId, StepSeq};
use eval_core::suite::capture_step_as_case;
use eval_drivers::store::atomic_write_file;

use crate::report_cmd::load_run_log;

/// CLI arguments for `ceval capture`.
#[derive(Debug, Args)]
pub(crate) struct CaptureArgs {
    /// Path to a `.jsonl` run log file or a run ID inside `--store`.
    pub run: String,
    /// Step sequence number `k` to capture up to (inclusive).
    #[arg(long)]
    pub step: u64,
    /// Optional case ID for the emitted `SuiteCase` (defaults to `<run_id>-step-<k>`).
    #[arg(long)]
    pub case_id: Option<String>,
    /// Optional filesystem store root when `<run>` is a run ID.
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Optional output path to write the captured `SuiteCase` JSON.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// Executes `ceval capture`.
///
/// # Errors
/// Returns an error if loading the run log, validating `case_id` or `step`, or writing `--out` fails.
pub(crate) fn run(args: &CaptureArgs) -> Result<(), String> {
    let log = load_run_log(&args.run, args.store.as_deref())?;
    let raw_case_id = args
        .case_id
        .clone()
        .unwrap_or_else(|| format!("{}-step-{}", log.run_id.as_str(), args.step));
    let case_id = CaseId::new(raw_case_id).map_err(|e| e.to_string())?;
    let case = capture_step_as_case(&log, StepSeq::new(args.step), case_id)?;
    let rendered = serde_json::to_string_pretty(&case).map_err(|e| e.to_string())?;

    if let Some(out_path) = &args.out {
        atomic_write_file(out_path, rendered.as_bytes()).map_err(|e| e.to_string())?;
        if args.json {
            crate::output::write_stdout_line(&rendered);
        } else {
            let rows = vec![
                ("Case ID", case.id.as_str().to_owned()),
                ("Source Run", log.run_id.as_str().to_owned()),
                ("Step", args.step.to_string()),
                ("Tags", case.tags.join(", ")),
                ("Output", out_path.display().to_string()),
            ];
            crate::output::write_stdout_line(&crate::output::render_card(
                "Captured Case",
                &rows,
                &[],
            ));
        }
        return Ok(());
    }

    crate::output::write_stdout_line(&rendered);
    Ok(())
}
