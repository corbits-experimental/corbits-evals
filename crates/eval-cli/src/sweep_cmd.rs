//! `ceval sweep`: sliding-window concurrent parameter-grid Evaluation Waterfall runner using
//! `tokio::task::JoinSet`, lazy `SweepPlan` streaming, deterministic cell ordering, optional
//! multi-metric blending (`--blend`), and direct reuse of `fork_cmd::execute_single_fork`.

use std::path::PathBuf;

use clap::Args;
use eval_core::blend::{BlendInput, BlendResult};
use eval_core::grade::TrialStatus;
use eval_core::keys::RunId;
use eval_core::protocol::{RunLog, RunPhase};
use eval_core::waterfall::{DEFAULT_HORIZON_CAP, SweepAxis, SweepCell, SweepPlan};
use eval_drivers::store::FsLogStore;
use serde::Serialize;
use tokio::task::JoinSet;

use crate::fork_cmd::{ForkModeArg, ForkOutput, ForkProviderArg, ForkRequest, execute_single_fork};
use crate::pipeline_cmd::{BlendStrategyArg, execute_blend};

/// CLI arguments for `ceval sweep`.
#[derive(Debug, Args)]
pub(crate) struct SweepArgs {
    /// Filesystem store root containing `runs/<run_id>.jsonl` and `blobs/`.
    #[arg(long)]
    pub store: PathBuf,
    /// Parent run identifier(s) to sweep across (repeatable).
    #[arg(long = "run", required = true)]
    pub runs: Vec<String>,
    /// Inclusive prefix step `k` after which every sweep cell branches.
    #[arg(long, default_value_t = 0)]
    pub step: u64,
    /// Fork mode (`suffix` keeps raw prefix verbatim; `projected` rewrites prefix history).
    #[arg(long, value_enum, default_value_t = ForkModeArg::Suffix)]
    pub mode: ForkModeArg,
    /// Execution provider (`replay` or live Gate 3 inference provider).
    #[arg(long, value_enum, default_value_t = ForkProviderArg::Replay)]
    pub provider: ForkProviderArg,
    /// Optional custom provider base URL.
    #[arg(long)]
    pub base_url: Option<String>,
    /// Optional environment variable holding the provider API key.
    #[arg(long)]
    pub api_key_env: Option<String>,
    /// Candidate model names to sweep (repeatable).
    #[arg(long = "model")]
    pub models: Vec<String>,
    /// Candidate temperatures to sweep (repeatable).
    #[arg(long = "temperature")]
    pub temperatures: Vec<f64>,
    /// Candidate `top_p` values to sweep (repeatable).
    #[arg(long = "top-p")]
    pub top_ps: Vec<f64>,
    /// Candidate `top_k` values to sweep (repeatable).
    #[arg(long = "top-k")]
    pub top_ks: Vec<u32>,
    /// Candidate `max_tokens` budgets to sweep (repeatable).
    #[arg(long = "max-tokens")]
    pub max_tokens: Vec<u32>,
    /// Candidate system prompts to sweep (repeatable).
    #[arg(long = "system-prompt")]
    pub system_prompts: Vec<String>,
    /// Post-fork step horizon cap (`k + horizon`).
    #[arg(long, default_value_t = DEFAULT_HORIZON_CAP)]
    pub horizon: u64,
    /// Control repeats per `(run, setup)` cell.
    #[arg(long, default_value_t = 1)]
    pub repeats: u32,
    /// Maximum concurrent fork tasks permitted in flight.
    #[arg(long, default_value_t = DEFAULT_CONCURRENCY)]
    pub concurrency: usize,
    /// Optional upper bound on sweep cells (unbounded when omitted).
    #[arg(long)]
    pub max_cells: Option<usize>,
    /// Optional blending strategy to rank sweep outputs (`weighted|pareto|min-gate|slice`).
    #[arg(long, value_enum)]
    pub blend: Option<BlendStrategyArg>,
    /// Minimum pass rate (`0.0..=1.0`) used when `--blend min-gate` is active (default `0.8`).
    #[arg(long)]
    pub min_pass_rate: Option<f64>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct SweepCellResult {
    case_run_id: String,
    setup_label: String,
    repeat_idx: u32,
    fork_run: String,
    status: TrialStatus,
    prefix_state_hash: String,
    verdict_changed: bool,
    cost_micros_delta: i64,
    latency_ms_delta: i64,
}

#[derive(Debug, Serialize)]
struct SweepOutput {
    total_cells: usize,
    concurrency: usize,
    provider: String,
    cells: Vec<SweepCellResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    blend: Option<BlendResult>,
}

struct CompletedCell {
    cell: SweepCell,
    output: ForkOutput,
    primary_log: RunLog,
}

const DEFAULT_CONCURRENCY: usize = 4;

/// Executes `ceval sweep` with bounded concurrency and deterministic ordering.
///
/// # Errors
/// Returns an error if sweep validation fails, cell limit is exceeded, any fork fails,
/// or optional blending fails.
pub(crate) async fn run(args: &SweepArgs) -> Result<(), String> {
    if args.concurrency == 0 {
        return Err("--concurrency must be at least 1".to_owned());
    }
    if args.max_cells == Some(0) {
        return Err("--max-cells must be greater than 0".to_owned());
    }
    if args.min_pass_rate.is_some() && args.blend != Some(BlendStrategyArg::MinGate) {
        return Err("--min-pass-rate is only valid with --blend min-gate".to_owned());
    }
    let runs: Vec<RunId> = args
        .runs
        .iter()
        .map(RunId::new)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;

    let axis = SweepAxis {
        models: args.models.clone(),
        temperatures: args.temperatures.clone(),
        top_ps: args.top_ps.clone(),
        top_ks: args.top_ks.clone(),
        max_tokens: args.max_tokens.clone(),
        system_prompts: args.system_prompts.clone(),
    };
    let plan =
        SweepPlan::new(&runs, &axis, args.repeats, args.max_cells).map_err(|e| e.to_string())?;

    // Verify source store exists before spawning any workers so mistyped paths fail cleanly.
    let _existing = FsLogStore::open_existing(&args.store).map_err(|e| e.to_string())?;

    let completed = run_cells_bounded(args, &plan).await?;

    let blend_result = match args.blend {
        Some(strategy) => {
            let mut blend_inputs_vec = Vec::with_capacity(completed.len());
            for item in &completed {
                let input = BlendInput::from_run_log(
                    &item.primary_log,
                    &item.cell.setup_label,
                    item.cell.case_run_id.as_str(),
                )
                .map_err(|e| e.to_string())?;
                blend_inputs_vec.push(input);
            }
            Some(execute_blend(
                &blend_inputs_vec,
                strategy,
                &[],
                args.min_pass_rate,
                None,
                None,
            )?)
        }
        None => None,
    };

    let cell_records: Vec<SweepCellResult> = completed
        .into_iter()
        .map(|item| {
            let status = match item.output.diff.milestone.fork_phase {
                RunPhase::Finished { status } => TrialStatus::from_finish_status(status),
                RunPhase::Pending | RunPhase::Running => TrialStatus::InfraError,
            };
            SweepCellResult {
                case_run_id: item.cell.case_run_id.as_str().to_owned(),
                setup_label: item.cell.setup_label,
                repeat_idx: item.cell.repeat_idx,
                fork_run: item.output.fork_run,
                status,
                prefix_state_hash: item.output.prefix_state_hash,
                verdict_changed: item.output.diff.milestone.verdict_changed,
                cost_micros_delta: item.output.diff.milestone.cost_micros_delta,
                latency_ms_delta: item.output.diff.milestone.latency_ms_delta,
            }
        })
        .collect();

    let out = SweepOutput {
        total_cells: cell_records.len(),
        concurrency: args.concurrency,
        provider: provider_name(args.provider).to_owned(),
        cells: cell_records,
        blend: blend_result,
    };

    if args.json {
        let rendered = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        print_human_sweep(&out);
    }
    Ok(())
}

async fn run_cells_bounded(
    args: &SweepArgs,
    plan: &SweepPlan,
) -> Result<Vec<CompletedCell>, String> {
    let mut set: JoinSet<Result<(usize, CompletedCell), String>> = JoinSet::new();
    let mut completed: Vec<(usize, CompletedCell)> = Vec::new();

    for (idx, cell) in plan.iter().enumerate() {
        while set.len() >= args.concurrency {
            if let Some(joined) = set.join_next().await {
                let item = joined.map_err(|e| format!("sweep worker task failed: {e}"))??;
                completed.push(item);
            }
        }

        let out_run = format!(
            "{}-sw{}-r{}",
            cell.case_run_id,
            idx,
            cell.repeat_idx.saturating_add(1)
        );
        let req = ForkRequest {
            store: args.store.clone(),
            run: cell.case_run_id.as_str().to_owned(),
            step: args.step,
            mode: args.mode.into(),
            provider: args.provider,
            base_url: args.base_url.clone(),
            api_key_env: args.api_key_env.clone(),
            overrides: cell.overrides.clone(),
            horizon: args.horizon,
            repeats: 1,
            out_run: Some(out_run),
        };

        set.spawn(async move {
            let (output, primary_log) = execute_single_fork(&req).await?;
            Ok((
                idx,
                CompletedCell {
                    cell,
                    output,
                    primary_log,
                },
            ))
        });
    }

    while let Some(joined) = set.join_next().await {
        let item = joined.map_err(|e| format!("sweep worker task failed: {e}"))??;
        completed.push(item);
    }

    completed.sort_by_key(|(idx, _)| *idx);
    Ok(completed.into_iter().map(|(_, item)| item).collect())
}

const fn provider_name(provider: ForkProviderArg) -> &'static str {
    match provider {
        ForkProviderArg::Replay => "replay",
        ForkProviderArg::OpenaiResponses => "openai-responses",
        ForkProviderArg::Anthropic => "anthropic",
        ForkProviderArg::GoogleGenai => "google-genai",
        ForkProviderArg::OpenaiChat => "openai-chat",
    }
}

fn print_human_sweep(out: &SweepOutput) {
    let mut summary = vec![
        ("Cells", out.total_cells.to_string()),
        ("Concurrency", out.concurrency.to_string()),
        ("Provider", out.provider.clone()),
    ];
    if let Some(blend) = &out.blend {
        summary.push((
            "Blend",
            format!("{} (winner={:?})", blend.strategy, blend.winner),
        ));
    }
    let table_rows: Vec<[String; 7]> = out
        .cells
        .iter()
        .map(|cell| {
            [
                cell.case_run_id.clone(),
                cell.setup_label.clone(),
                format!("r{}", cell.repeat_idx.saturating_add(1)),
                cell.fork_run.clone(),
                format!("{:?}", cell.status),
                cell.verdict_changed.to_string(),
                format!("{:+}us", cell.cost_micros_delta),
            ]
        })
        .collect();
    let table = crate::output::render_table(
        [
            "Run",
            "Setup",
            "Rep",
            "Fork",
            "Status",
            "Changed",
            "Cost Delta",
        ],
        table_rows,
        &[6],
    );
    crate::output::write_stdout_line(&crate::output::render_card(
        "Sweep Summary",
        &summary,
        &[table],
    ));
}
