//! `ceval` trace pipeline subcommands: `ingest`, `clean`, `label`, `blend`, and `export`.
//!
//! Thin CLI adapters over pure WASM-clean `eval_core::{otel, clean, label, blend, export}`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};
use eval_core::blend::{
    BlendInput, BlendResult, BlendStrategy, MinGate, ParetoFrontier, SliceRollup, WeightedAverage,
    blend_inputs,
};
use eval_core::clean::{CleanOptions, clean_run_log};
use eval_core::export::{
    CEVAL_TOKEN_PREFIX, MAX_CEVAL_TOKEN_BYTES, compile_static_eval, decode_ceval_token,
    encode_ceval_token,
};
use eval_core::keys::{CaseId, RunId};
use eval_core::label::{LabelRule, default_label_rules, label_run};
use eval_core::otel::{IngestOptions, TraceFormat, ingest_trace};
use eval_core::protocol::{LogStore as _, RunLog};
use eval_drivers::store::{
    DEFAULT_MAX_LOG_BYTES, DEFAULT_MAX_LOG_ENTRIES, FsLogStore, atomic_write_file,
    read_file_bounded, read_jsonl_bounded,
};
use serde::Serialize;

/// CLI arguments for `ceval ingest`.
#[derive(Debug, Args)]
pub(crate) struct IngestArgs {
    /// Path to the external trace file (`OTLP/JSON`, `PostHog` `$ai_*`, Claude Code, Codex, or AGY).
    pub input: PathBuf,
    /// Input trace format (`auto` detects format from payload structure).
    #[arg(long, value_enum, default_value_t = TraceFormatArg::Auto)]
    pub format: TraceFormatArg,
    /// Optional filesystem store root to persist the verified JSONL run log.
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Optional explicit run ID override for the ingested log.
    #[arg(long)]
    pub run_id: Option<String>,
    /// Optional explicit case ID override for the ingested log.
    #[arg(long)]
    pub case_id: Option<String>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// CLI enum mapping onto [`TraceFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum TraceFormatArg {
    Auto,
    Otlp,
    Posthog,
    ClaudeCode,
    Codex,
    Agy,
}

/// Feature toggles for `ceval clean`.
#[derive(Debug, Args)]
pub(crate) struct CleanFlags {
    /// Disable secret/token/JWT/PEM redaction.
    #[arg(long)]
    pub no_redact_secrets: bool,
    /// Disable email redaction.
    #[arg(long)]
    pub no_redact_emails: bool,
    /// Disable collapsing consecutive identical retry turns.
    #[arg(long)]
    pub no_collapse_retries: bool,
}

/// CLI arguments for `ceval clean`.
#[derive(Debug, Args)]
pub(crate) struct CleanArgs {
    /// Optional direct JSONL run log file path (mutually exclusive with `--run`).
    pub input: Option<PathBuf>,
    /// Filesystem store root containing `runs/<run_id>.jsonl`.
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Run identifier inside `--store` to clean.
    #[arg(long)]
    pub run: Option<String>,
    /// Output run identifier persisted into `--store` (defaults to `<run>-clean`).
    #[arg(long)]
    pub out_run: Option<String>,
    /// Optional output JSONL file path when writing outside `--store`.
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[command(flatten)]
    pub flags: CleanFlags,
    /// Extra exact sensitive literal to redact (repeatable).
    #[arg(long = "redact-literal")]
    pub redact_literals: Vec<String>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// CLI arguments for `ceval label`.
#[derive(Debug, Args)]
pub(crate) struct LabelArgs {
    /// Optional direct JSONL run log file path (mutually exclusive with `--run`).
    pub input: Option<PathBuf>,
    /// Filesystem store root containing `runs/<run_id>.jsonl`.
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Run identifier inside `--store` to label.
    #[arg(long)]
    pub run: Option<String>,
    /// Optional baseline run ID (in `--store`) or JSONL file path for regression labeling.
    #[arg(long)]
    pub baseline: Option<String>,
    /// Optional JSON file containing an array of [`LabelRule`] definitions.
    #[arg(long)]
    pub rules: Option<PathBuf>,
    /// Override cost threshold (micro-USD) for the default `high_cost` rule.
    #[arg(long)]
    pub max_cost_micros: Option<u64>,
    /// Override latency threshold (ms) for the default `high_latency` rule.
    #[arg(long)]
    pub max_latency_ms: Option<u64>,
    /// Add a `tool_used` rule formatted as `label=tool_name` (repeatable).
    #[arg(long = "tool-used")]
    pub tool_used: Vec<String>,
    /// Add a `text_contains` rule formatted as `label=needle` (repeatable).
    #[arg(long = "text-contains")]
    pub text_contains: Vec<String>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// CLI enum selecting a [`BlendStrategy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum BlendStrategyArg {
    Weighted,
    Pareto,
    MinGate,
    Slice,
}

/// CLI arguments for `ceval blend`.
#[derive(Debug, Args)]
pub(crate) struct BlendArgs {
    /// Filesystem store root containing `runs/<run_id>.jsonl`.
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Run identifiers to blend from `--store` (repeatable).
    #[arg(long = "run")]
    pub runs: Vec<String>,
    /// Optional JSON file containing an array of [`BlendInput`] records.
    #[arg(long)]
    pub inputs: Option<PathBuf>,
    /// Blending strategy to execute.
    #[arg(long, value_enum, default_value_t = BlendStrategyArg::Pareto)]
    pub strategy: BlendStrategyArg,
    /// Metric weight formatted as `metric=weight` for `--strategy weighted` (repeatable).
    #[arg(long = "weight")]
    pub weights: Vec<String>,
    /// Minimum pass rate (`0.0..=1.0`) for `--strategy min-gate` (default `0.8`).
    #[arg(long)]
    pub min_pass_rate: Option<f64>,
    /// Optional maximum cost in micro-USD for `--strategy min-gate`.
    #[arg(long)]
    pub max_cost_micros: Option<u64>,
    /// Optional maximum latency in ms for `--strategy min-gate`.
    #[arg(long)]
    pub max_latency_ms: Option<u64>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// CLI arguments for `ceval export`.
#[derive(Debug, Args)]
pub(crate) struct ExportArgs {
    /// Optional direct JSONL run log file path to encode.
    pub input: Option<PathBuf>,
    /// Filesystem store root containing `runs/<run_id>.jsonl` (or target store when decoding).
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Run identifier inside `--store` to compile and encode.
    #[arg(long)]
    pub run: Option<String>,
    /// Label to attach to the compiled static eval manifest (repeatable).
    #[arg(long = "label")]
    pub labels: Vec<String>,
    /// Decode and verify an existing `ceval1_` token string or file path instead of encoding.
    #[arg(long)]
    pub decode: Option<String>,
    /// Overwrite an existing run in `--store` when decoding a `ceval1_` token.
    #[arg(long)]
    pub force: bool,
    /// Optional output file path for the encoded `ceval1_` token.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Print only the raw `ceval1_` token to stdout (ideal for piping).
    #[arg(long)]
    pub token_only: bool,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct IngestSummary {
    detected_format: TraceFormat,
    run_id: String,
    case_id: Option<String>,
    state_hash: String,
    entries: usize,
    span_count: usize,
    model_calls: usize,
    tool_calls: usize,
    checks: usize,
    persisted: bool,
}

#[derive(Debug, Serialize)]
struct CleanSummary {
    source_run: String,
    cleaned_run: String,
    state_hash: String,
    entries: usize,
    redactions: u64,
    collapsed_entries: usize,
    persisted_path: Option<String>,
}

#[derive(Debug, Serialize)]
struct ExportSummary {
    source_run_id: String,
    case_id: String,
    source_state_hash: String,
    labels: Vec<String>,
    token_bytes: usize,
    token: String,
}

const MAX_TRACE_INPUT_BYTES: u64 = 32 * 1024 * 1024;

impl From<TraceFormatArg> for TraceFormat {
    fn from(value: TraceFormatArg) -> Self {
        match value {
            TraceFormatArg::Auto => Self::Auto,
            TraceFormatArg::Otlp => Self::OtlpJson,
            TraceFormatArg::Posthog => Self::PostHogAi,
            TraceFormatArg::ClaudeCode => Self::ClaudeCodeJsonl,
            TraceFormatArg::Codex => Self::CodexJsonl,
            TraceFormatArg::Agy => Self::AgyJsonl,
        }
    }
}

/// Executes `ceval ingest`.
///
/// # Errors
/// Returns an error if reading, format detection, replay verification, or store persistence fails.
pub(crate) fn run_ingest(args: &IngestArgs) -> Result<(), String> {
    let bytes = read_file_bounded(&args.input, MAX_TRACE_INPUT_BYTES).map_err(|e| e.to_string())?;
    let raw = String::from_utf8(bytes).map_err(|e| {
        format!(
            "trace file {} is not valid UTF-8: {e}",
            args.input.display()
        )
    })?;

    let opts = IngestOptions {
        format: args.format.into(),
        run_id: args
            .run_id
            .as_deref()
            .map(RunId::new)
            .transpose()
            .map_err(|e| e.to_string())?,
        case_id: args
            .case_id
            .as_deref()
            .map(CaseId::new)
            .transpose()
            .map_err(|e| e.to_string())?,
    };

    let report = ingest_trace(&raw, &opts).map_err(|e| e.to_string())?;
    let persisted = if let Some(store_path) = &args.store {
        let mut store = FsLogStore::open(store_path).map_err(|e| e.to_string())?;
        store
            .write_run_atomic(&report.run_log.run_id, &report.run_log.entries)
            .map_err(|e| e.to_string())?;
        true
    } else {
        false
    };

    let summary = IngestSummary {
        detected_format: report.detected_format,
        run_id: report.run_log.run_id.as_str().to_owned(),
        case_id: opts.case_id.map(|c| c.as_str().to_owned()),
        state_hash: report.state_hash.as_str().to_owned(),
        entries: report.run_log.entries.len(),
        span_count: report.span_count,
        model_calls: report.model_calls,
        tool_calls: report.tool_calls,
        checks: report.checks,
        persisted,
    };

    if args.json {
        let rendered = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        let rows = [
            ("Format", format!("{:?}", summary.detected_format)),
            ("Run", summary.run_id.clone()),
            ("Entries", summary.entries.to_string()),
            (
                "Counts",
                format!(
                    "spans={} models={} tools={} checks={}",
                    summary.span_count, summary.model_calls, summary.tool_calls, summary.checks
                ),
            ),
            ("Persisted", summary.persisted.to_string()),
        ];
        crate::output::write_stdout_line(&crate::output::render_card("Ingest Summary", &rows, &[]));
    }
    Ok(())
}

/// Executes `ceval clean`.
///
/// # Errors
/// Returns an error if loading, cleaning, replay verification, or saving fails.
pub(crate) fn run_clean(args: &CleanArgs) -> Result<(), String> {
    let mut source_log = load_run_log(
        args.store.as_deref(),
        args.run.as_deref(),
        args.input.as_deref(),
    )?;
    let source_run_name = source_log.run_id.as_str().to_owned();
    let target_run_id = match &args.out_run {
        Some(raw) => RunId::new(raw).map_err(|e| e.to_string())?,
        None => RunId::new(format!("{source_run_name}-clean")).map_err(|e| e.to_string())?,
    };
    source_log.run_id = target_run_id.clone();
    if let Some(first) = source_log.entries.first_mut()
        && let eval_core::protocol::LogEvent::RunStarted { run_id, .. } = &mut first.event
    {
        *run_id = target_run_id.clone();
    }

    let opts = CleanOptions {
        redact_secrets: !args.flags.no_redact_secrets,
        redact_emails: !args.flags.no_redact_emails,
        collapse_retries: !args.flags.no_collapse_retries,
        custom_literals: args.redact_literals.clone(),
    };

    let report = clean_run_log(&source_log, &opts).map_err(|e| e.to_string())?;

    let mut persisted_path: Option<String> = None;
    if let Some(out_file) = &args.out {
        write_jsonl_file(out_file, &report.run_log)?;
        persisted_path = Some(out_file.display().to_string());
    } else if let Some(store_path) = &args.store {
        let mut store = FsLogStore::open(store_path).map_err(|e| e.to_string())?;
        store
            .write_run_atomic(&target_run_id, &report.run_log.entries)
            .map_err(|e| e.to_string())?;
        let path = store.run_path(&target_run_id).map_err(|e| e.to_string())?;
        persisted_path = Some(path.display().to_string());
    }

    let summary = CleanSummary {
        source_run: source_run_name,
        cleaned_run: target_run_id.as_str().to_owned(),
        state_hash: report.state_hash.as_str().to_owned(),
        entries: report.run_log.entries.len(),
        redactions: report.redactions,
        collapsed_entries: report.collapsed_entries,
        persisted_path,
    };

    if args.json {
        let rendered = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        let mut rows = vec![
            ("Status", crate::output::render_badge_pass("CLEANED")),
            (
                "Run",
                format!("{} -> {}", summary.source_run, summary.cleaned_run),
            ),
            ("Entries", summary.entries.to_string()),
            ("Redactions", summary.redactions.to_string()),
            ("Collapsed", summary.collapsed_entries.to_string()),
        ];
        if let Some(path) = &summary.persisted_path {
            rows.push(("Output", path.clone()));
        }
        crate::output::write_stdout_line(&crate::output::render_card("Clean Summary", &rows, &[]));
    }
    Ok(())
}

/// Executes `ceval label`.
///
/// # Errors
/// Returns an error if loading run logs, parsing rules, or replay fails.
pub(crate) fn run_label(args: &LabelArgs) -> Result<(), String> {
    let run_log = load_run_log(
        args.store.as_deref(),
        args.run.as_deref(),
        args.input.as_deref(),
    )?;
    let baseline = match &args.baseline {
        Some(spec) => Some(load_baseline_log(args.store.as_deref(), spec)?),
        None => None,
    };
    let rules = build_label_rules(args)?;
    let report = label_run(&run_log, baseline.as_ref(), &rules).map_err(|e| e.to_string())?;

    if args.json {
        let rendered = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        let status_badge = if report.labels.is_empty() {
            crate::output::render_badge_pass("CLEAN")
        } else {
            crate::output::render_badge_warn(&format!("{} LABEL(S)", report.labels.len()))
        };
        let joined = if report.labels.is_empty() {
            "none".to_owned()
        } else {
            report.labels.join(", ")
        };
        let rows = [
            ("Status", status_badge),
            ("Run", report.run_id.as_str().to_owned()),
            ("Labels", joined),
        ];
        let mut blocks = Vec::new();
        if !report.hits.is_empty() {
            let hit_rows: Vec<[String; 2]> = report
                .hits
                .iter()
                .map(|hit| [hit.label.clone(), hit.reason.clone()])
                .collect();
            blocks.push(crate::output::render_table(
                ["Label", "Reason"],
                hit_rows,
                &[],
            ));
        }
        crate::output::write_stdout_line(&crate::output::render_card(
            "Label Summary",
            &rows,
            &blocks,
        ));
    }
    Ok(())
}

/// Executes `ceval blend`.
///
/// # Errors
/// Returns an error if loading inputs, parsing weights, or running the blend strategy fails.
pub(crate) fn run_blend(args: &BlendArgs) -> Result<(), String> {
    validate_blend_strategy_flags(
        args.strategy,
        &args.weights,
        args.min_pass_rate,
        args.max_cost_micros,
        args.max_latency_ms,
    )?;
    let inputs = load_blend_inputs(args)?;
    let result = execute_blend(
        &inputs,
        args.strategy,
        &args.weights,
        args.min_pass_rate,
        args.max_cost_micros,
        args.max_latency_ms,
    )?;

    if args.json {
        let rendered = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        let summary = [
            ("Strategy", result.strategy.clone()),
            ("Candidates", result.ranked.len().to_string()),
            ("Winner", format!("{:?}", result.winner)),
        ];
        let table_rows: Vec<[String; 7]> = result
            .ranked
            .iter()
            .map(|item| {
                [
                    item.id.clone(),
                    item.label.clone(),
                    format!("{:.4}", item.score),
                    format!("{:.4}", item.pass_rate),
                    format!("{}us", item.cost_micros),
                    format!("{}ms", item.latency_ms),
                    format!("gate={} pareto={}", item.passed_gate, item.pareto_optimal),
                ]
            })
            .collect();
        let table = crate::output::render_table(
            ["ID", "Label", "Score", "Pass", "Cost", "Latency", "Flags"],
            table_rows,
            &[2, 3, 4, 5],
        );
        crate::output::write_stdout_line(&crate::output::render_card(
            "Blend Ranking",
            &summary,
            &[table],
        ));
    }
    Ok(())
}

/// Executes `ceval export` (both encoding and `--decode` verification).
///
/// # Errors
/// Returns an error if encoding, decoding, checksum verification, replay, or I/O fails.
pub(crate) fn run_export(args: &ExportArgs) -> Result<(), String> {
    if let Some(decode_spec) = &args.decode {
        return run_export_decode(decode_spec, args.store.as_deref(), args.force, args.json);
    }

    let run_log = load_run_log(
        args.store.as_deref(),
        args.run.as_deref(),
        args.input.as_deref(),
    )?;
    let manifest = compile_static_eval(&run_log, args.labels.clone()).map_err(|e| e.to_string())?;
    let token = encode_ceval_token(&manifest).map_err(|e| e.to_string())?;

    if let Some(out_path) = &args.out {
        atomic_write_file(out_path, token.as_bytes()).map_err(|e| e.to_string())?;
    }

    if args.token_only {
        crate::output::write_stdout_line(&token);
        return Ok(());
    }

    let summary = ExportSummary {
        source_run_id: manifest.source_run_id.as_str().to_owned(),
        case_id: manifest.case_id.as_str().to_owned(),
        source_state_hash: manifest.source_state_hash.as_str().to_owned(),
        labels: manifest.labels,
        token_bytes: token.len(),
        token,
    };

    if args.json {
        let rendered = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        crate::output::write_stdout_line(&format!(
            "Exported {} ({} bytes, state_hash={})",
            summary.source_run_id, summary.token_bytes, summary.source_state_hash
        ));
        crate::output::write_stdout_line(&summary.token);
    }
    Ok(())
}

const DEFAULT_MIN_PASS_RATE: f64 = 0.8;

fn validate_blend_strategy_flags(
    strategy: BlendStrategyArg,
    raw_weights: &[String],
    min_pass_rate: Option<f64>,
    max_cost_micros: Option<u64>,
    max_latency_ms: Option<u64>,
) -> Result<(), String> {
    if !raw_weights.is_empty() && strategy != BlendStrategyArg::Weighted {
        return Err("--weight is only valid with --strategy weighted".to_owned());
    }
    if (min_pass_rate.is_some() || max_cost_micros.is_some() || max_latency_ms.is_some())
        && strategy != BlendStrategyArg::MinGate
    {
        return Err(
            "--min-pass-rate, --max-cost-micros, and --max-latency-ms are only valid with --strategy min-gate"
                .to_owned(),
        );
    }
    Ok(())
}

/// Shared blend strategy runner reused by `ceval blend` and `ceval sweep --blend`.
///
/// # Errors
/// Returns an error on invalid strategy parameters or empty inputs.
pub(crate) fn execute_blend(
    inputs: &[BlendInput],
    strategy: BlendStrategyArg,
    raw_weights: &[String],
    min_pass_rate: Option<f64>,
    max_cost_micros: Option<u64>,
    max_latency_ms: Option<u64>,
) -> Result<BlendResult, String> {
    validate_blend_strategy_flags(
        strategy,
        raw_weights,
        min_pass_rate,
        max_cost_micros,
        max_latency_ms,
    )?;
    let boxed: Box<dyn BlendStrategy> = match strategy {
        BlendStrategyArg::Weighted => {
            if raw_weights.is_empty() {
                Box::new(WeightedAverage::default())
            } else {
                let mut weights = BTreeMap::new();
                for pair in raw_weights {
                    let Some((metric, val_str)) = pair.split_once('=') else {
                        return Err(format!(
                            "invalid --weight '{pair}'; expected format metric=number"
                        ));
                    };
                    let trimmed_metric = metric.trim();
                    if trimmed_metric.is_empty() {
                        return Err(format!("invalid --weight '{pair}'; metric name is empty"));
                    }
                    let val: f64 = val_str
                        .parse()
                        .map_err(|_| format!("invalid weight number in '{pair}'"))?;
                    if weights.insert(trimmed_metric.to_owned(), val).is_some() {
                        return Err(format!("duplicate --weight metric '{trimmed_metric}'"));
                    }
                }
                Box::new(WeightedAverage { weights })
            }
        }
        BlendStrategyArg::Pareto => Box::new(ParetoFrontier),
        BlendStrategyArg::MinGate => Box::new(MinGate {
            min_pass_rate: min_pass_rate.unwrap_or(DEFAULT_MIN_PASS_RATE),
            max_cost_micros,
            max_latency_ms,
        }),
        BlendStrategyArg::Slice => Box::new(SliceRollup),
    };
    blend_inputs(inputs, boxed.as_ref()).map_err(|e| e.to_string())
}

fn run_export_decode(
    spec: &str,
    store_path: Option<&Path>,
    force: bool,
    json_out: bool,
) -> Result<(), String> {
    let token_str = if spec.trim().starts_with(CEVAL_TOKEN_PREFIX) {
        spec.trim().to_owned()
    } else {
        let cap = u64::try_from(MAX_CEVAL_TOKEN_BYTES.saturating_add(1024)).unwrap_or(u64::MAX);
        let bytes = read_file_bounded(Path::new(spec), cap).map_err(|e| e.to_string())?;
        String::from_utf8(bytes).map_err(|e| format!("token file '{spec}' is not UTF-8: {e}"))?
    };

    let manifest = decode_ceval_token(&token_str).map_err(|e| e.to_string())?;
    if let Some(store_dir) = store_path {
        let mut store = FsLogStore::open(store_dir).map_err(|e| e.to_string())?;
        let target_path = store
            .run_path(&manifest.run_log.run_id)
            .map_err(|e| e.to_string())?;
        if target_path.exists() && !force {
            return Err(format!(
                "run '{}' already exists in store {}; pass --force to overwrite",
                manifest.run_log.run_id,
                store_dir.display()
            ));
        }
        store
            .write_run_atomic(&manifest.run_log.run_id, &manifest.run_log.entries)
            .map_err(|e| e.to_string())?;
    }

    if json_out {
        let rendered = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        crate::output::write_stdout_line(&format!(
            "Decoded static eval: run={} case={} entries={} checks={} state_hash={}",
            manifest.source_run_id,
            manifest.case_id,
            manifest.run_log.entries.len(),
            manifest.checks.len(),
            manifest.source_state_hash
        ));
    }
    Ok(())
}

fn load_run_log(
    store_path: Option<&Path>,
    run: Option<&str>,
    input: Option<&Path>,
) -> Result<RunLog, String> {
    if let Some(path) = input {
        let entries = read_jsonl_bounded(path, DEFAULT_MAX_LOG_BYTES, DEFAULT_MAX_LOG_ENTRIES)
            .map_err(|e| e.to_string())?;
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("run");
        let run_id = match entries.first().and_then(|e| match &e.event {
            eval_core::protocol::LogEvent::RunStarted { run_id, .. } => Some(run_id.clone()),
            _ => None,
        }) {
            Some(id) => id,
            None => RunId::new(stem)
                .or_else(|_| RunId::new("run"))
                .map_err(|e| e.to_string())?,
        };
        return Ok(RunLog { run_id, entries });
    }
    let Some(store_dir) = store_path else {
        return Err(
            "provide either an input JSONL path or --store <DIR> --run <RUN_ID>".to_owned(),
        );
    };
    let Some(run_str) = run else {
        return Err("--run <RUN_ID> is required when reading from --store".to_owned());
    };
    let store = FsLogStore::open_existing(store_dir).map_err(|e| e.to_string())?;
    let run_id = RunId::new(run_str).map_err(|e| e.to_string())?;
    let entries = store.read_log(&run_id).map_err(|e| e.to_string())?;
    Ok(RunLog { run_id, entries })
}

fn load_baseline_log(store_path: Option<&Path>, spec: &str) -> Result<RunLog, String> {
    let as_path = Path::new(spec);
    if as_path.is_file() {
        return load_run_log(None, None, Some(as_path));
    }
    load_run_log(store_path, Some(spec), None)
}

fn build_label_rules(args: &LabelArgs) -> Result<Vec<LabelRule>, String> {
    let mut rules = if let Some(path) = &args.rules {
        let bytes = read_file_bounded(path, DEFAULT_MAX_LOG_BYTES).map_err(|e| e.to_string())?;
        serde_json::from_slice(&bytes)
            .map_err(|e| format!("invalid label rules JSON {}: {e}", path.display()))?
    } else {
        default_label_rules()
    };

    for rule in &mut rules {
        match rule {
            LabelRule::HighCostMicros { max_micros, .. } => {
                if let Some(override_cost) = args.max_cost_micros {
                    *max_micros = override_cost;
                }
            }
            LabelRule::HighLatencyMs { max_ms, .. } => {
                if let Some(override_lat) = args.max_latency_ms {
                    *max_ms = override_lat;
                }
            }
            _ => {}
        }
    }

    for pair in &args.tool_used {
        let Some((label, tool_name)) = pair.split_once('=') else {
            return Err(format!(
                "invalid --tool-used '{pair}'; expected format label=tool_name"
            ));
        };
        rules.push(LabelRule::ToolUsed {
            tool_name: tool_name.to_owned(),
            label: label.to_owned(),
        });
    }

    for pair in &args.text_contains {
        let Some((label, needle)) = pair.split_once('=') else {
            return Err(format!(
                "invalid --text-contains '{pair}'; expected format label=needle"
            ));
        };
        rules.push(LabelRule::TextContains {
            needle: needle.to_owned(),
            label: label.to_owned(),
        });
    }

    Ok(rules)
}

fn load_blend_inputs(args: &BlendArgs) -> Result<Vec<BlendInput>, String> {
    if let Some(path) = &args.inputs {
        let bytes = read_file_bounded(path, DEFAULT_MAX_LOG_BYTES).map_err(|e| e.to_string())?;
        return serde_json::from_slice(&bytes)
            .map_err(|e| format!("invalid blend inputs JSON {}: {e}", path.display()));
    }
    let Some(store_dir) = &args.store else {
        return Err("provide --inputs <JSON> or --store <DIR> --run <ID>...".to_owned());
    };
    if args.runs.is_empty() {
        return Err("provide at least one --run <ID> to blend".to_owned());
    }
    let store = FsLogStore::open_existing(store_dir).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(args.runs.len());
    for raw_id in &args.runs {
        let run_id = RunId::new(raw_id).map_err(|e| e.to_string())?;
        let entries = store.read_log(&run_id).map_err(|e| e.to_string())?;
        let log = RunLog {
            run_id: run_id.clone(),
            entries,
        };
        let input = BlendInput::from_run_log(&log, run_id.as_str(), "default")
            .map_err(|e| e.to_string())?;
        out.push(input);
    }
    Ok(out)
}

fn write_jsonl_file(path: &Path, log: &RunLog) -> Result<(), String> {
    let mut buf = Vec::new();
    for entry in &log.entries {
        let line = serde_json::to_string(entry).map_err(|e| e.to_string())?;
        buf.extend_from_slice(line.as_bytes());
        buf.push(b'\n');
    }
    atomic_write_file(path, &buf).map_err(|e| e.to_string())
}
