//! `ceval report`: generates a self-contained single-file monochrome Apple/shadcn
//! offline HTML diff and Evaluation Waterfall viewer (zero CDN, zero web server).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use clap::Args;
use eval_core::grade::TriageVerdict;
use eval_core::keys::{RunId, StepSeq};
use eval_core::protocol::{LogEntry, LogEvent, LogStore as _, RunLog, RunState, replay};
use eval_core::suite::{CaseTrialResult, SuiteCaseSummary, SuiteRunResult};
use eval_core::waterfall::{ForkMode, RunDiff, TurnDiffOp, diff_runs};
use eval_drivers::inference::load_image_data_url;
use eval_drivers::store::{
    DEFAULT_MAX_LOG_BYTES, DEFAULT_MAX_LOG_ENTRIES, FsLogStore, atomic_write_file,
    read_file_bounded, read_jsonl_bounded,
};
use eval_drivers::suite::MAX_SUITE_FILE_BYTES;

const MAX_ARTIFACTS_PER_SIDE: usize = 2;

/// CLI arguments for `ceval report`.
#[derive(Debug, Args)]
pub(crate) struct ReportArgs {
    /// Base run ID (with `--store`) or direct path to a `.jsonl` run file.
    #[arg(long)]
    pub base: Option<String>,
    /// Fork run ID (with `--store`) or direct path to a `.jsonl` run file.
    #[arg(long)]
    pub fork: Option<String>,
    /// Baseline `SuiteRunResult` JSON path for suite-level A/B diff HTML report.
    #[arg(long)]
    pub suite_base: Option<PathBuf>,
    /// Candidate `SuiteRunResult` JSON path for suite-level A/B diff HTML report.
    #[arg(long)]
    pub suite_cand: Option<PathBuf>,
    /// Optional filesystem store root when `--base`/`--fork` are run IDs.
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Optional step index `k` overriding the persisted `fork_after_step` in `RunStarted`.
    #[arg(long)]
    pub fork_after: Option<u64>,
    /// Output HTML file path.
    #[arg(long)]
    pub out: PathBuf,
}

const REPORT_CSS: &str = r"
:root {
  --bg: #fbfbfd;
  --card: #ffffff;
  --ink: #1d1d1f;
  --muted: #6e6e73;
  --border: #e5e5ea;
  --subtle: #f5f5f7;
  --add-bg: #eefaf0;
  --add-ink: #166534;
  --del-bg: #fef2f2;
  --del-ink: #991b1b;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', system-ui, sans-serif;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
main { max-width: 1120px; margin: 0 auto; padding: 36px 24px 64px; }
header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px; margin-bottom: 24px; }
h1 { margin: 0; font-size: 24px; font-weight: 600; letter-spacing: -0.02em; }
.subtitle { color: var(--muted); font-size: 14px; margin-top: 4px; }
.pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: var(--card); font-size: 12px; font-family: 'SF Mono', ui-monospace, monospace; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }
.kpi-label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 22px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; font-family: 'SF Mono', ui-monospace, monospace; }
h2 { margin: 0 0 12px; font-size: 16px; font-weight: 600; letter-spacing: -0.01em; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--muted); font-weight: 500; background: var(--subtle); }
code, .mono { font-family: 'SF Mono', ui-monospace, monospace; font-size: 12px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 12px; font-family: 'SF Mono', ui-monospace, monospace; margin: 2px 4px 2px 0; }
.badge-add { background: var(--add-bg); color: var(--add-ink); }
.badge-del { background: var(--del-bg); color: var(--del-ink); }
.badge-eq { background: var(--subtle); color: var(--ink); }
.op-row-insert { background: var(--add-bg); }
.op-row-delete { background: var(--del-bg); }
.svg-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; background: var(--subtle); padding: 12px; }
.artifact-case { border-top: 1px solid var(--border); padding-top: 16px; margin-top: 16px; }
.artifact-case:first-of-type { border-top: none; padding-top: 0; margin-top: 0; }
.artifact-case h3 { margin: 0 0 10px; font-size: 14px; font-weight: 600; }
.artifact-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.artifact-col-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 8px; }
.artifact-fig { margin: 0 0 10px; }
.artifact-img { width: 100%; height: auto; display: block; border: 1px solid var(--border); border-radius: 8px; background: var(--subtle); }
.artifact-caption { font-size: 11px; color: var(--muted); margin-top: 4px; font-family: 'SF Mono', ui-monospace, monospace; word-break: break-all; }
@media (max-width: 640px) { main { padding: 20px 14px 40px; } .artifact-grid { grid-template-columns: 1fr; } }
";

/// Executes `ceval report`.
///
/// # Errors
/// Returns an error if loading, replaying, diffing, or writing the HTML file fails.
pub(crate) fn run(args: &ReportArgs) -> Result<(), String> {
    let has_suite = args.suite_base.is_some() || args.suite_cand.is_some();
    let has_run = args.base.is_some() || args.fork.is_some();

    if has_suite && has_run {
        return Err(
            "cannot combine --suite-base/--suite-cand with --base/--fork; choose one mode"
                .to_owned(),
        );
    }

    if let (Some(base_path), Some(cand_path)) = (&args.suite_base, &args.suite_cand) {
        let base_bytes =
            read_file_bounded(base_path, MAX_SUITE_FILE_BYTES).map_err(|e| e.to_string())?;
        let cand_bytes =
            read_file_bounded(cand_path, MAX_SUITE_FILE_BYTES).map_err(|e| e.to_string())?;
        let base_suite: SuiteRunResult = serde_json::from_slice(&base_bytes)
            .map_err(|e| format!("failed to parse --suite-base {}: {e}", base_path.display()))?;
        let cand_suite: SuiteRunResult = serde_json::from_slice(&cand_bytes)
            .map_err(|e| format!("failed to parse --suite-cand {}: {e}", cand_path.display()))?;
        let base_dir = suite_parent_dir(base_path);
        let cand_dir = suite_parent_dir(cand_path);
        let html = render_suite_ab_html(&base_suite, &cand_suite, &base_dir, &cand_dir);
        atomic_write_file(&args.out, html.as_bytes()).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&format!(
            "Wrote offline suite A/B diff report: {} ({} bytes)",
            args.out.display(),
            html.len()
        ));
        return Ok(());
    }
    if has_suite {
        return Err("both --suite-base and --suite-cand must be provided".to_owned());
    }

    let (Some(base_ref), Some(fork_ref)) = (args.base.as_deref(), args.fork.as_deref()) else {
        return Err(
            "provide either --base and --fork, or --suite-base and --suite-cand".to_owned(),
        );
    };

    let base_log = load_run_log(base_ref, args.store.as_deref())?;
    let fork_log = load_run_log(fork_ref, args.store.as_deref())?;

    let base_state = replay(&base_log.entries).map_err(|e| e.to_string())?;
    let fork_state = replay(&fork_log.entries).map_err(|e| e.to_string())?;
    let explicit_fork_step = args.fork_after.map(StepSeq::new);
    let diff = diff_runs(&base_log, &fork_log, explicit_fork_step).map_err(|e| e.to_string())?;

    let html = render_offline_html(&base_log, &fork_log, &base_state, &fork_state, &diff);
    atomic_write_file(&args.out, html.as_bytes()).map_err(|e| e.to_string())?;
    crate::output::write_stdout_line(&format!(
        "Wrote offline waterfall report: {} ({} bytes)",
        args.out.display(),
        html.len()
    ));
    Ok(())
}

pub(crate) fn load_run_log(target: &str, store_root: Option<&Path>) -> Result<RunLog, String> {
    let candidate_path = Path::new(target);
    if candidate_path.is_file() {
        let entries = read_jsonl_bounded(
            candidate_path,
            DEFAULT_MAX_LOG_BYTES,
            DEFAULT_MAX_LOG_ENTRIES,
        )
        .map_err(|e| e.to_string())?;
        let state = replay(&entries).map_err(|e| e.to_string())?;
        let run_id = state.run_id.ok_or_else(|| {
            format!(
                "run log {} is missing RunStarted run_id",
                candidate_path.display()
            )
        })?;
        return Ok(RunLog { run_id, entries });
    }
    let root = store_root.ok_or_else(|| {
        format!("'{target}' is not a file on disk; pass --store <dir> to resolve a run ID")
    })?;
    let store = FsLogStore::open_existing(root).map_err(|e| e.to_string())?;
    let run_id = RunId::new(target).map_err(|e| e.to_string())?;
    let entries = store.read_log(&run_id).map_err(|e| e.to_string())?;
    let state = replay(&entries).map_err(|e| e.to_string())?;
    let canonical_id = state.run_id.unwrap_or(run_id);
    Ok(RunLog {
        run_id: canonical_id,
        entries,
    })
}

fn render_offline_html(
    base_log: &RunLog,
    fork_log: &RunLog,
    base_state: &RunState,
    fork_state: &RunState,
    diff: &RunDiff,
) -> String {
    let lineage = &diff.fork_lineage;
    let base_cut = lineage.fork_after_step;
    let fork_cut = lineage.projected_prefix_end_seq.or(base_cut);
    let fork_label = base_cut.map_or_else(|| "none".to_owned(), |s| format!("step {}", s.value()));
    let mode_label = format_mode_label(lineage.fork_mode);

    let kpi_cards = render_kpi_cards(diff);
    let svg_timeline =
        render_waterfall_svg(&base_log.entries, &fork_log.entries, base_cut, fork_cut);
    let milestone_section =
        render_milestone_section(base_log, fork_log, base_state, fork_state, diff, fork_cut);
    let suffix_rows = render_suffix_diff_rows(&diff.suffix.operations);

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Corbits Evals Waterfall — {base_id} vs {fork_id}</title>
<style>{css}</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Evaluation Waterfall Diff</h1>
      <div class="subtitle">Base <code>{base_id}</code> vs Fork <code>{fork_id}</code> · Offline self-contained report</div>
    </div>
    <div>
      <span class="pill">branch: {fork_label}</span>
      <span class="pill">mode: {mode_label}</span>
      <span class="pill">divergence: {first_div}</span>
    </div>
  </header>
  <section class="grid">{kpi_cards}</section>
  <section class="card"><h2>Waterfall Timeline</h2><div class="svg-wrap">{svg_timeline}</div></section>
  {milestone_section}
  <section class="card">
    <h2>Layer 2 — Canonical Myers/LCS Suffix Turn Diff</h2>
    <table>
      <thead><tr><th>#</th><th>Op</th><th>Turn Kind</th><th>Tool / Check</th><th>Args Hash</th></tr></thead>
      <tbody>{suffix_rows}</tbody>
    </table>
  </section>
</main>
</body>
</html>
"#,
        css = REPORT_CSS,
        base_id = escape_html(base_log.run_id.as_str()),
        fork_id = escape_html(fork_log.run_id.as_str()),
        fork_label = escape_html(&fork_label),
        mode_label = escape_html(mode_label),
        first_div = diff
            .suffix
            .first_divergence
            .map_or_else(|| "none".to_owned(), |idx| format!("op #{idx}")),
    )
}

fn render_milestone_section(
    base_log: &RunLog,
    fork_log: &RunLog,
    base_state: &RunState,
    fork_state: &RunState,
    diff: &RunDiff,
    fork_cut: Option<StepSeq>,
) -> String {
    let lineage = &diff.fork_lineage;
    let mode_label = format_mode_label(lineage.fork_mode);
    let parent_label = lineage.parent_run.as_ref().map_or("none", RunId::as_str);
    let projected_end_label =
        fork_cut.map_or_else(|| "none".to_owned(), |s| format!("step {}", s.value()));
    let findings_added = render_badge_list(&diff.milestone.findings_added, "badge-add", "None");
    let findings_removed = render_badge_list(&diff.milestone.findings_removed, "badge-del", "None");
    let findings_unchanged =
        render_badge_list(&diff.milestone.findings_unchanged, "badge-eq", "None");

    format!(
        r#"<section class="card">
    <h2>Layer 1 — Milestone, Lineage &amp; Contract Diff</h2>
    <table>
      <thead><tr><th>Metric</th><th>Base ({base_id})</th><th>Fork ({fork_id})</th></tr></thead>
      <tbody>
        <tr><td>Parent Run Lineage</td><td class="mono">{base_parent}</td><td class="mono">{parent_label}</td></tr>
        <tr><td>Fork Mode / Prefix Rewritten</td><td class="mono">-</td><td class="mono">{mode_label} / rewritten={prefix_rewritten} (prefix end: {projected_end_label}, overrides: {override_count})</td></tr>
        <tr><td>Steps</td><td class="mono">{base_steps}</td><td class="mono">{fork_steps}</td></tr>
        <tr><td>Final State Hash</td><td class="mono">{base_hash}</td><td class="mono">{fork_hash}</td></tr>
        <tr><td>Final World Hash</td><td class="mono">{base_world}</td><td class="mono">{fork_world}</td></tr>
        <tr><td>Findings Added</td><td colspan="2">{findings_added}</td></tr>
        <tr><td>Findings Removed</td><td colspan="2">{findings_removed}</td></tr>
        <tr><td>Findings Unchanged</td><td colspan="2">{findings_unchanged}</td></tr>
      </tbody>
    </table>
  </section>"#,
        base_id = escape_html(base_log.run_id.as_str()),
        fork_id = escape_html(fork_log.run_id.as_str()),
        base_parent = escape_html(base_state.parent_run.as_ref().map_or("root", RunId::as_str)),
        parent_label = escape_html(parent_label),
        mode_label = escape_html(mode_label),
        prefix_rewritten = lineage.prefix_rewritten,
        projected_end_label = escape_html(&projected_end_label),
        override_count = lineage.overrides.len(),
        base_steps = base_state.step_count,
        fork_steps = fork_state.step_count,
        base_hash = escape_html(short_hash(base_state.state_hash.as_str())),
        fork_hash = escape_html(short_hash(fork_state.state_hash.as_str())),
        base_world = escape_html(
            diff.milestone
                .base_world_hash
                .as_ref()
                .map_or("none", |h| short_hash(h.as_str()))
        ),
        fork_world = escape_html(
            diff.milestone
                .fork_world_hash
                .as_ref()
                .map_or("none", |h| short_hash(h.as_str()))
        ),
    )
}

const fn format_mode_label(mode: Option<ForkMode>) -> &'static str {
    match mode {
        Some(ForkMode::Projected) => "projected",
        Some(ForkMode::SuffixOnly) => "suffix_only",
        None => "unspecified",
    }
}

fn render_kpi_cards(diff: &RunDiff) -> String {
    let equal_count = diff
        .suffix
        .operations
        .iter()
        .filter(|op| matches!(op, TurnDiffOp::Equal { .. }))
        .count();
    let delete_count = diff
        .suffix
        .operations
        .iter()
        .filter(|op| matches!(op, TurnDiffOp::Delete { .. }))
        .count();
    let insert_count = diff
        .suffix
        .operations
        .iter()
        .filter(|op| matches!(op, TurnDiffOp::Insert { .. }))
        .count();

    format!(
        concat!(
            r#"<div class="card"><div class="kpi-label">Verdict</div><div class="kpi-value">{bv} &rarr; {fv}</div><div class="kpi-sub">changed={vc}</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Token Delta</div><div class="kpi-value">{id:+} in / {od:+} out</div><div class="kpi-sub">cached {cd:+}</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Cost &amp; Latency Delta</div><div class="kpi-value">{cost:+} us</div><div class="kpi-sub">latency {lat:+} ms</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Suffix Turn Ops</div><div class="kpi-value">{eq} eq / -{del} / +{ins}</div><div class="kpi-sub">world_hash_changed={wc}</div></div>"#
        ),
        bv = escape_html(diff.milestone.base_verdict.as_deref().unwrap_or("none")),
        fv = escape_html(diff.milestone.fork_verdict.as_deref().unwrap_or("none")),
        vc = diff.milestone.verdict_changed,
        id = diff.milestone.input_token_delta,
        od = diff.milestone.output_token_delta,
        cd = diff.milestone.cached_input_token_delta,
        cost = diff.milestone.cost_micros_delta,
        lat = diff.milestone.latency_ms_delta,
        eq = equal_count,
        del = delete_count,
        ins = insert_count,
        wc = diff.milestone.world_hash_changed,
    )
}

fn render_waterfall_svg(
    base_entries: &[LogEntry],
    fork_entries: &[LogEntry],
    base_step: Option<StepSeq>,
    fork_step: Option<StepSeq>,
) -> String {
    let max_len = base_entries.len().max(fork_entries.len()).max(1);
    let step_w = 88usize;
    let width = max_len.saturating_mul(step_w).saturating_add(160);
    let height = 168usize;
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Evaluation Waterfall Timeline">"#
    );
    let _ = write!(
        svg,
        r##"<text x="12" y="48" fill="#6e6e73" font-size="12" font-family="SF Mono, monospace">BASE</text>"##
    );
    let _ = write!(
        svg,
        r##"<text x="12" y="128" fill="#6e6e73" font-size="12" font-family="SF Mono, monospace">FORK</text>"##
    );

    let base_cut = base_step.map(StepSeq::value);
    let fork_cut = fork_step.map(StepSeq::value);
    for (idx, entry) in base_entries.iter().enumerate() {
        let x = 84_usize.saturating_add(idx.saturating_mul(step_w));
        let is_prefix = base_cut.is_some_and(|cut| entry.seq.value() <= cut);
        let fill = if is_prefix { "#1d1d1f" } else { "#ffffff" };
        let text_fill = if is_prefix { "#ffffff" } else { "#1d1d1f" };
        let label = short_event_label(&entry.event);
        if idx > 0 {
            let prev_x = 84_usize
                .saturating_add(idx.saturating_sub(1).saturating_mul(step_w))
                .saturating_add(72);
            let _ = write!(
                svg,
                r##"<line x1="{prev_x}" y1="44" x2="{x}" y2="44" stroke="#8e8e93" stroke-width="1.5"/>"##
            );
        }
        let _ = write!(
            svg,
            r##"<rect x="{x}" y="26" width="72" height="36" rx="7" fill="{fill}" stroke="#1d1d1f" stroke-width="1.2"/>"##
        );
        let _ = write!(
            svg,
            r#"<text x="{}" y="48" text-anchor="middle" fill="{text_fill}" font-size="10" font-family="SF Mono, monospace">{}:{}</text>"#,
            x.saturating_add(36),
            entry.seq.value(),
            escape_html(label)
        );
    }

    for (idx, entry) in fork_entries.iter().enumerate() {
        let x = 84_usize.saturating_add(idx.saturating_mul(step_w));
        let is_prefix = fork_cut.is_some_and(|cut| entry.seq.value() <= cut);
        let fill = if is_prefix { "#e5e5ea" } else { "#eefaf0" };
        let stroke = if is_prefix { "#8e8e93" } else { "#166534" };
        let label = short_event_label(&entry.event);
        if idx > 0 {
            let prev_x = 84_usize
                .saturating_add(idx.saturating_sub(1).saturating_mul(step_w))
                .saturating_add(72);
            let _ = write!(
                svg,
                r#"<line x1="{prev_x}" y1="124" x2="{x}" y2="124" stroke="{stroke}" stroke-width="1.5"/>"#
            );
        }
        if let Some(cut) = fork_cut
            && entry.seq.value() == cut.saturating_add(1)
            && idx > 0
        {
            let branch_x = 84_usize
                .saturating_add(idx.saturating_sub(1).saturating_mul(step_w))
                .saturating_add(36);
            let _ = write!(
                svg,
                r##"<path d="M {branch_x} 62 L {branch_x} 94 L {x} 124" fill="none" stroke="#166534" stroke-width="1.8" stroke-dasharray="4 3"/>"##
            );
        }
        let _ = write!(
            svg,
            r#"<rect x="{x}" y="106" width="72" height="36" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>"#
        );
        let _ = write!(
            svg,
            r##"<text x="{}" y="128" text-anchor="middle" fill="#1d1d1f" font-size="10" font-family="SF Mono, monospace">{}:{}</text>"##,
            x.saturating_add(36),
            entry.seq.value(),
            escape_html(label)
        );
    }

    svg.push_str("</svg>");
    svg
}

fn render_suffix_diff_rows(ops: &[TurnDiffOp]) -> String {
    if ops.is_empty() {
        return r#"<tr><td colspan="5">No post-fork suffix operations.</td></tr>"#.to_owned();
    }
    let mut out = String::new();
    for (idx, op) in ops.iter().enumerate() {
        let (row_cls, badge_cls, tag, sig) = match op {
            TurnDiffOp::Equal { signature } => ("", "badge-eq", "EQUAL", signature),
            TurnDiffOp::Delete { signature } => ("op-row-delete", "badge-del", "DELETE", signature),
            TurnDiffOp::Insert { signature } => ("op-row-insert", "badge-add", "INSERT", signature),
        };
        let tool = sig.tool_name.as_deref().unwrap_or("-");
        let _ = write!(
            out,
            r#"<tr class="{row_cls}"><td class="mono">{idx}</td><td><span class="badge {badge_cls}">{tag}</span></td><td class="mono">{:?}</td><td class="mono">{}</td><td class="mono">{}</td></tr>"#,
            sig.kind,
            escape_html(tool),
            escape_html(short_hash(sig.args_hash.as_str()))
        );
    }
    out
}

fn render_badge_list(items: &[String], badge_cls: &str, empty_label: &str) -> String {
    if items.is_empty() {
        return format!(r#"<span class="mono">{empty_label}</span>"#);
    }
    let mut out = String::new();
    for item in items {
        let _ = write!(
            out,
            r#"<span class="badge {badge_cls}">{}</span>"#,
            escape_html(item)
        );
    }
    out
}

const fn short_event_label(event: &LogEvent) -> &'static str {
    match event {
        LogEvent::RunStarted { .. } => "START",
        LogEvent::ModelCalled { .. } => "M_CALL",
        LogEvent::ModelReplied { .. } => "M_REP",
        LogEvent::ToolCalled { .. } => "T_CALL",
        LogEvent::ToolReplied { .. } => "T_REP",
        LogEvent::ClockRead { .. } => "CLOCK",
        LogEvent::RandomDrawn { .. } => "RAND",
        LogEvent::CheckEvaluated { .. } => "CHECK",
        LogEvent::RunFinished { .. } => "DONE",
    }
}

fn suite_trial_and_check_counts(suite: &SuiteRunResult) -> (u32, u32, u32, u32) {
    let mut passed_trials = 0u32;
    let mut completed_trials = 0u32;
    let mut passed_checks = 0u32;
    let mut total_checks = 0u32;
    for case in &suite.cases {
        passed_trials = passed_trials.saturating_add(case.passed_trials);
        completed_trials = completed_trials.saturating_add(case.completed_trials);
        passed_checks = passed_checks.saturating_add(case.passed_checks);
        total_checks = total_checks.saturating_add(case.total_checks);
    }
    (passed_trials, completed_trials, passed_checks, total_checks)
}

fn render_app_ab_kpi_cards(base: &SuiteRunResult, cand: &SuiteRunResult) -> String {
    let ba = &base.aggregate;
    let ca = &cand.aggregate;
    let (bp, bc, bpc, btc) = suite_trial_and_check_counts(base);
    let (cp, cc, cpc, ctc) = suite_trial_and_check_counts(cand);
    let b_rate = if bc == 0 {
        0.0
    } else {
        f64::from(bp) / f64::from(bc) * 100.0
    };
    let c_rate = if cc == 0 {
        0.0
    } else {
        f64::from(cp) / f64::from(cc) * 100.0
    };
    let rate_delta = c_rate - b_rate;
    let checks_delta = i64::from(cpc).saturating_sub(i64::from(bpc));
    let lat_delta = ca.mean_latency_ms - ba.mean_latency_ms;
    let tok_delta = ca.mean_total_tokens - ba.mean_total_tokens;
    let tool_delta = ca.mean_tool_calls - ba.mean_tool_calls;
    let refused_delta = signed_delta(ba.total_refused_tool_calls, ca.total_refused_tool_calls);
    let nc_delta = signed_delta(ba.non_completed_trials, ca.non_completed_trials);
    let pass_at_k_card = format_opt_metric_card("pass@k", ba.mean_pass_at_k, ca.mean_pass_at_k);
    let pass_pow_k_card = format_opt_metric_card("pass^k", ba.mean_pass_pow_k, ca.mean_pass_pow_k);

    format!(
        concat!(
            r#"<div class="card"><div class="kpi-label">Pass Rate</div><div class="kpi-value">{b_rate:.1}% &rarr; {c_rate:.1}%</div><div class="kpi-sub">delta {rate_delta:+.1}pp ({bp}/{bc} &rarr; {cp}/{cc})</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Checks</div><div class="kpi-value">{bpc}/{btc} &rarr; {cpc}/{ctc}</div><div class="kpi-sub">delta {checks_delta:+} passed</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Avg Latency</div><div class="kpi-value">{blat:.1}ms &rarr; {clat:.1}ms</div><div class="kpi-sub">delta {dlat:+.1} ms</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Mean Tokens</div><div class="kpi-value">{btok:.0} &rarr; {ctok:.0}</div><div class="kpi-sub">delta {dtok:+.0} (prompt {bptok:.0} &rarr; {cptok:.0})</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Tool Calls</div><div class="kpi-value">{btools:.1} &rarr; {ctools:.1}</div><div class="kpi-sub">delta {dtools:+.1} / trial</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Refused Tools</div><div class="kpi-value">{bref} &rarr; {cref}</div><div class="kpi-sub">delta {dref:+}</div></div>"#,
            "{pass_at_k_card}",
            "{pass_pow_k_card}",
            r#"<div class="card"><div class="kpi-label">Non-Completed Trials</div><div class="kpi-value">{bnc} &rarr; {cnc}</div><div class="kpi-sub">delta {dnc:+} (fail-closed)</div></div>"#
        ),
        b_rate = b_rate,
        c_rate = c_rate,
        rate_delta = rate_delta,
        bp = bp,
        bc = bc,
        cp = cp,
        cc = cc,
        bpc = bpc,
        btc = btc,
        cpc = cpc,
        ctc = ctc,
        checks_delta = checks_delta,
        blat = ba.mean_latency_ms,
        clat = ca.mean_latency_ms,
        dlat = lat_delta,
        btok = ba.mean_total_tokens,
        ctok = ca.mean_total_tokens,
        dtok = tok_delta,
        bptok = ba.mean_prompt_tokens,
        cptok = ca.mean_prompt_tokens,
        btools = ba.mean_tool_calls,
        ctools = ca.mean_tool_calls,
        dtools = tool_delta,
        bref = ba.total_refused_tool_calls,
        cref = ca.total_refused_tool_calls,
        dref = refused_delta,
        pass_at_k_card = pass_at_k_card,
        pass_pow_k_card = pass_pow_k_card,
        bnc = ba.non_completed_trials,
        cnc = ca.non_completed_trials,
        dnc = nc_delta,
    )
}

fn render_suite_ab_kpi_cards(
    base: &SuiteRunResult,
    cand: &SuiteRunResult,
    show_review: bool,
) -> String {
    if !show_review {
        return render_app_ab_kpi_cards(base, cand);
    }
    let ba = &base.aggregate;
    let ca = &cand.aggregate;
    let lat_delta = ca.mean_latency_ms - ba.mean_latency_ms;
    let tok_delta = ca.mean_total_tokens - ba.mean_total_tokens;
    let tool_delta = ca.mean_tool_calls - ba.mean_tool_calls;
    let refused_delta = signed_delta(ba.total_refused_tool_calls, ca.total_refused_tool_calls);
    let nc_delta = signed_delta(ba.non_completed_trials, ca.non_completed_trials);
    let pass_at_k_card = format_opt_metric_card("pass@k", ba.mean_pass_at_k, ca.mean_pass_at_k);
    let pass_pow_k_card = format_opt_metric_card("pass^k", ba.mean_pass_pow_k, ca.mean_pass_pow_k);

    let f1_delta = ca.f1 - ba.f1;
    let prec_delta = ca.precision - ba.precision;
    let rec_delta = ca.recall - ba.recall;
    let false_alarm_delta = (ca.clean_pr_false_alarm_rate - ba.clean_pr_false_alarm_rate) * 100.0;

    format!(
        concat!(
            r#"<div class="card"><div class="kpi-label">F1 Score</div><div class="kpi-value">{bf1:.4} &rarr; {cf1:.4}</div><div class="kpi-sub">delta {df1:+.4}</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Precision / Recall</div><div class="kpi-value">{bp:.3}/{br:.3} &rarr; {cp:.3}/{cr:.3}</div><div class="kpi-sub">P {dp:+.4} · R {dr:+.4}</div></div>"#,
            "{pass_at_k_card}",
            "{pass_pow_k_card}",
            r#"<div class="card"><div class="kpi-label">Clean-PR False Alarm</div><div class="kpi-value">{bfa:.1}% &rarr; {cfa:.1}%</div><div class="kpi-sub">delta {dfa:+.2}pp ({bfa_n}/{bclean} &rarr; {cfa_n}/{cclean})</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Mean Wall Latency</div><div class="kpi-value">{blat:.1}ms &rarr; {clat:.1}ms</div><div class="kpi-sub">delta {dlat:+.1} ms</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Mean Tokens</div><div class="kpi-value">{btok:.0} &rarr; {ctok:.0}</div><div class="kpi-sub">delta {dtok:+.0} (prompt {bptok:.0} &rarr; {cptok:.0})</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Tool Calls</div><div class="kpi-value">{btools:.1} &rarr; {ctools:.1}</div><div class="kpi-sub">delta {dtools:+.1} / trial</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Refused Tools</div><div class="kpi-value">{bref} &rarr; {cref}</div><div class="kpi-sub">delta {dref:+}</div></div>"#,
            r#"<div class="card"><div class="kpi-label">Non-Completed Trials</div><div class="kpi-value">{bnc} &rarr; {cnc}</div><div class="kpi-sub">delta {dnc:+} (fail-closed)</div></div>"#
        ),
        bf1 = ba.f1,
        cf1 = ca.f1,
        df1 = f1_delta,
        bp = ba.precision,
        br = ba.recall,
        cp = ca.precision,
        cr = ca.recall,
        dp = prec_delta,
        dr = rec_delta,
        pass_at_k_card = pass_at_k_card,
        pass_pow_k_card = pass_pow_k_card,
        bfa = ba.clean_pr_false_alarm_rate * 100.0,
        cfa = ca.clean_pr_false_alarm_rate * 100.0,
        dfa = false_alarm_delta,
        bfa_n = ba.clean_pr_false_alarms,
        bclean = ba.clean_prs,
        cfa_n = ca.clean_pr_false_alarms,
        cclean = ca.clean_prs,
        blat = ba.mean_latency_ms,
        clat = ca.mean_latency_ms,
        dlat = lat_delta,
        btok = ba.mean_total_tokens,
        ctok = ca.mean_total_tokens,
        dtok = tok_delta,
        bptok = ba.mean_prompt_tokens,
        cptok = ca.mean_prompt_tokens,
        btools = ba.mean_tool_calls,
        ctools = ca.mean_tool_calls,
        dtools = tool_delta,
        bref = ba.total_refused_tool_calls,
        cref = ca.total_refused_tool_calls,
        dref = refused_delta,
        bnc = ba.non_completed_trials,
        cnc = ca.non_completed_trials,
        dnc = nc_delta,
    )
}

fn render_suite_ab_html(
    base: &SuiteRunResult,
    cand: &SuiteRunResult,
    base_dir: &Path,
    cand_dir: &Path,
) -> String {
    let ba = &base.aggregate;
    let ca = &cand.aggregate;
    let show_review = base.show_review_metrics() || cand.show_review_metrics();
    let kpi_cards = render_suite_ab_kpi_cards(base, cand, show_review);
    let case_rows = render_suite_case_diff_rows(&base.cases, &cand.cases, show_review);
    let table_head = if show_review {
        concat!(
            "<th>Case</th>",
            "<th>TP / FP / FN Delta</th>",
            "<th>Verdict</th>",
            "<th>Checks</th>",
            "<th>Trial Stability</th>",
            "<th>Tokens / Tools</th>",
            "<th>Latency</th>"
        )
    } else {
        concat!(
            "<th>Case</th>",
            "<th>Checks</th>",
            "<th>Trial Stability</th>",
            "<th>Tokens / Tools</th>",
            "<th>Latency</th>"
        )
    };
    let gallery_section =
        render_artifact_gallery_section(&base.trials, &cand.trials, base_dir, cand_dir);

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Corbits Evals Suite A/B Diff — {base_name} vs {cand_name}</title>
<style>{css}</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Suite A/B Diff Report</h1>
      <div class="subtitle">Base <code>{base_name}</code> vs Candidate <code>{cand_name}</code> · Offline monochrome comparison</div>
    </div>
    <div>
      <span class="pill">cases: {b_cases} &rarr; {c_cases}</span>
      <span class="pill">trials/case: {b_trials} &rarr; {c_trials}</span>
      <span class="pill">gate: {gate}</span>
    </div>
  </header>
  <section class="grid">{kpi_cards}</section>
  <section class="card">
    <h2>Per-Case Comparison</h2>
    <table>
      <thead>
        <tr>
          {table_head}
        </tr>
      </thead>
      <tbody>{case_rows}</tbody>
    </table>
  </section>
  {gallery_section}
</main>
</body>
</html>
"#,
        css = REPORT_CSS,
        base_name = escape_html(&base.suite_name),
        cand_name = escape_html(&cand.suite_name),
        b_cases = ba.total_cases,
        c_cases = ca.total_cases,
        b_trials = ba.trials_per_case,
        c_trials = ca.trials_per_case,
        gate = if cand.gate_passed { "PASS" } else { "FAIL" },
    )
}

fn format_opt_metric_card(label: &str, base: Option<f64>, cand: Option<f64>) -> String {
    let b_str = base.map_or_else(|| "n/a".to_owned(), |v| format!("{v:.4}"));
    let c_str = cand.map_or_else(|| "n/a".to_owned(), |v| format!("{v:.4}"));
    let delta_str = match (base, cand) {
        (Some(b), Some(c)) => format!("delta {:+.4}", c - b),
        _ => "delta n/a".to_owned(),
    };
    format!(
        r#"<div class="card"><div class="kpi-label">{label}</div><div class="kpi-value">{b_str} &rarr; {c_str}</div><div class="kpi-sub">{delta_str}</div></div>"#
    )
}

fn render_suite_case_diff_rows(
    base_cases: &[SuiteCaseSummary],
    cand_cases: &[SuiteCaseSummary],
    show_review: bool,
) -> String {
    let base_map: BTreeMap<&str, &SuiteCaseSummary> =
        base_cases.iter().map(|c| (c.case_id.as_str(), c)).collect();
    let cand_map: BTreeMap<&str, &SuiteCaseSummary> =
        cand_cases.iter().map(|c| (c.case_id.as_str(), c)).collect();
    let all_ids: BTreeSet<&str> = base_map.keys().chain(cand_map.keys()).copied().collect();

    if all_ids.is_empty() {
        let cols = if show_review { 7 } else { 5 };
        return format!(r#"<tr><td colspan="{cols}">No cases in suite results.</td></tr>"#);
    }

    let mut out = String::new();
    for id in all_ids {
        let b = base_map.get(id).copied();
        let c = cand_map.get(id).copied();

        let b_g1 = b.is_some_and(|x| x.gate1_all_passed);
        let c_g1 = c.is_some_and(|x| x.gate1_all_passed);
        let g1_badge = match (b_g1, c_g1) {
            (true, true) => r#"<span class="badge badge-eq">PASS</span>"#,
            (false, true) => r#"<span class="badge badge-add">FAIL &rarr; PASS</span>"#,
            (true, false) => r#"<span class="badge badge-del">PASS &rarr; FAIL</span>"#,
            (false, false) => r#"<span class="badge badge-del">FAIL</span>"#,
        };

        let stability = format!(
            "{}/{} &rarr; {}/{}",
            b.map_or(0, |x| x.passed_trials),
            b.map_or(0, |x| x.completed_trials),
            c.map_or(0, |x| x.passed_trials),
            c.map_or(0, |x| x.completed_trials),
        );
        let tok_tools_cell = format!(
            "{:.0} &rarr; {:.0} tok · {:.1} &rarr; {:.1} tools (refused {} &rarr; {})",
            b.map_or(0.0, |x| x.mean_total_tokens),
            c.map_or(0.0, |x| x.mean_total_tokens),
            b.map_or(0.0, |x| x.mean_tool_calls),
            c.map_or(0.0, |x| x.mean_tool_calls),
            b.map_or(0, |x| x.total_refused_tool_calls),
            c.map_or(0, |x| x.total_refused_tool_calls),
        );
        let lat_cell = format!(
            "{:.0}ms &rarr; {:.0}ms",
            b.map_or(0.0, |x| x.mean_latency_ms),
            c.map_or(0.0, |x| x.mean_latency_ms),
        );

        let row_cls = if b_g1 && !c_g1 {
            "op-row-delete"
        } else if !b_g1 && c_g1 {
            "op-row-insert"
        } else {
            ""
        };

        if show_review {
            let delta_hits = signed_delta(b.map_or(0, |x| x.tp), c.map_or(0, |x| x.tp));
            let delta_false_pos = signed_delta(b.map_or(0, |x| x.fp), c.map_or(0, |x| x.fp));
            let delta_misses =
                signed_delta(b.map_or(0, |x| x.fn_count), c.map_or(0, |x| x.fn_count));
            let tp_fp_fn = format!(
                "{}/{}/{} &rarr; {}/{}/{} ({delta_hits:+}/{delta_false_pos:+}/{delta_misses:+})",
                b.map_or(0, |x| x.tp),
                b.map_or(0, |x| x.fp),
                b.map_or(0, |x| x.fn_count),
                c.map_or(0, |x| x.tp),
                c.map_or(0, |x| x.fp),
                c.map_or(0, |x| x.fn_count),
            );
            let b_verdict = b.and_then(|x| x.last_verdict);
            let c_verdict = c.and_then(|x| x.last_verdict);
            let verdict_cell = if b_verdict == c_verdict {
                format!(
                    r#"<span class="badge badge-eq">{}</span>"#,
                    format_verdict(c_verdict)
                )
            } else {
                format!(
                    r#"<span class="badge badge-del">{} &rarr; {}</span>"#,
                    format_verdict(b_verdict),
                    format_verdict(c_verdict)
                )
            };
            let _ = write!(
                out,
                r#"<tr class="{row_cls}"><td class="mono">{id}</td><td class="mono">{tp_fp_fn}</td><td>{verdict_cell}</td><td>{g1_badge}</td><td class="mono">{stability}</td><td class="mono">{tok_tools_cell}</td><td class="mono">{lat_cell}</td></tr>"#,
                id = escape_html(id),
            );
        } else {
            let checks_cell = format!(
                "{g1_badge} <span class=\"mono\">{}/{} &rarr; {}/{}</span>",
                b.map_or(0, |x| x.passed_checks),
                b.map_or(0, |x| x.total_checks),
                c.map_or(0, |x| x.passed_checks),
                c.map_or(0, |x| x.total_checks),
            );
            let _ = write!(
                out,
                r#"<tr class="{row_cls}"><td class="mono">{id}</td><td>{checks_cell}</td><td class="mono">{stability}</td><td class="mono">{tok_tools_cell}</td><td class="mono">{lat_cell}</td></tr>"#,
                id = escape_html(id),
            );
        }
    }
    out
}

fn suite_parent_dir(path: &Path) -> PathBuf {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

fn render_artifact_gallery_section(
    base_trials: &[CaseTrialResult],
    cand_trials: &[CaseTrialResult],
    base_dir: &Path,
    cand_dir: &Path,
) -> String {
    let base_map = collect_case_artifact_data_urls(base_trials, base_dir);
    let cand_map = collect_case_artifact_data_urls(cand_trials, cand_dir);
    let all_ids: BTreeSet<&str> = base_map
        .keys()
        .chain(cand_map.keys())
        .map(String::as_str)
        .collect();
    if all_ids.is_empty() {
        return String::new();
    }

    let mut body = String::new();
    for id in all_ids {
        let base_imgs = base_map.get(id).map_or(&[][..], Vec::as_slice);
        let cand_imgs = cand_map.get(id).map_or(&[][..], Vec::as_slice);
        let base_col = render_artifact_column("Baseline", base_imgs);
        let cand_col = render_artifact_column("Candidate", cand_imgs);
        let _ = write!(
            body,
            r#"<div class="artifact-case"><h3 class="mono">{id}</h3><div class="artifact-grid">{base_col}{cand_col}</div></div>"#,
            id = escape_html(id),
        );
    }

    format!(r#"<section class="card"><h2>Baseline vs Candidate Artifacts</h2>{body}</section>"#)
}

fn resolve_confined_artifact_path(canonical_base_dir: &Path, raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if clean.as_os_str().is_empty() {
        return None;
    }
    let candidate = canonical_base_dir.join(clean);
    let canonical_candidate = candidate.canonicalize().ok()?;
    if !canonical_candidate.starts_with(canonical_base_dir) {
        return None;
    }
    Some(canonical_candidate)
}

fn collect_case_artifact_data_urls(
    trials: &[CaseTrialResult],
    base_dir: &Path,
) -> BTreeMap<String, Vec<(String, String)>> {
    let Ok(canonical_base_dir) = base_dir.canonicalize() else {
        return BTreeMap::new();
    };
    let mut by_case: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut seen: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for trial in trials {
        if trial.artifacts.is_empty() {
            continue;
        }
        let case_key = trial.case_id.as_str().to_owned();
        let entry = by_case.entry(case_key.clone()).or_default();
        let seen_paths = seen.entry(case_key).or_default();
        for artifact in &trial.artifacts {
            if entry.len() >= MAX_ARTIFACTS_PER_SIDE {
                break;
            }
            if !seen_paths.insert(artifact.clone()) {
                continue;
            }
            let Some(resolved) = resolve_confined_artifact_path(&canonical_base_dir, artifact)
            else {
                continue;
            };
            if let Ok(data_url) = load_image_data_url(&resolved) {
                let label = Path::new(artifact)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(artifact.as_str())
                    .to_owned();
                entry.push((label, data_url));
            }
        }
    }

    by_case.retain(|_, imgs| !imgs.is_empty());
    by_case
}

fn render_artifact_column(heading: &str, images: &[(String, String)]) -> String {
    let mut out = format!(r#"<div><div class="artifact-col-label">{heading}</div>"#);
    if images.is_empty() {
        out.push_str(r#"<div class="mono">No image artifacts.</div>"#);
    } else {
        for (label, data_url) in images {
            let _ = write!(
                out,
                r#"<figure class="artifact-fig"><img class="artifact-img" src="{src}" alt="{alt}"><figcaption class="artifact-caption">{alt}</figcaption></figure>"#,
                src = escape_html(data_url),
                alt = escape_html(label),
            );
        }
    }
    out.push_str("</div>");
    out
}

fn signed_delta(base: usize, cand: usize) -> i64 {
    i64::try_from(cand)
        .unwrap_or(i64::MAX)
        .saturating_sub(i64::try_from(base).unwrap_or(i64::MAX))
}

const fn format_verdict(v: Option<TriageVerdict>) -> &'static str {
    match v {
        Some(TriageVerdict::Approve) => "approve",
        Some(TriageVerdict::Comment) => "comment",
        Some(TriageVerdict::RequestChanges) => "request_changes",
        Some(TriageVerdict::Block) => "block",
        None => "none",
    }
}

fn short_hash(hex: &str) -> &str {
    hex.get(..12).unwrap_or(hex)
}

fn escape_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}
