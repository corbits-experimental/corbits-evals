//! `ceval score`: scores Martian 50 `evaluations.json`, Triage JSON report files/dirs,
//! recorded JSONL run logs, or Gate 2 System One / Gate 3 cached `InferenceClient` pair files.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};
use eval_core::grade::{TriageVerdict, TrialStatus, check_clean_pr, check_verdict};
use eval_core::keys::{CaseId, ContentHash, RunId};
use eval_core::protocol::{
    InferenceContentPart, InferenceFailureKind, InferenceMessage, InferenceRequest, InferenceRole,
    LogStore as _, RunPhase, SystemOneBand, SystemOneQuestion, replay,
};
use eval_core::suite::{CaseTrialResult, SuiteCase};
use eval_drivers::inference::{InferenceClient, ProviderConfig, ProviderKind};
use eval_drivers::martian::{
    MartianEvaluationsMap, MartianToolScoreReport, TriageReport, load_martian_evaluations,
    load_triage_report, load_triage_report_dir, score_martian_evaluations,
};
use eval_drivers::pair_cache::{PairCache, PairJudgeEntry};
use eval_drivers::store::{
    DEFAULT_MAX_LOG_BYTES, DEFAULT_MAX_LOG_ENTRIES, FsLogStore, read_file_bounded,
    read_jsonl_bounded,
};
use eval_drivers::suite::{
    JudgeConfig, ScoreTriageCaseParams, load_golden_findings, load_suite_case,
    parse_judge_match_response, score_triage_case,
};
use eval_drivers::system_one::{
    SystemOneClient, SystemOneOutcome, SystemOneQuestionKind, SystemOneTypedRequest,
};
use serde::{Deserialize, Serialize};

/// CLI arguments for `ceval score`.
#[derive(Debug, Args)]
pub(crate) struct ScoreArgs {
    /// Path to Martian `evaluations.json`, Triage JSON report (file or dir), judge pairs JSON, or run `.jsonl` (or run ID with `--store`).
    pub target: String,
    /// Optional store root when `target` is a run ID.
    #[arg(long)]
    pub store: Option<PathBuf>,
    /// Filter to a single tool key when scoring Martian `evaluations.json`.
    #[arg(long)]
    pub tool: Option<String>,
    /// Enforce Gate 1 clean-PR zero-finding check on Triage report inputs.
    #[arg(long)]
    pub clean_pr: bool,
    /// Expected Gate 1 verdict when scoring Triage report inputs.
    #[arg(long, value_enum)]
    pub expected_verdict: Option<VerdictArg>,
    /// Optional `SuiteCase` JSON/TOML file for end-to-end `TriageReport` scoring (all Gate 1 checks + finding matcher).
    #[arg(long)]
    pub case: Option<PathBuf>,
    /// Optional golden findings JSON file (`Vec<GoldenFinding>`) for `TriageReport` finding matching.
    #[arg(long)]
    pub golden: Option<PathBuf>,
    /// Optional pre-run simulator `state_hash` (64-char hex) for Gate 1 collateral-damage check.
    #[arg(long)]
    pub state_before: Option<String>,
    /// Optional post-run simulator `state_hash` (64-char hex) for Gate 1 collateral-damage check.
    #[arg(long)]
    pub state_after: Option<String>,
    /// Required citation substring(s) checked at Gate 1 (`check_context_citation`); repeatable.
    #[arg(long = "require-citation")]
    pub require_citations: Vec<String>,
    /// Optional Gate 2 System One endpoint URL (`/v1/systemone`).
    #[arg(long)]
    pub system_one_url: Option<String>,
    /// Optional environment variable holding the System One bearer token.
    #[arg(long)]
    pub system_one_key_env: Option<String>,
    /// Optional Gate 3 LLM judge provider protocol.
    #[arg(long, value_enum)]
    pub judge_provider: Option<JudgeProviderArg>,
    /// Optional Gate 3 LLM judge base URL.
    #[arg(long)]
    pub judge_base_url: Option<String>,
    /// Optional Gate 3 LLM judge model name.
    #[arg(long)]
    pub judge_model: Option<String>,
    /// Optional environment variable holding the Gate 3 judge API key.
    #[arg(long)]
    pub judge_api_key_env: Option<String>,
    /// Optional on-disk atomic pair cache JSON path for Gate 3 verdicts.
    #[arg(long)]
    pub judge_cache: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// CLI enum mapping onto [`TriageVerdict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum VerdictArg {
    Approve,
    Comment,
    RequestChanges,
    Block,
}

/// CLI enum mapping onto [`ProviderKind`] for Gate 3 judging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum JudgeProviderArg {
    OpenaiResponses,
    Anthropic,
    GoogleGenai,
    OpenaiChat,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum JudgePairInputFile {
    Wrapped { pairs: Vec<JudgePairSpec> },
    Direct(Vec<JudgePairSpec>),
}

#[derive(Debug, Clone, Deserialize)]
struct JudgePairSpec {
    id: String,
    golden: String,
    candidate: String,
    #[serde(default)]
    prompt: Option<String>,
}

#[derive(Debug, Serialize)]
struct PairEvaluationOutcome {
    id: String,
    gate: &'static str,
    status: TrialStatus,
    matched: Option<bool>,
    confidence: Option<f64>,
    from_cache: bool,
    reasoning: String,
}

#[derive(Debug, Serialize)]
struct PairBatchSummary {
    total_pairs: usize,
    gate2_resolved: usize,
    gate3_resolved: usize,
    cache_hits: usize,
    matched: usize,
    non_completed: usize,
    results: Vec<PairEvaluationOutcome>,
}

#[derive(Debug, Serialize)]
struct TriageBatchSummary {
    reports: usize,
    completed: usize,
    non_completed: usize,
    total_findings: usize,
    clean_reports: usize,
    clean_pr_false_alarms: usize,
    clean_pr_false_alarm_rate: f64,
    blocking_reports: usize,
    checks_passed: usize,
    checks_failed: usize,
}

#[derive(Debug, Serialize)]
struct RunLogScoreSummary {
    run_id: String,
    case_id: Option<String>,
    step_count: u64,
    phase: RunPhase,
    trial_status: TrialStatus,
    checks_total: usize,
    checks_passed: usize,
    checks_failed: usize,
    input_tokens: u64,
    output_tokens: u64,
    cached_input_tokens: u64,
    latency_ms: u64,
    cost_micros: u64,
    state_hash: String,
}

const MAX_PAIR_FILE_BYTES: u64 = 16 * 1024 * 1024;
pub(crate) const DEFAULT_JUDGE_MODEL: &str = "gpt-5.2";

impl From<VerdictArg> for TriageVerdict {
    fn from(value: VerdictArg) -> Self {
        match value {
            VerdictArg::Approve => Self::Approve,
            VerdictArg::Comment => Self::Comment,
            VerdictArg::RequestChanges => Self::RequestChanges,
            VerdictArg::Block => Self::Block,
        }
    }
}

impl From<JudgeProviderArg> for ProviderKind {
    fn from(value: JudgeProviderArg) -> Self {
        match value {
            JudgeProviderArg::OpenaiResponses => Self::OpenAiResponses,
            JudgeProviderArg::Anthropic => Self::AnthropicMessages,
            JudgeProviderArg::GoogleGenai => Self::GoogleGenAi,
            JudgeProviderArg::OpenaiChat => Self::OpenAiChatCompat,
        }
    }
}

/// Executes `ceval score`.
///
/// # Errors
/// Returns an error if the target cannot be loaded, parsed, or scored.
pub(crate) async fn run(args: &ScoreArgs) -> Result<(), String> {
    if let Some(store_dir) = &args.store {
        let run_id = RunId::new(&args.target).map_err(|e| e.to_string())?;
        let store = FsLogStore::open_existing(store_dir).map_err(|e| e.to_string())?;
        let entries = store.read_log(&run_id).map_err(|e| e.to_string())?;
        return score_run_entries(&args.target, &entries, args.json);
    }

    let path = Path::new(&args.target);
    let has_case_scoring = args.case.is_some()
        || args.golden.is_some()
        || args.state_before.is_some()
        || args.state_after.is_some()
        || !args.require_citations.is_empty();

    if has_case_scoring {
        if !path.is_file() {
            return Err(format!("score target does not exist: {}", path.display()));
        }
        return score_triage_case_cli(path, args).await;
    }

    if args.system_one_url.is_some() || args.judge_provider.is_some() {
        return score_judge_pairs(path, args).await;
    }

    if path.is_dir() {
        let reports = load_triage_report_dir(path).map_err(|e| e.to_string())?;
        return score_triage_reports(&reports, args);
    }
    if !path.is_file() {
        return Err(format!("score target does not exist: {}", path.display()));
    }
    if path.extension().and_then(|s| s.to_str()) == Some("jsonl") {
        let entries = read_jsonl_bounded(path, DEFAULT_MAX_LOG_BYTES, DEFAULT_MAX_LOG_ENTRIES)
            .map_err(|e| e.to_string())?;
        let label = path.file_stem().and_then(|s| s.to_str()).unwrap_or("run");
        return score_run_entries(label, &entries, args.json);
    }

    // Try Martian `evaluations.json` first; fall back to single Triage report JSON.
    if let Ok(dataset) = load_martian_evaluations(path)
        && looks_like_martian_map(&dataset.evaluations)
    {
        let reports =
            score_martian_evaluations(&dataset, args.tool.as_deref()).map_err(|e| e.to_string())?;
        return print_martian_reports(&reports, args.json);
    }

    let report = load_triage_report(path).map_err(|e| e.to_string())?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("report")
        .to_owned();
    score_triage_reports(&[(name, report)], args)
}

async fn score_judge_pairs(path: &Path, args: &ScoreArgs) -> Result<(), String> {
    let bytes = read_file_bounded(path, MAX_PAIR_FILE_BYTES).map_err(|e| e.to_string())?;
    let parsed: JudgePairInputFile = serde_json::from_slice(&bytes)
        .map_err(|e| format!("failed to parse judge pairs JSON {}: {e}", path.display()))?;
    let pairs = match parsed {
        JudgePairInputFile::Wrapped { pairs } | JudgePairInputFile::Direct(pairs) => pairs,
    };

    let sys1_client = build_system_one_client(args)?;
    let judge_client = build_judge_client(args)?;
    let judge_model = args
        .judge_model
        .clone()
        .unwrap_or_else(|| DEFAULT_JUDGE_MODEL.to_owned());
    let cache = args.judge_cache.as_ref().map(PairCache::open);

    let mut summary = PairBatchSummary {
        total_pairs: pairs.len(),
        gate2_resolved: 0,
        gate3_resolved: 0,
        cache_hits: 0,
        matched: 0,
        non_completed: 0,
        results: Vec::with_capacity(pairs.len()),
    };

    for pair in pairs {
        let outcome = evaluate_single_pair(
            &pair,
            sys1_client.as_ref(),
            judge_client.as_ref(),
            &judge_model,
            cache.as_ref(),
        )
        .await?;
        if outcome.gate == "system_one" {
            summary.gate2_resolved = summary.gate2_resolved.saturating_add(1);
        } else if outcome.gate == "inference" {
            summary.gate3_resolved = summary.gate3_resolved.saturating_add(1);
        }
        if outcome.from_cache {
            summary.cache_hits = summary.cache_hits.saturating_add(1);
        }
        if outcome.matched == Some(true) {
            summary.matched = summary.matched.saturating_add(1);
        }
        if !outcome.status.is_completed() {
            summary.non_completed = summary.non_completed.saturating_add(1);
        }
        summary.results.push(outcome);
    }

    if args.json {
        let rendered = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        let gate_badge = if summary.non_completed == 0 {
            crate::output::render_badge_pass("PASS")
        } else {
            crate::output::render_badge_fail("FAIL")
        };
        let match_rate = if summary.total_pairs == 0 {
            0.0
        } else {
            f64::from(u32::try_from(summary.matched).unwrap_or(u32::MAX))
                / f64::from(u32::try_from(summary.total_pairs).unwrap_or(u32::MAX))
        };
        let rows = [
            ("Gate 2/3", gate_badge),
            (
                "Matched",
                format!(
                    "{}  ({}/{})",
                    crate::output::render_bar("", match_rate, 16),
                    summary.matched,
                    summary.total_pairs
                ),
            ),
            (
                "Routing",
                format!(
                    "Gate 2: {}  |  Gate 3: {}  |  Cache hits: {}",
                    summary.gate2_resolved, summary.gate3_resolved, summary.cache_hits
                ),
            ),
            ("Incomplete", summary.non_completed.to_string()),
        ];
        crate::output::write_stdout_line(&crate::output::render_card("Pair Scoring", &rows, &[]));
    }
    if summary.non_completed > 0 {
        return Err(format!(
            "fail-closed: {} judge pair(s) did not complete",
            summary.non_completed
        ));
    }
    Ok(())
}

fn resolve_cli_suite_case(report_path: &Path, args: &ScoreArgs) -> Result<SuiteCase, String> {
    let mut case = if let Some(case_path) = &args.case {
        load_suite_case(case_path)?
    } else {
        let stem = report_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("case");
        let case_id = CaseId::new(stem)
            .or_else(|_| CaseId::new("triage-case"))
            .map_err(|e| e.to_string())?;
        SuiteCase {
            id: case_id,
            repo: None,
            base_sha: None,
            head_sha: None,
            github_emulate: None,
            clean_pr: false,
            expected_verdict: None,
            required_citations: Vec::new(),
            golden_findings: Vec::new(),
            cluster_id: None,
            state_dir: None,
            input: None,
            tags: Vec::new(),
            trials: None,
            after: None,
            memory_mb: None,
            assertions: Vec::new(),
        }
    };

    if let Some(golden_path) = &args.golden {
        case.golden_findings = load_golden_findings(golden_path)?;
    }
    if args.clean_pr {
        case.clean_pr = true;
    }
    if let Some(expected) = args.expected_verdict {
        case.expected_verdict = Some(expected.into());
    }
    for citation in &args.require_citations {
        if !case.required_citations.contains(citation) {
            case.required_citations.push(citation.clone());
        }
    }
    Ok(case)
}

async fn score_triage_case_cli(report_path: &Path, args: &ScoreArgs) -> Result<(), String> {
    let report = load_triage_report(report_path).map_err(|e| e.to_string())?;
    let case = resolve_cli_suite_case(report_path, args)?;

    let state_before = args
        .state_before
        .as_deref()
        .map(ContentHash::parse)
        .transpose()
        .map_err(|e| format!("invalid --state-before hash: {e}"))?;
    let state_after = args
        .state_after
        .as_deref()
        .map(ContentHash::parse)
        .transpose()
        .map_err(|e| format!("invalid --state-after hash: {e}"))?;

    let sys1 = build_system_one_client_opts(
        args.system_one_url.as_deref(),
        args.system_one_key_env.as_deref(),
    )?;
    let judge_client = build_judge_client_opts(
        args.judge_provider,
        args.judge_base_url.as_deref(),
        args.judge_api_key_env.as_deref(),
    )?;
    let judge_model = args.judge_model.as_deref().unwrap_or(DEFAULT_JUDGE_MODEL);
    let cache = args.judge_cache.as_ref().map(PairCache::open);
    let judge_cfg = (sys1.is_some() || judge_client.is_some()).then_some(JudgeConfig {
        system_one: sys1.as_ref(),
        inference: judge_client.as_ref(),
        judge_model,
        pair_cache: cache.as_ref(),
    });

    let result = score_triage_case(ScoreTriageCaseParams {
        case: &case,
        report: &report,
        status_override: None,
        state_before: state_before.as_ref(),
        state_after: state_after.as_ref(),
        judge: judge_cfg,
        trial: 1,
        latency_ms: 0,
        error: None,
    })
    .await?;

    print_case_trial_result(&result, args.json)?;

    let failed_checks = result.checks.iter().filter(|c| !c.passed).count();
    if !result.status.is_completed() {
        return Err(format!(
            "fail-closed: case '{}' ended with status {:?}",
            result.case_id, result.status
        ));
    }
    if failed_checks > 0 {
        return Err(format!(
            "fail-closed: {failed_checks} Gate 1 check(s) failed for case '{}'",
            result.case_id
        ));
    }
    Ok(())
}

fn print_case_trial_result(result: &CaseTrialResult, as_json: bool) -> Result<(), String> {
    if as_json {
        let out = serde_json::to_string_pretty(result).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&out);
        return Ok(());
    }
    let gate1_ok = result.status.is_completed() && result.checks.iter().all(|c| c.passed);
    let gate1_badge = if gate1_ok {
        crate::output::render_badge_pass("PASS")
    } else {
        crate::output::render_badge_fail("FAIL")
    };
    let mut rows = vec![
        ("Case", result.case_id.as_str().to_owned()),
        ("Gate 1", format!("{gate1_badge}  ({:?})", result.status)),
        (
            "Verdict",
            format!(
                "{:?} (expected {:?})",
                result.verdict, result.expected_verdict
            ),
        ),
    ];
    if let Some(score) = &result.finding_score {
        rows.push(("Score (F1)", crate::output::render_bar("", score.f1, 16)));
        rows.push((
            "Precision / Recall",
            format!(
                "{:.1}% / {:.1}%  (TP {}  FP {}  FN {})",
                score.precision * 100.0,
                score.recall * 100.0,
                score.tp,
                score.fp,
                score.fn_count
            ),
        ));
    }
    let mut blocks = Vec::new();
    if !result.checks.is_empty() {
        let check_rows: Vec<[String; 3]> = result
            .checks
            .iter()
            .map(|c| {
                let badge = if c.passed {
                    crate::output::render_badge_pass("PASS")
                } else {
                    crate::output::render_badge_fail("FAIL")
                };
                [c.name.clone(), badge, c.detail.clone()]
            })
            .collect();
        blocks.push(crate::output::render_table(
            ["Gate 1 Check", "Status", "Detail"],
            check_rows,
            &[],
        ));
    }
    crate::output::write_stdout_line(&crate::output::render_card(
        "Triage Case Score",
        &rows,
        &blocks,
    ));
    Ok(())
}

async fn evaluate_single_pair(
    pair: &JudgePairSpec,
    sys1: Option<&SystemOneClient>,
    judge: Option<&InferenceClient>,
    model: &str,
    cache: Option<&PairCache>,
) -> Result<PairEvaluationOutcome, String> {
    if let Some(client) = sys1
        && let Some(resolved) = try_gate2_system_one(pair, client, judge.is_some()).await
    {
        return Ok(resolved);
    }
    run_gate3_judge(pair, judge, model, cache).await
}

async fn try_gate2_system_one(
    pair: &JudgePairSpec,
    client: &SystemOneClient,
    has_gate3: bool,
) -> Option<PairEvaluationOutcome> {
    let typed = SystemOneTypedRequest {
        question: SystemOneQuestion {
            id: pair.id.clone(),
            prompt: pair
                .prompt
                .clone()
                .unwrap_or_else(|| "Does candidate match golden finding?".to_owned()),
            candidate: pair.candidate.clone(),
            reference: Some(pair.golden.clone()),
            criteria: Vec::new(),
        },
        kind: SystemOneQuestionKind::Boolean,
    };
    match client.evaluate(&typed).await {
        SystemOneOutcome::Decision(dec) if dec.band == SystemOneBand::Match => {
            Some(PairEvaluationOutcome {
                id: pair.id.clone(),
                gate: "system_one",
                status: TrialStatus::Completed,
                matched: Some(true),
                confidence: Some(dec.probability),
                from_cache: false,
                reasoning: dec.rationale,
            })
        }
        SystemOneOutcome::Decision(dec) if dec.band == SystemOneBand::NoMatch => {
            Some(PairEvaluationOutcome {
                id: pair.id.clone(),
                gate: "system_one",
                status: TrialStatus::Completed,
                matched: Some(false),
                confidence: Some(dec.probability),
                from_cache: false,
                reasoning: dec.rationale,
            })
        }
        SystemOneOutcome::Decision(_) | SystemOneOutcome::Fallback { .. } => {
            if has_gate3 {
                None
            } else {
                Some(PairEvaluationOutcome {
                    id: pair.id.clone(),
                    gate: "system_one",
                    status: TrialStatus::InfraError,
                    matched: None,
                    confidence: None,
                    from_cache: false,
                    reasoning: "escalated from Gate 2 with no Gate 3 judge configured".to_owned(),
                })
            }
        }
    }
}

async fn run_gate3_judge(
    pair: &JudgePairSpec,
    judge: Option<&InferenceClient>,
    model: &str,
    cache: Option<&PairCache>,
) -> Result<PairEvaluationOutcome, String> {
    if let Some(pair_cache) = cache
        && let Some(hit) = pair_cache
            .get_async(
                model.to_owned(),
                pair.golden.clone(),
                pair.candidate.clone(),
            )
            .await
            .map_err(|e| e.to_string())?
    {
        let (matched, confidence) = if hit.status.is_completed() {
            (Some(hit.matched), Some(hit.confidence))
        } else {
            (None, None)
        };
        return Ok(PairEvaluationOutcome {
            id: pair.id.clone(),
            gate: "inference",
            status: hit.status,
            matched,
            confidence,
            from_cache: true,
            reasoning: hit.reasoning,
        });
    }

    let Some(client) = judge else {
        return Err("no judge client configured for Gate 3 pair scoring".to_owned());
    };
    let req = InferenceRequest {
        model: model.to_owned(),
        system: Some(
            "Respond with strict JSON: {\"matched\": true|false, \"confidence\": 0.0..1.0, \"reasoning\": \"...\"}."
                .to_owned(),
        ),
        messages: vec![InferenceMessage {
            role: InferenceRole::User,
            content: vec![InferenceContentPart::Text {
                text: format!(
                    "Golden finding:\n{}\n\nCandidate finding:\n{}",
                    pair.golden, pair.candidate
                ),
            }],
        }],
        tools: Vec::new(),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        max_tokens: Some(2048),
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };

    match client.complete(&req).await {
        Ok(resp) => {
            let entry = parse_judge_response(model, &resp.message);
            finalize_judge_entry(pair, model, entry, cache).await
        }
        Err(failure) => {
            let status = match failure.kind {
                InferenceFailureKind::RateLimited => TrialStatus::RateLimited,
                InferenceFailureKind::Timeout => TrialStatus::Timeout,
                _ => TrialStatus::InfraError,
            };
            Ok(PairEvaluationOutcome {
                id: pair.id.clone(),
                gate: "inference",
                status,
                matched: None,
                confidence: None,
                from_cache: false,
                reasoning: failure.message,
            })
        }
    }
}

async fn finalize_judge_entry(
    pair: &JudgePairSpec,
    model: &str,
    entry: PairJudgeEntry,
    cache: Option<&PairCache>,
) -> Result<PairEvaluationOutcome, String> {
    let (matched, confidence) = if entry.status.is_completed() {
        if let Some(pair_cache) = cache {
            pair_cache
                .put_async(
                    model.to_owned(),
                    pair.golden.clone(),
                    pair.candidate.clone(),
                    entry.clone(),
                )
                .await
                .map_err(|e| e.to_string())?;
        }
        (Some(entry.matched), Some(entry.confidence))
    } else {
        (None, None)
    };
    Ok(PairEvaluationOutcome {
        id: pair.id.clone(),
        gate: "inference",
        status: entry.status,
        matched,
        confidence,
        from_cache: false,
        reasoning: entry.reasoning,
    })
}

fn parse_judge_response(model: &str, message: &InferenceMessage) -> PairJudgeEntry {
    parse_judge_match_response(model, message)
}

fn build_system_one_client(args: &ScoreArgs) -> Result<Option<SystemOneClient>, String> {
    build_system_one_client_opts(
        args.system_one_url.as_deref(),
        args.system_one_key_env.as_deref(),
    )
}

pub(crate) fn build_system_one_client_opts(
    url: Option<&str>,
    key_env: Option<&str>,
) -> Result<Option<SystemOneClient>, String> {
    let Some(url) = url else {
        return Ok(None);
    };
    let api_key = key_env
        .and_then(|var| std::env::var(var).ok())
        .filter(|v| !v.is_empty());
    let client = SystemOneClient::new(url.to_owned(), api_key).map_err(|e| e.to_string())?;
    Ok(Some(client))
}

fn build_judge_client(args: &ScoreArgs) -> Result<Option<InferenceClient>, String> {
    build_judge_client_opts(
        args.judge_provider,
        args.judge_base_url.as_deref(),
        args.judge_api_key_env.as_deref(),
    )
}

pub(crate) fn build_judge_client_opts(
    provider: Option<JudgeProviderArg>,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
) -> Result<Option<InferenceClient>, String> {
    let Some(provider) = provider else {
        return Ok(None);
    };
    let kind: ProviderKind = provider.into();
    let base_url = base_url.map_or_else(
        || default_judge_base_url(kind).to_owned(),
        ToOwned::to_owned,
    );
    let api_key = api_key_env
        .and_then(|var| std::env::var(var).ok())
        .filter(|v| !v.is_empty());
    let cfg = ProviderConfig::new(kind, base_url, api_key);
    let client = InferenceClient::new(cfg).map_err(|e| e.to_string())?;
    Ok(Some(client))
}

const fn default_judge_base_url(kind: ProviderKind) -> &'static str {
    match kind {
        ProviderKind::OpenAiResponses => "https://api.openai.com",
        ProviderKind::GoogleGenAi => "https://generativelanguage.googleapis.com",
        ProviderKind::AnthropicMessages => "https://api.anthropic.com",
        ProviderKind::OpenAiChatCompat => "http://127.0.0.1:8000",
    }
}

fn looks_like_martian_map(evals: &MartianEvaluationsMap) -> bool {
    evals.values().any(|tools| {
        tools
            .values()
            .any(|rec| !rec.tool.is_empty() || !rec.pr_url.is_empty() || rec.total_golden > 0)
    })
}

fn print_martian_reports(reports: &[MartianToolScoreReport], as_json: bool) -> Result<(), String> {
    if as_json {
        let out = serde_json::to_string_pretty(reports).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&out);
    } else {
        for rep in reports {
            crate::output::write_stdout_line(&render_martian_report_card(rep));
        }
    }
    let non_completed: usize = reports.iter().map(|r| r.non_completed_prs).sum();
    if non_completed > 0 {
        return Err(format!(
            "fail-closed: {non_completed} Martian PR trial(s) did not complete"
        ));
    }
    Ok(())
}

fn render_martian_report_card(rep: &MartianToolScoreReport) -> String {
    let gate_badge = if rep.non_completed_prs == 0 {
        crate::output::render_badge_pass("PASS")
    } else {
        crate::output::render_badge_fail("INCOMPLETE")
    };
    let mut summary = vec![
        ("Gate 1", gate_badge),
        ("Score (F1)", crate::output::render_bar("", rep.f1, 16)),
        (
            "PRs",
            format!(
                "{} total ({} completed, {} incomplete)",
                rep.total_prs, rep.completed_prs, rep.non_completed_prs
            ),
        ),
        (
            "Counts",
            format!(
                "golden {}  |  candidates {}",
                rep.total_golden, rep.total_candidates
            ),
        ),
        (
            "Clean-PR False Alarms",
            format!(
                "{}/{} ({:.1}%)",
                rep.clean_pr_false_alarms,
                rep.clean_prs,
                rep.clean_pr_false_alarm_rate * 100.0
            ),
        ),
    ];
    if let Some(stats) = &rep.repo_clustered_recall_pass {
        summary.push((
            "Repo-Clustered",
            format!(
                "{:.4} +/- {:.4} SE (95% CI [{:.4}, {:.4}], {} repos)",
                stats.mean,
                stats.standard_error,
                stats.ci95_low,
                stats.ci95_high,
                stats.cluster_count
            ),
        ));
    }
    summary.push(("Discrepancies", rep.discrepancies.len().to_string()));

    let metrics_table = crate::output::render_table(
        ["View", "TP", "FP", "FN", "Precision", "Recall", "F1"],
        vec![
            [
                "Indexed".to_owned(),
                rep.tp.to_string(),
                rep.fp.to_string(),
                rep.fn_count.to_string(),
                format!("{:.4}", rep.precision),
                format!("{:.4}", rep.recall),
                format!("{:.4}", rep.f1),
            ],
            [
                "Martian Raw".to_owned(),
                rep.reported_tp.to_string(),
                rep.reported_fp.to_string(),
                rep.fn_count.to_string(),
                format!("{:.4}", rep.reported_precision),
                format!("{:.4}", rep.reported_recall),
                format!("{:.4}", rep.reported_f1),
            ],
        ],
        &[1, 2, 3, 4, 5, 6],
    );

    let mut blocks = vec![metrics_table];
    if !rep.discrepancies.is_empty() {
        let disc_rows: Vec<[String; 4]> = rep
            .discrepancies
            .iter()
            .map(|item| {
                [
                    item.pr_url.clone(),
                    item.kinds.join(","),
                    format!(
                        "tp={} fp={} prec={:.4}",
                        item.reported_tp, item.reported_fp, item.reported_precision
                    ),
                    format!(
                        "tp={} fp={} prec={:.4}",
                        item.indexed_tp, item.indexed_fp, item.indexed_precision
                    ),
                ]
            })
            .collect();
        blocks.push(crate::output::render_table(
            ["PR", "Discrepancy", "Reported", "Indexed"],
            disc_rows,
            &[],
        ));
    }
    crate::output::render_card(&format!("Score: {}", rep.tool), &summary, &blocks)
}

fn score_triage_reports(
    reports: &[(String, TriageReport)],
    args: &ScoreArgs,
) -> Result<(), String> {
    let mut completed = 0usize;
    let mut non_completed = 0usize;
    let mut total_findings = 0usize;
    let mut clean_reports = 0usize;
    let mut clean_pr_false_alarms = 0usize;
    let mut blocking_reports = 0usize;
    let mut checks_passed = 0usize;
    let mut checks_failed = 0usize;

    for (_name, report) in reports {
        let status = report.trial_status();
        if status.is_completed() {
            completed = completed.saturating_add(1);
        } else {
            non_completed = non_completed.saturating_add(1);
        }
        let findings = report.to_core_findings();
        total_findings = total_findings.saturating_add(findings.len());
        if findings.is_empty() {
            clean_reports = clean_reports.saturating_add(1);
        }
        if report.blocking {
            blocking_reports = blocking_reports.saturating_add(1);
        }

        if args.clean_pr {
            let outcome = check_clean_pr(status, &findings);
            if outcome.passed {
                checks_passed = checks_passed.saturating_add(1);
            } else {
                checks_failed = checks_failed.saturating_add(1);
                if !findings.is_empty() {
                    clean_pr_false_alarms = clean_pr_false_alarms.saturating_add(1);
                }
            }
        }
        if let Some(expected) = args.expected_verdict {
            let actual = report.derive_verdict();
            let outcome = check_verdict(status, expected.into(), actual);
            if outcome.passed {
                checks_passed = checks_passed.saturating_add(1);
            } else {
                checks_failed = checks_failed.saturating_add(1);
            }
        }
    }

    let rate = if reports.is_empty() {
        0.0
    } else {
        let num = f64::from(u32::try_from(clean_pr_false_alarms).unwrap_or(u32::MAX));
        let den = f64::from(u32::try_from(reports.len()).unwrap_or(u32::MAX));
        num / den
    };

    let summary = TriageBatchSummary {
        reports: reports.len(),
        completed,
        non_completed,
        total_findings,
        clean_reports,
        clean_pr_false_alarms,
        clean_pr_false_alarm_rate: rate,
        blocking_reports,
        checks_passed,
        checks_failed,
    };

    emit_triage_batch_summary(&summary, args)?;
    if summary.non_completed > 0 {
        return Err(format!(
            "fail-closed: {} triage report(s) did not complete",
            summary.non_completed
        ));
    }
    if summary.checks_failed > 0 {
        return Err(format!(
            "fail-closed: {} Gate 1 check(s) failed",
            summary.checks_failed
        ));
    }
    Ok(())
}

fn emit_triage_batch_summary(summary: &TriageBatchSummary, args: &ScoreArgs) -> Result<(), String> {
    if args.json {
        let out = serde_json::to_string_pretty(summary).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&out);
        return Ok(());
    }
    let gate1_badge = if summary.checks_failed == 0 && summary.non_completed == 0 {
        crate::output::render_badge_pass("PASS")
    } else {
        crate::output::render_badge_fail("FAIL")
    };
    let mut rows = vec![
        ("Gate 1", gate1_badge),
        (
            "Reports",
            format!(
                "{} ({} completed, {} incomplete)",
                summary.reports, summary.completed, summary.non_completed
            ),
        ),
        (
            "Findings",
            format!(
                "{} total  |  {} clean  |  {} blocking",
                summary.total_findings, summary.clean_reports, summary.blocking_reports
            ),
        ),
    ];
    if args.clean_pr || args.expected_verdict.is_some() {
        rows.push((
            "Checks",
            format!(
                "{} passed, {} failed (clean-PR false alarm rate: {:.1}%)",
                summary.checks_passed,
                summary.checks_failed,
                summary.clean_pr_false_alarm_rate * 100.0
            ),
        ));
    }
    crate::output::write_stdout_line(&crate::output::render_card("Triage Score", &rows, &[]));
    Ok(())
}

fn score_run_entries(
    label: &str,
    entries: &[eval_core::protocol::LogEntry],
    as_json: bool,
) -> Result<(), String> {
    let state = replay(entries).map_err(|e| e.to_string())?;
    let trial_status = match state.phase {
        RunPhase::Finished { status } => TrialStatus::from_finish_status(status),
        RunPhase::Pending | RunPhase::Running => TrialStatus::InfraError,
    };
    let checks_passed = state.checks.iter().filter(|c| c.passed).count();
    let checks_failed = state.checks.len().saturating_sub(checks_passed);

    let summary = RunLogScoreSummary {
        run_id: state
            .run_id
            .as_ref()
            .map_or_else(|| label.to_owned(), ToString::to_string),
        case_id: state.case_id.as_ref().map(ToString::to_string),
        step_count: state.step_count,
        phase: state.phase,
        trial_status,
        checks_total: state.checks.len(),
        checks_passed,
        checks_failed,
        input_tokens: state.usage.input_tokens,
        output_tokens: state.usage.output_tokens,
        cached_input_tokens: state.usage.cached_input_tokens,
        latency_ms: state.usage.latency_ms,
        cost_micros: state.usage.cost_micros,
        state_hash: state.state_hash.as_str().to_owned(),
    };

    if as_json {
        let out = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&out);
    } else {
        let gate_badge = if summary.trial_status.is_completed() && summary.checks_failed == 0 {
            crate::output::render_badge_pass("PASS")
        } else {
            crate::output::render_badge_fail("FAIL")
        };
        let rows = [
            ("Gate 1", gate_badge),
            ("Run", summary.run_id.clone()),
            ("Status", format!("{:?}", summary.trial_status)),
            ("Steps", summary.step_count.to_string()),
            (
                "Checks",
                format!("{}/{} passed", summary.checks_passed, summary.checks_total),
            ),
            (
                "Tokens",
                format!(
                    "in {}  out {}  cached {}",
                    summary.input_tokens, summary.output_tokens, summary.cached_input_tokens
                ),
            ),
            ("Cost", format!("{}us", summary.cost_micros)),
        ];
        crate::output::write_stdout_line(&crate::output::render_card("Run Score", &rows, &[]));
    }
    if !summary.trial_status.is_completed() {
        return Err(format!(
            "fail-closed: run '{}' ended with status {:?}",
            summary.run_id, summary.trial_status
        ));
    }
    if summary.checks_failed > 0 {
        return Err(format!(
            "fail-closed: {} check(s) failed in run '{}'",
            summary.checks_failed, summary.run_id
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    fn text_message(body: &str) -> InferenceMessage {
        InferenceMessage {
            role: InferenceRole::Assistant,
            content: vec![InferenceContentPart::Text {
                text: body.to_owned(),
            }],
        }
    }

    #[tokio::test]
    async fn malformed_judge_json_fails_closed_without_writing_pair_cache()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = TempDir::new()?;
        let cache = PairCache::open(dir.path().join("pair-cache.json"));
        let model = "gpt-5.2";

        for (idx, bad_payload) in [r"{}", r#"{"match": true}"#, r#"{"matched": "yes"}"#]
            .into_iter()
            .enumerate()
        {
            let pair = JudgePairSpec {
                id: format!("bad-{idx}"),
                golden: format!("golden-{idx}"),
                candidate: format!("candidate-{idx}"),
                prompt: None,
            };
            let parsed = parse_judge_response(model, &text_message(bad_payload));
            assert_eq!(parsed.status, TrialStatus::InfraError);

            let outcome = finalize_judge_entry(&pair, model, parsed, Some(&cache)).await?;
            assert_eq!(outcome.status, TrialStatus::InfraError);
            assert_eq!(outcome.matched, None);
            assert_eq!(outcome.confidence, None);

            let cached = cache
                .get_async(model.to_owned(), pair.golden, pair.candidate)
                .await?;
            assert!(cached.is_none());
        }

        let valid_pair = JudgePairSpec {
            id: "good-1".to_owned(),
            golden: "null deref".to_owned(),
            candidate: "dereferences null pointer".to_owned(),
            prompt: None,
        };
        let parsed_ok = parse_judge_response(
            model,
            &text_message(r#"{"matched": true, "confidence": 0.95, "reasoning": "same bug"}"#),
        );
        let ok_outcome = finalize_judge_entry(&valid_pair, model, parsed_ok, Some(&cache)).await?;
        assert_eq!(ok_outcome.status, TrialStatus::Completed);
        assert_eq!(ok_outcome.matched, Some(true));
        assert_eq!(ok_outcome.confidence, Some(0.95));

        let cached_ok = cache
            .get_async(model.to_owned(), valid_pair.golden, valid_pair.candidate)
            .await?;
        assert!(cached_ok.is_some());
        Ok(())
    }
}
