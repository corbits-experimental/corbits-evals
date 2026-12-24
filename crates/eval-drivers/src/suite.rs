//! End-to-end Triage case scoring driver.
//!
//! Combines Gate 1 deterministic checks, deterministic overlap matching, and
//! optional Gate 2 (`SystemOneClient`) -> Gate 3 (`InferenceClient` +
//! `PairCache`) semantic finding matching.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use eval_core::grade::{Finding, MatchEdge, TrialStatus};
use eval_core::keys::ContentHash;
use eval_core::protocol::{
    InferenceContentPart, InferenceFailureKind, InferenceMessage, InferenceRequest, InferenceRole,
    SystemOneBand, SystemOneQuestion,
};
use eval_core::suite::{
    AssertionTarget, CaseAssertion, CaseTrialResult, DEFAULT_LINE_PROXIMITY,
    GenericTrialObservation, GoldenFinding, SuiteCase, SuiteManifest, TriageCaseScoreInput,
    evaluate_case_assertions, match_findings_deterministic, score_triage_case_core,
};
use serde::{Deserialize, Serialize};

use crate::inference::InferenceClient;
pub use crate::martian::TriageMetricsPayload;
use crate::martian::TriageReport;
use crate::pair_cache::{PairCache, PairJudgeEntry};
use crate::store::read_file_bounded;
use crate::system_one::{
    SystemOneClient, SystemOneOutcome, SystemOneQuestionKind, SystemOneTypedRequest,
};

/// Maximum size of a suite manifest or case file on disk (16 MiB).
pub const MAX_SUITE_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum size of a workspace file read for deterministic assertions (1 MiB).
pub const MAX_ASSERTION_FILE_BYTES: u64 = 1024 * 1024;

/// Generic subject JSON output payload for assertion scoring and resource telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenericTrialPayload {
    pub output: Option<serde_json::Value>,
    pub text: Option<String>,
    #[serde(default)]
    pub latency_ms: Option<u64>,
    pub prompt_tokens: u64,
    pub total_tokens: u64,
    pub tool_calls: u32,
    pub tools_called: Vec<String>,
    pub refused_tool_calls: Vec<String>,
    pub artifacts: Vec<String>,
    pub metrics: Option<TriageMetricsPayload>,
}

/// Parameters for [`score_generic_case`].
#[derive(Debug, Clone)]
pub struct ScoreGenericCaseParams<'a> {
    pub case: &'a SuiteCase,
    pub status: TrialStatus,
    pub observation: &'a GenericTrialObservation,
    pub payload: &'a GenericTrialPayload,
    pub trial: u32,
    pub latency_ms: u64,
    pub error: Option<String>,
}

/// Optional Gate 2 / Gate 3 semantic judge clients for unmatched findings.
#[derive(Debug, Clone, Copy)]
pub struct JudgeConfig<'a> {
    pub system_one: Option<&'a SystemOneClient>,
    pub inference: Option<&'a InferenceClient>,
    pub judge_model: &'a str,
    pub pair_cache: Option<&'a PairCache>,
}

/// Parameters for [`score_triage_case`].
#[derive(Debug, Clone)]
pub struct ScoreTriageCaseParams<'a> {
    pub case: &'a SuiteCase,
    pub report: &'a TriageReport,
    pub status_override: Option<TrialStatus>,
    pub state_before: Option<&'a ContentHash>,
    pub state_after: Option<&'a ContentHash>,
    pub judge: Option<JudgeConfig<'a>>,
    pub trial: u32,
    pub latency_ms: u64,
    pub error: Option<String>,
}

impl GenericTrialPayload {
    /// Returns effective prompt tokens from top-level field or `metrics.prompt_tokens`.
    #[must_use]
    pub fn effective_prompt_tokens(&self) -> u64 {
        if self.prompt_tokens > 0 {
            return self.prompt_tokens;
        }
        self.metrics.as_ref().map_or(0, |m| m.prompt_tokens)
    }

    /// Returns effective total tokens from top-level field or `metrics` sum.
    #[must_use]
    pub fn effective_total_tokens(&self) -> u64 {
        if self.total_tokens > 0 {
            return self.total_tokens;
        }
        self.metrics
            .as_ref()
            .map_or(0, |m| m.prompt_tokens.saturating_add(m.completion_tokens))
    }

    /// Returns effective tool call count from top-level field, `metrics.executed_commands`,
    /// or `tools_called.len()`.
    #[must_use]
    pub fn effective_tool_calls(&self) -> u32 {
        if self.tool_calls > 0 {
            return self.tool_calls;
        }
        if let Some(metrics) = &self.metrics
            && metrics.executed_commands > 0
        {
            return metrics.executed_commands;
        }
        u32::try_from(self.tools_called.len()).unwrap_or(u32::MAX)
    }
}

/// Returns `true` when a [`SuiteCase`] should be scored via deterministic generic assertions
/// rather than Triage code-review finding matching.
#[must_use]
pub const fn is_generic_case(case: &SuiteCase) -> bool {
    !case.assertions.is_empty()
        || (case.golden_findings.is_empty()
            && !case.clean_pr
            && case.expected_verdict.is_none()
            && case.required_citations.is_empty()
            && case.github_emulate.is_none())
}

/// Collects filesystem and payload observations needed to evaluate `case.assertions`.
///
/// Resolves `FileExists` and `AssertionTarget::File { path }` relative to `work_dir`
/// (or the current directory if `None`), rejecting `..`, absolute paths, and symlink
/// escapes, and bounding file reads to [`MAX_ASSERTION_FILE_BYTES`].
#[must_use]
pub fn collect_assertion_observation(
    case: &SuiteCase,
    work_dir: Option<&Path>,
    exit_code: Option<i32>,
    stdout: &str,
    payload: &GenericTrialPayload,
) -> GenericTrialObservation {
    let base_dir = match work_dir {
        Some(dir) => dir.to_path_buf(),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let mut existing_files = BTreeSet::new();
    let mut file_contents = BTreeMap::new();

    for assertion in &case.assertions {
        match assertion {
            CaseAssertion::FileExists { path } => {
                if let Some(resolved) = resolve_safe_assertion_path(&base_dir, path)
                    && resolved.exists()
                {
                    existing_files.insert(path.clone());
                }
            }
            CaseAssertion::TextContains {
                target: AssertionTarget::File { path },
                ..
            }
            | CaseAssertion::TextNotContains {
                target: AssertionTarget::File { path },
                ..
            } => {
                if let Some(resolved) = resolve_safe_assertion_path(&base_dir, path)
                    && resolved.is_file()
                {
                    existing_files.insert(path.clone());
                    if let Ok(bytes) = read_file_bounded(&resolved, MAX_ASSERTION_FILE_BYTES) {
                        file_contents
                            .insert(path.clone(), String::from_utf8_lossy(&bytes).into_owned());
                    }
                }
            }
            _ => {}
        }
    }

    let output_json = payload
        .output
        .clone()
        .or_else(|| {
            payload
                .text
                .as_ref()
                .map(|t| serde_json::Value::String(t.clone()))
        })
        .or_else(|| {
            let trimmed = stdout.trim();
            if trimmed.starts_with('{') || trimmed.starts_with('[') {
                serde_json::from_str::<serde_json::Value>(trimmed).ok()
            } else {
                None
            }
        });

    GenericTrialObservation {
        exit_code,
        stdout: stdout.to_owned(),
        output_json,
        existing_files,
        file_contents,
        tools_called: payload.tools_called.clone(),
        refused_tool_calls: payload.refused_tool_calls.clone(),
    }
}

/// Scores a generic (assertion-bearing or non-code-review) case trial using
/// [`evaluate_case_assertions`] and attaches token, tool-call, and artifact telemetry.
#[must_use]
pub fn score_generic_case(params: &ScoreGenericCaseParams<'_>) -> CaseTrialResult {
    let checks = evaluate_case_assertions(&params.case.assertions, params.observation);
    let passed = params.status.is_completed() && checks.iter().all(|c| c.passed);
    CaseTrialResult {
        case_id: params.case.id.clone(),
        cluster_id: params.case.effective_cluster_id().to_owned(),
        trial: params.trial,
        status: params.status,
        passed,
        clean_pr: params.case.clean_pr,
        verdict: None,
        expected_verdict: params.case.expected_verdict,
        checks,
        finding_score: None,
        candidate_count: 0,
        golden_count: params.case.golden_findings.len(),
        latency_ms: params.payload.latency_ms.unwrap_or(params.latency_ms),
        error: params.error.clone(),
        prompt_tokens: params.payload.effective_prompt_tokens(),
        total_tokens: params.payload.effective_total_tokens(),
        tool_calls: params.payload.effective_tool_calls(),
        refused_tool_calls: params.payload.refused_tool_calls.clone(),
        artifacts: params.payload.artifacts.clone(),
    }
}

fn resolve_safe_assertion_path(base_dir: &Path, raw: &str) -> Option<PathBuf> {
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
    let candidate = base_dir.join(clean);
    if let (Ok(canon_base), Ok(canon_cand)) = (base_dir.canonicalize(), candidate.canonicalize())
        && !canon_cand.starts_with(&canon_base)
    {
        return None;
    }
    Some(candidate)
}

/// Loads a [`SuiteManifest`] from a JSON or TOML file on disk.
///
/// # Errors
/// Returns an error string if the file cannot be read, is not UTF-8, or fails parsing.
pub fn load_suite_manifest(path: &Path) -> Result<SuiteManifest, String> {
    let bytes = read_file_bounded(path, MAX_SUITE_FILE_BYTES).map_err(|e| e.to_string())?;
    let raw = String::from_utf8(bytes)
        .map_err(|e| format!("suite file {} is not UTF-8: {e}", path.display()))?;
    SuiteManifest::parse_auto(&raw).map_err(|e| format!("{}: {e}", path.display()))
}

/// Loads a single [`SuiteCase`] from a JSON or TOML file on disk.
///
/// # Errors
/// Returns an error string if the file cannot be read, is not UTF-8, or fails parsing.
pub fn load_suite_case(path: &Path) -> Result<SuiteCase, String> {
    let bytes = read_file_bounded(path, MAX_SUITE_FILE_BYTES).map_err(|e| e.to_string())?;
    let raw = String::from_utf8(bytes)
        .map_err(|e| format!("case file {} is not UTF-8: {e}", path.display()))?;
    SuiteCase::parse_auto(&raw).map_err(|e| format!("{}: {e}", path.display()))
}

/// Loads a list of [`GoldenFinding`]s from a JSON file (either a JSON array or `{"golden_findings": [...]}`).
///
/// # Errors
/// Returns an error string if reading or parsing fails.
pub fn load_golden_findings(path: &Path) -> Result<Vec<GoldenFinding>, String> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum GoldenFile {
        Wrapped { golden_findings: Vec<GoldenFinding> },
        Direct(Vec<GoldenFinding>),
    }

    let bytes = read_file_bounded(path, MAX_SUITE_FILE_BYTES).map_err(|e| e.to_string())?;
    let parsed: GoldenFile = serde_json::from_slice(&bytes)
        .map_err(|e| format!("failed to parse golden findings {}: {e}", path.display()))?;
    Ok(match parsed {
        GoldenFile::Wrapped { golden_findings } | GoldenFile::Direct(golden_findings) => {
            golden_findings
        }
    })
}

/// Scores a [`TriageReport`] against a [`SuiteCase`] end-to-end.
///
/// Runs all Gate 1 checks, deterministic finding overlap matching, and optional
/// Gate 2 (`SystemOneClient`) -> Gate 3 (`InferenceClient` + `PairCache`) semantic matching.
///
/// # Errors
/// Returns an error string if cache I/O or core finding scoring fails.
pub async fn score_triage_case(
    params: ScoreTriageCaseParams<'_>,
) -> Result<CaseTrialResult, String> {
    let mut status = params
        .status_override
        .unwrap_or_else(|| params.report.trial_status());
    let mut error = params.error;
    let findings = params.report.to_core_findings();
    let verdict = params.report.derive_verdict();
    let report_text = collect_report_text(params.report);

    let mut extra_matches = Vec::new();
    if status.is_completed()
        && let Some(judge) = params.judge
        && (judge.system_one.is_some() || judge.inference.is_some())
        && !params.case.golden_findings.is_empty()
        && !findings.is_empty()
    {
        let det = match_findings_deterministic(
            &params.case.golden_findings,
            &findings,
            DEFAULT_LINE_PROXIMITY,
        );
        match match_remaining_with_judge(&params.case.golden_findings, &findings, &det, judge)
            .await?
        {
            Ok(edges) => extra_matches = edges,
            Err((fail_status, reason)) => {
                status = fail_status;
                if error.is_none() {
                    error = Some(reason);
                }
            }
        }
    }

    let input = TriageCaseScoreInput {
        case: params.case,
        status,
        verdict,
        findings: &findings,
        report_text: &report_text,
        state_before: params.state_before,
        state_after: params.state_after,
        extra_matches: &extra_matches,
        trial: params.trial,
        latency_ms: params.report.latency_ms.unwrap_or(params.latency_ms),
        error,
    };
    let mut result = score_triage_case_core(&input).map_err(|e| e.to_string())?;
    result.prompt_tokens = params.report.effective_prompt_tokens();
    result.total_tokens = params.report.effective_total_tokens();
    result.tool_calls = params.report.effective_tool_calls();
    result
        .refused_tool_calls
        .clone_from(&params.report.refused_tool_calls);
    result.artifacts.clone_from(&params.report.artifacts);
    Ok(result)
}

/// Parses a Gate 3 judge JSON response (`{"matched": bool, "confidence": f64, "reasoning": "..."}`)
/// into a fail-closed [`PairJudgeEntry`].
#[must_use]
pub fn parse_judge_match_response(model: &str, message: &InferenceMessage) -> PairJudgeEntry {
    let raw_text: String = message
        .content
        .iter()
        .filter_map(|part| match part {
            InferenceContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");

    if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw_text.trim()) {
        if let Some(matched) = val.get("matched").and_then(serde_json::Value::as_bool) {
            let confidence = val
                .get("confidence")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(if matched { 1.0 } else { 0.0 });
            let reasoning = val
                .get("reasoning")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_owned();
            return PairJudgeEntry {
                matched,
                confidence,
                reasoning,
                model: model.to_owned(),
                status: TrialStatus::Completed,
            };
        }
        return PairJudgeEntry {
            matched: false,
            confidence: 0.0,
            reasoning: format!("missing or non-boolean `matched` field in judge JSON: {raw_text}"),
            model: model.to_owned(),
            status: TrialStatus::InfraError,
        };
    }

    PairJudgeEntry {
        matched: false,
        confidence: 0.0,
        reasoning: format!("non-JSON judge output: {raw_text}"),
        model: model.to_owned(),
        status: TrialStatus::InfraError,
    }
}

async fn match_remaining_with_judge(
    golden: &[GoldenFinding],
    candidates: &[Finding],
    det_edges: &[MatchEdge],
    judge: JudgeConfig<'_>,
) -> Result<Result<Vec<MatchEdge>, (TrialStatus, String)>, String> {
    let matched_golden: BTreeSet<usize> = det_edges.iter().map(|e| e.golden_idx).collect();
    let matched_candidates: BTreeSet<usize> = det_edges.iter().map(|e| e.candidate_idx).collect();
    let mut extra = Vec::new();

    for (g_idx, gold) in golden.iter().enumerate() {
        for (c_idx, cand) in candidates.iter().enumerate() {
            if matched_golden.contains(&g_idx) && matched_candidates.contains(&c_idx) {
                continue;
            }
            let pair_id = format!("g{g_idx}-c{c_idx}");
            let golden_text = format_golden_for_judge(gold);
            let cand_text = format_candidate_for_judge(cand);

            match judge_pair(&pair_id, &golden_text, &cand_text, judge).await? {
                Ok(true) => extra.push(MatchEdge {
                    golden_idx: g_idx,
                    candidate_idx: c_idx,
                }),
                Ok(false) => {}
                Err(fail) => return Ok(Err(fail)),
            }
        }
    }
    Ok(Ok(extra))
}

async fn judge_pair(
    pair_id: &str,
    golden: &str,
    candidate: &str,
    judge: JudgeConfig<'_>,
) -> Result<Result<bool, (TrialStatus, String)>, String> {
    if let Some(sys1) = judge.system_one {
        let req = SystemOneTypedRequest {
            question: SystemOneQuestion {
                id: pair_id.to_owned(),
                prompt: "Does candidate finding describe the same issue as golden finding?"
                    .to_owned(),
                candidate: candidate.to_owned(),
                reference: Some(golden.to_owned()),
                criteria: Vec::new(),
            },
            kind: SystemOneQuestionKind::Boolean,
        };
        match sys1.evaluate(&req).await {
            SystemOneOutcome::Decision(dec) if dec.band == SystemOneBand::Match => {
                return Ok(Ok(true));
            }
            SystemOneOutcome::Decision(dec) if dec.band == SystemOneBand::NoMatch => {
                return Ok(Ok(false));
            }
            SystemOneOutcome::Decision(_) | SystemOneOutcome::Fallback { .. } => {
                if judge.inference.is_none() {
                    return Ok(Err((
                        TrialStatus::InfraError,
                        "Gate 2 System One escalated with no Gate 3 judge configured".to_owned(),
                    )));
                }
            }
        }
    }

    if let Some(cache) = judge.pair_cache
        && let Some(hit) = cache
            .get_async(
                judge.judge_model.to_owned(),
                golden.to_owned(),
                candidate.to_owned(),
            )
            .await
            .map_err(|e| e.to_string())?
    {
        if hit.status.is_completed() {
            return Ok(Ok(hit.matched));
        }
        return Ok(Err((hit.status, hit.reasoning)));
    }

    let Some(client) = judge.inference else {
        return Ok(Err((
            TrialStatus::InfraError,
            "no Gate 3 inference client configured".to_owned(),
        )));
    };
    let req = InferenceRequest {
        model: judge.judge_model.to_owned(),
        system: Some(
            "Respond with strict JSON: {\"matched\": true|false, \"confidence\": 0.0..1.0, \"reasoning\": \"...\"}."
                .to_owned(),
        ),
        messages: vec![InferenceMessage {
            role: InferenceRole::User,
            content: vec![InferenceContentPart::Text {
                text: format!("Golden finding:\n{golden}\n\nCandidate finding:\n{candidate}"),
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
            let entry = parse_judge_match_response(judge.judge_model, &resp.message);
            if !entry.status.is_completed() {
                return Ok(Err((entry.status, entry.reasoning)));
            }
            if let Some(cache) = judge.pair_cache {
                cache
                    .put_async(
                        judge.judge_model.to_owned(),
                        golden.to_owned(),
                        candidate.to_owned(),
                        entry.clone(),
                    )
                    .await
                    .map_err(|e| e.to_string())?;
            }
            Ok(Ok(entry.matched))
        }
        Err(failure) => {
            let status = match failure.kind {
                InferenceFailureKind::RateLimited => TrialStatus::RateLimited,
                InferenceFailureKind::Timeout => TrialStatus::Timeout,
                _ => TrialStatus::InfraError,
            };
            Ok(Err((status, failure.message)))
        }
    }
}

fn format_golden_for_judge(gold: &GoldenFinding) -> String {
    format!(
        "[{}] {}:{} ({}) {}",
        gold.id,
        gold.file.as_deref().unwrap_or("<any>"),
        gold.line.map_or_else(|| "*".to_owned(), |l| l.to_string()),
        gold.severity,
        gold.description
    )
}

fn format_candidate_for_judge(cand: &Finding) -> String {
    format!(
        "[{}] {}:{} ({}) {}",
        cand.id,
        cand.file.as_deref().unwrap_or("<any>"),
        cand.line.map_or_else(|| "*".to_owned(), |l| l.to_string()),
        cand.severity,
        cand.message
    )
}

fn collect_report_text(report: &TriageReport) -> String {
    let mut parts = Vec::new();
    if let Some(summary) = &report.summary {
        parts.push(summary.as_str());
    }
    if let Some(outcome) = &report.outcome {
        parts.push(outcome.as_str());
    }
    for f in &report.findings {
        if !f.title.is_empty() {
            parts.push(f.title.as_str());
        }
        if !f.summary.is_empty() {
            parts.push(f.summary.as_str());
        }
        if let Some(path) = &f.path {
            parts.push(path.as_str());
        }
        if let Some(rule) = &f.rule {
            parts.push(rule.as_str());
        }
    }
    parts.join("\n")
}
