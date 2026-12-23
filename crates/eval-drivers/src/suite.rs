//! End-to-end Triage case scoring driver combining Gate 1 deterministic checks,
//! deterministic overlap matching, and optional Gate 2 (`SystemOneClient`) ->
//! Gate 3 (`InferenceClient` + `PairCache`) semantic finding matching.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use eval_core::grade::{Finding, MatchEdge, TrialStatus};
use eval_core::keys::ContentHash;
use eval_core::protocol::{
    InferenceContentPart, InferenceFailureKind, InferenceMessage, InferenceRequest, InferenceRole,
    SystemOneBand, SystemOneQuestion,
};
use eval_core::suite::{
    CaseTrialResult, DEFAULT_LINE_PROXIMITY, GoldenFinding, SuiteCase, SuiteManifest,
    TriageCaseScoreInput, match_findings_deterministic, score_triage_case_core,
};

use crate::inference::InferenceClient;
use crate::martian::TriageReport;
use crate::pair_cache::{PairCache, PairJudgeEntry};
use crate::store::read_file_bounded;
use crate::system_one::{
    SystemOneClient, SystemOneOutcome, SystemOneQuestionKind, SystemOneTypedRequest,
};

/// Maximum size of a suite manifest or case file on disk (16 MiB).
pub const MAX_SUITE_FILE_BYTES: u64 = 16 * 1024 * 1024;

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

/// Scores a [`TriageReport`] against a [`SuiteCase`] end-to-end:
/// runs all Gate 1 checks, deterministic finding overlap matching, and optional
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
        latency_ms: params.latency_ms,
        error,
    };
    score_triage_case_core(&input).map_err(|e| e.to_string())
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
