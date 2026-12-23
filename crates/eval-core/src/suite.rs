//! Stateless suite manifest, deterministic Gate 1 + finding-matching scorer,
//! and multi-trial suite result aggregation (pure, WASM-clean).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::grade::{
    CheckOutcome, ClusterObservation, ClusteredStats, Finding, FindingScore, GradeError, MatchEdge,
    RegressionBudget, RegressionVerdict, TriageVerdict, TrialOutcome, TrialStatus,
    check_anchor_hit, check_clean_pr, check_collateral_damage, check_context_citation,
    check_verdict, clustered_standard_error, evaluate_regression_budget, pass_at_k, pass_pow_k,
    score_findings_indexed,
};
use crate::keys::{CaseId, ContentHash};

/// Default line proximity window (`±3` lines) for deterministic finding matching and anchor checks.
pub const DEFAULT_LINE_PROXIMITY: u32 = 3;

/// Errors raised while parsing or validating a [`SuiteManifest`] or [`SuiteCase`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SuiteError {
    #[error("failed to parse suite JSON: {0}")]
    InvalidJson(String),
    #[error("failed to parse suite TOML: {0}")]
    InvalidToml(String),
    #[error("suite manifest must contain at least one case")]
    EmptySuite,
}

/// One expected issue in a golden evaluation case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoldenFinding {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    #[serde(default)]
    pub severity: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<String>,
}

/// One case in a stateless evaluation suite manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteCase {
    pub id: CaseId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_sha: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub github_emulate: Option<String>,
    #[serde(default)]
    pub clean_pr: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_verdict: Option<TriageVerdict>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_citations: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub golden_findings: Vec<GoldenFinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_id: Option<String>,
}

/// Stateless evaluation suite manifest (JSON or TOML).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteManifest {
    #[serde(default)]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub cases: Vec<SuiteCase>,
}

/// Owned, round-trip serializable Gate 1 check result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuiteCheckResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

/// Outcome of scoring one case trial against Gate 1 checks and golden findings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseTrialResult {
    pub case_id: CaseId,
    pub cluster_id: String,
    pub trial: u32,
    pub status: TrialStatus,
    pub passed: bool,
    pub clean_pr: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<TriageVerdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_verdict: Option<TriageVerdict>,
    pub checks: Vec<SuiteCheckResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finding_score: Option<FindingScore>,
    pub candidate_count: usize,
    pub golden_count: usize,
    pub latency_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Per-case rollup across all trials in a [`SuiteRunResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteCaseSummary {
    pub case_id: CaseId,
    pub cluster_id: String,
    pub clean_pr: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_verdict: Option<TriageVerdict>,
    pub completed_trials: u32,
    pub passed_trials: u32,
    pub non_completed_trials: usize,
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass_at_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass_pow_k: Option<f64>,
    pub gate1_all_passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verdict: Option<TriageVerdict>,
    pub mean_latency_ms: f64,
}

/// Aggregate metrics across an entire suite run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteAggregate {
    pub total_cases: usize,
    pub trials_per_case: u32,
    pub completed_trials: usize,
    pub non_completed_trials: usize,
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_pass_at_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_pass_pow_k: Option<f64>,
    pub clean_prs: usize,
    pub clean_pr_false_alarms: usize,
    pub clean_pr_false_alarm_rate: f64,
    pub mean_latency_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clustered_stats: Option<ClusteredStats>,
}

/// Complete stateless suite run artifact (also directly compatible with `ceval bench` via `clusters`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteRunResult {
    pub suite_name: String,
    pub command: String,
    pub aggregate: SuiteAggregate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regression: Option<RegressionVerdict>,
    pub gate_passed: bool,
    pub cases: Vec<SuiteCaseSummary>,
    pub trials: Vec<CaseTrialResult>,
    pub clusters: Vec<ClusterObservation>,
}

/// Pure input bundle for [`score_triage_case_core`].
#[derive(Debug, Clone)]
pub struct TriageCaseScoreInput<'a> {
    pub case: &'a SuiteCase,
    pub status: TrialStatus,
    pub verdict: Option<TriageVerdict>,
    pub findings: &'a [Finding],
    pub report_text: &'a str,
    pub state_before: Option<&'a ContentHash>,
    pub state_after: Option<&'a ContentHash>,
    pub extra_matches: &'a [MatchEdge],
    pub trial: u32,
    pub latency_ms: u64,
    pub error: Option<String>,
}

impl From<CheckOutcome> for SuiteCheckResult {
    fn from(outcome: CheckOutcome) -> Self {
        Self {
            name: outcome.name.to_owned(),
            passed: outcome.passed,
            detail: outcome.detail,
        }
    }
}

impl SuiteCase {
    /// Returns the correlation cluster ID (`cluster_id` if set, otherwise `id`).
    #[must_use]
    pub fn effective_cluster_id(&self) -> &str {
        self.cluster_id
            .as_deref()
            .unwrap_or_else(|| self.id.as_str())
    }

    /// Parses a single [`SuiteCase`] from JSON or TOML text.
    ///
    /// # Errors
    /// Returns [`SuiteError`] if parsing fails.
    pub fn parse_auto(raw: &str) -> Result<Self, SuiteError> {
        let trimmed = raw.trim_start();
        if trimmed.starts_with('{') {
            serde_json::from_str(trimmed).map_err(|e| SuiteError::InvalidJson(e.to_string()))
        } else {
            toml::from_str(raw).map_err(|e| SuiteError::InvalidToml(e.to_string()))
        }
    }
}

impl SuiteManifest {
    /// Parses a [`SuiteManifest`] from JSON or TOML text and validates it is non-empty.
    ///
    /// # Errors
    /// Returns [`SuiteError`] if parsing fails or `cases` is empty.
    pub fn parse_auto(raw: &str) -> Result<Self, SuiteError> {
        let trimmed = raw.trim_start();
        let manifest: Self = if trimmed.starts_with('{') {
            serde_json::from_str(trimmed).map_err(|e| SuiteError::InvalidJson(e.to_string()))?
        } else {
            toml::from_str(raw).map_err(|e| SuiteError::InvalidToml(e.to_string()))?
        };
        if manifest.cases.is_empty() {
            return Err(SuiteError::EmptySuite);
        }
        Ok(manifest)
    }
}

impl SuiteRunResult {
    /// Returns all case IDs whose trials all completed and passed.
    #[must_use]
    pub fn passing_case_ids(&self) -> Vec<CaseId> {
        self.cases
            .iter()
            .filter(|c| {
                c.non_completed_trials == 0
                    && c.completed_trials > 0
                    && c.passed_trials == c.completed_trials
            })
            .map(|c| c.case_id.clone())
            .collect()
    }
}

/// Normalizes repository-relative file paths for deterministic comparison.
#[must_use]
pub fn normalize_file_path(raw: &str) -> String {
    let replaced = raw.trim().replace('\\', "/");
    let stripped = replaced
        .strip_prefix("./")
        .or_else(|| replaced.strip_prefix("a/"))
        .or_else(|| replaced.strip_prefix("b/"))
        .unwrap_or(&replaced);
    stripped.trim_start_matches('/').to_owned()
}

/// Deterministically matches candidate [`Finding`]s against [`GoldenFinding`]s using
/// exact ID/anchor hits, normalized file + line proximity (`±line_proximity`), or keyword matching.
#[must_use]
pub fn match_findings_deterministic(
    golden: &[GoldenFinding],
    candidates: &[Finding],
    line_proximity: u32,
) -> Vec<MatchEdge> {
    let mut edges = Vec::new();
    for (g_idx, gold) in golden.iter().enumerate() {
        for (c_idx, cand) in candidates.iter().enumerate() {
            if is_deterministic_match(gold, cand, line_proximity) {
                edges.push(MatchEdge {
                    golden_idx: g_idx,
                    candidate_idx: c_idx,
                });
            }
        }
    }
    edges
}

fn is_deterministic_match(gold: &GoldenFinding, cand: &Finding, line_proximity: u32) -> bool {
    if !gold.id.is_empty() && cand.id == gold.id {
        return true;
    }

    if gold.anchors.iter().any(|anchor| {
        !anchor.is_empty()
            && (cand.message.contains(anchor.as_str())
                || cand.id == *anchor
                || cand
                    .file
                    .as_deref()
                    .is_some_and(|f| normalize_file_path(f).contains(anchor.as_str())))
    }) {
        return true;
    }

    if let Some(g_file) = gold.file.as_deref() {
        let g_norm = normalize_file_path(g_file);
        let file_matches = cand
            .file
            .as_deref()
            .is_some_and(|c_file| normalize_file_path(c_file) == g_norm);
        if file_matches {
            match (gold.line, cand.line) {
                (Some(g_line), Some(c_line)) => {
                    if g_line.abs_diff(c_line) <= line_proximity {
                        return true;
                    }
                }
                (None, _) => {
                    if gold.keywords.is_empty() || keywords_match(&gold.keywords, &cand.message) {
                        return true;
                    }
                }
                (Some(_), None) => {}
            }
        }
        return false;
    }

    !gold.keywords.is_empty() && keywords_match(&gold.keywords, &cand.message)
}

fn keywords_match(keywords: &[String], message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    keywords
        .iter()
        .filter(|kw| !kw.is_empty())
        .all(|kw| lower.contains(&kw.to_ascii_lowercase()))
}

/// Runs all Gate 1 checks and index-keyed finding scoring for one case trial.
///
/// # Errors
/// Returns [`GradeError`] if match edges are out of bounds or count conversion overflows.
pub fn score_triage_case_core(
    input: &TriageCaseScoreInput<'_>,
) -> Result<CaseTrialResult, GradeError> {
    let normalized_findings: Vec<Finding> = input
        .findings
        .iter()
        .map(|f| Finding {
            id: f.id.clone(),
            fingerprint: f.fingerprint.clone(),
            file: f.file.as_deref().map(normalize_file_path),
            line: f.line,
            severity: f.severity.clone(),
            message: f.message.clone(),
        })
        .collect();

    let mut checks: Vec<SuiteCheckResult> = Vec::new();

    if input.case.clean_pr {
        checks.push(check_clean_pr(input.status, &normalized_findings).into());
    }
    if let Some(expected) = input.case.expected_verdict {
        checks.push(check_verdict(input.status, expected, input.verdict).into());
    }
    for gold in &input.case.golden_findings {
        if let (Some(file), Some(line)) = (gold.file.as_deref(), gold.line) {
            let norm = normalize_file_path(file);
            let start = line.saturating_sub(DEFAULT_LINE_PROXIMITY);
            let end = line.saturating_add(DEFAULT_LINE_PROXIMITY);
            checks.push(
                check_anchor_hit(input.status, &normalized_findings, &norm, start, end).into(),
            );
        }
    }
    if !input.case.required_citations.is_empty() {
        let refs: Vec<&str> = input
            .case
            .required_citations
            .iter()
            .map(String::as_str)
            .collect();
        checks.push(check_context_citation(input.report_text, &refs).into());
    }
    if let (Some(before), Some(after)) = (input.state_before, input.state_after) {
        checks.push(check_collateral_damage(before, after).into());
    }

    let mut unique_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for edge in match_findings_deterministic(
        &input.case.golden_findings,
        &normalized_findings,
        DEFAULT_LINE_PROXIMITY,
    ) {
        unique_edges.insert((edge.golden_idx, edge.candidate_idx));
    }
    for edge in input.extra_matches {
        unique_edges.insert((edge.golden_idx, edge.candidate_idx));
    }
    let merged_edges: Vec<MatchEdge> = unique_edges
        .into_iter()
        .map(|(golden_idx, candidate_idx)| MatchEdge {
            golden_idx,
            candidate_idx,
        })
        .collect();

    let finding_score = if input.status.is_completed() {
        Some(score_findings_indexed(
            input.status,
            input.case.golden_findings.len(),
            normalized_findings.len(),
            &merged_edges,
        )?)
    } else {
        None
    };

    let checks_ok = checks.iter().all(|c| c.passed);
    let golden_ok = if input.case.golden_findings.is_empty() {
        true
    } else {
        finding_score
            .as_ref()
            .is_some_and(|score| score.fn_count == 0)
    };
    let passed = input.status.is_completed() && checks_ok && golden_ok;

    Ok(CaseTrialResult {
        case_id: input.case.id.clone(),
        cluster_id: input.case.effective_cluster_id().to_owned(),
        trial: input.trial,
        status: input.status,
        passed,
        clean_pr: input.case.clean_pr,
        verdict: input.verdict,
        expected_verdict: input.case.expected_verdict,
        checks,
        finding_score,
        candidate_count: normalized_findings.len(),
        golden_count: input.case.golden_findings.len(),
        latency_ms: input.latency_ms,
        error: input.error.clone(),
    })
}

#[derive(Debug, Default)]
struct SuiteAccumulator {
    completed_trials: usize,
    non_completed_trials: usize,
    true_pos: usize,
    false_pos: usize,
    false_neg: usize,
    pass_at_k_sum: f64,
    pass_pow_k_sum: f64,
    pass_k_counted: u32,
    clean_prs: usize,
    clean_pr_false_alarms: usize,
    total_latency_ms: u64,
    current_passed_ids: Vec<CaseId>,
}

/// Aggregates trial outcomes into a [`SuiteRunResult`] with `pass@k`, `pass^k`,
/// repo/PR clustered standard errors, and optional regression budget gating.
///
/// # Errors
/// Returns [`GradeError`] if statistical estimators fail.
pub fn aggregate_suite_results(
    suite_name: String,
    command: String,
    manifest: &SuiteManifest,
    mut trials: Vec<CaseTrialResult>,
    trials_per_case: u32,
    baseline_passed: Option<&[CaseId]>,
    budget: Option<&RegressionBudget>,
) -> Result<SuiteRunResult, GradeError> {
    trials.sort_by(|a, b| a.case_id.cmp(&b.case_id).then(a.trial.cmp(&b.trial)));

    let mut by_case: BTreeMap<&CaseId, Vec<&CaseTrialResult>> = BTreeMap::new();
    let mut by_cluster: BTreeMap<String, Vec<TrialOutcome>> = BTreeMap::new();
    for tr in &trials {
        by_case.entry(&tr.case_id).or_default().push(tr);
        by_cluster
            .entry(tr.cluster_id.clone())
            .or_default()
            .push(TrialOutcome {
                status: tr.status,
                passed: tr.passed,
            });
    }

    let k = trials_per_case.max(1);
    let mut acc = SuiteAccumulator::default();
    let mut cases = Vec::with_capacity(manifest.cases.len());

    for case in &manifest.cases {
        let case_trials = by_case.get(&case.id).map_or(&[][..], Vec::as_slice);
        let summary = summarize_single_case(case, case_trials, k, &mut acc)?;
        cases.push(summary);
    }

    let clusters: Vec<ClusterObservation> = by_cluster
        .into_iter()
        .map(|(cluster_id, trials)| ClusterObservation { cluster_id, trials })
        .collect();
    let clustered_stats = clustered_standard_error(&clusters, false).ok();

    let (precision, recall, f1) = if acc.completed_trials == 0 {
        (0.0, 0.0, 0.0)
    } else {
        compute_prf(
            acc.true_pos,
            acc.false_pos,
            acc.false_neg,
            acc.true_pos + acc.false_neg == 0,
        )
    };
    let (mean_pass_at_k, mean_pass_pow_k) = if acc.pass_k_counted == 0 {
        (None, None)
    } else {
        let denom = f64::from(acc.pass_k_counted);
        (
            Some(acc.pass_at_k_sum / denom),
            Some(acc.pass_pow_k_sum / denom),
        )
    };
    let clean_pr_false_alarm_rate = if acc.clean_prs == 0 {
        0.0
    } else {
        usize_to_f64(acc.clean_pr_false_alarms) / usize_to_f64(acc.clean_prs)
    };
    let mean_latency_ms = if trials.is_empty() {
        0.0
    } else {
        u64_to_f64(acc.total_latency_ms) / usize_to_f64(trials.len())
    };

    let regression = match (baseline_passed, budget) {
        (Some(base), Some(b)) => Some(evaluate_regression_budget(
            manifest.cases.len(),
            base,
            &acc.current_passed_ids,
            b,
        )?),
        _ => None,
    };
    let gate_passed = regression.as_ref().is_none_or(|r| r.passed);

    Ok(SuiteRunResult {
        suite_name,
        command,
        aggregate: SuiteAggregate {
            total_cases: manifest.cases.len(),
            trials_per_case: k,
            completed_trials: acc.completed_trials,
            non_completed_trials: acc.non_completed_trials,
            tp: acc.true_pos,
            fp: acc.false_pos,
            fn_count: acc.false_neg,
            precision,
            recall,
            f1,
            mean_pass_at_k,
            mean_pass_pow_k,
            clean_prs: acc.clean_prs,
            clean_pr_false_alarms: acc.clean_pr_false_alarms,
            clean_pr_false_alarm_rate,
            mean_latency_ms,
            clustered_stats,
        },
        regression,
        gate_passed,
        cases,
        trials,
        clusters,
    })
}

fn summarize_single_case(
    case: &SuiteCase,
    case_trials: &[&CaseTrialResult],
    k: u32,
    acc: &mut SuiteAccumulator,
) -> Result<SuiteCaseSummary, GradeError> {
    let mut comp = 0u32;
    let mut pass = 0u32;
    let mut non_comp = 0usize;
    let mut hits = 0usize;
    let mut false_alarms = 0usize;
    let mut misses = 0usize;
    let mut gate1_all = !case_trials.is_empty();
    let mut last_verdict = None;
    let mut case_latency = 0u64;

    for tr in case_trials {
        case_latency = case_latency.saturating_add(tr.latency_ms);
        acc.total_latency_ms = acc.total_latency_ms.saturating_add(tr.latency_ms);
        if tr.verdict.is_some() {
            last_verdict = tr.verdict;
        }
        if !tr.checks.iter().all(|c| c.passed) {
            gate1_all = false;
        }
        if tr.status.is_completed() {
            comp = comp.saturating_add(1);
            acc.completed_trials = acc.completed_trials.saturating_add(1);
            if tr.passed {
                pass = pass.saturating_add(1);
            }
            if let Some(score) = &tr.finding_score {
                hits = hits.saturating_add(score.tp);
                false_alarms = false_alarms.saturating_add(score.fp);
                misses = misses.saturating_add(score.fn_count);
            }
            if case.clean_pr {
                acc.clean_prs = acc.clean_prs.saturating_add(1);
                if tr.candidate_count > 0 {
                    acc.clean_pr_false_alarms = acc.clean_pr_false_alarms.saturating_add(1);
                }
            }
        } else {
            non_comp = non_comp.saturating_add(1);
            acc.non_completed_trials = acc.non_completed_trials.saturating_add(1);
            gate1_all = false;
        }
    }

    acc.true_pos = acc.true_pos.saturating_add(hits);
    acc.false_pos = acc.false_pos.saturating_add(false_alarms);
    acc.false_neg = acc.false_neg.saturating_add(misses);

    let (pk, ppk) = if comp >= k {
        let a = pass_at_k(comp, pass, k)?;
        let b = pass_pow_k(comp, pass, k)?;
        acc.pass_at_k_sum += a;
        acc.pass_pow_k_sum += b;
        acc.pass_k_counted = acc.pass_k_counted.saturating_add(1);
        (Some(a), Some(b))
    } else {
        (None, None)
    };

    if non_comp == 0 && comp > 0 && pass == comp {
        acc.current_passed_ids.push(case.id.clone());
    }

    let (precision, recall, f1) = if comp == 0 {
        (0.0, 0.0, 0.0)
    } else {
        compute_prf(hits, false_alarms, misses, case.golden_findings.is_empty())
    };
    let mean_latency_ms = if case_trials.is_empty() {
        0.0
    } else {
        u64_to_f64(case_latency) / usize_to_f64(case_trials.len())
    };

    Ok(SuiteCaseSummary {
        case_id: case.id.clone(),
        cluster_id: case.effective_cluster_id().to_owned(),
        clean_pr: case.clean_pr,
        expected_verdict: case.expected_verdict,
        completed_trials: comp,
        passed_trials: pass,
        non_completed_trials: non_comp,
        tp: hits,
        fp: false_alarms,
        fn_count: misses,
        precision,
        recall,
        f1,
        pass_at_k: pk,
        pass_pow_k: ppk,
        gate1_all_passed: gate1_all,
        last_verdict,
        mean_latency_ms,
    })
}

fn compute_prf(tp: usize, fp: usize, fn_count: usize, no_golden: bool) -> (f64, f64, f64) {
    let hits = usize_to_f64(tp);
    let false_pos = usize_to_f64(fp);
    let false_neg = usize_to_f64(fn_count);
    let precision = if tp + fp == 0 {
        if no_golden { 1.0 } else { 0.0 }
    } else {
        hits / (hits + false_pos)
    };
    let recall = if tp + fn_count == 0 {
        1.0
    } else {
        hits / (hits + false_neg)
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    (precision, recall, f1)
}

fn usize_to_f64(v: usize) -> f64 {
    f64::from(u32::try_from(v).unwrap_or(u32::MAX))
}

#[allow(clippy::cast_precision_loss)]
const fn u64_to_f64(v: u64) -> f64 {
    v as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::sha256_bytes;

    #[test]
    fn manifest_parses_json_and_toml_and_scores_gate1_and_findings()
    -> Result<(), Box<dyn std::error::Error>> {
        let toml_src = r#"
name = "demo-suite"

[[cases]]
id = "buggy-1"
expected_verdict = "request_changes"
required_citations = ["src/auth.rs", "verify_token"]
cluster_id = "repo-a"

[[cases.golden_findings]]
id = "g-1"
file = "src/auth.rs"
line = 42
severity = "high"
description = "Missing signature check"

[[cases]]
id = "clean-1"
clean_pr = true
expected_verdict = "approve"
cluster_id = "repo-b"
"#;
        let manifest = SuiteManifest::parse_auto(toml_src)?;
        assert_eq!(manifest.cases.len(), 2);

        let json_roundtrip = serde_json::to_string(&manifest)?;
        let from_json = SuiteManifest::parse_auto(&json_roundtrip)?;
        assert_eq!(from_json, manifest);

        let buggy = manifest.cases.first().ok_or("missing buggy case")?;
        let clean = manifest.cases.get(1).ok_or("missing clean case")?;

        let h_same = sha256_bytes(b"sim-state");
        let h_mut = sha256_bytes(b"sim-mutated");

        let cand = Finding {
            id: "f-1".to_owned(),
            fingerprint: "fp1".to_owned(),
            file: Some("./src/auth.rs".to_owned()),
            line: Some(44), // within ±3 lines of 42
            severity: "high".to_owned(),
            message: "verify_token skips signature check".to_owned(),
        };

        let ok_trial = score_triage_case_core(&TriageCaseScoreInput {
            case: buggy,
            status: TrialStatus::Completed,
            verdict: Some(TriageVerdict::RequestChanges),
            findings: &[cand],
            report_text: "Issue in src/auth.rs inside verify_token",
            state_before: Some(&h_same),
            state_after: Some(&h_same),
            extra_matches: &[],
            trial: 1,
            latency_ms: 120,
            error: None,
        })?;
        assert!(ok_trial.passed);
        assert_eq!(ok_trial.checks.len(), 4); // verdict, anchor_hit, context_citation, collateral_damage
        assert!(ok_trial.checks.iter().all(|c| c.passed));
        let score = ok_trial.finding_score.as_ref().ok_or("missing score")?;
        assert_eq!((score.tp, score.fp, score.fn_count), (1, 0, 0));

        // Clean PR with collateral mutation fails Gate 1.
        let clean_trial = score_triage_case_core(&TriageCaseScoreInput {
            case: clean,
            status: TrialStatus::Completed,
            verdict: Some(TriageVerdict::Approve),
            findings: &[],
            report_text: "clean",
            state_before: Some(&h_same),
            state_after: Some(&h_mut),
            extra_matches: &[],
            trial: 1,
            latency_ms: 80,
            error: None,
        })?;
        assert!(!clean_trial.passed);
        assert!(
            clean_trial
                .checks
                .iter()
                .any(|c| c.name == "collateral_damage" && !c.passed)
        );

        let agg = aggregate_suite_results(
            manifest.name.clone(),
            "mock".to_owned(),
            &manifest,
            vec![ok_trial, clean_trial],
            1,
            Some(&[buggy.id.clone(), clean.id.clone()]),
            Some(&RegressionBudget {
                max_miss: 0,
                max_drop: 0.0,
            }),
        )?;
        assert!(!agg.gate_passed);
        assert_eq!(agg.aggregate.tp, 1);
        assert_eq!(agg.aggregate.clean_prs, 1);
        assert_eq!(agg.aggregate.clean_pr_false_alarms, 0);
        assert!(agg.aggregate.clustered_stats.is_some());
        assert_eq!(agg.clusters.len(), 2);
        Ok(())
    }

    #[test]
    fn partial_non_completed_trial_is_excluded_from_passing_case_ids()
    -> Result<(), Box<dyn std::error::Error>> {
        let toml_src = r#"
name = "partial-suite"

[[cases]]
id = "clean-1"
clean_pr = true
expected_verdict = "approve"
"#;
        let manifest = SuiteManifest::parse_auto(toml_src)?;
        let case = manifest.cases.first().ok_or("missing case")?;

        let passed_trial = score_triage_case_core(&TriageCaseScoreInput {
            case,
            status: TrialStatus::Completed,
            verdict: Some(TriageVerdict::Approve),
            findings: &[],
            report_text: "clean",
            state_before: None,
            state_after: None,
            extra_matches: &[],
            trial: 1,
            latency_ms: 50,
            error: None,
        })?;
        let timed_out_trial = score_triage_case_core(&TriageCaseScoreInput {
            case,
            status: TrialStatus::Timeout,
            verdict: None,
            findings: &[],
            report_text: "",
            state_before: None,
            state_after: None,
            extra_matches: &[],
            trial: 2,
            latency_ms: 1000,
            error: Some("timeout".to_owned()),
        })?;

        let result = aggregate_suite_results(
            manifest.name.clone(),
            "mock".to_owned(),
            &manifest,
            vec![passed_trial, timed_out_trial],
            2,
            Some(std::slice::from_ref(&case.id)),
            Some(&RegressionBudget {
                max_miss: 0,
                max_drop: 0.0,
            }),
        )?;

        assert_eq!(result.passing_case_ids(), Vec::<CaseId>::new());
        assert!(!result.gate_passed);
        Ok(())
    }

    #[test]
    fn zero_completed_trials_reports_zero_prf() -> Result<(), Box<dyn std::error::Error>> {
        let toml_src = r#"
name = "all-failed-suite"

[[cases]]
id = "clean-1"
clean_pr = true
expected_verdict = "approve"
"#;
        let manifest = SuiteManifest::parse_auto(toml_src)?;
        let case = manifest.cases.first().ok_or("missing case")?;

        let timed_out_trial = score_triage_case_core(&TriageCaseScoreInput {
            case,
            status: TrialStatus::Timeout,
            verdict: None,
            findings: &[],
            report_text: "",
            state_before: None,
            state_after: None,
            extra_matches: &[],
            trial: 1,
            latency_ms: 1000,
            error: Some("timeout".to_owned()),
        })?;

        let result = aggregate_suite_results(
            manifest.name.clone(),
            "mock".to_owned(),
            &manifest,
            vec![timed_out_trial],
            1,
            None,
            None,
        )?;

        assert_eq!(result.aggregate.completed_trials, 0);
        assert!((result.aggregate.precision - 0.0).abs() < f64::EPSILON);
        assert!((result.aggregate.recall - 0.0).abs() < f64::EPSILON);
        assert!((result.aggregate.f1 - 0.0).abs() < f64::EPSILON);
        let case_summary = result.cases.first().ok_or("missing case summary")?;
        assert!((case_summary.precision - 0.0).abs() < f64::EPSILON);
        assert!((case_summary.recall - 0.0).abs() < f64::EPSILON);
        assert!((case_summary.f1 - 0.0).abs() < f64::EPSILON);
        Ok(())
    }
}
