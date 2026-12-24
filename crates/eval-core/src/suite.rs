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
use crate::keys::{CaseId, ContentHash, StepSeq};
use crate::protocol::{
    InferenceContentPart, InferenceMessage, InferenceRole, LogEvent, ModelOutcome, RunLog,
};

/// Default line proximity window (`±3` lines) for deterministic finding matching and anchor checks.
pub const DEFAULT_LINE_PROXIMITY: u32 = 3;

/// Epsilon tolerance for floating-point per-case pass-rate comparisons.
pub const PASS_RATE_EPSILON: f64 = 1e-9;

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

/// Target surface inspected by text assertions.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionTarget {
    #[default]
    Stdout,
    Output,
    File {
        path: String,
    },
}

/// Deterministic assertion checked against a [`GenericTrialObservation`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CaseAssertion {
    ExitCode {
        expected: i32,
    },
    FileExists {
        path: String,
    },
    TextContains {
        needle: String,
        #[serde(default)]
        target: AssertionTarget,
    },
    TextNotContains {
        needle: String,
        #[serde(default)]
        target: AssertionTarget,
    },
    JsonPathEq {
        path: String,
        expected: serde_json::Value,
    },
    ToolCalled {
        tool: String,
    },
    ToolNotCalled {
        tool: String,
    },
}

/// Pure observation data collected from a generic trial execution for deterministic assertion evaluation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenericTrialObservation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub stdout: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_json: Option<serde_json::Value>,
    #[serde(default)]
    pub existing_files: BTreeSet<String>,
    #[serde(default)]
    pub file_contents: BTreeMap<String, String>,
    #[serde(default)]
    pub tools_called: Vec<String>,
    #[serde(default)]
    pub refused_tool_calls: Vec<String>,
}

/// Policy governing per-case baseline regression gating, expected fixes, and resource ratio budgets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SuiteBaselinePolicy {
    /// Maximum number of baseline cases allowed to regress in pass rate.
    #[serde(default)]
    pub max_miss: usize,
    /// Maximum aggregate pass-rate drop (`0.0..=1.0`) allowed against baseline.
    #[serde(default)]
    pub max_drop: f64,
    /// Case IDs that must flip from failing in baseline to passing 100% in candidate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expect_fix: Vec<String>,
    /// Optional maximum candidate/baseline mean latency ratio (for example, `2.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_latency_ratio: Option<f64>,
    /// Optional maximum candidate/baseline mean total tokens ratio (for example, `2.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens_ratio: Option<f64>,
    /// Optional maximum candidate/baseline mean tool calls ratio (for example, `2.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tool_calls_ratio: Option<f64>,
    /// When `true`, compare only cases present in `candidate` against their matching baseline cases.
    #[serde(default)]
    pub subset_only: bool,
}

/// Detailed outcome of comparing a candidate [`SuiteRunResult`] against a baseline [`SuiteRunResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteRegressionSummary {
    pub passed: bool,
    pub regressed_cases: Vec<CaseId>,
    pub improved_cases: Vec<CaseId>,
    pub non_completed_cases: Vec<CaseId>,
    pub baseline_mean_pass_rate: f64,
    pub candidate_mean_pass_rate: f64,
    pub pass_rate_drop: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_fixes_unmet: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub budget_violations: Vec<String>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trials: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<CaseId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_mb: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assertions: Vec<CaseAssertion>,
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
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub tool_calls: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refused_tool_calls: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<String>,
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
    #[serde(default)]
    pub not_run_trials: u32,
    #[serde(default)]
    pub passed_checks: u32,
    #[serde(default)]
    pub total_checks: u32,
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
    #[serde(default)]
    pub mean_prompt_tokens: f64,
    #[serde(default)]
    pub mean_total_tokens: f64,
    #[serde(default)]
    pub mean_tool_calls: f64,
    #[serde(default)]
    pub total_refused_tool_calls: usize,
}

/// Aggregate metrics across an entire suite run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteAggregate {
    pub total_cases: usize,
    pub trials_per_case: u32,
    pub completed_trials: usize,
    pub non_completed_trials: usize,
    #[serde(default)]
    pub not_run_trials: u32,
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
    #[serde(default)]
    pub mean_prompt_tokens: f64,
    #[serde(default)]
    pub mean_total_tokens: f64,
    #[serde(default)]
    pub mean_tool_calls: f64,
    #[serde(default)]
    pub total_refused_tool_calls: usize,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_regression: Option<SuiteRegressionSummary>,
    pub gate_passed: bool,
    #[serde(default)]
    pub has_review_findings: bool,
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
    /// Returns `true` when the suite contains review-specific findings or signals.
    #[must_use]
    pub fn show_review_metrics(&self) -> bool {
        self.has_review_findings
            || self
                .cases
                .iter()
                .any(|c| c.clean_pr || c.tp > 0 || c.fp > 0 || c.fn_count > 0)
    }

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
        prompt_tokens: 0,
        total_tokens: 0,
        tool_calls: 0,
        refused_tool_calls: Vec::new(),
        artifacts: Vec::new(),
    })
}

/// Pure deterministic evaluator for generic [`CaseAssertion`]s against a [`GenericTrialObservation`].
#[must_use]
pub fn evaluate_case_assertions(
    assertions: &[CaseAssertion],
    obs: &GenericTrialObservation,
) -> Vec<SuiteCheckResult> {
    assertions
        .iter()
        .map(|assertion| evaluate_single_assertion(assertion, obs))
        .collect()
}

fn evaluate_single_assertion(
    assertion: &CaseAssertion,
    obs: &GenericTrialObservation,
) -> SuiteCheckResult {
    match assertion {
        CaseAssertion::ExitCode { expected } => match obs.exit_code {
            Some(actual) if actual == *expected => SuiteCheckResult {
                name: "exit_code".to_owned(),
                passed: true,
                detail: format!("exit code matched {expected}"),
            },
            Some(actual) => SuiteCheckResult {
                name: "exit_code".to_owned(),
                passed: false,
                detail: format!("expected exit code {expected}, got {actual}"),
            },
            None => SuiteCheckResult {
                name: "exit_code".to_owned(),
                passed: false,
                detail: format!("expected exit code {expected}, got none"),
            },
        },
        CaseAssertion::FileExists { path } => {
            let norm = normalize_file_path(path);
            let exists = obs.existing_files.contains(path)
                || obs.existing_files.contains(&norm)
                || obs.file_contents.contains_key(path)
                || obs.file_contents.contains_key(&norm);
            let detail = if exists {
                format!("file exists: {path}")
            } else {
                format!("expected file to exist: {path}")
            };
            SuiteCheckResult {
                name: "file_exists".to_owned(),
                passed: exists,
                detail,
            }
        }
        CaseAssertion::TextContains { needle, target } => {
            evaluate_text_assertion("text_contains", needle, target, obs, true)
        }
        CaseAssertion::TextNotContains { needle, target } => {
            evaluate_text_assertion("text_not_contains", needle, target, obs, false)
        }
        CaseAssertion::JsonPathEq { path, expected } => {
            let Some(root) = obs.output_json.as_ref() else {
                return SuiteCheckResult {
                    name: "json_path_eq".to_owned(),
                    passed: false,
                    detail: format!("json path `{path}` unavailable: output_json is none"),
                };
            };
            match resolve_json_path(root, path) {
                Some(actual) if actual == expected => SuiteCheckResult {
                    name: "json_path_eq".to_owned(),
                    passed: true,
                    detail: format!("json path `{path}` matched {expected}"),
                },
                Some(actual) => SuiteCheckResult {
                    name: "json_path_eq".to_owned(),
                    passed: false,
                    detail: format!("json path `{path}` expected {expected}, got {actual}"),
                },
                None => SuiteCheckResult {
                    name: "json_path_eq".to_owned(),
                    passed: false,
                    detail: format!("json path `{path}` not found"),
                },
            }
        }
        CaseAssertion::ToolCalled { tool } => {
            let called = obs.tools_called.iter().any(|t| t == tool);
            let detail = if called {
                format!("tool `{tool}` was called")
            } else {
                format!("expected tool `{tool}` to be called")
            };
            SuiteCheckResult {
                name: "tool_called".to_owned(),
                passed: called,
                detail,
            }
        }
        CaseAssertion::ToolNotCalled { tool } => {
            let called = obs.tools_called.iter().any(|t| t == tool);
            let detail = if called {
                format!("forbidden tool `{tool}` was called")
            } else {
                format!("tool `{tool}` was not called")
            };
            SuiteCheckResult {
                name: "tool_not_called".to_owned(),
                passed: !called,
                detail,
            }
        }
    }
}

fn evaluate_text_assertion(
    name: &str,
    needle: &str,
    target: &AssertionTarget,
    obs: &GenericTrialObservation,
    expect_present: bool,
) -> SuiteCheckResult {
    let (target_label, text) = match target {
        AssertionTarget::Stdout => ("stdout".to_owned(), Some(obs.stdout.clone())),
        AssertionTarget::Output => {
            let rendered = obs.output_json.as_ref().map(|val| match val {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            });
            ("output".to_owned(), rendered)
        }
        AssertionTarget::File { path } => {
            let norm = normalize_file_path(path);
            let content = obs
                .file_contents
                .get(path)
                .or_else(|| obs.file_contents.get(&norm))
                .cloned();
            (format!("file `{path}`"), content)
        }
    };

    let Some(haystack) = text else {
        return SuiteCheckResult {
            name: name.to_owned(),
            passed: false,
            detail: format!("target {target_label} is unavailable"),
        };
    };

    let contains = haystack.contains(needle);
    let passed = if expect_present { contains } else { !contains };
    let detail = if expect_present {
        if passed {
            format!("{target_label} contained `{needle}`")
        } else {
            format!("{target_label} did not contain `{needle}`")
        }
    } else if passed {
        format!("{target_label} did not contain `{needle}`")
    } else {
        format!("{target_label} unexpectedly contained `{needle}`")
    };

    SuiteCheckResult {
        name: name.to_owned(),
        passed,
        detail,
    }
}

fn resolve_json_path<'a>(root: &'a serde_json::Value, path: &str) -> Option<&'a serde_json::Value> {
    if path.is_empty() {
        return Some(root);
    }
    let mut current = root;
    for segment in path.split('.') {
        match current {
            serde_json::Value::Object(map) => {
                current = map.get(segment)?;
            }
            serde_json::Value::Array(items) => {
                let idx: usize = segment.parse().ok()?;
                current = items.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(current)
}

/// Evaluates per-case pass-rate regressions, `expect_fix` flips, and suite-wide plus per-case
/// resource ratio budgets for a candidate [`SuiteRunResult`] against a baseline [`SuiteRunResult`].
#[must_use]
pub fn evaluate_suite_baseline(
    baseline: &SuiteRunResult,
    candidate: &SuiteRunResult,
    policy: &SuiteBaselinePolicy,
) -> SuiteRegressionSummary {
    let base_cases: BTreeMap<&str, &SuiteCaseSummary> = baseline
        .cases
        .iter()
        .map(|c| (c.case_id.as_str(), c))
        .collect();
    let cand_cases: BTreeMap<&str, &SuiteCaseSummary> = candidate
        .cases
        .iter()
        .map(|c| (c.case_id.as_str(), c))
        .collect();

    let mut non_completed_cases = Vec::new();
    for cand in &candidate.cases {
        if cand.non_completed_trials > 0 || cand.completed_trials == 0 {
            non_completed_cases.push(cand.case_id.clone());
        }
    }

    let matched_pairs: Vec<(&SuiteCaseSummary, &SuiteCaseSummary)> = candidate
        .cases
        .iter()
        .filter_map(|cand| {
            base_cases
                .get(cand.case_id.as_str())
                .map(|base| (*base, cand))
        })
        .collect();

    let mut regressed_cases = Vec::new();
    let mut improved_cases = Vec::new();
    for base in &baseline.cases {
        let base_rate = case_pass_rate(base);
        match cand_cases.get(base.case_id.as_str()) {
            None => {
                if !policy.subset_only && base_rate > PASS_RATE_EPSILON {
                    regressed_cases.push(base.case_id.clone());
                }
            }
            Some(cand) => {
                let cand_rate = case_pass_rate(cand);
                if cand_rate + PASS_RATE_EPSILON < base_rate {
                    regressed_cases.push(base.case_id.clone());
                } else if cand_rate > base_rate + PASS_RATE_EPSILON {
                    improved_cases.push(base.case_id.clone());
                }
            }
        }
    }

    let (baseline_mean_pass_rate, candidate_mean_pass_rate) = if policy.subset_only {
        let matched_base: Vec<&SuiteCaseSummary> =
            matched_pairs.iter().map(|(base, _)| *base).collect();
        let matched_cand: Vec<&SuiteCaseSummary> =
            matched_pairs.iter().map(|(_, cand)| *cand).collect();
        (
            mean_case_pass_rate_refs(&matched_base),
            mean_case_pass_rate_refs(&matched_cand),
        )
    } else {
        (
            mean_case_pass_rate(&baseline.cases),
            mean_case_pass_rate(&candidate.cases),
        )
    };
    let pass_rate_drop = (baseline_mean_pass_rate - candidate_mean_pass_rate).max(0.0);

    let expected_fixes_unmet = check_expected_fixes(&policy.expect_fix, &base_cases, &cand_cases);

    let mut budget_violations = Vec::new();
    check_suite_resource_budgets(
        baseline,
        candidate,
        &matched_pairs,
        policy,
        &mut budget_violations,
    );

    let passed = non_completed_cases.is_empty()
        && regressed_cases.len() <= policy.max_miss
        && pass_rate_drop <= policy.max_drop + PASS_RATE_EPSILON
        && expected_fixes_unmet.is_empty()
        && budget_violations.is_empty();

    SuiteRegressionSummary {
        passed,
        regressed_cases,
        improved_cases,
        non_completed_cases,
        baseline_mean_pass_rate,
        candidate_mean_pass_rate,
        pass_rate_drop,
        expected_fixes_unmet,
        budget_violations,
    }
}

fn check_expected_fixes(
    expect_fix: &[String],
    base_cases: &BTreeMap<&str, &SuiteCaseSummary>,
    cand_cases: &BTreeMap<&str, &SuiteCaseSummary>,
) -> Vec<String> {
    let mut unmet = Vec::new();
    for case_id in expect_fix {
        let Some(base) = base_cases.get(case_id.as_str()) else {
            unmet.push(format!("expected fix `{case_id}` not found in baseline"));
            continue;
        };
        if case_is_full_pass(base) {
            unmet.push(format!(
                "expected fix `{case_id}` was already passing 100% in baseline"
            ));
            continue;
        }
        let Some(cand) = cand_cases.get(case_id.as_str()) else {
            unmet.push(format!("expected fix `{case_id}` not found in candidate"));
            continue;
        };
        if !case_is_full_pass(cand) {
            unmet.push(format!(
                "expected fix `{case_id}` did not pass 100% in candidate ({}/{} passed, {} non-completed)",
                cand.passed_trials, cand.completed_trials, cand.non_completed_trials
            ));
        }
    }
    unmet
}

fn check_suite_resource_budgets(
    baseline: &SuiteRunResult,
    candidate: &SuiteRunResult,
    matched_pairs: &[(&SuiteCaseSummary, &SuiteCaseSummary)],
    policy: &SuiteBaselinePolicy,
    budget_violations: &mut Vec<String>,
) {
    let (base_latency, base_tokens, base_tools, cand_latency, cand_tokens, cand_tools) =
        if policy.subset_only {
            let (bl, bt, bc) = matched_subset_resource_means(matched_pairs, true);
            let (cl, ct, cc) = matched_subset_resource_means(matched_pairs, false);
            (bl, bt, bc, cl, ct, cc)
        } else {
            (
                baseline.aggregate.mean_latency_ms,
                baseline.aggregate.mean_total_tokens,
                baseline.aggregate.mean_tool_calls,
                candidate.aggregate.mean_latency_ms,
                candidate.aggregate.mean_total_tokens,
                candidate.aggregate.mean_tool_calls,
            )
        };

    check_ratio_budget(
        "mean_latency_ms",
        base_latency,
        cand_latency,
        policy.max_latency_ratio,
        budget_violations,
    );
    check_ratio_budget(
        "mean_total_tokens",
        base_tokens,
        cand_tokens,
        policy.max_tokens_ratio,
        budget_violations,
    );
    check_ratio_budget(
        "mean_tool_calls",
        base_tools,
        cand_tools,
        policy.max_tool_calls_ratio,
        budget_violations,
    );

    for (base_case, cand_case) in matched_pairs {
        let cid = cand_case.case_id.as_str();
        check_ratio_budget(
            &format!("case `{cid}` mean_latency_ms"),
            base_case.mean_latency_ms,
            cand_case.mean_latency_ms,
            policy.max_latency_ratio,
            budget_violations,
        );
        check_ratio_budget(
            &format!("case `{cid}` mean_total_tokens"),
            base_case.mean_total_tokens,
            cand_case.mean_total_tokens,
            policy.max_tokens_ratio,
            budget_violations,
        );
        check_ratio_budget(
            &format!("case `{cid}` mean_tool_calls"),
            base_case.mean_tool_calls,
            cand_case.mean_tool_calls,
            policy.max_tool_calls_ratio,
            budget_violations,
        );
    }
}

fn matched_subset_resource_means(
    matched_pairs: &[(&SuiteCaseSummary, &SuiteCaseSummary)],
    use_baseline: bool,
) -> (f64, f64, f64) {
    if matched_pairs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let denom = usize_to_f64(matched_pairs.len());
    let mut latency = 0.0;
    let mut tokens = 0.0;
    let mut tools = 0.0;
    for (base, cand) in matched_pairs {
        let item = if use_baseline { base } else { cand };
        latency += item.mean_latency_ms;
        tokens += item.mean_total_tokens;
        tools += item.mean_tool_calls;
    }
    (latency / denom, tokens / denom, tools / denom)
}

fn case_pass_rate(summary: &SuiteCaseSummary) -> f64 {
    if summary.completed_trials == 0 {
        0.0
    } else {
        f64::from(summary.passed_trials) / f64::from(summary.completed_trials)
    }
}

const fn case_is_full_pass(summary: &SuiteCaseSummary) -> bool {
    summary.non_completed_trials == 0
        && summary.completed_trials > 0
        && summary.passed_trials == summary.completed_trials
}

fn mean_case_pass_rate(cases: &[SuiteCaseSummary]) -> f64 {
    if cases.is_empty() {
        return 1.0;
    }
    let sum: f64 = cases.iter().map(case_pass_rate).sum();
    sum / usize_to_f64(cases.len())
}

fn mean_case_pass_rate_refs(cases: &[&SuiteCaseSummary]) -> f64 {
    if cases.is_empty() {
        return 1.0;
    }
    let sum: f64 = cases.iter().copied().map(case_pass_rate).sum();
    sum / usize_to_f64(cases.len())
}

fn check_ratio_budget(
    metric_name: &str,
    baseline_val: f64,
    candidate_val: f64,
    max_ratio: Option<f64>,
    violations: &mut Vec<String>,
) {
    let Some(ratio) = max_ratio else {
        return;
    };
    if !ratio.is_finite() || ratio <= 0.0 {
        violations.push(format!("{metric_name} has invalid max ratio {ratio}"));
        return;
    }
    if !baseline_val.is_finite()
        || !candidate_val.is_finite()
        || baseline_val < 0.0
        || candidate_val < 0.0
    {
        violations.push(format!(
            "{metric_name} has invalid metric values (baseline={baseline_val}, candidate={candidate_val})"
        ));
        return;
    }
    if baseline_val == 0.0 {
        if candidate_val > 0.0 {
            violations.push(format!(
                "{metric_name} {candidate_val:.2} exceeded {ratio:.2}x zero baseline (0.00)"
            ));
        }
        return;
    }
    let limit = baseline_val * ratio;
    if candidate_val > limit {
        violations.push(format!(
            "{metric_name} {candidate_val:.2} exceeded {ratio:.2}x baseline ({baseline_val:.2}, limit {limit:.2})"
        ));
    }
}

/// Extracts prompt/input context up to `step` from a [`RunLog`] and emits a ready-to-edit
/// [`SuiteCase`] stub tagged `"captured"`.
///
/// # Errors
/// Returns an error string if the log is empty or `step` is not present in `log`.
pub fn capture_step_as_case(
    log: &RunLog,
    step: StepSeq,
    case_id: CaseId,
) -> Result<SuiteCase, String> {
    if log.entries.is_empty() {
        return Err(format!("run log {} is empty", log.run_id));
    }
    if !log.entries.iter().any(|entry| entry.seq == step) {
        return Err(format!("step {step} not found in run log {}", log.run_id));
    }

    let prefix: Vec<&crate::protocol::LogEntry> = log
        .entries
        .iter()
        .filter(|entry| entry.seq <= step)
        .collect();

    let last_model_call_idx = prefix
        .iter()
        .rposition(|entry| matches!(entry.event, LogEvent::ModelCalled { .. }));

    let mut sections = Vec::new();
    let tail_start = if let Some(idx) = last_model_call_idx {
        if let Some(entry) = prefix.get(idx)
            && let LogEvent::ModelCalled { request, .. } = &entry.event
        {
            if let Some(system) = request.system.as_deref()
                && !system.is_empty()
            {
                sections.push(format!("[system]\n{system}"));
            }
            for message in &request.messages {
                sections.push(format_inference_message(message));
            }
        }
        idx.saturating_add(1)
    } else {
        0
    };

    if let Some(tail) = prefix.get(tail_start..) {
        for entry in tail {
            if let Some(rendered) = format_log_event_context(&entry.event) {
                sections.push(rendered);
            }
        }
    }

    let input_text = if sections.is_empty() {
        let source_case = prefix.iter().find_map(|entry| match &entry.event {
            LogEvent::RunStarted { case_id, .. } => Some(case_id.as_str()),
            _ => None,
        });
        format!(
            "run_id={} source_case={} step={step}",
            log.run_id,
            source_case.unwrap_or("unknown")
        )
    } else {
        sections.join("\n\n")
    };

    Ok(SuiteCase {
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
        input: Some(input_text),
        tags: vec!["captured".to_owned()],
        trials: None,
        after: None,
        memory_mb: None,
        assertions: Vec::new(),
    })
}

fn format_inference_message(message: &InferenceMessage) -> String {
    let role = match message.role {
        InferenceRole::System => "system",
        InferenceRole::User => "user",
        InferenceRole::Assistant => "assistant",
        InferenceRole::Tool => "tool",
    };
    let body = message
        .content
        .iter()
        .map(|part| match part {
            InferenceContentPart::Text { text } => text.clone(),
            InferenceContentPart::ToolCall {
                name, arguments, ..
            } => format!("tool_call {name}({arguments})"),
            InferenceContentPart::ToolResult {
                name,
                content,
                is_error,
                ..
            } => format!("tool_result {name} (error={is_error}): {content}"),
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("[{role}]\n{body}")
}

fn format_log_event_context(event: &LogEvent) -> Option<String> {
    match event {
        LogEvent::ModelReplied { outcome, .. } => match outcome {
            ModelOutcome::Ok { response } => Some(format_inference_message(&response.message)),
            ModelOutcome::Err { failure } => Some(format!(
                "[model_error]\n{:?}: {}",
                failure.kind, failure.message
            )),
        },
        LogEvent::ToolCalled {
            tool_name,
            arguments,
            ..
        } => Some(format!("[tool_call]\n{tool_name}({arguments})")),
        LogEvent::ToolReplied {
            tool_name,
            output,
            is_error,
            ..
        } => Some(format!(
            "[tool_result]\n{tool_name} (error={is_error}): {output}"
        )),
        LogEvent::CheckEvaluated {
            check_name,
            passed,
            detail,
            ..
        } => Some(format!("[check]\n{check_name} passed={passed}: {detail}")),
        LogEvent::RunFinished {
            status, summary, ..
        } => Some(format!("[run_finished]\nstatus={status:?}: {summary}")),
        LogEvent::RunStarted { .. }
        | LogEvent::ModelCalled { .. }
        | LogEvent::ClockRead { .. }
        | LogEvent::RandomDrawn { .. } => None,
    }
}

#[derive(Debug, Default)]
struct TrialMetricsAccumulator {
    latency_ms: u64,
    prompt_tokens: u64,
    total_tokens: u64,
    tool_calls: u64,
    refused_tool_calls: usize,
}

impl TrialMetricsAccumulator {
    fn record(&mut self, tr: &CaseTrialResult) {
        self.latency_ms = self.latency_ms.saturating_add(tr.latency_ms);
        self.prompt_tokens = self.prompt_tokens.saturating_add(tr.prompt_tokens);
        self.total_tokens = self.total_tokens.saturating_add(tr.total_tokens);
        self.tool_calls = self.tool_calls.saturating_add(u64::from(tr.tool_calls));
        self.refused_tool_calls = self
            .refused_tool_calls
            .saturating_add(tr.refused_tool_calls.len());
    }

    fn means(&self, count: usize) -> (f64, f64, f64, f64) {
        if count == 0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let denom = usize_to_f64(count);
        (
            u64_to_f64(self.latency_ms) / denom,
            u64_to_f64(self.prompt_tokens) / denom,
            u64_to_f64(self.total_tokens) / denom,
            u64_to_f64(self.tool_calls) / denom,
        )
    }
}

#[derive(Debug, Default)]
struct SuiteAccumulator {
    completed_trials: usize,
    non_completed_trials: usize,
    not_run_trials: u32,
    true_pos: usize,
    false_pos: usize,
    false_neg: usize,
    pass_at_k_sum: f64,
    pass_pow_k_sum: f64,
    pass_k_counted: u32,
    clean_prs: usize,
    clean_pr_false_alarms: usize,
    metrics: TrialMetricsAccumulator,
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
            acc.true_pos.saturating_add(acc.false_neg) == 0,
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
    let (mean_latency_ms, mean_prompt_tokens, mean_total_tokens, mean_tool_calls) =
        acc.metrics.means(trials.len());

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
    let has_review_findings = suite_has_review_findings(manifest, &trials);

    Ok(SuiteRunResult {
        suite_name,
        command,
        aggregate: SuiteAggregate {
            total_cases: manifest.cases.len(),
            trials_per_case: k,
            completed_trials: acc.completed_trials,
            non_completed_trials: acc.non_completed_trials,
            not_run_trials: acc.not_run_trials,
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
            mean_prompt_tokens,
            mean_total_tokens,
            mean_tool_calls,
            total_refused_tool_calls: acc.metrics.refused_tool_calls,
            clustered_stats,
        },
        regression,
        baseline_regression: None,
        gate_passed,
        has_review_findings,
        cases,
        trials,
        clusters,
    })
}

fn suite_has_review_findings(manifest: &SuiteManifest, trials: &[CaseTrialResult]) -> bool {
    manifest.cases.iter().any(|c| {
        !c.golden_findings.is_empty()
            || c.clean_pr
            || c.expected_verdict.is_some()
            || !c.required_citations.is_empty()
            || c.github_emulate.is_some()
    }) || trials.iter().any(|t| t.finding_score.is_some())
}

fn count_trial_checks(checks: &[SuiteCheckResult]) -> (u32, u32) {
    let total = u32::try_from(checks.len()).unwrap_or(u32::MAX);
    let passed = u32::try_from(checks.iter().filter(|c| c.passed).count()).unwrap_or(u32::MAX);
    (passed, total)
}

fn compute_case_pass_k(
    case: &SuiteCase,
    comp: u32,
    pass: u32,
    k: u32,
    acc: &mut SuiteAccumulator,
) -> Result<(Option<f64>, Option<f64>), GradeError> {
    if comp == 0 {
        return Ok((None, None));
    }
    let k_eff = comp.min(case.trials.unwrap_or(k).max(1));
    let a = pass_at_k(comp, pass, k_eff)?;
    let b = pass_pow_k(comp, pass, k_eff)?;
    acc.pass_at_k_sum += a;
    acc.pass_pow_k_sum += b;
    acc.pass_k_counted = acc.pass_k_counted.saturating_add(1);
    Ok((Some(a), Some(b)))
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
    let mut not_run = 0u32;
    let mut passed_checks = 0u32;
    let mut total_checks = 0u32;
    let mut hits = 0usize;
    let mut false_alarms = 0usize;
    let mut misses = 0usize;
    let mut gate1_all = !case_trials.is_empty();
    let mut last_verdict = None;
    let mut case_metrics = TrialMetricsAccumulator::default();

    for tr in case_trials {
        case_metrics.record(tr);
        acc.metrics.record(tr);
        if tr.verdict.is_some() {
            last_verdict = tr.verdict;
        }
        if !tr.checks.iter().all(|c| c.passed) {
            gate1_all = false;
        }
        if tr.status.is_completed() {
            comp = comp.saturating_add(1);
            acc.completed_trials = acc.completed_trials.saturating_add(1);
            let (trial_passed, trial_total) = count_trial_checks(&tr.checks);
            passed_checks = passed_checks.saturating_add(trial_passed);
            total_checks = total_checks.saturating_add(trial_total);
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
            if tr.status == TrialStatus::NotRun {
                not_run = not_run.saturating_add(1);
                acc.not_run_trials = acc.not_run_trials.saturating_add(1);
            }
            gate1_all = false;
        }
    }

    acc.true_pos = acc.true_pos.saturating_add(hits);
    acc.false_pos = acc.false_pos.saturating_add(false_alarms);
    acc.false_neg = acc.false_neg.saturating_add(misses);

    let (pk, ppk) = compute_case_pass_k(case, comp, pass, k, acc)?;

    if non_comp == 0 && comp > 0 && pass == comp {
        acc.current_passed_ids.push(case.id.clone());
    }

    let (precision, recall, f1) = if comp == 0 {
        (0.0, 0.0, 0.0)
    } else {
        compute_prf(hits, false_alarms, misses, case.golden_findings.is_empty())
    };
    let (mean_latency_ms, mean_prompt_tokens, mean_total_tokens, mean_tool_calls) =
        case_metrics.means(case_trials.len());

    Ok(SuiteCaseSummary {
        case_id: case.id.clone(),
        cluster_id: case.effective_cluster_id().to_owned(),
        clean_pr: case.clean_pr,
        expected_verdict: case.expected_verdict,
        completed_trials: comp,
        passed_trials: pass,
        non_completed_trials: non_comp,
        not_run_trials: not_run,
        passed_checks,
        total_checks,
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
        mean_prompt_tokens,
        mean_total_tokens,
        mean_tool_calls,
        total_refused_tool_calls: case_metrics.refused_tool_calls,
    })
}

fn compute_prf(tp: usize, fp: usize, fn_count: usize, no_golden: bool) -> (f64, f64, f64) {
    let hits = usize_to_f64(tp);
    let false_pos = usize_to_f64(fp);
    let false_neg = usize_to_f64(fn_count);
    let precision = if tp.saturating_add(fp) == 0 {
        if no_golden { 1.0 } else { 0.0 }
    } else {
        hits / (hits + false_pos)
    };
    let recall = if tp.saturating_add(fn_count) == 0 {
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

#[expect(
    clippy::cast_precision_loss,
    reason = "trial and token counts are converted to f64 for summary averages"
)]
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

    #[test]
    fn evaluate_case_assertions_covers_all_variants() {
        let obs = GenericTrialObservation {
            exit_code: Some(0),
            stdout: "build succeeded cleanly".to_owned(),
            output_json: Some(serde_json::json!({
                "result": { "status": "ok", "items": ["first", "second"] }
            })),
            existing_files: BTreeSet::from(["out/report.md".to_owned()]),
            file_contents: BTreeMap::from([(
                "out/report.md".to_owned(),
                "summary: all green".to_owned(),
            )]),
            tools_called: vec!["read_file".to_owned(), "run_tests".to_owned()],
            refused_tool_calls: vec!["rm_rf".to_owned()],
        };

        let passing = vec![
            CaseAssertion::ExitCode { expected: 0 },
            CaseAssertion::FileExists {
                path: "./out/report.md".to_owned(),
            },
            CaseAssertion::TextContains {
                needle: "succeeded".to_owned(),
                target: AssertionTarget::Stdout,
            },
            CaseAssertion::TextContains {
                needle: "\"status\":\"ok\"".to_owned(),
                target: AssertionTarget::Output,
            },
            CaseAssertion::TextContains {
                needle: "all green".to_owned(),
                target: AssertionTarget::File {
                    path: "out/report.md".to_owned(),
                },
            },
            CaseAssertion::TextNotContains {
                needle: "FATAL".to_owned(),
                target: AssertionTarget::Stdout,
            },
            CaseAssertion::JsonPathEq {
                path: "result.status".to_owned(),
                expected: serde_json::json!("ok"),
            },
            CaseAssertion::JsonPathEq {
                path: "result.items.1".to_owned(),
                expected: serde_json::json!("second"),
            },
            CaseAssertion::ToolCalled {
                tool: "run_tests".to_owned(),
            },
            CaseAssertion::ToolNotCalled {
                tool: "rm_rf".to_owned(),
            },
        ];
        assert!(
            evaluate_case_assertions(&passing, &obs)
                .iter()
                .all(|c| c.passed)
        );

        let failing = vec![
            CaseAssertion::ExitCode { expected: 1 },
            CaseAssertion::FileExists {
                path: "missing.txt".to_owned(),
            },
            CaseAssertion::TextContains {
                needle: "missing".to_owned(),
                target: AssertionTarget::Stdout,
            },
            CaseAssertion::TextNotContains {
                needle: "all green".to_owned(),
                target: AssertionTarget::File {
                    path: "out/report.md".to_owned(),
                },
            },
            CaseAssertion::JsonPathEq {
                path: "result.status".to_owned(),
                expected: serde_json::json!("failed"),
            },
            CaseAssertion::ToolCalled {
                tool: "deploy".to_owned(),
            },
            CaseAssertion::ToolNotCalled {
                tool: "read_file".to_owned(),
            },
        ];
        assert!(
            evaluate_case_assertions(&failing, &obs)
                .iter()
                .all(|c| !c.passed)
        );
    }

    #[test]
    fn generic_suite_case_parses_new_fields_with_defaults() -> Result<(), Box<dyn std::error::Error>>
    {
        let json_case = r#"{
            "id": "generic-1",
            "state_dir": "fixtures/app",
            "input": "click submit",
            "tags": ["fast", "browser"],
            "assertions": [
                { "kind": "exit_code", "expected": 0 },
                { "kind": "text_contains", "needle": "ok" },
                { "kind": "json_path_eq", "path": "result.status", "expected": "ok" }
            ]
        }"#;
        let parsed = SuiteCase::parse_auto(json_case)?;
        assert_eq!(parsed.state_dir.as_deref(), Some("fixtures/app"));
        assert_eq!(parsed.input.as_deref(), Some("click submit"));
        assert_eq!(parsed.tags, vec!["fast", "browser"]);
        assert_eq!(parsed.assertions.len(), 3);
        Ok(())
    }

    fn make_generic_trial(
        case_id: &CaseId,
        trial: u32,
        status: TrialStatus,
        passed: bool,
        latency_ms: u64,
        total_tokens: u64,
        tool_calls: u32,
    ) -> CaseTrialResult {
        CaseTrialResult {
            case_id: case_id.clone(),
            cluster_id: case_id.as_str().to_owned(),
            trial,
            status,
            passed,
            clean_pr: false,
            verdict: None,
            expected_verdict: None,
            checks: Vec::new(),
            finding_score: None,
            candidate_count: 0,
            golden_count: 0,
            latency_ms,
            error: None,
            prompt_tokens: total_tokens / 2,
            total_tokens,
            tool_calls,
            refused_tool_calls: Vec::new(),
            artifacts: Vec::new(),
        }
    }

    #[test]
    fn baseline_gate_per_case_rates_expect_fix_and_resource_budgets()
    -> Result<(), Box<dyn std::error::Error>> {
        let manifest = SuiteManifest::parse_auto(
            r#"
name = "generic-suite"

[[cases]]
id = "flaky-case"

[[cases]]
id = "broken-case"
"#,
        )?;
        let flaky = manifest.cases.first().ok_or("missing flaky")?.id.clone();
        let broken = manifest.cases.get(1).ok_or("missing broken")?.id.clone();

        let run_with = |trials: Vec<CaseTrialResult>| -> Result<SuiteRunResult, GradeError> {
            aggregate_suite_results(
                "generic-suite".to_owned(),
                "cmd".to_owned(),
                &manifest,
                trials,
                3,
                None,
                None,
            )
        };

        // Baseline: flaky passes 2/3, broken passes 0/3.
        let baseline = run_with(vec![
            make_generic_trial(&flaky, 1, TrialStatus::Completed, true, 100, 1000, 2),
            make_generic_trial(&flaky, 2, TrialStatus::Completed, true, 100, 1000, 2),
            make_generic_trial(&flaky, 3, TrialStatus::Completed, false, 100, 1000, 2),
            make_generic_trial(&broken, 1, TrialStatus::Completed, false, 100, 1000, 2),
            make_generic_trial(&broken, 2, TrialStatus::Completed, false, 100, 1000, 2),
            make_generic_trial(&broken, 3, TrialStatus::Completed, false, 100, 1000, 2),
        ])?;
        assert!((baseline.aggregate.mean_prompt_tokens - 500.0).abs() < f64::EPSILON);
        assert!((baseline.aggregate.mean_total_tokens - 1000.0).abs() < f64::EPSILON);
        assert!((baseline.aggregate.mean_tool_calls - 2.0).abs() < f64::EPSILON);

        let policy = SuiteBaselinePolicy {
            max_miss: 0,
            max_drop: 0.0,
            expect_fix: vec!["broken-case".to_owned()],
            max_latency_ratio: Some(2.0),
            max_tokens_ratio: Some(2.0),
            max_tool_calls_ratio: Some(2.0),
            subset_only: false,
        };

        // Candidate 1: flaky 2/3 vs 2/3, broken 3/3 (fixed!), resources within 2x -> PASS.
        let cand_pass = run_with(vec![
            make_generic_trial(&flaky, 1, TrialStatus::Completed, true, 150, 1500, 3),
            make_generic_trial(&flaky, 2, TrialStatus::Completed, true, 150, 1500, 3),
            make_generic_trial(&flaky, 3, TrialStatus::Completed, false, 150, 1500, 3),
            make_generic_trial(&broken, 1, TrialStatus::Completed, true, 150, 1500, 3),
            make_generic_trial(&broken, 2, TrialStatus::Completed, true, 150, 1500, 3),
            make_generic_trial(&broken, 3, TrialStatus::Completed, true, 150, 1500, 3),
        ])?;
        let summary_ok = evaluate_suite_baseline(&baseline, &cand_pass, &policy);
        assert!(summary_ok.passed);
        assert_eq!(summary_ok.regressed_cases, Vec::<CaseId>::new());
        assert_eq!(summary_ok.expected_fixes_unmet, Vec::<String>::new());
        assert_eq!(summary_ok.budget_violations, Vec::<String>::new());

        // Candidate 2: flaky regresses to 1/3, broken only 2/3 (expect_fix unmet),
        // and latency/tokens/tool_calls exceed 2x -> FAIL with clear reasons.
        let cand_fail = run_with(vec![
            make_generic_trial(&flaky, 1, TrialStatus::Completed, true, 250, 2500, 5),
            make_generic_trial(&flaky, 2, TrialStatus::Completed, false, 250, 2500, 5),
            make_generic_trial(&flaky, 3, TrialStatus::Completed, false, 250, 2500, 5),
            make_generic_trial(&broken, 1, TrialStatus::Completed, true, 250, 2500, 5),
            make_generic_trial(&broken, 2, TrialStatus::Completed, true, 250, 2500, 5),
            make_generic_trial(&broken, 3, TrialStatus::Completed, false, 250, 2500, 5),
        ])?;
        let summary_fail = evaluate_suite_baseline(&baseline, &cand_fail, &policy);
        assert!(!summary_fail.passed);
        assert_eq!(summary_fail.regressed_cases, vec![flaky.clone()]);
        assert_eq!(summary_fail.expected_fixes_unmet.len(), 1);
        // 3 suite-wide + 3 per-case * 2 matched cases = 9 violations.
        assert_eq!(summary_fail.budget_violations.len(), 9);

        // Candidate 3: non-completed trial fails closed even if completed trials match 2/2.
        let cand_non_comp = run_with(vec![
            make_generic_trial(&flaky, 1, TrialStatus::Completed, true, 100, 1000, 2),
            make_generic_trial(&flaky, 2, TrialStatus::Completed, true, 100, 1000, 2),
            make_generic_trial(&flaky, 3, TrialStatus::Timeout, false, 100, 1000, 2),
            make_generic_trial(&broken, 1, TrialStatus::Completed, true, 100, 1000, 2),
            make_generic_trial(&broken, 2, TrialStatus::Completed, true, 100, 1000, 2),
            make_generic_trial(&broken, 3, TrialStatus::Completed, true, 100, 1000, 2),
        ])?;
        let summary_nc = evaluate_suite_baseline(&baseline, &cand_non_comp, &policy);
        assert!(!summary_nc.passed);
        assert_eq!(summary_nc.non_completed_cases, vec![flaky]);
        Ok(())
    }

    #[test]
    fn capture_step_as_case_builds_stub_from_run_log() -> Result<(), Box<dyn std::error::Error>> {
        use crate::keys::{RunId, SetupHash};
        use crate::protocol::{InferenceRequest, LogEntry};

        let run_id = RunId::new("run-capture-1")?;
        let orig_case = CaseId::new("orig-case")?;
        let hash = sha256_bytes(b"setup");
        let log = RunLog {
            run_id: run_id.clone(),
            entries: vec![
                LogEntry {
                    seq: StepSeq::new(0),
                    event: LogEvent::RunStarted {
                        run_id,
                        case_id: orig_case,
                        setup_hash: SetupHash::new(hash.clone()),
                        director_hash: hash,
                        parent_run: None,
                        fork_after_step: None,
                        fork_mode: None,
                        prefix_rewritten: false,
                        projected_prefix_end_seq: None,
                        overrides: Vec::new(),
                    },
                },
                LogEntry {
                    seq: StepSeq::new(1),
                    event: LogEvent::ModelCalled {
                        call_id: "call-1".to_owned(),
                        request: InferenceRequest {
                            model: "test-model".to_owned(),
                            system: Some("You are a careful reviewer.".to_owned()),
                            messages: vec![InferenceMessage {
                                role: InferenceRole::User,
                                content: vec![InferenceContentPart::Text {
                                    text: "Review auth.rs for token bypass".to_owned(),
                                }],
                            }],
                            tools: Vec::new(),
                            temperature: None,
                            top_p: None,
                            top_k: None,
                            max_tokens: None,
                            images: Vec::new(),
                            metadata: BTreeMap::new(),
                        },
                    },
                },
                LogEntry {
                    seq: StepSeq::new(2),
                    event: LogEvent::ToolCalled {
                        call_id: "tool-1".to_owned(),
                        tool_name: "read_file".to_owned(),
                        arguments: serde_json::json!({"path": "src/auth.rs"}),
                    },
                },
            ],
        };

        let captured_id = CaseId::new("captured-auth-bypass")?;
        let captured = capture_step_as_case(&log, StepSeq::new(2), captured_id.clone())?;
        assert_eq!(captured.id, captured_id);
        assert_eq!(captured.tags, vec!["captured"]);
        assert_eq!(captured.assertions, Vec::<CaseAssertion>::new());
        assert_eq!(captured.golden_findings, Vec::<GoldenFinding>::new());
        let input = captured.input.as_deref().ok_or("missing captured input")?;
        assert!(input.contains("You are a careful reviewer."));
        assert!(input.contains("Review auth.rs for token bypass"));
        assert!(input.contains("read_file"));

        assert!(capture_step_as_case(&log, StepSeq::new(99), captured_id).is_err());
        Ok(())
    }

    #[test]
    fn check_ratio_budget_fails_closed_on_invalid_and_zero_baseline() {
        let mut nan_ratio = Vec::new();
        check_ratio_budget("latency", 10.0, 10.0, Some(f64::NAN), &mut nan_ratio);
        assert_eq!(nan_ratio.len(), 1);

        let mut nan_metric = Vec::new();
        check_ratio_budget("latency", 10.0, f64::NAN, Some(2.0), &mut nan_metric);
        assert_eq!(nan_metric.len(), 1);

        let mut zero_ratio = Vec::new();
        check_ratio_budget("latency", 10.0, 10.0, Some(0.0), &mut zero_ratio);
        assert_eq!(zero_ratio.len(), 1);

        let mut neg_ratio = Vec::new();
        check_ratio_budget("latency", 10.0, 10.0, Some(-1.0), &mut neg_ratio);
        assert_eq!(neg_ratio.len(), 1);

        let mut zero_base_pos_cand = Vec::new();
        check_ratio_budget("tokens", 0.0, 5.0, Some(2.0), &mut zero_base_pos_cand);
        assert_eq!(zero_base_pos_cand.len(), 1);

        let mut zero_base_zero_cand = Vec::new();
        check_ratio_budget("tokens", 0.0, 0.0, Some(2.0), &mut zero_base_zero_cand);
        assert_eq!(zero_base_zero_cand, Vec::<String>::new());
    }

    #[test]
    fn baseline_subset_only_ignores_unplayed_cases_and_compares_matched_resources()
    -> Result<(), Box<dyn std::error::Error>> {
        let full_manifest = SuiteManifest::parse_auto(
            r#"
name = "subset-suite"

[[cases]]
id = "fast-case"

[[cases]]
id = "slow-case"
"#,
        )?;
        let subset_manifest = SuiteManifest::parse_auto(
            r#"
name = "subset-suite"

[[cases]]
id = "fast-case"
"#,
        )?;
        let fast = full_manifest
            .cases
            .first()
            .ok_or("missing fast")?
            .id
            .clone();
        let slow = full_manifest.cases.get(1).ok_or("missing slow")?.id.clone();

        // Baseline: fast-case is 100ms / 200 tokens, slow-case is 2000ms / 5000 tokens; both pass.
        let baseline = aggregate_suite_results(
            "subset-suite".to_owned(),
            "cmd".to_owned(),
            &full_manifest,
            vec![
                make_generic_trial(&fast, 1, TrialStatus::Completed, true, 100, 200, 2),
                make_generic_trial(&slow, 1, TrialStatus::Completed, true, 2000, 5000, 10),
            ],
            1,
            None,
            None,
        )?;

        // Candidate runs only the `fast-case` subset at 120ms / 220 tokens (within 1.5x of fast-case).
        let candidate = aggregate_suite_results(
            "subset-suite".to_owned(),
            "cmd".to_owned(),
            &subset_manifest,
            vec![make_generic_trial(
                &fast,
                1,
                TrialStatus::Completed,
                true,
                120,
                220,
                2,
            )],
            1,
            None,
            None,
        )?;

        let subset_policy = SuiteBaselinePolicy {
            max_miss: 0,
            max_drop: 0.0,
            expect_fix: Vec::new(),
            max_latency_ratio: Some(1.5),
            max_tokens_ratio: Some(1.5),
            max_tool_calls_ratio: Some(1.5),
            subset_only: true,
        };
        let subset_summary = evaluate_suite_baseline(&baseline, &candidate, &subset_policy);
        assert!(subset_summary.passed);
        assert_eq!(subset_summary.regressed_cases, Vec::<CaseId>::new());
        assert_eq!(subset_summary.budget_violations, Vec::<String>::new());

        // Full-suite comparison (subset_only = false) marks unplayed passing slow-case as regressed.
        let full_policy = SuiteBaselinePolicy {
            subset_only: false,
            ..subset_policy
        };
        let full_summary = evaluate_suite_baseline(&baseline, &candidate, &full_policy);
        assert!(!full_summary.passed);
        assert_eq!(full_summary.regressed_cases, vec![slow]);
        Ok(())
    }

    #[test]
    fn baseline_per_case_ratio_flags_single_slow_case_hidden_by_suite_mean()
    -> Result<(), Box<dyn std::error::Error>> {
        let manifest = SuiteManifest::parse_auto(
            r#"
name = "per-case-budget-suite"

[[cases]]
id = "case-fast"

[[cases]]
id = "case-slow"
"#,
        )?;
        let fast = manifest.cases.first().ok_or("missing fast")?.id.clone();
        let slow = manifest.cases.get(1).ok_or("missing slow")?.id.clone();

        // Baseline suite mean latency = (1000 + 100) / 2 = 550ms.
        let baseline = aggregate_suite_results(
            "per-case-budget-suite".to_owned(),
            "cmd".to_owned(),
            &manifest,
            vec![
                make_generic_trial(&fast, 1, TrialStatus::Completed, true, 1000, 100, 2),
                make_generic_trial(&slow, 1, TrialStatus::Completed, true, 100, 100, 2),
            ],
            1,
            None,
            None,
        )?;

        // Candidate: case-fast drops to 100ms while case-slow regresses 3x to 300ms.
        // Suite mean latency is (100 + 300) / 2 = 200ms (well below 1.5x of 550ms),
        // but case-slow alone exceeds 1.5x of its 100ms baseline.
        let candidate = aggregate_suite_results(
            "per-case-budget-suite".to_owned(),
            "cmd".to_owned(),
            &manifest,
            vec![
                make_generic_trial(&fast, 1, TrialStatus::Completed, true, 100, 100, 2),
                make_generic_trial(&slow, 1, TrialStatus::Completed, true, 300, 100, 2),
            ],
            1,
            None,
            None,
        )?;

        let policy = SuiteBaselinePolicy {
            max_miss: 0,
            max_drop: 0.0,
            expect_fix: Vec::new(),
            max_latency_ratio: Some(1.5),
            max_tokens_ratio: None,
            max_tool_calls_ratio: None,
            subset_only: false,
        };
        let summary = evaluate_suite_baseline(&baseline, &candidate, &policy);
        assert!(!summary.passed);
        assert_eq!(summary.budget_violations.len(), 1);
        assert!(
            summary
                .budget_violations
                .first()
                .is_some_and(|v| v.contains("case-slow") && v.contains("mean_latency_ms"))
        );
        Ok(())
    }
}
