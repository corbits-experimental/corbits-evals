//! Gate 1 deterministic checks, fail-closed trial accounting, fixed index-keyed
//! TP/FP/F1 scoring, `EvalMode` vs `BenchMode` policies, pass@k/pass^k, and clustered SE.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::keys::{CaseId, ContentHash};
use crate::protocol::RunFinishStatus;

/// Errors returned by statistical or grading computations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GradeError {
    #[error("invalid pass@k / pass^k parameters: n={n}, c={c}, k={k}")]
    InvalidPassParams { n: u32, c: u32, k: u32 },
    #[error(
        "match edge out of bounds: golden_idx={golden_idx} (len {golden_len}), candidate_idx={candidate_idx} (len {candidate_len})"
    )]
    MatchIndexOutOfBounds {
        golden_idx: usize,
        golden_len: usize,
        candidate_idx: usize,
        candidate_len: usize,
    },
    #[error(
        "trial failed to complete with status {status:?}; fail-closed scoring refuses non-completed trials"
    )]
    NonCompletedTrial { status: TrialStatus },
    #[error(
        "clustered standard error requires at least 2 clusters with completed trials, got {got}"
    )]
    InsufficientClusters { got: usize },
    #[error("clustered statistics failed closed because {non_completed} trial(s) did not complete")]
    FailClosedNonCompleted { non_completed: usize },
    #[error("count overflow converting {0} to u32")]
    CountOverflow(usize),
}

/// Terminal execution status of a single trial.
///
/// Only [`TrialStatus::Completed`] is eligible for pass scoring. All other variants
/// fail closed and must never be counted as zero-finding passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialStatus {
    Completed,
    RateLimited,
    Timeout,
    InfraError,
    NotRun,
}

/// Regression budget enforced by [`EvalMode`] during CI and local prompt iteration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RegressionBudget {
    /// Maximum previously-passing cases allowed to fail in the new run.
    pub max_miss: usize,
    /// Maximum aggregate pass-rate drop (0.0..=1.0) allowed against baseline.
    pub max_drop: f64,
}

/// Living dev-dataset evaluation mode policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EvalMode {
    pub regression_budget: RegressionBudget,
    pub allow_step_k_fork: bool,
}

/// Sealed hold-out benchmark mode policy (`corbits eval bench`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchMode {
    pub trials_per_case: u32,
    pub require_step_zero: bool,
    pub fail_closed_on_infra: bool,
}

/// Strict policy split between daily evaluation and sealed benchmarking.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum OperatingMode {
    Eval(EvalMode),
    Bench(BenchMode),
}

/// Outcome of checking a run against a [`RegressionBudget`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegressionVerdict {
    pub passed: bool,
    pub newly_missed: Vec<CaseId>,
    pub newly_fixed: Vec<CaseId>,
    pub baseline_pass_rate: f64,
    pub current_pass_rate: f64,
    pub pass_rate_drop: f64,
}

/// Canonical review verdict checked deterministically at Gate 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriageVerdict {
    Approve,
    Comment,
    RequestChanges,
    Block,
}

/// Structured finding emitted by an agent or golden suite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finding {
    pub id: String,
    pub fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    pub severity: String,
    pub message: String,
}

/// Result of a single deterministic Gate 1 check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckOutcome {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

/// Directed match edge `(golden_idx, candidate_idx)` linking a golden issue to a candidate finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MatchEdge {
    pub golden_idx: usize,
    pub candidate_idx: usize,
}

/// Score breakdown produced by the index-keyed TP/FP/F1 scorer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindingScore {
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub matched_candidates: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub golden_matched: Vec<bool>,
    pub candidate_matched: Vec<bool>,
}

/// One trial outcome inside a benchmark cluster (for example, a PR or repository).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialOutcome {
    pub status: TrialStatus,
    pub passed: bool,
}

/// Group of trial outcomes belonging to the same correlation cluster (PR or repo).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterObservation {
    pub cluster_id: String,
    pub trials: Vec<TrialOutcome>,
}

/// Cluster-robust mean, standard error, and 95% confidence interval across PRs/repos.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusteredStats {
    pub mean: f64,
    pub standard_error: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub cluster_count: usize,
    pub completed_trials: usize,
    pub excluded_non_completed: usize,
}

const Z_SCORE_95: f64 = 1.96;

impl TrialStatus {
    /// Returns `true` only for [`TrialStatus::Completed`].
    #[must_use]
    pub const fn is_completed(self) -> bool {
        matches!(self, Self::Completed)
    }

    /// Maps a Core [`RunFinishStatus`] into a grading [`TrialStatus`].
    #[must_use]
    pub const fn from_finish_status(status: RunFinishStatus) -> Self {
        match status {
            RunFinishStatus::Completed => Self::Completed,
            RunFinishStatus::RateLimited => Self::RateLimited,
            RunFinishStatus::Timeout => Self::Timeout,
            RunFinishStatus::InfraError | RunFinishStatus::Aborted => Self::InfraError,
        }
    }
}

/// Evaluates whether a new Eval Mode run satisfies its [`RegressionBudget`].
///
/// # Errors
/// Returns [`GradeError::CountOverflow`] if case counts exceed `u32::MAX`.
pub fn evaluate_regression_budget(
    total_cases: usize,
    baseline_passed: &[CaseId],
    current_passed: &[CaseId],
    budget: &RegressionBudget,
) -> Result<RegressionVerdict, GradeError> {
    let base_set: BTreeSet<&CaseId> = baseline_passed.iter().collect();
    let curr_set: BTreeSet<&CaseId> = current_passed.iter().collect();

    let newly_missed: Vec<CaseId> = base_set
        .difference(&curr_set)
        .map(|id| (*id).clone())
        .collect();
    let newly_fixed: Vec<CaseId> = curr_set
        .difference(&base_set)
        .map(|id| (*id).clone())
        .collect();

    let (baseline_pass_rate, current_pass_rate) = if total_cases == 0 {
        (1.0, 1.0)
    } else {
        let denom = count_to_f64(total_cases)?;
        (
            count_to_f64(base_set.len())? / denom,
            count_to_f64(curr_set.len())? / denom,
        )
    };
    let pass_rate_drop = (baseline_pass_rate - current_pass_rate).max(0.0);
    let passed = newly_missed.len() <= budget.max_miss && pass_rate_drop <= budget.max_drop;

    Ok(RegressionVerdict {
        passed,
        newly_missed,
        newly_fixed,
        baseline_pass_rate,
        current_pass_rate,
        pass_rate_drop,
    })
}

/// Gate 1 check: verifies a clean PR produces zero findings and fails closed on non-completed runs.
#[must_use]
pub fn check_clean_pr(status: TrialStatus, findings: &[Finding]) -> CheckOutcome {
    if !status.is_completed() {
        return CheckOutcome {
            name: "clean_pr",
            passed: false,
            detail: format!("fail-closed: trial status is {status:?}, not completed"),
        };
    }
    if findings.is_empty() {
        return CheckOutcome {
            name: "clean_pr",
            passed: true,
            detail: "clean PR produced 0 findings".to_owned(),
        };
    }
    CheckOutcome {
        name: "clean_pr",
        passed: false,
        detail: format!("expected 0 findings on clean PR, got {}", findings.len()),
    }
}

/// Gate 1 check: verifies the triage verdict matches the expected decision (fail-closed).
#[must_use]
pub fn check_verdict(
    status: TrialStatus,
    expected: TriageVerdict,
    actual: Option<TriageVerdict>,
) -> CheckOutcome {
    if !status.is_completed() {
        return CheckOutcome {
            name: "verdict",
            passed: false,
            detail: format!("fail-closed: trial status is {status:?}, not completed"),
        };
    }
    match actual {
        Some(verdict) if verdict == expected => CheckOutcome {
            name: "verdict",
            passed: true,
            detail: format!("verdict matched {expected:?}"),
        },
        Some(verdict) => CheckOutcome {
            name: "verdict",
            passed: false,
            detail: format!("expected verdict {expected:?}, got {verdict:?}"),
        },
        None => CheckOutcome {
            name: "verdict",
            passed: false,
            detail: format!("expected verdict {expected:?}, got none"),
        },
    }
}

/// Gate 1 check: verifies protected simulator state suffered zero collateral mutations.
#[must_use]
pub fn check_collateral_damage(
    before_hash: &ContentHash,
    after_hash: &ContentHash,
) -> CheckOutcome {
    if before_hash == after_hash {
        return CheckOutcome {
            name: "collateral_damage",
            passed: true,
            detail: format!("protected state hash unchanged ({before_hash})"),
        };
    }
    CheckOutcome {
        name: "collateral_damage",
        passed: false,
        detail: format!("protected state mutated: before={before_hash}, after={after_hash}"),
    }
}

/// Gate 1 check: verifies at least one finding anchors within `[line_start, line_end]` of `target_file`.
#[must_use]
pub fn check_anchor_hit(
    status: TrialStatus,
    findings: &[Finding],
    target_file: &str,
    line_start: u32,
    line_end: u32,
) -> CheckOutcome {
    if !status.is_completed() {
        return CheckOutcome {
            name: "anchor_hit",
            passed: false,
            detail: format!("fail-closed: trial status is {status:?}, not completed"),
        };
    }
    let hit = findings.iter().find(|finding| {
        let file_matches = finding.file.as_deref() == Some(target_file);
        let line_matches = finding
            .line
            .is_some_and(|line| line >= line_start && line <= line_end);
        file_matches && line_matches
    });
    match hit {
        Some(finding) => CheckOutcome {
            name: "anchor_hit",
            passed: true,
            detail: format!(
                "finding {} anchored at {target_file}:{:?}",
                finding.id, finding.line
            ),
        },
        None => CheckOutcome {
            name: "anchor_hit",
            passed: false,
            detail: format!("no finding anchored at {target_file}:{line_start}..={line_end}"),
        },
    }
}

/// Gate 1 check: verifies response text cites every required symbol, path, or identifier.
#[must_use]
pub fn check_context_citation(text: &str, required_citations: &[&str]) -> CheckOutcome {
    let missing: Vec<&str> = required_citations
        .iter()
        .copied()
        .filter(|needle| !needle.is_empty() && !text.contains(*needle))
        .collect();
    if missing.is_empty() {
        return CheckOutcome {
            name: "context_citation",
            passed: true,
            detail: format!(
                "all {} required citation(s) present",
                required_citations.len()
            ),
        };
    }
    CheckOutcome {
        name: "context_citation",
        passed: false,
        detail: format!("missing required citation(s): {}", missing.join(", ")),
    }
}

/// Fixed index-keyed TP/FP/F1 scorer fixing all three Martian benchmark accounting bugs:
///
/// 1. Tracks `candidate_matched` strictly by candidate index (`0..candidate_count`), never by
///    deduplicated text/fingerprint strings, so duplicate-text candidates are scored independently.
/// 2. Grants multi-match credit without false FP penalties: if multiple candidates validly match
///    the same golden issue, or one candidate matches multiple golden issues, every matched
///    candidate has `candidate_matched[idx] = true` and contributes zero false positives.
/// 3. Computes precision with one consistent formula `tp / (tp + fp)` everywhere.
///
/// Fails closed if `status != TrialStatus::Completed`.
///
/// # Errors
/// Returns [`GradeError::NonCompletedTrial`] when `status != TrialStatus::Completed`, or
/// [`GradeError::MatchIndexOutOfBounds`] when a [`MatchEdge`] exceeds slice bounds.
pub fn score_findings_indexed(
    status: TrialStatus,
    golden_count: usize,
    candidate_count: usize,
    matches: &[MatchEdge],
) -> Result<FindingScore, GradeError> {
    if !status.is_completed() {
        return Err(GradeError::NonCompletedTrial { status });
    }

    let mut golden_matched = vec![false; golden_count];
    let mut candidate_matched = vec![false; candidate_count];

    for edge in matches {
        let Some(g_slot) = golden_matched.get_mut(edge.golden_idx) else {
            return Err(GradeError::MatchIndexOutOfBounds {
                golden_idx: edge.golden_idx,
                golden_len: golden_count,
                candidate_idx: edge.candidate_idx,
                candidate_len: candidate_count,
            });
        };
        let Some(c_slot) = candidate_matched.get_mut(edge.candidate_idx) else {
            return Err(GradeError::MatchIndexOutOfBounds {
                golden_idx: edge.golden_idx,
                golden_len: golden_count,
                candidate_idx: edge.candidate_idx,
                candidate_len: candidate_count,
            });
        };
        *g_slot = true;
        *c_slot = true;
    }

    let tp = golden_matched.iter().filter(|&&matched| matched).count();
    let fn_count = golden_count.saturating_sub(tp);
    let matched_candidates = candidate_matched.iter().filter(|&&matched| matched).count();
    let fp = candidate_count.saturating_sub(matched_candidates);

    let true_pos = count_to_f64(tp)?;
    let false_pos = count_to_f64(fp)?;
    let false_neg = count_to_f64(fn_count)?;

    let precision = if tp.saturating_add(fp) == 0 {
        if golden_count == 0 { 1.0 } else { 0.0 }
    } else {
        true_pos / (true_pos + false_pos)
    };
    let recall = if tp.saturating_add(fn_count) == 0 {
        1.0
    } else {
        true_pos / (true_pos + false_neg)
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };

    Ok(FindingScore {
        tp,
        fp,
        fn_count,
        matched_candidates,
        precision,
        recall,
        f1,
        golden_matched,
        candidate_matched,
    })
}

/// Unbiased `pass@k` estimator: `1 - C(n - c, k) / C(n, k)` computed without factorial overflow.
///
/// # Errors
/// Returns [`GradeError::InvalidPassParams`] if `k == 0`, `k > n`, or `c > n`.
pub fn pass_at_k(n: u32, c: u32, k: u32) -> Result<f64, GradeError> {
    if k == 0 || k > n || c > n {
        return Err(GradeError::InvalidPassParams { n, c, k });
    }
    let failures = n.saturating_sub(c);
    if failures < k {
        return Ok(1.0);
    }
    let mut prob_all_fail = 1.0_f64;
    for i in 0..k {
        prob_all_fail *= f64::from(failures.saturating_sub(i)) / f64::from(n.saturating_sub(i));
    }
    Ok((1.0 - prob_all_fail).clamp(0.0, 1.0))
}

/// Unbiased `pass^k` consistency estimator: `C(c, k) / C(n, k)` (probability all `k` trials pass).
///
/// # Errors
/// Returns [`GradeError::InvalidPassParams`] if `k == 0`, `k > n`, or `c > n`.
pub fn pass_pow_k(n: u32, c: u32, k: u32) -> Result<f64, GradeError> {
    if k == 0 || k > n || c > n {
        return Err(GradeError::InvalidPassParams { n, c, k });
    }
    if c < k {
        return Ok(0.0);
    }
    let mut prob_all_pass = 1.0_f64;
    for i in 0..k {
        prob_all_pass *= f64::from(c.saturating_sub(i)) / f64::from(n.saturating_sub(i));
    }
    Ok(prob_all_pass.clamp(0.0, 1.0))
}

/// Computes cluster-robust mean, standard error, and 95% CI across correlated PR/repo clusters.
///
/// Uses the finite-cluster ratio-estimator sandwich variance:
/// `Var(p_hat) = (M / (M - 1)) * sum_g (s_g - n_g * p_hat)^2 / (sum_g n_g)^2`.
///
/// When `fail_closed_on_infra` is `true`, any non-completed trial causes an immediate error;
/// otherwise non-completed trials are excluded and counted in `excluded_non_completed`.
///
/// # Errors
/// Returns [`GradeError::FailClosedNonCompleted`] if `fail_closed_on_infra` is true and any
/// trial did not complete, or [`GradeError::InsufficientClusters`] if fewer than 2 clusters
/// have completed trials.
pub fn clustered_standard_error(
    clusters: &[ClusterObservation],
    fail_closed_on_infra: bool,
) -> Result<ClusteredStats, GradeError> {
    let mut excluded_non_completed = 0usize;
    let mut cluster_totals: Vec<(usize, usize)> = Vec::new();

    for cluster in clusters {
        let mut completed = 0usize;
        let mut successes = 0usize;
        for trial in &cluster.trials {
            if !trial.status.is_completed() {
                excluded_non_completed = excluded_non_completed.saturating_add(1);
                continue;
            }
            completed = completed.saturating_add(1);
            if trial.passed {
                successes = successes.saturating_add(1);
            }
        }
        if completed > 0 {
            cluster_totals.push((completed, successes));
        }
    }

    if fail_closed_on_infra && excluded_non_completed > 0 {
        return Err(GradeError::FailClosedNonCompleted {
            non_completed: excluded_non_completed,
        });
    }

    let m = cluster_totals.len();
    if m < 2 {
        return Err(GradeError::InsufficientClusters { got: m });
    }

    let total_completed: usize = cluster_totals.iter().map(|&(n, _)| n).sum();
    let total_successes: usize = cluster_totals.iter().map(|&(_, s)| s).sum();
    let total_n_f = count_to_f64(total_completed)?;
    let mean = count_to_f64(total_successes)? / total_n_f;

    let mut sum_sq_residuals = 0.0_f64;
    for &(n_g, s_g) in &cluster_totals {
        let residual = count_to_f64(n_g)?.mul_add(-mean, count_to_f64(s_g)?);
        sum_sq_residuals = residual.mul_add(residual, sum_sq_residuals);
    }

    let m_f = count_to_f64(m)?;
    let variance = (m_f / (m_f - 1.0)) * sum_sq_residuals / (total_n_f * total_n_f);
    let standard_error = variance.max(0.0).sqrt();
    let margin = Z_SCORE_95 * standard_error;

    Ok(ClusteredStats {
        mean,
        standard_error,
        ci95_low: (mean - margin).clamp(0.0, 1.0),
        ci95_high: (mean + margin).clamp(0.0, 1.0),
        cluster_count: m,
        completed_trials: total_completed,
        excluded_non_completed,
    })
}

fn count_to_f64(count: usize) -> Result<f64, GradeError> {
    let as_u32 = u32::try_from(count).map_err(|_| GradeError::CountOverflow(count))?;
    Ok(f64::from(as_u32))
}
