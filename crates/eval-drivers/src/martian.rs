//! Loaders and index-keyed scorers for real Triage JSON reports and
//! Martian GPT-5.2 evaluation files.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use eval_core::grade::{
    ClusterObservation, ClusteredStats, Finding, FindingScore, GradeError, MatchEdge,
    TriageVerdict, TrialOutcome, TrialStatus, clustered_standard_error, score_findings_indexed,
};
use eval_core::keys::sha256_bytes;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::store::read_file_bounded;

/// Errors raised while loading or scoring Triage and Martian JSON files.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MartianError {
    #[error("failed to read {path}: {detail}")]
    Read { path: String, detail: String },
    #[error("failed to parse JSON {path}: {detail}")]
    Parse { path: String, detail: String },
    #[error("tool '{0}' not found in Martian evaluations file")]
    ToolNotFound(String),
    #[error("scoring error: {0}")]
    Grade(#[from] GradeError),
}

/// Single finding inside a Triage review JSON report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriageReportFinding {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub start_line: Option<u32>,
    #[serde(default)]
    pub end_line: Option<u32>,
    #[serde(default)]
    pub severity: String,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub plugin: Option<String>,
    #[serde(default)]
    pub rule: Option<String>,
    #[serde(default)]
    pub confidence_bps: Option<u32>,
}

/// Optional metrics block emitted by Triage reports (`metrics` JSON object).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TriageMetricsPayload {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub executed_commands: u32,
}

/// Parsed Triage review JSON report.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TriageReport {
    pub blocking: bool,
    pub outcome: Option<String>,
    pub summary: Option<String>,
    pub verification_status: Option<String>,
    pub failed_analyzers: Vec<serde_json::Value>,
    pub findings: Vec<TriageReportFinding>,
    pub metrics: Option<TriageMetricsPayload>,
    #[serde(default)]
    pub latency_ms: Option<u64>,
    pub prompt_tokens: u64,
    pub total_tokens: u64,
    pub tool_calls: u32,
    pub refused_tool_calls: Vec<String>,
    pub artifacts: Vec<String>,
}

/// Matched golden-candidate pair recorded by the Martian GPT-5.2 judge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MartianTruePositive {
    pub golden_comment: String,
    #[serde(default)]
    pub severity: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    pub matched_candidate: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub reasoning: Option<String>,
}

/// Unmatched candidate finding recorded as a false positive by Martian.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MartianFalsePositive {
    pub candidate: String,
}

/// Unmatched golden issue recorded as a false negative by Martian.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MartianFalseNegative {
    pub golden_comment: String,
    #[serde(default)]
    pub severity: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
}

/// Single PR evaluation record for one tool in Martian `evaluations.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MartianPrToolEval {
    #[serde(default)]
    pub skipped: bool,
    #[serde(default)]
    pub true_positives: Vec<MartianTruePositive>,
    #[serde(default)]
    pub false_positives: Vec<MartianFalsePositive>,
    #[serde(default)]
    pub false_negatives: Vec<MartianFalseNegative>,
    #[serde(default)]
    pub errors: Vec<serde_json::Value>,
    #[serde(default)]
    pub total_candidates: usize,
    #[serde(default)]
    pub total_golden: usize,
    #[serde(default)]
    pub tp: usize,
    #[serde(default)]
    pub fp: usize,
    #[serde(default)]
    pub fn_count: usize,
    #[serde(default)]
    pub errors_count: usize,
    #[serde(default)]
    pub precision: f64,
    #[serde(default)]
    pub recall: f64,
    #[serde(default)]
    pub tool: String,
    #[serde(default)]
    pub repo_name: String,
    #[serde(default)]
    pub pr_url: String,
}

/// Accounting discrepancy detected between Martian's raw numbers and fixed index-keyed scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MartianAccountingDiscrepancy {
    pub pr_url: String,
    pub repo_name: String,
    pub kinds: Vec<String>,
    pub reported_tp: usize,
    pub reported_fp: usize,
    pub reported_total_candidates: usize,
    pub reported_precision: f64,
    pub indexed_tp: usize,
    pub indexed_fp: usize,
    pub indexed_precision: f64,
}

/// Aggregate index-keyed score report for one tool across a Martian evaluation file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MartianToolScoreReport {
    pub tool: String,
    pub total_prs: usize,
    pub completed_prs: usize,
    pub non_completed_prs: usize,
    pub total_golden: usize,
    pub total_candidates: usize,
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub matched_candidates: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub reported_tp: usize,
    pub reported_fp: usize,
    pub reported_precision: f64,
    pub reported_recall: f64,
    pub reported_f1: f64,
    pub clean_prs: usize,
    pub clean_pr_false_alarms: usize,
    pub clean_pr_false_alarm_rate: f64,
    pub discrepancies: Vec<MartianAccountingDiscrepancy>,
    pub repo_clustered_recall_pass: Option<ClusteredStats>,
}

/// Top-level map loaded from Martian `evaluations.json` (`pr_url -> tool_name -> eval`).
pub type MartianEvaluationsMap = BTreeMap<String, BTreeMap<String, MartianPrToolEval>>;

/// Top-level map loaded from Martian `candidates.json` (`pr_url -> tool_name -> candidate texts`).
pub type MartianCandidatesMap = BTreeMap<String, BTreeMap<String, Vec<String>>>;

/// Top-level map loaded from Martian `dedup_groups.json` (`pr_url -> tool_name -> index clusters`).
pub type MartianDedupGroupsMap = BTreeMap<String, BTreeMap<String, Vec<Vec<usize>>>>;

/// Loaded Martian evaluation bundle including optional sibling `candidates.json` and `dedup_groups.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct MartianDataset {
    pub evaluations: MartianEvaluationsMap,
    pub candidates: Option<MartianCandidatesMap>,
    pub dedup_groups: Option<MartianDedupGroupsMap>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawCandidateEntry {
    Text(String),
    Object { text: String },
}

#[derive(Debug, Default)]
struct MartianToolAccumulator {
    total_prs: usize,
    completed_prs: usize,
    non_completed_prs: usize,
    total_golden: usize,
    total_candidates: usize,
    indexed_true_pos: usize,
    indexed_false_pos: usize,
    indexed_false_neg: usize,
    matched_candidates: usize,
    raw_true_pos: usize,
    raw_false_pos: usize,
    raw_false_neg: usize,
    clean_prs: usize,
    clean_pr_false_alarms: usize,
    discrepancies: Vec<MartianAccountingDiscrepancy>,
    repo_clusters: BTreeMap<String, Vec<TrialOutcome>>,
}

/// Default maximum JSON file size read for Triage/Martian files (64 MiB).
pub const DEFAULT_MAX_REPORT_BYTES: u64 = 64 * 1024 * 1024;

impl TriageReport {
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

    /// Returns effective tool call count from top-level field or `metrics.executed_commands`.
    #[must_use]
    pub fn effective_tool_calls(&self) -> u32 {
        if self.tool_calls > 0 {
            return self.tool_calls;
        }
        self.metrics.as_ref().map_or(0, |m| m.executed_commands)
    }

    /// Converts Triage findings into canonical `eval_core::grade::Finding` records.
    #[must_use]
    pub fn to_core_findings(&self) -> Vec<Finding> {
        self.findings
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let message = if item.title.is_empty() {
                    item.summary.clone()
                } else if item.summary.is_empty() {
                    item.title.clone()
                } else {
                    format!("{} — {}", item.title, item.summary)
                };
                let fp_src = format!(
                    "{}:{:?}:{}:{}",
                    item.path.as_deref().unwrap_or(""),
                    item.start_line,
                    item.rule.as_deref().unwrap_or(""),
                    item.title
                );
                Finding {
                    id: format!("f-{}", idx.saturating_add(1)),
                    fingerprint: sha256_bytes(fp_src.as_bytes()).as_str().to_owned(),
                    file: item.path.clone(),
                    line: item.start_line,
                    severity: item.severity.clone(),
                    message,
                }
            })
            .collect()
    }

    /// Derives the canonical Gate 1 [`TriageVerdict`] from this report.
    #[must_use]
    pub fn derive_verdict(&self) -> Option<TriageVerdict> {
        if self.blocking {
            return Some(TriageVerdict::Block);
        }
        let outcome = self.outcome.as_deref()?.to_ascii_lowercase();
        if outcome.contains("block") {
            Some(TriageVerdict::Block)
        } else if outcome.contains("request_changes") || outcome.contains("changes") {
            Some(TriageVerdict::RequestChanges)
        } else if outcome.contains("approve")
            || outcome.contains("pass")
            || outcome.contains("clean")
        {
            Some(TriageVerdict::Approve)
        } else {
            Some(TriageVerdict::Comment)
        }
    }

    /// Determines fail-closed [`TrialStatus`] from analyzer failures.
    #[must_use]
    pub const fn trial_status(&self) -> TrialStatus {
        if self.failed_analyzers.is_empty() {
            TrialStatus::Completed
        } else {
            TrialStatus::InfraError
        }
    }
}

/// Loads a single Triage JSON report file from disk.
///
/// # Errors
/// Returns [`MartianError`] if reading or JSON parsing fails.
pub fn load_triage_report(path: &Path) -> Result<TriageReport, MartianError> {
    let bytes =
        read_file_bounded(path, DEFAULT_MAX_REPORT_BYTES).map_err(|err| MartianError::Read {
            path: path.display().to_string(),
            detail: err.to_string(),
        })?;
    serde_json::from_slice(&bytes).map_err(|err| MartianError::Parse {
        path: path.display().to_string(),
        detail: err.to_string(),
    })
}

/// Loads all `*.json` Triage reports from a directory sorted deterministically by filename.
///
/// # Errors
/// Returns [`MartianError`] if directory reading or JSON parsing fails.
pub fn load_triage_report_dir(dir: &Path) -> Result<Vec<(String, TriageReport)>, MartianError> {
    let entries = fs::read_dir(dir).map_err(|err| MartianError::Read {
        path: dir.display().to_string(),
        detail: err.to_string(),
    })?;
    let mut paths = Vec::new();
    for item in entries {
        let entry = item.map_err(|err| MartianError::Read {
            path: dir.display().to_string(),
            detail: err.to_string(),
        })?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            paths.push(path);
        }
    }
    paths.sort();

    let mut reports = Vec::with_capacity(paths.len());
    for path in paths {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_owned();
        let report = load_triage_report(&path)?;
        reports.push((name, report));
    }
    Ok(reports)
}

/// Loads a Martian `evaluations.json` file plus optional sibling `candidates.json`
/// and `dedup_groups.json`.
///
/// Note: Martian JSON uses `"fn"` as the JSON key for false-negative counts; this loader
/// maps `"fn"` cleanly into [`MartianPrToolEval::fn_count`].
///
/// # Errors
/// Returns [`MartianError`] if reading or parsing fails.
pub fn load_martian_evaluations(path: &Path) -> Result<MartianDataset, MartianError> {
    let bytes =
        read_file_bounded(path, DEFAULT_MAX_REPORT_BYTES).map_err(|err| MartianError::Read {
            path: path.display().to_string(),
            detail: err.to_string(),
        })?;

    // Parse raw Value so `"fn"` maps cleanly onto `fn_count` while staying Rust-keyword safe.
    let raw: BTreeMap<String, BTreeMap<String, serde_json::Value>> = serde_json::from_slice(&bytes)
        .map_err(|err| MartianError::Parse {
            path: path.display().to_string(),
            detail: err.to_string(),
        })?;

    let mut evaluations: MartianEvaluationsMap = BTreeMap::new();
    for (pr_url, tools) in raw {
        let mut tool_map = BTreeMap::new();
        for (tool_name, mut val) in tools {
            if let Some(obj) = val.as_object_mut()
                && let Some(fn_val) = obj.remove("fn")
            {
                obj.insert("fn_count".to_owned(), fn_val);
            }
            let parsed: MartianPrToolEval =
                serde_json::from_value(val).map_err(|err| MartianError::Parse {
                    path: path.display().to_string(),
                    detail: format!("{pr_url} [{tool_name}]: {err}"),
                })?;
            tool_map.insert(tool_name, parsed);
        }
        evaluations.insert(pr_url, tool_map);
    }

    let candidates = path
        .parent()
        .map(|parent| parent.join("candidates.json"))
        .filter(|cand_path| cand_path.exists())
        .and_then(|cand_path| read_file_bounded(&cand_path, DEFAULT_MAX_REPORT_BYTES).ok())
        .and_then(|cand_bytes| {
            serde_json::from_slice::<BTreeMap<String, BTreeMap<String, Vec<RawCandidateEntry>>>>(
                &cand_bytes,
            )
            .ok()
        })
        .map(|raw_map| {
            raw_map
                .into_iter()
                .map(|(pr_url, tools)| {
                    let mapped_tools = tools
                        .into_iter()
                        .map(|(tool_name, items)| {
                            let texts = items
                                .into_iter()
                                .map(|item| match item {
                                    RawCandidateEntry::Text(t)
                                    | RawCandidateEntry::Object { text: t } => t,
                                })
                                .collect();
                            (tool_name, texts)
                        })
                        .collect();
                    (pr_url, mapped_tools)
                })
                .collect()
        });

    let dedup_groups = path
        .parent()
        .map(|parent| parent.join("dedup_groups.json"))
        .filter(|dg_path| dg_path.exists())
        .and_then(|dg_path| read_file_bounded(&dg_path, DEFAULT_MAX_REPORT_BYTES).ok())
        .and_then(|dg_bytes| serde_json::from_slice::<MartianDedupGroupsMap>(&dg_bytes).ok());

    Ok(MartianDataset {
        evaluations,
        candidates,
        dedup_groups,
    })
}

/// Scores every tool (or one requested `tool_filter`) in a Martian [`MartianDataset`]
/// through `eval_core::grade::score_findings_indexed`, catching all Martian accounting bugs.
///
/// # Errors
/// Returns [`MartianError`] if the requested tool is absent or scoring fails.
pub fn score_martian_evaluations(
    dataset: &MartianDataset,
    tool_filter: Option<&str>,
) -> Result<Vec<MartianToolScoreReport>, MartianError> {
    let mut tool_names: Vec<String> = dataset
        .evaluations
        .values()
        .flat_map(|m| m.keys().cloned())
        .collect();
    tool_names.sort();
    tool_names.dedup();

    if let Some(target) = tool_filter {
        if !tool_names.iter().any(|t| t == target) {
            return Err(MartianError::ToolNotFound(target.to_owned()));
        }
        tool_names.retain(|t| t == target);
    }

    let mut reports = Vec::with_capacity(tool_names.len());
    for tool in tool_names {
        let report = score_single_martian_tool(dataset, &tool)?;
        reports.push(report);
    }
    Ok(reports)
}

/// Scores one Martian PR evaluation record through index-keyed finding accounting,
/// returning `(score, candidate_count, golden_count, discrepancy_kinds)`.
///
/// # Errors
/// Returns [`MartianError::Grade`] if finding scoring fails.
pub fn score_one_martian_pr(
    rec: &MartianPrToolEval,
    explicit_candidates: Option<&Vec<String>>,
    dedup_groups: Option<&Vec<Vec<usize>>>,
) -> Result<(FindingScore, usize, usize, Vec<String>), MartianError> {
    let golden_count = rec.total_golden.max(
        rec.true_positives
            .len()
            .saturating_add(rec.false_negatives.len()),
    );

    // Build an indexed candidate list preserving exact duplicate occurrences when available.
    let indexed_candidates: Vec<String> = if let Some(cands) = explicit_candidates {
        cands.clone()
    } else {
        reconstruct_candidates_from_eval(rec)
    };
    let candidate_count = indexed_candidates.len().max(rec.total_candidates);

    let mut edges: Vec<MatchEdge> = Vec::with_capacity(rec.true_positives.len());
    let mut candidate_hit_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut used_candidates: BTreeSet<usize> = BTreeSet::new();

    for (golden_idx, tp_entry) in rec.true_positives.iter().enumerate() {
        let matched_idx = indexed_candidates
            .iter()
            .enumerate()
            .find(|(idx, text)| {
                *text == &tp_entry.matched_candidate && !used_candidates.contains(idx)
            })
            .or_else(|| {
                indexed_candidates
                    .iter()
                    .enumerate()
                    .find(|(_, text)| *text == &tp_entry.matched_candidate)
            })
            .map(|(idx, _)| idx);

        let Some(cand_idx) = matched_idx else {
            continue;
        };

        let group_members: Vec<usize> = dedup_groups
            .and_then(|groups| groups.iter().find(|grp| grp.contains(&cand_idx)))
            .map_or_else(
                || vec![cand_idx],
                |grp| {
                    grp.iter()
                        .copied()
                        .filter(|&idx| idx < candidate_count)
                        .collect()
                },
            );

        for member_idx in group_members {
            edges.push(MatchEdge {
                golden_idx,
                candidate_idx: member_idx,
            });
            used_candidates.insert(member_idx);
            let entry = candidate_hit_counts.entry(member_idx).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }

    let score = score_findings_indexed(
        TrialStatus::Completed,
        golden_count,
        candidate_count,
        &edges,
    )?;

    let mut kinds = Vec::new();
    if rec.tp.saturating_add(rec.fp) != rec.total_candidates {
        kinds.push("tp_plus_fp_ne_total_candidates".to_owned());
    }
    if candidate_hit_counts.values().any(|&hits| hits > 1) {
        kinds.push("multi_match_candidate".to_owned());
    }
    if score.fp != rec.fp {
        kinds.push("dropped_duplicate_or_fp_mismatch".to_owned());
    }
    let reported_prec_delta = (rec.precision - score.precision).abs();
    if reported_prec_delta > 1e-6 {
        kinds.push("precision_formula_mismatch".to_owned());
    }

    Ok((score, candidate_count, golden_count, kinds))
}

fn score_single_martian_tool(
    dataset: &MartianDataset,
    tool: &str,
) -> Result<MartianToolScoreReport, MartianError> {
    let mut acc = MartianToolAccumulator::default();
    for (pr_url, tools) in &dataset.evaluations {
        let Some(rec) = tools.get(tool) else {
            continue;
        };
        let raw_cands = dataset
            .candidates
            .as_ref()
            .and_then(|c| c.get(pr_url))
            .and_then(|m| m.get(tool));
        let raw_groups = dataset
            .dedup_groups
            .as_ref()
            .and_then(|g| g.get(pr_url))
            .and_then(|m| m.get(tool));
        accumulate_martian_pr(&mut acc, pr_url, rec, raw_cands, raw_groups)?;
    }
    Ok(finalize_martian_tool_report(tool, acc))
}

fn accumulate_martian_pr(
    acc: &mut MartianToolAccumulator,
    pr_url: &str,
    rec: &MartianPrToolEval,
    raw_cands: Option<&Vec<String>>,
    raw_groups: Option<&Vec<Vec<usize>>>,
) -> Result<(), MartianError> {
    acc.total_prs = acc.total_prs.saturating_add(1);
    let repo_key = if rec.repo_name.is_empty() {
        pr_url.to_owned()
    } else {
        rec.repo_name.clone()
    };

    let status = if rec.skipped || rec.errors_count > 0 || !rec.errors.is_empty() {
        TrialStatus::InfraError
    } else {
        TrialStatus::Completed
    };

    if !status.is_completed() {
        acc.non_completed_prs = acc.non_completed_prs.saturating_add(1);
        acc.repo_clusters
            .entry(repo_key)
            .or_default()
            .push(TrialOutcome {
                status,
                passed: false,
            });
        return Ok(());
    }
    acc.completed_prs = acc.completed_prs.saturating_add(1);

    let (pr_score, pr_cand_count, pr_gold_count, discrepancy_kinds) =
        score_one_martian_pr(rec, raw_cands, raw_groups)?;

    acc.total_golden = acc.total_golden.saturating_add(pr_gold_count);
    acc.total_candidates = acc.total_candidates.saturating_add(pr_cand_count);
    acc.indexed_true_pos = acc.indexed_true_pos.saturating_add(pr_score.tp);
    acc.indexed_false_pos = acc.indexed_false_pos.saturating_add(pr_score.fp);
    acc.indexed_false_neg = acc.indexed_false_neg.saturating_add(pr_score.fn_count);
    acc.matched_candidates = acc
        .matched_candidates
        .saturating_add(pr_score.matched_candidates);

    acc.raw_true_pos = acc.raw_true_pos.saturating_add(rec.tp);
    acc.raw_false_pos = acc.raw_false_pos.saturating_add(rec.fp);
    acc.raw_false_neg = acc.raw_false_neg.saturating_add(rec.fn_count);

    if pr_gold_count == 0 {
        acc.clean_prs = acc.clean_prs.saturating_add(1);
        if pr_cand_count > 0 {
            acc.clean_pr_false_alarms = acc.clean_pr_false_alarms.saturating_add(1);
        }
    }

    if !discrepancy_kinds.is_empty() {
        acc.discrepancies.push(MartianAccountingDiscrepancy {
            pr_url: pr_url.to_owned(),
            repo_name: repo_key.clone(),
            kinds: discrepancy_kinds,
            reported_tp: rec.tp,
            reported_fp: rec.fp,
            reported_total_candidates: rec.total_candidates,
            reported_precision: rec.precision,
            indexed_tp: pr_score.tp,
            indexed_fp: pr_score.fp,
            indexed_precision: pr_score.precision,
        });
    }

    let pr_passed = if pr_gold_count == 0 {
        pr_score.fp == 0
    } else {
        pr_score.tp > 0
    };
    acc.repo_clusters
        .entry(repo_key)
        .or_default()
        .push(TrialOutcome {
            status: TrialStatus::Completed,
            passed: pr_passed,
        });
    Ok(())
}

fn finalize_martian_tool_report(tool: &str, acc: MartianToolAccumulator) -> MartianToolScoreReport {
    let (precision, recall, f1) = compute_prf(
        acc.indexed_true_pos,
        acc.indexed_false_pos,
        acc.indexed_false_neg,
    );
    let (raw_precision, raw_recall, raw_f1) =
        compute_prf(acc.raw_true_pos, acc.raw_false_pos, acc.raw_false_neg);
    let clean_pr_false_alarm_rate = if acc.clean_prs == 0 {
        0.0
    } else {
        usize_to_f64(acc.clean_pr_false_alarms) / usize_to_f64(acc.clean_prs)
    };

    let cluster_obs: Vec<ClusterObservation> = acc
        .repo_clusters
        .into_iter()
        .map(|(cluster_id, trials)| ClusterObservation { cluster_id, trials })
        .collect();
    let repo_clustered_recall_pass = clustered_standard_error(&cluster_obs, false).ok();

    MartianToolScoreReport {
        tool: tool.to_owned(),
        total_prs: acc.total_prs,
        completed_prs: acc.completed_prs,
        non_completed_prs: acc.non_completed_prs,
        total_golden: acc.total_golden,
        total_candidates: acc.total_candidates,
        tp: acc.indexed_true_pos,
        fp: acc.indexed_false_pos,
        fn_count: acc.indexed_false_neg,
        matched_candidates: acc.matched_candidates,
        precision,
        recall,
        f1,
        reported_tp: acc.raw_true_pos,
        reported_fp: acc.raw_false_pos,
        reported_precision: raw_precision,
        reported_recall: raw_recall,
        reported_f1: raw_f1,
        clean_prs: acc.clean_prs,
        clean_pr_false_alarms: acc.clean_pr_false_alarms,
        clean_pr_false_alarm_rate,
        discrepancies: acc.discrepancies,
        repo_clustered_recall_pass,
    }
}

fn reconstruct_candidates_from_eval(rec: &MartianPrToolEval) -> Vec<String> {
    let mut pool = Vec::new();
    for tp_item in &rec.true_positives {
        if !pool.contains(&tp_item.matched_candidate) {
            pool.push(tp_item.matched_candidate.clone());
        }
    }
    for fp_item in &rec.false_positives {
        pool.push(fp_item.candidate.clone());
    }
    while pool.len() < rec.total_candidates {
        pool.push(format!("__unaccounted_candidate_{}", pool.len()));
    }
    pool
}

fn compute_prf(true_pos: usize, false_pos: usize, false_neg: usize) -> (f64, f64, f64) {
    let hits = usize_to_f64(true_pos);
    let false_alarms = usize_to_f64(false_pos);
    let misses = usize_to_f64(false_neg);
    let precision = if true_pos.saturating_add(false_pos) == 0 {
        0.0
    } else {
        hits / (hits + false_alarms)
    };
    let recall = if true_pos.saturating_add(false_neg) == 0 {
        0.0
    } else {
        hits / (hits + misses)
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };
    (precision, recall, f1)
}

fn usize_to_f64(v: usize) -> f64 {
    let clamped = u32::try_from(v).unwrap_or(u32::MAX);
    f64::from(clamped)
}
