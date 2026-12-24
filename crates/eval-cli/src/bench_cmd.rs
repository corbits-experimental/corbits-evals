//! `ceval bench`: sealed Benchmark Mode computing `pass@k`, `pass^k`,
//! repo/PR-clustered standard errors, fail-closed `TrialStatus` isolation, and
//! regression-budget gating.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use clap::Args;
use eval_core::grade::{
    ClusterObservation, ClusteredStats, RegressionBudget, RegressionVerdict, TrialOutcome,
    TrialStatus, clustered_standard_error, evaluate_regression_budget, pass_at_k, pass_pow_k,
};
use eval_core::keys::{CaseId, sha256_bytes};
use eval_core::suite::SuiteRunResult;
use eval_drivers::martian::{load_martian_evaluations, score_one_martian_pr};
use eval_drivers::store::read_file_bounded;
use serde::{Deserialize, Serialize};

/// CLI arguments for `ceval bench`.
#[derive(Debug, Args)]
pub(crate) struct BenchArgs {
    /// Path to a `SuiteRunResult` JSON, benchmark clusters JSON, or Martian `evaluations.json` file.
    pub target: PathBuf,
    /// Tool key when benchmarking a Martian `evaluations.json` file.
    #[arg(long)]
    pub tool: Option<String>,
    /// `k` parameter for `pass@k` and `pass^k` estimators.
    #[arg(long, default_value_t = 1)]
    pub k: u32,
    /// Allow non-completed trials (`RateLimited`, `Timeout`, `InfraError`) instead of failing closed.
    #[arg(long, default_value_t = false)]
    pub allow_incomplete: bool,
    /// Optional baseline JSON file (`SuiteRunResult`, `{"passed_cases": [...]}`, or string array) for regression gating.
    #[arg(long)]
    pub baseline: Option<PathBuf>,
    /// Maximum newly-missed cases allowed by the regression budget.
    #[arg(long, default_value_t = 0)]
    pub max_miss: usize,
    /// Maximum aggregate pass-rate drop allowed by the regression budget (0.0..=1.0).
    #[arg(long, default_value_t = 0.02)]
    pub max_drop: f64,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum BenchInputFile {
    Wrapped { clusters: Vec<ClusterObservation> },
    Direct(Vec<ClusterObservation>),
}

#[derive(Debug, Serialize)]
struct ClusterPassSummary {
    cluster_id: String,
    completed: u32,
    passed: u32,
    non_completed: usize,
    pass_at_k: Option<f64>,
    pass_pow_k: Option<f64>,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    source: String,
    k: u32,
    fail_closed: bool,
    total_clusters: usize,
    completed_trials: usize,
    non_completed_trials: usize,
    mean_pass_at_k: Option<f64>,
    mean_pass_pow_k: Option<f64>,
    clustered_stats: Option<ClusteredStats>,
    regression: Option<RegressionVerdict>,
    clusters: Vec<ClusterPassSummary>,
    gate_passed: bool,
}

#[derive(Debug)]
struct ClusterRollup {
    completed_trials: usize,
    non_completed_trials: usize,
    completed_clusters: usize,
    mean_pass_at_k: Option<f64>,
    mean_pass_pow_k: Option<f64>,
    current_passed_ids: Vec<CaseId>,
    summaries: Vec<ClusterPassSummary>,
}

const MAX_BENCH_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Executes `ceval bench`.
///
/// # Errors
/// Returns an error if input validation fails, fail-closed status triggers, or regression gate fails.
pub(crate) fn run(args: &BenchArgs) -> Result<(), String> {
    if args.k == 0 {
        return Err("--k must be >= 1".to_owned());
    }
    if !args.max_drop.is_finite() || !(0.0..=1.0).contains(&args.max_drop) {
        return Err(format!(
            "--max-drop must be finite and within 0.0..=1.0, got {}",
            args.max_drop
        ));
    }

    let fail_closed = !args.allow_incomplete;
    let clusters = load_clusters(&args.target, args.tool.as_deref())?;
    let rollup = summarize_clusters(&clusters, args.k)?;

    if fail_closed && rollup.non_completed_trials > 0 {
        return Err(format!(
            "sealed bench failed closed: {} trial(s) did not reach TrialStatus::Completed (pass --allow-incomplete to exclude)",
            rollup.non_completed_trials
        ));
    }

    let clustered_stats = if rollup.completed_clusters >= 2 {
        Some(clustered_standard_error(&clusters, fail_closed).map_err(|e| e.to_string())?)
    } else {
        None
    };

    let regression = if let Some(base_path) = &args.baseline {
        let base_ids = load_baseline_case_ids(base_path)?;
        let budget = RegressionBudget {
            max_miss: args.max_miss,
            max_drop: args.max_drop,
        };
        let verdict = evaluate_regression_budget(
            clusters.len(),
            &base_ids,
            &rollup.current_passed_ids,
            &budget,
        )
        .map_err(|e| e.to_string())?;
        Some(verdict)
    } else {
        None
    };

    let gate_passed = regression.as_ref().is_none_or(|r| r.passed);
    let report = BenchReport {
        source: args.target.display().to_string(),
        k: args.k,
        fail_closed,
        total_clusters: clusters.len(),
        completed_trials: rollup.completed_trials,
        non_completed_trials: rollup.non_completed_trials,
        mean_pass_at_k: rollup.mean_pass_at_k,
        mean_pass_pow_k: rollup.mean_pass_pow_k,
        clustered_stats,
        regression,
        clusters: rollup.summaries,
        gate_passed,
    };

    if args.json {
        let rendered = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        print_human_bench(&report);
    }

    if !report.gate_passed {
        return Err("benchmark regression budget gate failed".to_owned());
    }
    Ok(())
}

fn summarize_clusters(clusters: &[ClusterObservation], k: u32) -> Result<ClusterRollup, String> {
    let mut non_completed_trials = 0usize;
    let mut completed_trials = 0usize;
    let mut completed_clusters = 0usize;
    let mut summaries = Vec::with_capacity(clusters.len());
    let mut pass_at_k_sum = 0.0_f64;
    let mut pass_pow_k_sum = 0.0_f64;
    let mut pass_k_counted = 0u32;
    let mut current_passed_ids = Vec::new();

    for cluster in clusters {
        let mut comp = 0u32;
        let mut pass = 0u32;
        let mut non_comp = 0usize;
        for trial in &cluster.trials {
            if trial.status.is_completed() {
                comp = comp.saturating_add(1);
                completed_trials = completed_trials.saturating_add(1);
                if trial.passed {
                    pass = pass.saturating_add(1);
                }
            } else {
                non_comp = non_comp.saturating_add(1);
                non_completed_trials = non_completed_trials.saturating_add(1);
            }
        }
        if comp > 0 {
            completed_clusters = completed_clusters.saturating_add(1);
        }

        let (pk, ppk) = if comp >= k || (comp > 0 && non_comp == 0) {
            let k_eff = k.min(comp);
            let a = pass_at_k(comp, pass, k_eff).map_err(|e| e.to_string())?;
            let b = pass_pow_k(comp, pass, k_eff).map_err(|e| e.to_string())?;
            pass_at_k_sum += a;
            pass_pow_k_sum += b;
            pass_k_counted = pass_k_counted.saturating_add(1);
            (Some(a), Some(b))
        } else {
            (None, None)
        };

        if comp > 0 && pass == comp {
            current_passed_ids.push(sanitize_case_id(&cluster.cluster_id)?);
        }

        summaries.push(ClusterPassSummary {
            cluster_id: cluster.cluster_id.clone(),
            completed: comp,
            passed: pass,
            non_completed: non_comp,
            pass_at_k: pk,
            pass_pow_k: ppk,
        });
    }

    let (mean_pass_at_k, mean_pass_pow_k) = if pass_k_counted == 0 {
        (None, None)
    } else {
        let denom = f64::from(pass_k_counted);
        (Some(pass_at_k_sum / denom), Some(pass_pow_k_sum / denom))
    };

    Ok(ClusterRollup {
        completed_trials,
        non_completed_trials,
        completed_clusters,
        mean_pass_at_k,
        mean_pass_pow_k,
        current_passed_ids,
        summaries,
    })
}

fn load_clusters(
    path: &Path,
    tool_filter: Option<&str>,
) -> Result<Vec<ClusterObservation>, String> {
    let bytes = read_file_bounded(path, MAX_BENCH_FILE_BYTES).map_err(|e| e.to_string())?;
    if let Ok(parsed) = serde_json::from_slice::<BenchInputFile>(&bytes) {
        return Ok(match parsed {
            BenchInputFile::Wrapped { clusters } | BenchInputFile::Direct(clusters) => clusters,
        });
    }

    let dataset = load_martian_evaluations(path).map_err(|e| e.to_string())?;
    let selected_tool = if let Some(t) = tool_filter {
        let exists = dataset
            .evaluations
            .values()
            .any(|tools| tools.contains_key(t));
        if !exists {
            return Err(format!("tool '{t}' not found in evaluations file"));
        }
        t.to_owned()
    } else {
        dataset
            .evaluations
            .values()
            .flat_map(|m| m.keys())
            .next()
            .cloned()
            .ok_or_else(|| "no tools found in evaluations file".to_owned())?
    };

    let mut by_repo: BTreeMap<String, Vec<TrialOutcome>> = BTreeMap::new();
    for (pr_url, tools) in &dataset.evaluations {
        let Some(rec) = tools.get(&selected_tool) else {
            continue;
        };
        let cluster = if rec.repo_name.is_empty() {
            sanitize_case_id(pr_url)?.as_str().to_owned()
        } else {
            rec.repo_name.clone()
        };
        let status = if rec.skipped || rec.errors_count > 0 || !rec.errors.is_empty() {
            TrialStatus::InfraError
        } else {
            TrialStatus::Completed
        };
        if !status.is_completed() {
            by_repo.entry(cluster).or_default().push(TrialOutcome {
                status,
                passed: false,
            });
            continue;
        }
        let raw_cands = dataset
            .candidates
            .as_ref()
            .and_then(|c| c.get(pr_url))
            .and_then(|m| m.get(&selected_tool));
        let raw_groups = dataset
            .dedup_groups
            .as_ref()
            .and_then(|g| g.get(pr_url))
            .and_then(|m| m.get(&selected_tool));
        let (pr_score, _, pr_gold_count, _) =
            score_one_martian_pr(rec, raw_cands, raw_groups).map_err(|e| e.to_string())?;
        let passed = if pr_gold_count == 0 {
            pr_score.fp == 0
        } else {
            pr_score.tp > 0
        };
        by_repo.entry(cluster).or_default().push(TrialOutcome {
            status: TrialStatus::Completed,
            passed,
        });
    }

    Ok(by_repo
        .into_iter()
        .map(|(cluster_id, trials)| ClusterObservation { cluster_id, trials })
        .collect())
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum BaselineCaseIdsFile {
    Wrapped { passed_cases: Vec<String> },
    Direct(Vec<String>),
}

fn load_baseline_case_ids(path: &Path) -> Result<Vec<CaseId>, String> {
    let bytes = read_file_bounded(path, MAX_BENCH_FILE_BYTES).map_err(|e| e.to_string())?;
    if let Ok(suite) = serde_json::from_slice::<SuiteRunResult>(&bytes) {
        return Ok(suite.passing_case_ids());
    }
    let parsed: BaselineCaseIdsFile = serde_json::from_slice(&bytes)
        .map_err(|e| format!("failed to parse baseline {}: {e}", path.display()))?;
    let raw = match parsed {
        BaselineCaseIdsFile::Wrapped { passed_cases }
        | BaselineCaseIdsFile::Direct(passed_cases) => passed_cases,
    };
    raw.into_iter()
        .map(|s| sanitize_case_id(&s))
        .collect::<Result<Vec<_>, _>>()
}

const MAX_CASE_ID_BYTES: usize = 128;

fn sanitize_case_id(raw: &str) -> Result<CaseId, String> {
    let without_scheme = raw.replace("://", "-");
    let mapped: String = without_scheme
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':' | '/') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let segments: Vec<&str> = mapped
        .split('/')
        .filter(|seg| !seg.is_empty())
        .map(|seg| if seg == "." || seg == ".." { "-" } else { seg })
        .collect();
    let mut cleaned = if segments.is_empty() {
        let digest = sha256_bytes(raw.as_bytes());
        let suffix = digest.as_str().get(..16).unwrap_or("0");
        format!("cluster-{suffix}")
    } else {
        segments.join("/")
    };

    if cleaned.len() > MAX_CASE_ID_BYTES {
        let digest = sha256_bytes(raw.as_bytes());
        let suffix = digest.as_str().get(..16).unwrap_or("0");
        let prefix_cap = MAX_CASE_ID_BYTES.saturating_sub(suffix.len().saturating_add(1));
        let prefix = cleaned
            .get(..prefix_cap)
            .unwrap_or(&cleaned)
            .trim_end_matches('/');
        cleaned = if prefix.is_empty() {
            format!("cluster-{suffix}")
        } else {
            format!("{prefix}-{suffix}")
        };
    }

    CaseId::new(cleaned).map_err(|e| e.to_string())
}

fn print_human_bench(rep: &BenchReport) {
    let gate_badge = if rep.gate_passed {
        crate::output::render_badge_pass("PASS")
    } else {
        crate::output::render_badge_fail("FAIL")
    };
    let pass_at_k_row = rep.mean_pass_at_k.map_or_else(
        || "n/a".to_owned(),
        |v| crate::output::render_bar(&format!("pass@{}", rep.k), v, 16),
    );
    let pass_pow_k_row = rep.mean_pass_pow_k.map_or_else(
        || "n/a".to_owned(),
        |v| crate::output::render_bar(&format!("pass^{}", rep.k), v, 16),
    );

    let mut rows = vec![
        ("Gate", gate_badge),
        ("Source", rep.source.clone()),
        (
            "Trials",
            format!(
                "{} completed, {} incomplete across {} cluster(s) (k={}, fail_closed={})",
                rep.completed_trials,
                rep.non_completed_trials,
                rep.total_clusters,
                rep.k,
                rep.fail_closed
            ),
        ),
        ("Pass@k", pass_at_k_row),
        ("Pass^k", pass_pow_k_row),
    ];
    if let Some(stats) = &rep.clustered_stats {
        rows.push((
            "Clustered SE",
            format!(
                "{:.1}% +/- {:.1}% SE (95% CI [{:.1}%, {:.1}%])",
                stats.mean * 100.0,
                stats.standard_error * 100.0,
                stats.ci95_low * 100.0,
                stats.ci95_high * 100.0
            ),
        ));
    }
    if let Some(reg) = &rep.regression {
        rows.push((
            "vs Baseline",
            crate::output::format_baseline_delta(
                reg.newly_fixed.len(),
                reg.newly_missed.len(),
                reg.pass_rate_drop,
            ),
        ));
    }
    crate::output::write_stdout_line(&crate::output::render_card("Sealed Bench", &rows, &[]));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_case_id_normalizes_urls_and_retains_clusters_in_rollup()
    -> Result<(), Box<dyn std::error::Error>> {
        let url_id = sanitize_case_id("https://github.com/acme/demo/pull/1")?;
        assert_eq!(url_id.as_str(), "https-github.com/acme/demo/pull/1");

        let weird = sanitize_case_id("///a//./../b?x=1#frag")?;
        assert_eq!(weird.as_str(), "a/-/-/b-x-1-frag");

        let long_raw = format!("https://github.com/acme/{}/pull/999", "x".repeat(160));
        let long_id = sanitize_case_id(&long_raw)?;
        assert!(long_id.as_str().len() <= MAX_CASE_ID_BYTES);

        let rollup = summarize_clusters(
            &[ClusterObservation {
                cluster_id: "https://github.com/acme/demo/pull/1".to_owned(),
                trials: vec![TrialOutcome {
                    status: TrialStatus::Completed,
                    passed: true,
                }],
            }],
            1,
        )?;
        assert_eq!(rollup.current_passed_ids, vec![url_id]);
        Ok(())
    }
}
