//! `ceval run`: stateless single-shot suite runner treating `--cmd` as an opaque
//! black-box subject with isolated git checkouts, ephemeral `GitHubSim` instances,
//! Gate 1/2/3 scoring, and regression-budget gating.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Args;
use eval_core::grade::{RegressionBudget, TrialStatus};
use eval_core::keys::CaseId;
use eval_core::suite::{
    CaseAssertion, CaseTrialResult, SuiteBaselinePolicy, SuiteCase, SuiteManifest, SuiteRunResult,
    aggregate_suite_results, evaluate_suite_baseline,
};
use eval_drivers::git_pack::{
    ensure_cached_remote_repo, infer_pr_number_from_case_id, is_remote_repo_url,
    prepare_isolated_repo,
};
use eval_drivers::inference::InferenceClient;
use eval_drivers::martian::TriageReport;
use eval_drivers::pair_cache::PairCache;
use eval_drivers::store::{atomic_write_file, read_file_bounded};
use eval_drivers::subject::{SubjectCommand, SubjectOutput, run_subject};
use eval_drivers::suite::{
    GenericTrialPayload, JudgeConfig, MAX_SUITE_FILE_BYTES, ScoreGenericCaseParams,
    ScoreTriageCaseParams, collect_assertion_observation, is_generic_case, load_suite_manifest,
    score_generic_case, score_triage_case,
};
use eval_drivers::system_one::SystemOneClient;
use tempfile::TempDir;
use tokio::sync::Semaphore;

use crate::emulate_cmd::spawn_ephemeral_sim;
use crate::score_cmd::{
    DEFAULT_JUDGE_MODEL, JudgeProviderArg, build_judge_client_opts, build_system_one_client_opts,
};

const MAX_FAILURE_DETAIL_CHARS: usize = 64;
const MAX_REPORT_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SUBJECT_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

/// CLI arguments for `ceval run`.
#[derive(Debug, Args)]
pub(crate) struct RunArgs {
    /// Path to a stateless suite manifest (JSON or TOML).
    pub suite: PathBuf,
    /// Single-shot shell command for the subject under evaluation.
    #[arg(long)]
    pub cmd: String,
    /// Number of independent trials per case.
    #[arg(long, default_value_t = 1)]
    pub trials: u32,
    /// Maximum number of concurrent case-trial executions.
    #[arg(long, default_value_t = 2)]
    pub concurrency: usize,
    /// Optional total memory budget in MiB across concurrent case-trial executions.
    #[arg(long = "max-memory-mb")]
    pub max_memory_mb: Option<u32>,
    /// Per-trial subject timeout in seconds.
    #[arg(long, default_value_t = 300)]
    pub timeout_secs: u64,
    /// Filter cases to those matching any requested tag (repeatable or comma-separated).
    #[arg(long = "tag", value_delimiter = ',')]
    pub tags: Vec<String>,
    /// Filter cases to specific case IDs (repeatable or comma-separated).
    #[arg(long = "case", value_delimiter = ',')]
    pub cases: Vec<String>,
    /// Optional path to write the complete `SuiteRunResult` JSON artifact.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Optional previous `SuiteRunResult` JSON file for regression and budget gating.
    #[arg(long)]
    pub baseline: Option<PathBuf>,
    /// Maximum newly-missed cases allowed when `--baseline` is provided.
    #[arg(long, default_value_t = 0)]
    pub max_miss: usize,
    /// Maximum aggregate pass-rate drop (0.0..=1.0) allowed when `--baseline` is provided.
    #[arg(long, default_value_t = 0.02)]
    pub max_drop: f64,
    /// Case ID that must flip from failing in `--baseline` to passing 100% (repeatable).
    #[arg(long = "expect-fix")]
    pub expect_fix: Vec<String>,
    /// Maximum candidate/baseline mean latency ratio allowed when `--baseline` is provided.
    #[arg(long)]
    pub max_latency_ratio: Option<f64>,
    /// Maximum candidate/baseline mean total tokens ratio allowed when `--baseline` is provided.
    #[arg(long)]
    pub max_tokens_ratio: Option<f64>,
    /// Maximum candidate/baseline mean tool calls ratio allowed when `--baseline` is provided.
    #[arg(long)]
    pub max_tool_calls_ratio: Option<f64>,
    /// Require every trial to pass (even when `--baseline` comparison passes).
    #[arg(long)]
    pub strict: bool,
    /// Exit 0 even when cases fail or trials do not complete (useful when collecting an exploratory baseline).
    #[arg(long)]
    pub allow_failures: bool,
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
    /// Directory used to cache bare clones of remote case repositories.
    #[arg(long)]
    pub repo_cache: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Clone)]
struct SharedRunContext {
    suite_dir: PathBuf,
    repo_cache_dir: PathBuf,
    cmd_template: String,
    timeout_ms: u64,
    out_path: Option<PathBuf>,
    system_one: Option<SystemOneClient>,
    inference: Option<InferenceClient>,
    judge_model: String,
    pair_cache: Option<PairCache>,
}

/// Executes `ceval run`.
///
/// # Errors
/// Returns an error if manifest loading, subject orchestration, regression gating, or strict checks fail.
pub(crate) async fn run(args: &RunArgs) -> Result<(), String> {
    validate_run_args(args)?;
    let has_tag_filter = args.tags.iter().any(|t| !t.trim().is_empty());
    let has_case_filter = args.cases.iter().any(|c| !c.trim().is_empty());
    let is_subset_run = has_tag_filter || has_case_filter;
    let loaded_manifest = load_suite_manifest(&args.suite)?;
    validate_case_trials(&loaded_manifest.cases)?;
    validate_case_memory(&loaded_manifest.cases)?;
    let effective_trials = validate_after_graph(&loaded_manifest.cases, args.trials)?;
    let all_cases = loaded_manifest.cases.clone();
    let manifest = filter_manifest_by_cases(loaded_manifest, &args.cases)?;
    let manifest = filter_manifest_by_tags(manifest, &args.tags)?;
    let mut manifest = expand_manifest_prerequisites(manifest, &all_cases);
    for case in &mut manifest.cases {
        if case.after.is_some()
            && case.trials.is_none()
            && let Some(&inherited) = effective_trials.get(&case.id)
        {
            case.trials = Some(inherited);
        }
    }
    let played_case_ids: BTreeSet<&CaseId> = manifest.cases.iter().map(|c| &c.id).collect();
    let baseline_suite = load_baseline_suite(args.baseline.as_deref())?;
    let baseline_passed = baseline_suite.as_ref().map(|base| {
        let mut ids = base.passing_case_ids();
        if is_subset_run {
            ids.retain(|id| played_case_ids.contains(id));
        }
        ids
    });
    let ctx = Arc::new(build_run_context(args)?);

    let (trial_results, artifact_warnings) = run_all_trials(
        &manifest.cases,
        args.trials,
        args.concurrency,
        args.max_memory_mb,
        ctx,
    )
    .await?;

    let suite_name = if manifest.name.is_empty() {
        args.suite
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("suite")
            .to_owned()
    } else {
        manifest.name.clone()
    };
    let budget = RegressionBudget {
        max_miss: args.max_miss,
        max_drop: args.max_drop,
    };

    let mut result = aggregate_suite_results(
        suite_name,
        args.cmd.clone(),
        &manifest,
        trial_results,
        args.trials,
        baseline_passed.as_deref(),
        baseline_passed.as_ref().map(|_| &budget),
    )
    .map_err(|e| e.to_string())?;

    if let Some(base) = &baseline_suite {
        let policy = SuiteBaselinePolicy {
            max_miss: args.max_miss,
            max_drop: args.max_drop,
            expect_fix: args.expect_fix.clone(),
            max_latency_ratio: args.max_latency_ratio,
            max_tokens_ratio: args.max_tokens_ratio,
            max_tool_calls_ratio: args.max_tool_calls_ratio,
            subset_only: is_subset_run,
        };
        let summary = evaluate_suite_baseline(base, &result, &policy);
        if !summary.passed {
            result.gate_passed = false;
        }
        result.baseline_regression = Some(summary);
    }

    if let Some(out_path) = &args.out {
        let bytes = serde_json::to_vec_pretty(&result).map_err(|e| e.to_string())?;
        atomic_write_file(out_path, &bytes).map_err(|e| e.to_string())?;
    }

    if args.json {
        let rendered = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        print_suite_summary(&result, &artifact_warnings, args.strict);
    }

    enforce_run_gates(&result, args.strict, args.allow_failures)
}

fn validate_run_args(args: &RunArgs) -> Result<(), String> {
    if args.trials == 0 {
        return Err("--trials must be >= 1".to_owned());
    }
    if args.concurrency == 0 {
        return Err("--concurrency must be >= 1".to_owned());
    }
    if args.max_memory_mb == Some(0) {
        return Err("--max-memory-mb must be >= 1".to_owned());
    }
    if args.timeout_secs == 0 {
        return Err("--timeout-secs must be >= 1".to_owned());
    }
    if !args.max_drop.is_finite() || !(0.0..=1.0).contains(&args.max_drop) {
        return Err(format!(
            "--max-drop must be finite and within 0.0..=1.0, got {}",
            args.max_drop
        ));
    }
    validate_ratio_flag("--max-latency-ratio", args.max_latency_ratio)?;
    validate_ratio_flag("--max-tokens-ratio", args.max_tokens_ratio)?;
    validate_ratio_flag("--max-tool-calls-ratio", args.max_tool_calls_ratio)?;
    Ok(())
}

fn validate_ratio_flag(flag: &str, value: Option<f64>) -> Result<(), String> {
    if let Some(ratio) = value
        && (!ratio.is_finite() || ratio <= 0.0)
    {
        return Err(format!("{flag} must be finite and > 0.0, got {ratio}"));
    }
    Ok(())
}

fn validate_case_trials(cases: &[SuiteCase]) -> Result<(), String> {
    for case in cases {
        if case.trials == Some(0) {
            return Err(format!(
                "case '{}' has invalid trials=0; must be >= 1",
                case.id
            ));
        }
    }
    Ok(())
}

fn validate_case_memory(cases: &[SuiteCase]) -> Result<(), String> {
    for case in cases {
        if case.memory_mb == Some(0) {
            return Err(format!(
                "case '{}' has invalid memory_mb=0; must be >= 1",
                case.id
            ));
        }
    }
    Ok(())
}

fn validate_after_graph(
    cases: &[SuiteCase],
    default_trials: u32,
) -> Result<BTreeMap<CaseId, u32>, String> {
    let by_id: BTreeMap<&CaseId, &SuiteCase> = cases.iter().map(|c| (&c.id, c)).collect();
    let mut verified: BTreeSet<&CaseId> = BTreeSet::new();

    for case in cases {
        if verified.contains(&case.id) {
            continue;
        }
        let mut path: Vec<&CaseId> = Vec::new();
        let mut cur = case;
        loop {
            path.push(&cur.id);
            let Some(parent_id) = cur.after.as_ref() else {
                break;
            };
            if parent_id == &cur.id {
                return Err(format!(
                    "case '{}' cannot depend on itself via 'after'",
                    cur.id
                ));
            }
            let Some(parent) = by_id.get(parent_id).copied() else {
                return Err(format!(
                    "case '{}' references unknown 'after' target '{}'",
                    cur.id, parent_id
                ));
            };
            if let Some(cycle_start) = path.iter().position(|id| *id == parent_id) {
                let mut cycle: Vec<&str> = path
                    .get(cycle_start..)
                    .unwrap_or_default()
                    .iter()
                    .map(|id| id.as_str())
                    .collect();
                cycle.push(parent_id.as_str());
                return Err(format!(
                    "cycle detected in 'after' chain: {}",
                    cycle.join(" -> ")
                ));
            }
            if verified.contains(parent_id) {
                break;
            }
            cur = parent;
        }
        for id in path {
            verified.insert(id);
        }
    }

    resolve_chain_trials(cases, &by_id, default_trials)
}

fn resolve_chain_trials(
    cases: &[SuiteCase],
    by_id: &BTreeMap<&CaseId, &SuiteCase>,
    default_trials: u32,
) -> Result<BTreeMap<CaseId, u32>, String> {
    let mut effective: BTreeMap<CaseId, u32> = BTreeMap::new();
    for case in cases {
        if effective.contains_key(&case.id) {
            continue;
        }
        let mut chain: Vec<&SuiteCase> = Vec::new();
        let mut cur = case;
        while !effective.contains_key(&cur.id) {
            chain.push(cur);
            let Some(parent_id) = cur.after.as_ref() else {
                break;
            };
            let Some(parent) = by_id.get(parent_id).copied() else {
                break;
            };
            cur = parent;
        }
        for node in chain.into_iter().rev() {
            if let Some(parent_id) = node.after.as_ref() {
                let parent_trials = effective.get(parent_id).copied().unwrap_or(default_trials);
                if let Some(explicit) = node.trials
                    && explicit != parent_trials
                {
                    return Err(format!(
                        "case '{}' has trials={explicit}, which differs from prerequisite '{}' trials={parent_trials}",
                        node.id, parent_id
                    ));
                }
                effective.insert(node.id.clone(), parent_trials);
            } else {
                effective.insert(node.id.clone(), node.trials.unwrap_or(default_trials));
            }
        }
    }
    Ok(effective)
}

fn expand_manifest_prerequisites(
    mut manifest: SuiteManifest,
    all_cases: &[SuiteCase],
) -> SuiteManifest {
    let by_id: BTreeMap<&CaseId, &SuiteCase> = all_cases.iter().map(|c| (&c.id, c)).collect();
    let seeds: Vec<CaseId> = manifest.cases.iter().map(|c| c.id.clone()).collect();
    let mut selected: BTreeSet<CaseId> = seeds.iter().cloned().collect();

    for seed in &seeds {
        let mut cur = by_id.get(seed).copied();
        while let Some(case) = cur {
            let Some(parent_id) = case.after.as_ref() else {
                break;
            };
            if !selected.insert(parent_id.clone()) {
                break;
            }
            cur = by_id.get(parent_id).copied();
        }
    }

    let retained: Vec<SuiteCase> = all_cases
        .iter()
        .filter(|case| selected.contains(&case.id))
        .cloned()
        .collect();
    manifest.cases = topo_sort_cases(retained);
    manifest
}

fn topo_sort_cases(mut remaining: Vec<SuiteCase>) -> Vec<SuiteCase> {
    let mut placed: BTreeSet<CaseId> = BTreeSet::new();
    let mut ordered = Vec::with_capacity(remaining.len());
    while !remaining.is_empty() {
        let mut next = Vec::new();
        for case in remaining {
            let ready = case.after.as_ref().is_none_or(|p| placed.contains(p));
            if ready {
                placed.insert(case.id.clone());
                ordered.push(case);
            } else {
                next.push(case);
            }
        }
        remaining = next;
    }
    ordered
}

fn filter_manifest_by_cases(
    mut manifest: SuiteManifest,
    raw_cases: &[String],
) -> Result<SuiteManifest, String> {
    let requested: Vec<&str> = raw_cases
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .collect();
    if requested.is_empty() {
        return Ok(manifest);
    }
    let known: BTreeSet<&str> = manifest.cases.iter().map(|c| c.id.as_str()).collect();
    let mut unknown: Vec<&str> = Vec::new();
    for req in &requested {
        if !known.contains(req) && !unknown.contains(req) {
            unknown.push(req);
        }
    }
    if !unknown.is_empty() {
        return Err(format!("unknown --case ID(s): {}", unknown.join(", ")));
    }
    let requested_set: BTreeSet<&str> = requested.into_iter().collect();
    manifest
        .cases
        .retain(|case| requested_set.contains(case.id.as_str()));
    Ok(manifest)
}

fn filter_manifest_by_tags(
    mut manifest: SuiteManifest,
    raw_tags: &[String],
) -> Result<SuiteManifest, String> {
    let requested: Vec<&str> = raw_tags
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    if requested.is_empty() {
        return Ok(manifest);
    }
    manifest.cases.retain(|case| {
        case.tags
            .iter()
            .any(|tag| requested.iter().any(|req| req == tag))
    });
    if manifest.cases.is_empty() {
        return Err(format!(
            "no cases matched --tag filter: {}",
            requested.join(", ")
        ));
    }
    Ok(manifest)
}

fn load_baseline_suite(baseline: Option<&Path>) -> Result<Option<SuiteRunResult>, String> {
    let Some(base_path) = baseline else {
        return Ok(None);
    };
    let bytes = read_file_bounded(base_path, MAX_SUITE_FILE_BYTES).map_err(|e| e.to_string())?;
    let prev: SuiteRunResult = serde_json::from_slice(&bytes)
        .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
    Ok(Some(prev))
}

fn default_repo_cache_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("ceval").join("repo-cache");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".cache")
                .join("ceval")
                .join("repo-cache");
        }
    }
    std::env::temp_dir().join("ceval-repo-cache")
}

fn build_run_context(args: &RunArgs) -> Result<SharedRunContext, String> {
    let suite_dir = args
        .suite
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    Ok(SharedRunContext {
        suite_dir,
        repo_cache_dir: args
            .repo_cache
            .clone()
            .unwrap_or_else(default_repo_cache_dir),
        cmd_template: args.cmd.clone(),
        timeout_ms: args.timeout_secs.saturating_mul(1_000),
        out_path: args.out.clone(),
        system_one: build_system_one_client_opts(
            args.system_one_url.as_deref(),
            args.system_one_key_env.as_deref(),
        )?,
        inference: build_judge_client_opts(
            args.judge_provider,
            args.judge_base_url.as_deref(),
            args.judge_api_key_env.as_deref(),
        )?,
        judge_model: args
            .judge_model
            .clone()
            .unwrap_or_else(|| DEFAULT_JUDGE_MODEL.to_owned()),
        pair_cache: args.judge_cache.as_ref().map(PairCache::open),
    })
}

#[derive(Debug, Clone)]
struct CaseChain {
    cases: Vec<SuiteCase>,
    children_counts: BTreeMap<CaseId, usize>,
    trials: u32,
}

fn group_cases_into_chains(cases: &[SuiteCase], default_trials: u32) -> Vec<CaseChain> {
    let mut children_by_parent: BTreeMap<&CaseId, Vec<usize>> = BTreeMap::new();
    let mut roots: Vec<usize> = Vec::new();
    for (idx, case) in cases.iter().enumerate() {
        if let Some(parent_id) = case.after.as_ref() {
            children_by_parent.entry(parent_id).or_default().push(idx);
        } else {
            roots.push(idx);
        }
    }

    let mut chains = Vec::with_capacity(roots.len());
    for root_idx in roots {
        let mut ordered = Vec::new();
        let mut children_counts = BTreeMap::new();
        let mut queue = VecDeque::from([root_idx]);
        while let Some(idx) = queue.pop_front() {
            let Some(case) = cases.get(idx) else {
                continue;
            };
            let kids = children_by_parent.get(&case.id);
            children_counts.insert(case.id.clone(), kids.map_or(0, Vec::len));
            if let Some(kid_indices) = kids {
                for &kid_idx in kid_indices {
                    queue.push_back(kid_idx);
                }
            }
            ordered.push(case.clone());
        }
        let trials = ordered
            .first()
            .and_then(|c| c.trials)
            .unwrap_or(default_trials);
        chains.push(CaseChain {
            cases: ordered,
            children_counts,
            trials,
        });
    }
    chains
}

async fn run_all_trials(
    cases: &[SuiteCase],
    default_trials: u32,
    concurrency: usize,
    max_memory_mb: Option<u32>,
    ctx: Arc<SharedRunContext>,
) -> Result<(Vec<CaseTrialResult>, Vec<String>), String> {
    let sem = Arc::new(Semaphore::new(concurrency));
    let chains = group_cases_into_chains(cases, default_trials);
    if let Some(max_mem) = max_memory_mb {
        for chain in &chains {
            if let Some(heavy) = chain
                .cases
                .iter()
                .find(|c| c.memory_mb.is_some_and(|mb| mb > max_mem))
            {
                let req = heavy.memory_mb.unwrap_or(0);
                return Err(format!(
                    "case '{}' requires memory_mb={req}, which exceeds --max-memory-mb {max_mem}",
                    heavy.id
                ));
            }
        }
    }
    let mem_sem =
        max_memory_mb.map(|mb| Arc::new(Semaphore::new(usize::try_from(mb).unwrap_or(usize::MAX))));
    let total_units: usize = chains
        .iter()
        .map(|chain| usize::try_from(chain.trials).unwrap_or(1))
        .sum();
    let mut handles = Vec::with_capacity(total_units);

    for chain in chains {
        let req_mb = chain
            .cases
            .iter()
            .filter_map(|c| c.memory_mb)
            .max()
            .unwrap_or(0);
        for trial in 1..=chain.trials {
            let mem_permit = match &mem_sem {
                Some(msem) if req_mb > 0 => Some(
                    Arc::clone(msem)
                        .acquire_many_owned(req_mb)
                        .await
                        .map_err(|e| format!("memory semaphore closed: {e}"))?,
                ),
                _ => None,
            };
            let permit = Arc::clone(&sem)
                .acquire_owned()
                .await
                .map_err(|e| format!("concurrency semaphore closed: {e}"))?;
            let chain_clone = chain.clone();
            let ctx_clone = Arc::clone(&ctx);
            handles.push(tokio::spawn(async move {
                let _mem_permit = mem_permit;
                let _permit = permit;
                execute_chain_trial(&chain_clone, trial, &ctx_clone).await
            }));
        }
    }

    let mut trial_results = Vec::new();
    let mut warnings = Vec::new();
    for handle in handles {
        let (chain_results, chain_warnings) = handle
            .await
            .map_err(|e| format!("trial task panicked or cancelled: {e}"))??;
        trial_results.extend(chain_results);
        warnings.extend(chain_warnings);
    }
    Ok((trial_results, warnings))
}

fn enforce_run_gates(
    result: &SuiteRunResult,
    strict: bool,
    allow_failures: bool,
) -> Result<(), String> {
    if let Some(br) = &result.baseline_regression {
        if !br.passed {
            let mut reasons = Vec::new();
            if !br.regressed_cases.is_empty() {
                reasons.push(format!("{} regressed case(s)", br.regressed_cases.len()));
            }
            if !br.expected_fixes_unmet.is_empty() {
                reasons.push(br.expected_fixes_unmet.join("; "));
            }
            if !br.budget_violations.is_empty() {
                reasons.push(br.budget_violations.join("; "));
            }
            if !br.non_completed_cases.is_empty() {
                reasons.push(format!(
                    "{} non-completed case(s)",
                    br.non_completed_cases.len()
                ));
            }
            if reasons.is_empty() {
                return Err("suite baseline regression gate failed".to_owned());
            }
            return Err(format!(
                "suite baseline regression gate failed: {}",
                reasons.join("; ")
            ));
        }
        if result.aggregate.non_completed_trials > 0 {
            return Err(format!(
                "suite run failed closed: {} trial(s) did not complete",
                result.aggregate.non_completed_trials
            ));
        }
        if !result.gate_passed {
            return Err("suite regression budget gate failed".to_owned());
        }
        if strict {
            let failed_trials = result.trials.iter().filter(|t| !t.passed).count();
            if failed_trials > 0 {
                return Err(format!(
                    "suite run failed (--strict): {failed_trials} trial(s) did not pass"
                ));
            }
        }
        return Ok(());
    }
    if !result.gate_passed {
        return Err("suite regression budget gate failed".to_owned());
    }
    if strict || !allow_failures {
        if result.aggregate.non_completed_trials > 0 {
            return Err(format!(
                "suite run failed closed: {} trial(s) did not complete",
                result.aggregate.non_completed_trials
            ));
        }
        let failed_trials = result.trials.iter().filter(|t| !t.passed).count();
        if failed_trials > 0 {
            return Err(format!(
                "suite run failed: {failed_trials} trial(s) did not pass"
            ));
        }
    }
    Ok(())
}

async fn execute_chain_trial(
    chain: &CaseChain,
    trial: u32,
    ctx: &SharedRunContext,
) -> Result<(Vec<CaseTrialResult>, Vec<String>), String> {
    let trial_root = TempDir::new().map_err(|e| format!("failed to create trial temp dir: {e}"))?;
    let is_chain = chain.cases.len() > 1;
    let mut passed_by_case: BTreeMap<CaseId, bool> = BTreeMap::new();
    let mut state_by_case: BTreeMap<CaseId, PathBuf> = BTreeMap::new();
    let mut results = Vec::with_capacity(chain.cases.len());
    let mut warnings = Vec::new();

    for (step_idx, case) in chain.cases.iter().enumerate() {
        let state_dir = if let Some(parent_id) = case.after.as_ref() {
            if !passed_by_case.get(parent_id).copied().unwrap_or(false) {
                passed_by_case.insert(case.id.clone(), false);
                results.push(build_not_run_trial(case, trial, parent_id));
                continue;
            }
            match prepare_child_state_dir(
                parent_id,
                step_idx,
                &state_by_case,
                &chain.children_counts,
                trial_root.path(),
            ) {
                Ok(dir) => Some(dir),
                Err(err) => {
                    passed_by_case.insert(case.id.clone(), false);
                    results.push(
                        score_failed_trial(case, trial, TrialStatus::InfraError, 0, err).await?,
                    );
                    continue;
                }
            }
        } else {
            match prepare_root_state_dir(case, is_chain, &ctx.suite_dir, trial_root.path()) {
                Ok(dir) => dir,
                Err(err) => {
                    passed_by_case.insert(case.id.clone(), false);
                    results.push(
                        score_failed_trial(case, trial, TrialStatus::InfraError, 0, err).await?,
                    );
                    continue;
                }
            }
        };

        let step_dir = trial_root.path().join(format!("step-{step_idx}"));
        if let Err(err) = std::fs::create_dir_all(&step_dir) {
            passed_by_case.insert(case.id.clone(), false);
            results.push(
                score_failed_trial(
                    case,
                    trial,
                    TrialStatus::InfraError,
                    0,
                    format!("failed to create step dir: {err}"),
                )
                .await?,
            );
            continue;
        }

        let (trial_result, step_warnings) =
            execute_case_step(case, trial, ctx, &step_dir, state_dir.as_deref()).await?;
        let step_passed = trial_result.passed && trial_result.status.is_completed();
        passed_by_case.insert(case.id.clone(), step_passed);
        if step_passed
            && let Some(dir) = state_dir
            && dir.is_dir()
        {
            state_by_case.insert(case.id.clone(), dir);
        }
        results.push(trial_result);
        warnings.extend(step_warnings);
    }

    Ok((results, warnings))
}

fn prepare_root_state_dir(
    case: &SuiteCase,
    is_chain: bool,
    suite_dir: &Path,
    trial_root: &Path,
) -> Result<Option<PathBuf>, String> {
    if case.state_dir.is_some() {
        return prepare_trial_state_dir(case, suite_dir, trial_root);
    }
    if is_chain {
        let dest = trial_root.join("state");
        std::fs::create_dir_all(&dest)
            .map_err(|e| format!("failed to create chain state dir {}: {e}", dest.display()))?;
        return Ok(Some(dest));
    }
    Ok(None)
}

fn prepare_child_state_dir(
    parent_id: &CaseId,
    step_idx: usize,
    state_by_case: &BTreeMap<CaseId, PathBuf>,
    children_counts: &BTreeMap<CaseId, usize>,
    trial_root: &Path,
) -> Result<PathBuf, String> {
    let Some(parent_state) = state_by_case.get(parent_id) else {
        let fallback = trial_root.join(format!("state-{step_idx}"));
        std::fs::create_dir_all(&fallback).map_err(|e| {
            format!(
                "failed to create child state dir {}: {e}",
                fallback.display()
            )
        })?;
        return Ok(fallback);
    };
    let sibling_count = children_counts.get(parent_id).copied().unwrap_or(1);
    if sibling_count > 1 {
        let cloned = trial_root.join(format!("state-{step_idx}"));
        copy_dir_isolated(parent_state, &cloned)?;
        Ok(cloned)
    } else {
        Ok(parent_state.clone())
    }
}

fn build_not_run_trial(case: &SuiteCase, trial: u32, parent_id: &CaseId) -> CaseTrialResult {
    CaseTrialResult {
        case_id: case.id.clone(),
        cluster_id: case.effective_cluster_id().to_owned(),
        trial,
        status: TrialStatus::NotRun,
        passed: false,
        clean_pr: case.clean_pr,
        verdict: None,
        expected_verdict: case.expected_verdict,
        checks: Vec::new(),
        finding_score: None,
        candidate_count: 0,
        golden_count: case.golden_findings.len(),
        latency_ms: 0,
        error: Some(format!("not run: prerequisite '{parent_id}' did not pass")),
        prompt_tokens: 0,
        total_tokens: 0,
        tool_calls: 0,
        refused_tool_calls: Vec::new(),
        artifacts: Vec::new(),
    }
}

async fn execute_case_step(
    case: &SuiteCase,
    trial: u32,
    ctx: &SharedRunContext,
    step_dir: &Path,
    state_dir: Option<&Path>,
) -> Result<(CaseTrialResult, Vec<String>), String> {
    let output_file = step_dir.join("triage-report.json");

    let source_repo = match resolve_trial_source_repo(case, ctx).await {
        Ok(repo) => repo,
        Err(err) => {
            return Ok((
                score_failed_trial(case, trial, TrialStatus::InfraError, 0, err).await?,
                Vec::new(),
            ));
        }
    };

    let work_repo_dir = match prepare_trial_repo(source_repo.as_deref(), case, step_dir).await {
        Ok(dir) => dir,
        Err(err) => {
            return Ok((
                score_failed_trial(case, trial, TrialStatus::InfraError, 0, err).await?,
                Vec::new(),
            ));
        }
    };

    let mut sim_opt = match start_trial_sim(source_repo.as_deref(), case, &ctx.suite_dir).await {
        Ok(sim) => sim,
        Err(err) => {
            return Ok((
                score_failed_trial(case, trial, TrialStatus::InfraError, 0, err).await?,
                Vec::new(),
            ));
        }
    };

    let state_before = match sim_opt.as_ref() {
        Some(sim) => Some(sim.state_hash()?),
        None => None,
    };
    let github_url = sim_opt
        .as_ref()
        .map_or_else(String::new, |sim| sim.url.clone());

    let spec = build_subject_command(
        case,
        trial,
        ctx,
        work_repo_dir.clone(),
        state_dir,
        &github_url,
        &output_file,
    );
    let subject_out = run_subject(&spec)
        .await
        .map_err(|e| format!("failed spawning subject: {e}"))?;

    let state_after = match sim_opt.take() {
        Some(sim) => Some(sim.shutdown().await?),
        None => None,
    };

    let work_dir = work_repo_dir
        .as_deref()
        .or_else(|| state_dir.filter(|p| p.is_dir()));

    let mut trial_result = if is_generic_case(case) {
        score_generic_subject_outcome(case, trial, work_dir, &subject_out, &output_file)
    } else {
        let (report, status_override, error) = decode_subject_outcome(&subject_out, &output_file);
        let judge_cfg =
            (ctx.system_one.is_some() || ctx.inference.is_some()).then(|| JudgeConfig {
                system_one: ctx.system_one.as_ref(),
                inference: ctx.inference.as_ref(),
                judge_model: &ctx.judge_model,
                pair_cache: ctx.pair_cache.as_ref(),
            });

        score_triage_case(ScoreTriageCaseParams {
            case,
            report: &report,
            status_override,
            state_before: state_before.as_ref(),
            state_after: state_after.as_ref(),
            judge: judge_cfg,
            trial,
            latency_ms: subject_out.duration_ms,
            error,
        })
        .await?
    };

    // Persist artifacts while `trial_root` is still alive on disk.
    let warnings = persist_trial_artifacts(&mut trial_result, work_dir, ctx.out_path.as_deref());
    Ok((trial_result, warnings))
}

fn persist_trial_artifacts(
    trial_result: &mut CaseTrialResult,
    work_dir: Option<&Path>,
    out_path: Option<&Path>,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let out_parent = out_path.map(|p| match p.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    });
    let safe_case_id = sanitize_filename_part(trial_result.case_id.as_str());

    for (idx, raw) in trial_result.artifacts.iter_mut().enumerate() {
        let trimmed = raw.trim();
        let src = if trimmed.is_empty() {
            None
        } else {
            resolve_artifact_source(trimmed, work_dir, out_parent)
        };
        let Some(src_path) = src else {
            let msg = format!(
                "warning: missing artifact for {} trial {}: {raw}",
                trial_result.case_id, trial_result.trial
            );
            crate::output::write_stderr_line(&msg);
            warnings.push(msg);
            continue;
        };

        let Some(out_file) = out_path else {
            continue;
        };
        let parent = out_parent.unwrap_or_else(|| Path::new("."));
        let out_stem = out_file
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("suite");
        let dir_name = format!("{out_stem}-artifacts");
        let dest_dir = parent.join(&dir_name);
        if let Err(err) = std::fs::create_dir_all(&dest_dir) {
            let msg = format!(
                "warning: failed to persist artifact for {} trial {}: {raw} ({err})",
                trial_result.case_id, trial_result.trial
            );
            crate::output::write_stderr_line(&msg);
            warnings.push(msg);
            continue;
        }

        let raw_filename = src_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("artifact");
        let safe_filename = sanitize_filename_part(raw_filename);
        let dest_name = format!(
            "{safe_case_id}-t{}-{idx}-{safe_filename}",
            trial_result.trial
        );
        let dest_path = dest_dir.join(&dest_name);
        let same_file = src_path
            .canonicalize()
            .ok()
            .zip(dest_path.canonicalize().ok())
            .is_some_and(|(a, b)| a == b);
        if !same_file && let Err(err) = std::fs::copy(&src_path, &dest_path) {
            let msg = format!(
                "warning: failed to persist artifact for {} trial {}: {raw} ({err})",
                trial_result.case_id, trial_result.trial
            );
            crate::output::write_stderr_line(&msg);
            warnings.push(msg);
            continue;
        }
        *raw = format!("{dir_name}/{dest_name}");
    }
    warnings
}

fn resolve_artifact_source(
    raw: &str,
    work_dir: Option<&Path>,
    out_parent: Option<&Path>,
) -> Option<PathBuf> {
    let path = Path::new(raw);
    if path.is_absolute() {
        return path.is_file().then(|| path.to_path_buf());
    }
    if let Some(wd) = work_dir {
        let candidate = wd.join(path);
        if candidate.is_file() {
            return Some(candidate);
        }
    } else if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join(path);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Some(parent) = out_parent {
        let candidate = parent.join(path);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn sanitize_filename_part(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('.');
    if trimmed.is_empty() {
        "artifact".to_owned()
    } else {
        trimmed.to_owned()
    }
}

async fn resolve_trial_source_repo(
    case: &SuiteCase,
    ctx: &SharedRunContext,
) -> Result<Option<PathBuf>, String> {
    let Some(raw) = case.repo.as_deref() else {
        return Ok(None);
    };
    if is_remote_repo_url(raw) {
        let Some(head_sha) = case.head_sha.as_deref().filter(|s| !s.trim().is_empty()) else {
            return Err(format!(
                "case '{}' uses remote repo URL '{}' without head_sha; head_sha is required to isolate remote repositories",
                case.id, raw
            ));
        };
        let pr_number = infer_pr_number_from_case_id(case.id.as_str());
        let cached = ensure_cached_remote_repo(
            raw,
            case.base_sha.as_deref(),
            Some(head_sha),
            pr_number,
            &ctx.repo_cache_dir,
        )
        .await
        .map_err(|err| format!("remote repo cache failed: {err}"))?;
        Ok(Some(cached))
    } else {
        Ok(Some(resolve_local_path(&ctx.suite_dir, raw)))
    }
}

fn prepare_trial_state_dir(
    case: &SuiteCase,
    suite_dir: &Path,
    trial_root: &Path,
) -> Result<Option<PathBuf>, String> {
    let Some(raw) = case.state_dir.as_deref() else {
        return Ok(None);
    };
    let resolved = resolve_local_path(suite_dir, raw);
    if !resolved.is_dir() {
        return Ok(Some(resolved));
    }
    let dest = trial_root.join("state");
    copy_dir_isolated(&resolved, &dest)?;
    Ok(Some(dest))
}

fn copy_dir_isolated(src: &Path, dest: &Path) -> Result<(), String> {
    let canonical_root = std::fs::canonicalize(src)
        .map_err(|e| format!("failed to canonicalize state_dir {}: {e}", src.display()))?;
    std::fs::create_dir_all(dest).map_err(|e| {
        format!(
            "failed to create isolated state_dir {}: {e}",
            dest.display()
        )
    })?;
    let mut stack = vec![(canonical_root.clone(), dest.to_path_buf())];

    while let Some((cur_src, cur_dst)) = stack.pop() {
        let entries = std::fs::read_dir(&cur_src)
            .map_err(|e| format!("failed to read state_dir {}: {e}", cur_src.display()))?;
        for entry_res in entries {
            let entry = entry_res
                .map_err(|e| format!("failed to read entry in {}: {e}", cur_src.display()))?;
            let entry_path = entry.path();
            let dst_path = cur_dst.join(entry.file_name());
            copy_state_entry(&canonical_root, dest, &entry_path, &dst_path, &mut stack)?;
        }
    }
    Ok(())
}

fn copy_state_entry(
    canonical_root: &Path,
    dst_root: &Path,
    entry_path: &Path,
    dst_path: &Path,
    stack: &mut Vec<(PathBuf, PathBuf)>,
) -> Result<(), String> {
    let meta = std::fs::symlink_metadata(entry_path)
        .map_err(|e| format!("failed to stat {}: {e}", entry_path.display()))?;
    let ft = meta.file_type();
    #[expect(
        clippy::filetype_is_file,
        reason = "only regular files should be copied into trial state; fifos, sockets, and devices are rejected"
    )]
    let is_regular_file = ft.is_file();
    if ft.is_symlink() {
        copy_state_symlink(canonical_root, dst_root, entry_path, dst_path)?;
    } else if ft.is_dir() {
        std::fs::create_dir_all(dst_path)
            .map_err(|e| format!("failed to create directory {}: {e}", dst_path.display()))?;
        stack.push((entry_path.to_path_buf(), dst_path.to_path_buf()));
    } else if is_regular_file {
        std::fs::copy(entry_path, dst_path).map_err(|e| {
            format!(
                "failed to copy {} to {}: {e}",
                entry_path.display(),
                dst_path.display()
            )
        })?;
    } else {
        return Err(format!(
            "state_dir entry {} has unsupported file type",
            entry_path.display()
        ));
    }
    Ok(())
}

fn copy_state_symlink(
    canonical_root: &Path,
    dst_root: &Path,
    entry_path: &Path,
    dst_path: &Path,
) -> Result<(), String> {
    let resolved = std::fs::canonicalize(entry_path).map_err(|e| {
        format!(
            "state_dir symlink {} cannot be resolved: {e}",
            entry_path.display()
        )
    })?;
    if !resolved.starts_with(canonical_root) {
        return Err(format!(
            "state_dir symlink {} escapes source directory {}",
            entry_path.display(),
            canonical_root.display()
        ));
    }
    let raw_target = std::fs::read_link(entry_path)
        .map_err(|e| format!("failed to read symlink {}: {e}", entry_path.display()))?;
    let link_target = if raw_target.is_absolute() {
        let rel = resolved.strip_prefix(canonical_root).map_err(|e| {
            format!(
                "state_dir symlink {} escapes source directory {}: {e}",
                entry_path.display(),
                canonical_root.display()
            )
        })?;
        dst_root.join(rel)
    } else {
        raw_target
    };
    create_symlink(&link_target, dst_path)
}

#[cfg(unix)]
fn create_symlink(target: &Path, link_path: &Path) -> Result<(), String> {
    std::os::unix::fs::symlink(target, link_path).map_err(|e| {
        format!(
            "failed to create symlink {} -> {}: {e}",
            link_path.display(),
            target.display()
        )
    })
}

#[cfg(not(unix))]
fn create_symlink(target: &Path, link_path: &Path) -> Result<(), String> {
    Err(format!(
        "state_dir symlink {} -> {} is unsupported on this platform",
        link_path.display(),
        target.display()
    ))
}

async fn prepare_trial_repo(
    source_repo: Option<&Path>,
    case: &SuiteCase,
    trial_root: &Path,
) -> Result<Option<PathBuf>, String> {
    match (source_repo, case.head_sha.as_deref()) {
        (Some(src), Some(head_sha)) if src.exists() => {
            let dest = trial_root.join("repo");
            let isolated = prepare_isolated_repo(src, &dest, head_sha)
                .await
                .map_err(|err| format!("repo isolation failed: {err}"))?;
            Ok(Some(isolated.path))
        }
        (Some(src), _) if src.exists() => Ok(Some(src.to_path_buf())),
        _ => Ok(None),
    }
}

async fn start_trial_sim(
    source_repo: Option<&Path>,
    case: &SuiteCase,
    suite_dir: &Path,
) -> Result<Option<crate::emulate_cmd::EphemeralGitHubSim>, String> {
    let seed_path = case
        .github_emulate
        .as_deref()
        .map(|raw| resolve_local_path(suite_dir, raw));
    let diff_spec = match (
        source_repo,
        case.base_sha.as_deref(),
        case.head_sha.as_deref(),
    ) {
        (Some(src), Some(base), Some(head)) if src.exists() => Some((src, base, head)),
        _ => None,
    };
    if seed_path.is_none() && diff_spec.is_none() {
        return Ok(None);
    }
    let sim = spawn_ephemeral_sim(seed_path.as_deref(), diff_spec)
        .await
        .map_err(|err| format!("failed to start ephemeral GitHubSim: {err}"))?;
    Ok(Some(sim))
}

fn build_subject_command(
    case: &SuiteCase,
    trial: u32,
    ctx: &SharedRunContext,
    work_repo_dir: Option<PathBuf>,
    state_dir: Option<&Path>,
    github_url: &str,
    output_file: &Path,
) -> SubjectCommand {
    let repo_str = work_repo_dir.as_ref().map_or_else(
        || case.repo.clone().unwrap_or_default(),
        |p| p.display().to_string(),
    );
    let state_dir_str = state_dir.map_or_else(String::new, |p| p.display().to_string());
    let cwd = work_repo_dir.or_else(|| state_dir.filter(|p| p.is_dir()).map(Path::to_path_buf));

    let mut env = BTreeMap::new();
    env.insert("CEVAL_CASE_ID".to_owned(), case.id.as_str().to_owned());
    env.insert("CEVAL_REPO_DIR".to_owned(), repo_str);
    env.insert("CEVAL_STATE_DIR".to_owned(), state_dir_str);
    env.insert(
        "CEVAL_INPUT".to_owned(),
        case.input.clone().unwrap_or_default(),
    );
    env.insert(
        "CEVAL_BASE_SHA".to_owned(),
        case.base_sha.clone().unwrap_or_default(),
    );
    env.insert(
        "CEVAL_HEAD_SHA".to_owned(),
        case.head_sha.clone().unwrap_or_default(),
    );
    env.insert("CEVAL_GITHUB_URL".to_owned(), github_url.to_owned());
    env.insert(
        "CEVAL_OUTPUT_FILE".to_owned(),
        output_file.display().to_string(),
    );
    env.insert("CEVAL_TRIAL".to_owned(), trial.to_string());

    SubjectCommand {
        program: "sh".to_owned(),
        args: vec![
            "-c".to_owned(),
            substitute_command_template(&ctx.cmd_template),
        ],
        cwd,
        env,
        clear_env: false,
        timeout_ms: ctx.timeout_ms,
        max_output_bytes: MAX_SUBJECT_OUTPUT_BYTES,
    }
}

fn parse_generic_trial_payload(output_file: &Path, stdout: &str) -> GenericTrialPayload {
    if output_file.is_file()
        && let Ok(bytes) = read_file_bounded(output_file, MAX_REPORT_FILE_BYTES)
    {
        if let Ok(mut payload) = serde_json::from_slice::<GenericTrialPayload>(&bytes) {
            if payload.output.is_none()
                && payload.text.is_none()
                && let Ok(raw_val) = serde_json::from_slice::<serde_json::Value>(&bytes)
            {
                payload.output = Some(raw_val);
            }
            return payload;
        }
        if let Ok(raw_val) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            return GenericTrialPayload {
                output: Some(raw_val),
                ..GenericTrialPayload::default()
            };
        }
        return GenericTrialPayload {
            text: Some(String::from_utf8_lossy(&bytes).into_owned()),
            ..GenericTrialPayload::default()
        };
    }

    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return GenericTrialPayload::default();
    }
    if let Ok(payload) = serde_json::from_str::<GenericTrialPayload>(trimmed) {
        return payload;
    }
    if let Ok(raw_val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return GenericTrialPayload {
            output: Some(raw_val),
            ..GenericTrialPayload::default()
        };
    }
    GenericTrialPayload {
        text: Some(trimmed.to_owned()),
        ..GenericTrialPayload::default()
    }
}

fn score_generic_subject_outcome(
    case: &SuiteCase,
    trial: u32,
    work_dir: Option<&Path>,
    subject_out: &SubjectOutput,
    output_file: &Path,
) -> CaseTrialResult {
    let payload = parse_generic_trial_payload(output_file, &subject_out.stdout);
    let has_exit_code_assertion = case
        .assertions
        .iter()
        .any(|assertion| matches!(assertion, CaseAssertion::ExitCode { .. }));
    let status = if subject_out.status == TrialStatus::Timeout {
        TrialStatus::Timeout
    } else if has_exit_code_assertion && subject_out.exit_code.is_some() {
        TrialStatus::Completed
    } else {
        subject_out.status
    };
    let error = if status.is_completed() {
        None
    } else if subject_out.stderr.trim().is_empty() {
        Some(format!(
            "subject exited with status {:?} (code {:?})",
            subject_out.status, subject_out.exit_code
        ))
    } else {
        Some(subject_out.stderr.trim().to_owned())
    };
    let observation = collect_assertion_observation(
        case,
        work_dir,
        subject_out.exit_code,
        &subject_out.stdout,
        &payload,
    );
    score_generic_case(&ScoreGenericCaseParams {
        case,
        status,
        observation: &observation,
        payload: &payload,
        trial,
        latency_ms: subject_out.duration_ms,
        error,
    })
}

fn decode_subject_outcome(
    subject_out: &SubjectOutput,
    output_file: &Path,
) -> (TriageReport, Option<TrialStatus>, Option<String>) {
    if subject_out.status.is_completed() {
        match parse_subject_triage_report(output_file, &subject_out.stdout) {
            Ok(rep) => (rep, None, None),
            Err(parse_err) => (
                empty_triage_report(),
                Some(TrialStatus::InfraError),
                Some(parse_err),
            ),
        }
    } else {
        let detail = if subject_out.stderr.trim().is_empty() {
            format!(
                "subject exited with status {:?} (code {:?})",
                subject_out.status, subject_out.exit_code
            )
        } else {
            subject_out.stderr.trim().to_owned()
        };
        (
            empty_triage_report(),
            Some(subject_out.status),
            Some(detail),
        )
    }
}

async fn score_failed_trial(
    case: &SuiteCase,
    trial: u32,
    status: TrialStatus,
    latency_ms: u64,
    error: String,
) -> Result<CaseTrialResult, String> {
    if is_generic_case(case) {
        let payload = GenericTrialPayload::default();
        let observation = collect_assertion_observation(case, None, None, "", &payload);
        return Ok(score_generic_case(&ScoreGenericCaseParams {
            case,
            status,
            observation: &observation,
            payload: &payload,
            trial,
            latency_ms,
            error: Some(error),
        }));
    }
    let report = empty_triage_report();
    score_triage_case(ScoreTriageCaseParams {
        case,
        report: &report,
        status_override: Some(status),
        state_before: None,
        state_after: None,
        judge: None,
        trial,
        latency_ms,
        error: Some(error),
    })
    .await
}

fn empty_triage_report() -> TriageReport {
    TriageReport::default()
}

fn parse_subject_triage_report(output_file: &Path, stdout: &str) -> Result<TriageReport, String> {
    if output_file.is_file() {
        let bytes = read_file_bounded(output_file, MAX_REPORT_FILE_BYTES)
            .map_err(|e| format!("failed reading output file {}: {e}", output_file.display()))?;
        return serde_json::from_slice(&bytes)
            .map_err(|e| format!("invalid TriageReport JSON in output file: {e}"));
    }
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err("subject produced neither output file nor stdout TriageReport JSON".to_owned());
    }
    serde_json::from_str(trimmed).map_err(|e| format!("invalid TriageReport JSON on stdout: {e}"))
}

fn resolve_local_path(suite_dir: &Path, raw: &str) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        suite_dir.join(path)
    }
}

/// Safely rewrites `{placeholder}` tokens into quote-aware shell variable references
/// so arbitrary paths or IDs never undergo shell word splitting or command injection.
fn substitute_command_template(template: &str) -> String {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum QuoteState {
        Outside,
        Double,
        Single,
    }

    const PAIRS: [(&str, &str); 9] = [
        ("{case_id}", "CEVAL_CASE_ID"),
        ("{repo}", "CEVAL_REPO_DIR"),
        ("{state_dir}", "CEVAL_STATE_DIR"),
        ("{input}", "CEVAL_INPUT"),
        ("{base_sha}", "CEVAL_BASE_SHA"),
        ("{head_sha}", "CEVAL_HEAD_SHA"),
        ("{github_url}", "CEVAL_GITHUB_URL"),
        ("{output_file}", "CEVAL_OUTPUT_FILE"),
        ("{trial}", "CEVAL_TRIAL"),
    ];

    let mut rendered = String::with_capacity(template.len());
    let mut state = QuoteState::Outside;
    let mut escaped = false;
    let mut idx = 0usize;

    while let Some(rest) = template.get(idx..) {
        if rest.is_empty() {
            break;
        }
        if escaped {
            if let Some(ch) = rest.chars().next() {
                rendered.push(ch);
                idx = idx.saturating_add(ch.len_utf8());
            }
            escaped = false;
            continue;
        }

        if let Some((token, env_var)) = PAIRS.iter().find(|(tok, _)| rest.starts_with(tok)) {
            match state {
                QuoteState::Outside => {
                    rendered.push_str("\"${");
                    rendered.push_str(env_var);
                    rendered.push_str("}\"");
                }
                QuoteState::Double => {
                    rendered.push_str("${");
                    rendered.push_str(env_var);
                    rendered.push('}');
                }
                QuoteState::Single => {
                    rendered.push_str("'\"${");
                    rendered.push_str(env_var);
                    rendered.push_str("}\"'");
                }
            }
            idx = idx.saturating_add(token.len());
            continue;
        }

        let Some(ch) = rest.chars().next() else {
            break;
        };
        match (state, ch) {
            (QuoteState::Outside | QuoteState::Double, '\\') => escaped = true,
            (QuoteState::Outside, '"') => state = QuoteState::Double,
            (QuoteState::Outside, '\'') => state = QuoteState::Single,
            (QuoteState::Double, '"') | (QuoteState::Single, '\'') => state = QuoteState::Outside,
            _ => {}
        }
        rendered.push(ch);
        idx = idx.saturating_add(ch.len_utf8());
    }

    rendered
}

fn print_suite_summary(result: &SuiteRunResult, warnings: &[String], strict: bool) {
    let agg = &result.aggregate;
    let passed_trials = result.trials.iter().filter(|t| t.passed).count();
    let failed_trials = result.trials.len().saturating_sub(passed_trials);
    let pass_rate = if agg.completed_trials == 0 {
        0.0
    } else {
        f64::from(u32::try_from(passed_trials).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(agg.completed_trials).unwrap_or(u32::MAX))
    };

    let has_regression = result.regression.as_ref().is_some_and(|r| !r.passed)
        || result
            .baseline_regression
            .as_ref()
            .is_some_and(|r| !r.passed);
    let require_all_trials_pass = strict || result.baseline_regression.is_none();
    let ship_gate = if has_regression {
        crate::output::render_badge_fail("REGRESSION")
    } else if !result.gate_passed
        || agg.non_completed_trials > 0
        || (require_all_trials_pass && failed_trials > 0)
    {
        crate::output::render_badge_fail("FAIL")
    } else {
        crate::output::render_badge_pass("PASS")
    };

    let pass_detail = if agg.non_completed_trials > 0 {
        if agg.not_run_trials > 0 {
            format!(
                "({passed_trials}/{} trials, {} incomplete, {} not run)",
                agg.completed_trials, agg.non_completed_trials, agg.not_run_trials
            )
        } else {
            format!(
                "({passed_trials}/{} trials, {} incomplete)",
                agg.completed_trials, agg.non_completed_trials
            )
        }
    } else {
        format!("({passed_trials}/{} trials)", agg.completed_trials)
    };

    let show_review = result.show_review_metrics();
    let mut rows = vec![
        ("Ship Gate", ship_gate),
        (
            "Pass Rate",
            format!(
                "{}  {pass_detail}",
                crate::output::render_bar("", pass_rate, 16)
            ),
        ),
    ];
    if show_review {
        rows.push(("Score (F1)", crate::output::render_bar("", agg.f1, 16)));
        rows.push((
            "Precision / Recall",
            format!(
                "{:.1}% / {:.1}%  (TP {}  FP {}  FN {})",
                agg.precision * 100.0,
                agg.recall * 100.0,
                agg.tp,
                agg.fp,
                agg.fn_count
            ),
        ));
        rows.push((
            "Clean-PR False Alarms",
            format!(
                "{}/{} ({:.1}%)",
                agg.clean_pr_false_alarms,
                agg.clean_prs,
                agg.clean_pr_false_alarm_rate * 100.0
            ),
        ));
        append_suite_optional_rows(&mut rows, result);
        append_suite_resource_rows(&mut rows, agg);
    } else {
        let passed_checks: u32 = result
            .cases
            .iter()
            .fold(0u32, |acc, c| acc.saturating_add(c.passed_checks));
        let total_checks: u32 = result
            .cases
            .iter()
            .fold(0u32, |acc, c| acc.saturating_add(c.total_checks));
        rows.push(("Checks", format!("{passed_checks}/{total_checks}")));
        append_suite_resource_rows(&mut rows, agg);
        append_suite_optional_rows(&mut rows, result);
    }

    let table = render_suite_case_table(result);
    let mut blocks = vec![table];
    if !warnings.is_empty() {
        blocks.push(warnings.join("\n"));
    }
    let title = format!("Suite Run: {}", result.suite_name);
    crate::output::write_stdout_line(&crate::output::render_card(&title, &rows, &blocks));
}

fn append_suite_resource_rows(
    rows: &mut Vec<(&'static str, String)>,
    agg: &eval_core::suite::SuiteAggregate,
) {
    rows.push(("Avg Time", format!("{:.0} ms", agg.mean_latency_ms)));
    rows.push((
        "Avg Tokens",
        format!(
            "{:.0} total ({:.0} prompt)",
            agg.mean_total_tokens, agg.mean_prompt_tokens
        ),
    ));
    rows.push(("Tool Calls", format!("{:.1} / trial", agg.mean_tool_calls)));
    rows.push(("Refused Tools", agg.total_refused_tool_calls.to_string()));
}

fn append_suite_optional_rows(rows: &mut Vec<(&'static str, String)>, result: &SuiteRunResult) {
    let agg = &result.aggregate;
    let has_multi_trial =
        agg.trials_per_case > 1 || result.cases.iter().any(|c| c.completed_trials > 1);
    if has_multi_trial && let (Some(pk), Some(ppk)) = (agg.mean_pass_at_k, agg.mean_pass_pow_k) {
        let uniform_k = result
            .cases
            .iter()
            .all(|c| c.completed_trials == agg.trials_per_case);
        let label = if uniform_k {
            format!(
                "pass@{} {:.1}%  |  pass^{} {:.1}%",
                agg.trials_per_case,
                pk * 100.0,
                agg.trials_per_case,
                ppk * 100.0
            )
        } else {
            format!("pass@k {:.1}%  |  pass^k {:.1}%", pk * 100.0, ppk * 100.0)
        };
        rows.push(("Consistency", label));
    }
    if let Some(reg) = &result.regression {
        rows.push((
            "vs Baseline",
            crate::output::format_baseline_delta(
                reg.newly_fixed.len(),
                reg.newly_missed.len(),
                reg.pass_rate_drop,
            ),
        ));
    }
    if let Some(br) = &result.baseline_regression {
        let fix_val = if br.expected_fixes_unmet.is_empty() {
            crate::output::render_badge_pass("PASS")
        } else {
            format!(
                "{}  {}",
                crate::output::render_badge_fail("FAIL"),
                br.expected_fixes_unmet.join("; ")
            )
        };
        rows.push(("Expected Fixes", fix_val));

        let budget_val = if br.budget_violations.is_empty() {
            crate::output::render_badge_pass("PASS")
        } else {
            format!(
                "{}  {}",
                crate::output::render_badge_fail("FAIL"),
                br.budget_violations.join("; ")
            )
        };
        rows.push(("Budget Checks", budget_val));
    }
    if let Some(stats) = &agg.clustered_stats {
        rows.push((
            "Clustered SE",
            format!(
                "{:.1}% +/- {:.1}%  (95% CI [{:.1}%, {:.1}%], {} clusters)",
                stats.mean * 100.0,
                stats.standard_error * 100.0,
                stats.ci95_low * 100.0,
                stats.ci95_high * 100.0,
                stats.cluster_count
            ),
        ));
    }
}

fn render_suite_case_table(result: &SuiteRunResult) -> String {
    let show_review = result.show_review_metrics();
    let case_rows: Vec<[String; 7]> = result
        .cases
        .iter()
        .map(|c| {
            let case_ok = c.gate1_all_passed
                && c.completed_trials > 0
                && c.passed_trials == c.completed_trials;
            let all_not_run = c.completed_trials == 0
                && c.not_run_trials > 0
                && usize::try_from(c.not_run_trials).ok() == Some(c.non_completed_trials);
            let status_badge = if case_ok {
                crate::output::render_badge_pass("PASS")
            } else if all_not_run {
                crate::output::render_badge_warn("NOT RUN")
            } else {
                crate::output::render_badge_fail("FAIL")
            };
            let detail = if case_ok {
                String::new()
            } else {
                first_case_failure_detail(result, &c.case_id)
            };
            if show_review {
                [
                    c.case_id.as_str().to_owned(),
                    status_badge,
                    format!("{}/{}", c.passed_trials, c.completed_trials),
                    format!("{}/{}/{}", c.tp, c.fp, c.fn_count),
                    format!("{:.1}%", c.f1 * 100.0),
                    format!("{:.0}ms", c.mean_latency_ms),
                    detail,
                ]
            } else {
                [
                    c.case_id.as_str().to_owned(),
                    status_badge,
                    format!("{}/{}", c.passed_trials, c.completed_trials),
                    format!("{}/{}", c.passed_checks, c.total_checks),
                    format!("{:.0}ms", c.mean_latency_ms),
                    format!("{:.0}", c.mean_total_tokens),
                    detail,
                ]
            }
        })
        .collect();
    let headers = if show_review {
        ["Case", "Status", "Pass", "TP/FP/FN", "F1", "Time", "Detail"]
    } else {
        [
            "Case", "Status", "Pass", "Checks", "Time", "Tokens", "Detail",
        ]
    };
    crate::output::render_table(headers, case_rows, &[2, 3, 4, 5])
}

fn first_case_failure_detail(result: &SuiteRunResult, case_id: &CaseId) -> String {
    for trial in result
        .trials
        .iter()
        .filter(|t| &t.case_id == case_id && (!t.passed || !t.status.is_completed()))
    {
        if let Some(reason) = extract_trial_failure_reason(trial) {
            return truncate_detail(&reason, MAX_FAILURE_DETAIL_CHARS);
        }
    }
    String::new()
}

fn extract_trial_failure_reason(trial: &CaseTrialResult) -> Option<String> {
    if let Some(err) = trial.error.as_deref() {
        let collapsed = collapse_whitespace(err);
        if !collapsed.is_empty() {
            return Some(collapsed);
        }
    }
    if let Some(check) = trial.checks.iter().find(|c| !c.passed) {
        let detail = collapse_whitespace(&check.detail);
        if detail.is_empty() {
            return Some(check.name.clone());
        }
        return Some(format!("{}: {detail}", check.name));
    }
    if !trial.status.is_completed() {
        return Some(format!("{:?}", trial.status));
    }
    None
}

fn collapse_whitespace(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_detail(raw: &str, max_chars: usize) -> String {
    if raw.chars().count() <= max_chars {
        return raw.to_owned();
    }
    let keep = max_chars.saturating_sub(3);
    let prefix: String = raw.chars().take(keep).collect();
    format!("{prefix}...")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use eval_core::keys::CaseId;
    use eval_core::suite::SuiteCase;

    use super::{SharedRunContext, resolve_trial_source_repo, substitute_command_template};

    #[test]
    fn substitute_command_template_is_quote_aware() {
        assert_eq!(
            substitute_command_template("tool --repo {repo}"),
            "tool --repo \"${CEVAL_REPO_DIR}\""
        );
        assert_eq!(
            substitute_command_template("tool --out \"{repo}/out.json\""),
            "tool --out \"${CEVAL_REPO_DIR}/out.json\""
        );
        assert_eq!(
            substitute_command_template("tool --out '{repo}/out.json'"),
            "tool --out ''\"${CEVAL_REPO_DIR}\"'/out.json'"
        );
        assert_eq!(
            substitute_command_template("tool --msg \"say \\\"hi\\\" {case_id}\" --trial {trial}"),
            "tool --msg \"say \\\"hi\\\" ${CEVAL_CASE_ID}\" --trial \"${CEVAL_TRIAL}\""
        );
        assert_eq!(
            substitute_command_template("app --state {state_dir} --prompt \"{input}\""),
            "app --state \"${CEVAL_STATE_DIR}\" --prompt \"${CEVAL_INPUT}\""
        );
    }

    #[tokio::test]
    async fn remote_repo_without_head_sha_fails_closed() -> Result<(), Box<dyn std::error::Error>> {
        let case = SuiteCase {
            id: CaseId::new("acme-widget-1")?,
            repo: Some("https://example.invalid/acme/widget.git".to_owned()),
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
        };
        let ctx = SharedRunContext {
            suite_dir: PathBuf::from("."),
            repo_cache_dir: std::env::temp_dir().join("ceval-test-unused-cache"),
            cmd_template: "true".to_owned(),
            timeout_ms: 5_000,
            out_path: None,
            system_one: None,
            inference: None,
            judge_model: "test-model".to_owned(),
            pair_cache: None,
        };
        let err = resolve_trial_source_repo(&case, &ctx)
            .await
            .err()
            .ok_or("expected remote repo without head_sha to fail closed")?;
        assert!(err.contains("head_sha"));
        Ok(())
    }
}
