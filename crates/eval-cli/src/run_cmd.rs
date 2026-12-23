//! `ceval run`: stateless single-shot suite runner treating `--cmd` as an opaque
//! black-box subject with isolated git checkouts, ephemeral `GitHubSim` instances,
//! Gate 1/2/3 scoring, and regression-budget gating.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Args;
use eval_core::grade::{RegressionBudget, TrialStatus};
use eval_core::suite::{CaseTrialResult, SuiteCase, SuiteRunResult, aggregate_suite_results};
use eval_drivers::git_pack::{
    ensure_cached_remote_repo, infer_pr_number_from_case_id, is_remote_repo_url,
    prepare_isolated_repo,
};
use eval_drivers::inference::InferenceClient;
use eval_drivers::martian::TriageReport;
use eval_drivers::pair_cache::PairCache;
use eval_drivers::store::{atomic_write_file, read_file_bounded};
use eval_drivers::subject::{SubjectCommand, run_subject};
use eval_drivers::suite::{
    JudgeConfig, MAX_SUITE_FILE_BYTES, ScoreTriageCaseParams, load_suite_manifest,
    score_triage_case,
};
use eval_drivers::system_one::SystemOneClient;
use tempfile::TempDir;
use tokio::sync::Semaphore;

use crate::emulate_cmd::spawn_ephemeral_sim;
use crate::score_cmd::{
    DEFAULT_JUDGE_MODEL, JudgeProviderArg, build_judge_client_opts, build_system_one_client_opts,
};

const MAX_SUBJECT_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_REPORT_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// CLI arguments for `ceval run`.
#[derive(Debug, Args)]
pub(crate) struct RunArgs {
    /// Path to a stateless suite manifest (JSON or TOML).
    pub suite: PathBuf,
    /// Opaque single-shot shell command for the subject under evaluation.
    #[arg(long)]
    pub cmd: String,
    /// Number of independent trials per case.
    #[arg(long, default_value_t = 1)]
    pub trials: u32,
    /// Maximum number of concurrent case-trial executions.
    #[arg(long, default_value_t = 2)]
    pub concurrency: usize,
    /// Per-trial subject timeout in seconds.
    #[arg(long, default_value_t = 300)]
    pub timeout_secs: u64,
    /// Optional path to write the complete `SuiteRunResult` JSON artifact.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Optional previous `SuiteRunResult` JSON file for regression-budget gating.
    #[arg(long)]
    pub baseline: Option<PathBuf>,
    /// Maximum newly-missed cases allowed when `--baseline` is provided.
    #[arg(long, default_value_t = 0)]
    pub max_miss: usize,
    /// Maximum aggregate pass-rate drop (0.0..=1.0) allowed when `--baseline` is provided.
    #[arg(long, default_value_t = 0.02)]
    pub max_drop: f64,
    /// Exit non-zero if any trial fails a Gate 1 check, misses a golden finding, or fails closed.
    #[arg(long)]
    pub strict: bool,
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
    let manifest = load_suite_manifest(&args.suite)?;
    let baseline_passed = load_baseline_passing_ids(args.baseline.as_deref())?;
    let ctx = Arc::new(build_run_context(args)?);

    let trial_results = run_all_trials(&manifest.cases, args.trials, args.concurrency, ctx).await?;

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

    let result = aggregate_suite_results(
        suite_name,
        args.cmd.clone(),
        &manifest,
        trial_results,
        args.trials,
        baseline_passed.as_deref(),
        baseline_passed.as_ref().map(|_| &budget),
    )
    .map_err(|e| e.to_string())?;

    if let Some(out_path) = &args.out {
        let bytes = serde_json::to_vec_pretty(&result).map_err(|e| e.to_string())?;
        atomic_write_file(out_path, &bytes).map_err(|e| e.to_string())?;
    }

    if args.json {
        let rendered = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
        println!("{rendered}");
    } else {
        print_suite_summary(&result);
    }

    enforce_run_gates(&result, args.strict)
}

fn validate_run_args(args: &RunArgs) -> Result<(), String> {
    if args.trials == 0 {
        return Err("--trials must be >= 1".to_owned());
    }
    if args.concurrency == 0 {
        return Err("--concurrency must be >= 1".to_owned());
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
    Ok(())
}

fn load_baseline_passing_ids(
    baseline: Option<&Path>,
) -> Result<Option<Vec<eval_core::keys::CaseId>>, String> {
    let Some(base_path) = baseline else {
        return Ok(None);
    };
    let bytes = read_file_bounded(base_path, MAX_SUITE_FILE_BYTES).map_err(|e| e.to_string())?;
    let prev: SuiteRunResult = serde_json::from_slice(&bytes)
        .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
    Ok(Some(prev.passing_case_ids()))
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

async fn run_all_trials(
    cases: &[SuiteCase],
    trials: u32,
    concurrency: usize,
    ctx: Arc<SharedRunContext>,
) -> Result<Vec<CaseTrialResult>, String> {
    let sem = Arc::new(Semaphore::new(concurrency));
    let mut handles = Vec::with_capacity(
        cases
            .len()
            .saturating_mul(usize::try_from(trials).unwrap_or(1)),
    );

    for case in cases {
        for trial in 1..=trials {
            let permit = Arc::clone(&sem)
                .acquire_owned()
                .await
                .map_err(|e| format!("concurrency semaphore closed: {e}"))?;
            let case_clone = case.clone();
            let ctx_clone = Arc::clone(&ctx);
            handles.push(tokio::spawn(async move {
                let _permit = permit;
                execute_single_trial(&case_clone, trial, &ctx_clone).await
            }));
        }
    }

    let mut trial_results = Vec::with_capacity(handles.len());
    for handle in handles {
        let res = handle
            .await
            .map_err(|e| format!("trial task panicked or cancelled: {e}"))??;
        trial_results.push(res);
    }
    Ok(trial_results)
}

fn enforce_run_gates(result: &SuiteRunResult, strict: bool) -> Result<(), String> {
    if !result.gate_passed {
        return Err("suite regression budget gate failed".to_owned());
    }
    if strict {
        if result.aggregate.non_completed_trials > 0 {
            return Err(format!(
                "strict mode failed closed: {} trial(s) did not complete",
                result.aggregate.non_completed_trials
            ));
        }
        let failed_trials = result.trials.iter().filter(|t| !t.passed).count();
        if failed_trials > 0 {
            return Err(format!(
                "strict mode failed: {failed_trials} trial(s) did not pass"
            ));
        }
    }
    Ok(())
}

async fn execute_single_trial(
    case: &SuiteCase,
    trial: u32,
    ctx: &SharedRunContext,
) -> Result<CaseTrialResult, String> {
    let trial_dir = TempDir::new().map_err(|e| format!("failed to create trial temp dir: {e}"))?;
    let output_file = trial_dir.path().join("triage-report.json");
    let source_repo = match resolve_trial_source_repo(case, ctx).await {
        Ok(repo) => repo,
        Err(err) => {
            return score_failed_trial(case, trial, TrialStatus::InfraError, 0, err).await;
        }
    };

    let work_repo_dir =
        match prepare_trial_repo(source_repo.as_deref(), case, trial_dir.path()).await {
            Ok(dir) => dir,
            Err(err) => {
                return score_failed_trial(case, trial, TrialStatus::InfraError, 0, err).await;
            }
        };

    let mut sim_opt = match start_trial_sim(source_repo.as_deref(), case, &ctx.suite_dir).await {
        Ok(sim) => sim,
        Err(err) => {
            return score_failed_trial(case, trial, TrialStatus::InfraError, 0, err).await;
        }
    };

    let state_before = match sim_opt.as_ref() {
        Some(sim) => Some(sim.state_hash()?),
        None => None,
    };
    let github_url = sim_opt
        .as_ref()
        .map_or_else(String::new, |sim| sim.url.clone());

    let spec = build_subject_command(case, trial, ctx, work_repo_dir, &github_url, &output_file);
    let subject_out = run_subject(&spec)
        .await
        .map_err(|e| format!("failed spawning subject: {e}"))?;

    let state_after = match sim_opt.take() {
        Some(sim) => Some(sim.shutdown().await?),
        None => None,
    };

    let (report, status_override, error) = decode_subject_outcome(&subject_out, &output_file);
    let judge_cfg = if ctx.system_one.is_some() || ctx.inference.is_some() {
        Some(JudgeConfig {
            system_one: ctx.system_one.as_ref(),
            inference: ctx.inference.as_ref(),
            judge_model: &ctx.judge_model,
            pair_cache: ctx.pair_cache.as_ref(),
        })
    } else {
        None
    };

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
    .await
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
    github_url: &str,
    output_file: &Path,
) -> SubjectCommand {
    let repo_str = work_repo_dir.as_ref().map_or_else(
        || case.repo.clone().unwrap_or_default(),
        |p| p.display().to_string(),
    );
    let mut env = BTreeMap::new();
    env.insert("CEVAL_CASE_ID".to_owned(), case.id.as_str().to_owned());
    env.insert("CEVAL_REPO_DIR".to_owned(), repo_str);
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
        cwd: work_repo_dir,
        env,
        clear_env: false,
        timeout_ms: ctx.timeout_ms,
        max_output_bytes: MAX_SUBJECT_OUTPUT_BYTES,
    }
}

fn decode_subject_outcome(
    subject_out: &eval_drivers::subject::SubjectOutput,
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
    TriageReport {
        blocking: false,
        outcome: None,
        summary: None,
        verification_status: None,
        failed_analyzers: Vec::new(),
        findings: Vec::new(),
    }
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

    const PAIRS: [(&str, &str); 7] = [
        ("{case_id}", "CEVAL_CASE_ID"),
        ("{repo}", "CEVAL_REPO_DIR"),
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

    while idx < template.len() {
        let rest = &template[idx..];
        if escaped {
            if let Some(ch) = rest.chars().next() {
                rendered.push(ch);
                idx += ch.len_utf8();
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
            idx += token.len();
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
        idx += ch.len_utf8();
    }

    rendered
}

fn print_suite_summary(result: &SuiteRunResult) {
    let agg = &result.aggregate;
    let passed_trials = result.trials.iter().filter(|t| t.passed).count();
    let failed_trials = result.trials.len().saturating_sub(passed_trials);
    let pass_rate = if agg.completed_trials == 0 {
        0.0
    } else {
        f64::from(u32::try_from(passed_trials).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(agg.completed_trials).unwrap_or(u32::MAX))
    };

    let has_regression = result.regression.as_ref().is_some_and(|r| !r.passed);
    let ship_gate = if has_regression {
        crate::output::render_badge_fail("REGRESSION")
    } else if !result.gate_passed || agg.non_completed_trials > 0 || failed_trials > 0 {
        crate::output::render_badge_fail("FAIL")
    } else {
        crate::output::render_badge_pass("PASS")
    };

    let pass_detail = if agg.non_completed_trials > 0 {
        format!(
            "({passed_trials}/{} trials, {} incomplete)",
            agg.completed_trials, agg.non_completed_trials
        )
    } else {
        format!("({passed_trials}/{} trials)", agg.completed_trials)
    };

    let mut rows = vec![
        ("Ship Gate", ship_gate),
        (
            "Pass Rate",
            format!(
                "{}  {pass_detail}",
                crate::output::render_bar("", pass_rate, 16)
            ),
        ),
        ("Score (F1)", crate::output::render_bar("", agg.f1, 16)),
        (
            "Precision / Recall",
            format!(
                "{:.1}% / {:.1}%  (TP {}  FP {}  FN {})",
                agg.precision * 100.0,
                agg.recall * 100.0,
                agg.tp,
                agg.fp,
                agg.fn_count
            ),
        ),
        (
            "Clean-PR False Alarms",
            format!(
                "{}/{} ({:.1}%)",
                agg.clean_pr_false_alarms,
                agg.clean_prs,
                agg.clean_pr_false_alarm_rate * 100.0
            ),
        ),
    ];
    if agg.trials_per_case > 1
        && let (Some(pk), Some(ppk)) = (agg.mean_pass_at_k, agg.mean_pass_pow_k)
    {
        rows.push((
            "Consistency",
            format!(
                "pass@{} {:.1}%  |  pass^{} {:.1}%",
                agg.trials_per_case,
                pk * 100.0,
                agg.trials_per_case,
                ppk * 100.0
            ),
        ));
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
    rows.push(("Avg Time", format!("{:.0} ms", agg.mean_latency_ms)));

    let table = render_suite_case_table(result);
    let title = format!("Suite Run: {}", result.suite_name);
    println!("{}", crate::output::render_card(&title, &rows, &[table]));
}

fn render_suite_case_table(result: &SuiteRunResult) -> String {
    let case_rows: Vec<[String; 6]> = result
        .cases
        .iter()
        .map(|c| {
            let case_ok = c.gate1_all_passed
                && c.completed_trials > 0
                && c.passed_trials == c.completed_trials;
            let status_badge = if case_ok {
                crate::output::render_badge_pass("PASS")
            } else {
                crate::output::render_badge_fail("FAIL")
            };
            [
                c.case_id.as_str().to_owned(),
                status_badge,
                format!("{}/{}", c.passed_trials, c.completed_trials),
                format!("{}/{}/{}", c.tp, c.fp, c.fn_count),
                format!("{:.1}%", c.f1 * 100.0),
                format!("{:.0}ms", c.mean_latency_ms),
            ]
        })
        .collect();
    crate::output::render_table(
        ["Case", "Status", "Pass", "TP/FP/FN", "F1", "Time"],
        case_rows,
        &[2, 3, 4, 5],
    )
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
        };
        let ctx = SharedRunContext {
            suite_dir: PathBuf::from("."),
            repo_cache_dir: std::env::temp_dir().join("ceval-test-unused-cache"),
            cmd_template: "true".to_owned(),
            timeout_ms: 5_000,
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
