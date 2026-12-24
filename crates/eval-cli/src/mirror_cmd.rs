//! `ceval mirror`: dry-run-by-default GitHub `SaaS` mirror planner enforcing
//! `--apply --org <sandbox> --confirm-sandbox-org`, `#1..#M` remapping, and `@mention` neutralization.

use std::path::PathBuf;

use clap::Args;
use eval_drivers::mirror::{MirrorOptions, MirrorPlan, plan_mirror};
use eval_drivers::store::{atomic_write_file, read_file_bounded};
use eval_sim::config::load_config_auto;

/// CLI arguments for `ceval mirror`.
#[derive(Debug, Args)]
pub(crate) struct MirrorArgs {
    /// YAML or JSON emulate seed file to plan mirroring for.
    pub seed: Option<PathBuf>,
    /// Alternative flag for the seed/config file path.
    #[arg(long = "config")]
    pub config: Option<PathBuf>,
    /// Explicitly request dry-run mode (default behavior when `--apply` is omitted).
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
    /// Authorize guarded apply plan (requires `--confirm-sandbox-org` matching `--org`).
    #[arg(long, default_value_t = false)]
    pub apply: bool,
    /// Target sandbox organization name.
    #[arg(long, default_value = "corbits-eval-sandbox")]
    pub org: String,
    /// Safety confirmation that must exactly equal `--org` when `--apply` is set.
    #[arg(long)]
    pub confirm_sandbox_org: Option<String>,
    /// Optional output path to write the mirror plan JSON atomically.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

const MAX_MIRROR_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

/// Executes `ceval mirror`.
///
/// # Errors
/// Returns an error if config loading fails or apply safety guards reject the request.
pub(crate) fn run(args: &MirrorArgs) -> Result<(), String> {
    if args.dry_run && args.apply {
        return Err("cannot pass both --dry-run and --apply".to_owned());
    }
    let path =
        args.seed.as_ref().or(args.config.as_ref()).ok_or_else(|| {
            "missing seed file: pass <seed.yaml> or --config <seed.yaml>".to_owned()
        })?;

    let bytes = read_file_bounded(path, MAX_MIRROR_CONFIG_BYTES).map_err(|e| e.to_string())?;
    let raw = String::from_utf8(bytes)
        .map_err(|e| format!("seed file {} is not UTF-8: {e}", path.display()))?;
    let cfg = load_config_auto(&raw).map_err(|e| e.to_string())?;

    let options = MirrorOptions {
        apply: args.apply,
        sandbox_org: args.org.clone(),
        confirm_sandbox_org: args.confirm_sandbox_org.clone(),
        private_repos: true,
        disable_actions: true,
    };

    let plan = plan_mirror(&cfg.seed, &options).map_err(|e| e.to_string())?;
    if let Some(out_path) = &args.out {
        let encoded = serde_json::to_vec_pretty(&plan).map_err(|e| e.to_string())?;
        atomic_write_file(out_path, &encoded).map_err(|e| e.to_string())?;
    }

    if args.json {
        let rendered = serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        print_human_plan(&plan);
    }
    Ok(())
}

fn print_human_plan(plan: &MirrorPlan) {
    let mode = if plan.dry_run {
        "DRY-RUN"
    } else {
        "APPLY-READY"
    };
    crate::output::write_stdout_line(&format!(
        "Mirror Plan   : {mode} -> sandbox org '{}'",
        plan.sandbox_org
    ));
    crate::output::write_stdout_line(&format!(
        "Totals        : {} repos | {} items remapped (#1..#M) | {} @mentions neutralized",
        plan.repos.len(),
        plan.total_items_remapped,
        plan.total_mentions_neutralized
    ));
    for repo in &plan.repos {
        crate::output::write_stdout_line(&format!(
            "  - {} -> {} (private={}, actions={}, remapped={}, mentions={})",
            repo.source_repo,
            repo.target_repo,
            repo.private,
            repo.actions_enabled,
            repo.number_remap.len(),
            repo.neutralized_mentions
        ));
    }
}
