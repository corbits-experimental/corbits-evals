//! `ceval`: single static CLI binary for Corbits Evals — stateless evaluation suites,
//! deterministic and LLM-judged scoring, Evaluation Waterfalls, sealed benchmarking,
//! Harbor import, safe mirror planning, native stdio MCP, and offline HTML reports.

mod bench_cmd;
mod capture_cmd;
mod emulate_cmd;
mod fork_cmd;
mod harbor_cmd;
mod mcp_cmd;
mod mirror_cmd;
mod output;
mod pipeline_cmd;
mod report_cmd;
mod run_cmd;
mod score_cmd;
mod sweep_cmd;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "ceval",
    version,
    about = "Corbits Evals: stateless evaluation harness, GitHub emulator, waterfall runner, and MCP server"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Mounts the pure-Rust GitHub simulator over localhost HTTP.
    Emulate(emulate_cmd::EmulateArgs),
    /// Scores run logs, Triage JSON reports, Martian 50 evaluations, or Gate 2/3 pairs.
    Score(score_cmd::ScoreArgs),
    /// Runs a stateless evaluation suite against any black-box command with regression and budget gates.
    Run(run_cmd::RunArgs),
    /// Captures prompt and event context up to step k from a run log into a `SuiteCase` JSON stub.
    Capture(capture_cmd::CaptureArgs),
    /// Forks a recorded run from step k with verified prefix replay and two-layer diffing.
    Fork(fork_cmd::ForkArgs),
    /// Runs a bounded concurrent waterfall parameter sweep with optional blending.
    Sweep(sweep_cmd::SweepArgs),
    /// Ingests an OTLP/JSON, `PostHog` `$ai_*`, Claude Code, Codex, or AGY trace into a verified run log.
    Ingest(pipeline_cmd::IngestArgs),
    /// Redacts secrets/PII and collapses consecutive identical retries in a run log.
    Clean(pipeline_cmd::CleanArgs),
    /// Evaluates stateless labeling and baseline regression rules over a run log.
    Label(pipeline_cmd::LabelArgs),
    /// Ranks runs or metric inputs with `WeightedAverage`, `ParetoFrontier`, `MinGate`, or `SliceRollup`.
    Blend(pipeline_cmd::BlendArgs),
    /// Compiles and encodes/decodes self-verifying `ceval1_` portable proof tokens.
    Export(pipeline_cmd::ExportArgs),
    /// Runs sealed Benchmark Mode (`pass@k`, `pass^k`, clustered SE, fail-closed status, regression gate).
    Bench(bench_cmd::BenchArgs),
    /// Imports a Harbor task directory (`task.toml`, `instruction.md`, `tests/test.sh`) and optionally runs its verifier.
    ImportHarbor(harbor_cmd::ImportHarborArgs),
    /// Plans a dry-run-by-default GitHub sandbox mirror with `#1..#M` remapping and `@mention` neutralization.
    Mirror(mirror_cmd::MirrorArgs),
    /// Starts the read-only JSON-RPC 2.0 stdio MCP server.
    Mcp(mcp_cmd::McpArgs),
    /// Generates a self-contained offline HTML suite A/B diff or waterfall viewer.
    Report(report_cmd::ReportArgs),
}

impl Commands {
    const fn is_json(&self) -> bool {
        match self {
            Self::Emulate(args) => args.json,
            Self::Score(args) => args.json,
            Self::Run(args) => args.json,
            Self::Capture(args) => args.json,
            Self::Fork(args) => args.json,
            Self::Sweep(args) => args.json,
            Self::Ingest(args) => args.json,
            Self::Clean(args) => args.json,
            Self::Label(args) => args.json,
            Self::Blend(args) => args.json,
            Self::Export(args) => args.json,
            Self::Bench(args) => args.json,
            Self::ImportHarbor(args) => args.json,
            Self::Mirror(args) => args.json,
            Self::Mcp(_) | Self::Report(_) => false,
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = squelch::parse::<Cli>();
    let json = cli.command.is_json();
    let result = match cli.command {
        Commands::Emulate(args) => emulate_cmd::run(args).await,
        Commands::Score(args) => score_cmd::run(&args).await,
        Commands::Run(args) => run_cmd::run(&args).await,
        Commands::Capture(args) => capture_cmd::run(&args),
        Commands::Fork(args) => fork_cmd::run(&args).await,
        Commands::Sweep(args) => sweep_cmd::run(&args).await,
        Commands::Ingest(args) => pipeline_cmd::run_ingest(&args),
        Commands::Clean(args) => pipeline_cmd::run_clean(&args),
        Commands::Label(args) => pipeline_cmd::run_label(&args),
        Commands::Blend(args) => pipeline_cmd::run_blend(&args),
        Commands::Export(args) => pipeline_cmd::run_export(&args),
        Commands::Bench(args) => bench_cmd::run(&args),
        Commands::ImportHarbor(args) => harbor_cmd::run(args).await,
        Commands::Mirror(args) => mirror_cmd::run(&args),
        Commands::Mcp(args) => mcp_cmd::run(&args),
        Commands::Report(args) => report_cmd::run(&args),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => output::emit_error(&err, json),
    }
}
