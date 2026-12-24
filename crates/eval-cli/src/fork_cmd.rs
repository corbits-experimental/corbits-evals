//! `ceval fork`: runs an Evaluation Waterfall from step `k`, proves byte-identical
//! prefix replay `0..=k`, persists real fork lineage in `RunStarted`, stores large payloads
//! in `FsBlobStore`, executes either deterministic cassette replay (`--provider replay`) or
//! live Gate 3 inference (`--provider openai-responses|anthropic|google-genai|openai-chat`)
//! across all `--repeats N` without discarding any repeat, and outputs `diff_runs`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use eval_core::keys::{ContentHash, RunId, StepSeq, sha256_parts};
use eval_core::protocol::{
    BlobStore as _, Cause, Command, Director, DirectorError, InferenceContentPart,
    InferenceFailureKind, InferenceMessage, InferenceParams, InferenceRequest, InferenceRole,
    LogEntry, LogEvent, LogStore as _, ModelOutcome, RunFinishStatus, RunLog, RunPhase, RunState,
    reduce, replay,
};
use eval_core::waterfall::{
    DEFAULT_HORIZON_CAP, ForkMode, ForkSpec, Override, PrefixReplayProof, RunDiff, TurnDiffOp,
    apply_request_overrides, diff_runs, load_and_prepare_prefix, validate_inference_params,
    verify_prefix_replay,
};
use eval_drivers::inference::{InferenceClient, ProviderConfig, ProviderKind};
use eval_drivers::store::{FsBlobStore, FsLogStore};
use serde::Serialize;

/// CLI arguments for `ceval fork`.
#[derive(Debug, Args)]
pub(crate) struct ForkArgs {
    /// Filesystem store root containing `runs/<run_id>.jsonl` and `blobs/`.
    #[arg(long)]
    pub store: PathBuf,
    /// Parent run identifier to fork from.
    #[arg(long)]
    pub run: String,
    /// Inclusive prefix sequence `k` after which the waterfall branches (`0..=k` replayed verbatim/projected).
    #[arg(long)]
    pub step: u64,
    /// Fork mode (`suffix` keeps raw prefix verbatim for KV cache; `projected` rewrites renamed/removed tools).
    #[arg(long, value_enum, default_value_t = ForkModeArg::Suffix)]
    pub mode: ForkModeArg,
    /// Execution provider (`replay` runs deterministic cassette replay; others call live `InferenceClient`).
    #[arg(long, value_enum, default_value_t = ForkProviderArg::Replay)]
    pub provider: ForkProviderArg,
    /// Optional custom provider base URL (required for local proxies or loopback endpoints).
    #[arg(long)]
    pub base_url: Option<String>,
    /// Optional environment variable holding the provider API key.
    #[arg(long)]
    pub api_key_env: Option<String>,
    /// Tool rename override formatted as `old=new` (repeatable).
    #[arg(long = "rename-tool")]
    pub rename_tools: Vec<String>,
    /// Tool removal override (repeatable).
    #[arg(long = "remove-tool")]
    pub remove_tools: Vec<String>,
    /// System prompt override applied post-fork.
    #[arg(long)]
    pub system_prompt: Option<String>,
    /// Model override applied post-fork.
    #[arg(long)]
    pub model: Option<String>,
    /// Sampling temperature override applied post-fork.
    #[arg(long)]
    pub temperature: Option<f64>,
    /// Nucleus sampling `top_p` override (`0.0..=1.0`) applied post-fork.
    #[arg(long)]
    pub top_p: Option<f64>,
    /// Top-k sampling override applied post-fork.
    #[arg(long)]
    pub top_k: Option<u32>,
    /// Maximum output token budget override applied post-fork.
    #[arg(long)]
    pub max_tokens: Option<u32>,
    /// Prefix sequence number to drop (requires `--mode projected`; repeatable).
    #[arg(long = "drop-turn")]
    pub drop_turns: Vec<u64>,
    /// Edit a prefix turn formatted as `seq=role:text` or `seq=text` (requires `--mode projected`; repeatable).
    #[arg(long = "edit-turn")]
    pub edit_turns: Vec<String>,
    /// Inject a turn after `after_seq`, formatted as `after_seq=role:text` or `after_seq=text` (requires `--mode projected`; repeatable).
    #[arg(long = "inject-turn")]
    pub inject_turns: Vec<String>,
    /// Post-fork step horizon cap (`k + horizon`).
    #[arg(long, default_value_t = DEFAULT_HORIZON_CAP)]
    pub horizon: u64,
    /// Control repeat count proving repeatability across all rollouts (every repeat is persisted).
    #[arg(long, default_value_t = 1)]
    pub repeats: u32,
    /// Optional explicit output run ID for the primary forked rollout.
    #[arg(long)]
    pub out_run: Option<String>,
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

/// CLI enum mapping onto [`ForkMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ForkModeArg {
    Suffix,
    Projected,
}

/// CLI enum selecting deterministic cassette replay or live Gate 3 inference provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ForkProviderArg {
    Replay,
    OpenaiResponses,
    Anthropic,
    GoogleGenai,
    OpenaiChat,
}

/// Parameters for executing a single waterfall fork rollout (shared by `fork` and `sweep`).
#[derive(Debug, Clone)]
pub(crate) struct ForkRequest {
    pub store: PathBuf,
    pub run: String,
    pub step: u64,
    pub mode: ForkMode,
    pub provider: ForkProviderArg,
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub overrides: Vec<Override>,
    pub horizon: u64,
    pub repeats: u32,
    pub out_run: Option<String>,
}

/// Pure deterministic [`Director`] governing cassette-driven replay continuation.
#[derive(Debug, Clone)]
struct CassetteDirector {
    mode: ForkMode,
    overrides: Vec<Override>,
    max_step_horizon: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct RepeatOutcomeRecord {
    pub run_id: String,
    pub state_hash: String,
    pub phase: RunPhase,
    pub verdict: Option<String>,
    pub step_count: u64,
    pub blob_hash: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct ForkOutput {
    pub parent_run: String,
    pub fork_run: String,
    pub fork_after_step: u64,
    pub projected_prefix_end_seq: Option<u64>,
    pub mode: ForkMode,
    pub provider: String,
    pub prefix_verified: bool,
    pub prefix_rewritten: bool,
    pub prefix_state_hash: String,
    pub prefix_snapshot_hash: String,
    pub projected_rewrites: u64,
    pub max_step_horizon: u64,
    pub repeats: u32,
    pub repeat_hashes: Vec<String>,
    pub repeat_outcomes: Vec<RepeatOutcomeRecord>,
    pub repeats_consistent: bool,
    pub blob_hashes: Vec<String>,
    pub diff: RunDiff,
}

const LARGE_PAYLOAD_BLOB_THRESHOLD: usize = 4 * 1024;
const DIRECTOR_HASH_DOMAIN: &[u8] = b"corbits.eval.cassette_director.v2";

impl From<ForkModeArg> for ForkMode {
    fn from(value: ForkModeArg) -> Self {
        match value {
            ForkModeArg::Suffix => Self::SuffixOnly,
            ForkModeArg::Projected => Self::Projected,
        }
    }
}

impl ForkProviderArg {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Replay => "replay",
            Self::OpenaiResponses => "openai-responses",
            Self::Anthropic => "anthropic",
            Self::GoogleGenai => "google-genai",
            Self::OpenaiChat => "openai-chat",
        }
    }

    const fn to_provider_kind(self) -> Option<ProviderKind> {
        match self {
            Self::Replay => None,
            Self::OpenaiResponses => Some(ProviderKind::OpenAiResponses),
            Self::Anthropic => Some(ProviderKind::AnthropicMessages),
            Self::GoogleGenai => Some(ProviderKind::GoogleGenAi),
            Self::OpenaiChat => Some(ProviderKind::OpenAiChatCompat),
        }
    }
}

impl Director for CassetteDirector {
    fn director_hash(&self) -> ContentHash {
        let overrides_json = serde_json::to_vec(&self.overrides).unwrap_or_default();
        let mode_bytes: &[u8] = match self.mode {
            ForkMode::SuffixOnly => b"suffix_only",
            ForkMode::Projected => b"projected",
        };
        sha256_parts(&[DIRECTOR_HASH_DOMAIN, mode_bytes, &overrides_json])
    }

    fn decide(&self, state: &RunState, cause: &Cause) -> Result<Vec<Command>, DirectorError> {
        if matches!(state.phase, RunPhase::Finished { .. }) {
            return Ok(Vec::new());
        }
        if state.step_count >= self.max_step_horizon {
            return Ok(vec![Command::FinishRun {
                status: RunFinishStatus::Completed,
                summary: format!("horizon cap {} reached", self.max_step_horizon),
            }]);
        }
        match cause {
            Cause::HorizonReached { limit } => Ok(vec![Command::FinishRun {
                status: RunFinishStatus::Completed,
                summary: format!("horizon reached ({limit})"),
            }]),
            Cause::RunInitialized
            | Cause::ModelReplied { .. }
            | Cause::ToolReplied { .. }
            | Cause::ClockRead { .. }
            | Cause::RandomDrawn { .. } => Ok(Vec::new()),
        }
    }
}

/// Executes `ceval fork`.
///
/// # Errors
/// Returns an error if prefix loading, override validation, replay verification,
/// provider configuration, or persistence fails.
pub(crate) async fn run(args: &ForkArgs) -> Result<(), String> {
    let overrides = parse_overrides(args)?;
    let req = ForkRequest {
        store: args.store.clone(),
        run: args.run.clone(),
        step: args.step,
        mode: args.mode.into(),
        provider: args.provider,
        base_url: args.base_url.clone(),
        api_key_env: args.api_key_env.clone(),
        overrides,
        horizon: args.horizon,
        repeats: args.repeats,
        out_run: args.out_run.clone(),
    };
    let (output, _primary_log) = execute_single_fork(&req).await?;

    if args.json {
        let rendered = serde_json::to_string_pretty(&output).map_err(|e| e.to_string())?;
        crate::output::write_stdout_line(&rendered);
    } else {
        print_human_fork(&output);
    }
    Ok(())
}

/// Executes one waterfall fork specification across all requested repeats and persists logs + blobs.
///
/// Shared by `ceval fork` and bounded concurrent `ceval sweep`.
///
/// # Errors
/// Returns an error if prefix loading, override validation, replay verification,
/// provider configuration, or persistence fails.
pub(crate) async fn execute_single_fork(req: &ForkRequest) -> Result<(ForkOutput, RunLog), String> {
    if req.repeats == 0 {
        return Err("--repeats must be at least 1".to_owned());
    }
    for item in &req.overrides {
        if let Override::InferenceParams { params } = item {
            validate_inference_params(params).map_err(|e| e.to_string())?;
        }
    }
    let read_store = FsLogStore::open_existing(&req.store).map_err(|e| e.to_string())?;
    let parent_id = RunId::new(&req.run).map_err(|e| e.to_string())?;
    let fork_after = StepSeq::new(req.step);

    let spec = ForkSpec {
        parent_run: parent_id.clone(),
        fork_after_step: fork_after,
        overrides: req.overrides.clone(),
        mode: req.mode,
        horizon_cap: req.horizon,
        control_repeats: req.repeats,
    };

    let proof = load_and_prepare_prefix(&read_store, &spec).map_err(|e| e.to_string())?;
    let (_reverified, _) = verify_prefix_replay(&proof.prefix_entries, Some(&proof.state_hash))
        .map_err(|e| e.to_string())?;

    let base_entries = read_store.read_log(&parent_id).map_err(|e| e.to_string())?;
    let parent_suffix: Vec<LogEntry> = base_entries
        .iter()
        .filter(|entry| entry.seq > fork_after)
        .cloned()
        .collect();
    let base_log = RunLog {
        run_id: parent_id.clone(),
        entries: base_entries,
    };

    let director = CassetteDirector {
        mode: spec.mode,
        overrides: req.overrides.clone(),
        max_step_horizon: proof.max_step_horizon,
    };
    let live_client = build_inference_client(req)?;
    let primary_fork_id = resolve_primary_fork_id(req)?;

    let mut store = FsLogStore::open(&req.store).map_err(|e| e.to_string())?;
    let mut blobs = FsBlobStore::open(&req.store).map_err(|e| e.to_string())?;

    let (primary_fork_log, repeat_hashes, repeat_outcomes, blob_hashes) = run_all_repeats(
        &mut store,
        &mut blobs,
        &primary_fork_id,
        &spec,
        &proof,
        &parent_suffix,
        &director,
        live_client.as_ref(),
        req.repeats,
    )
    .await?;

    let diff = diff_runs(&base_log, &primary_fork_log, None).map_err(|e| e.to_string())?;
    let repeats_consistent = repeat_outcomes.first().is_some_and(|first| {
        repeat_outcomes
            .iter()
            .all(|r| r.verdict == first.verdict && r.step_count == first.step_count)
    });

    let output = ForkOutput {
        parent_run: parent_id.as_str().to_owned(),
        fork_run: primary_fork_id.as_str().to_owned(),
        fork_after_step: req.step,
        projected_prefix_end_seq: proof.projected_prefix_end_seq.map(StepSeq::value),
        mode: spec.mode,
        provider: req.provider.as_str().to_owned(),
        prefix_verified: true,
        prefix_rewritten: proof.prefix_rewritten,
        prefix_state_hash: proof.state_hash.as_str().to_owned(),
        prefix_snapshot_hash: proof.snapshot_hash.as_str().to_owned(),
        projected_rewrites: proof.projected_rewrites,
        max_step_horizon: proof.max_step_horizon,
        repeats: req.repeats,
        repeat_hashes,
        repeat_outcomes,
        repeats_consistent,
        blob_hashes,
        diff,
    };

    Ok((output, primary_fork_log))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal fork repeat orchestration passes borrowed store, proof, and client handles"
)]
async fn run_all_repeats(
    store: &mut FsLogStore,
    blobs: &mut FsBlobStore,
    primary_fork_id: &RunId,
    spec: &ForkSpec,
    proof: &PrefixReplayProof,
    parent_suffix: &[LogEntry],
    director: &CassetteDirector,
    live_client: Option<&InferenceClient>,
    repeats: u32,
) -> Result<(RunLog, Vec<String>, Vec<RepeatOutcomeRecord>, Vec<String>), String> {
    let cap = usize::try_from(repeats).unwrap_or(1);
    let mut repeat_hashes = Vec::with_capacity(cap);
    let mut repeat_outcomes = Vec::with_capacity(cap);
    let mut blob_hashes = Vec::new();
    let mut primary_fork_log: Option<RunLog> = None;

    for rep_idx in 0..repeats {
        let rep_run_id = repeat_run_id(primary_fork_id, rep_idx)?;
        let (entries, final_state) = execute_repeat(
            &rep_run_id,
            spec,
            proof,
            parent_suffix,
            director,
            live_client,
        )
        .await?;

        store
            .write_run_atomic(&rep_run_id, &entries)
            .map_err(|e| e.to_string())?;
        let (run_blob_hash, large_event_blobs) = persist_blobs(blobs, &entries)?;
        blob_hashes.push(run_blob_hash.as_str().to_owned());
        for h in large_event_blobs {
            blob_hashes.push(h.as_str().to_owned());
        }

        repeat_hashes.push(final_state.state_hash.as_str().to_owned());
        repeat_outcomes.push(RepeatOutcomeRecord {
            run_id: rep_run_id.as_str().to_owned(),
            state_hash: final_state.state_hash.as_str().to_owned(),
            phase: final_state.phase,
            verdict: extract_verdict(&final_state),
            step_count: final_state.step_count,
            blob_hash: run_blob_hash.as_str().to_owned(),
        });

        if rep_idx == 0 {
            primary_fork_log = Some(RunLog {
                run_id: rep_run_id,
                entries,
            });
        }
    }

    let fork_log = primary_fork_log.ok_or_else(|| "no fork rollout produced".to_owned())?;
    Ok((fork_log, repeat_hashes, repeat_outcomes, blob_hashes))
}

async fn execute_repeat(
    rep_run_id: &RunId,
    spec: &ForkSpec,
    proof: &PrefixReplayProof,
    parent_suffix: &[LogEntry],
    director: &CassetteDirector,
    live_client: Option<&InferenceClient>,
) -> Result<(Vec<LogEntry>, RunState), String> {
    let mut entries = proof.prefix_entries.clone();
    stamp_fork_run_started(&mut entries, rep_run_id, spec, proof, director);
    let mut state = replay(&entries).map_err(|e| e.to_string())?;

    if let Some(client) = live_client {
        execute_live_provider_step(
            client,
            &mut entries,
            &mut state,
            spec,
            &proof.pending_injected_messages,
            director,
        )
        .await?;
    } else {
        execute_cassette_replay(
            &mut entries,
            &mut state,
            parent_suffix,
            &proof.pending_injected_messages,
            director,
        )?;
    }

    Ok((entries, state))
}

fn stamp_fork_run_started(
    entries: &mut [LogEntry],
    child_id: &RunId,
    spec: &ForkSpec,
    proof: &PrefixReplayProof,
    director: &CassetteDirector,
) {
    if let Some(first) = entries.first_mut()
        && let LogEvent::RunStarted {
            run_id,
            director_hash,
            parent_run,
            fork_after_step,
            fork_mode,
            prefix_rewritten,
            projected_prefix_end_seq,
            overrides,
            ..
        } = &mut first.event
    {
        *run_id = child_id.clone();
        *director_hash = director.director_hash();
        *parent_run = Some(spec.parent_run.clone());
        *fork_after_step = Some(spec.fork_after_step);
        *fork_mode = Some(spec.mode);
        *prefix_rewritten = proof.prefix_rewritten;
        *projected_prefix_end_seq = proof.projected_prefix_end_seq;
        overrides.clone_from(&spec.overrides);
    }
}

fn execute_cassette_replay(
    entries: &mut Vec<LogEntry>,
    state: &mut RunState,
    parent_suffix: &[LogEntry],
    pending_injected: &[InferenceMessage],
    director: &CassetteDirector,
) -> Result<(), String> {
    let mut skipped_tool_calls: Vec<String> = Vec::new();
    let mut injected_flushed = false;

    for source_entry in parent_suffix {
        if matches!(state.phase, RunPhase::Finished { .. }) {
            break;
        }
        let commands = director
            .decide(state, &Cause::RunInitialized)
            .map_err(|e| e.to_string())?;
        for cmd in commands {
            if let Command::FinishRun { status, summary } = cmd {
                finish_run(entries, state, director, status, summary)?;
                return Ok(());
            }
        }

        let Some(mut next_event) =
            project_suffix_event(&source_entry.event, director, &mut skipped_tool_calls)
        else {
            continue;
        };
        if !injected_flushed
            && !pending_injected.is_empty()
            && let LogEvent::ModelCalled { request, .. } = &mut next_event
        {
            apply_pending_injected_messages(request, pending_injected);
            injected_flushed = true;
        }
        append_and_reduce(entries, state, next_event)?;
    }

    if !matches!(state.phase, RunPhase::Finished { .. }) {
        finish_run(
            entries,
            state,
            director,
            RunFinishStatus::Completed,
            "replay_complete".to_owned(),
        )?;
    }
    Ok(())
}

fn project_suffix_event(
    event: &LogEvent,
    director: &CassetteDirector,
    skipped_tool_calls: &mut Vec<String>,
) -> Option<LogEvent> {
    match event {
        LogEvent::RunStarted { .. } => None,
        LogEvent::ModelCalled { call_id, request } => {
            let mut next_req = request.clone();
            apply_request_overrides(&mut next_req, &director.overrides);
            Some(LogEvent::ModelCalled {
                call_id: call_id.clone(),
                request: next_req,
            })
        }
        LogEvent::ModelReplied { call_id, outcome } => {
            let mut next_outcome = outcome.clone();
            if let ModelOutcome::Ok { response } = &mut next_outcome {
                if let Some(model_override) = find_last_model_override(&director.overrides) {
                    response.model = model_override;
                }
                if director.mode == ForkMode::Projected {
                    rewrite_message_parts(&mut response.message, &director.overrides);
                }
            }
            Some(LogEvent::ModelReplied {
                call_id: call_id.clone(),
                outcome: next_outcome,
            })
        }
        LogEvent::ToolCalled {
            call_id,
            tool_name,
            arguments,
        } => {
            if director.mode == ForkMode::Projected {
                if let Some(mapped) = apply_tool_name_overrides(tool_name, &director.overrides) {
                    Some(LogEvent::ToolCalled {
                        call_id: call_id.clone(),
                        tool_name: mapped,
                        arguments: arguments.clone(),
                    })
                } else {
                    skipped_tool_calls.push(call_id.clone());
                    None
                }
            } else {
                Some(event.clone())
            }
        }
        LogEvent::ToolReplied {
            call_id,
            tool_name,
            output,
            is_error,
        } => {
            if skipped_tool_calls.iter().any(|id| id == call_id) {
                return None;
            }
            if director.mode == ForkMode::Projected {
                let mapped = apply_tool_name_overrides(tool_name, &director.overrides)?;
                Some(LogEvent::ToolReplied {
                    call_id: call_id.clone(),
                    tool_name: mapped,
                    output: output.clone(),
                    is_error: *is_error,
                })
            } else {
                Some(event.clone())
            }
        }
        LogEvent::ClockRead { .. }
        | LogEvent::RandomDrawn { .. }
        | LogEvent::CheckEvaluated { .. }
        | LogEvent::RunFinished { .. } => Some(event.clone()),
    }
}

async fn execute_live_provider_step(
    client: &InferenceClient,
    entries: &mut Vec<LogEntry>,
    state: &mut RunState,
    spec: &ForkSpec,
    pending_injected: &[InferenceMessage],
    director: &CassetteDirector,
) -> Result<(), String> {
    let mut request = build_live_request(entries, &spec.overrides);
    apply_pending_injected_messages(&mut request, pending_injected);
    let call_id = format!("fork-live-{}", state.step_count);
    append_and_reduce(
        entries,
        state,
        LogEvent::ModelCalled {
            call_id: call_id.clone(),
            request: request.clone(),
        },
    )?;

    match client.complete(&request).await {
        Ok(response) => {
            let summary = extract_response_text(&response.message);
            append_and_reduce(
                entries,
                state,
                LogEvent::ModelReplied {
                    call_id,
                    outcome: ModelOutcome::Ok { response },
                },
            )?;
            finish_run(
                entries,
                state,
                director,
                RunFinishStatus::Completed,
                summary,
            )
        }
        Err(failure) => {
            let finish_status = match failure.kind {
                InferenceFailureKind::RateLimited => RunFinishStatus::RateLimited,
                InferenceFailureKind::Timeout => RunFinishStatus::Timeout,
                _ => RunFinishStatus::InfraError,
            };
            let msg = failure.message.clone();
            append_and_reduce(
                entries,
                state,
                LogEvent::ModelReplied {
                    call_id,
                    outcome: ModelOutcome::Err { failure },
                },
            )?;
            finish_run(entries, state, director, finish_status, msg)
        }
    }
}

fn build_live_request(entries: &[LogEntry], overrides: &[Override]) -> InferenceRequest {
    let last_model_call =
        entries
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, entry)| match &entry.event {
                LogEvent::ModelCalled { request, .. } => Some((idx, request.clone())),
                _ => None,
            });

    let mut base_req = if let Some((idx, mut req)) = last_model_call {
        for entry in entries.get(idx.saturating_add(1)..).unwrap_or_default() {
            match &entry.event {
                LogEvent::ModelReplied {
                    outcome: ModelOutcome::Ok { response },
                    ..
                } => {
                    req.messages.push(response.message.clone());
                }
                LogEvent::ToolReplied {
                    call_id,
                    tool_name,
                    output,
                    is_error,
                } => {
                    let content = match output {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    req.messages.push(InferenceMessage {
                        role: InferenceRole::Tool,
                        content: vec![InferenceContentPart::ToolResult {
                            tool_call_id: call_id.clone(),
                            name: tool_name.clone(),
                            content,
                            is_error: *is_error,
                        }],
                    });
                }
                _ => {}
            }
        }
        req
    } else {
        InferenceRequest {
            model: "gpt-5.2".to_owned(),
            system: None,
            messages: vec![InferenceMessage {
                role: InferenceRole::User,
                content: vec![InferenceContentPart::Text {
                    text: "Continue evaluation from forked prefix.".to_owned(),
                }],
            }],
            tools: Vec::new(),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            max_tokens: Some(512),
            images: Vec::new(),
            metadata: BTreeMap::new(),
        }
    };

    apply_request_overrides(&mut base_req, overrides);
    base_req
}

fn apply_pending_injected_messages(
    request: &mut InferenceRequest,
    pending_injected: &[InferenceMessage],
) {
    for msg in pending_injected {
        if msg.role == InferenceRole::System {
            let text = extract_response_text(msg);
            if !text.is_empty() {
                request.system = Some(text);
            }
        } else {
            request.messages.push(msg.clone());
        }
    }
}

fn rewrite_message_parts(message: &mut InferenceMessage, overrides: &[Override]) {
    let mut next_parts = Vec::with_capacity(message.content.len());
    for part in std::mem::take(&mut message.content) {
        match part {
            InferenceContentPart::ToolCall {
                id,
                name,
                arguments,
            } => {
                if let Some(mapped) = apply_tool_name_overrides(&name, overrides) {
                    next_parts.push(InferenceContentPart::ToolCall {
                        id,
                        name: mapped,
                        arguments,
                    });
                }
            }
            InferenceContentPart::ToolResult {
                tool_call_id,
                name,
                content,
                is_error,
            } => {
                if let Some(mapped) = apply_tool_name_overrides(&name, overrides) {
                    next_parts.push(InferenceContentPart::ToolResult {
                        tool_call_id,
                        name: mapped,
                        content,
                        is_error,
                    });
                }
            }
            text_part @ InferenceContentPart::Text { .. } => next_parts.push(text_part),
        }
    }
    message.content = next_parts;
}

fn apply_tool_name_overrides(original: &str, overrides: &[Override]) -> Option<String> {
    let mut current = original.to_owned();
    for item in overrides {
        match item {
            Override::RenameTool { from, to } if current == *from => {
                to.clone_into(&mut current);
            }
            Override::RemoveTool { name } if current == *name => return None,
            _ => {}
        }
    }
    Some(current)
}

fn find_last_model_override(overrides: &[Override]) -> Option<String> {
    overrides.iter().rev().find_map(|item| match item {
        Override::Model { model } => Some(model.clone()),
        _ => None,
    })
}

fn finish_run(
    entries: &mut Vec<LogEntry>,
    state: &mut RunState,
    director: &CassetteDirector,
    status: RunFinishStatus,
    summary: String,
) -> Result<(), String> {
    let world_hash = sha256_parts(&[
        b"corbits.eval.fork_world.v2",
        director.director_hash().as_str().as_bytes(),
        state.state_hash.as_str().as_bytes(),
        summary.as_bytes(),
    ]);
    append_and_reduce(
        entries,
        state,
        LogEvent::RunFinished {
            status,
            final_world_hash: Some(world_hash),
            summary,
        },
    )
}

fn append_and_reduce(
    entries: &mut Vec<LogEntry>,
    state: &mut RunState,
    event: LogEvent,
) -> Result<(), String> {
    let seq = StepSeq::new(u64::try_from(entries.len()).unwrap_or(u64::MAX));
    let entry = LogEntry { seq, event };
    *state = reduce(state.clone(), &entry).map_err(|e| e.to_string())?;
    entries.push(entry);
    Ok(())
}

fn build_inference_client(req: &ForkRequest) -> Result<Option<InferenceClient>, String> {
    let Some(kind) = req.provider.to_provider_kind() else {
        return Ok(None);
    };
    let base_url = req
        .base_url
        .clone()
        .unwrap_or_else(|| default_provider_base_url(kind).to_owned());
    let api_key = match &req.api_key_env {
        Some(var) => std::env::var(var).ok().filter(|v| !v.is_empty()),
        None => None,
    };
    let cfg = ProviderConfig::new(kind, base_url, api_key);
    let client = InferenceClient::new(cfg).map_err(|e| e.to_string())?;
    Ok(Some(client))
}

const fn default_provider_base_url(kind: ProviderKind) -> &'static str {
    match kind {
        ProviderKind::OpenAiResponses => "https://api.openai.com",
        ProviderKind::GoogleGenAi => "https://generativelanguage.googleapis.com",
        ProviderKind::AnthropicMessages => "https://api.anthropic.com",
        ProviderKind::OpenAiChatCompat => "http://127.0.0.1:8000",
    }
}

fn persist_blobs(
    blobs: &mut FsBlobStore,
    entries: &[LogEntry],
) -> Result<(ContentHash, Vec<ContentHash>), String> {
    let full_bytes = serde_json::to_vec(entries).map_err(|e| e.to_string())?;
    let run_blob_hash = blobs.put(&full_bytes).map_err(|e| e.to_string())?;
    let mut large_hashes = Vec::new();
    for entry in entries {
        let encoded = serde_json::to_vec(entry).map_err(|e| e.to_string())?;
        if encoded.len() > LARGE_PAYLOAD_BLOB_THRESHOLD {
            let h = blobs.put(&encoded).map_err(|e| e.to_string())?;
            large_hashes.push(h);
        }
    }
    Ok((run_blob_hash, large_hashes))
}

fn resolve_primary_fork_id(req: &ForkRequest) -> Result<RunId, String> {
    match &req.out_run {
        Some(raw) => RunId::new(raw).map_err(|e| e.to_string()),
        None => RunId::new(format!("{}-fork-s{}", req.run, req.step)).map_err(|e| e.to_string()),
    }
}

fn repeat_run_id(primary: &RunId, rep_idx: u32) -> Result<RunId, String> {
    if rep_idx == 0 {
        Ok(primary.clone())
    } else {
        RunId::new(format!("{primary}-r{}", rep_idx.saturating_add(1))).map_err(|e| e.to_string())
    }
}

fn extract_verdict(state: &RunState) -> Option<String> {
    if let Some(check) = state
        .checks
        .iter()
        .rev()
        .find(|record| record.check_name == "verdict")
    {
        return Some(check.detail.clone());
    }
    state.finish_summary.clone()
}

fn extract_response_text(message: &InferenceMessage) -> String {
    let mut texts = Vec::new();
    for part in &message.content {
        if let InferenceContentPart::Text { text } = part {
            texts.push(text.as_str());
        }
    }
    if texts.is_empty() {
        "model_replied".to_owned()
    } else {
        texts.join("\n")
    }
}

fn parse_overrides(args: &ForkArgs) -> Result<Vec<Override>, String> {
    let mut out = Vec::new();
    if let Some(prompt) = &args.system_prompt {
        out.push(Override::SystemPrompt {
            prompt: prompt.clone(),
        });
    }
    if let Some(model) = &args.model {
        out.push(Override::Model {
            model: model.clone(),
        });
    }
    for pair in &args.rename_tools {
        let Some((from, to)) = pair.split_once('=') else {
            return Err(format!(
                "invalid --rename-tool '{pair}'; expected format old=new"
            ));
        };
        if from.is_empty() || to.is_empty() {
            return Err(format!(
                "invalid --rename-tool '{pair}'; tool names must be non-empty"
            ));
        }
        out.push(Override::RenameTool {
            from: from.to_owned(),
            to: to.to_owned(),
        });
    }
    for name in &args.remove_tools {
        out.push(Override::RemoveTool { name: name.clone() });
    }
    let params = InferenceParams {
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        max_tokens: args.max_tokens,
    };
    validate_inference_params(&params).map_err(|e| e.to_string())?;
    if !params.is_empty() {
        out.push(Override::InferenceParams { params });
    }
    for &seq in &args.drop_turns {
        out.push(Override::DropTurn {
            seq: StepSeq::new(seq),
        });
    }
    for raw in &args.edit_turns {
        let (seq, message) = parse_turn_spec(raw, "--edit-turn", InferenceRole::Assistant)?;
        out.push(Override::EditTurn { seq, message });
    }
    for raw in &args.inject_turns {
        let (after_seq, message) = parse_turn_spec(raw, "--inject-turn", InferenceRole::User)?;
        out.push(Override::InjectTurn { after_seq, message });
    }
    Ok(out)
}

fn parse_turn_spec(
    raw: &str,
    flag: &str,
    default_role: InferenceRole,
) -> Result<(StepSeq, InferenceMessage), String> {
    let Some((seq_str, body)) = raw.split_once('=') else {
        return Err(format!(
            "invalid {flag} '{raw}'; expected format seq=role:text or seq=text"
        ));
    };
    let seq_num: u64 = seq_str.parse().map_err(|_| {
        format!("invalid {flag} sequence '{seq_str}'; expected non-negative integer")
    })?;
    let (role, text) = match body.split_once(':') {
        Some(("system", rest)) => (InferenceRole::System, rest),
        Some(("user", rest)) => (InferenceRole::User, rest),
        Some(("assistant", rest)) => (InferenceRole::Assistant, rest),
        Some(("tool", rest)) => (InferenceRole::Tool, rest),
        _ => (default_role, body),
    };
    Ok((
        StepSeq::new(seq_num),
        InferenceMessage {
            role,
            content: vec![InferenceContentPart::Text {
                text: text.to_owned(),
            }],
        },
    ))
}

fn print_human_fork(out: &ForkOutput) {
    crate::output::write_stdout_line(&format!(
        "Waterfall Fork: {} -> {} (after step {}, mode={:?}, provider={})",
        out.parent_run, out.fork_run, out.fork_after_step, out.mode, out.provider
    ));
    crate::output::write_stdout_line(&format!(
        "Prefix Replay : VERIFIED (state_hash={}, rewrites={}, projected_end={:?}, horizon={})",
        out.prefix_state_hash,
        out.projected_rewrites,
        out.projected_prefix_end_seq,
        out.max_step_horizon
    ));
    crate::output::write_stdout_line(&format!(
        "Repeats       : {} persisted (consistent={})",
        out.repeat_outcomes.len(),
        out.repeats_consistent
    ));
    crate::output::write_stdout_line(&format!(
        "Milestone Diff: verdict {:?} -> {:?} (changed={}) | tokens in={:+} out={:+} cached={:+} | cost={:+}us",
        out.diff.milestone.base_verdict,
        out.diff.milestone.fork_verdict,
        out.diff.milestone.verdict_changed,
        out.diff.milestone.input_token_delta,
        out.diff.milestone.output_token_delta,
        out.diff.milestone.cached_input_token_delta,
        out.diff.milestone.cost_micros_delta
    ));
    let deletes = out
        .diff
        .suffix
        .operations
        .iter()
        .filter(|op| matches!(op, TurnDiffOp::Delete { .. }))
        .count();
    let inserts = out
        .diff
        .suffix
        .operations
        .iter()
        .filter(|op| matches!(op, TurnDiffOp::Insert { .. }))
        .count();
    let equals = out
        .diff
        .suffix
        .operations
        .iter()
        .filter(|op| matches!(op, TurnDiffOp::Equal { .. }))
        .count();
    crate::output::write_stdout_line(&format!(
        "Suffix Diff   : first_divergence={:?} | equal={} delete={} insert={}",
        out.diff.suffix.first_divergence, equals, deletes, inserts
    ));
}

#[cfg(test)]
mod tests {
    use eval_core::protocol::{InferenceResponse, InferenceUsage, StopReason, ToolSpec};

    use super::*;

    fn sample_tool_prefix_entries() -> Vec<LogEntry> {
        let initial_req = InferenceRequest {
            model: "gemini-2.5-pro".to_owned(),
            system: Some("Review PR.".to_owned()),
            messages: vec![InferenceMessage {
                role: InferenceRole::User,
                content: vec![InferenceContentPart::Text {
                    text: "Inspect auth.rs".to_owned(),
                }],
            }],
            tools: vec![ToolSpec {
                name: "read_file".to_owned(),
                description: "Read a file".to_owned(),
                input_schema: serde_json::json!({ "type": "object" }),
            }],
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            max_tokens: Some(512),
            images: Vec::new(),
            metadata: BTreeMap::new(),
        };

        let assistant_msg = InferenceMessage {
            role: InferenceRole::Assistant,
            content: vec![InferenceContentPart::ToolCall {
                id: "tc_1".to_owned(),
                name: "read_file".to_owned(),
                arguments: serde_json::json!({ "path": "auth.rs" }),
            }],
        };

        vec![
            LogEntry {
                seq: StepSeq::new(1),
                event: LogEvent::ModelCalled {
                    call_id: "mc_1".to_owned(),
                    request: initial_req,
                },
            },
            LogEntry {
                seq: StepSeq::new(2),
                event: LogEvent::ModelReplied {
                    call_id: "mc_1".to_owned(),
                    outcome: ModelOutcome::Ok {
                        response: InferenceResponse {
                            model: "gemini-2.5-pro".to_owned(),
                            message: assistant_msg,
                            stop_reason: StopReason::ToolUse,
                            usage: InferenceUsage::default(),
                            latency_ms: 42,
                            cost_micros: 100,
                        },
                    },
                },
            },
            LogEntry {
                seq: StepSeq::new(3),
                event: LogEvent::ToolCalled {
                    call_id: "tc_1".to_owned(),
                    tool_name: "read_file".to_owned(),
                    arguments: serde_json::json!({ "path": "auth.rs" }),
                },
            },
            LogEntry {
                seq: StepSeq::new(4),
                event: LogEvent::ToolReplied {
                    call_id: "tc_1".to_owned(),
                    tool_name: "read_file".to_owned(),
                    output: serde_json::json!({ "content": "fn auth() {}" }),
                    is_error: false,
                },
            },
        ]
    }

    #[test]
    fn build_live_request_appends_assistant_and_tool_results_after_last_model_call() {
        let entries = sample_tool_prefix_entries();

        let overrides = vec![Override::RenameTool {
            from: "read_file".to_owned(),
            to: "inspect_file".to_owned(),
        }];

        let built = build_live_request(&entries, &overrides);
        assert_eq!(built.messages.len(), 3);
        assert_eq!(
            built.messages.first().map(|m| m.role),
            Some(InferenceRole::User)
        );
        assert_eq!(
            built.messages.get(1).map(|m| m.role),
            Some(InferenceRole::Assistant)
        );
        assert_eq!(
            built.messages.get(2).map(|m| m.role),
            Some(InferenceRole::Tool)
        );
        assert!(matches!(
            built.messages.get(1).and_then(|m| m.content.first()),
            Some(InferenceContentPart::ToolCall { id, name, .. })
                if id == "tc_1" && name == "inspect_file"
        ));
        assert!(matches!(
            built.messages.get(2).and_then(|m| m.content.first()),
            Some(InferenceContentPart::ToolResult { tool_call_id, name, content, is_error })
                if tool_call_id == "tc_1"
                    && name == "inspect_file"
                    && content.contains("fn auth() {}")
                    && !is_error
        ));
    }
}
