//! Corbits Core protocol types: immutable Log, pure Reducer, `RunState`,
//! Director, `LogStore`/`BlobStore` ports, unary `inference` port contract, and System One.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::keys::{
    CaseId, ContentHash, RunId, SetupHash, StepSeq, sha256_bytes, sha256_json, sha256_parts,
};

/// Errors produced when folding an event into [`RunState`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReduceError {
    #[error("first log entry must be RunStarted")]
    ExpectedRunStarted,
    #[error("RunStarted already recorded for this run")]
    DuplicateRunStarted,
    #[error("cannot apply event after RunFinished")]
    AlreadyFinished,
    #[error("non-sequential step: expected {expected}, got {got}")]
    NonSequentialStep { expected: StepSeq, got: StepSeq },
    #[error("duplicate in-flight call_id: {call_id}")]
    DuplicateCallId { call_id: String },
    #[error("reply references unknown call_id: {call_id}")]
    UnknownCallId { call_id: String },
    #[error("tool reply name mismatch for {call_id}: expected {expected}, got {got}")]
    ToolNameMismatch {
        call_id: String,
        expected: String,
        got: String,
    },
    #[error("canonical state serialization failed: {0}")]
    Serialization(String),
}

/// Errors produced by a pure [`Director`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DirectorError {
    #[error("invalid run state for decision: {0}")]
    InvalidState(String),
    #[error("policy violation: {0}")]
    PolicyViolation(String),
    #[error("director error: {0}")]
    Internal(String),
}

/// Errors produced by [`LogStore`] and [`BlobStore`] port implementations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PortError {
    #[error("not found: {0}")]
    NotFound(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("invalid data: {0}")]
    InvalidData(String),
    #[error("backend error: {0}")]
    Backend(String),
}

/// Protocol validation errors for System One probability thresholds and contracts.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ProtocolError {
    #[error("probability must be finite and within [0.0, 1.0], got {0}")]
    InvalidProbability(f64),
}

/// Message role in the Corbits Core unary `inference` port contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Structured content block in an [`InferenceMessage`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InferenceContentPart {
    Text {
        text: String,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: serde_json::Value,
    },
    ToolResult {
        tool_call_id: String,
        name: String,
        content: String,
        #[serde(default)]
        is_error: bool,
    },
}

/// Single conversation message exchanged over the `inference` port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceMessage {
    pub role: InferenceRole,
    pub content: Vec<InferenceContentPart>,
}

/// Tool schema advertised in an [`InferenceRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
}

/// Sampling and generation parameters applied to an [`InferenceRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct InferenceParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

/// Corbits Core unary `inference.complete` request shape (`schema/ports/inference.port.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceRequest {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    pub messages: Vec<InferenceMessage>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// Token usage reported by an `inference` provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct InferenceUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cached_input_tokens: u64,
}

/// Terminal stop reason reported by an `inference` provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    StopSequence,
    ContentFilter,
    Error,
}

/// Corbits Core unary `inference.complete` response shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceResponse {
    pub model: String,
    pub message: InferenceMessage,
    pub stop_reason: StopReason,
    #[serde(default)]
    pub usage: InferenceUsage,
    #[serde(default)]
    pub latency_ms: u64,
    #[serde(default)]
    pub cost_micros: u64,
}

/// Structured failure taxonomy for `inference` port errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceFailureKind {
    RateLimited,
    Timeout,
    ContextLengthExceeded,
    InvalidRequest,
    AuthFailed,
    ProviderError,
    NetworkError,
}

/// Corbits Core `inference` failure payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceFailure {
    pub kind: InferenceFailureKind,
    pub message: String,
    #[serde(default)]
    pub retryable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_code: Option<u16>,
}

/// Tagged outcome recorded inside a `ModelReplied` log event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ModelOutcome {
    Ok { response: InferenceResponse },
    Err { failure: InferenceFailure },
}

/// Input payload for Gate 2 System One (`/v1/systemone`) calibrated evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemOneQuestion {
    pub id: String,
    pub prompt: String,
    pub candidate: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub criteria: Vec<String>,
}

/// Calibrated decision band for System One scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemOneBand {
    /// Confident match (`probability >= 0.7`).
    Match,
    /// Uncertain middle band (`0.3 < probability < 0.7`); escalate to Gate 3.
    Escalate,
    /// Confident non-match (`probability <= 0.3`).
    NoMatch,
}

/// Calibrated decision returned for a [`SystemOneQuestion`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemOneDecision {
    pub question_id: String,
    pub probability: f64,
    pub band: SystemOneBand,
    pub rationale: String,
}

/// Terminal outcome recorded by [`LogEvent::RunFinished`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunFinishStatus {
    Completed,
    RateLimited,
    Timeout,
    InfraError,
    Aborted,
}

/// Targeted mid-run or fork-point mutation applied to a setup or prefix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Override {
    SystemPrompt {
        prompt: String,
    },
    Model {
        model: String,
    },
    AddTool {
        tool: ToolSpec,
    },
    RemoveTool {
        name: String,
    },
    RenameTool {
        from: String,
        to: String,
    },
    AdapterSwap {
        port: String,
        adapter_id: String,
    },
    InferenceParams {
        params: InferenceParams,
    },
    EditTurn {
        seq: StepSeq,
        message: InferenceMessage,
    },
    DropTurn {
        seq: StepSeq,
    },
    InjectTurn {
        after_seq: StepSeq,
        message: InferenceMessage,
    },
}

/// Strategy governing how a step-k fork handles the recorded prefix `0..=fork_after_step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForkMode {
    /// Preserves raw prefix bytes verbatim for KV-cache reuse; rejects schema-breaking overrides.
    SuffixOnly,
    /// Deterministically rewrites prefix tool names and drops removed tool calls before replay.
    Projected,
}

/// Immutable append-only Core Log event recording every non-deterministic input explicitly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LogEvent {
    RunStarted {
        run_id: RunId,
        case_id: CaseId,
        setup_hash: SetupHash,
        director_hash: ContentHash,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent_run: Option<RunId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fork_after_step: Option<StepSeq>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fork_mode: Option<ForkMode>,
        #[serde(default, skip_serializing_if = "is_false")]
        prefix_rewritten: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        projected_prefix_end_seq: Option<StepSeq>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        overrides: Vec<Override>,
    },
    ModelCalled {
        call_id: String,
        request: InferenceRequest,
    },
    ModelReplied {
        call_id: String,
        outcome: ModelOutcome,
    },
    ToolCalled {
        call_id: String,
        tool_name: String,
        arguments: serde_json::Value,
    },
    ToolReplied {
        call_id: String,
        tool_name: String,
        output: serde_json::Value,
        #[serde(default)]
        is_error: bool,
    },
    ClockRead {
        call_id: String,
        unix_ms: i64,
    },
    RandomDrawn {
        call_id: String,
        bytes_hex: String,
    },
    CheckEvaluated {
        check_name: String,
        passed: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        score: Option<f64>,
        detail: String,
    },
    RunFinished {
        status: RunFinishStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_world_hash: Option<ContentHash>,
        summary: String,
    },
}

/// One sequenced entry in the immutable run log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogEntry {
    pub seq: StepSeq,
    pub event: LogEvent,
}

/// Complete ordered log for a single run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunLog {
    pub run_id: RunId,
    pub entries: Vec<LogEntry>,
}

/// Lifecycle phase of a folded [`RunState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum RunPhase {
    #[default]
    Pending,
    Running,
    Finished {
        status: RunFinishStatus,
    },
}

/// In-flight tool call waiting for its matching `ToolReplied` event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingToolCall {
    pub tool_name: String,
    pub arguments: serde_json::Value,
}

/// Normalized turn item retained inside [`RunState`] for replay and diffing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TranscriptItem {
    ModelCall {
        seq: StepSeq,
        call_id: String,
        model: String,
    },
    ModelReply {
        seq: StepSeq,
        call_id: String,
        outcome: ModelOutcome,
    },
    ToolCall {
        seq: StepSeq,
        call_id: String,
        tool_name: String,
        arguments: serde_json::Value,
    },
    ToolReply {
        seq: StepSeq,
        call_id: String,
        tool_name: String,
        output: serde_json::Value,
        is_error: bool,
    },
}

/// Evaluated check stored inside [`RunState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckRecord {
    pub seq: StepSeq,
    pub check_name: String,
    pub passed: bool,
    pub score: Option<f64>,
    pub detail: String,
}

/// Aggregated resource accounting folded across all model replies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
    pub latency_ms: u64,
    pub cost_micros: u64,
}

/// Serializable state bag owned by pure Directors (eliminates hidden closure counters).
pub type DirectorState = BTreeMap<String, serde_json::Value>;

/// Deterministic state folded from a prefix of [`LogEntry`] records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunState {
    pub run_id: Option<RunId>,
    pub case_id: Option<CaseId>,
    pub setup_hash: Option<SetupHash>,
    pub director_hash: Option<ContentHash>,
    pub parent_run: Option<RunId>,
    pub fork_after_step: Option<StepSeq>,
    pub fork_mode: Option<ForkMode>,
    pub prefix_rewritten: bool,
    pub projected_prefix_end_seq: Option<StepSeq>,
    pub overrides: Vec<Override>,
    pub phase: RunPhase,
    pub last_seq: Option<StepSeq>,
    pub step_count: u64,
    pub pending_model_calls: BTreeMap<String, InferenceRequest>,
    pub pending_tool_calls: BTreeMap<String, PendingToolCall>,
    pub transcript: Vec<TranscriptItem>,
    pub clock_reads: Vec<i64>,
    pub random_draws: Vec<String>,
    pub checks: Vec<CheckRecord>,
    pub usage: TokenUsage,
    pub final_world_hash: Option<ContentHash>,
    pub finish_summary: Option<String>,
    pub director_state: DirectorState,
    pub state_hash: ContentHash,
}

/// Trigger passed into [`Director::decide`] by the host Executor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Cause {
    RunInitialized,
    ModelReplied { call_id: String },
    ToolReplied { call_id: String },
    ClockRead { call_id: String },
    RandomDrawn { call_id: String },
    HorizonReached { limit: u64 },
}

/// Effectful command emitted by a pure [`Director`] for the host Executor to execute.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Command {
    CallModel {
        call_id: String,
        request: InferenceRequest,
    },
    CallTool {
        call_id: String,
        tool_name: String,
        arguments: serde_json::Value,
    },
    ReadClock {
        call_id: String,
    },
    DrawRandom {
        call_id: String,
        byte_len: usize,
    },
    RecordCheck {
        check_name: String,
        passed: bool,
        score: Option<f64>,
        detail: String,
    },
    FinishRun {
        status: RunFinishStatus,
        summary: String,
    },
}

/// Pure decision function at the heart of the Corbits Core loop.
pub trait Director {
    /// Returns the content hash identifying this director version.
    fn director_hash(&self) -> ContentHash;

    /// Computes the next commands from folded state and the triggering cause.
    ///
    /// # Errors
    /// Returns [`DirectorError`] if the state or policy forbids making a decision.
    fn decide(&self, state: &RunState, cause: &Cause) -> Result<Vec<Command>, DirectorError>;
}

/// Driven port for append-only run log persistence (plugged in by Layer 3).
pub trait LogStore {
    /// Appends a single entry to a run log.
    ///
    /// # Errors
    /// Returns [`PortError`] on sequence conflict or storage failure.
    fn append(&mut self, run_id: &RunId, entry: LogEntry) -> Result<(), PortError>;

    /// Reads all entries for a run in sequence order.
    ///
    /// # Errors
    /// Returns [`PortError::NotFound`] if the run does not exist.
    fn read_log(&self, run_id: &RunId) -> Result<Vec<LogEntry>, PortError>;

    /// Reads the prefix `0..=through_seq` for a run.
    ///
    /// # Errors
    /// Returns [`PortError::NotFound`] if the run does not exist or has fewer entries.
    fn read_prefix(&self, run_id: &RunId, through_seq: StepSeq)
    -> Result<Vec<LogEntry>, PortError>;

    /// Lists all stored run identifiers in deterministic order.
    ///
    /// # Errors
    /// Returns [`PortError`] on storage failure.
    fn list_runs(&self) -> Result<Vec<RunId>, PortError>;
}

/// Supporting port for content-addressed immutable blob storage (plugged in by Layer 3).
pub trait BlobStore {
    /// Stores raw bytes and returns their SHA-256 [`ContentHash`].
    ///
    /// # Errors
    /// Returns [`PortError`] on storage failure.
    fn put(&mut self, bytes: &[u8]) -> Result<ContentHash, PortError>;

    /// Retrieves raw bytes for a previously stored [`ContentHash`].
    ///
    /// # Errors
    /// Returns [`PortError::NotFound`] if no blob exists for the hash.
    fn get(&self, hash: &ContentHash) -> Result<Vec<u8>, PortError>;

    /// Reports whether a blob with the given hash exists.
    ///
    /// # Errors
    /// Returns [`PortError`] on storage failure.
    fn exists(&self, hash: &ContentHash) -> Result<bool, PortError>;
}

/// Pure in-memory [`LogStore`] suitable for WASM execution and deterministic tests.
#[derive(Debug, Clone, Default)]
pub struct MemoryLogStore {
    runs: BTreeMap<RunId, Vec<LogEntry>>,
}

/// Pure in-memory [`BlobStore`] suitable for WASM execution and deterministic tests.
#[derive(Debug, Clone, Default)]
pub struct MemoryBlobStore {
    blobs: BTreeMap<ContentHash, Vec<u8>>,
}

/// Inclusive lower threshold for a confident System One match.
pub const SYSTEM_ONE_MATCH_THRESHOLD: f64 = 0.7;

/// Inclusive upper threshold for a confident System One non-match.
pub const SYSTEM_ONE_NO_MATCH_THRESHOLD: f64 = 0.3;

const GENESIS_STATE_DOMAIN: &[u8] = b"corbits.eval.run_state.genesis.v1";
const STEP_HASH_DOMAIN: &[u8] = b"corbits.eval.run_state.step.v1";
const SNAPSHOT_HASH_DOMAIN: &str = "corbits.eval.run_state.snapshot.v1";
const LOG_HASH_DOMAIN: &str = "corbits.eval.run_log.v1";

impl InferenceParams {
    /// Merges any populated fields from `other` into `self`.
    pub const fn merge_from(&mut self, other: &Self) {
        if let Some(temperature) = other.temperature {
            self.temperature = Some(temperature);
        }
        if let Some(top_p) = other.top_p {
            self.top_p = Some(top_p);
        }
        if let Some(top_k) = other.top_k {
            self.top_k = Some(top_k);
        }
        if let Some(max_tokens) = other.max_tokens {
            self.max_tokens = Some(max_tokens);
        }
    }

    /// Returns `true` when all sampling parameter fields are unset.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.max_tokens.is_none()
    }
}

impl InferenceRequest {
    /// Applies any populated fields from [`InferenceParams`] onto this request.
    pub const fn apply_params(&mut self, params: &InferenceParams) {
        if let Some(temperature) = params.temperature {
            self.temperature = Some(temperature);
        }
        if let Some(top_p) = params.top_p {
            self.top_p = Some(top_p);
        }
        if let Some(top_k) = params.top_k {
            self.top_k = Some(top_k);
        }
        if let Some(max_tokens) = params.max_tokens {
            self.max_tokens = Some(max_tokens);
        }
    }

    /// Extracts the current sampling and token budget parameters from this request.
    #[must_use]
    pub const fn inference_params(&self) -> InferenceParams {
        InferenceParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            max_tokens: self.max_tokens,
        }
    }
}

impl Default for RunState {
    fn default() -> Self {
        Self::new()
    }
}

impl RunState {
    /// Creates an empty initial [`RunState`] before step 0 (`RunStarted`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            run_id: None,
            case_id: None,
            setup_hash: None,
            director_hash: None,
            parent_run: None,
            fork_after_step: None,
            fork_mode: None,
            prefix_rewritten: false,
            projected_prefix_end_seq: None,
            overrides: Vec::new(),
            phase: RunPhase::Pending,
            last_seq: None,
            step_count: 0,
            pending_model_calls: BTreeMap::new(),
            pending_tool_calls: BTreeMap::new(),
            transcript: Vec::new(),
            clock_reads: Vec::new(),
            random_draws: Vec::new(),
            checks: Vec::new(),
            usage: TokenUsage::default(),
            final_world_hash: None,
            finish_summary: None,
            director_state: BTreeMap::new(),
            state_hash: sha256_parts(&[GENESIS_STATE_DOMAIN]),
        }
    }

    /// Computes a canonical SHA-256 digest of the full folded state snapshot.
    ///
    /// # Errors
    /// Returns [`ReduceError::Serialization`] if serialization fails.
    pub fn compute_snapshot_hash(&self) -> Result<ContentHash, ReduceError> {
        sha256_json(SNAPSHOT_HASH_DOMAIN, self)
            .map_err(|err| ReduceError::Serialization(err.to_string()))
    }
}

impl RunLog {
    /// Computes the canonical SHA-256 digest over all log entries.
    ///
    /// # Errors
    /// Returns [`ReduceError::Serialization`] if serialization fails.
    pub fn log_hash(&self) -> Result<ContentHash, ReduceError> {
        sha256_json(LOG_HASH_DOMAIN, self)
            .map_err(|err| ReduceError::Serialization(err.to_string()))
    }
}

impl SystemOneDecision {
    /// Constructs a [`SystemOneDecision`] with validated probability and threshold band.
    ///
    /// # Errors
    /// Returns [`ProtocolError::InvalidProbability`] if `probability` is NaN or outside `[0.0, 1.0]`.
    pub fn new(
        question_id: impl Into<String>,
        probability: f64,
        rationale: impl Into<String>,
    ) -> Result<Self, ProtocolError> {
        let band = classify_system_one(probability)?;
        Ok(Self {
            question_id: question_id.into(),
            probability,
            band,
            rationale: rationale.into(),
        })
    }
}

impl MemoryLogStore {
    /// Creates an empty in-memory log store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl LogStore for MemoryLogStore {
    fn append(&mut self, run_id: &RunId, entry: LogEntry) -> Result<(), PortError> {
        let entries = self.runs.entry(run_id.clone()).or_default();
        let expected = u64::try_from(entries.len())
            .map_err(|_| PortError::Conflict("run log length overflow".to_owned()))?;
        if entry.seq.value() != expected {
            return Err(PortError::Conflict(format!(
                "expected seq {expected}, got {}",
                entry.seq
            )));
        }
        entries.push(entry);
        Ok(())
    }

    fn read_log(&self, run_id: &RunId) -> Result<Vec<LogEntry>, PortError> {
        self.runs
            .get(run_id)
            .cloned()
            .ok_or_else(|| PortError::NotFound(format!("run {run_id}")))
    }

    fn read_prefix(
        &self,
        run_id: &RunId,
        through_seq: StepSeq,
    ) -> Result<Vec<LogEntry>, PortError> {
        let entries = self
            .runs
            .get(run_id)
            .ok_or_else(|| PortError::NotFound(format!("run {run_id}")))?;
        let end_exclusive = usize::try_from(through_seq.value())
            .ok()
            .and_then(|idx| idx.checked_add(1))
            .ok_or_else(|| PortError::InvalidData("step sequence overflow".to_owned()))?;
        let slice = entries.get(..end_exclusive).ok_or_else(|| {
            PortError::NotFound(format!(
                "run {run_id} has only {} entries, cannot read through step {through_seq}",
                entries.len()
            ))
        })?;
        Ok(slice.to_vec())
    }

    fn list_runs(&self) -> Result<Vec<RunId>, PortError> {
        Ok(self.runs.keys().cloned().collect())
    }
}

impl MemoryBlobStore {
    /// Creates an empty in-memory blob store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl BlobStore for MemoryBlobStore {
    fn put(&mut self, bytes: &[u8]) -> Result<ContentHash, PortError> {
        let hash = sha256_bytes(bytes);
        self.blobs
            .entry(hash.clone())
            .or_insert_with(|| bytes.to_vec());
        Ok(hash)
    }

    fn get(&self, hash: &ContentHash) -> Result<Vec<u8>, PortError> {
        self.blobs
            .get(hash)
            .cloned()
            .ok_or_else(|| PortError::NotFound(format!("blob {hash}")))
    }

    fn exists(&self, hash: &ContentHash) -> Result<bool, PortError> {
        Ok(self.blobs.contains_key(hash))
    }
}

/// Classifies a System One calibrated probability into [`SystemOneBand`].
///
/// - `>= 0.7` => [`SystemOneBand::Match`]
/// - `<= 0.3` => [`SystemOneBand::NoMatch`]
/// - `(0.3, 0.7)` => [`SystemOneBand::Escalate`]
///
/// # Errors
/// Returns [`ProtocolError::InvalidProbability`] if `probability` is NaN or outside `[0.0, 1.0]`.
pub fn classify_system_one(probability: f64) -> Result<SystemOneBand, ProtocolError> {
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(ProtocolError::InvalidProbability(probability));
    }
    if probability >= SYSTEM_ONE_MATCH_THRESHOLD {
        return Ok(SystemOneBand::Match);
    }
    if probability <= SYSTEM_ONE_NO_MATCH_THRESHOLD {
        return Ok(SystemOneBand::NoMatch);
    }
    Ok(SystemOneBand::Escalate)
}

/// Pure state fold: applies one immutable [`LogEntry`] to [`RunState`].
///
/// # Errors
/// Returns [`ReduceError`] if sequence numbers are out of order, lifecycle invariants
/// are violated, or a reply does not match an in-flight call.
pub fn reduce(mut state: RunState, entry: &LogEntry) -> Result<RunState, ReduceError> {
    let expected_seq = match state.last_seq {
        None => StepSeq::new(0),
        Some(prev) => prev.next().ok_or(ReduceError::NonSequentialStep {
            expected: prev,
            got: entry.seq,
        })?,
    };
    if entry.seq != expected_seq {
        return Err(ReduceError::NonSequentialStep {
            expected: expected_seq,
            got: entry.seq,
        });
    }
    if matches!(state.phase, RunPhase::Finished { .. }) {
        return Err(ReduceError::AlreadyFinished);
    }

    apply_event(&mut state, entry)?;
    state.last_seq = Some(entry.seq);
    state.step_count = state.step_count.saturating_add(1);
    state.state_hash = chain_step_hash(&state.state_hash, entry)?;
    Ok(state)
}

/// Folds an ordered slice of [`LogEntry`] records from an initial [`RunState`].
///
/// # Errors
/// Returns [`ReduceError`] on the first invalid entry.
pub fn replay(entries: &[LogEntry]) -> Result<RunState, ReduceError> {
    let mut state = RunState::new();
    for entry in entries {
        state = reduce(state, entry)?;
    }
    Ok(state)
}

fn apply_event(state: &mut RunState, entry: &LogEntry) -> Result<(), ReduceError> {
    match &entry.event {
        LogEvent::RunStarted {
            run_id,
            case_id,
            setup_hash,
            director_hash,
            parent_run,
            fork_after_step,
            fork_mode,
            prefix_rewritten,
            projected_prefix_end_seq,
            overrides,
        } => {
            if state.phase != RunPhase::Pending {
                return Err(ReduceError::DuplicateRunStarted);
            }
            state.run_id = Some(run_id.clone());
            state.case_id = Some(case_id.clone());
            state.setup_hash = Some(setup_hash.clone());
            state.director_hash = Some(director_hash.clone());
            state.parent_run.clone_from(parent_run);
            state.fork_after_step = *fork_after_step;
            state.fork_mode = *fork_mode;
            state.prefix_rewritten = *prefix_rewritten;
            state.projected_prefix_end_seq = *projected_prefix_end_seq;
            state.overrides.clone_from(overrides);
            state.phase = RunPhase::Running;
            Ok(())
        }
        other => {
            if state.phase != RunPhase::Running {
                return Err(ReduceError::ExpectedRunStarted);
            }
            apply_running_event(state, entry.seq, other)
        }
    }
}

fn apply_running_event(
    state: &mut RunState,
    seq: StepSeq,
    event: &LogEvent,
) -> Result<(), ReduceError> {
    match event {
        LogEvent::RunStarted { .. } => Err(ReduceError::DuplicateRunStarted),
        LogEvent::ModelCalled { call_id, request } => {
            apply_model_called(state, seq, call_id, request)
        }
        LogEvent::ModelReplied { call_id, outcome } => {
            apply_model_replied(state, seq, call_id, outcome)
        }
        LogEvent::ToolCalled {
            call_id,
            tool_name,
            arguments,
        } => apply_tool_called(state, seq, call_id, tool_name, arguments),
        LogEvent::ToolReplied {
            call_id,
            tool_name,
            output,
            is_error,
        } => apply_tool_replied(state, seq, call_id, tool_name, output, *is_error),
        LogEvent::ClockRead { unix_ms, .. } => {
            state.clock_reads.push(*unix_ms);
            Ok(())
        }
        LogEvent::RandomDrawn { bytes_hex, .. } => {
            state.random_draws.push(bytes_hex.clone());
            Ok(())
        }
        LogEvent::CheckEvaluated {
            check_name,
            passed,
            score,
            detail,
        } => {
            state.checks.push(CheckRecord {
                seq,
                check_name: check_name.clone(),
                passed: *passed,
                score: *score,
                detail: detail.clone(),
            });
            Ok(())
        }
        LogEvent::RunFinished {
            status,
            final_world_hash,
            summary,
        } => {
            state.phase = RunPhase::Finished { status: *status };
            state.final_world_hash.clone_from(final_world_hash);
            state.finish_summary = Some(summary.clone());
            Ok(())
        }
    }
}

fn apply_model_called(
    state: &mut RunState,
    seq: StepSeq,
    call_id: &str,
    request: &InferenceRequest,
) -> Result<(), ReduceError> {
    if state.pending_model_calls.contains_key(call_id) {
        return Err(ReduceError::DuplicateCallId {
            call_id: call_id.to_owned(),
        });
    }
    state
        .pending_model_calls
        .insert(call_id.to_owned(), request.clone());
    state.transcript.push(TranscriptItem::ModelCall {
        seq,
        call_id: call_id.to_owned(),
        model: request.model.clone(),
    });
    Ok(())
}

fn apply_model_replied(
    state: &mut RunState,
    seq: StepSeq,
    call_id: &str,
    outcome: &ModelOutcome,
) -> Result<(), ReduceError> {
    if state.pending_model_calls.remove(call_id).is_none() {
        return Err(ReduceError::UnknownCallId {
            call_id: call_id.to_owned(),
        });
    }
    if let ModelOutcome::Ok { response } = outcome {
        state.usage.input_tokens = state
            .usage
            .input_tokens
            .saturating_add(response.usage.input_tokens);
        state.usage.output_tokens = state
            .usage
            .output_tokens
            .saturating_add(response.usage.output_tokens);
        state.usage.cached_input_tokens = state
            .usage
            .cached_input_tokens
            .saturating_add(response.usage.cached_input_tokens);
        state.usage.latency_ms = state.usage.latency_ms.saturating_add(response.latency_ms);
        state.usage.cost_micros = state.usage.cost_micros.saturating_add(response.cost_micros);
    }
    state.transcript.push(TranscriptItem::ModelReply {
        seq,
        call_id: call_id.to_owned(),
        outcome: outcome.clone(),
    });
    Ok(())
}

fn apply_tool_called(
    state: &mut RunState,
    seq: StepSeq,
    call_id: &str,
    tool_name: &str,
    arguments: &serde_json::Value,
) -> Result<(), ReduceError> {
    if state.pending_tool_calls.contains_key(call_id) {
        return Err(ReduceError::DuplicateCallId {
            call_id: call_id.to_owned(),
        });
    }
    state.pending_tool_calls.insert(
        call_id.to_owned(),
        PendingToolCall {
            tool_name: tool_name.to_owned(),
            arguments: arguments.clone(),
        },
    );
    state.transcript.push(TranscriptItem::ToolCall {
        seq,
        call_id: call_id.to_owned(),
        tool_name: tool_name.to_owned(),
        arguments: arguments.clone(),
    });
    Ok(())
}

fn apply_tool_replied(
    state: &mut RunState,
    seq: StepSeq,
    call_id: &str,
    tool_name: &str,
    output: &serde_json::Value,
    is_error: bool,
) -> Result<(), ReduceError> {
    let Some(pending) = state.pending_tool_calls.remove(call_id) else {
        return Err(ReduceError::UnknownCallId {
            call_id: call_id.to_owned(),
        });
    };
    if pending.tool_name != tool_name {
        return Err(ReduceError::ToolNameMismatch {
            call_id: call_id.to_owned(),
            expected: pending.tool_name,
            got: tool_name.to_owned(),
        });
    }
    state.transcript.push(TranscriptItem::ToolReply {
        seq,
        call_id: call_id.to_owned(),
        tool_name: tool_name.to_owned(),
        output: output.clone(),
        is_error,
    });
    Ok(())
}

fn chain_step_hash(prev: &ContentHash, entry: &LogEntry) -> Result<ContentHash, ReduceError> {
    let event_hash = sha256_json("corbits.eval.log_entry.v1", entry)
        .map_err(|err| ReduceError::Serialization(err.to_string()))?;
    let seq_bytes = entry.seq.value().to_be_bytes();
    Ok(sha256_parts(&[
        STEP_HASH_DOMAIN,
        prev.as_str().as_bytes(),
        &seq_bytes,
        event_hash.as_str().as_bytes(),
    ]))
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires a &T predicate"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}
