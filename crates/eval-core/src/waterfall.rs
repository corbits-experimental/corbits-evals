//! Evaluation Waterfall engine: setups, mid-run overrides, step-k prefix replay
//! verification, projected tool-rename history rewrites, and two-layer run diffs.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::keys::{ContentHash, RunId, SetupHash, StepSeq, sha256_json, sha256_parts};
pub use crate::protocol::{ForkMode, Override};
use crate::protocol::{
    InferenceContentPart, InferenceMessage, InferenceParams, InferenceRequest, InferenceResponse,
    InferenceRole, InferenceUsage, LogEntry, LogEvent, LogStore, ModelOutcome, PortError,
    ReduceError, RunLog, RunPhase, RunState, StopReason, ToolSpec, replay,
};

/// Errors returned while planning, projecting, replaying, or diffing waterfall runs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WaterfallError {
    #[error("cannot fork or replay an empty run log")]
    EmptyLog,
    #[error("fork step {fork_after} exceeds last log sequence {max_seq}")]
    ForkStepOutOfRange {
        fork_after: StepSeq,
        max_seq: StepSeq,
    },
    #[error("prefix replay hash mismatch: expected {expected}, got {got}")]
    PrefixReplayMismatch {
        expected: ContentHash,
        got: ContentHash,
    },
    #[error("override '{override_kind}' requires ForkMode::Projected, not SuffixOnly")]
    IncompatibleOverrideInSuffixOnly { override_kind: &'static str },
    #[error("tool not found in setup: {0}")]
    ToolNotFound(String),
    #[error("tool already exists in setup: {0}")]
    ToolAlreadyExists(String),
    #[error("horizon cap must be greater than zero")]
    ZeroHorizonCap,
    #[error("invalid inference parameters: {reason}")]
    InvalidInferenceParams { reason: String },
    #[error("invalid turn override at step {seq}: {reason}")]
    InvalidTurnOverride { seq: StepSeq, reason: String },
    #[error("invalid sweep configuration: {reason}")]
    InvalidSweep { reason: String },
    #[error("sweep requires {requested} cells, exceeding max_cells limit {max_cells}")]
    SweepCellLimitExceeded { requested: usize, max_cells: usize },
    #[error("reducer error: {0}")]
    Reduce(#[from] ReduceError),
    #[error("port error: {0}")]
    Port(#[from] PortError),
    #[error("serialization error: {0}")]
    Serialization(String),
}

/// Complete initial environment configuration for an evaluation run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Setup {
    pub system_prompt: String,
    pub model: String,
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
    #[serde(default)]
    pub adapters: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "InferenceParams::is_empty")]
    pub inference: InferenceParams,
    pub env_snapshot_hash: ContentHash,
}

/// Specification for branching a new rollout after step `fork_after_step`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForkSpec {
    pub parent_run: RunId,
    pub fork_after_step: StepSeq,
    #[serde(default)]
    pub overrides: Vec<Override>,
    pub mode: ForkMode,
    pub horizon_cap: u64,
    pub control_repeats: u32,
}

/// Persisted fork lineage recorded in [`LogEvent::RunStarted`] and surfaced on [`RunDiff`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForkLineage {
    pub run_id: Option<RunId>,
    pub parent_run: Option<RunId>,
    pub fork_after_step: Option<StepSeq>,
    pub fork_mode: Option<ForkMode>,
    pub prefix_rewritten: bool,
    pub projected_prefix_end_seq: Option<StepSeq>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overrides: Vec<Override>,
}

/// Verified prefix bundle ready for post-fork continuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixReplayProof {
    pub prefix_entries: Vec<LogEntry>,
    pub state: RunState,
    pub state_hash: ContentHash,
    pub snapshot_hash: ContentHash,
    pub projected_rewrites: u64,
    pub prefix_rewritten: bool,
    pub projected_prefix_end_seq: Option<StepSeq>,
    pub max_step_horizon: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_injected_messages: Vec<InferenceMessage>,
}

/// Layer-1 high-level contract and resource delta between a base run and a forked run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MilestoneDiff {
    pub base_phase: RunPhase,
    pub fork_phase: RunPhase,
    pub findings_added: Vec<String>,
    pub findings_removed: Vec<String>,
    pub findings_unchanged: Vec<String>,
    pub base_verdict: Option<String>,
    pub fork_verdict: Option<String>,
    pub verdict_changed: bool,
    pub input_token_delta: i64,
    pub output_token_delta: i64,
    pub cached_input_token_delta: i64,
    pub latency_ms_delta: i64,
    pub cost_micros_delta: i64,
    pub base_world_hash: Option<ContentHash>,
    pub fork_world_hash: Option<ContentHash>,
    pub world_hash_changed: bool,
}

/// Canonical turn category used for suffix trajectory diffing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnKind {
    ModelCall,
    ModelReply,
    ToolCall,
    ToolReply,
    Check,
    Finish,
}

/// Canonical turn signature `(kind, tool_name, args_hash)` compared by the Layer-2 suffix diff.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TurnSignature {
    pub kind: TurnKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    pub args_hash: ContentHash,
}

/// One edit operation produced by the deterministic LCS/Myers suffix diff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TurnDiffOp {
    Equal { signature: TurnSignature },
    Delete { signature: TurnSignature },
    Insert { signature: TurnSignature },
}

/// Layer-2 trajectory diff over canonical post-fork turn signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuffixTurnDiff {
    pub first_divergence: Option<usize>,
    pub operations: Vec<TurnDiffOp>,
}

/// Complete two-layer diff comparing a baseline run against a forked run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunDiff {
    pub base_run_id: Option<RunId>,
    pub fork_lineage: ForkLineage,
    pub milestone: MilestoneDiff,
    pub suffix: SuffixTurnDiff,
}

/// Multi-dimensional parameter grid expanded by [`expand_sweep_cells`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SweepAxis {
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub temperatures: Vec<f64>,
    #[serde(default)]
    pub top_ps: Vec<f64>,
    #[serde(default)]
    pub top_ks: Vec<u32>,
    #[serde(default)]
    pub max_tokens: Vec<u32>,
    #[serde(default)]
    pub system_prompts: Vec<String>,
}

/// One deterministic execution cell in an evaluation sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepCell {
    pub case_run_id: RunId,
    pub setup_label: String,
    pub repeat_idx: u32,
    pub overrides: Vec<Override>,
}

/// Validated, deterministically ordered sweep plan expanded lazily with `O(runs + setups)` memory.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepPlan {
    runs: Vec<RunId>,
    setups: Vec<(String, Vec<Override>)>,
    repeats: u32,
    total_cells: usize,
}

/// Deterministic iterator yielding [`SweepCell`] entries in `(case_run_id, setup_label, repeat_idx)` order.
#[derive(Debug, Clone)]
pub struct SweepCellIter<'a> {
    plan: &'a SweepPlan,
    run_idx: usize,
    setup_idx: usize,
    repeat_idx: u32,
    remaining: usize,
}

struct TurnOverrideIndex<'a> {
    drop_seqs: BTreeSet<StepSeq>,
    edit_map: BTreeMap<StepSeq, Vec<&'a InferenceMessage>>,
    inject_map: BTreeMap<StepSeq, Vec<&'a InferenceMessage>>,
}

/// Default post-fork horizon cap (`k + 50` steps) preventing runaway stochastic drift.
pub const DEFAULT_HORIZON_CAP: u64 = 50;

const SETUP_HASH_DOMAIN: &str = "corbits.eval.setup.v1";
const TURN_ARGS_DOMAIN: &str = "corbits.eval.turn_args.v1";

impl Setup {
    /// Computes the canonical [`SetupHash`] for this setup.
    ///
    /// # Errors
    /// Returns [`WaterfallError::Serialization`] if serialization fails.
    pub fn setup_hash(&self) -> Result<SetupHash, WaterfallError> {
        let hash = sha256_json(SETUP_HASH_DOMAIN, self)
            .map_err(|err| WaterfallError::Serialization(err.to_string()))?;
        Ok(SetupHash::new(hash))
    }
}

impl ForkSpec {
    /// Constructs a [`ForkSpec`] with the standard `k + 50` horizon cap and one control repeat.
    #[must_use]
    pub const fn new(
        parent_run: RunId,
        fork_after_step: StepSeq,
        overrides: Vec<Override>,
        mode: ForkMode,
    ) -> Self {
        Self {
            parent_run,
            fork_after_step,
            overrides,
            mode,
            horizon_cap: DEFAULT_HORIZON_CAP,
            control_repeats: 1,
        }
    }
}

/// Validates sampling and token-budget [`InferenceParams`] fail-closed.
///
/// # Errors
/// Returns [`WaterfallError::InvalidInferenceParams`] if `temperature` is non-finite or negative,
/// `top_p` is non-finite or outside `(0.0, 1.0]`, `top_k == 0`, or `max_tokens == 0`.
pub fn validate_inference_params(params: &InferenceParams) -> Result<(), WaterfallError> {
    if let Some(t) = params.temperature
        && (!t.is_finite() || t < 0.0)
    {
        return Err(WaterfallError::InvalidInferenceParams {
            reason: format!("temperature must be finite and >= 0.0, got {t}"),
        });
    }
    if let Some(p) = params.top_p
        && (!p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return Err(WaterfallError::InvalidInferenceParams {
            reason: format!("top_p must be finite and within (0.0, 1.0], got {p}"),
        });
    }
    if let Some(k) = params.top_k
        && k == 0
    {
        return Err(WaterfallError::InvalidInferenceParams {
            reason: "top_k must be >= 1, got 0".to_owned(),
        });
    }
    if let Some(mt) = params.max_tokens
        && mt == 0
    {
        return Err(WaterfallError::InvalidInferenceParams {
            reason: "max_tokens must be >= 1, got 0".to_owned(),
        });
    }
    Ok(())
}

/// Applies ordered [`Override`] mutations to produce a derived [`Setup`].
///
/// # Errors
/// Returns [`WaterfallError::ToolNotFound`] or [`WaterfallError::ToolAlreadyExists`]
/// when a tool override conflicts with the current tool set.
pub fn apply_overrides(base: &Setup, overrides: &[Override]) -> Result<Setup, WaterfallError> {
    let mut next = base.clone();
    for item in overrides {
        match item {
            Override::SystemPrompt { prompt } => {
                next.system_prompt.clone_from(prompt);
            }
            Override::Model { model } => {
                next.model.clone_from(model);
            }
            Override::AddTool { tool } => {
                if next.tools.iter().any(|existing| existing.name == tool.name) {
                    return Err(WaterfallError::ToolAlreadyExists(tool.name.clone()));
                }
                next.tools.push(tool.clone());
            }
            Override::RemoveTool { name } => {
                let before = next.tools.len();
                next.tools.retain(|existing| existing.name != *name);
                if next.tools.len() == before {
                    return Err(WaterfallError::ToolNotFound(name.clone()));
                }
            }
            Override::RenameTool { from, to } => {
                if next.tools.iter().any(|existing| existing.name == *to) {
                    return Err(WaterfallError::ToolAlreadyExists(to.clone()));
                }
                let Some(target) = next
                    .tools
                    .iter_mut()
                    .find(|existing| existing.name == *from)
                else {
                    return Err(WaterfallError::ToolNotFound(from.clone()));
                };
                target.name.clone_from(to);
            }
            Override::AdapterSwap { port, adapter_id } => {
                next.adapters.insert(port.clone(), adapter_id.clone());
            }
            Override::InferenceParams { params } => {
                validate_inference_params(params)?;
                next.inference.merge_from(params);
            }
            Override::EditTurn { .. } | Override::DropTurn { .. } | Override::InjectTurn { .. } => {
            }
        }
    }
    Ok(next)
}

/// Applies ordered [`Override`] mutations directly to a single [`InferenceRequest`]
/// (system prompt, model, sampling parameters, tools, and historical message tool parts).
pub fn apply_request_overrides(request: &mut InferenceRequest, overrides: &[Override]) {
    for item in overrides {
        match item {
            Override::SystemPrompt { prompt } => {
                request.system = Some(prompt.clone());
            }
            Override::Model { model } => {
                request.model.clone_from(model);
            }
            Override::AddTool { tool } => {
                if !request.tools.iter().any(|t| t.name == tool.name) {
                    request.tools.push(tool.clone());
                }
            }
            Override::RemoveTool { name } => {
                request.tools.retain(|t| t.name != *name);
            }
            Override::RenameTool { from, to } => {
                for spec in &mut request.tools {
                    if spec.name == *from {
                        spec.name.clone_from(to);
                    }
                }
            }
            Override::InferenceParams { params } => {
                request.apply_params(params);
            }
            Override::AdapterSwap { .. }
            | Override::EditTurn { .. }
            | Override::DropTurn { .. }
            | Override::InjectTurn { .. } => {}
        }
    }
    let mut ignored_rewrites = 0u64;
    for msg in &mut request.messages {
        rewrite_message(msg, overrides, &mut ignored_rewrites);
    }
}

impl SweepPlan {
    /// Validates runs, a [`SweepAxis`], control repeats, and an optional `max_cells` budget
    /// guardrail, returning a lazily iterable plan in deterministic `(case_run_id, setup_label, repeat_idx)` order.
    ///
    /// # Errors
    /// Returns [`WaterfallError::InvalidSweep`] on empty/duplicate runs, zero repeats,
    /// `Some(0)` `max_cells`, invalid/duplicate axis values, arithmetic overflow, or
    /// unallocatable setup counts; returns [`WaterfallError::SweepCellLimitExceeded`] when
    /// `max_cells` is `Some(limit)` and the Cartesian product exceeds `limit`.
    pub fn new(
        runs: &[RunId],
        axis: &SweepAxis,
        repeats: u32,
        max_cells: Option<usize>,
    ) -> Result<Self, WaterfallError> {
        validate_sweep_inputs(runs, axis, repeats, max_cells)?;
        let (setup_count, total_cells) =
            compute_sweep_counts(runs.len(), axis, repeats, max_cells)?;
        let setups = build_sweep_setups(axis, setup_count)?;
        let mut sorted_runs = runs.to_vec();
        sorted_runs.sort();
        Ok(Self {
            runs: sorted_runs,
            setups,
            repeats,
            total_cells,
        })
    }

    /// Total number of sweep cells represented by this plan.
    #[must_use]
    pub const fn total_cells(&self) -> usize {
        self.total_cells
    }

    /// Returns `true` when the plan contains zero cells.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_cells == 0
    }

    /// Streams every [`SweepCell`] lazily in deterministic `(case_run_id, setup_label, repeat_idx)` order.
    #[must_use]
    pub const fn iter(&self) -> SweepCellIter<'_> {
        SweepCellIter {
            plan: self,
            run_idx: 0,
            setup_idx: 0,
            repeat_idx: 0,
            remaining: self.total_cells,
        }
    }

    /// Materializes every [`SweepCell`] into a [`Vec`] using fallible allocation.
    ///
    /// # Errors
    /// Returns [`WaterfallError::InvalidSweep`] if the requested cell vector exceeds
    /// addressable memory or cannot be allocated in available memory.
    pub fn expand(&self) -> Result<Vec<SweepCell>, WaterfallError> {
        let max_alloc_cells = isize::MAX
            .unsigned_abs()
            .checked_div(size_of::<SweepCell>())
            .unwrap_or(0);
        if self.total_cells > max_alloc_cells {
            return Err(WaterfallError::InvalidSweep {
                reason: format!(
                    "requested {} sweep cells cannot be allocated in available memory",
                    self.total_cells
                ),
            });
        }
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(self.total_cells)
            .map_err(|_| WaterfallError::InvalidSweep {
                reason: format!(
                    "requested {} sweep cells cannot be allocated in available memory",
                    self.total_cells
                ),
            })?;
        cells.extend(self.iter());
        Ok(cells)
    }
}

impl<'a> IntoIterator for &'a SweepPlan {
    type Item = SweepCell;
    type IntoIter = SweepCellIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl Iterator for SweepCellIter<'_> {
    type Item = SweepCell;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let run_id = self.plan.runs.get(self.run_idx)?;
        let (setup_label, overrides) = self.plan.setups.get(self.setup_idx)?;
        let cell = SweepCell {
            case_run_id: run_id.clone(),
            setup_label: setup_label.clone(),
            repeat_idx: self.repeat_idx,
            overrides: overrides.clone(),
        };
        self.remaining = self.remaining.saturating_sub(1);
        self.repeat_idx = self.repeat_idx.saturating_add(1);
        if self.repeat_idx >= self.plan.repeats {
            self.repeat_idx = 0;
            self.setup_idx = self.setup_idx.saturating_add(1);
            if self.setup_idx >= self.plan.setups.len() {
                self.setup_idx = 0;
                self.run_idx = self.run_idx.saturating_add(1);
            }
        }
        Some(cell)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for SweepCellIter<'_> {}

/// Expands runs, a [`SweepAxis`], and control repeats into a deterministically ordered
/// list of [`SweepCell`] tasks, enforcing an optional `max_cells` budget guardrail.
///
/// # Errors
/// Returns [`WaterfallError::InvalidSweep`] on empty runs, zero repeats, `Some(0)` `max_cells`,
/// non-finite floats, overflow, or unallocatable cell counts, or
/// [`WaterfallError::SweepCellLimitExceeded`] when the Cartesian product exceeds `max_cells`.
pub fn expand_sweep_cells(
    runs: &[RunId],
    axis: &SweepAxis,
    repeats: u32,
    max_cells: Option<usize>,
) -> Result<Vec<SweepCell>, WaterfallError> {
    SweepPlan::new(runs, axis, repeats, max_cells)?.expand()
}

fn validate_sweep_inputs(
    runs: &[RunId],
    axis: &SweepAxis,
    repeats: u32,
    max_cells: Option<usize>,
) -> Result<(), WaterfallError> {
    if runs.is_empty() {
        return Err(WaterfallError::InvalidSweep {
            reason: "at least one run is required".to_owned(),
        });
    }
    let mut seen_runs = BTreeSet::new();
    for run in runs {
        if !seen_runs.insert(run.as_str()) {
            return Err(WaterfallError::InvalidSweep {
                reason: format!("duplicate run '{run}' in sweep"),
            });
        }
    }
    if repeats == 0 {
        return Err(WaterfallError::InvalidSweep {
            reason: "repeats must be at least 1".to_owned(),
        });
    }
    if max_cells == Some(0) {
        return Err(WaterfallError::InvalidSweep {
            reason: "max_cells must be greater than 0".to_owned(),
        });
    }
    validate_sweep_axis(axis)
}

fn validate_sweep_axis(axis: &SweepAxis) -> Result<(), WaterfallError> {
    reject_duplicate_strings(&axis.models, "model")?;
    reject_duplicate_strings(&axis.system_prompts, "system_prompt")?;

    let mut seen_temps = BTreeSet::new();
    for &t in &axis.temperatures {
        validate_inference_params(&InferenceParams {
            temperature: Some(t),
            ..InferenceParams::default()
        })
        .map_err(|err| WaterfallError::InvalidSweep {
            reason: err.to_string(),
        })?;
        let key = normalize_f64_bits(t);
        if !seen_temps.insert(key) {
            return Err(WaterfallError::InvalidSweep {
                reason: format!("duplicate temperature {t} in sweep axis"),
            });
        }
    }

    let mut seen_top_ps = BTreeSet::new();
    for &p in &axis.top_ps {
        validate_inference_params(&InferenceParams {
            top_p: Some(p),
            ..InferenceParams::default()
        })
        .map_err(|err| WaterfallError::InvalidSweep {
            reason: err.to_string(),
        })?;
        let key = normalize_f64_bits(p);
        if !seen_top_ps.insert(key) {
            return Err(WaterfallError::InvalidSweep {
                reason: format!("duplicate top_p {p} in sweep axis"),
            });
        }
    }

    validate_u32_axis(&axis.top_ks, "top_k")?;
    validate_u32_axis(&axis.max_tokens, "max_tokens")?;
    Ok(())
}

fn reject_duplicate_strings(values: &[String], axis_name: &str) -> Result<(), WaterfallError> {
    let mut seen = BTreeSet::new();
    for item in values {
        if !seen.insert(item.as_str()) {
            return Err(WaterfallError::InvalidSweep {
                reason: format!("duplicate {axis_name} '{item}' in sweep axis"),
            });
        }
    }
    Ok(())
}

fn validate_u32_axis(values: &[u32], axis_name: &str) -> Result<(), WaterfallError> {
    let mut seen = BTreeSet::new();
    for &val in values {
        if val == 0 {
            return Err(WaterfallError::InvalidSweep {
                reason: format!("{axis_name} must be >= 1, got 0"),
            });
        }
        if !seen.insert(val) {
            return Err(WaterfallError::InvalidSweep {
                reason: format!("duplicate {axis_name} {val} in sweep axis"),
            });
        }
    }
    Ok(())
}

fn normalize_f64_bits(val: f64) -> u64 {
    if val == 0.0 {
        0.0_f64.to_bits()
    } else {
        val.to_bits()
    }
}

fn compute_sweep_counts(
    run_count: usize,
    axis: &SweepAxis,
    repeats: u32,
    max_cells: Option<usize>,
) -> Result<(usize, usize), WaterfallError> {
    let rep_usize = usize::try_from(repeats).map_err(|_| WaterfallError::InvalidSweep {
        reason: "repeats exceeds addressable memory".to_owned(),
    })?;
    let axis_dims = [
        axis.models.len().max(1),
        axis.temperatures.len().max(1),
        axis.top_ps.len().max(1),
        axis.top_ks.len().max(1),
        axis.max_tokens.len().max(1),
        axis.system_prompts.len().max(1),
    ];
    let mut setup_count: usize = 1;
    for dim in axis_dims {
        setup_count = checked_mul_cells(setup_count, dim, max_cells)?;
    }
    let total = checked_mul_cells(setup_count, run_count, max_cells)?;
    let total = checked_mul_cells(total, rep_usize, max_cells)?;
    if let Some(limit) = max_cells
        && total > limit
    {
        return Err(WaterfallError::SweepCellLimitExceeded {
            requested: total,
            max_cells: limit,
        });
    }
    Ok((setup_count, total))
}

fn checked_mul_cells(
    lhs: usize,
    rhs: usize,
    max_cells: Option<usize>,
) -> Result<usize, WaterfallError> {
    if let Some(product) = lhs.checked_mul(rhs) {
        return Ok(product);
    }
    if let Some(limit) = max_cells
        && limit < usize::MAX
    {
        return Err(WaterfallError::SweepCellLimitExceeded {
            requested: usize::MAX,
            max_cells: limit,
        });
    }
    Err(WaterfallError::InvalidSweep {
        reason: "sweep cell count overflows addressable memory".to_owned(),
    })
}

fn build_sweep_setups(
    axis: &SweepAxis,
    setup_count: usize,
) -> Result<Vec<(String, Vec<Override>)>, WaterfallError> {
    let max_alloc_setups = isize::MAX
        .unsigned_abs()
        .checked_div(size_of::<(String, Vec<Override>)>())
        .unwrap_or(0);
    if setup_count > max_alloc_setups {
        return Err(WaterfallError::InvalidSweep {
            reason: format!(
                "requested {setup_count} sweep setups cannot be allocated in available memory"
            ),
        });
    }
    let mut setups = Vec::new();
    setups
        .try_reserve_exact(setup_count)
        .map_err(|_| WaterfallError::InvalidSweep {
            reason: format!(
                "requested {setup_count} sweep setups cannot be allocated in available memory"
            ),
        })?;

    let models: Vec<Option<&str>> = if axis.models.is_empty() {
        vec![None]
    } else {
        axis.models.iter().map(|s| Some(s.as_str())).collect()
    };
    let temps: Vec<Option<f64>> = if axis.temperatures.is_empty() {
        vec![None]
    } else {
        axis.temperatures.iter().copied().map(Some).collect()
    };
    let nucleus_ps: Vec<Option<f64>> = if axis.top_ps.is_empty() {
        vec![None]
    } else {
        axis.top_ps.iter().copied().map(Some).collect()
    };
    let k_limits: Vec<Option<u32>> = if axis.top_ks.is_empty() {
        vec![None]
    } else {
        axis.top_ks.iter().copied().map(Some).collect()
    };
    let max_toks: Vec<Option<u32>> = if axis.max_tokens.is_empty() {
        vec![None]
    } else {
        axis.max_tokens.iter().copied().map(Some).collect()
    };
    let prompts: Vec<Option<(usize, &str)>> = if axis.system_prompts.is_empty() {
        vec![None]
    } else {
        axis.system_prompts
            .iter()
            .enumerate()
            .map(|(i, s)| Some((i, s.as_str())))
            .collect()
    };

    for &model in &models {
        for &temperature in &temps {
            for &nucleus_p in &nucleus_ps {
                for &k_limit in &k_limits {
                    for &max_tokens in &max_toks {
                        for &prompt in &prompts {
                            setups.push(build_one_sweep_setup(
                                model,
                                InferenceParams {
                                    temperature,
                                    top_p: nucleus_p,
                                    top_k: k_limit,
                                    max_tokens,
                                },
                                prompt,
                            ));
                        }
                    }
                }
            }
        }
    }
    setups.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(setups)
}

fn build_one_sweep_setup(
    model: Option<&str>,
    params: InferenceParams,
    prompt: Option<(usize, &str)>,
) -> (String, Vec<Override>) {
    let mut labels = Vec::new();
    let mut overrides = Vec::new();
    if let Some(m) = model {
        labels.push(format!("model={m}"));
        overrides.push(Override::Model {
            model: m.to_owned(),
        });
    }
    if let Some(t) = params.temperature {
        labels.push(format!("temp={t}"));
    }
    if let Some(p) = params.top_p {
        labels.push(format!("top_p={p}"));
    }
    if let Some(k) = params.top_k {
        labels.push(format!("top_k={k}"));
    }
    if let Some(mt) = params.max_tokens {
        labels.push(format!("max_tokens={mt}"));
    }
    if !params.is_empty() {
        overrides.push(Override::InferenceParams { params });
    }
    if let Some((idx, text)) = prompt {
        labels.push(format!("prompt=p{idx}"));
        overrides.push(Override::SystemPrompt {
            prompt: text.to_owned(),
        });
    }
    let setup_label = if labels.is_empty() {
        "baseline".to_owned()
    } else {
        labels.join(",")
    };
    (setup_label, overrides)
}

/// Verifies deterministic prefix replay by folding the prefix twice independently
/// and asserting byte-identical [`RunState`], chained `state_hash`, and snapshot digest.
///
/// # Errors
/// Returns [`WaterfallError::EmptyLog`], [`WaterfallError::Reduce`], or
/// [`WaterfallError::PrefixReplayMismatch`] if replay is invalid or diverges from `expected_hash`.
pub fn verify_prefix_replay(
    prefix: &[LogEntry],
    expected_hash: Option<&ContentHash>,
) -> Result<(RunState, ContentHash), WaterfallError> {
    if prefix.is_empty() {
        return Err(WaterfallError::EmptyLog);
    }
    let first = replay(prefix)?;
    let second = replay(prefix)?;
    if first != second || first.state_hash != second.state_hash {
        return Err(WaterfallError::PrefixReplayMismatch {
            expected: first.state_hash,
            got: second.state_hash,
        });
    }
    let first_snap = first.compute_snapshot_hash()?;
    let second_snap = second.compute_snapshot_hash()?;
    if first_snap != second_snap {
        return Err(WaterfallError::PrefixReplayMismatch {
            expected: first_snap,
            got: second_snap,
        });
    }
    if let Some(expected) = expected_hash
        && &first.state_hash != expected
    {
        return Err(WaterfallError::PrefixReplayMismatch {
            expected: expected.clone(),
            got: first.state_hash,
        });
    }
    Ok((first, first_snap))
}

/// Loads the parent prefix `0..=fork_after_step`, validates or projects overrides according to
/// [`ForkMode`], and proves deterministic prefix replay before branching.
///
/// # Errors
/// Returns [`WaterfallError`] if the fork step is out of range, an override is incompatible with
/// [`ForkMode::SuffixOnly`], or replay verification fails.
pub fn load_and_prepare_prefix(
    store: &dyn LogStore,
    spec: &ForkSpec,
) -> Result<PrefixReplayProof, WaterfallError> {
    if spec.horizon_cap == 0 {
        return Err(WaterfallError::ZeroHorizonCap);
    }
    for item in &spec.overrides {
        if let Override::InferenceParams { params } = item {
            validate_inference_params(params)?;
        }
    }
    let full_log = store.read_log(&spec.parent_run)?;
    let Some(last_entry) = full_log.last() else {
        return Err(WaterfallError::EmptyLog);
    };
    if spec.fork_after_step > last_entry.seq {
        return Err(WaterfallError::ForkStepOutOfRange {
            fork_after: spec.fork_after_step,
            max_seq: last_entry.seq,
        });
    }
    let raw_prefix = store.read_prefix(&spec.parent_run, spec.fork_after_step)?;

    let (prepared, projected_rewrites, pending_injected_messages) = match spec.mode {
        ForkMode::SuffixOnly => {
            ensure_suffix_only_compatible(&spec.overrides)?;
            (raw_prefix, 0, Vec::new())
        }
        ForkMode::Projected => project_prefix(&raw_prefix, &spec.overrides)?,
    };

    let (state, snapshot_hash) = verify_prefix_replay(&prepared, None)?;
    let state_hash = state.state_hash.clone();
    let projected_prefix_end_seq = prepared.last().map(|entry| entry.seq);
    let prefix_rewritten = projected_rewrites > 0;
    let max_step_horizon = state.step_count.saturating_add(spec.horizon_cap);

    Ok(PrefixReplayProof {
        prefix_entries: prepared,
        state,
        state_hash,
        snapshot_hash,
        projected_rewrites,
        prefix_rewritten,
        projected_prefix_end_seq,
        max_step_horizon,
        pending_injected_messages,
    })
}

/// Computes the two-layer diff (Layer-1 milestone/contract + Layer-2 canonical suffix turns)
/// between a baseline run and a forked run.
///
/// Slices the baseline run at `parent_fork_after_step` and the forked run at
/// `fork_projected_prefix_end_seq` (when persisted) so `Projected` `RemoveTool` rewrites
/// never swallow post-fork suffix events.
///
/// # Errors
/// Returns [`WaterfallError`] if either run log fails deterministic replay or canonical hashing.
pub fn diff_runs(
    base: &RunLog,
    fork: &RunLog,
    fork_after_step: Option<StepSeq>,
) -> Result<RunDiff, WaterfallError> {
    let base_state = replay(&base.entries)?;
    let fork_state = replay(&fork.entries)?;

    let base_cut = fork_after_step.or(fork_state.fork_after_step);
    let fork_cut = match fork_after_step {
        Some(explicit)
            if fork_state.fork_after_step.is_some()
                && fork_state.fork_after_step != Some(explicit) =>
        {
            Some(explicit)
        }
        _ => fork_state.projected_prefix_end_seq.or(base_cut),
    };

    let milestone = build_milestone_diff(&base_state, &fork_state);
    let base_sigs = extract_suffix_signatures(&base.entries, base_cut)?;
    let fork_sigs = extract_suffix_signatures(&fork.entries, fork_cut)?;
    let operations = diff_turn_signatures(&base_sigs, &fork_sigs);
    let first_divergence = operations
        .iter()
        .position(|op| !matches!(op, TurnDiffOp::Equal { .. }));

    let fork_lineage = ForkLineage {
        run_id: fork_state
            .run_id
            .clone()
            .or_else(|| Some(fork.run_id.clone())),
        parent_run: fork_state.parent_run.clone(),
        fork_after_step: fork_state.fork_after_step.or(base_cut),
        fork_mode: fork_state.fork_mode,
        prefix_rewritten: fork_state.prefix_rewritten,
        projected_prefix_end_seq: fork_state.projected_prefix_end_seq.or(fork_cut),
        overrides: fork_state.overrides,
    };

    Ok(RunDiff {
        base_run_id: base_state.run_id.or_else(|| Some(base.run_id.clone())),
        fork_lineage,
        milestone,
        suffix: SuffixTurnDiff {
            first_divergence,
            operations,
        },
    })
}

/// Computes a deterministic shortest-edit diff over two slices of [`TurnSignature`].
#[must_use]
pub fn diff_turn_signatures(base: &[TurnSignature], fork: &[TurnSignature]) -> Vec<TurnDiffOp> {
    let n = base.len();
    let m = fork.len();
    let cols = m.saturating_add(1);
    let mut dp = vec![0usize; n.saturating_add(1).saturating_mul(cols)];

    for i in (0..n).rev() {
        for j in (0..m).rev() {
            let next_i = i.saturating_add(1);
            let next_j = j.saturating_add(1);
            let best = if base.get(i) == fork.get(j) {
                dp.get(next_i.saturating_mul(cols).saturating_add(next_j))
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(1)
            } else {
                let down = dp
                    .get(next_i.saturating_mul(cols).saturating_add(j))
                    .copied()
                    .unwrap_or(0);
                let right = dp
                    .get(i.saturating_mul(cols).saturating_add(next_j))
                    .copied()
                    .unwrap_or(0);
                down.max(right)
            };
            if let Some(cell) = dp.get_mut(i.saturating_mul(cols).saturating_add(j)) {
                *cell = best;
            }
        }
    }

    let mut ops = Vec::with_capacity(n.saturating_add(m));
    let mut i = 0usize;
    let mut j = 0usize;
    while i < n && j < m {
        if let (Some(b), Some(f)) = (base.get(i), fork.get(j))
            && b == f
        {
            ops.push(TurnDiffOp::Equal {
                signature: b.clone(),
            });
            i = i.saturating_add(1);
            j = j.saturating_add(1);
            continue;
        }
        let down = dp
            .get(i.saturating_add(1).saturating_mul(cols).saturating_add(j))
            .copied()
            .unwrap_or(0);
        let right = dp
            .get(i.saturating_mul(cols).saturating_add(j.saturating_add(1)))
            .copied()
            .unwrap_or(0);
        if down >= right {
            if let Some(b) = base.get(i) {
                ops.push(TurnDiffOp::Delete {
                    signature: b.clone(),
                });
            }
            i = i.saturating_add(1);
        } else {
            if let Some(f) = fork.get(j) {
                ops.push(TurnDiffOp::Insert {
                    signature: f.clone(),
                });
            }
            j = j.saturating_add(1);
        }
    }
    while let Some(b) = base.get(i) {
        ops.push(TurnDiffOp::Delete {
            signature: b.clone(),
        });
        i = i.saturating_add(1);
    }
    while let Some(f) = fork.get(j) {
        ops.push(TurnDiffOp::Insert {
            signature: f.clone(),
        });
        j = j.saturating_add(1);
    }
    ops
}

fn ensure_suffix_only_compatible(overrides: &[Override]) -> Result<(), WaterfallError> {
    for item in overrides {
        match item {
            Override::RenameTool { .. } => {
                return Err(WaterfallError::IncompatibleOverrideInSuffixOnly {
                    override_kind: "rename_tool",
                });
            }
            Override::RemoveTool { .. } => {
                return Err(WaterfallError::IncompatibleOverrideInSuffixOnly {
                    override_kind: "remove_tool",
                });
            }
            Override::EditTurn { .. } => {
                return Err(WaterfallError::IncompatibleOverrideInSuffixOnly {
                    override_kind: "edit_turn",
                });
            }
            Override::DropTurn { .. } => {
                return Err(WaterfallError::IncompatibleOverrideInSuffixOnly {
                    override_kind: "drop_turn",
                });
            }
            Override::InjectTurn { .. } => {
                return Err(WaterfallError::IncompatibleOverrideInSuffixOnly {
                    override_kind: "inject_turn",
                });
            }
            Override::SystemPrompt { .. }
            | Override::Model { .. }
            | Override::AddTool { .. }
            | Override::AdapterSwap { .. }
            | Override::InferenceParams { .. } => {}
        }
    }
    Ok(())
}

#[derive(Default)]
struct PrefixProjectionState {
    dropped_model_calls: BTreeSet<String>,
    dropped_tool_calls: BTreeSet<String>,
    unmatched_dropped_models: BTreeMap<String, StepSeq>,
    unmatched_dropped_tools: BTreeMap<String, StepSeq>,
    dropped_messages: Vec<InferenceMessage>,
    replaced_messages: Vec<(InferenceMessage, InferenceMessage)>,
    edited_tool_results: BTreeMap<String, (String, bool)>,
    pending_injected: Vec<InferenceMessage>,
    last_request: Option<InferenceRequest>,
    history_messages: Vec<InferenceMessage>,
    inject_counter: u64,
    rewrites: u64,
}

fn project_prefix(
    prefix: &[LogEntry],
    overrides: &[Override],
) -> Result<(Vec<LogEntry>, u64, Vec<InferenceMessage>), WaterfallError> {
    let Some(last_entry) = prefix.last() else {
        return Err(WaterfallError::EmptyLog);
    };
    let index = index_turn_overrides(last_entry.seq, overrides)?;
    let mut seen_call_ids = collect_prefix_call_ids(prefix);
    let mut projected = Vec::with_capacity(prefix.len());
    let mut state = PrefixProjectionState::default();

    for entry in prefix {
        let drop_entry = should_drop_prefix_entry(entry, &index.drop_seqs, &mut state)?;
        if !drop_entry {
            let mut event = entry.event.clone();
            if let LogEvent::ModelCalled { request, .. } = &mut event {
                propagate_history_into_request(request, &mut state);
            }
            if let Some(edits) = index.edit_map.get(&entry.seq) {
                for msg in edits {
                    apply_turn_edit(&mut event, entry.seq, msg, &mut state)?;
                    state.rewrites = state.rewrites.saturating_add(1);
                }
            }
            let drop_by_tool = rewrite_event(&mut event, overrides, &mut state.rewrites);
            if drop_by_tool {
                if let LogEvent::ToolCalled { call_id, .. } = &event {
                    state.dropped_tool_calls.insert(call_id.clone());
                }
            } else {
                update_projection_context(
                    &event,
                    &mut state.last_request,
                    &mut state.history_messages,
                );
                push_projected(&mut projected, event);
            }
        }

        if let Some(injections) = index.inject_map.get(&entry.seq) {
            for msg in injections {
                emit_injected_turn(
                    &mut projected,
                    entry.seq,
                    msg,
                    &mut state,
                    &mut seen_call_ids,
                    overrides,
                )?;
                state.rewrites = state.rewrites.saturating_add(1);
            }
        }
    }

    verify_no_unmatched_drops(&state)?;
    Ok((projected, state.rewrites, state.pending_injected))
}

fn verify_no_unmatched_drops(state: &PrefixProjectionState) -> Result<(), WaterfallError> {
    if let Some((call_id, &seq)) = state.unmatched_dropped_tools.iter().next() {
        return Err(WaterfallError::InvalidTurnOverride {
            seq,
            reason: format!(
                "DropTurn at step {seq} drops ToolCalled '{call_id}' whose ToolReplied is not in the prefix"
            ),
        });
    }
    if let Some((call_id, &seq)) = state.unmatched_dropped_models.iter().next() {
        return Err(WaterfallError::InvalidTurnOverride {
            seq,
            reason: format!(
                "DropTurn at step {seq} drops ModelCalled '{call_id}' whose ModelReplied is not in the prefix"
            ),
        });
    }
    Ok(())
}

fn propagate_history_into_request(
    request: &mut InferenceRequest,
    state: &mut PrefixProjectionState,
) {
    let mut updated_messages = Vec::with_capacity(request.messages.len());
    for mut msg in std::mem::take(&mut request.messages) {
        if state.dropped_messages.iter().any(|dropped| dropped == &msg) {
            continue;
        }
        if let Some((_, replacement)) = state
            .replaced_messages
            .iter()
            .rev()
            .find(|(old, _)| old == &msg)
        {
            msg = replacement.clone();
        }
        let mut kept_parts = Vec::with_capacity(msg.content.len());
        for part in msg.content {
            match part {
                InferenceContentPart::ToolCall { ref id, .. }
                    if state.dropped_tool_calls.contains(id) => {}
                InferenceContentPart::ToolResult {
                    ref tool_call_id, ..
                } if state.dropped_tool_calls.contains(tool_call_id) => {}
                InferenceContentPart::ToolResult {
                    tool_call_id,
                    name,
                    content,
                    is_error,
                } => {
                    let (next_content, next_err) = state
                        .edited_tool_results
                        .get(&tool_call_id)
                        .map_or((content, is_error), |(c, e)| (c.clone(), *e));
                    kept_parts.push(InferenceContentPart::ToolResult {
                        tool_call_id,
                        name,
                        content: next_content,
                        is_error: next_err,
                    });
                }
                other => kept_parts.push(other),
            }
        }
        if !kept_parts.is_empty() {
            msg.content = kept_parts;
            updated_messages.push(msg);
        }
    }
    request.messages = updated_messages;

    for injected in std::mem::take(&mut state.pending_injected) {
        if injected.role == InferenceRole::System {
            request.system = Some(join_message_text(&injected));
        } else {
            request.messages.push(injected);
        }
    }
}

fn index_turn_overrides<'a>(
    max_seq: StepSeq,
    overrides: &'a [Override],
) -> Result<TurnOverrideIndex<'a>, WaterfallError> {
    let mut drop_seqs: BTreeSet<StepSeq> = BTreeSet::new();
    let mut edit_map: BTreeMap<StepSeq, Vec<&'a InferenceMessage>> = BTreeMap::new();
    let mut inject_map: BTreeMap<StepSeq, Vec<&'a InferenceMessage>> = BTreeMap::new();

    for item in overrides {
        match item {
            Override::DropTurn { seq } => {
                validate_mutable_seq(*seq, max_seq, "drop")?;
                drop_seqs.insert(*seq);
            }
            Override::EditTurn { seq, message } => {
                validate_mutable_seq(*seq, max_seq, "edit")?;
                edit_map.entry(*seq).or_default().push(message);
            }
            Override::InjectTurn { after_seq, message } => {
                if *after_seq > max_seq {
                    return Err(WaterfallError::InvalidTurnOverride {
                        seq: *after_seq,
                        reason: format!("inject target exceeds prefix max seq {max_seq}"),
                    });
                }
                inject_map.entry(*after_seq).or_default().push(message);
            }
            Override::SystemPrompt { .. }
            | Override::Model { .. }
            | Override::AddTool { .. }
            | Override::RemoveTool { .. }
            | Override::RenameTool { .. }
            | Override::AdapterSwap { .. }
            | Override::InferenceParams { .. } => {}
        }
    }

    Ok(TurnOverrideIndex {
        drop_seqs,
        edit_map,
        inject_map,
    })
}

fn validate_mutable_seq(
    seq: StepSeq,
    max_seq: StepSeq,
    verb: &'static str,
) -> Result<(), WaterfallError> {
    if seq.value() == 0 {
        return Err(WaterfallError::InvalidTurnOverride {
            seq,
            reason: format!("cannot {verb} RunStarted at step 0"),
        });
    }
    if seq > max_seq {
        return Err(WaterfallError::InvalidTurnOverride {
            seq,
            reason: format!("{verb} target exceeds prefix max seq {max_seq}"),
        });
    }
    Ok(())
}

fn collect_prefix_call_ids(prefix: &[LogEntry]) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    for entry in prefix {
        match &entry.event {
            LogEvent::ModelCalled { call_id, .. }
            | LogEvent::ModelReplied { call_id, .. }
            | LogEvent::ToolCalled { call_id, .. }
            | LogEvent::ToolReplied { call_id, .. } => {
                seen.insert(call_id.clone());
            }
            LogEvent::RunStarted { .. }
            | LogEvent::ClockRead { .. }
            | LogEvent::RandomDrawn { .. }
            | LogEvent::CheckEvaluated { .. }
            | LogEvent::RunFinished { .. } => {}
        }
    }
    seen
}

fn should_drop_prefix_entry(
    entry: &LogEntry,
    drop_seqs: &BTreeSet<StepSeq>,
    state: &mut PrefixProjectionState,
) -> Result<bool, WaterfallError> {
    if drop_seqs.contains(&entry.seq) {
        match &entry.event {
            LogEvent::ModelCalled { call_id, .. } => {
                state.dropped_model_calls.insert(call_id.clone());
                state
                    .unmatched_dropped_models
                    .insert(call_id.clone(), entry.seq);
            }
            LogEvent::ToolCalled { call_id, .. } => {
                state.dropped_tool_calls.insert(call_id.clone());
                state
                    .unmatched_dropped_tools
                    .insert(call_id.clone(), entry.seq);
            }
            LogEvent::ModelReplied { call_id, outcome } => {
                if !state.dropped_model_calls.contains(call_id) {
                    return Err(WaterfallError::InvalidTurnOverride {
                        seq: entry.seq,
                        reason: format!(
                            "cannot drop ModelReplied '{call_id}' at step {} without dropping its ModelCalled",
                            entry.seq
                        ),
                    });
                }
                state.unmatched_dropped_models.remove(call_id);
                if let ModelOutcome::Ok { response } = outcome {
                    state.dropped_messages.push(response.message.clone());
                }
            }
            LogEvent::ToolReplied { call_id, .. } => {
                if !state.dropped_tool_calls.contains(call_id) {
                    return Err(WaterfallError::InvalidTurnOverride {
                        seq: entry.seq,
                        reason: format!(
                            "cannot drop ToolReplied '{call_id}' at step {} without dropping its ToolCalled",
                            entry.seq
                        ),
                    });
                }
                state.unmatched_dropped_tools.remove(call_id);
            }
            _ => {}
        }
        state.rewrites = state.rewrites.saturating_add(1);
        return Ok(true);
    }
    match &entry.event {
        LogEvent::ModelReplied { call_id, outcome }
            if state.dropped_model_calls.contains(call_id) =>
        {
            state.unmatched_dropped_models.remove(call_id);
            if let ModelOutcome::Ok { response } = outcome {
                state.dropped_messages.push(response.message.clone());
            }
            state.rewrites = state.rewrites.saturating_add(1);
            Ok(true)
        }
        LogEvent::ToolReplied { call_id, .. } if state.dropped_tool_calls.contains(call_id) => {
            state.unmatched_dropped_tools.remove(call_id);
            state.rewrites = state.rewrites.saturating_add(1);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn push_projected(projected: &mut Vec<LogEntry>, event: LogEvent) {
    let next_seq = StepSeq::new(u64::try_from(projected.len()).unwrap_or(u64::MAX));
    projected.push(LogEntry {
        seq: next_seq,
        event,
    });
}

fn apply_turn_edit(
    event: &mut LogEvent,
    seq: StepSeq,
    replacement: &InferenceMessage,
    state: &mut PrefixProjectionState,
) -> Result<(), WaterfallError> {
    if replacement.content.is_empty() {
        return Err(WaterfallError::InvalidTurnOverride {
            seq,
            reason: "EditTurn replacement message content must not be empty".to_owned(),
        });
    }
    match event {
        LogEvent::ModelCalled { request, .. } => {
            let Some(slot) = request
                .messages
                .iter_mut()
                .rev()
                .find(|m| m.role == replacement.role)
            else {
                return Err(WaterfallError::InvalidTurnOverride {
                    seq,
                    reason: format!(
                        "ModelCalled at step {seq} has no message with role {:?}",
                        replacement.role
                    ),
                });
            };
            let previous = slot.clone();
            slot.clone_from(replacement);
            state
                .replaced_messages
                .push((previous, replacement.clone()));
            Ok(())
        }
        LogEvent::ModelReplied {
            outcome: ModelOutcome::Ok { response },
            ..
        } => {
            if replacement.role != InferenceRole::Assistant {
                return Err(WaterfallError::InvalidTurnOverride {
                    seq,
                    reason: format!(
                        "ModelReplied at step {seq} requires Assistant role, got {:?}",
                        replacement.role
                    ),
                });
            }
            let previous = response.message.clone();
            response.message = replacement.clone();
            state
                .replaced_messages
                .push((previous, replacement.clone()));
            Ok(())
        }
        LogEvent::ToolReplied {
            call_id,
            output,
            is_error,
            ..
        } => {
            if replacement.role != InferenceRole::Tool {
                return Err(WaterfallError::InvalidTurnOverride {
                    seq,
                    reason: format!(
                        "ToolReplied at step {seq} requires Tool role, got {:?}",
                        replacement.role
                    ),
                });
            }
            let (new_text, new_err) = if let Some(InferenceContentPart::ToolResult {
                content,
                is_error: err,
                ..
            }) = replacement
                .content
                .iter()
                .find(|p| matches!(p, InferenceContentPart::ToolResult { .. }))
            {
                (content.clone(), *err)
            } else {
                (join_message_text(replacement), *is_error)
            };
            *output = serde_json::Value::String(new_text.clone());
            *is_error = new_err;
            state
                .edited_tool_results
                .insert(call_id.clone(), (new_text, new_err));
            Ok(())
        }
        _ => Err(WaterfallError::InvalidTurnOverride {
            seq,
            reason: "event kind is not editable by EditTurn".to_owned(),
        }),
    }
}

fn update_projection_context(
    event: &LogEvent,
    last_request: &mut Option<InferenceRequest>,
    history_messages: &mut Vec<InferenceMessage>,
) {
    match event {
        LogEvent::ModelCalled { request, .. } => {
            *last_request = Some(request.clone());
            history_messages.clone_from(&request.messages);
        }
        LogEvent::ModelReplied {
            outcome: ModelOutcome::Ok { response },
            ..
        } => {
            history_messages.push(response.message.clone());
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
            history_messages.push(InferenceMessage {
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

fn allocate_unique_call_id(prefix: &str, seen: &mut BTreeSet<String>, counter: &mut u64) -> String {
    loop {
        let candidate = format!("{prefix}-{}", *counter);
        *counter = counter.saturating_add(1);
        if seen.insert(candidate.clone()) {
            return candidate;
        }
    }
}

fn emit_injected_turn(
    projected: &mut Vec<LogEntry>,
    after_seq: StepSeq,
    message: &InferenceMessage,
    state: &mut PrefixProjectionState,
    seen_call_ids: &mut BTreeSet<String>,
    overrides: &[Override],
) -> Result<(), WaterfallError> {
    if message.content.is_empty() {
        return Err(WaterfallError::InvalidTurnOverride {
            seq: after_seq,
            reason: "InjectTurn message content must not be empty".to_owned(),
        });
    }

    match message.role {
        InferenceRole::Assistant => {
            let mut base_req = if let Some(req) = state.last_request.clone() {
                req
            } else {
                let Some(model) = overrides.iter().rev().find_map(|item| match item {
                    Override::Model { model } if !model.trim().is_empty() => Some(model.clone()),
                    _ => None,
                }) else {
                    return Err(WaterfallError::InvalidTurnOverride {
                        seq: after_seq,
                        reason: "InjectTurn with role Assistant requires a prior ModelCalled or Override::Model".to_owned(),
                    });
                };
                InferenceRequest {
                    model,
                    system: None,
                    messages: Vec::new(),
                    tools: Vec::new(),
                    temperature: None,
                    top_p: None,
                    top_k: None,
                    max_tokens: None,
                    images: Vec::new(),
                    metadata: BTreeMap::new(),
                }
            };
            apply_request_overrides(&mut base_req, overrides);
            emit_injected_assistant(
                projected,
                message,
                base_req,
                &mut state.history_messages,
                seen_call_ids,
                &mut state.inject_counter,
            );
            Ok(())
        }
        InferenceRole::Tool => emit_injected_tool(
            projected,
            after_seq,
            message,
            &mut state.history_messages,
            seen_call_ids,
            &mut state.inject_counter,
        ),
        InferenceRole::User | InferenceRole::System => {
            if join_message_text(message).trim().is_empty() {
                return Err(WaterfallError::InvalidTurnOverride {
                    seq: after_seq,
                    reason: format!(
                        "InjectTurn with role {:?} requires non-empty text content",
                        message.role
                    ),
                });
            }
            // Queue for the next ModelCalled (prefix or post-fork) so we never emit an
            // unclosed ModelCalled with no matching ModelReplied.
            state.pending_injected.push(message.clone());
            if message.role == InferenceRole::User {
                state.history_messages.push(message.clone());
            }
            Ok(())
        }
    }
}

fn emit_injected_assistant(
    projected: &mut Vec<LogEntry>,
    message: &InferenceMessage,
    mut base_req: InferenceRequest,
    history_messages: &mut Vec<InferenceMessage>,
    seen_call_ids: &mut BTreeSet<String>,
    counter: &mut u64,
) {
    let call_id = allocate_unique_call_id("inject-model", seen_call_ids, counter);
    base_req.messages.clone_from(history_messages);
    let model_name = base_req.model.clone();
    push_projected(
        projected,
        LogEvent::ModelCalled {
            call_id: call_id.clone(),
            request: base_req,
        },
    );
    push_projected(
        projected,
        LogEvent::ModelReplied {
            call_id,
            outcome: ModelOutcome::Ok {
                response: InferenceResponse {
                    model: model_name,
                    message: message.clone(),
                    stop_reason: StopReason::EndTurn,
                    usage: InferenceUsage::default(),
                    latency_ms: 0,
                    cost_micros: 0,
                },
            },
        },
    );
    history_messages.push(message.clone());
}

fn emit_injected_tool(
    projected: &mut Vec<LogEntry>,
    after_seq: StepSeq,
    message: &InferenceMessage,
    history_messages: &mut Vec<InferenceMessage>,
    seen_call_ids: &mut BTreeSet<String>,
    counter: &mut u64,
) -> Result<(), WaterfallError> {
    let tool_call = message.content.iter().find_map(|part| match part {
        InferenceContentPart::ToolCall {
            id,
            name,
            arguments,
        } => Some((id.as_str(), name.as_str(), arguments)),
        _ => None,
    });
    let tool_result = message.content.iter().find_map(|part| match part {
        InferenceContentPart::ToolResult {
            tool_call_id,
            name,
            content,
            is_error,
        } => Some((
            tool_call_id.as_str(),
            name.as_str(),
            content.as_str(),
            *is_error,
        )),
        _ => None,
    });

    let (
        Some((call_part_id, call_name, arguments)),
        Some((res_call_id, res_name, content, is_error)),
    ) = (tool_call, tool_result)
    else {
        return Err(WaterfallError::InvalidTurnOverride {
            seq: after_seq,
            reason: "InjectTurn with role Tool requires explicit ToolCall (name + arguments) and ToolResult parts".to_owned(),
        });
    };

    if call_name.trim().is_empty() || res_name.trim().is_empty() || call_name != res_name {
        return Err(WaterfallError::InvalidTurnOverride {
            seq: after_seq,
            reason: format!(
                "InjectTurn tool name must be non-empty and match between ToolCall ('{call_name}') and ToolResult ('{res_name}')"
            ),
        });
    }

    let preferred_id = if !res_call_id.trim().is_empty() {
        res_call_id.to_owned()
    } else if !call_part_id.trim().is_empty() {
        call_part_id.to_owned()
    } else {
        allocate_unique_call_id("inject-tool", seen_call_ids, counter)
    };
    let call_id = if seen_call_ids.insert(preferred_id.clone()) {
        preferred_id
    } else {
        allocate_unique_call_id("inject-tool", seen_call_ids, counter)
    };
    push_projected(
        projected,
        LogEvent::ToolCalled {
            call_id: call_id.clone(),
            tool_name: call_name.to_owned(),
            arguments: arguments.clone(),
        },
    );
    push_projected(
        projected,
        LogEvent::ToolReplied {
            call_id,
            tool_name: call_name.to_owned(),
            output: serde_json::Value::String(content.to_owned()),
            is_error,
        },
    );
    history_messages.push(message.clone());
    Ok(())
}

fn join_message_text(message: &InferenceMessage) -> String {
    let parts: Vec<&str> = message
        .content
        .iter()
        .filter_map(|part| match part {
            InferenceContentPart::Text { text } => Some(text.as_str()),
            InferenceContentPart::ToolResult { content, .. } => Some(content.as_str()),
            InferenceContentPart::ToolCall { .. } => None,
        })
        .collect();
    parts.join("\n")
}

fn apply_tool_overrides(original: &str, overrides: &[Override]) -> (Option<String>, u64) {
    let mut current = original.to_owned();
    let mut ops = 0u64;
    for item in overrides {
        match item {
            Override::RenameTool { from, to } if current == *from => {
                to.clone_into(&mut current);
                ops = ops.saturating_add(1);
            }
            Override::RemoveTool { name } if current == *name => {
                return (None, ops.saturating_add(1));
            }
            Override::RenameTool { .. }
            | Override::RemoveTool { .. }
            | Override::SystemPrompt { .. }
            | Override::Model { .. }
            | Override::AddTool { .. }
            | Override::AdapterSwap { .. }
            | Override::InferenceParams { .. }
            | Override::EditTurn { .. }
            | Override::DropTurn { .. }
            | Override::InjectTurn { .. } => {}
        }
    }
    (Some(current), ops)
}

fn rewrite_event(event: &mut LogEvent, overrides: &[Override], rewrites: &mut u64) -> bool {
    match event {
        LogEvent::ToolCalled { tool_name, .. } | LogEvent::ToolReplied { tool_name, .. } => {
            let (mapped, ops) = apply_tool_overrides(tool_name, overrides);
            *rewrites = rewrites.saturating_add(ops);
            match mapped {
                Some(next_name) => {
                    *tool_name = next_name;
                    false
                }
                None => true,
            }
        }
        LogEvent::ModelCalled { request, .. } => {
            let mut next_tools = Vec::with_capacity(request.tools.len());
            for mut spec in std::mem::take(&mut request.tools) {
                let (mapped, ops) = apply_tool_overrides(&spec.name, overrides);
                *rewrites = rewrites.saturating_add(ops);
                if let Some(next_name) = mapped {
                    spec.name = next_name;
                    next_tools.push(spec);
                }
            }
            request.tools = next_tools;
            for message in &mut request.messages {
                rewrite_message(message, overrides, rewrites);
            }
            false
        }
        LogEvent::ModelReplied {
            outcome: ModelOutcome::Ok { response },
            ..
        } => {
            rewrite_message(&mut response.message, overrides, rewrites);
            false
        }
        LogEvent::RunStarted { .. }
        | LogEvent::ModelReplied {
            outcome: ModelOutcome::Err { .. },
            ..
        }
        | LogEvent::ClockRead { .. }
        | LogEvent::RandomDrawn { .. }
        | LogEvent::CheckEvaluated { .. }
        | LogEvent::RunFinished { .. } => false,
    }
}

fn rewrite_message(message: &mut InferenceMessage, overrides: &[Override], rewrites: &mut u64) {
    let mut next_parts = Vec::with_capacity(message.content.len());
    for part in std::mem::take(&mut message.content) {
        match part {
            InferenceContentPart::ToolCall {
                id,
                name,
                arguments,
            } => {
                let (mapped, ops) = apply_tool_overrides(&name, overrides);
                *rewrites = rewrites.saturating_add(ops);
                if let Some(next_name) = mapped {
                    next_parts.push(InferenceContentPart::ToolCall {
                        id,
                        name: next_name,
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
                let (mapped, ops) = apply_tool_overrides(&name, overrides);
                *rewrites = rewrites.saturating_add(ops);
                if let Some(next_name) = mapped {
                    next_parts.push(InferenceContentPart::ToolResult {
                        tool_call_id,
                        name: next_name,
                        content,
                        is_error,
                    });
                }
            }
            text_part @ InferenceContentPart::Text { .. } => {
                next_parts.push(text_part);
            }
        }
    }
    message.content = next_parts;
}

fn build_milestone_diff(base: &RunState, fork: &RunState) -> MilestoneDiff {
    let base_findings = finding_fingerprints(base);
    let fork_findings = finding_fingerprints(fork);

    let findings_added = fork_findings.difference(&base_findings).cloned().collect();
    let findings_removed = base_findings.difference(&fork_findings).cloned().collect();
    let findings_unchanged = base_findings
        .intersection(&fork_findings)
        .cloned()
        .collect();

    let base_verdict = extract_verdict(base);
    let fork_verdict = extract_verdict(fork);
    let verdict_changed = base_verdict != fork_verdict;
    let world_hash_changed = base.final_world_hash != fork.final_world_hash;

    MilestoneDiff {
        base_phase: base.phase,
        fork_phase: fork.phase,
        findings_added,
        findings_removed,
        findings_unchanged,
        base_verdict,
        fork_verdict,
        verdict_changed,
        input_token_delta: saturating_diff_i64(fork.usage.input_tokens, base.usage.input_tokens),
        output_token_delta: saturating_diff_i64(fork.usage.output_tokens, base.usage.output_tokens),
        cached_input_token_delta: saturating_diff_i64(
            fork.usage.cached_input_tokens,
            base.usage.cached_input_tokens,
        ),
        latency_ms_delta: saturating_diff_i64(fork.usage.latency_ms, base.usage.latency_ms),
        cost_micros_delta: saturating_diff_i64(fork.usage.cost_micros, base.usage.cost_micros),
        base_world_hash: base.final_world_hash.clone(),
        fork_world_hash: fork.final_world_hash.clone(),
        world_hash_changed,
    }
}

fn finding_fingerprints(state: &RunState) -> BTreeSet<String> {
    state
        .checks
        .iter()
        .filter(|check| check.check_name != "verdict")
        .map(|check| {
            let status = if check.passed { "pass" } else { "fail" };
            format!("{}:{status}:{}", check.check_name, check.detail)
        })
        .collect()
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

fn extract_suffix_signatures(
    entries: &[LogEntry],
    fork_after_step: Option<StepSeq>,
) -> Result<Vec<TurnSignature>, WaterfallError> {
    let mut signatures = Vec::new();
    for entry in entries {
        if let Some(cut) = fork_after_step
            && entry.seq <= cut
        {
            continue;
        }
        if let Some(sig) = event_to_turn_signature(&entry.event)? {
            signatures.push(sig);
        }
    }
    Ok(signatures)
}

fn event_to_turn_signature(event: &LogEvent) -> Result<Option<TurnSignature>, WaterfallError> {
    let sig = match event {
        LogEvent::ModelCalled { request, .. } => Some(TurnSignature {
            kind: TurnKind::ModelCall,
            tool_name: None,
            args_hash: sha256_json(
                TURN_ARGS_DOMAIN,
                &(
                    &request.model,
                    &request.system,
                    &request.messages,
                    &request.tools,
                    request.inference_params(),
                ),
            )
            .map_err(|err| WaterfallError::Serialization(err.to_string()))?,
        }),
        LogEvent::ModelReplied { outcome, .. } => Some(TurnSignature {
            kind: TurnKind::ModelReply,
            tool_name: None,
            args_hash: sha256_json(TURN_ARGS_DOMAIN, outcome)
                .map_err(|err| WaterfallError::Serialization(err.to_string()))?,
        }),
        LogEvent::ToolCalled {
            tool_name,
            arguments,
            ..
        } => Some(TurnSignature {
            kind: TurnKind::ToolCall,
            tool_name: Some(tool_name.clone()),
            args_hash: sha256_json(TURN_ARGS_DOMAIN, arguments)
                .map_err(|err| WaterfallError::Serialization(err.to_string()))?,
        }),
        LogEvent::ToolReplied {
            tool_name,
            output,
            is_error,
            ..
        } => {
            let payload_hash = sha256_json(TURN_ARGS_DOMAIN, output)
                .map_err(|err| WaterfallError::Serialization(err.to_string()))?;
            let err_flag: &[u8] = if *is_error { b"err" } else { b"ok" };
            Some(TurnSignature {
                kind: TurnKind::ToolReply,
                tool_name: Some(tool_name.clone()),
                args_hash: sha256_parts(&[err_flag, payload_hash.as_str().as_bytes()]),
            })
        }
        LogEvent::CheckEvaluated {
            check_name,
            passed,
            detail,
            ..
        } => {
            let flag: &[u8] = if *passed { b"pass" } else { b"fail" };
            Some(TurnSignature {
                kind: TurnKind::Check,
                tool_name: Some(check_name.clone()),
                args_hash: sha256_parts(&[flag, detail.as_bytes()]),
            })
        }
        LogEvent::RunFinished {
            status,
            final_world_hash,
            ..
        } => Some(TurnSignature {
            kind: TurnKind::Finish,
            tool_name: None,
            args_hash: sha256_json(TURN_ARGS_DOMAIN, &(status, final_world_hash))
                .map_err(|err| WaterfallError::Serialization(err.to_string()))?,
        }),
        LogEvent::RunStarted { .. } | LogEvent::ClockRead { .. } | LogEvent::RandomDrawn { .. } => {
            None
        }
    };
    Ok(sig)
}

fn saturating_diff_i64(after: u64, before: u64) -> i64 {
    if after >= before {
        i64::try_from(after.saturating_sub(before)).unwrap_or(i64::MAX)
    } else {
        let mag = i64::try_from(before.saturating_sub(after)).unwrap_or(i64::MAX);
        mag.saturating_neg()
    }
}
