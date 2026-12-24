//! Functional multi-metric blending strategies (`WeightedAverage`, `ParetoFrontier`,
//! `MinGate`, and `SliceRollup`) over evaluated run logs and sweep cells.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::grade::TrialStatus;
use crate::protocol::{ModelOutcome, ReduceError, RunLog, RunPhase, TranscriptItem, replay};

/// Errors produced when validating or executing a [`BlendStrategy`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum BlendError {
    #[error("blend requires at least one input")]
    EmptyInputs,
    #[error("invalid blend weight for '{metric}': {weight}")]
    InvalidWeight { metric: String, weight: f64 },
    #[error(
        "unknown blend metric '{metric}'; expected a built-in metric (pass_rate, cost_micros, cost_usd, latency_ms) or a key present in candidate metrics"
    )]
    UnknownMetric { metric: String },
    #[error("invalid blend metric value for '{metric}': {value}")]
    InvalidMetricValue { metric: String, value: f64 },
    #[error("invalid blend threshold for '{metric}': {value}")]
    InvalidThreshold { metric: String, value: f64 },
    #[error("failed to replay run log while building blend input: {0}")]
    Replay(#[from] ReduceError),
}

/// Normalized candidate input consumed by any [`BlendStrategy`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlendInput {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub slice: String,
    pub status: TrialStatus,
    pub pass_rate: f64,
    pub cost_micros: u64,
    pub latency_ms: u64,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
}

/// Ranked candidate record emitted in [`BlendResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlendedCandidate {
    pub id: String,
    pub label: String,
    pub slice: String,
    pub score: f64,
    pub passed_gate: bool,
    pub pareto_optimal: bool,
    pub pass_rate: f64,
    pub cost_micros: u64,
    pub latency_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// Aggregated statistics for a single slice emitted by [`SliceRollup`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceSummary {
    pub slice: String,
    pub count: usize,
    pub completed: usize,
    pub mean_pass_rate: f64,
    pub mean_cost_micros: f64,
    pub mean_latency_ms: f64,
}

/// Deterministic output returned by [`blend_inputs`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlendResult {
    pub strategy: String,
    pub ranked: Vec<BlendedCandidate>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slices: Vec<SliceSummary>,
    pub winner: Option<String>,
}

/// Functional combiner transforming candidate [`BlendInput`] records into a ranked [`BlendResult`].
pub trait BlendStrategy {
    /// Stable strategy identifier emitted in [`BlendResult::strategy`].
    fn name(&self) -> &'static str;

    /// Combines and ranks inputs deterministically.
    ///
    /// # Errors
    /// Returns [`BlendError`] if inputs are empty or strategy parameters are invalid.
    fn blend(&self, inputs: &[BlendInput]) -> Result<BlendResult, BlendError>;
}

/// Weighted linear combination of candidate metrics (fail-closed `0.0` for non-completed trials).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedAverage {
    pub weights: BTreeMap<String, f64>,
}

/// Multi-objective Pareto frontier maximizing `pass_rate` while minimizing `cost_micros` and `latency_ms`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParetoFrontier;

/// Hard threshold gate requiring `pass_rate >= min_pass_rate` and optional cost/latency caps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MinGate {
    pub min_pass_rate: f64,
    pub max_cost_micros: Option<u64>,
    pub max_latency_ms: Option<u64>,
}

/// Per-slice rollup computing mean pass rate, cost, and latency per slice key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceRollup;

const DEFAULT_SLICE_NAME: &str = "default";

impl Default for WeightedAverage {
    fn default() -> Self {
        let mut weights = BTreeMap::new();
        weights.insert("pass_rate".to_owned(), 1.0);
        Self { weights }
    }
}

impl BlendInput {
    /// Builds a fail-closed [`BlendInput`] directly from a recorded [`RunLog`].
    ///
    /// # Errors
    /// Returns [`BlendError::Replay`] if the run log fails deterministic replay.
    pub fn from_run_log(
        log: &RunLog,
        label: impl Into<String>,
        slice: impl Into<String>,
    ) -> Result<Self, BlendError> {
        let state = replay(&log.entries)?;
        let status = match state.phase {
            RunPhase::Finished { status } => TrialStatus::from_finish_status(status),
            RunPhase::Pending | RunPhase::Running => TrialStatus::InfraError,
        };

        let pass_rate = if !status.is_completed() {
            0.0
        } else if state.checks.is_empty() {
            let has_error = state.transcript.iter().any(|item| {
                matches!(
                    item,
                    TranscriptItem::ToolReply { is_error: true, .. }
                        | TranscriptItem::ModelReply {
                            outcome: ModelOutcome::Err { .. },
                            ..
                        }
                )
            });
            if has_error { 0.0 } else { 1.0 }
        } else {
            let sum: f64 = state
                .checks
                .iter()
                .map(|c| {
                    c.score
                        .filter(|s| s.is_finite())
                        .map_or(if c.passed { 1.0 } else { 0.0 }, |s| s.clamp(0.0, 1.0))
                })
                .sum();
            let count = f64::from(u32::try_from(state.checks.len()).unwrap_or(u32::MAX));
            if count > 0.0 {
                (sum / count).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };

        let mut metrics = BTreeMap::new();
        metrics.insert("pass_rate".to_owned(), pass_rate);
        metrics.insert(
            "cost_usd".to_owned(),
            u64_to_f64(state.usage.cost_micros) / 1_000_000.0,
        );
        metrics.insert("latency_ms".to_owned(), u64_to_f64(state.usage.latency_ms));
        metrics.insert(
            "input_tokens".to_owned(),
            u64_to_f64(state.usage.input_tokens),
        );
        metrics.insert(
            "output_tokens".to_owned(),
            u64_to_f64(state.usage.output_tokens),
        );

        Ok(Self {
            id: log.run_id.as_str().to_owned(),
            label: label.into(),
            slice: slice.into(),
            status,
            pass_rate,
            cost_micros: state.usage.cost_micros,
            latency_ms: state.usage.latency_ms,
            metrics,
        })
    }
}

impl BlendStrategy for WeightedAverage {
    fn name(&self) -> &'static str {
        "weighted_average"
    }

    fn blend(&self, inputs: &[BlendInput]) -> Result<BlendResult, BlendError> {
        validate_blend_inputs(inputs)?;
        if self.weights.is_empty() {
            return Err(BlendError::InvalidWeight {
                metric: "<none>".to_owned(),
                weight: 0.0,
            });
        }
        let mut total_abs_weight = 0.0_f64;
        for (metric, &weight) in &self.weights {
            if metric.trim().is_empty() || !weight.is_finite() {
                return Err(BlendError::InvalidWeight {
                    metric: metric.clone(),
                    weight,
                });
            }
            if !is_builtin_metric(metric) && !inputs.iter().all(|i| i.metrics.contains_key(metric))
            {
                return Err(BlendError::UnknownMetric {
                    metric: metric.clone(),
                });
            }
            total_abs_weight += weight.abs();
        }
        if total_abs_weight <= 0.0 {
            return Err(BlendError::InvalidWeight {
                metric: "<sum>".to_owned(),
                weight: total_abs_weight,
            });
        }

        let mut ranked = Vec::with_capacity(inputs.len());
        for input in inputs {
            let (score, notes) = if input.status.is_completed() {
                let mut weighted = 0.0_f64;
                for (metric, &weight) in &self.weights {
                    let val = metric_value(input, metric)?;
                    weighted = weight.mul_add(val, weighted);
                }
                (weighted / total_abs_weight, Vec::new())
            } else {
                (
                    0.0,
                    vec![format!(
                        "fail-closed: status {:?} is not completed",
                        input.status
                    )],
                )
            };
            ranked.push(BlendedCandidate {
                id: input.id.clone(),
                label: input.label.clone(),
                slice: normalized_slice(&input.slice),
                score,
                passed_gate: input.status.is_completed(),
                pareto_optimal: false,
                pass_rate: input.pass_rate,
                cost_micros: input.cost_micros,
                latency_ms: input.latency_ms,
                notes,
            });
        }

        ranked.sort_by(|a, b| {
            cmp_f64_desc(a.score, b.score)
                .then_with(|| a.cost_micros.cmp(&b.cost_micros))
                .then_with(|| a.latency_ms.cmp(&b.latency_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        let winner = ranked
            .first()
            .filter(|c| c.passed_gate)
            .map(|c| c.id.clone());

        Ok(BlendResult {
            strategy: self.name().to_owned(),
            ranked,
            slices: Vec::new(),
            winner,
        })
    }
}

impl BlendStrategy for ParetoFrontier {
    fn name(&self) -> &'static str {
        "pareto_frontier"
    }

    fn blend(&self, inputs: &[BlendInput]) -> Result<BlendResult, BlendError> {
        validate_blend_inputs(inputs)?;

        let mut ranked: Vec<BlendedCandidate> = inputs
            .iter()
            .enumerate()
            .map(|(idx, input)| {
                let completed = input.status.is_completed();
                let dominated = !completed
                    || inputs.iter().enumerate().any(|(other_idx, other)| {
                        idx != other_idx && other.status.is_completed() && dominates(other, input)
                    });
                let pareto_optimal = completed && !dominated;
                let mut notes = Vec::new();
                if !completed {
                    notes.push(format!(
                        "fail-closed: status {:?} excluded from frontier",
                        input.status
                    ));
                } else if pareto_optimal {
                    notes.push("pareto-optimal".to_owned());
                } else {
                    notes.push("dominated".to_owned());
                }
                BlendedCandidate {
                    id: input.id.clone(),
                    label: input.label.clone(),
                    slice: normalized_slice(&input.slice),
                    score: if completed { input.pass_rate } else { 0.0 },
                    passed_gate: pareto_optimal,
                    pareto_optimal,
                    pass_rate: input.pass_rate,
                    cost_micros: input.cost_micros,
                    latency_ms: input.latency_ms,
                    notes,
                }
            })
            .collect();

        ranked.sort_by(|a, b| {
            b.pareto_optimal
                .cmp(&a.pareto_optimal)
                .then_with(|| cmp_f64_desc(a.pass_rate, b.pass_rate))
                .then_with(|| a.cost_micros.cmp(&b.cost_micros))
                .then_with(|| a.latency_ms.cmp(&b.latency_ms))
                .then_with(|| a.id.cmp(&b.id))
        });

        let winner = ranked
            .first()
            .filter(|c| c.pareto_optimal)
            .map(|c| c.id.clone());

        Ok(BlendResult {
            strategy: self.name().to_owned(),
            ranked,
            slices: Vec::new(),
            winner,
        })
    }
}

impl BlendStrategy for MinGate {
    fn name(&self) -> &'static str {
        "min_gate"
    }

    fn blend(&self, inputs: &[BlendInput]) -> Result<BlendResult, BlendError> {
        validate_blend_inputs(inputs)?;
        if !self.min_pass_rate.is_finite() || !(0.0..=1.0).contains(&self.min_pass_rate) {
            return Err(BlendError::InvalidThreshold {
                metric: "min_pass_rate".to_owned(),
                value: self.min_pass_rate,
            });
        }

        let mut ranked: Vec<BlendedCandidate> = inputs
            .iter()
            .map(|input| {
                let mut notes = Vec::new();
                if !input.status.is_completed() {
                    notes.push(format!("status {:?} is not completed", input.status));
                }
                if input.pass_rate < self.min_pass_rate {
                    notes.push(format!(
                        "pass_rate {:.4} < min {:.4}",
                        input.pass_rate, self.min_pass_rate
                    ));
                }
                if let Some(max_cost) = self.max_cost_micros
                    && input.cost_micros > max_cost
                {
                    notes.push(format!(
                        "cost_micros {} > max {max_cost}",
                        input.cost_micros
                    ));
                }
                if let Some(max_lat) = self.max_latency_ms
                    && input.latency_ms > max_lat
                {
                    notes.push(format!("latency_ms {} > max {max_lat}", input.latency_ms));
                }
                let passed_gate = notes.is_empty();
                BlendedCandidate {
                    id: input.id.clone(),
                    label: input.label.clone(),
                    slice: normalized_slice(&input.slice),
                    score: if passed_gate { input.pass_rate } else { 0.0 },
                    passed_gate,
                    pareto_optimal: false,
                    pass_rate: input.pass_rate,
                    cost_micros: input.cost_micros,
                    latency_ms: input.latency_ms,
                    notes,
                }
            })
            .collect();

        ranked.sort_by(|a, b| {
            b.passed_gate
                .cmp(&a.passed_gate)
                .then_with(|| cmp_f64_desc(a.pass_rate, b.pass_rate))
                .then_with(|| a.cost_micros.cmp(&b.cost_micros))
                .then_with(|| a.latency_ms.cmp(&b.latency_ms))
                .then_with(|| a.id.cmp(&b.id))
        });

        let winner = ranked
            .first()
            .filter(|c| c.passed_gate)
            .map(|c| c.id.clone());

        Ok(BlendResult {
            strategy: self.name().to_owned(),
            ranked,
            slices: Vec::new(),
            winner,
        })
    }
}

impl BlendStrategy for SliceRollup {
    fn name(&self) -> &'static str {
        "slice_rollup"
    }

    fn blend(&self, inputs: &[BlendInput]) -> Result<BlendResult, BlendError> {
        validate_blend_inputs(inputs)?;

        let mut grouped: BTreeMap<String, Vec<&BlendInput>> = BTreeMap::new();
        for input in inputs {
            grouped
                .entry(normalized_slice(&input.slice))
                .or_default()
                .push(input);
        }

        let mut slices = Vec::with_capacity(grouped.len());
        for (slice, members) in &grouped {
            let count = members.len();
            let completed = members.iter().filter(|m| m.status.is_completed()).count();
            let denom = f64::from(u32::try_from(count).unwrap_or(u32::MAX)).max(1.0);
            let mean_pass_rate: f64 = members
                .iter()
                .map(|m| {
                    if m.status.is_completed() {
                        m.pass_rate
                    } else {
                        0.0
                    }
                })
                .sum::<f64>()
                / denom;
            let mean_cost_micros: f64 = members
                .iter()
                .map(|m| u64_to_f64(m.cost_micros))
                .sum::<f64>()
                / denom;
            let mean_latency_ms: f64 = members
                .iter()
                .map(|m| u64_to_f64(m.latency_ms))
                .sum::<f64>()
                / denom;

            slices.push(SliceSummary {
                slice: slice.clone(),
                count,
                completed,
                mean_pass_rate,
                mean_cost_micros,
                mean_latency_ms,
            });
        }

        let mut ranked: Vec<BlendedCandidate> = inputs
            .iter()
            .map(|input| {
                let completed = input.status.is_completed();
                BlendedCandidate {
                    id: input.id.clone(),
                    label: input.label.clone(),
                    slice: normalized_slice(&input.slice),
                    score: if completed { input.pass_rate } else { 0.0 },
                    passed_gate: completed,
                    pareto_optimal: false,
                    pass_rate: input.pass_rate,
                    cost_micros: input.cost_micros,
                    latency_ms: input.latency_ms,
                    notes: Vec::new(),
                }
            })
            .collect();

        ranked.sort_by(|a, b| {
            a.slice
                .cmp(&b.slice)
                .then_with(|| cmp_f64_desc(a.score, b.score))
                .then_with(|| a.id.cmp(&b.id))
        });

        let winner = slices
            .iter()
            .max_by(|a, b| {
                cmp_f64_asc(a.mean_pass_rate, b.mean_pass_rate)
                    .then_with(|| cmp_f64_desc(a.mean_cost_micros, b.mean_cost_micros))
                    .then_with(|| b.slice.cmp(&a.slice))
            })
            .map(|s| s.slice.clone());

        Ok(BlendResult {
            strategy: self.name().to_owned(),
            ranked,
            slices,
            winner,
        })
    }
}

/// Applies any [`BlendStrategy`] combiner to a slice of [`BlendInput`] records.
///
/// # Errors
/// Propagates [`BlendError`] from the chosen strategy.
pub fn blend_inputs(
    inputs: &[BlendInput],
    strategy: &dyn BlendStrategy,
) -> Result<BlendResult, BlendError> {
    strategy.blend(inputs)
}

fn dominates(a: &BlendInput, b: &BlendInput) -> bool {
    let better_or_eq = a.pass_rate >= b.pass_rate
        && a.cost_micros <= b.cost_micros
        && a.latency_ms <= b.latency_ms;
    let strictly_better =
        a.pass_rate > b.pass_rate || a.cost_micros < b.cost_micros || a.latency_ms < b.latency_ms;
    better_or_eq && strictly_better
}

fn validate_blend_inputs(inputs: &[BlendInput]) -> Result<(), BlendError> {
    if inputs.is_empty() {
        return Err(BlendError::EmptyInputs);
    }
    for input in inputs {
        if !input.pass_rate.is_finite() || !(0.0..=1.0).contains(&input.pass_rate) {
            return Err(BlendError::InvalidMetricValue {
                metric: "pass_rate".to_owned(),
                value: input.pass_rate,
            });
        }
        for (metric, &val) in &input.metrics {
            if !val.is_finite() {
                return Err(BlendError::InvalidMetricValue {
                    metric: metric.clone(),
                    value: val,
                });
            }
        }
    }
    Ok(())
}

fn is_builtin_metric(name: &str) -> bool {
    matches!(
        name,
        "pass_rate" | "cost_micros" | "cost_usd" | "latency_ms"
    )
}

fn metric_value(input: &BlendInput, name: &str) -> Result<f64, BlendError> {
    if let Some(&val) = input.metrics.get(name) {
        if !val.is_finite() {
            return Err(BlendError::InvalidMetricValue {
                metric: name.to_owned(),
                value: val,
            });
        }
        return Ok(val);
    }
    match name {
        "pass_rate" => Ok(input.pass_rate),
        "cost_micros" => Ok(u64_to_f64(input.cost_micros)),
        "cost_usd" => Ok(u64_to_f64(input.cost_micros) / 1_000_000.0),
        "latency_ms" => Ok(u64_to_f64(input.latency_ms)),
        _ => Err(BlendError::UnknownMetric {
            metric: name.to_owned(),
        }),
    }
}

fn normalized_slice(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        DEFAULT_SLICE_NAME.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn cmp_f64_desc(a: f64, b: f64) -> Ordering {
    b.total_cmp(&a)
}

fn cmp_f64_asc(a: f64, b: f64) -> Ordering {
    a.total_cmp(&b)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "metric counts and totals are converted to f64 for blended scoring"
)]
const fn u64_to_f64(value: u64) -> f64 {
    value as f64
}
