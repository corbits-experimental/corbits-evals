//! Stateless rule-based labeling for recorded [`RunLog`] trajectories and baseline regressions.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::keys::{ContentHash, RunId};
use crate::protocol::{
    InferenceContentPart, ModelOutcome, ReduceError, RunFinishStatus, RunLog, RunPhase, RunState,
    TranscriptItem, replay,
};

/// Errors produced while evaluating label rules over a run log.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LabelError {
    #[error("failed to replay run log during labeling: {0}")]
    ReplayFailed(#[from] ReduceError),
}

/// Stateless predicate emitting a semantic label when a run satisfies a condition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LabelRule {
    ToolFailure {
        label: String,
    },
    HighCostMicros {
        max_micros: u64,
        label: String,
    },
    HighLatencyMs {
        max_ms: u64,
        label: String,
    },
    CleanPass {
        label: String,
    },
    NonCompleted {
        label: String,
    },
    Regression {
        label: String,
    },
    ToolUsed {
        tool_name: String,
        label: String,
    },
    CheckFailed {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        check_name: Option<String>,
        label: String,
    },
    TextContains {
        needle: String,
        label: String,
    },
}

/// One matched rule hit with human-readable evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelHit {
    pub label: String,
    pub reason: String,
}

/// Deterministic labeling report produced by [`label_run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelReport {
    pub run_id: RunId,
    pub labels: Vec<String>,
    pub hits: Vec<LabelHit>,
    pub state_hash: ContentHash,
}

const DEFAULT_HIGH_COST_MICROS: u64 = 1_000_000;
const DEFAULT_HIGH_LATENCY_MS: u64 = 30_000;

/// Returns the standard built-in labeling ruleset for triage and failure bucketing.
#[must_use]
pub fn default_label_rules() -> Vec<LabelRule> {
    vec![
        LabelRule::NonCompleted {
            label: "non_completed".to_owned(),
        },
        LabelRule::ToolFailure {
            label: "tool_failure".to_owned(),
        },
        LabelRule::CheckFailed {
            check_name: None,
            label: "check_failed".to_owned(),
        },
        LabelRule::Regression {
            label: "regression".to_owned(),
        },
        LabelRule::HighCostMicros {
            max_micros: DEFAULT_HIGH_COST_MICROS,
            label: "high_cost".to_owned(),
        },
        LabelRule::HighLatencyMs {
            max_ms: DEFAULT_HIGH_LATENCY_MS,
            label: "high_latency".to_owned(),
        },
        LabelRule::CleanPass {
            label: "clean_pass".to_owned(),
        },
    ]
}

/// Evaluates stateless [`LabelRule`] predicates over `log` (and optional `baseline`).
///
/// # Errors
/// Returns [`LabelError::ReplayFailed`] if `log` or `baseline` fails deterministic replay.
pub fn label_run(
    log: &RunLog,
    baseline: Option<&RunLog>,
    rules: &[LabelRule],
) -> Result<LabelReport, LabelError> {
    let state = replay(&log.entries)?;
    let base_state = match baseline {
        Some(base) => Some(replay(&base.entries)?),
        None => None,
    };

    let mut hits = Vec::new();
    let mut unique_labels = BTreeSet::new();

    for rule in rules {
        if let Some(hit) = evaluate_rule(rule, &state, base_state.as_ref()) {
            unique_labels.insert(hit.label.clone());
            hits.push(hit);
        }
    }

    Ok(LabelReport {
        run_id: log.run_id.clone(),
        labels: unique_labels.into_iter().collect(),
        hits,
        state_hash: state.state_hash,
    })
}

fn evaluate_rule(
    rule: &LabelRule,
    state: &RunState,
    baseline: Option<&RunState>,
) -> Option<LabelHit> {
    match rule {
        LabelRule::ToolFailure { label } => eval_tool_failure(state, label),
        LabelRule::HighCostMicros { max_micros, label } => {
            (state.usage.cost_micros > *max_micros).then(|| LabelHit {
                label: label.clone(),
                reason: format!(
                    "cost {}us exceeded threshold {max_micros}us",
                    state.usage.cost_micros
                ),
            })
        }
        LabelRule::HighLatencyMs { max_ms, label } => {
            (state.usage.latency_ms > *max_ms).then(|| LabelHit {
                label: label.clone(),
                reason: format!(
                    "latency {}ms exceeded threshold {max_ms}ms",
                    state.usage.latency_ms
                ),
            })
        }
        LabelRule::CleanPass { label } => is_clean_pass(state).then(|| LabelHit {
            label: label.clone(),
            reason: "run completed with zero failed checks and zero tool/model errors".to_owned(),
        }),
        LabelRule::NonCompleted { label } => (!is_completed(state)).then(|| LabelHit {
            label: label.clone(),
            reason: format!("run phase is {:?}, not completed", state.phase),
        }),
        LabelRule::Regression { label } => {
            let base = baseline?;
            detect_regression_reason(base, state).map(|reason| LabelHit {
                label: label.clone(),
                reason,
            })
        }
        LabelRule::ToolUsed { tool_name, label } => state
            .transcript
            .iter()
            .any(|item| {
                matches!(item, TranscriptItem::ToolCall { tool_name: t, .. } if t == tool_name)
            })
            .then(|| LabelHit {
                label: label.clone(),
                reason: format!("tool '{tool_name}' was called"),
            }),
        LabelRule::CheckFailed { check_name, label } => {
            eval_check_failed(state, check_name.as_deref(), label)
        }
        LabelRule::TextContains { needle, label } => {
            (!needle.is_empty() && state_contains_text(state, needle)).then(|| LabelHit {
                label: label.clone(),
                reason: format!("transcript matched substring '{needle}'"),
            })
        }
    }
}

fn eval_tool_failure(state: &RunState, label: &str) -> Option<LabelHit> {
    let err_tools: Vec<&str> = state
        .transcript
        .iter()
        .filter_map(|item| match item {
            TranscriptItem::ToolReply {
                tool_name,
                is_error: true,
                ..
            } => Some(tool_name.as_str()),
            _ => None,
        })
        .collect();
    if err_tools.is_empty() {
        return None;
    }
    Some(LabelHit {
        label: label.to_owned(),
        reason: format!("tool error(s): {}", err_tools.join(", ")),
    })
}

fn eval_check_failed(state: &RunState, check_name: Option<&str>, label: &str) -> Option<LabelHit> {
    let failed: Vec<&str> = state
        .checks
        .iter()
        .filter(|c| !c.passed && check_name.is_none_or(|target| c.check_name == target))
        .map(|c| c.check_name.as_str())
        .collect();
    if failed.is_empty() {
        return None;
    }
    Some(LabelHit {
        label: label.to_owned(),
        reason: format!("failed check(s): {}", failed.join(", ")),
    })
}

const fn is_completed(state: &RunState) -> bool {
    matches!(
        state.phase,
        RunPhase::Finished {
            status: RunFinishStatus::Completed
        }
    )
}

fn is_clean_pass(state: &RunState) -> bool {
    if !is_completed(state) {
        return false;
    }
    if state.checks.iter().any(|c| !c.passed) {
        return false;
    }
    !state.transcript.iter().any(|item| {
        matches!(
            item,
            TranscriptItem::ToolReply { is_error: true, .. }
                | TranscriptItem::ModelReply {
                    outcome: ModelOutcome::Err { .. },
                    ..
                }
        )
    })
}

fn detect_regression_reason(base: &RunState, cand: &RunState) -> Option<String> {
    if is_completed(base) && !is_completed(cand) {
        return Some(format!(
            "baseline completed but candidate ended in {:?}",
            cand.phase
        ));
    }

    let mut base_checks: BTreeMap<&str, bool> = BTreeMap::new();
    for check in &base.checks {
        base_checks.insert(check.check_name.as_str(), check.passed);
    }
    let mut cand_checks: BTreeMap<&str, bool> = BTreeMap::new();
    for check in &cand.checks {
        cand_checks.insert(check.check_name.as_str(), check.passed);
    }

    let mut regressed = Vec::new();
    for (name, base_passed) in &base_checks {
        if *base_passed && !cand_checks.get(name).copied().unwrap_or(false) {
            regressed.push(*name);
        }
    }
    if !regressed.is_empty() {
        return Some(format!(
            "previously passing check(s) regressed: {}",
            regressed.join(", ")
        ));
    }
    if is_clean_pass(base) && !is_clean_pass(cand) {
        return Some("baseline was clean_pass but candidate introduced failures".to_owned());
    }
    None
}

fn state_contains_text(state: &RunState, needle: &str) -> bool {
    if state
        .finish_summary
        .as_deref()
        .is_some_and(|s| s.contains(needle))
    {
        return true;
    }
    if state
        .checks
        .iter()
        .any(|c| c.check_name.contains(needle) || c.detail.contains(needle))
    {
        return true;
    }
    for item in &state.transcript {
        match item {
            TranscriptItem::ModelReply { outcome, .. } => match outcome {
                ModelOutcome::Ok { response } => {
                    for part in &response.message.content {
                        match part {
                            InferenceContentPart::Text { text } if text.contains(needle) => {
                                return true;
                            }
                            InferenceContentPart::ToolResult { content, .. }
                                if content.contains(needle) =>
                            {
                                return true;
                            }
                            InferenceContentPart::ToolCall {
                                name, arguments, ..
                            } if name.contains(needle)
                                || arguments.to_string().contains(needle) =>
                            {
                                return true;
                            }
                            _ => {}
                        }
                    }
                }
                ModelOutcome::Err { failure } => {
                    if failure.message.contains(needle) {
                        return true;
                    }
                }
            },
            TranscriptItem::ToolReply {
                tool_name, output, ..
            } => {
                if tool_name.contains(needle) || output.to_string().contains(needle) {
                    return true;
                }
            }
            TranscriptItem::ToolCall {
                tool_name,
                arguments,
                ..
            } => {
                if tool_name.contains(needle) || arguments.to_string().contains(needle) {
                    return true;
                }
            }
            TranscriptItem::ModelCall { model, .. } => {
                if model.contains(needle) {
                    return true;
                }
            }
        }
    }
    false
}
