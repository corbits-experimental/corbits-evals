//! Pure-Rust Gate 2 System One (`/v1/systemone`) adapter supporting typed
//! `boolean`, `choice`, and `score` questions, 1.5s default timeout, and fail-closed
//! [`SystemOneOutcome::Fallback`] escalation.

use std::time::Duration;

use eval_core::protocol::{SystemOneDecision, SystemOneQuestion};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Configuration errors when building a [`SystemOneClient`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SystemOneConfigError {
    #[error("System One endpoint URL must not be empty")]
    EmptyEndpoint,
    #[error("failed to initialize HTTP client: {0}")]
    HttpClient(String),
}

/// Typed evaluation mode requested from Gate 2 System One (`/v1/systemone`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemOneQuestionKind {
    Boolean,
    Choice { choices: Vec<String> },
    Score { min: f64, max: f64 },
}

/// Full typed request sent to `/v1/systemone`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemOneTypedRequest {
    pub question: SystemOneQuestion,
    pub kind: SystemOneQuestionKind,
}

/// Fail-closed Gate 2 result: either a calibrated [`SystemOneDecision`] (`>=0.7`, `<=0.3`,
/// or `0.3..0.7` `Escalate`) or a fail-closed `Fallback` forcing escalation to Gate 3.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum SystemOneOutcome {
    Decision(SystemOneDecision),
    Fallback { question_id: String, reason: String },
}

/// HTTP adapter for Gate 2 System One (`/v1/systemone`).
#[derive(Debug, Clone)]
pub struct SystemOneClient {
    client: Client,
    endpoint: String,
    api_key: Option<String>,
    timeout: Duration,
}

#[derive(Debug, Serialize)]
struct WireSystemOneRequest<'a> {
    id: &'a str,
    prompt: &'a str,
    candidate: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    criteria: &'a Vec<String>,
    question_kind: &'a SystemOneQuestionKind,
}

#[derive(Debug, Deserialize)]
struct WireSystemOneResponse {
    #[serde(default)]
    question_id: Option<String>,
    #[serde(default)]
    probability: Option<f64>,
    #[serde(default)]
    score: Option<f64>,
    #[serde(default)]
    rationale: String,
}

/// Default System One timeout (1.5 seconds).
pub const DEFAULT_SYSTEM_ONE_TIMEOUT: Duration = Duration::from_millis(1_500);

/// Maximum HTTP response body size accepted from System One (1 MiB).
pub const MAX_SYSTEM_ONE_RESPONSE_BYTES: usize = 1024 * 1024;

impl SystemOneClient {
    /// Builds a new [`SystemOneClient`] targeting `base_url` (automatically appending
    /// `/v1/systemone` if absent) with the 1.5s default timeout.
    ///
    /// # Errors
    /// Returns [`SystemOneConfigError`] if `base_url` is empty or the HTTP client fails to build.
    pub fn new(
        base_url: impl Into<String>,
        api_key: Option<String>,
    ) -> Result<Self, SystemOneConfigError> {
        let raw = base_url.into();
        let trimmed = raw.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(SystemOneConfigError::EmptyEndpoint);
        }
        let endpoint = if trimmed.ends_with("/v1/systemone") {
            trimmed.to_owned()
        } else {
            format!("{trimmed}/v1/systemone")
        };
        let client = Client::builder()
            .timeout(DEFAULT_SYSTEM_ONE_TIMEOUT)
            .build()
            .map_err(|err| SystemOneConfigError::HttpClient(err.to_string()))?;
        Ok(Self {
            client,
            endpoint,
            api_key,
            timeout: DEFAULT_SYSTEM_ONE_TIMEOUT,
        })
    }

    /// Overrides the per-request timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Returns the resolved `/v1/systemone` endpoint URL.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Evaluates one typed question against `/v1/systemone`.
    ///
    /// Always fails closed: timeouts, non-2xx statuses, invalid payloads, or out-of-range
    /// probabilities return [`SystemOneOutcome::Fallback`] so the pipeline escalates to Gate 3.
    pub async fn evaluate(&self, req: &SystemOneTypedRequest) -> SystemOneOutcome {
        let qid = req.question.id.clone();
        let wire = WireSystemOneRequest {
            id: &req.question.id,
            prompt: &req.question.prompt,
            candidate: &req.question.candidate,
            reference: req.question.reference.as_deref(),
            criteria: &req.question.criteria,
            question_kind: &req.kind,
        };

        let mut builder = self
            .client
            .post(&self.endpoint)
            .timeout(self.timeout)
            .json(&wire);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }

        let response = match builder.send().await {
            Ok(resp) => resp,
            Err(err) => {
                let reason = if err.is_timeout() {
                    format!("systemone timeout after {}ms", self.timeout.as_millis())
                } else {
                    format!("systemone transport error: {err}")
                };
                return SystemOneOutcome::Fallback {
                    question_id: qid,
                    reason,
                };
            }
        };

        let status = response.status();
        if !status.is_success() {
            return SystemOneOutcome::Fallback {
                question_id: qid,
                reason: format!("systemone HTTP status {}", status.as_u16()),
            };
        }

        let bytes = match read_system_one_capped(response, MAX_SYSTEM_ONE_RESPONSE_BYTES).await {
            Ok(b) => b,
            Err(reason) => {
                return SystemOneOutcome::Fallback {
                    question_id: qid,
                    reason,
                };
            }
        };

        parse_system_one_response(&qid, &req.kind, &bytes)
    }
}

async fn read_system_one_capped(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    if let Some(len) = response.content_length()
        && len > u64::try_from(max_bytes).unwrap_or(u64::MAX)
    {
        return Err(format!(
            "systemone content-length {len} exceeds {max_bytes} byte limit"
        ));
    }
    let mut out = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| format!("failed reading systemone body: {err}"))?
    {
        if out.len().saturating_add(chunk.len()) > max_bytes {
            return Err(format!(
                "systemone response body exceeded {max_bytes} byte limit"
            ));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// Pure parser turning a `/v1/systemone` JSON body into a calibrated [`SystemOneOutcome`].
#[must_use]
pub fn parse_system_one_response(
    question_id: &str,
    kind: &SystemOneQuestionKind,
    body: &[u8],
) -> SystemOneOutcome {
    let parsed: WireSystemOneResponse = match serde_json::from_slice(body) {
        Ok(val) => val,
        Err(err) => {
            return SystemOneOutcome::Fallback {
                question_id: question_id.to_owned(),
                reason: format!("invalid systemone JSON: {err}"),
            };
        }
    };

    let normalized_prob = match (parsed.probability, parsed.score, kind) {
        (Some(prob), _, _) => prob,
        (None, Some(score), SystemOneQuestionKind::Score { min, max }) if max > min => {
            (score - min) / (max - min)
        }
        (None, Some(score), _) => score,
        (None, None, _) => {
            return SystemOneOutcome::Fallback {
                question_id: question_id.to_owned(),
                reason: "systemone response missing probability/score".to_owned(),
            };
        }
    };

    let resolved_id = parsed.question_id.unwrap_or_else(|| question_id.to_owned());
    match SystemOneDecision::new(resolved_id, normalized_prob, parsed.rationale) {
        Ok(decision) => SystemOneOutcome::Decision(decision),
        Err(err) => SystemOneOutcome::Fallback {
            question_id: question_id.to_owned(),
            reason: format!("fail-closed probability validation: {err}"),
        },
    }
}
