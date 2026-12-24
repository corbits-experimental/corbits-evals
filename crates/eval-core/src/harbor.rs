//! Pure Harbor `task.toml` parser (`schema_version` 1.x) converting directly
//! into a Corbits Eval [`CaseSpec`].

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize, de};
use thiserror::Error;

use crate::keys::{CaseId, KeyError};

/// Errors produced when parsing a Harbor `task.toml` or converting it into a [`CaseSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HarborError {
    #[error("failed to parse Harbor task.toml: {0}")]
    Parse(String),
    #[error("unsupported Harbor schema_version '{0}'; expected 1.x")]
    UnsupportedSchemaVersion(String),
    #[error("missing task identifier in [task].id or [task].name and no fallback CaseId supplied")]
    MissingCaseId,
    #[error("invalid CaseId derived from Harbor task: {0}")]
    InvalidCaseId(#[from] KeyError),
    #[error("timeout_sec must be greater than zero")]
    InvalidTimeout,
    #[error("Harbor tasks with [[steps]] are not supported; import a single-step task")]
    MultiStep,
}

/// Top-level Harbor `task.toml` document (`schema_version` 1.x).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarborTaskConfig {
    #[serde(default = "default_schema_version", alias = "version")]
    pub schema_version: String,
    #[serde(default)]
    pub task: HarborTaskSection,
    #[serde(default)]
    pub metadata: HarborMetadataSection,
    #[serde(default)]
    pub environment: HarborEnvironmentSection,
    #[serde(default)]
    pub agent: HarborAgentSection,
    #[serde(default)]
    pub verifier: HarborVerifierSection,
    #[serde(default)]
    pub steps: Vec<toml::Value>,
}

/// `[task]` table in Harbor `task.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HarborTaskSection {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub cutoff: Option<String>,
}

/// `[metadata]` table in Harbor `task.toml`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct HarborMetadataSection {
    #[serde(default)]
    pub author_name: Option<String>,
    #[serde(default)]
    pub author_email: Option<String>,
    #[serde(default)]
    pub difficulty: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default, deserialize_with = "one_or_many")]
    pub tags: Vec<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, toml::Value>,
}

/// `[environment]` table in Harbor `task.toml`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct HarborEnvironmentSection {
    #[serde(default, deserialize_with = "whole_seconds")]
    pub build_timeout_sec: Option<u64>,
    #[serde(default)]
    pub cpus: Option<f64>,
    #[serde(default, alias = "memory", deserialize_with = "size_mb")]
    pub memory_mb: Option<u64>,
    #[serde(default, alias = "storage", deserialize_with = "size_mb")]
    pub storage_mb: Option<u64>,
    #[serde(default)]
    pub network_mode: Option<String>,
    /// Older name for `network_mode`, which wins when both are set.
    #[serde(default)]
    pub allow_internet: Option<bool>,
    #[serde(default)]
    pub docker_image: Option<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

/// `[agent]` table in Harbor `task.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HarborAgentSection {
    #[serde(default, deserialize_with = "whole_seconds")]
    pub timeout_sec: Option<u64>,
    #[serde(default)]
    pub max_steps: Option<u64>,
    /// Replaces the environment's `network_mode` while the agent runs.
    #[serde(default)]
    pub network_mode: Option<String>,
}

/// `[verifier]` table in Harbor `task.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HarborVerifierSection {
    #[serde(default, deserialize_with = "whole_seconds")]
    pub timeout_sec: Option<u64>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

/// Resource bounds carried on a [`CaseSpec`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ResourceLimits {
    pub cpus: Option<f64>,
    pub memory_mb: Option<u64>,
    pub storage_mb: Option<u64>,
}

/// Canonical Corbits Eval task recipe converted from Harbor or authored natively.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseSpec {
    pub case_id: CaseId,
    pub title: String,
    pub description: String,
    pub instruction_ref: String,
    pub verifier_ref: String,
    pub agent_timeout_sec: u64,
    pub verifier_timeout_sec: u64,
    pub max_steps: Option<u64>,
    /// Whether the agent may reach the whole internet; `false` for an allowlist.
    pub allow_internet: bool,
    pub cutoff: Option<String>,
    pub difficulty: Option<String>,
    pub category: Option<String>,
    pub tags: Vec<String>,
    pub docker_image: Option<String>,
    pub resource_limits: ResourceLimits,
    pub env: BTreeMap<String, String>,
    pub verifier_env: BTreeMap<String, String>,
    pub metadata: BTreeMap<String, serde_json::Value>,
}

const DEFAULT_SCHEMA_VERSION: &str = "1.4";
const DEFAULT_AGENT_TIMEOUT_SEC: u64 = 600;
const DEFAULT_VERIFIER_TIMEOUT_SEC: u64 = 600;
const INSTRUCTION_PATH: &str = "instruction.md";
const VERIFIER_PATH: &str = "tests/test.sh";

impl HarborTaskConfig {
    /// Converts a validated [`HarborTaskConfig`] into a Corbits Eval [`CaseSpec`].
    ///
    /// # Errors
    /// Returns [`HarborError`] if the task has several steps, no valid [`CaseId`] can be
    /// derived, or timeouts are zero.
    pub fn into_case_spec(self, fallback_case_id: Option<CaseId>) -> Result<CaseSpec, HarborError> {
        if !self.steps.is_empty() {
            return Err(HarborError::MultiStep);
        }
        let case_id = match (self.task.id, self.task.name.as_deref(), fallback_case_id) {
            (Some(raw_id), _, _) => CaseId::new(raw_id)?,
            (None, _, Some(fallback)) => fallback,
            (None, Some(name), None) => CaseId::new(slugify_case_id(name))?,
            (None, None, None) => return Err(HarborError::MissingCaseId),
        };

        let agent_timeout_sec = self.agent.timeout_sec.unwrap_or(DEFAULT_AGENT_TIMEOUT_SEC);
        let verifier_timeout_sec = self
            .verifier
            .timeout_sec
            .unwrap_or(DEFAULT_VERIFIER_TIMEOUT_SEC);
        if agent_timeout_sec == 0 || verifier_timeout_sec == 0 {
            return Err(HarborError::InvalidTimeout);
        }

        let title = self
            .task
            .name
            .unwrap_or_else(|| case_id.as_str().to_owned());
        let description = self.task.description.unwrap_or_default();

        let network_mode = self.agent.network_mode.or(self.environment.network_mode);
        let allow_internet = match network_mode {
            Some(mode) => mode == "public",
            None => self.environment.allow_internet.unwrap_or(true),
        };

        let mut metadata = BTreeMap::new();
        if let Some(author) = self.metadata.author_name {
            metadata.insert("author_name".to_owned(), serde_json::Value::String(author));
        }
        if let Some(email) = self.metadata.author_email {
            metadata.insert("author_email".to_owned(), serde_json::Value::String(email));
        }
        for (key, value) in self.metadata.extra {
            if let Ok(json_val) = serde_json::to_value(value) {
                metadata.insert(key, json_val);
            }
        }

        Ok(CaseSpec {
            case_id,
            title,
            description,
            instruction_ref: INSTRUCTION_PATH.to_owned(),
            verifier_ref: VERIFIER_PATH.to_owned(),
            agent_timeout_sec,
            verifier_timeout_sec,
            max_steps: self.agent.max_steps,
            allow_internet,
            cutoff: self.task.cutoff,
            difficulty: self.metadata.difficulty,
            category: self.metadata.category,
            tags: self.metadata.tags,
            docker_image: self.environment.docker_image,
            resource_limits: ResourceLimits {
                cpus: self.environment.cpus,
                memory_mb: self.environment.memory_mb,
                storage_mb: self.environment.storage_mb,
            },
            env: self.environment.env,
            verifier_env: self.verifier.env,
            metadata,
        })
    }
}

/// Parses a Harbor `task.toml` document and validates that `schema_version` is 1.x.
///
/// # Errors
/// Returns [`HarborError::Parse`] on invalid TOML or [`HarborError::UnsupportedSchemaVersion`]
/// if `schema_version` is not 1.x.
pub fn parse_harbor_toml(raw: &str) -> Result<HarborTaskConfig, HarborError> {
    let config: HarborTaskConfig =
        toml::from_str(raw).map_err(|err| HarborError::Parse(err.to_string()))?;
    if config.schema_version.split('.').next() != Some("1") {
        return Err(HarborError::UnsupportedSchemaVersion(config.schema_version));
    }
    Ok(config)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum NumberOrText {
    Number(f64),
    Text(String),
}

/// Harbor writes timeouts as floats (`120.0`); a part of a second counts as a whole one.
fn whole_seconds<'de, D: Deserializer<'de>>(input: D) -> Result<Option<u64>, D::Error> {
    whole_number(f64::deserialize(input)?.ceil()).map(Some)
}

/// Harbor's older `memory` and `storage` fields are texts such as `"2G"`; the newer ones are MB.
fn size_mb<'de, D: Deserializer<'de>>(input: D) -> Result<Option<u64>, D::Error> {
    let text = match NumberOrText::deserialize(input)? {
        NumberOrText::Number(mb) => return whole_number(mb).map(Some),
        NumberOrText::Text(text) => text.trim().to_ascii_uppercase(),
    };
    let invalid = || de::Error::custom(format!("invalid size '{text}'; expected '2G' or '512M'"));
    let (amount, mb_per_unit) = if let Some(amount) = text.strip_suffix('G') {
        (amount, 1024.0)
    } else if let Some(amount) = text.strip_suffix('M') {
        (amount, 1.0)
    } else if let Some(amount) = text.strip_suffix('K') {
        (amount, 1.0 / 1024.0)
    } else {
        return Err(invalid());
    };
    let amount: f64 = amount.parse().map_err(|_| invalid())?;
    whole_number((amount * mb_per_unit).floor()).map(Some)
}

fn whole_number<E: de::Error>(value: f64) -> Result<u64, E> {
    format!("{value:.0}")
        .parse()
        .map_err(|_| E::custom(format!("expected a positive number, got {value}")))
}

fn one_or_many<'de, D: Deserializer<'de>>(input: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(input)? {
        OneOrMany::One(tag) => vec![tag],
        OneOrMany::Many(tags) => tags,
    })
}

fn default_schema_version() -> String {
    DEFAULT_SCHEMA_VERSION.to_owned()
}

fn slugify_case_id(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | ':' | '/') {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}
