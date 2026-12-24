//! Pure Sans-I/O OpenTelemetry `GenAI` (`OTLP/JSON`), `PostHog` `$ai_*`, Claude Code JSONL,
//! Codex CLI rollout JSONL, and AGY JSONL trace ingestion into verified Corbits Core [`RunLog`]s.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::keys::{CaseId, ContentHash, KeyError, RunId, SetupHash, StepSeq, sha256_bytes};
use crate::protocol::{
    InferenceContentPart, InferenceFailure, InferenceFailureKind, InferenceMessage,
    InferenceRequest, InferenceResponse, InferenceRole, InferenceUsage, LogEntry, LogEvent,
    ModelOutcome, ReduceError, RunFinishStatus, RunLog, StopReason, TokenUsage, replay,
};

/// Errors produced when detecting, parsing, or verifying an external trace.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OtelError {
    #[error("trace input is empty")]
    EmptyInput,
    #[error("invalid JSON in trace: {0}")]
    InvalidJson(String),
    #[error("unable to detect or parse trace format: {0}")]
    UnsupportedFormat(String),
    #[error("trace contained no recognizable model, tool, or evaluation events")]
    EmptyTrace,
    #[error("identifier validation failed: {0}")]
    InvalidKey(#[from] KeyError),
    #[error("ingested trace failed protocol replay verification: {0}")]
    ReplayFailed(#[from] ReduceError),
}

/// Supported external trace formats ingested into Corbits Core [`RunLog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceFormat {
    #[default]
    Auto,
    OtlpJson,
    PostHogAi,
    ClaudeCodeJsonl,
    CodexJsonl,
    AgyJsonl,
}

/// Options governing trace ingestion.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestOptions {
    #[serde(default)]
    pub format: TraceFormat,
    #[serde(default)]
    pub run_id: Option<RunId>,
    #[serde(default)]
    pub case_id: Option<CaseId>,
}

/// Verified ingestion result containing the replayed [`RunLog`] and summary counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestReport {
    pub detected_format: TraceFormat,
    pub run_log: RunLog,
    pub state_hash: ContentHash,
    pub span_count: usize,
    pub model_calls: usize,
    pub tool_calls: usize,
    pub checks: usize,
    pub usage: TokenUsage,
}

struct TraceBuilder {
    events: Vec<LogEvent>,
    seen_ids: BTreeSet<String>,
    open_tools: BTreeMap<String, String>,
    closed_tool_ids: BTreeSet<String>,
    counter: u64,
    span_count: usize,
    model_calls: usize,
    tool_calls: usize,
    checks: usize,
    had_error: bool,
    inferred_trace_id: Option<String>,
    summary: Option<String>,
}

const DEFAULT_MODEL: &str = "unknown";
const DEFAULT_CASE_ID: &str = "ingested/trace";

/// Ingests an external trace payload into a verified Corbits Core [`RunLog`].
///
/// Supports `OTLP/JSON`, `PostHog` `$ai_*`, Claude Code JSONL, Codex CLI rollout
/// JSONL, and AGY JSONL formats, and verifies the resulting log with [`replay`].
///
/// # Errors
/// Returns [`OtelError`] on empty input, malformed JSON, unsupported format, empty trace,
/// or replay validation failure.
pub fn ingest_trace(raw: &str, opts: &IngestOptions) -> Result<IngestReport, OtelError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(OtelError::EmptyInput);
    }

    let format = match opts.format {
        TraceFormat::Auto => detect_format(trimmed)?,
        explicit => explicit,
    };

    let mut builder = TraceBuilder::new();
    match format {
        TraceFormat::OtlpJson => ingest_otlp_json(trimmed, &mut builder)?,
        TraceFormat::PostHogAi => ingest_posthog_ai(trimmed, &mut builder)?,
        TraceFormat::ClaudeCodeJsonl => ingest_claude_code(trimmed, &mut builder)?,
        TraceFormat::CodexJsonl => ingest_codex_jsonl(trimmed, &mut builder)?,
        TraceFormat::AgyJsonl => ingest_agy_jsonl(trimmed, &mut builder)?,
        TraceFormat::Auto => {
            return Err(OtelError::UnsupportedFormat(
                "auto detection did not resolve format".to_owned(),
            ));
        }
    }

    builder.close_dangling_tools();
    if builder.events.is_empty() {
        return Err(OtelError::EmptyTrace);
    }

    let run_id = match &opts.run_id {
        Some(id) => id.clone(),
        None => sanitize_run_id(builder.inferred_trace_id.as_deref(), trimmed.as_bytes())?,
    };
    let case_id = match &opts.case_id {
        Some(id) => id.clone(),
        None => CaseId::new(DEFAULT_CASE_ID)?,
    };

    let format_tag = format_label(format);
    let mut entries = Vec::with_capacity(builder.events.len().saturating_add(2));
    entries.push(LogEntry {
        seq: StepSeq::new(0),
        event: LogEvent::RunStarted {
            run_id: run_id.clone(),
            case_id,
            setup_hash: SetupHash::new(sha256_bytes(format_tag.as_bytes())),
            director_hash: sha256_bytes(format!("corbits.eval.ingest.{format_tag}").as_bytes()),
            parent_run: None,
            fork_after_step: None,
            fork_mode: None,
            prefix_rewritten: false,
            projected_prefix_end_seq: None,
            overrides: Vec::new(),
        },
    });
    for event in builder.events {
        let seq = StepSeq::new(u64::try_from(entries.len()).unwrap_or(u64::MAX));
        entries.push(LogEntry { seq, event });
    }
    let finish_seq = StepSeq::new(u64::try_from(entries.len()).unwrap_or(u64::MAX));
    let status = if builder.had_error {
        RunFinishStatus::InfraError
    } else {
        RunFinishStatus::Completed
    };
    let summary = builder
        .summary
        .unwrap_or_else(|| format!("ingested {format_tag} trace"));
    entries.push(LogEntry {
        seq: finish_seq,
        event: LogEvent::RunFinished {
            status,
            final_world_hash: Some(sha256_bytes(trimmed.as_bytes())),
            summary,
        },
    });

    let state = replay(&entries)?;
    Ok(IngestReport {
        detected_format: format,
        run_log: RunLog { run_id, entries },
        state_hash: state.state_hash,
        span_count: builder.span_count,
        model_calls: builder.model_calls,
        tool_calls: builder.tool_calls,
        checks: builder.checks,
        usage: state.usage,
    })
}

impl TraceBuilder {
    const fn new() -> Self {
        Self {
            events: Vec::new(),
            seen_ids: BTreeSet::new(),
            open_tools: BTreeMap::new(),
            closed_tool_ids: BTreeSet::new(),
            counter: 0,
            span_count: 0,
            model_calls: 0,
            tool_calls: 0,
            checks: 0,
            had_error: false,
            inferred_trace_id: None,
            summary: None,
        }
    }

    fn alloc_id(&mut self, preferred: Option<&str>, prefix: &str) -> String {
        if let Some(raw) = preferred
            && !raw.is_empty()
            && self.seen_ids.insert(raw.to_owned())
        {
            return raw.to_owned();
        }
        loop {
            let candidate = format!("{prefix}-{}", self.counter);
            self.counter = self.counter.saturating_add(1);
            if self.seen_ids.insert(candidate.clone()) {
                return candidate;
            }
        }
    }

    fn note_trace_id(&mut self, id: Option<&str>) {
        if self.inferred_trace_id.is_none()
            && let Some(raw) = id
            && !raw.is_empty()
        {
            self.inferred_trace_id = Some(raw.to_owned());
        }
    }

    fn push_model_pair(
        &mut self,
        preferred_id: Option<&str>,
        request: InferenceRequest,
        outcome: ModelOutcome,
    ) {
        let call_id = self.alloc_id(preferred_id, "m");
        self.model_calls = self.model_calls.saturating_add(1);
        if matches!(outcome, ModelOutcome::Err { .. }) {
            self.had_error = true;
        }
        self.events.push(LogEvent::ModelCalled {
            call_id: call_id.clone(),
            request,
        });
        self.events
            .push(LogEvent::ModelReplied { call_id, outcome });
    }

    fn has_open_tool_call(&self, call_id: &str) -> bool {
        self.open_tools.contains_key(call_id)
    }

    fn has_closed_tool_call(&self, call_id: &str) -> bool {
        self.closed_tool_ids.contains(call_id)
    }

    fn push_tool_pair(
        &mut self,
        preferred_id: Option<&str>,
        tool_name: String,
        arguments: Value,
        output: Value,
        is_error: bool,
    ) {
        let call_id = self.alloc_id(preferred_id, "tc");
        self.closed_tool_ids.insert(call_id.clone());
        self.tool_calls = self.tool_calls.saturating_add(1);
        self.events.push(LogEvent::ToolCalled {
            call_id: call_id.clone(),
            tool_name: tool_name.clone(),
            arguments,
        });
        self.events.push(LogEvent::ToolReplied {
            call_id,
            tool_name,
            output,
            is_error,
        });
    }

    fn open_tool_call(&mut self, preferred_id: Option<&str>, tool_name: String, arguments: Value) {
        let call_id = self.alloc_id(preferred_id, "tc");
        self.tool_calls = self.tool_calls.saturating_add(1);
        self.open_tools.insert(call_id.clone(), tool_name.clone());
        self.events.push(LogEvent::ToolCalled {
            call_id,
            tool_name,
            arguments,
        });
    }

    fn close_tool_call(
        &mut self,
        call_id: Option<&str>,
        fallback_name: Option<&str>,
        output: Value,
        is_error: bool,
    ) {
        if let Some(id) = call_id {
            if let Some(tool_name) = self.open_tools.remove(id) {
                self.closed_tool_ids.insert(id.to_owned());
                self.events.push(LogEvent::ToolReplied {
                    call_id: id.to_owned(),
                    tool_name,
                    output,
                    is_error,
                });
                return;
            }
            if self.closed_tool_ids.contains(id) {
                return;
            }
        }
        if let Some((first_id, tool_name)) = self
            .open_tools
            .iter()
            .find(|(_, name)| fallback_name.is_none_or(|f| name.as_str() == f))
            .map(|(k, v)| (k.clone(), v.clone()))
        {
            self.open_tools.remove(&first_id);
            self.closed_tool_ids.insert(first_id.clone());
            self.events.push(LogEvent::ToolReplied {
                call_id: first_id,
                tool_name,
                output,
                is_error,
            });
            return;
        }
        let name = fallback_name.unwrap_or("tool").to_owned();
        self.push_tool_pair(call_id, name, json!({}), output, is_error);
    }

    fn close_dangling_tools(&mut self) {
        let remaining: Vec<(String, String)> =
            std::mem::take(&mut self.open_tools).into_iter().collect();
        for (call_id, tool_name) in remaining {
            self.had_error = true;
            self.closed_tool_ids.insert(call_id.clone());
            self.events.push(LogEvent::ToolReplied {
                call_id,
                tool_name,
                output: Value::String("unclosed tool call".to_owned()),
                is_error: true,
            });
        }
    }

    fn push_check(&mut self, check_name: String, passed: bool, score: Option<f64>, detail: String) {
        self.checks = self.checks.saturating_add(1);
        self.events.push(LogEvent::CheckEvaluated {
            check_name,
            passed,
            score,
            detail,
        });
    }
}

const fn format_label(format: TraceFormat) -> &'static str {
    match format {
        TraceFormat::Auto => "auto",
        TraceFormat::OtlpJson => "otlp_json",
        TraceFormat::PostHogAi => "posthog_ai",
        TraceFormat::ClaudeCodeJsonl => "claude_code_jsonl",
        TraceFormat::CodexJsonl => "codex_jsonl",
        TraceFormat::AgyJsonl => "agy_jsonl",
    }
}

fn detect_format(raw: &str) -> Result<TraceFormat, OtelError> {
    if let Ok(val) = serde_json::from_str::<Value>(raw)
        && let Some(fmt) = classify_json_value(&val)
    {
        return Ok(fmt);
    }
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value =
            serde_json::from_str(trimmed).map_err(|err| OtelError::InvalidJson(err.to_string()))?;
        if let Some(fmt) = classify_json_value(&val) {
            return Ok(fmt);
        }
    }
    Err(OtelError::UnsupportedFormat(
        "could not identify OTLP/JSON, PostHog $ai_*, Claude Code, Codex, or AGY trace".to_owned(),
    ))
}

fn classify_json_value(val: &Value) -> Option<TraceFormat> {
    if let Value::Array(items) = val {
        for item in items {
            if let Some(fmt) = classify_json_value(item) {
                return Some(fmt);
            }
        }
        return None;
    }
    let obj = val.as_object()?;
    if obj.contains_key("resourceSpans") || obj.contains_key("resourceLogs") {
        return Some(TraceFormat::OtlpJson);
    }
    if is_posthog_object(obj) {
        return Some(TraceFormat::PostHogAi);
    }
    if let Some(kind) = obj.get("type").and_then(Value::as_str) {
        if matches!(
            kind,
            "session_meta" | "turn_context" | "response_item" | "event_msg"
        ) {
            return Some(TraceFormat::CodexJsonl);
        }
        if matches!(kind, "user" | "assistant" | "system" | "summary")
            && (obj.contains_key("message")
                || obj.contains_key("summary")
                || obj.contains_key("costUSD")
                || obj.contains_key("sessionId"))
        {
            return Some(TraceFormat::ClaudeCodeJsonl);
        }
    }
    if obj.contains_key("parts") && (obj.contains_key("role") || obj.contains_key("usageMetadata"))
    {
        return Some(TraceFormat::AgyJsonl);
    }
    None
}

fn is_posthog_object(obj: &serde_json::Map<String, Value>) -> bool {
    if obj
        .get("event")
        .and_then(Value::as_str)
        .is_some_and(|e| e.starts_with("$ai_"))
    {
        return true;
    }
    if obj.keys().any(|k| k.starts_with("$ai_")) {
        return true;
    }
    obj.get("properties")
        .and_then(Value::as_object)
        .is_some_and(|props| props.keys().any(|k| k.starts_with("$ai_")))
}

fn parse_records(raw: &str) -> Result<Vec<Value>, OtelError> {
    if let Ok(val) = serde_json::from_str::<Value>(raw) {
        return match val {
            Value::Array(items) => Ok(items),
            other => Ok(vec![other]),
        };
    }
    let mut records = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: Value =
            serde_json::from_str(trimmed).map_err(|err| OtelError::InvalidJson(err.to_string()))?;
        records.push(parsed);
    }
    Ok(records)
}

fn ingest_otlp_json(raw: &str, builder: &mut TraceBuilder) -> Result<(), OtelError> {
    let root: Value =
        serde_json::from_str(raw).map_err(|err| OtelError::InvalidJson(err.to_string()))?;
    let mut spans: Vec<(u64, String, &Value)> = Vec::new();

    if let Some(res_spans) = root.get("resourceSpans").and_then(Value::as_array) {
        for rs in res_spans {
            if let Some(scope_spans) = rs.get("scopeSpans").and_then(Value::as_array) {
                for ss in scope_spans {
                    if let Some(arr) = ss.get("spans").and_then(Value::as_array) {
                        for span in arr {
                            let start = parse_u64_field(span.get("startTimeUnixNano")).unwrap_or(0);
                            let id = span
                                .get("spanId")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            spans.push((start, id, span));
                        }
                    }
                }
            }
        }
    }

    spans.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, _, span) in spans {
        ingest_otlp_span(span, builder);
    }

    if let Some(res_logs) = root.get("resourceLogs").and_then(Value::as_array) {
        for rl in res_logs {
            if let Some(scope_logs) = rl.get("scopeLogs").and_then(Value::as_array) {
                for sl in scope_logs {
                    if let Some(records) = sl.get("logRecords").and_then(Value::as_array) {
                        for record in records {
                            ingest_otlp_log_record(record, builder);
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn ingest_otlp_span(span: &Value, builder: &mut TraceBuilder) {
    builder.span_count = builder.span_count.saturating_add(1);
    builder.note_trace_id(span.get("traceId").and_then(Value::as_str));

    let attrs = decode_otlp_attributes(span.get("attributes"));
    let op_name = attrs
        .get("gen_ai.operation.name")
        .and_then(Value::as_str)
        .unwrap_or("");
    let span_id = span.get("spanId").and_then(Value::as_str);

    if let Some(events) = span.get("events").and_then(Value::as_array) {
        for ev in events {
            let name = ev.get("name").and_then(Value::as_str).unwrap_or("");
            if name == "gen_ai.evaluation.result" {
                let ev_attrs = decode_otlp_attributes(ev.get("attributes"));
                emit_otlp_evaluation(&ev_attrs, builder);
            }
        }
    }

    let is_tool = op_name == "execute_tool" || attrs.contains_key("gen_ai.tool.name");
    if is_tool {
        ingest_otlp_tool_span(span, span_id, &attrs, builder);
        return;
    }

    let is_model = attrs.contains_key("gen_ai.request.model")
        || attrs.contains_key("gen_ai.input.messages")
        || attrs.contains_key("gen_ai.output.messages")
        || matches!(op_name, "chat" | "generate_content" | "text_completion");
    if is_model {
        ingest_otlp_model_span(span, span_id, op_name, &attrs, builder);
    }
}

fn ingest_otlp_tool_span(
    span: &Value,
    span_id: Option<&str>,
    attrs: &BTreeMap<String, Value>,
    builder: &mut TraceBuilder,
) {
    let tool_name = attrs
        .get("gen_ai.tool.name")
        .and_then(Value::as_str)
        .or_else(|| span.get("name").and_then(Value::as_str))
        .unwrap_or("tool")
        .to_owned();
    let call_id = attrs
        .get("gen_ai.tool.call.id")
        .and_then(Value::as_str)
        .or(span_id);
    let arguments = attrs
        .get("gen_ai.tool.call.arguments")
        .map_or_else(|| json!({}), parse_maybe_json_value);
    let output = attrs
        .get("gen_ai.tool.call.result")
        .map_or(Value::Null, parse_maybe_json_value);
    builder.push_tool_pair(call_id, tool_name, arguments, output, span_is_error(span));
}

fn ingest_otlp_model_span(
    span: &Value,
    span_id: Option<&str>,
    op_name: &str,
    attrs: &BTreeMap<String, Value>,
    builder: &mut TraceBuilder,
) {
    let model = attrs
        .get("gen_ai.request.model")
        .or_else(|| attrs.get("gen_ai.response.model"))
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_MODEL)
        .to_owned();
    let provider = attrs
        .get("gen_ai.provider.name")
        .or_else(|| attrs.get("gen_ai.system"))
        .and_then(Value::as_str);
    let system = attrs
        .get("gen_ai.system_instructions")
        .and_then(extract_system_instructions);
    let input_messages = attrs
        .get("gen_ai.input.messages")
        .map(parse_genai_messages)
        .unwrap_or_default();
    let output_messages = attrs
        .get("gen_ai.output.messages")
        .map(parse_genai_messages)
        .unwrap_or_default();

    let mut metadata = BTreeMap::new();
    if let Some(prov) = provider {
        metadata.insert("provider".to_owned(), Value::String(prov.to_owned()));
    }
    if !op_name.is_empty() {
        metadata.insert("operation".to_owned(), Value::String(op_name.to_owned()));
    }

    let request = InferenceRequest {
        model: model.clone(),
        system,
        messages: input_messages,
        tools: Vec::new(),
        temperature: attrs.get("gen_ai.request.temperature").and_then(as_f64),
        top_p: attrs.get("gen_ai.request.top_p").and_then(as_f64),
        top_k: attrs.get("gen_ai.request.top_k").and_then(as_u32),
        max_tokens: attrs.get("gen_ai.request.max_tokens").and_then(as_u32),
        images: Vec::new(),
        metadata,
    };

    let usage = InferenceUsage {
        input_tokens: attrs
            .get("gen_ai.usage.input_tokens")
            .and_then(as_u64)
            .unwrap_or(0),
        output_tokens: attrs
            .get("gen_ai.usage.output_tokens")
            .and_then(as_u64)
            .unwrap_or(0),
        cached_input_tokens: attrs
            .get("gen_ai.usage.cache_read.input_tokens")
            .and_then(as_u64)
            .unwrap_or(0),
    };
    let latency_ms = span_duration_ms(span);
    let outcome = build_otlp_model_outcome(span, model, output_messages, attrs, usage, latency_ms);
    builder.push_model_pair(span_id, request, outcome);
}

fn build_otlp_model_outcome(
    span: &Value,
    model: String,
    output_messages: Vec<InferenceMessage>,
    attrs: &BTreeMap<String, Value>,
    usage: InferenceUsage,
    latency_ms: u64,
) -> ModelOutcome {
    if span_is_error(span) {
        let err_msg = span
            .pointer("/status/message")
            .and_then(Value::as_str)
            .unwrap_or("OTLP span error")
            .to_owned();
        return ModelOutcome::Err {
            failure: InferenceFailure {
                kind: InferenceFailureKind::ProviderError,
                message: err_msg,
                retryable: false,
                status_code: None,
            },
        };
    }
    let role = output_messages
        .first()
        .map_or(InferenceRole::Assistant, |m| m.role);
    let content: Vec<InferenceContentPart> = output_messages
        .into_iter()
        .flat_map(|m| m.content)
        .collect();
    let reply_msg = InferenceMessage { role, content };
    let has_tool_call = reply_msg
        .content
        .iter()
        .any(|p| matches!(p, InferenceContentPart::ToolCall { .. }));
    let cost_micros = attrs
        .get("gen_ai.usage.cost")
        .or_else(|| attrs.get("gen_ai.cost.usd"))
        .and_then(as_f64)
        .map_or(0, usd_to_micros);
    ModelOutcome::Ok {
        response: InferenceResponse {
            model,
            message: reply_msg,
            stop_reason: if has_tool_call {
                StopReason::ToolUse
            } else {
                StopReason::EndTurn
            },
            usage,
            latency_ms,
            cost_micros,
        },
    }
}

fn ingest_otlp_log_record(record: &Value, builder: &mut TraceBuilder) {
    let attrs = decode_otlp_attributes(record.get("attributes"));
    let event_name = record
        .get("eventName")
        .and_then(Value::as_str)
        .or_else(|| attrs.get("event.name").and_then(Value::as_str))
        .unwrap_or("");
    if event_name == "gen_ai.evaluation.result" || attrs.contains_key("gen_ai.evaluation.name") {
        builder.note_trace_id(record.get("traceId").and_then(Value::as_str));
        emit_otlp_evaluation(&attrs, builder);
    }
}

fn emit_otlp_evaluation(attrs: &BTreeMap<String, Value>, builder: &mut TraceBuilder) {
    let check_name = attrs
        .get("gen_ai.evaluation.name")
        .and_then(Value::as_str)
        .unwrap_or("evaluation")
        .to_owned();
    let score = attrs.get("gen_ai.evaluation.score.value").and_then(as_f64);
    let label = attrs
        .get("gen_ai.evaluation.score.label")
        .and_then(Value::as_str);
    let passed = attrs
        .get("pass")
        .or_else(|| attrs.get("passed"))
        .and_then(Value::as_bool)
        .or_else(|| {
            label.map(|l| {
                let lower = l.to_ascii_lowercase();
                lower == "pass" || lower == "passed" || lower == "true" || lower == "approve"
            })
        })
        .or_else(|| score.map(|s| s >= 0.5))
        .unwrap_or(false);
    let detail = attrs
        .get("gen_ai.evaluation.explanation")
        .and_then(Value::as_str)
        .or(label)
        .unwrap_or(if passed { "pass" } else { "fail" })
        .to_owned();
    builder.push_check(check_name, passed, score, detail);
}

fn decode_otlp_attributes(raw: Option<&Value>) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    let Some(items) = raw.and_then(Value::as_array) else {
        return map;
    };
    for item in items {
        if let Some(key) = item.get("key").and_then(Value::as_str)
            && let Some(val) = item.get("value")
        {
            map.insert(key.to_owned(), decode_any_value(val));
        }
    }
    map
}

fn decode_any_value(val: &Value) -> Value {
    let Some(obj) = val.as_object() else {
        return val.clone();
    };
    if let Some(v) = obj.get("stringValue") {
        return v.clone();
    }
    if let Some(v) = obj.get("intValue") {
        if let Some(s) = v.as_str() {
            if let Ok(parsed) = s.parse::<i64>() {
                return Value::from(parsed);
            }
            if let Ok(parsed) = s.parse::<u64>() {
                return Value::from(parsed);
            }
        }
        return v.clone();
    }
    if let Some(v) = obj.get("doubleValue") {
        return v.clone();
    }
    if let Some(v) = obj.get("boolValue") {
        return v.clone();
    }
    if let Some(arr) = obj
        .get("arrayValue")
        .and_then(|a| a.get("values"))
        .and_then(Value::as_array)
    {
        return Value::Array(arr.iter().map(decode_any_value).collect());
    }
    if let Some(kvs) = obj
        .get("kvlistValue")
        .and_then(|a| a.get("values"))
        .and_then(Value::as_array)
    {
        let mut out = serde_json::Map::new();
        for kv in kvs {
            if let Some(k) = kv.get("key").and_then(Value::as_str)
                && let Some(v) = kv.get("value")
            {
                out.insert(k.to_owned(), decode_any_value(v));
            }
        }
        return Value::Object(out);
    }
    val.clone()
}

fn extract_system_instructions(val: &Value) -> Option<String> {
    let resolved = parse_maybe_json_value(val);
    match resolved {
        Value::String(s) => Some(s),
        Value::Array(parts) => {
            let texts: Vec<String> = parts
                .iter()
                .filter_map(|p| {
                    p.get("content")
                        .or_else(|| p.get("text"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .collect();
            if texts.is_empty() {
                None
            } else {
                Some(texts.join("\n"))
            }
        }
        _ => None,
    }
}

fn parse_genai_messages(val: &Value) -> Vec<InferenceMessage> {
    let resolved = parse_maybe_json_value(val);
    let Some(arr) = resolved.as_array() else {
        return Vec::new();
    };
    arr.iter().filter_map(parse_one_genai_message).collect()
}

fn parse_one_genai_message(item: &Value) -> Option<InferenceMessage> {
    let obj = item.as_object()?;
    let role = parse_role(obj.get("role").and_then(Value::as_str).unwrap_or("user"));
    let mut parts = Vec::new();

    if let Some(raw_parts) = obj.get("parts").and_then(Value::as_array) {
        for part in raw_parts {
            if let Some(parsed) = parse_genai_part(part) {
                parts.push(parsed);
            }
        }
    } else if let Some(content) = obj.get("content") {
        parse_generic_content(content, &mut parts);
    }

    Some(InferenceMessage {
        role,
        content: parts,
    })
}

fn parse_genai_part(part: &Value) -> Option<InferenceContentPart> {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
    match kind {
        "tool_call" | "tool_use" => {
            let id = part
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("tc")
                .to_owned();
            let name = part
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let arguments = part
                .get("arguments")
                .or_else(|| part.get("input"))
                .map_or_else(|| json!({}), parse_maybe_json_value);
            Some(InferenceContentPart::ToolCall {
                id,
                name,
                arguments,
            })
        }
        "tool_call_response" | "tool_result" => {
            let tool_call_id = part
                .get("id")
                .or_else(|| part.get("tool_call_id"))
                .and_then(Value::as_str)
                .unwrap_or("tc")
                .to_owned();
            let name = part
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let content = part
                .get("response")
                .or_else(|| part.get("result"))
                .or_else(|| part.get("content"))
                .map(value_to_string)
                .unwrap_or_default();
            let is_error = part
                .get("is_error")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Some(InferenceContentPart::ToolResult {
                tool_call_id,
                name,
                content,
                is_error,
            })
        }
        _ => part
            .get("content")
            .or_else(|| part.get("text"))
            .and_then(Value::as_str)
            .map(|text| InferenceContentPart::Text {
                text: text.to_owned(),
            }),
    }
}

fn ingest_posthog_ai(raw: &str, builder: &mut TraceBuilder) -> Result<(), OtelError> {
    let records = parse_records(raw)?;
    for rec in &records {
        builder.span_count = builder.span_count.saturating_add(1);
        let event_name = rec
            .get("event")
            .and_then(Value::as_str)
            .unwrap_or("$ai_generation");
        let props = rec
            .get("properties")
            .and_then(Value::as_object)
            .or_else(|| rec.as_object());
        let Some(props) = props else {
            continue;
        };
        builder.note_trace_id(props.get("$ai_trace_id").and_then(Value::as_str));

        match event_name {
            "$ai_span" => {
                let tool_name = props
                    .get("$ai_span_name")
                    .and_then(Value::as_str)
                    .unwrap_or("span")
                    .to_owned();
                let call_id = props.get("$ai_span_id").and_then(Value::as_str);
                let args = props
                    .get("$ai_input_state")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let output = props
                    .get("$ai_output_state")
                    .cloned()
                    .unwrap_or(Value::Null);
                let is_error = props
                    .get("$ai_is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                builder.push_tool_pair(call_id, tool_name, args, output, is_error);
            }
            "$ai_trace" => {
                if let Some(name) = props.get("$ai_trace_name").and_then(Value::as_str) {
                    builder.summary = Some(name.to_owned());
                }
            }
            _ => {
                ingest_posthog_generation(props, builder);
            }
        }
    }
    Ok(())
}

fn ingest_posthog_generation(props: &serde_json::Map<String, Value>, builder: &mut TraceBuilder) {
    let model = props
        .get("$ai_model")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_MODEL)
        .to_owned();
    let messages = props
        .get("$ai_input")
        .map(parse_flexible_messages)
        .unwrap_or_default();
    let request = InferenceRequest {
        model: model.clone(),
        system: None,
        messages,
        tools: Vec::new(),
        temperature: props.get("$ai_temperature").and_then(as_f64),
        top_p: props.get("$ai_top_p").and_then(as_f64),
        top_k: props.get("$ai_top_k").and_then(as_u32),
        max_tokens: props.get("$ai_max_tokens").and_then(as_u32),
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };

    let is_error = props
        .get("$ai_is_error")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let call_id = props.get("$ai_span_id").and_then(Value::as_str);

    let outcome = if is_error {
        let msg = props.get("$ai_error").map_or_else(
            || "PostHog $ai_generation error".to_owned(),
            value_to_string,
        );
        ModelOutcome::Err {
            failure: InferenceFailure {
                kind: InferenceFailureKind::ProviderError,
                message: msg,
                retryable: false,
                status_code: None,
            },
        }
    } else {
        let reply_msg = props
            .get("$ai_output_choices")
            .and_then(extract_posthog_output)
            .unwrap_or_else(|| InferenceMessage {
                role: InferenceRole::Assistant,
                content: Vec::new(),
            });
        let usage = InferenceUsage {
            input_tokens: props.get("$ai_input_tokens").and_then(as_u64).unwrap_or(0),
            output_tokens: props.get("$ai_output_tokens").and_then(as_u64).unwrap_or(0),
            cached_input_tokens: props
                .get("$ai_cache_read_input_tokens")
                .and_then(as_u64)
                .unwrap_or(0),
        };
        let latency_ms = props
            .get("$ai_latency")
            .and_then(as_f64)
            .map_or(0, seconds_to_ms);
        let cost_micros = props
            .get("$ai_total_cost_usd")
            .and_then(as_f64)
            .map_or(0, usd_to_micros);
        ModelOutcome::Ok {
            response: InferenceResponse {
                model,
                message: reply_msg,
                stop_reason: StopReason::EndTurn,
                usage,
                latency_ms,
                cost_micros,
            },
        }
    };

    builder.push_model_pair(call_id, request, outcome);
}

fn extract_posthog_output(val: &Value) -> Option<InferenceMessage> {
    let first = val.as_array()?.first()?;
    let target = first.get("message").unwrap_or(first);
    parse_one_genai_message(target)
}

fn ingest_claude_code(raw: &str, builder: &mut TraceBuilder) -> Result<(), OtelError> {
    let records = parse_records(raw)?;
    let mut system_prompt: Option<String> = None;
    let mut history: Vec<InferenceMessage> = Vec::new();

    for rec in &records {
        builder.span_count = builder.span_count.saturating_add(1);
        builder.note_trace_id(rec.get("sessionId").and_then(Value::as_str));
        let kind = rec.get("type").and_then(Value::as_str).unwrap_or("");

        match kind {
            "summary" => {
                if let Some(s) = rec.get("summary").and_then(Value::as_str) {
                    builder.summary = Some(s.to_owned());
                }
            }
            "system" => {
                if let Some(text) = rec
                    .pointer("/message/content")
                    .or_else(|| rec.get("content"))
                    .map(value_to_string)
                    && !text.is_empty()
                {
                    system_prompt = Some(text);
                }
            }
            "user" => {
                let mut parts = Vec::new();
                if let Some(content) = rec
                    .pointer("/message/content")
                    .or_else(|| rec.get("content"))
                {
                    parse_generic_content(content, &mut parts);
                }
                for part in &parts {
                    if let InferenceContentPart::ToolResult {
                        tool_call_id,
                        name,
                        content,
                        is_error,
                    } = part
                    {
                        builder.close_tool_call(
                            Some(tool_call_id.as_str()),
                            Some(name.as_str()),
                            Value::String(content.clone()),
                            *is_error,
                        );
                    }
                }
                if !parts.is_empty() {
                    history.push(InferenceMessage {
                        role: InferenceRole::User,
                        content: parts,
                    });
                }
            }
            "assistant" => {
                ingest_claude_assistant(rec, system_prompt.as_deref(), &mut history, builder);
            }
            _ => {}
        }
    }
    Ok(())
}

fn ingest_claude_assistant(
    rec: &Value,
    system_prompt: Option<&str>,
    history: &mut Vec<InferenceMessage>,
    builder: &mut TraceBuilder,
) {
    let msg_obj = rec.get("message").unwrap_or(rec);
    let model = msg_obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_MODEL)
        .to_owned();
    let mut parts = Vec::new();
    if let Some(content) = msg_obj.get("content") {
        parse_generic_content(content, &mut parts);
    }

    let usage_obj = msg_obj.get("usage");
    let usage = InferenceUsage {
        input_tokens: usage_obj
            .and_then(|u| u.get("input_tokens"))
            .and_then(as_u64)
            .unwrap_or(0),
        output_tokens: usage_obj
            .and_then(|u| u.get("output_tokens"))
            .and_then(as_u64)
            .unwrap_or(0),
        cached_input_tokens: usage_obj
            .and_then(|u| u.get("cache_read_input_tokens"))
            .and_then(as_u64)
            .unwrap_or(0),
    };
    let cost_micros = rec.get("costUSD").and_then(as_f64).map_or(0, usd_to_micros);

    let has_tools = parts
        .iter()
        .any(|p| matches!(p, InferenceContentPart::ToolCall { .. }));
    let assistant_msg = InferenceMessage {
        role: InferenceRole::Assistant,
        content: parts.clone(),
    };
    let req = InferenceRequest {
        model: model.clone(),
        system: system_prompt.map(str::to_owned),
        messages: history.clone(),
        tools: Vec::new(),
        temperature: None,
        top_p: None,
        top_k: None,
        max_tokens: None,
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };
    builder.push_model_pair(
        rec.get("uuid").and_then(Value::as_str),
        req,
        ModelOutcome::Ok {
            response: InferenceResponse {
                model,
                message: assistant_msg.clone(),
                stop_reason: if has_tools {
                    StopReason::ToolUse
                } else {
                    StopReason::EndTurn
                },
                usage,
                latency_ms: 0,
                cost_micros,
            },
        },
    );
    history.push(assistant_msg);

    for part in parts {
        if let InferenceContentPart::ToolCall {
            id,
            name,
            arguments,
        } = part
        {
            builder.open_tool_call(Some(&id), name, arguments);
        }
    }
}

fn ingest_codex_jsonl(raw: &str, builder: &mut TraceBuilder) -> Result<(), OtelError> {
    let records = parse_records(raw)?;
    let mut model = DEFAULT_MODEL.to_owned();
    let mut system_prompt: Option<String> = None;
    let mut history: Vec<InferenceMessage> = Vec::new();
    let mut pending_usage = InferenceUsage::default();

    for rec in &records {
        builder.span_count = builder.span_count.saturating_add(1);
        let kind = rec.get("type").and_then(Value::as_str).unwrap_or("");
        let payload = rec.get("payload").unwrap_or(rec);

        match kind {
            "session_meta" => {
                builder.note_trace_id(payload.get("id").and_then(Value::as_str));
                if let Some(m) = payload.get("model").and_then(Value::as_str) {
                    m.clone_into(&mut model);
                }
            }
            "turn_context" => {
                if let Some(m) = payload.get("model").and_then(Value::as_str) {
                    m.clone_into(&mut model);
                }
                if let Some(sys) = payload
                    .get("instructions")
                    .or_else(|| payload.get("system_prompt"))
                    .and_then(Value::as_str)
                {
                    system_prompt = Some(sys.to_owned());
                }
            }
            "response_item" => {
                ingest_codex_response_item(
                    payload,
                    &model,
                    system_prompt.as_deref(),
                    &mut history,
                    &mut pending_usage,
                    builder,
                );
            }
            "event_msg" => {
                ingest_codex_event_msg(
                    payload,
                    &model,
                    system_prompt.as_deref(),
                    &mut history,
                    &mut pending_usage,
                    builder,
                );
            }
            _ => {}
        }
    }
    Ok(())
}

fn ingest_codex_response_item(
    payload: &Value,
    model: &str,
    system_prompt: Option<&str>,
    history: &mut Vec<InferenceMessage>,
    pending_usage: &mut InferenceUsage,
    builder: &mut TraceBuilder,
) {
    let item_type = payload.get("type").and_then(Value::as_str).unwrap_or("");
    match item_type {
        "function_call" | "custom_tool_call" => {
            let call_id = payload.get("call_id").and_then(Value::as_str);
            let name = payload
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let args = payload
                .get("arguments")
                .or_else(|| payload.get("input"))
                .map_or_else(|| json!({}), parse_maybe_json_value);
            builder.open_tool_call(call_id, name, args);
        }
        "function_call_output" | "custom_tool_call_output" => {
            let call_id = payload.get("call_id").and_then(Value::as_str);
            let output = payload
                .get("output")
                .map_or(Value::Null, parse_maybe_json_value);
            builder.close_tool_call(call_id, None, output, false);
        }
        "message" => {
            let role = parse_role(
                payload
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user"),
            );
            let mut parts = Vec::new();
            if let Some(content) = payload.get("content") {
                parse_generic_content(content, &mut parts);
            }
            let msg = InferenceMessage {
                role,
                content: parts,
            };
            if role == InferenceRole::Assistant {
                let usage = std::mem::take(pending_usage);
                emit_simple_model_turn(model, system_prompt, history, msg, usage, builder);
            } else {
                history.push(msg);
            }
        }
        _ => {}
    }
}

fn ingest_codex_event_msg(
    payload: &Value,
    model: &str,
    system_prompt: Option<&str>,
    history: &mut Vec<InferenceMessage>,
    pending_usage: &mut InferenceUsage,
    builder: &mut TraceBuilder,
) {
    let ev_type = payload.get("type").and_then(Value::as_str).unwrap_or("");
    match ev_type {
        "UserMessage" | "user_message" => {
            if let Some(text) = payload
                .get("message")
                .or_else(|| payload.get("text"))
                .and_then(Value::as_str)
            {
                history.push(InferenceMessage {
                    role: InferenceRole::User,
                    content: vec![InferenceContentPart::Text {
                        text: text.to_owned(),
                    }],
                });
            }
        }
        "AgentMessage" | "agent_message" => {
            if let Some(text) = payload
                .get("message")
                .or_else(|| payload.get("text"))
                .and_then(Value::as_str)
            {
                let msg = InferenceMessage {
                    role: InferenceRole::Assistant,
                    content: vec![InferenceContentPart::Text {
                        text: text.to_owned(),
                    }],
                };
                let usage = std::mem::take(pending_usage);
                emit_simple_model_turn(model, system_prompt, history, msg, usage, builder);
            }
        }
        "CommandExecution" | "exec_command_end" => {
            let call_id = payload.get("call_id").and_then(Value::as_str);
            if let Some(cid) = call_id
                && builder.has_closed_tool_call(cid)
            {
                return;
            }
            let cmd = payload
                .get("command")
                .cloned()
                .unwrap_or_else(|| json!("command"));
            let output = payload
                .get("output")
                .or_else(|| payload.get("stdout"))
                .cloned()
                .unwrap_or(Value::Null);
            let exit_code = payload
                .get("exit_code")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            if let Some(cid) = call_id
                && builder.has_open_tool_call(cid)
            {
                builder.close_tool_call(Some(cid), Some("shell"), output, exit_code != 0);
                return;
            }
            builder.push_tool_pair(
                call_id,
                "shell".to_owned(),
                json!({ "command": cmd }),
                output,
                exit_code != 0,
            );
        }
        "TokenCount" | "token_count" => {
            let info = payload.get("info").unwrap_or(payload);
            let stats = info.get("last_token_usage").unwrap_or(info);
            pending_usage.input_tokens = pending_usage
                .input_tokens
                .saturating_add(stats.get("input_tokens").and_then(as_u64).unwrap_or(0));
            pending_usage.output_tokens = pending_usage
                .output_tokens
                .saturating_add(stats.get("output_tokens").and_then(as_u64).unwrap_or(0));
            pending_usage.cached_input_tokens = pending_usage.cached_input_tokens.saturating_add(
                stats
                    .get("cached_input_tokens")
                    .and_then(as_u64)
                    .unwrap_or(0),
            );
        }
        _ => {}
    }
}

fn ingest_agy_jsonl(raw: &str, builder: &mut TraceBuilder) -> Result<(), OtelError> {
    let records = parse_records(raw)?;
    let mut history: Vec<InferenceMessage> = Vec::new();
    let mut system_prompt: Option<String> = None;

    for rec in &records {
        builder.span_count = builder.span_count.saturating_add(1);
        builder.note_trace_id(
            rec.get("sessionId")
                .or_else(|| rec.get("conversation_id"))
                .and_then(Value::as_str),
        );
        let role = parse_role(rec.get("role").and_then(Value::as_str).unwrap_or("user"));
        let model = rec
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("gemini")
            .to_owned();
        let parts = parse_agy_parts(rec.get("parts"));

        match role {
            InferenceRole::System => {
                let texts: Vec<&str> = parts
                    .iter()
                    .filter_map(|p| match p {
                        InferenceContentPart::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                if !texts.is_empty() {
                    system_prompt = Some(texts.join("\n"));
                }
            }
            InferenceRole::Assistant => {
                let usage = parse_agy_usage(rec.get("usageMetadata"));
                let msg = InferenceMessage {
                    role: InferenceRole::Assistant,
                    content: parts.clone(),
                };
                emit_simple_model_turn(
                    &model,
                    system_prompt.as_deref(),
                    &mut history,
                    msg,
                    usage,
                    builder,
                );
                for part in parts {
                    if let InferenceContentPart::ToolCall {
                        id,
                        name,
                        arguments,
                    } = part
                    {
                        builder.open_tool_call(Some(&id), name, arguments);
                    }
                }
            }
            InferenceRole::User | InferenceRole::Tool => {
                for part in &parts {
                    if let InferenceContentPart::ToolResult {
                        tool_call_id,
                        name,
                        content,
                        is_error,
                    } = part
                    {
                        let cid = (!tool_call_id.is_empty()).then_some(tool_call_id.as_str());
                        builder.close_tool_call(
                            cid,
                            Some(name.as_str()),
                            Value::String(content.clone()),
                            *is_error,
                        );
                    }
                }
                if !parts.is_empty() {
                    history.push(InferenceMessage {
                        role,
                        content: parts,
                    });
                }
            }
        }
    }
    Ok(())
}

fn parse_agy_parts(raw: Option<&Value>) -> Vec<InferenceContentPart> {
    let mut parts = Vec::new();
    let Some(raw_parts) = raw.and_then(Value::as_array) else {
        return parts;
    };
    for (idx, part) in raw_parts.iter().enumerate() {
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            parts.push(InferenceContentPart::Text {
                text: text.to_owned(),
            });
        } else if let Some(fc) = part.get("functionCall") {
            let name = fc
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let id = fc
                .get("id")
                .and_then(Value::as_str)
                .map_or_else(|| format!("agy-fc-{idx}"), str::to_owned);
            let arguments = fc.get("args").cloned().unwrap_or_else(|| json!({}));
            parts.push(InferenceContentPart::ToolCall {
                id,
                name,
                arguments,
            });
        } else if let Some(fr) = part.get("functionResponse") {
            let name = fr
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let tool_call_id = fr
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let response_val = fr.get("response").cloned().unwrap_or(Value::Null);
            parts.push(InferenceContentPart::ToolResult {
                tool_call_id,
                name,
                content: value_to_string(&response_val),
                is_error: false,
            });
        }
    }
    parts
}

fn parse_agy_usage(usage_meta: Option<&Value>) -> InferenceUsage {
    InferenceUsage {
        input_tokens: usage_meta
            .and_then(|u| u.get("promptTokenCount"))
            .and_then(as_u64)
            .unwrap_or(0),
        output_tokens: usage_meta
            .and_then(|u| u.get("candidatesTokenCount"))
            .and_then(as_u64)
            .unwrap_or(0),
        cached_input_tokens: usage_meta
            .and_then(|u| u.get("cachedContentTokenCount"))
            .and_then(as_u64)
            .unwrap_or(0),
    }
}

fn emit_simple_model_turn(
    model: &str,
    system_prompt: Option<&str>,
    history: &mut Vec<InferenceMessage>,
    reply_msg: InferenceMessage,
    usage: InferenceUsage,
    builder: &mut TraceBuilder,
) {
    let has_tool_call = reply_msg
        .content
        .iter()
        .any(|p| matches!(p, InferenceContentPart::ToolCall { .. }));
    let req = InferenceRequest {
        model: model.to_owned(),
        system: system_prompt.map(str::to_owned),
        messages: history.clone(),
        tools: Vec::new(),
        temperature: None,
        top_p: None,
        top_k: None,
        max_tokens: None,
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };
    builder.push_model_pair(
        None,
        req,
        ModelOutcome::Ok {
            response: InferenceResponse {
                model: model.to_owned(),
                message: reply_msg.clone(),
                stop_reason: if has_tool_call {
                    StopReason::ToolUse
                } else {
                    StopReason::EndTurn
                },
                usage,
                latency_ms: 0,
                cost_micros: 0,
            },
        },
    );
    history.push(reply_msg);
}

fn parse_flexible_messages(val: &Value) -> Vec<InferenceMessage> {
    let resolved = parse_maybe_json_value(val);
    match resolved {
        Value::String(s) => vec![InferenceMessage {
            role: InferenceRole::User,
            content: vec![InferenceContentPart::Text { text: s }],
        }],
        Value::Array(items) => items.iter().filter_map(parse_one_genai_message).collect(),
        Value::Object(_) => parse_one_genai_message(&resolved).into_iter().collect(),
        _ => Vec::new(),
    }
}

fn parse_generic_content(content: &Value, out: &mut Vec<InferenceContentPart>) {
    match content {
        Value::String(s) => out.push(InferenceContentPart::Text { text: s.clone() }),
        Value::Array(blocks) => {
            for block in blocks {
                let kind = block.get("type").and_then(Value::as_str).unwrap_or("text");
                match kind {
                    "text" | "input_text" | "output_text" => {
                        if let Some(text) = block.get("text").and_then(Value::as_str) {
                            out.push(InferenceContentPart::Text {
                                text: text.to_owned(),
                            });
                        }
                    }
                    "tool_use" | "tool_call" => {
                        let id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("tc")
                            .to_owned();
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("tool")
                            .to_owned();
                        let arguments = block
                            .get("input")
                            .or_else(|| block.get("arguments"))
                            .map_or_else(|| json!({}), parse_maybe_json_value);
                        out.push(InferenceContentPart::ToolCall {
                            id,
                            name,
                            arguments,
                        });
                    }
                    "tool_result" | "tool_call_response" => {
                        let tool_call_id = block
                            .get("tool_use_id")
                            .or_else(|| block.get("tool_call_id"))
                            .or_else(|| block.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("tc")
                            .to_owned();
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("tool")
                            .to_owned();
                        let text = block
                            .get("content")
                            .or_else(|| block.get("output"))
                            .map(value_to_string)
                            .unwrap_or_default();
                        let is_error = block
                            .get("is_error")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        out.push(InferenceContentPart::ToolResult {
                            tool_call_id,
                            name,
                            content: text,
                            is_error,
                        });
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn parse_role(raw: &str) -> InferenceRole {
    match raw.to_ascii_lowercase().as_str() {
        "system" | "developer" => InferenceRole::System,
        "assistant" | "model" => InferenceRole::Assistant,
        "tool" => InferenceRole::Tool,
        _ => InferenceRole::User,
    }
}

fn parse_maybe_json_value(val: &Value) -> Value {
    if let Value::String(s) = val {
        let trimmed = s.trim();
        if (trimmed.starts_with('{') || trimmed.starts_with('['))
            && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
        {
            return parsed;
        }
    }
    val.clone()
}

fn value_to_string(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| {
                item.get("text")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| item.as_str().map(str::to_owned))
            })
            .collect::<Vec<String>>()
            .join("\n"),
        other => other.to_string(),
    }
}

fn span_is_error(span: &Value) -> bool {
    match span.pointer("/status/code") {
        Some(Value::Number(n)) => n.as_u64() == Some(2),
        Some(Value::String(s)) => s == "STATUS_CODE_ERROR" || s.eq_ignore_ascii_case("error"),
        _ => false,
    }
}

fn span_duration_ms(span: &Value) -> u64 {
    let start = parse_u64_field(span.get("startTimeUnixNano")).unwrap_or(0);
    let end = parse_u64_field(span.get("endTimeUnixNano")).unwrap_or(0);
    end.saturating_sub(start) / 1_000_000
}

fn parse_u64_field(val: Option<&Value>) -> Option<u64> {
    let val = val?;
    if let Some(n) = val.as_u64() {
        return Some(n);
    }
    val.as_str()?.parse::<u64>().ok()
}

fn as_u64(val: &Value) -> Option<u64> {
    if let Some(n) = val.as_u64() {
        return Some(n);
    }
    if let Some(s) = val.as_str() {
        return s.parse::<u64>().ok();
    }
    None
}

fn as_u32(val: &Value) -> Option<u32> {
    u32::try_from(as_u64(val)?).ok()
}

fn as_f64(val: &Value) -> Option<f64> {
    if let Some(n) = val.as_f64() {
        return n.is_finite().then_some(n);
    }
    if let Some(s) = val.as_str() {
        return s.parse::<f64>().ok().filter(|v| v.is_finite());
    }
    None
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "seconds is checked finite and positive before rounding to u64"
)]
fn seconds_to_ms(seconds: f64) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 0;
    }
    (seconds * 1_000.0).round() as u64
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "usd is checked finite and positive before rounding to u64"
)]
fn usd_to_micros(usd: f64) -> u64 {
    if !usd.is_finite() || usd <= 0.0 {
        return 0;
    }
    (usd * 1_000_000.0).round() as u64
}

fn sanitize_run_id(candidate: Option<&str>, fallback_seed: &[u8]) -> Result<RunId, OtelError> {
    if let Some(raw) = candidate {
        let mut cleaned = String::with_capacity(raw.len().min(96));
        for ch in raw.chars() {
            if cleaned.len() >= 96 {
                break;
            }
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | ':') {
                cleaned.push(ch);
            } else {
                cleaned.push('-');
            }
        }
        let trimmed = cleaned.trim_matches('.');
        if !trimmed.is_empty()
            && !trimmed.contains("..")
            && let Ok(id) = RunId::new(trimmed)
        {
            return Ok(id);
        }
    }
    let digest = sha256_bytes(fallback_seed);
    let prefix = digest.as_str().get(..16).unwrap_or("0000000000000000");
    Ok(RunId::new(format!("trace-{prefix}"))?)
}
