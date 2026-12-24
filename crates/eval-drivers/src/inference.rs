//! Pure-Rust Gate 3 Corbits Core `inference` port adapters.
//!
//! Supports the `OpenAI` Responses API (`/v1/responses`), Google Gen AI
//! (`generateContent`), Anthropic Messages (`/v1/messages`), and
//! `OpenAI`-compatible Chat Completions (local Qwen4).

use std::fs::File;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eval_core::protocol::{
    InferenceContentPart, InferenceFailure, InferenceFailureKind, InferenceMessage,
    InferenceRequest, InferenceResponse, InferenceRole, InferenceUsage, StopReason,
};
use reqwest::header::AUTHORIZATION;
use reqwest::{Certificate, Client};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

/// Errors produced when configuring an inference client.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InferenceDriverError {
    #[error("provider endpoint URL must not be empty")]
    EmptyEndpoint,
    #[error("HTTP client initialization failed: {0}")]
    HttpClient(String),
    #[error("custom CA certificate failed: {0}")]
    CaCert(String),
    #[error("image load failed: {0}")]
    Image(String),
}

/// Supported Gate 3 provider wire protocols implementing Corbits Core `inference.complete`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    OpenAiResponses,
    GoogleGenAi,
    AnthropicMessages,
    OpenAiChatCompat,
}

/// Configuration for a Gate 3 [`InferenceClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    pub base_url: String,
    pub api_key: Option<String>,
    pub timeout: Duration,
    pub anthropic_version: String,
    pub ca_cert_path: Option<PathBuf>,
}

/// Pure-Rust Gate 3 HTTP adapter implementing `InferenceRequest -> Result<InferenceResponse, InferenceFailure>`.
#[derive(Debug, Clone)]
pub struct InferenceClient {
    client: Client,
    config: ProviderConfig,
}

/// Default Gate 3 inference HTTP timeout (60 seconds).
pub const DEFAULT_INFERENCE_TIMEOUT: Duration = Duration::from_secs(60);

/// Default Anthropic API version header.
pub const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";

/// Maximum custom CA PEM bundle size accepted when configuring TLS (1 MiB).
pub const MAX_CA_CERT_BYTES: usize = 1024 * 1024;

/// Maximum image file size accepted for multimodal vision requests (10 MiB).
pub const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;

/// Maximum HTTP response body size accepted from an inference provider (16 MiB).
pub const MAX_INFERENCE_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

const BASE64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

impl ProviderConfig {
    /// Creates a provider configuration with sensible defaults.
    #[must_use]
    pub fn new(kind: ProviderKind, base_url: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            kind,
            base_url: base_url.into(),
            api_key,
            timeout: DEFAULT_INFERENCE_TIMEOUT,
            anthropic_version: DEFAULT_ANTHROPIC_VERSION.to_owned(),
            ca_cert_path: None,
        }
    }
}

impl InferenceClient {
    /// Constructs a new [`InferenceClient`] for the selected wire protocol.
    ///
    /// # Errors
    /// Returns [`InferenceDriverError`] if `base_url` is empty, a configured CA bundle
    /// cannot be loaded, or the HTTP client cannot build.
    pub fn new(config: ProviderConfig) -> Result<Self, InferenceDriverError> {
        if config.base_url.trim().is_empty() {
            return Err(InferenceDriverError::EmptyEndpoint);
        }
        let mut builder = Client::builder().timeout(config.timeout);
        if let Some(ca_path) = resolve_ca_cert_path(&config) {
            for cert in load_ca_certificates(&ca_path)? {
                builder = builder.add_root_certificate(cert);
            }
        }
        let client = builder
            .build()
            .map_err(|err| InferenceDriverError::HttpClient(err.to_string()))?;
        Ok(Self { client, config })
    }

    /// Executes one unary `inference.complete` call, mapping wire responses and HTTP errors
    /// into Corbits Core [`InferenceResponse`] or fail-closed [`InferenceFailure`].
    ///
    /// # Errors
    /// Returns [`InferenceFailure`] on rate limit, timeout, auth failure, provider error, or
    /// malformed payload.
    pub async fn complete(
        &self,
        request: &InferenceRequest,
    ) -> Result<InferenceResponse, InferenceFailure> {
        let start = Instant::now();
        let url = resolve_provider_url(&self.config, &request.model);
        let payload = build_provider_payload(self.config.kind, request);

        let mut builder = self
            .client
            .post(&url)
            .timeout(self.config.timeout)
            .json(&payload);
        builder = apply_provider_auth(builder, &self.config);

        let resp = builder.send().await.map_err(|err| {
            let kind = if err.is_timeout() {
                InferenceFailureKind::Timeout
            } else {
                InferenceFailureKind::NetworkError
            };
            InferenceFailure {
                kind,
                message: err.to_string(),
                retryable: true,
                status_code: None,
            }
        })?;

        let status_code = resp.status().as_u16();
        let bytes = read_response_capped(resp, status_code, MAX_INFERENCE_RESPONSE_BYTES).await?;

        if !(200..300).contains(&status_code) {
            return Err(classify_http_failure(
                status_code,
                &String::from_utf8_lossy(&bytes),
            ));
        }

        let latency_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        parse_provider_response(self.config.kind, &request.model, &bytes, latency_ms)
    }
}

/// Resolves the target provider endpoint URL for a given [`ProviderConfig`] and model name.
#[must_use]
pub fn resolve_provider_url(config: &ProviderConfig, model: &str) -> String {
    let base = config.base_url.trim().trim_end_matches('/');
    match config.kind {
        ProviderKind::OpenAiResponses => {
            if base.ends_with("/v1/responses") {
                base.to_owned()
            } else if base.ends_with("/v1") {
                format!("{base}/responses")
            } else {
                format!("{base}/v1/responses")
            }
        }
        ProviderKind::GoogleGenAi => {
            if base.contains(":generateContent") {
                base.to_owned()
            } else {
                format!("{base}/v1beta/models/{model}:generateContent")
            }
        }
        ProviderKind::AnthropicMessages => {
            if base.ends_with("/v1/messages") {
                base.to_owned()
            } else {
                format!("{base}/v1/messages")
            }
        }
        ProviderKind::OpenAiChatCompat => {
            if base.ends_with("/v1/chat/completions") {
                base.to_owned()
            } else if base.ends_with("/v1") {
                format!("{base}/chat/completions")
            } else {
                format!("{base}/v1/chat/completions")
            }
        }
    }
}

/// Builds the exact provider wire JSON payload for a Corbits Core [`InferenceRequest`].
#[must_use]
pub fn build_provider_payload(kind: ProviderKind, req: &InferenceRequest) -> Value {
    match kind {
        ProviderKind::OpenAiResponses => build_openai_responses_payload(req),
        ProviderKind::GoogleGenAi => build_google_genai_payload(req),
        ProviderKind::AnthropicMessages => build_anthropic_messages_payload(req),
        ProviderKind::OpenAiChatCompat => build_openai_chat_payload(req),
    }
}

/// Parses a provider HTTP 2xx JSON response into a canonical Corbits Core [`InferenceResponse`].
///
/// # Errors
/// Returns [`InferenceFailure`] if the JSON response cannot be decoded.
pub fn parse_provider_response(
    kind: ProviderKind,
    requested_model: &str,
    body: &[u8],
    latency_ms: u64,
) -> Result<InferenceResponse, InferenceFailure> {
    let raw: Value = serde_json::from_slice(body).map_err(|err| InferenceFailure {
        kind: InferenceFailureKind::ProviderError,
        message: format!("invalid provider JSON: {err}"),
        retryable: false,
        status_code: Some(200),
    })?;

    match kind {
        ProviderKind::OpenAiResponses => {
            Ok(parse_openai_responses(&raw, requested_model, latency_ms))
        }
        ProviderKind::GoogleGenAi => parse_google_genai(&raw, requested_model, latency_ms),
        ProviderKind::AnthropicMessages => {
            Ok(parse_anthropic_messages(&raw, requested_model, latency_ms))
        }
        ProviderKind::OpenAiChatCompat => parse_openai_chat(&raw, requested_model, latency_ms),
    }
}

/// Maps HTTP non-2xx status codes into fail-closed [`InferenceFailure`].
#[must_use]
pub fn classify_http_failure(status_code: u16, body: &str) -> InferenceFailure {
    let snippet: String = body.chars().take(400).collect();
    let (kind, retryable) = match status_code {
        429 => (InferenceFailureKind::RateLimited, true),
        408 | 504 => (InferenceFailureKind::Timeout, true),
        401 | 403 => (InferenceFailureKind::AuthFailed, false),
        400 | 422 => {
            if body.to_ascii_lowercase().contains("context") {
                (InferenceFailureKind::ContextLengthExceeded, false)
            } else {
                (InferenceFailureKind::InvalidRequest, false)
            }
        }
        500..=599 => (InferenceFailureKind::ProviderError, true),
        _ => (InferenceFailureKind::ProviderError, false),
    };
    InferenceFailure {
        kind,
        message: format!("HTTP {status_code}: {snippet}"),
        retryable,
        status_code: Some(status_code),
    }
}

async fn read_response_capped(
    mut resp: reqwest::Response,
    status_code: u16,
    max_bytes: usize,
) -> Result<Vec<u8>, InferenceFailure> {
    if let Some(len) = resp.content_length()
        && len > u64::try_from(max_bytes).unwrap_or(u64::MAX)
    {
        return Err(InferenceFailure {
            kind: InferenceFailureKind::ProviderError,
            message: format!("inference response content-length {len} exceeds {max_bytes} bytes"),
            retryable: false,
            status_code: Some(status_code),
        });
    }
    let mut out = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|err| InferenceFailure {
        kind: InferenceFailureKind::NetworkError,
        message: format!("failed reading response body: {err}"),
        retryable: true,
        status_code: Some(status_code),
    })? {
        if out.len().saturating_add(chunk.len()) > max_bytes {
            return Err(InferenceFailure {
                kind: InferenceFailureKind::ProviderError,
                message: format!("inference response body exceeded {max_bytes} byte limit"),
                retryable: false,
                status_code: Some(status_code),
            });
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// Loads a PNG, JPEG, or WebP image from disk (bounded to [`MAX_IMAGE_BYTES`]) and
/// encodes it as a `data:image/<mime>;base64,...` data URL.
///
/// # Errors
/// Returns [`InferenceDriverError::Image`] if the file cannot be read, is empty,
/// exceeds [`MAX_IMAGE_BYTES`], or has an unsupported image format.
pub fn load_image_data_url(path: &Path) -> Result<String, InferenceDriverError> {
    let file = File::open(path).map_err(|err| {
        InferenceDriverError::Image(format!("cannot open {}: {err}", path.display()))
    })?;
    let meta = file.metadata().map_err(|err| {
        InferenceDriverError::Image(format!("cannot stat {}: {err}", path.display()))
    })?;
    if !meta.is_file() {
        return Err(InferenceDriverError::Image(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    let limit = u64::try_from(MAX_IMAGE_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut buf = Vec::new();
    file.take(limit).read_to_end(&mut buf).map_err(|err| {
        InferenceDriverError::Image(format!("cannot read {}: {err}", path.display()))
    })?;
    if buf.is_empty() {
        return Err(InferenceDriverError::Image(format!(
            "{} is empty",
            path.display()
        )));
    }
    if buf.len() > MAX_IMAGE_BYTES {
        return Err(InferenceDriverError::Image(format!(
            "{} exceeds {MAX_IMAGE_BYTES} byte limit",
            path.display()
        )));
    }
    let mime = detect_image_mime(&buf).ok_or_else(|| {
        InferenceDriverError::Image(format!(
            "unsupported image format for {} (expected PNG, JPEG, or WebP)",
            path.display()
        ))
    })?;
    let encoded = encode_base64(&buf);
    Ok(format!("data:{mime};base64,{encoded}"))
}

fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.len() >= 12 && bytes.get(0..4) == Some(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        return Some("image/webp");
    }
    None
}

fn parse_data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta.strip_suffix(";base64")?;
    if mime.is_empty() || data.is_empty() {
        return None;
    }
    Some((mime, data))
}

fn anthropic_image_block(img: &str) -> Value {
    if let Some((mime, data)) = parse_data_url(img) {
        return json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": mime,
                "data": data,
            }
        });
    }
    json!({
        "type": "image",
        "source": {
            "type": "url",
            "url": img,
        }
    })
}

fn google_image_part(img: &str) -> Value {
    if let Some((mime, data)) = parse_data_url(img) {
        return json!({
            "inlineData": {
                "mimeType": mime,
                "data": data,
            }
        });
    }
    json!({
        "fileData": {
            "fileUri": img,
        }
    })
}

fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3).saturating_mul(4));
    for chunk in input.chunks(3) {
        match *chunk {
            [b0, b1, b2] => {
                push_b64(&mut out, usize::from(b0 >> 2));
                push_b64(&mut out, usize::from(((b0 & 0x03) << 4) | (b1 >> 4)));
                push_b64(&mut out, usize::from(((b1 & 0x0F) << 2) | (b2 >> 6)));
                push_b64(&mut out, usize::from(b2 & 0x3F));
            }
            [b0, b1] => {
                push_b64(&mut out, usize::from(b0 >> 2));
                push_b64(&mut out, usize::from(((b0 & 0x03) << 4) | (b1 >> 4)));
                push_b64(&mut out, usize::from((b1 & 0x0F) << 2));
                out.push('=');
            }
            [b0] => {
                push_b64(&mut out, usize::from(b0 >> 2));
                push_b64(&mut out, usize::from((b0 & 0x03) << 4));
                out.push('=');
                out.push('=');
            }
            _ => {}
        }
    }
    out
}

fn push_b64(out: &mut String, idx: usize) {
    if let Some(&byte) = BASE64_TABLE.get(idx) {
        out.push(char::from(byte));
    }
}

/// Formats an `Authorization` header value, preserving `Basic ...` verbatim and
/// prefixing `Bearer ` for standard API keys.
#[must_use]
pub fn format_authorization_header(api_key: &str) -> String {
    let trimmed = api_key.trim();
    if trimmed.starts_with("Basic ") {
        return trimmed.to_owned();
    }
    format!("Bearer {trimmed}")
}

fn resolve_ca_cert_path(config: &ProviderConfig) -> Option<PathBuf> {
    if let Some(path) = &config.ca_cert_path
        && !path.as_os_str().is_empty()
    {
        return Some(path.clone());
    }
    for key in ["CEVAL_CA_CERT", "SSL_CERT_FILE"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

fn load_ca_certificates(path: &Path) -> Result<Vec<Certificate>, InferenceDriverError> {
    let file = File::open(path).map_err(|err| {
        InferenceDriverError::CaCert(format!("cannot open {}: {err}", path.display()))
    })?;
    let limit = u64::try_from(MAX_CA_CERT_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut buf = Vec::new();
    file.take(limit).read_to_end(&mut buf).map_err(|err| {
        InferenceDriverError::CaCert(format!("cannot read {}: {err}", path.display()))
    })?;
    if buf.len() > MAX_CA_CERT_BYTES {
        return Err(InferenceDriverError::CaCert(format!(
            "{} exceeds {MAX_CA_CERT_BYTES} byte limit",
            path.display()
        )));
    }
    let certs = Certificate::from_pem_bundle(&buf).map_err(|err| {
        InferenceDriverError::CaCert(format!("invalid PEM bundle {}: {err}", path.display()))
    })?;
    if certs.is_empty() {
        return Err(InferenceDriverError::CaCert(format!(
            "no PEM certificates found in {}",
            path.display()
        )));
    }
    Ok(certs)
}

fn apply_provider_auth(
    mut builder: reqwest::RequestBuilder,
    config: &ProviderConfig,
) -> reqwest::RequestBuilder {
    if config.kind == ProviderKind::AnthropicMessages {
        builder = builder.header("anthropic-version", &config.anthropic_version);
    }
    let Some(key) = config.api_key.as_deref() else {
        return builder;
    };
    match config.kind {
        ProviderKind::OpenAiResponses | ProviderKind::OpenAiChatCompat => {
            builder.header(AUTHORIZATION, format_authorization_header(key))
        }
        ProviderKind::GoogleGenAi => builder.header("x-goog-api-key", key),
        ProviderKind::AnthropicMessages => builder.header("x-api-key", key),
    }
}

fn last_user_image_target(req: &InferenceRequest) -> Option<usize> {
    if req.images.is_empty() {
        return None;
    }
    req.messages
        .iter()
        .rposition(|m| m.role == InferenceRole::User)
}

fn openai_responses_user_content(text: &str, images: &[String]) -> Value {
    let mut parts = vec![json!({
        "type": "input_text",
        "text": text,
    })];
    for img in images {
        parts.push(json!({
            "type": "input_image",
            "image_url": img,
        }));
    }
    Value::Array(parts)
}

fn openai_chat_user_content(text: &str, images: &[String]) -> Value {
    let mut parts = vec![json!({
        "type": "text",
        "text": text,
    })];
    for img in images {
        parts.push(json!({
            "type": "image_url",
            "image_url": { "url": img },
        }));
    }
    Value::Array(parts)
}

fn build_openai_responses_payload(req: &InferenceRequest) -> Value {
    let last_user_idx = last_user_image_target(req);
    let mut images_attached = false;
    let mut input: Vec<Value> = Vec::new();
    for (idx, msg) in req.messages.iter().enumerate() {
        let mut texts: Vec<&str> = Vec::new();
        let mut tool_items: Vec<Value> = Vec::new();
        for part in &msg.content {
            match part {
                InferenceContentPart::Text { text } => texts.push(text.as_str()),
                InferenceContentPart::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    let args_str =
                        serde_json::to_string(arguments).unwrap_or_else(|_| "{}".to_owned());
                    tool_items.push(json!({
                        "type": "function_call",
                        "call_id": id,
                        "name": name,
                        "arguments": args_str,
                    }));
                }
                InferenceContentPart::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } => {
                    tool_items.push(json!({
                        "type": "function_call_output",
                        "call_id": tool_call_id,
                        "output": content,
                    }));
                }
            }
        }
        if !texts.is_empty() || tool_items.is_empty() {
            let role = match msg.role {
                InferenceRole::Tool => "user",
                other => role_str(other),
            };
            let content = if last_user_idx == Some(idx) {
                images_attached = true;
                openai_responses_user_content(&texts.join("\n"), &req.images)
            } else {
                Value::String(texts.join("\n"))
            };
            input.push(json!({ "role": role, "content": content }));
        }
        input.extend(tool_items);
    }
    if !req.images.is_empty() && !images_attached {
        let parts: Vec<Value> = req
            .images
            .iter()
            .map(|img| json!({ "type": "input_image", "image_url": img }))
            .collect();
        input.push(json!({ "role": "user", "content": parts }));
    }

    let mut map = serde_json::Map::new();
    map.insert("model".to_owned(), json!(req.model));
    map.insert("input".to_owned(), Value::Array(input));
    if let Some(sys) = &req.system {
        map.insert("instructions".to_owned(), json!(sys));
    }
    if let Some(temp) = req.temperature {
        map.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(top_p) = req.top_p {
        map.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(max_tok) = req.max_tokens {
        map.insert("max_output_tokens".to_owned(), json!(max_tok));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                })
            })
            .collect();
        map.insert("tools".to_owned(), Value::Array(tools));
    }
    Value::Object(map)
}

fn build_google_genai_payload(req: &InferenceRequest) -> Value {
    let last_user_idx = last_user_image_target(req);
    let mut images_attached = false;
    let mut contents: Vec<Value> = req
        .messages
        .iter()
        .enumerate()
        .map(|(idx, msg)| {
            let role = match msg.role {
                InferenceRole::Assistant => "model",
                InferenceRole::System | InferenceRole::User | InferenceRole::Tool => "user",
            };
            let mut parts: Vec<Value> = msg
                .content
                .iter()
                .map(|part| match part {
                    InferenceContentPart::Text { text } => json!({ "text": text }),
                    InferenceContentPart::ToolCall {
                        name, arguments, ..
                    } => json!({ "functionCall": { "name": name, "args": arguments } }),
                    InferenceContentPart::ToolResult { name, content, .. } => {
                        json!({ "functionResponse": { "name": name, "response": { "content": content } } })
                    }
                })
                .collect();
            if last_user_idx == Some(idx) {
                images_attached = true;
                for img in &req.images {
                    parts.push(google_image_part(img));
                }
            }
            json!({ "role": role, "parts": parts })
        })
        .collect();
    if !req.images.is_empty() && !images_attached {
        let parts: Vec<Value> = req
            .images
            .iter()
            .map(|img| google_image_part(img))
            .collect();
        contents.push(json!({ "role": "user", "parts": parts }));
    }

    let mut map = serde_json::Map::new();
    map.insert("contents".to_owned(), Value::Array(contents));
    if let Some(sys) = &req.system {
        map.insert(
            "systemInstruction".to_owned(),
            json!({ "parts": [{ "text": sys }] }),
        );
    }
    let mut gen_cfg = serde_json::Map::new();
    if let Some(temp) = req.temperature {
        gen_cfg.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(top_p) = req.top_p {
        gen_cfg.insert("topP".to_owned(), json!(top_p));
    }
    if let Some(top_k) = req.top_k {
        gen_cfg.insert("topK".to_owned(), json!(top_k));
    }
    if let Some(max_tok) = req.max_tokens {
        gen_cfg.insert("maxOutputTokens".to_owned(), json!(max_tok));
    }
    if !gen_cfg.is_empty() {
        map.insert("generationConfig".to_owned(), Value::Object(gen_cfg));
    }
    if !req.tools.is_empty() {
        let decls: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                })
            })
            .collect();
        map.insert(
            "tools".to_owned(),
            json!([{ "functionDeclarations": decls }]),
        );
    }
    Value::Object(map)
}

fn build_anthropic_messages_payload(req: &InferenceRequest) -> Value {
    let last_user_idx = last_user_image_target(req);
    let mut images_attached = false;
    let mut messages: Vec<Value> = req
        .messages
        .iter()
        .enumerate()
        .map(|(idx, msg)| {
            let role = match msg.role {
                InferenceRole::Assistant => "assistant",
                InferenceRole::System | InferenceRole::User | InferenceRole::Tool => "user",
            };
            let mut blocks: Vec<Value> = msg
                .content
                .iter()
                .map(|part| match part {
                    InferenceContentPart::Text { text } => {
                        json!({ "type": "text", "text": text })
                    }
                    InferenceContentPart::ToolCall {
                        id,
                        name,
                        arguments,
                    } => json!({ "type": "tool_use", "id": id, "name": name, "input": arguments }),
                    InferenceContentPart::ToolResult {
                        tool_call_id,
                        content,
                        is_error,
                        ..
                    } => json!({
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": content,
                        "is_error": is_error,
                    }),
                })
                .collect();
            if last_user_idx == Some(idx) {
                images_attached = true;
                for img in &req.images {
                    blocks.push(anthropic_image_block(img));
                }
            }
            json!({ "role": role, "content": blocks })
        })
        .collect();
    if !req.images.is_empty() && !images_attached {
        let blocks: Vec<Value> = req
            .images
            .iter()
            .map(|img| anthropic_image_block(img))
            .collect();
        messages.push(json!({ "role": "user", "content": blocks }));
    }

    let mut map = serde_json::Map::new();
    map.insert("model".to_owned(), json!(req.model));
    map.insert(
        "max_tokens".to_owned(),
        json!(req.max_tokens.unwrap_or(1024)),
    );
    map.insert("messages".to_owned(), Value::Array(messages));
    if let Some(sys) = &req.system {
        map.insert("system".to_owned(), json!(sys));
    }
    if let Some(temp) = req.temperature {
        map.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(top_p) = req.top_p {
        map.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(top_k) = req.top_k {
        map.insert("top_k".to_owned(), json!(top_k));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                })
            })
            .collect();
        map.insert("tools".to_owned(), Value::Array(tools));
    }
    Value::Object(map)
}

fn build_openai_chat_payload(req: &InferenceRequest) -> Value {
    let last_user_idx = last_user_image_target(req);
    let mut images_attached = false;
    let mut messages = Vec::new();
    if let Some(sys) = &req.system {
        messages.push(json!({ "role": "system", "content": sys }));
    }
    for (idx, msg) in req.messages.iter().enumerate() {
        let mut texts: Vec<&str> = Vec::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut tool_results: Vec<(&str, &str, &str)> = Vec::new();

        for part in &msg.content {
            match part {
                InferenceContentPart::Text { text } => texts.push(text.as_str()),
                InferenceContentPart::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    let args_str =
                        serde_json::to_string(arguments).unwrap_or_else(|_| "{}".to_owned());
                    tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": { "name": name, "arguments": args_str }
                    }));
                }
                InferenceContentPart::ToolResult {
                    tool_call_id,
                    name,
                    content,
                    ..
                } => {
                    tool_results.push((tool_call_id.as_str(), name.as_str(), content.as_str()));
                }
            }
        }

        if !tool_calls.is_empty() {
            let content_val = if texts.is_empty() {
                Value::Null
            } else {
                Value::String(texts.join("\n"))
            };
            messages.push(json!({
                "role": "assistant",
                "content": content_val,
                "tool_calls": tool_calls,
            }));
        } else if !texts.is_empty() || tool_results.is_empty() {
            let content = if last_user_idx == Some(idx) {
                images_attached = true;
                openai_chat_user_content(&texts.join("\n"), &req.images)
            } else {
                Value::String(texts.join("\n"))
            };
            messages.push(json!({ "role": role_str(msg.role), "content": content }));
        }

        for (tool_call_id, name, content) in tool_results {
            messages.push(json!({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": content,
            }));
        }
    }
    if !req.images.is_empty() && !images_attached {
        let parts: Vec<Value> = req
            .images
            .iter()
            .map(|img| json!({ "type": "image_url", "image_url": { "url": img } }))
            .collect();
        messages.push(json!({ "role": "user", "content": parts }));
    }
    finalize_openai_chat_payload(req, messages)
}

fn finalize_openai_chat_payload(req: &InferenceRequest, messages: Vec<Value>) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("model".to_owned(), json!(req.model));
    map.insert("messages".to_owned(), Value::Array(messages));
    if let Some(temp) = req.temperature {
        map.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(top_p) = req.top_p {
        map.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(top_k) = req.top_k {
        map.insert("top_k".to_owned(), json!(top_k));
    }
    if let Some(max_tok) = req.max_tokens {
        map.insert("max_tokens".to_owned(), json!(max_tok));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect();
        map.insert("tools".to_owned(), Value::Array(tools));
    }
    Value::Object(map)
}

fn parse_openai_responses(
    raw: &Value,
    requested_model: &str,
    latency_ms: u64,
) -> InferenceResponse {
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(requested_model)
        .to_owned();
    let mut parts = Vec::new();
    let mut saw_tool = false;

    if let Some(output) = raw.get("output").and_then(Value::as_array) {
        for item in output {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            if item_type == "function_call" {
                saw_tool = true;
                let id = item
                    .get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("call_0")
                    .to_owned();
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_owned();
                let args_val = match item.get("arguments") {
                    Some(Value::String(s)) => {
                        serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
                    }
                    Some(other) => other.clone(),
                    None => json!({}),
                };
                parts.push(InferenceContentPart::ToolCall {
                    id,
                    name,
                    arguments: args_val,
                });
            } else if let Some(content) = item.get("content").and_then(Value::as_array) {
                for block in content {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        parts.push(InferenceContentPart::Text {
                            text: text.to_owned(),
                        });
                    }
                }
            }
        }
    }
    if parts.is_empty()
        && let Some(text) = raw.get("output_text").and_then(Value::as_str)
    {
        parts.push(InferenceContentPart::Text {
            text: text.to_owned(),
        });
    }

    let usage = InferenceUsage {
        input_tokens: raw
            .pointer("/usage/input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: raw
            .pointer("/usage/output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cached_input_tokens: raw
            .pointer("/usage/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    };

    InferenceResponse {
        model,
        message: InferenceMessage {
            role: InferenceRole::Assistant,
            content: parts,
        },
        stop_reason: if saw_tool {
            StopReason::ToolUse
        } else {
            StopReason::EndTurn
        },
        usage,
        latency_ms,
        cost_micros: 0,
    }
}

fn parse_google_genai(
    raw: &Value,
    requested_model: &str,
    latency_ms: u64,
) -> Result<InferenceResponse, InferenceFailure> {
    let candidate = raw
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| InferenceFailure {
            kind: InferenceFailureKind::ProviderError,
            message: "Google Gen AI response missing candidates".to_owned(),
            retryable: false,
            status_code: Some(200),
        })?;

    let mut parts = Vec::new();
    let mut saw_tool = false;
    if let Some(wire_parts) = candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
    {
        for (idx, p) in wire_parts.iter().enumerate() {
            if let Some(text) = p.get("text").and_then(Value::as_str) {
                parts.push(InferenceContentPart::Text {
                    text: text.to_owned(),
                });
            } else if let Some(fc) = p.get("functionCall") {
                saw_tool = true;
                let name = fc
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_owned();
                let arguments = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                parts.push(InferenceContentPart::ToolCall {
                    id: format!("gfc-{idx}"),
                    name,
                    arguments,
                });
            }
        }
    }

    let finish = candidate
        .get("finishReason")
        .and_then(Value::as_str)
        .unwrap_or("STOP");
    let stop_reason = if saw_tool {
        StopReason::ToolUse
    } else if finish == "MAX_TOKENS" {
        StopReason::MaxTokens
    } else if finish == "SAFETY" {
        StopReason::ContentFilter
    } else {
        StopReason::EndTurn
    };

    let usage = InferenceUsage {
        input_tokens: raw
            .pointer("/usageMetadata/promptTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: raw
            .pointer("/usageMetadata/candidatesTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cached_input_tokens: raw
            .pointer("/usageMetadata/cachedContentTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    };

    Ok(InferenceResponse {
        model: requested_model.to_owned(),
        message: InferenceMessage {
            role: InferenceRole::Assistant,
            content: parts,
        },
        stop_reason,
        usage,
        latency_ms,
        cost_micros: 0,
    })
}

fn parse_anthropic_messages(
    raw: &Value,
    requested_model: &str,
    latency_ms: u64,
) -> InferenceResponse {
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(requested_model)
        .to_owned();
    let mut parts = Vec::new();
    if let Some(content) = raw.get("content").and_then(Value::as_array) {
        for block in content {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        parts.push(InferenceContentPart::Text {
                            text: text.to_owned(),
                        });
                    }
                }
                Some("tool_use") => {
                    parts.push(InferenceContentPart::ToolCall {
                        id: block
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("tu_0")
                            .to_owned(),
                        name: block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown")
                            .to_owned(),
                        arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
                    });
                }
                _ => {}
            }
        }
    }

    let stop_reason = match raw.get("stop_reason").and_then(Value::as_str) {
        Some("tool_use") => StopReason::ToolUse,
        Some("max_tokens") => StopReason::MaxTokens,
        Some("stop_sequence") => StopReason::StopSequence,
        _ => StopReason::EndTurn,
    };

    let usage = InferenceUsage {
        input_tokens: raw
            .pointer("/usage/input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: raw
            .pointer("/usage/output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cached_input_tokens: raw
            .pointer("/usage/cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    };

    InferenceResponse {
        model,
        message: InferenceMessage {
            role: InferenceRole::Assistant,
            content: parts,
        },
        stop_reason,
        usage,
        latency_ms,
        cost_micros: 0,
    }
}

fn parse_openai_chat(
    raw: &Value,
    requested_model: &str,
    latency_ms: u64,
) -> Result<InferenceResponse, InferenceFailure> {
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(requested_model)
        .to_owned();
    let choice = raw
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| InferenceFailure {
            kind: InferenceFailureKind::ProviderError,
            message: "OpenAI-compatible chat response missing choices".to_owned(),
            retryable: false,
            status_code: Some(200),
        })?;

    let mut parts = Vec::new();
    let mut saw_tool = false;
    if let Some(msg) = choice.get("message") {
        if let Some(text) = msg.get("content").and_then(Value::as_str)
            && !text.is_empty()
        {
            parts.push(InferenceContentPart::Text {
                text: text.to_owned(),
            });
        }
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                saw_tool = true;
                let id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("tc_0")
                    .to_owned();
                let name = call
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_owned();
                let args_raw = call
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                let arguments = serde_json::from_str(args_raw)
                    .unwrap_or_else(|_| Value::String(args_raw.to_owned()));
                parts.push(InferenceContentPart::ToolCall {
                    id,
                    name,
                    arguments,
                });
            }
        }
    }

    let stop_reason = match choice.get("finish_reason").and_then(Value::as_str) {
        Some("tool_calls") => StopReason::ToolUse,
        Some("length") => StopReason::MaxTokens,
        Some("content_filter") => StopReason::ContentFilter,
        _ if saw_tool => StopReason::ToolUse,
        _ => StopReason::EndTurn,
    };

    let usage = InferenceUsage {
        input_tokens: raw
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: raw
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cached_input_tokens: raw
            .pointer("/usage/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    };

    Ok(InferenceResponse {
        model,
        message: InferenceMessage {
            role: InferenceRole::Assistant,
            content: parts,
        },
        stop_reason,
        usage,
        latency_ms,
        cost_micros: 0,
    })
}

const fn role_str(role: InferenceRole) -> &'static str {
    match role {
        InferenceRole::System => "system",
        InferenceRole::User => "user",
        InferenceRole::Assistant => "assistant",
        InferenceRole::Tool => "tool",
    }
}
