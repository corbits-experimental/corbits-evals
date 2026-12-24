//! `ceval mcp`: native JSON-RPC 2.0 stdio MCP server exposing
//! `eval_list_runs`, `eval_score_run`, `eval_diff_runs`, `eval_fork_plan`,
//! and `eval_import_harbor` with bounded stdin reads, strict JSON-RPC error codes,
//! read-only `--store` confinement, and optional `--root` confinement for Harbor imports.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use clap::Args;
use eval_core::grade::TrialStatus;
use eval_core::keys::{RunId, StepSeq};
use eval_core::protocol::{LogStore as _, RunLog, RunPhase, replay};
use eval_core::waterfall::{ForkMode, ForkSpec, Override, diff_runs, load_and_prepare_prefix};
use eval_drivers::harbor::import_harbor_dir;
use eval_drivers::store::FsLogStore;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

/// CLI arguments for `ceval mcp`.
#[derive(Debug, Args)]
pub(crate) struct McpArgs {
    /// Read-only filesystem store root confining all run queries.
    #[arg(long, default_value = ".corbits-eval")]
    pub store: PathBuf,
    /// Optional workspace root confining `eval_import_harbor` task directories.
    #[arg(long)]
    pub root: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
enum RpcId {
    #[default]
    Omitted,
    Present(Value),
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[serde(default)]
    jsonrpc: String,
    #[serde(default, deserialize_with = "deserialize_rpc_id")]
    id: RpcId,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

#[derive(Debug)]
enum ToolCallFailure {
    InvalidParams(String),
    Execution(String),
}

#[derive(Debug)]
enum ReadLineOutcome {
    Eof,
    Line(String),
    ExceededMaxBytes,
}

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const JSONRPC_VERSION: &str = "2.0";
const MAX_MCP_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Runs the JSON-RPC 2.0 stdio MCP server until stdin reaches EOF.
///
/// # Errors
/// Returns an error on fatal stdio read/write failure.
pub(crate) fn run(args: &McpArgs) -> Result<(), String> {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    loop {
        match read_bounded_line(&mut reader, MAX_MCP_LINE_BYTES)
            .map_err(|e| format!("stdin read failed: {e}"))?
        {
            ReadLineOutcome::Eof => break,
            ReadLineOutcome::ExceededMaxBytes => {
                let resp = error_resp(
                    Value::Null,
                    -32600,
                    format!("request line exceeds {MAX_MCP_LINE_BYTES} byte limit"),
                );
                write_response(&mut out, &resp)?;
            }
            ReadLineOutcome::Line(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Some(resp) = handle_jsonrpc_line(trimmed, &args.store, args.root.as_deref())
                {
                    write_response(&mut out, &resp)?;
                }
            }
        }
    }
    Ok(())
}

fn deserialize_rpc_id<'de, D>(deserializer: D) -> Result<RpcId, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    Ok(RpcId::Present(val))
}

fn write_response<W: Write>(out: &mut W, resp: &JsonRpcResponse) -> Result<(), String> {
    let encoded = serde_json::to_string(resp).map_err(|e| e.to_string())?;
    writeln!(out, "{encoded}").map_err(|e| format!("stdout write failed: {e}"))?;
    out.flush()
        .map_err(|e| format!("stdout flush failed: {e}"))?;
    Ok(())
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<ReadLineOutcome> {
    let mut buf = Vec::new();
    let mut exceeded = false;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if exceeded {
                return Ok(ReadLineOutcome::ExceededMaxBytes);
            }
            if buf.is_empty() {
                return Ok(ReadLineOutcome::Eof);
            }
            return Ok(ReadLineOutcome::Line(
                String::from_utf8_lossy(&buf).into_owned(),
            ));
        }

        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take_len = newline_pos.map_or(available.len(), |pos| pos.saturating_add(1));

        if !exceeded {
            if buf.len().saturating_add(take_len) > max_bytes {
                exceeded = true;
                buf.clear();
            } else if let Some(slice) = available.get(..take_len) {
                buf.extend_from_slice(slice);
            }
        }
        reader.consume(take_len);

        if newline_pos.is_some() {
            if exceeded {
                return Ok(ReadLineOutcome::ExceededMaxBytes);
            }
            return Ok(ReadLineOutcome::Line(
                String::from_utf8_lossy(&buf).into_owned(),
            ));
        }
    }
}

fn handle_jsonrpc_line(
    line: &str,
    configured_store: &Path,
    harbor_root: Option<&Path>,
) -> Option<JsonRpcResponse> {
    let req: JsonRpcRequest = match serde_json::from_str(line) {
        Ok(parsed) => parsed,
        Err(err) => {
            return Some(error_resp(
                Value::Null,
                -32700,
                format!("parse error: {err}"),
            ));
        }
    };

    if req.jsonrpc != JSONRPC_VERSION {
        let id = match req.id {
            RpcId::Present(val) => val,
            RpcId::Omitted => Value::Null,
        };
        return Some(error_resp(
            id,
            -32600,
            format!("invalid jsonrpc version '{}'; expected '2.0'", req.jsonrpc),
        ));
    }

    // Notifications (omitted `id`) receive no response per JSON-RPC 2.0,
    // whereas `"id": null` IS a request and receives a response with `"id": null`.
    let RpcId::Present(id) = req.id else {
        return None;
    };

    let response = match req.method.as_str() {
        "initialize" => ok_resp(
            id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "ceval",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
        ),
        "ping" => ok_resp(id, json!({})),
        "tools/list" => ok_resp(id, json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tool_call(id, &req.params, configured_store, harbor_root),
        other => error_resp(id, -32601, format!("method not found: {other}")),
    };
    Some(response)
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "eval_list_runs",
            "description": "Lists all recorded evaluation runs in the configured read-only store.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "eval_score_run",
            "description": "Replays and scores a recorded run from the configured read-only store.",
            "inputSchema": {
                "type": "object",
                "required": ["run_id"],
                "properties": {
                    "run_id": { "type": "string" }
                }
            }
        },
        {
            "name": "eval_diff_runs",
            "description": "Computes the two-layer milestone and Myers suffix diff between base and fork runs.",
            "inputSchema": {
                "type": "object",
                "required": ["base_run", "fork_run"],
                "properties": {
                    "base_run": { "type": "string" },
                    "fork_run": { "type": "string" },
                    "fork_after_step": { "type": "integer", "minimum": 0 }
                }
            }
        },
        {
            "name": "eval_fork_plan",
            "description": "Validates and verifies deterministic step-k prefix replay for a planned waterfall fork.",
            "inputSchema": {
                "type": "object",
                "required": ["parent_run", "fork_after_step"],
                "properties": {
                    "parent_run": { "type": "string" },
                    "fork_after_step": { "type": "integer", "minimum": 0 },
                    "mode": { "type": "string", "enum": ["suffix", "projected"] },
                    "rename_tool": { "type": "string", "description": "Optional old=new tool rename" }
                }
            }
        },
        {
            "name": "eval_import_harbor",
            "description": "Imports a Harbor 1.x single-step task directory (task.toml + instruction.md + tests/test.sh) into a CaseSpec.",
            "inputSchema": {
                "type": "object",
                "required": ["task_dir"],
                "properties": {
                    "task_dir": { "type": "string" }
                }
            }
        }
    ])
}

fn handle_tool_call(
    id: Value,
    params: &Value,
    configured_store: &Path,
    harbor_root: Option<&Path>,
) -> JsonRpcResponse {
    if !params.is_object() {
        return error_resp(id, -32602, "params must be a JSON object".to_owned());
    }
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return error_resp(id, -32602, "missing or non-string tool 'name'".to_owned());
    };
    let args = match params.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(obj @ Value::Object(_)) => obj.clone(),
        Some(_) => {
            return error_resp(id, -32602, "'arguments' must be a JSON object".to_owned());
        }
    };

    let outcome = match name {
        "eval_list_runs" => tool_list_runs(&args, configured_store),
        "eval_score_run" => tool_score_run(&args, configured_store),
        "eval_diff_runs" => tool_diff_runs(&args, configured_store),
        "eval_fork_plan" => tool_fork_plan(&args, configured_store),
        "eval_import_harbor" => tool_import_harbor(&args, harbor_root),
        unknown => Err(ToolCallFailure::InvalidParams(format!(
            "unknown tool '{unknown}'"
        ))),
    };

    match outcome {
        Ok(payload) => {
            let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_owned());
            ok_resp(
                id,
                json!({
                    "content": [{ "type": "text", "text": text }],
                    "structuredContent": payload,
                    "isError": false
                }),
            )
        }
        Err(ToolCallFailure::InvalidParams(msg)) => error_resp(id, -32602, msg),
        Err(ToolCallFailure::Execution(msg)) => ok_resp(
            id,
            json!({
                "content": [{ "type": "text", "text": msg }],
                "isError": true
            }),
        ),
    }
}

fn resolve_confined_store(
    args: &Value,
    configured_store: &Path,
) -> Result<PathBuf, ToolCallFailure> {
    if let Some(raw_val) = args.get("store") {
        let Some(override_str) = raw_val.as_str() else {
            return Err(ToolCallFailure::InvalidParams(
                "'store' argument must be a string".to_owned(),
            ));
        };
        let requested = Path::new(override_str);
        if requested != configured_store {
            let allowed = fs::canonicalize(configured_store).ok();
            let cand = fs::canonicalize(requested).ok();
            match (allowed, cand) {
                (Some(a), Some(c)) if c == a => {}
                _ => {
                    return Err(ToolCallFailure::InvalidParams(format!(
                        "store override '{override_str}' escapes configured --store '{}'",
                        configured_store.display()
                    )));
                }
            }
        }
    }
    Ok(configured_store.to_path_buf())
}

fn require_str_arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, ToolCallFailure> {
    match args.get(key) {
        Some(Value::String(s)) => Ok(s.as_str()),
        Some(_) => Err(ToolCallFailure::InvalidParams(format!(
            "argument '{key}' must be a string"
        ))),
        None => Err(ToolCallFailure::InvalidParams(format!(
            "missing required argument '{key}'"
        ))),
    }
}

fn optional_u64_arg(args: &Value, key: &str) -> Result<Option<u64>, ToolCallFailure> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val.as_u64().map(Some).ok_or_else(|| {
            ToolCallFailure::InvalidParams(format!(
                "argument '{key}' must be a non-negative integer"
            ))
        }),
    }
}

fn tool_list_runs(args: &Value, configured_store: &Path) -> Result<Value, ToolCallFailure> {
    let store_path = resolve_confined_store(args, configured_store)?;
    let store = FsLogStore::open_existing(&store_path)
        .map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    let runs = store
        .list_runs()
        .map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    let ids: Vec<&str> = runs.iter().map(RunId::as_str).collect();
    Ok(json!({
        "store": store_path.display().to_string(),
        "count": ids.len(),
        "runs": ids,
    }))
}

fn tool_score_run(args: &Value, configured_store: &Path) -> Result<Value, ToolCallFailure> {
    let store_path = resolve_confined_store(args, configured_store)?;
    let run_str = require_str_arg(args, "run_id")?;
    let run_id = RunId::new(run_str).map_err(|e| ToolCallFailure::InvalidParams(e.to_string()))?;
    let store = FsLogStore::open_existing(&store_path)
        .map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    let entries = store
        .read_log(&run_id)
        .map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    let state = replay(&entries).map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    let status = match state.phase {
        RunPhase::Finished { status } => TrialStatus::from_finish_status(status),
        RunPhase::Pending | RunPhase::Running => TrialStatus::InfraError,
    };
    let passed = state.checks.iter().filter(|c| c.passed).count();
    Ok(json!({
        "run_id": run_id.as_str(),
        "status": status,
        "step_count": state.step_count,
        "checks_total": state.checks.len(),
        "checks_passed": passed,
        "usage": state.usage,
        "state_hash": state.state_hash.as_str(),
    }))
}

fn tool_diff_runs(args: &Value, configured_store: &Path) -> Result<Value, ToolCallFailure> {
    let store_path = resolve_confined_store(args, configured_store)?;
    let base_str = require_str_arg(args, "base_run")?;
    let fork_str = require_str_arg(args, "fork_run")?;
    let fork_after = optional_u64_arg(args, "fork_after_step")?.map(StepSeq::new);

    let store = FsLogStore::open_existing(&store_path)
        .map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    let base_id =
        RunId::new(base_str).map_err(|e| ToolCallFailure::InvalidParams(e.to_string()))?;
    let fork_id =
        RunId::new(fork_str).map_err(|e| ToolCallFailure::InvalidParams(e.to_string()))?;
    let base_log = RunLog {
        entries: store
            .read_log(&base_id)
            .map_err(|e| ToolCallFailure::Execution(e.to_string()))?,
        run_id: base_id,
    };
    let fork_log = RunLog {
        entries: store
            .read_log(&fork_id)
            .map_err(|e| ToolCallFailure::Execution(e.to_string()))?,
        run_id: fork_id,
    };
    let diff = diff_runs(&base_log, &fork_log, fork_after)
        .map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    serde_json::to_value(diff).map_err(|e| ToolCallFailure::Execution(e.to_string()))
}

fn tool_fork_plan(args: &Value, configured_store: &Path) -> Result<Value, ToolCallFailure> {
    let store_path = resolve_confined_store(args, configured_store)?;
    let parent_str = require_str_arg(args, "parent_run")?;
    let fork_step = optional_u64_arg(args, "fork_after_step")?.ok_or_else(|| {
        ToolCallFailure::InvalidParams("missing required argument 'fork_after_step'".to_owned())
    })?;
    let mode = match args.get("mode") {
        None | Some(Value::Null) => ForkMode::SuffixOnly,
        Some(Value::String(s)) if s == "suffix" => ForkMode::SuffixOnly,
        Some(Value::String(s)) if s == "projected" => ForkMode::Projected,
        Some(_) => {
            return Err(ToolCallFailure::InvalidParams(
                "argument 'mode' must be 'suffix' or 'projected'".to_owned(),
            ));
        }
    };

    let mut overrides = Vec::new();
    if let Some(raw_pair) = args.get("rename_tool")
        && !raw_pair.is_null()
    {
        let Some(pair) = raw_pair.as_str() else {
            return Err(ToolCallFailure::InvalidParams(
                "argument 'rename_tool' must be a string".to_owned(),
            ));
        };
        let Some((from, to)) = pair.split_once('=') else {
            return Err(ToolCallFailure::InvalidParams(format!(
                "invalid rename_tool '{pair}'; expected old=new"
            )));
        };
        if from.is_empty() || to.is_empty() {
            return Err(ToolCallFailure::InvalidParams(format!(
                "invalid rename_tool '{pair}'; tool names must be non-empty"
            )));
        }
        overrides.push(Override::RenameTool {
            from: from.to_owned(),
            to: to.to_owned(),
        });
    }

    let store = FsLogStore::open_existing(&store_path)
        .map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    let spec = ForkSpec::new(
        RunId::new(parent_str).map_err(|e| ToolCallFailure::InvalidParams(e.to_string()))?,
        StepSeq::new(fork_step),
        overrides,
        mode,
    );
    let proof = load_and_prepare_prefix(&store, &spec)
        .map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    Ok(json!({
        "parent_run": parent_str,
        "fork_after_step": fork_step,
        "mode": mode,
        "prefix_entries": proof.prefix_entries.len(),
        "projected_prefix_end_seq": proof.projected_prefix_end_seq.map(StepSeq::value),
        "prefix_rewritten": proof.prefix_rewritten,
        "state_hash": proof.state_hash.as_str(),
        "snapshot_hash": proof.snapshot_hash.as_str(),
        "projected_rewrites": proof.projected_rewrites,
        "max_step_horizon": proof.max_step_horizon,
    }))
}

fn tool_import_harbor(args: &Value, harbor_root: Option<&Path>) -> Result<Value, ToolCallFailure> {
    let dir_str = require_str_arg(args, "task_dir")?;
    let task_path = Path::new(dir_str);
    if let Some(root) = harbor_root {
        let canonical_root = fs::canonicalize(root).map_err(|e| {
            ToolCallFailure::Execution(format!("invalid --root {}: {e}", root.display()))
        })?;
        let canonical_target = fs::canonicalize(task_path).map_err(|_| {
            ToolCallFailure::InvalidParams(format!(
                "task_dir '{dir_str}' does not exist or escapes configured --root"
            ))
        })?;
        if !canonical_target.starts_with(&canonical_root) {
            return Err(ToolCallFailure::InvalidParams(format!(
                "task_dir '{dir_str}' escapes configured --root '{}'",
                root.display()
            )));
        }
    }
    let imported =
        import_harbor_dir(task_path).map_err(|e| ToolCallFailure::Execution(e.to_string()))?;
    serde_json::to_value(imported).map_err(|e| ToolCallFailure::Execution(e.to_string()))
}

const fn ok_resp(id: Value, result: Value) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: JSONRPC_VERSION,
        id,
        result: Some(result),
        error: None,
    }
}

const fn error_resp(id: Value, code: i32, message: String) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: JSONRPC_VERSION,
        id,
        result: None,
        error: Some(JsonRpcError { code, message }),
    }
}
