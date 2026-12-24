//! Offline end-to-end tests exercising the compiled `ceval` CLI binary across
//! `emulate`, `mcp`, `fork`, `report`, `score`, `bench`, `mirror`, and `import-harbor`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead as _, BufReader, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Command, Stdio};

use eval_core::keys::{CaseId, RunId, SetupHash, StepSeq, sha256_bytes};
use eval_core::protocol::{
    InferenceContentPart, InferenceMessage, InferenceRequest, InferenceResponse, InferenceRole,
    InferenceUsage, LogEntry, LogEvent, LogStore as _, ModelOutcome, RunFinishStatus, StopReason,
    ToolSpec,
};
use eval_drivers::store::FsLogStore;
use eval_sim::config::DEFAULT_ADMIN_TOKEN;
use serde_json::Value;
use tempfile::TempDir;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const BIN: &str = env!("CARGO_BIN_EXE_ceval");

fn scrubbed_cmd() -> Command {
    let mut cmd = Command::new(BIN);
    cmd.env("GH_CONFIG_DIR", "/nonexistent")
        .env("GH_TOKEN", "")
        .env("GITHUB_TOKEN", "")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_SSH_COMMAND", "false");
    cmd
}

fn run_git_sync(dir: &Path, args: &[&str]) -> Result<String, Box<dyn std::error::Error>> {
    let out = Command::new("git")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .args(args)
        .current_dir(dir)
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn sample_request() -> InferenceRequest {
    InferenceRequest {
        model: "gemini-2.5-pro".to_owned(),
        system: Some("Initial review prompt.".to_owned()),
        messages: vec![InferenceMessage {
            role: InferenceRole::User,
            content: vec![InferenceContentPart::Text {
                text: "Review PR #10".to_owned(),
            }],
        }],
        tools: vec![
            ToolSpec {
                name: "legacy_tool".to_owned(),
                description: "Legacy reader".to_owned(),
                input_schema: serde_json::json!({ "type": "object" }),
            },
            ToolSpec {
                name: "read_file".to_owned(),
                description: "File reader".to_owned(),
                input_schema: serde_json::json!({ "type": "object" }),
            },
        ],
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        max_tokens: Some(512),
        images: Vec::new(),
        metadata: BTreeMap::new(),
    }
}

fn sample_response(
    content: Vec<InferenceContentPart>,
    stop_reason: StopReason,
) -> InferenceResponse {
    InferenceResponse {
        model: "gemini-2.5-pro".to_owned(),
        message: InferenceMessage {
            role: InferenceRole::Assistant,
            content,
        },
        stop_reason,
        usage: InferenceUsage {
            input_tokens: 100,
            output_tokens: 30,
            cached_input_tokens: 40,
        },
        latency_ms: 150,
        cost_micros: 200,
    }
}

fn seed_base_run(store_dir: &Path, run_id: &str) -> TestResult {
    let mut store = FsLogStore::open(store_dir)?;
    let id = RunId::new(run_id)?;
    let req = sample_request();
    let tool_resp = sample_response(
        vec![InferenceContentPart::ToolCall {
            id: "tc-1".to_owned(),
            name: "legacy_tool".to_owned(),
            arguments: serde_json::json!({ "path": "src/lib.rs" }),
        }],
        StopReason::ToolUse,
    );
    let final_resp = sample_response(
        vec![InferenceContentPart::Text {
            text: "Found issue in src/lib.rs".to_owned(),
        }],
        StopReason::EndTurn,
    );
    let events = vec![
        LogEvent::RunStarted {
            run_id: id.clone(),
            case_id: CaseId::new("triage/pr-10")?,
            setup_hash: SetupHash::new(sha256_bytes(b"setup-v1")),
            director_hash: sha256_bytes(b"director-v1"),
            parent_run: None,
            fork_after_step: None,
            fork_mode: None,
            prefix_rewritten: false,
            projected_prefix_end_seq: None,
            overrides: Vec::new(),
        },
        LogEvent::ModelCalled {
            call_id: "m-1".to_owned(),
            request: req.clone(),
        },
        LogEvent::ModelReplied {
            call_id: "m-1".to_owned(),
            outcome: ModelOutcome::Ok {
                response: tool_resp,
            },
        },
        LogEvent::ToolCalled {
            call_id: "tc-1".to_owned(),
            tool_name: "legacy_tool".to_owned(),
            arguments: serde_json::json!({ "path": "src/lib.rs" }),
        },
        LogEvent::ToolReplied {
            call_id: "tc-1".to_owned(),
            tool_name: "legacy_tool".to_owned(),
            output: serde_json::json!({ "ok": true }),
            is_error: false,
        },
        LogEvent::ModelCalled {
            call_id: "m-2".to_owned(),
            request: req,
        },
        LogEvent::ModelReplied {
            call_id: "m-2".to_owned(),
            outcome: ModelOutcome::Ok {
                response: final_resp,
            },
        },
        LogEvent::CheckEvaluated {
            check_name: "verdict".to_owned(),
            passed: true,
            score: Some(1.0),
            detail: "request_changes".to_owned(),
        },
        LogEvent::RunFinished {
            status: RunFinishStatus::Completed,
            final_world_hash: Some(sha256_bytes(b"world-base")),
            summary: "request_changes".to_owned(),
        },
    ];
    for (idx, event) in events.into_iter().enumerate() {
        store.append(
            &id,
            LogEntry {
                seq: StepSeq::new(u64::try_from(idx)?),
                event,
            },
        )?;
    }
    Ok(())
}

fn create_harbor_task(dir: &Path, id: &str, name: &str, script: &str) -> TestResult {
    fs::create_dir_all(dir.join("tests"))?;
    fs::write(
        dir.join("task.toml"),
        format!(
            "schema_version = \"1.4\"\n[task]\nid = \"{id}\"\nname = \"{name}\"\n[verifier]\ntimeout_sec = 20\n"
        ),
    )?;
    fs::write(dir.join("instruction.md"), format!("# {name}\n"))?;
    fs::write(dir.join("tests/test.sh"), script)?;
    Ok(())
}

#[test]
fn cli_fork_projected_remove_lineage_repeats_and_report_html() -> TestResult {
    let dir = TempDir::new()?;
    let store_dir = dir.path().join("store");
    seed_base_run(&store_dir, "base-run")?;

    let fork_out = scrubbed_cmd()
        .args([
            "fork",
            "--store",
            store_dir.to_str().ok_or("bad store path")?,
            "--run",
            "base-run",
            "--step",
            "4",
            "--mode",
            "projected",
            "--provider",
            "replay",
            "--remove-tool",
            "legacy_tool",
            "--system-prompt",
            "Updated stricter prompt.",
            "--repeats",
            "2",
            "--json",
        ])
        .output()?;
    assert!(
        fork_out.status.success(),
        "fork failed: {}",
        String::from_utf8_lossy(&fork_out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&fork_out.stdout)?;
    assert_eq!(parsed.get("prefix_verified"), Some(&Value::Bool(true)));
    assert_eq!(parsed.get("prefix_rewritten"), Some(&Value::Bool(true)));
    assert_eq!(parsed.get("fork_after_step"), Some(&Value::from(4)));
    assert_eq!(
        parsed.get("projected_prefix_end_seq"),
        Some(&Value::from(2))
    );
    assert_eq!(
        parsed
            .get("repeat_outcomes")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(2)
    );
    assert!(
        parsed
            .get("blob_hashes")
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty())
    );
    assert!(store_dir.join("runs/base-run-fork-s4.jsonl").is_file());
    assert!(store_dir.join("runs/base-run-fork-s4-r2.jsonl").is_file());

    let ops = parsed
        .pointer("/diff/suffix/operations")
        .and_then(Value::as_array)
        .ok_or("missing suffix operations")?;
    assert!(ops.len() >= 2);
    assert_eq!(
        parsed.pointer("/diff/suffix/first_divergence"),
        Some(&Value::from(0))
    );
    assert_eq!(
        parsed
            .pointer("/diff/fork_lineage/parent_run")
            .and_then(Value::as_str),
        Some("base-run")
    );

    let renamed_fork = dir.path().join("arbitrary-stem-name.jsonl");
    fs::copy(store_dir.join("runs/base-run-fork-s4.jsonl"), &renamed_fork)?;
    let html_path = dir.path().join("waterfall.html");
    let report_out = scrubbed_cmd()
        .args([
            "report",
            "--base",
            store_dir
                .join("runs/base-run.jsonl")
                .to_str()
                .ok_or("bad base path")?,
            "--fork",
            renamed_fork.to_str().ok_or("bad fork path")?,
            "--out",
            html_path.to_str().ok_or("bad out path")?,
        ])
        .output()?;
    assert!(
        report_out.status.success(),
        "report failed: {}",
        String::from_utf8_lossy(&report_out.stderr)
    );
    let html = fs::read_to_string(&html_path)?;
    assert!(html.contains("base-run-fork-s4"));
    assert!(!html.contains("arbitrary-stem-name"));
    assert!(html.contains("rewritten=true"));
    assert!(html.contains("mode: projected"));
    Ok(())
}

fn write_mcp_probe_requests(
    stdin: &mut impl Write,
    outside_task: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let lines = [
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#.to_owned(),
        r#"{"jsonrpc":"1.0","id":2,"method":"ping"}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"nonexistent_tool","arguments":{}}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"eval_fork_plan","arguments":{"parent_run":"base-run","fork_after_step":"not-int"}}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"eval_list_runs","arguments":{"store":"/tmp/should-not-create"}}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"eval_list_runs","arguments":{}}}"#.to_owned(),
        r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"eval_diff_runs","arguments":{"base_run":"base-run","fork_run":"base-run"}}}"#.to_owned(),
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "eval_import_harbor",
                "arguments": { "task_dir": outside_task.to_str().ok_or("bad path")? }
            }
        })
        .to_string(),
        "a".repeat(4 * 1024 * 1024 + 64),
        r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#.to_owned(),
    ];
    for line in lines {
        writeln!(stdin, "{line}")?;
    }
    Ok(())
}

#[test]
fn cli_mcp_jsonrpc_bounds_null_id_error_codes_and_confinement() -> TestResult {
    let dir = TempDir::new()?;
    let store_dir = dir.path().join("store");
    seed_base_run(&store_dir, "base-run")?;
    let harbor_root = dir.path().join("harbor-root");
    create_harbor_task(
        &harbor_root.join("ok"),
        "harbor/mcp-ok",
        "OK",
        "#!/bin/sh\n",
    )?;
    let outside_task = dir.path().join("outside-task");
    create_harbor_task(&outside_task, "harbor/outside", "Out", "#!/bin/sh\n")?;

    let mut child = scrubbed_cmd()
        .args([
            "mcp",
            "--store",
            store_dir.to_str().ok_or("bad store")?,
            "--root",
            harbor_root.to_str().ok_or("bad root")?,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    if let Some(mut stdin) = child.stdin.take() {
        write_mcp_probe_requests(&mut stdin, &outside_task)?;
    }

    let output = child.wait_with_output()?;
    assert!(output.status.success());
    let lines: Vec<Value> = BufReader::new(output.stdout.as_slice())
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(&l))
        .collect::<Result<Vec<_>, _>>()?;

    assert_eq!(lines.len(), 10);
    assert_eq!(lines.first().and_then(|v| v.get("id")), Some(&Value::Null));
    for (idx, expected_code) in [
        (1, -32600),
        (2, -32602),
        (3, -32602),
        (4, -32602),
        (7, -32602),
        (8, -32600),
    ] {
        assert_eq!(
            lines.get(idx).and_then(|v| v.pointer("/error/code")),
            Some(&Value::from(expected_code))
        );
    }
    assert_eq!(
        lines
            .get(5)
            .and_then(|v| v.pointer("/result/structuredContent/count")),
        Some(&Value::from(1))
    );
    assert_eq!(
        lines.get(6).and_then(|v| v.pointer("/result/isError")),
        Some(&Value::Bool(false))
    );
    assert_eq!(
        lines.get(9).and_then(|v| v.get("id")),
        Some(&Value::from(9))
    );

    let missing_store = dir.path().join("never-created-store");
    let mut ro_child = scrubbed_cmd()
        .args(["mcp", "--store", missing_store.to_str().ok_or("bad path")?])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = ro_child.stdin.take() {
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"eval_list_runs","arguments":{{}}}}}}"#
        )?;
    }
    let _ = ro_child.wait_with_output()?;
    assert!(!missing_store.exists());
    Ok(())
}

#[test]
fn cli_score_and_bench_guards() -> TestResult {
    let dir = TempDir::new()?;
    let martian_dir = dir.path().join("martian");
    fs::create_dir_all(&martian_dir)?;
    fs::write(
        martian_dir.join("evaluations.json"),
        r#"{
          "https://example.invalid/pr/1": {
            "demo-tool": {
              "skipped": false,
              "true_positives": [{"golden_comment": "g1", "matched_candidate": "c1"}],
              "false_positives": [],
              "false_negatives": [],
              "errors": [],
              "total_candidates": 2,
              "total_golden": 1,
              "tp": 1,
              "fp": 1,
              "fn": 0,
              "errors_count": 0,
              "precision": 0.5,
              "recall": 1.0,
              "tool": "demo-tool",
              "repo_name": "acme/api",
              "pr_url": "https://example.invalid/pr/1"
            }
          }
        }"#,
    )?;
    fs::write(
        martian_dir.join("candidates.json"),
        r#"{"https://example.invalid/pr/1":{"demo-tool":["c1","c1-dup"]}}"#,
    )?;
    fs::write(
        martian_dir.join("dedup_groups.json"),
        r#"{"https://example.invalid/pr/1":{"demo-tool":[[0,1]]}}"#,
    )?;
    let score_out = scrubbed_cmd()
        .args([
            "score",
            martian_dir
                .join("evaluations.json")
                .to_str()
                .ok_or("bad path")?,
            "--tool",
            "demo-tool",
            "--json",
        ])
        .output()?;
    assert!(score_out.status.success());
    let scored: Value = serde_json::from_slice(&score_out.stdout)?;
    assert_eq!(scored.pointer("/0/tp"), Some(&Value::from(1)));
    assert_eq!(scored.pointer("/0/fp"), Some(&Value::from(0)));

    let bench_file = dir.path().join("bench.json");
    fs::write(
        &bench_file,
        r#"{"clusters":[{"cluster_id":"repo-a","trials":[{"status":"completed","passed":true},{"status":"rate_limited","passed":false}]}]}"#,
    )?;
    assert!(
        !scrubbed_cmd()
            .args(["bench", bench_file.to_str().ok_or("bad path")?])
            .output()?
            .status
            .success()
    );
    assert!(
        !scrubbed_cmd()
            .args([
                "bench",
                bench_file.to_str().ok_or("bad path")?,
                "--allow-incomplete",
                "--max-drop",
                "1.5",
            ])
            .output()?
            .status
            .success()
    );
    let bench_ok = scrubbed_cmd()
        .args([
            "bench",
            bench_file.to_str().ok_or("bad path")?,
            "--allow-incomplete",
            "--k",
            "2",
            "--json",
        ])
        .output()?;
    assert!(bench_ok.status.success());
    let bench_json: Value = serde_json::from_slice(&bench_ok.stdout)?;
    assert_eq!(bench_json.get("mean_pass_at_k"), Some(&Value::Null));
    assert_eq!(bench_json.get("mean_pass_pow_k"), Some(&Value::Null));
    assert_eq!(bench_json.get("clustered_stats"), Some(&Value::Null));
    Ok(())
}

#[test]
fn cli_mirror_and_harbor_scrubbed_secrets() -> TestResult {
    let dir = TempDir::new()?;
    let seed_file = dir.path().join("emulate.yaml");
    fs::write(
        &seed_file,
        "github:\n  repositories:\n    - owner: acme\n      name: api\n  issues:\n    - repo: acme/api\n      number: 42\n      title: Bug\n      body: cc @alice\n",
    )?;
    let mirror_dry = scrubbed_cmd()
        .args([
            "mirror",
            seed_file.to_str().ok_or("bad path")?,
            "--dry-run",
            "--json",
        ])
        .output()?;
    assert!(mirror_dry.status.success());
    let mirror_json: Value = serde_json::from_slice(&mirror_dry.stdout)?;
    assert_eq!(mirror_json.get("dry_run"), Some(&Value::Bool(true)));
    assert_eq!(
        mirror_json.get("total_mentions_neutralized"),
        Some(&Value::from(1))
    );
    assert!(
        !scrubbed_cmd()
            .args([
                "mirror",
                seed_file.to_str().ok_or("bad path")?,
                "--apply",
                "--org",
                "sandbox-org",
            ])
            .output()?
            .status
            .success()
    );

    let harbor_dir = dir.path().join("harbor-sec");
    #[expect(
        clippy::literal_string_with_formatting_args,
        reason = "shell parameter expansion syntax in embedded verifier script"
    )]
    let scrub_script = "#!/usr/bin/env bash\nset -euo pipefail\nif [[ -n \"${OPENAI_API_KEY:-}\" || -n \"${SUPER_SECRET_TOKEN:-}\" ]]; then\n  echo '0.0' > /logs/verifier/reward.txt\n  exit 1\nfi\necho '1.0' > /logs/verifier/reward.txt\n";
    create_harbor_task(
        &harbor_dir,
        "harbor/scrub-check",
        "Scrub Check",
        scrub_script,
    )?;
    let harbor_out = scrubbed_cmd()
        .env("OPENAI_API_KEY", "sk-secret-must-not-leak")
        .env("SUPER_SECRET_TOKEN", "tok-must-not-leak")
        .args([
            "import-harbor",
            harbor_dir.to_str().ok_or("bad path")?,
            "--run",
            "--json",
        ])
        .output()?;
    assert!(
        harbor_out.status.success(),
        "import-harbor failed: {}",
        String::from_utf8_lossy(&harbor_out.stderr)
    );
    let harbor_json: Value = serde_json::from_slice(&harbor_out.stdout)?;
    assert_eq!(
        harbor_json.pointer("/verification/passed"),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        harbor_json.pointer("/verification/reward"),
        Some(&Value::from(1.0))
    );
    Ok(())
}

fn prepare_two_commit_repo(repo: &Path) -> Result<(String, String), Box<dyn std::error::Error>> {
    fs::create_dir_all(repo)?;
    run_git_sync(repo, &["init", "-b", "main"])?;
    run_git_sync(repo, &["config", "user.email", "eval@example.invalid"])?;
    run_git_sync(repo, &["config", "user.name", "Eval"])?;
    fs::write(repo.join("lib.rs"), "pub fn v() -> u32 { 1 }\n")?;
    run_git_sync(repo, &["add", "lib.rs"])?;
    run_git_sync(repo, &["commit", "-m", "base"])?;
    let base_sha = run_git_sync(repo, &["rev-parse", "HEAD"])?
        .trim()
        .to_owned();
    fs::write(repo.join("lib.rs"), "pub fn v() -> u32 { 2 }\n")?;
    run_git_sync(repo, &["add", "lib.rs"])?;
    run_git_sync(repo, &["commit", "-m", "head"])?;
    let head_sha = run_git_sync(repo, &["rev-parse", "HEAD"])?
        .trim()
        .to_owned();
    Ok((base_sha, head_sha))
}

#[tokio::test]
async fn cli_emulate_loopback_guard_real_git_diff_cutoff_and_reset() -> TestResult {
    let refused = scrubbed_cmd()
        .args(["emulate", "--host", "0.0.0.0", "--port", "0"])
        .output()?;
    assert!(!refused.status.success());

    let dir = TempDir::new()?;
    let repo = dir.path().join("repo");
    let (base_sha, head_sha) = prepare_two_commit_repo(&repo)?;

    let seed_file = dir.path().join("seed.yaml");
    fs::write(
        &seed_file,
        "github:\n  repositories:\n    - owner: acme\n      name: demo\n  issues:\n    - repo: acme/demo\n      number: 2\n      title: Future issue\n      state: open\n      created_at: \"2026-05-01T00:00:00Z\"\n  pulls:\n    - repo: acme/demo\n      number: 1\n      title: Real diff PR\n      head: feat\n      base: main\n      created_at: \"2026-01-01T00:00:00Z\"\n",
    )?;

    let mut child = scrubbed_cmd()
        .args([
            "emulate",
            "--port",
            "0",
            "--seed",
            seed_file.to_str().ok_or("bad seed")?,
            "--repo-dir",
            repo.to_str().ok_or("bad repo")?,
            "--base",
            &base_sha,
            "--head",
            &head_sha,
            "--cutoff",
            "2026-02-01T00:00:00Z",
            "--json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let stdout = child.stdout.take().ok_or("missing stdout")?;
    let mut reader = BufReader::new(stdout);
    let mut banner_line = String::new();
    reader.read_line(&mut banner_line)?;
    let banner: Value = serde_json::from_str(banner_line.trim())?;
    let url = banner
        .get("url")
        .and_then(Value::as_str)
        .ok_or("missing emulate url in banner")?
        .to_owned();
    let port = u16::try_from(
        banner
            .get("port")
            .and_then(Value::as_u64)
            .ok_or("missing port")?,
    )?;

    if let Err(err) = TcpStream::connect(("127.0.0.1", port))
        && err.kind() == std::io::ErrorKind::PermissionDenied
    {
        let _ = child.kill();
        let _ = child.wait();
        if std::env::var("CORBITS_EVAL_REQUIRE_LOOPBACK").is_ok_and(|v| v == "1") {
            return Err(format!(
                "CORBITS_EVAL_REQUIRE_LOOPBACK=1 set, but loopback connect to 127.0.0.1:{port} failed: {err}"
            )
            .into());
        }
        return Ok(());
    }

    let client = reqwest::Client::new();
    let files: Value = client
        .get(format!("{url}/repos/acme/demo/pulls/1/files"))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(
        files.pointer("/0/filename").and_then(Value::as_str),
        Some("lib.rs")
    );
    assert!(
        files
            .pointer("/0/patch")
            .and_then(Value::as_str)
            .is_some_and(|p| p.contains("+pub fn v() -> u32 { 2 }"))
    );

    let patch_future = client
        .patch(format!("{url}/repos/acme/demo/issues/2"))
        .header("Authorization", format!("Bearer {DEFAULT_ADMIN_TOKEN}"))
        .json(&serde_json::json!({ "title": "blocked" }))
        .send()
        .await?;
    assert_eq!(patch_future.status().as_u16(), 404);

    let reset = client.post(format!("{url}/_emulate/reset")).send().await?;
    assert_eq!(reset.status().as_u16(), 200);

    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

fn run_json_cli(args: &[&str]) -> Result<Value, Box<dyn std::error::Error>> {
    let out = scrubbed_cmd().args(args).output()?;
    if !out.status.success() {
        return Err(format!(
            "ceval {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

const fn sample_e2e_otlp_trace() -> &'static str {
    r#"{
      "resourceSpans": [{
        "scopeSpans": [{
          "spans": [
            {
              "traceId": "e2e-trace-1",
              "spanId": "sp-1",
              "startTimeUnixNano": "1000000000",
              "endTimeUnixNano": "1150000000",
              "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                {"key": "gen_ai.provider.name", "value": {"stringValue": "openai"}},
                {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-5.2"}},
                {"key": "gen_ai.request.temperature", "value": {"doubleValue": 0.0}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "120"}},
                {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 30}},
                {"key": "gen_ai.input.messages", "value": {"stringValue": "[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"Check key sk-proj-secretvalue123456 for alice@example.invalid\"}]}]"}},
                {"key": "gen_ai.output.messages", "value": {"stringValue": "[{\"role\":\"assistant\",\"parts\":[{\"type\":\"text\",\"content\":\"Audit passed.\"}]}]"}}
              ]
            },
            {
              "traceId": "e2e-trace-1",
              "spanId": "sp-2",
              "startTimeUnixNano": "1200000000",
              "endTimeUnixNano": "1220000000",
              "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                {"key": "gen_ai.tool.name", "value": {"stringValue": "read_file"}},
                {"key": "gen_ai.tool.call.id", "value": {"stringValue": "tc-1"}},
                {"key": "gen_ai.tool.call.arguments", "value": {"stringValue": "{\"path\":\"src/lib.rs\"}"}},
                {"key": "gen_ai.tool.call.result", "value": {"stringValue": "ok"}}
              ]
            }
          ]
        }]
      }],
      "resourceLogs": [{
        "scopeLogs": [{
          "logRecords": [{
            "traceId": "e2e-trace-1",
            "eventName": "gen_ai.evaluation.result",
            "attributes": [
              {"key": "gen_ai.evaluation.name", "value": {"stringValue": "verdict"}},
              {"key": "gen_ai.evaluation.score.value", "value": {"doubleValue": 1.0}},
              {"key": "gen_ai.evaluation.score.label", "value": {"stringValue": "pass"}}
            ]
          }]
        }]
      }]
    }"#
}

#[test]
fn cli_full_offline_pipeline_ingest_clean_label_export_decode_and_sweep() -> TestResult {
    let dir = TempDir::new()?;
    let store_dir = dir.path().join("store");
    let trace_path = dir.path().join("otlp-trace.json");
    fs::write(&trace_path, sample_e2e_otlp_trace())?;

    let store_str = store_dir.to_str().ok_or("bad store path")?;
    let trace_str = trace_path.to_str().ok_or("bad trace path")?;

    let ingest_json = run_json_cli(&[
        "ingest", trace_str, "--store", store_str, "--run-id", "e2e-raw", "--json",
    ])?;
    assert_eq!(
        ingest_json.get("detected_format").and_then(Value::as_str),
        Some("otlp_json")
    );
    assert_eq!(ingest_json.get("persisted"), Some(&Value::Bool(true)));

    let clean_json = run_json_cli(&[
        "clean",
        "--store",
        store_str,
        "--run",
        "e2e-raw",
        "--out-run",
        "e2e-clean",
        "--json",
    ])?;
    assert!(
        clean_json
            .get("redactions")
            .and_then(Value::as_u64)
            .is_some_and(|n| n >= 2)
    );
    let cleaned_disk = fs::read_to_string(store_dir.join("runs/e2e-clean.jsonl"))?;
    assert!(!cleaned_disk.contains("sk-proj-secretvalue123456"));
    assert!(!cleaned_disk.contains("alice@example.invalid"));

    let label_json = run_json_cli(&[
        "label",
        "--store",
        store_str,
        "--run",
        "e2e-clean",
        "--json",
    ])?;
    let labels = label_json
        .get("labels")
        .and_then(Value::as_array)
        .ok_or("missing labels array")?;
    assert!(labels.iter().any(|v| v.as_str() == Some("clean_pass")));

    let export_out = scrubbed_cmd()
        .args([
            "export",
            "--store",
            store_str,
            "--run",
            "e2e-clean",
            "--label",
            "clean_pass",
            "--token-only",
        ])
        .output()?;
    assert!(export_out.status.success());
    let token = String::from_utf8(export_out.stdout)?.trim().to_owned();
    assert!(token.starts_with("ceval1_"));

    let decoded_json = run_json_cli(&["export", "--decode", &token, "--json"])?;
    assert_eq!(
        decoded_json.get("source_run_id").and_then(Value::as_str),
        Some("e2e-clean")
    );
    assert_eq!(
        decoded_json.get("source_state_hash"),
        clean_json.get("state_hash")
    );

    assert_sweep_and_turn_fork(store_str)?;
    Ok(())
}

fn assert_sweep_and_turn_fork(store_str: &str) -> TestResult {
    let sweep_json = run_json_cli(&[
        "sweep",
        "--store",
        store_str,
        "--run",
        "e2e-clean",
        "--step",
        "0",
        "--model",
        "gpt-5.2",
        "--model",
        "gemini-2.5-pro",
        "--temperature",
        "0.0",
        "--temperature",
        "0.4",
        "--concurrency",
        "2",
        "--blend",
        "pareto",
        "--json",
    ])?;
    assert_eq!(sweep_json.get("total_cells"), Some(&Value::from(4)));
    let expected_labels = vec![
        "model=gemini-2.5-pro,temp=0",
        "model=gemini-2.5-pro,temp=0.4",
        "model=gpt-5.2,temp=0",
        "model=gpt-5.2,temp=0.4",
    ];
    let actual_labels: Vec<&str> = sweep_json
        .get("cells")
        .and_then(Value::as_array)
        .ok_or("missing sweep cells array")?
        .iter()
        .filter_map(|cell| cell.get("setup_label").and_then(Value::as_str))
        .collect();
    assert_eq!(actual_labels, expected_labels);
    assert_sweep_concurrency_and_budget(store_str, &expected_labels)?;
    assert_eq!(
        sweep_json
            .pointer("/blend/strategy")
            .and_then(Value::as_str),
        Some("pareto_frontier")
    );
    assert!(
        sweep_json
            .pointer("/blend/winner")
            .and_then(Value::as_str)
            .is_some()
    );

    let fork_json = run_json_cli(&[
        "fork",
        "--store",
        store_str,
        "--run",
        "e2e-clean",
        "--step",
        "4",
        "--mode",
        "projected",
        "--drop-turn",
        "3",
        "--temperature",
        "0.2",
        "--top-p",
        "0.9",
        "--json",
    ])?;
    assert_eq!(fork_json.get("prefix_verified"), Some(&Value::Bool(true)));
    assert_eq!(fork_json.get("prefix_rewritten"), Some(&Value::Bool(true)));
    assert_eq!(
        sweep_json
            .pointer("/cells/0/status")
            .and_then(Value::as_str),
        Some("completed")
    );
    Ok(())
}

fn assert_sweep_concurrency_and_budget(store_str: &str, expected_labels: &[&str]) -> TestResult {
    // High concurrency (>256) and omitted --max-cells are allowed without arbitrary ceilings,
    // and sliding-window execution preserves the exact same deterministic sorted order.
    let high_conc_json = run_json_cli(&[
        "sweep",
        "--store",
        store_str,
        "--run",
        "e2e-clean",
        "--step",
        "0",
        "--model",
        "gpt-5.2",
        "--model",
        "gemini-2.5-pro",
        "--temperature",
        "0.0",
        "--temperature",
        "0.4",
        "--concurrency",
        "512",
        "--json",
    ])?;
    let high_conc_labels: Vec<&str> = high_conc_json
        .get("cells")
        .and_then(Value::as_array)
        .ok_or("missing high concurrency cells array")?
        .iter()
        .filter_map(|cell| cell.get("setup_label").and_then(Value::as_str))
        .collect();
    assert_eq!(high_conc_labels, expected_labels);

    // Explicit --max-cells still acts as an optional budget guardrail.
    let capped_sweep = scrubbed_cmd()
        .args([
            "sweep",
            "--store",
            store_str,
            "--run",
            "e2e-clean",
            "--step",
            "0",
            "--model",
            "gpt-5.2",
            "--model",
            "gemini-2.5-pro",
            "--temperature",
            "0.0",
            "--temperature",
            "0.4",
            "--max-cells",
            "2",
        ])
        .output()?;
    assert!(!capped_sweep.status.success());
    assert!(String::from_utf8_lossy(&capped_sweep.stderr).contains("max_cells"));
    Ok(())
}

#[test]
fn cli_refuses_bad_params_oom_caps_and_missing_store() -> TestResult {
    let dir = TempDir::new()?;
    let missing_store = dir.path().join("does-not-exist-store");
    let missing_str = missing_store.to_str().ok_or("bad missing store path")?;

    // Mistyped --store on fork and sweep fails cleanly and NEVER creates the directory.
    let bad_fork_store = scrubbed_cmd()
        .args(["fork", "--store", missing_str, "--run", "r1", "--step", "0"])
        .output()?;
    assert!(!bad_fork_store.status.success());
    assert!(!missing_store.exists());

    let bad_sweep_store = scrubbed_cmd()
        .args([
            "sweep",
            "--store",
            missing_str,
            "--run",
            "r1",
            "--step",
            "0",
        ])
        .output()?;
    assert!(!bad_sweep_store.status.success());
    assert!(!missing_store.exists());

    // Negative temperature, top_k 0, zero sweep limits, and extreme inputs fail cleanly without OOM.
    let neg_temp = scrubbed_cmd()
        .args([
            "fork",
            "--store",
            missing_str,
            "--run",
            "r1",
            "--step",
            "0",
            "--temperature=-1.0",
        ])
        .output()?;
    assert!(!neg_temp.status.success());
    assert!(
        String::from_utf8_lossy(&neg_temp.stderr).contains("temperature"),
        "expected temperature error, got {}",
        String::from_utf8_lossy(&neg_temp.stderr)
    );

    let zero_top_k = scrubbed_cmd()
        .args([
            "fork",
            "--store",
            missing_str,
            "--run",
            "r1",
            "--step",
            "0",
            "--top-k",
            "0",
        ])
        .output()?;
    assert!(!zero_top_k.status.success());
    assert!(String::from_utf8_lossy(&zero_top_k.stderr).contains("top_k"));

    let zero_max_cells = scrubbed_cmd()
        .args([
            "sweep",
            "--store",
            missing_str,
            "--run",
            "r1",
            "--max-cells",
            "0",
        ])
        .output()?;
    assert!(!zero_max_cells.status.success());
    assert!(String::from_utf8_lossy(&zero_max_cells.stderr).contains("--max-cells"));

    let zero_concurrency = scrubbed_cmd()
        .args([
            "sweep",
            "--store",
            missing_str,
            "--run",
            "r1",
            "--concurrency",
            "0",
        ])
        .output()?;
    assert!(!zero_concurrency.status.success());
    assert!(String::from_utf8_lossy(&zero_concurrency.stderr).contains("--concurrency"));

    // Extreme repeats / max-cells / concurrency must never OOM or create a missing store.
    let extreme_sweep = scrubbed_cmd()
        .args([
            "sweep",
            "--store",
            missing_str,
            "--run",
            "r1",
            "--concurrency",
            "100000000000",
            "--max-cells",
            "18446744073709551615",
            "--repeats",
            "4294967295",
        ])
        .output()?;
    assert!(!extreme_sweep.status.success());
    assert!(!missing_store.exists());
    Ok(())
}

#[test]
fn cli_refuses_export_clobber_and_invalid_blend_flags() -> TestResult {
    let dir = TempDir::new()?;
    let store_dir = dir.path().join("store");
    let trace_path = dir.path().join("trace.json");
    fs::write(&trace_path, sample_e2e_otlp_trace())?;
    let store_str = store_dir.to_str().ok_or("bad store path")?;
    let trace_str = trace_path.to_str().ok_or("bad trace path")?;

    let _ = run_json_cli(&[
        "ingest", trace_str, "--store", store_str, "--run-id", "run-keep", "--json",
    ])?;
    let token_out = scrubbed_cmd()
        .args([
            "export",
            "--store",
            store_str,
            "--run",
            "run-keep",
            "--token-only",
        ])
        .output()?;
    assert!(token_out.status.success());
    let token = String::from_utf8(token_out.stdout)?.trim().to_owned();

    let clobber = scrubbed_cmd()
        .args(["export", "--decode", &token, "--store", store_str])
        .output()?;
    assert!(!clobber.status.success());
    assert!(String::from_utf8_lossy(&clobber.stderr).contains("--force"));

    let forced = scrubbed_cmd()
        .args([
            "export", "--decode", &token, "--store", store_str, "--force", "--json",
        ])
        .output()?;
    assert!(forced.status.success());

    let unknown_weight = scrubbed_cmd()
        .args([
            "blend",
            "--store",
            store_str,
            "--run",
            "run-keep",
            "--strategy",
            "weighted",
            "--weight",
            "bogus_metric=1.0",
        ])
        .output()?;
    assert!(!unknown_weight.status.success());
    assert!(String::from_utf8_lossy(&unknown_weight.stderr).contains("unknown blend metric"));

    let mismatched_flag = scrubbed_cmd()
        .args([
            "blend",
            "--store",
            store_str,
            "--run",
            "run-keep",
            "--strategy",
            "pareto",
            "--weight",
            "pass_rate=1.0",
        ])
        .output()?;
    assert!(!mismatched_flag.status.success());
    assert!(String::from_utf8_lossy(&mismatched_flag.stderr).contains("--strategy weighted"));
    Ok(())
}

fn write_sample_case_and_report(
    dir: &Path,
) -> Result<(std::path::PathBuf, std::path::PathBuf), Box<dyn std::error::Error>> {
    let case_path = dir.join("case.json");
    fs::write(
        &case_path,
        r#"{
          "id": "auth-pr-1",
          "expected_verdict": "request_changes",
          "required_citations": ["src/auth.rs"],
          "golden_findings": [
            {
              "id": "g-auth",
              "file": "src/auth.rs",
              "line": 20,
              "severity": "high",
              "description": "Missing nonce check"
            }
          ]
        }"#,
    )?;
    let good_report = dir.join("good.json");
    fs::write(
        &good_report,
        r#"{
          "blocking": false,
          "outcome": "request_changes",
          "summary": "Found nonce bug in src/auth.rs",
          "failed_analyzers": [],
          "findings": [
            {
              "title": "Missing nonce check",
              "summary": "Nonce is not verified",
              "path": "src/auth.rs",
              "start_line": 22,
              "severity": "high"
            }
          ]
        }"#,
    )?;
    Ok((case_path, good_report))
}

#[test]
fn cli_score_case_gate1_and_fail_closed_exit_codes() -> TestResult {
    let dir = TempDir::new()?;
    let (case_path, good_report) = write_sample_case_and_report(dir.path())?;
    let h1 = sha256_bytes(b"sim-before");
    let h2 = sha256_bytes(b"sim-mutated");
    let report_str = good_report.to_str().ok_or("bad path")?;
    let case_str = case_path.to_str().ok_or("bad path")?;

    let ok_out = scrubbed_cmd()
        .args([
            "score",
            report_str,
            "--case",
            case_str,
            "--state-before",
            h1.as_str(),
            "--state-after",
            h1.as_str(),
            "--json",
        ])
        .output()?;
    assert!(
        ok_out.status.success(),
        "expected score pass, stderr: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_json: Value = serde_json::from_slice(&ok_out.stdout)?;
    assert_eq!(ok_json.get("passed"), Some(&Value::Bool(true)));
    assert_eq!(ok_json.pointer("/finding_score/tp"), Some(&Value::from(1)));
    assert_eq!(ok_json.pointer("/finding_score/fp"), Some(&Value::from(0)));
    assert_eq!(
        ok_json.pointer("/finding_score/f1"),
        Some(&Value::from(1.0))
    );

    let bad_hash_out = scrubbed_cmd()
        .args([
            "score",
            report_str,
            "--case",
            case_str,
            "--state-before",
            h1.as_str(),
            "--state-after",
            h2.as_str(),
            "--json",
        ])
        .output()?;
    assert!(!bad_hash_out.status.success());
    let bad_hash_json: Value = serde_json::from_slice(&bad_hash_out.stdout)?;
    assert_eq!(bad_hash_json.get("passed"), Some(&Value::Bool(false)));

    let clean_fail = scrubbed_cmd()
        .args(["score", report_str, "--clean-pr", "--json"])
        .output()?;
    assert!(!clean_fail.status.success());
    let clean_fail_json: Value = serde_json::from_slice(&clean_fail.stdout)?;
    assert_eq!(clean_fail_json.get("checks_failed"), Some(&Value::from(1)));

    let broken_report = dir.path().join("broken.json");
    fs::write(
        &broken_report,
        r#"{"blocking": false, "outcome": "approve", "failed_analyzers": ["clippy"], "findings": []}"#,
    )?;
    let broken_out = scrubbed_cmd()
        .args(["score", broken_report.to_str().ok_or("bad path")?, "--json"])
        .output()?;
    assert!(!broken_out.status.success());
    let broken_json: Value = serde_json::from_slice(&broken_out.stdout)?;
    assert_eq!(broken_json.get("non_completed"), Some(&Value::from(1)));
    Ok(())
}

fn write_smoke_suite_and_mocks(
    dir: &Path,
    repo: &Path,
    base_sha: &str,
    head_sha: &str,
) -> Result<(std::path::PathBuf, std::path::PathBuf, std::path::PathBuf), Box<dyn std::error::Error>>
{
    let suite_path = dir.join("suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "triage-smoke",
            "cases": [
                {
                    "id": "buggy-case",
                    "repo": repo.to_str().ok_or("bad repo")?,
                    "base_sha": base_sha,
                    "head_sha": head_sha,
                    "expected_verdict": "request_changes",
                    "required_citations": ["lib.rs"],
                    "cluster_id": "cluster-a",
                    "golden_findings": [
                        {
                            "id": "g-1",
                            "file": "lib.rs",
                            "line": 1,
                            "severity": "high",
                            "description": "Return value changed unexpectedly"
                        }
                    ]
                },
                {
                    "id": "clean-case",
                    "clean_pr": true,
                    "expected_verdict": "approve",
                    "cluster_id": "cluster-b"
                }
            ]
        })
        .to_string(),
    )?;

    let mock_good = dir.join("mock_good.sh");
    fs::write(
        &mock_good,
        r#"#!/bin/sh
if [ "$CEVAL_CASE_ID" = "buggy-case" ]; then
  cat > "$CEVAL_OUTPUT_FILE" <<'EOF'
{"blocking":false,"outcome":"request_changes","summary":"Reviewed lib.rs","failed_analyzers":[],"findings":[{"title":"Unexpected return","summary":"Changed in lib.rs","path":"lib.rs","start_line":1,"severity":"high"}]}
EOF
else
  cat > "$CEVAL_OUTPUT_FILE" <<'EOF'
{"blocking":false,"outcome":"approve","summary":"Looks clean","failed_analyzers":[],"findings":[]}
EOF
fi
"#,
    )?;

    let mock_regressed = dir.join("mock_regressed.sh");
    fs::write(
        &mock_regressed,
        r#"#!/bin/sh
cat > "$CEVAL_OUTPUT_FILE" <<'EOF'
{"blocking":true,"outcome":"block","summary":"False alarm on lib.rs","failed_analyzers":[],"findings":[{"title":"Noise","summary":"False alarm","path":"lib.rs","start_line":1,"severity":"low"}]}
EOF
"#,
    )?;
    Ok((suite_path, mock_good, mock_regressed))
}

#[test]
fn cli_run_stateless_suite_and_suite_ab_html_report() -> TestResult {
    let dir = TempDir::new()?;
    let repo = dir.path().join("repo");
    let (base_sha, head_sha) = prepare_two_commit_repo(&repo)?;
    let (suite_path, mock_good, mock_regressed) =
        write_smoke_suite_and_mocks(dir.path(), &repo, &base_sha, &head_sha)?;
    let suite_str = suite_path.to_str().ok_or("bad suite")?;

    let base_result = dir.path().join("base-result.json");
    let base_res_str = base_result.to_str().ok_or("bad out")?;
    let run_base = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--cmd",
            &format!("sh {}", mock_good.to_str().ok_or("bad script")?),
            "--trials",
            "2",
            "--concurrency",
            "2",
            "--strict",
            "--out",
            base_res_str,
            "--json",
        ])
        .output()?;
    assert!(
        run_base.status.success(),
        "ceval run base failed: {}",
        String::from_utf8_lossy(&run_base.stderr)
    );
    let base_json: Value = serde_json::from_slice(&run_base.stdout)?;
    assert_eq!(
        base_json.pointer("/aggregate/total_cases"),
        Some(&Value::from(2))
    );
    assert_eq!(
        base_json.pointer("/aggregate/completed_trials"),
        Some(&Value::from(4))
    );
    assert_eq!(base_json.pointer("/aggregate/tp"), Some(&Value::from(2)));
    assert_eq!(base_json.pointer("/aggregate/fp"), Some(&Value::from(0)));
    assert_eq!(base_json.pointer("/aggregate/f1"), Some(&Value::from(1.0)));

    let bench_compat = scrubbed_cmd()
        .args(["bench", base_res_str, "--k", "2", "--json"])
        .output()?;
    assert!(
        bench_compat.status.success(),
        "ceval bench on SuiteRunResult failed: {}",
        String::from_utf8_lossy(&bench_compat.stderr)
    );

    let cand_result = dir.path().join("cand-result.json");
    let cand_res_str = cand_result.to_str().ok_or("bad cand")?;
    let run_cand = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--cmd",
            &format!("sh {}", mock_regressed.to_str().ok_or("bad script")?),
            "--trials",
            "2",
            "--baseline",
            base_res_str,
            "--out",
            cand_res_str,
            "--json",
        ])
        .output()?;
    assert!(!run_cand.status.success());
    assert!(cand_result.is_file());

    let diff_html = dir.path().join("suite-ab.html");
    let rep_out = scrubbed_cmd()
        .args([
            "report",
            "--suite-base",
            base_res_str,
            "--suite-cand",
            cand_res_str,
            "--out",
            diff_html.to_str().ok_or("bad html")?,
        ])
        .output()?;
    assert!(
        rep_out.status.success(),
        "ceval report --suite-base/--suite-cand failed: {}",
        String::from_utf8_lossy(&rep_out.stderr)
    );
    let html = fs::read_to_string(&diff_html)?;
    assert!(html.contains("Suite A/B Diff Report"));
    assert!(html.contains("Clean-PR False Alarm"));
    assert!(html.contains("buggy-case"));
    assert!(html.contains("clean-case"));
    assert!(html.contains("PASS &rarr; FAIL"));
    Ok(())
}

fn write_generic_test_suite(dir: &Path) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let state_fast = dir.join("state-fast");
    let state_slow = dir.join("state-slow");
    fs::create_dir_all(&state_fast)?;
    fs::create_dir_all(&state_slow)?;

    let suite_path = dir.join("generic-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "generic-app-suite",
            "cases": [
                {
                    "id": "fast-json",
                    "state_dir": state_fast.to_str().ok_or("bad state_fast")?,
                    "input": "hello-world",
                    "tags": ["fast", "smoke"],
                    "assertions": [
                        { "kind": "exit_code", "expected": 0 },
                        { "kind": "file_exists", "path": "receipt.txt" },
                        { "kind": "text_contains", "needle": "hello-world", "target": "stdout" },
                        { "kind": "json_path_eq", "path": "status", "expected": "ok" },
                        { "kind": "tool_called", "tool": "apply_coupon" }
                    ]
                },
                {
                    "id": "plain-text",
                    "state_dir": state_slow.to_str().ok_or("bad state_slow")?,
                    "input": "plain-ping",
                    "tags": ["slow"],
                    "assertions": [
                        { "kind": "exit_code", "expected": 0 },
                        { "kind": "text_contains", "needle": "plain-ping", "target": "stdout" }
                    ]
                }
            ]
        })
        .to_string(),
    )?;
    Ok(suite_path)
}

fn assert_generic_expect_fix_and_latency(
    dir: &Path,
    suite_str: &str,
    base_out_str: &str,
) -> TestResult {
    let cand_out_path = dir.join("generic-cand.json");
    let cand_out_str = cand_out_path.to_str().ok_or("bad cand path")?;
    let cand_script = dir.join("run_cand.sh");
    fs::write(
        &cand_script,
        r#"#!/bin/sh
printf 'ok' > "$CEVAL_STATE_DIR/receipt.txt"
echo "input=$CEVAL_INPUT"
cat > "$CEVAL_OUTPUT_FILE" <<'EOF'
{"output":{"status":"ok"},"prompt_tokens":120,"total_tokens":180,"tool_calls":2,"tools_called":["apply_coupon"]}
EOF
"#,
    )?;
    let cand_fix_ok = run_json_cli(&[
        "run",
        suite_str,
        "--tag",
        "fast",
        "--cmd",
        &format!("sh {}", cand_script.to_str().ok_or("bad cand script")?),
        "--baseline",
        base_out_str,
        "--expect-fix",
        "fast-json",
        "--out",
        cand_out_str,
        "--json",
    ])?;
    assert_eq!(
        cand_fix_ok.pointer("/baseline_regression/passed"),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        cand_fix_ok.pointer("/aggregate/mean_total_tokens"),
        Some(&Value::from(180.0))
    );
    assert_eq!(
        cand_fix_ok.pointer("/aggregate/mean_tool_calls"),
        Some(&Value::from(2.0))
    );

    let slow_script = dir.join("run_slow.sh");
    fs::write(
        &slow_script,
        r#"#!/bin/sh
sleep 0.2
printf 'ok' > "$CEVAL_STATE_DIR/receipt.txt"
echo "input=$CEVAL_INPUT"
cat > "$CEVAL_OUTPUT_FILE" <<'EOF'
{"output":{"status":"ok"},"prompt_tokens":120,"total_tokens":180,"tool_calls":2,"tools_called":["apply_coupon"]}
EOF
"#,
    )?;
    let latency_fail = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--tag",
            "fast",
            "--cmd",
            &format!("sh {}", slow_script.to_str().ok_or("bad slow script")?),
            "--baseline",
            base_out_str,
            "--max-latency-ratio",
            "0.01",
            "--json",
        ])
        .output()?;
    assert!(!latency_fail.status.success());
    let latency_json: Value = serde_json::from_slice(&latency_fail.stdout)?;
    assert_eq!(
        latency_json.pointer("/baseline_regression/passed"),
        Some(&Value::Bool(false))
    );
    let violations = latency_json
        .pointer("/baseline_regression/budget_violations")
        .and_then(Value::as_array)
        .ok_or("missing budget_violations")?;
    assert!(
        violations
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.contains("mean_latency_ms")))
    );
    Ok(())
}

#[test]
fn cli_run_generic_assertions_tags_expect_fix_and_latency_budget() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = write_generic_test_suite(dir.path())?;
    let suite_str = suite_path.to_str().ok_or("bad suite path")?;

    let no_tag_match = scrubbed_cmd()
        .args(["run", suite_str, "--tag", "nonexistent", "--cmd", "true"])
        .output()?;
    assert!(!no_tag_match.status.success());
    assert!(String::from_utf8_lossy(&no_tag_match.stderr).contains("--tag"));

    let plain_out = run_json_cli(&[
        "run",
        suite_str,
        "--tag",
        "slow",
        "--cmd",
        "echo {input}",
        "--strict",
        "--json",
    ])?;
    assert_eq!(
        plain_out.pointer("/aggregate/total_cases"),
        Some(&Value::from(1))
    );
    assert_eq!(
        plain_out
            .pointer("/cases/0/case_id")
            .and_then(Value::as_str),
        Some("plain-text")
    );
    assert_eq!(
        plain_out.pointer("/cases/0/passed_trials"),
        Some(&Value::from(1))
    );

    let base_out_path = dir.path().join("generic-base.json");
    let base_out_str = base_out_path.to_str().ok_or("bad base path")?;
    let base_script = dir.path().join("run_base.sh");
    fs::write(
        &base_script,
        r#"#!/bin/sh
echo "input=$CEVAL_INPUT"
cat > "$CEVAL_OUTPUT_FILE" <<'EOF'
{"output":{"status":"fail"},"prompt_tokens":100,"total_tokens":150,"tool_calls":1,"tools_called":["other_tool"]}
EOF
"#,
    )?;
    let base_run = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--tag",
            "fast",
            "--cmd",
            &format!("sh {}", base_script.to_str().ok_or("bad script")?),
            "--allow-failures",
            "--out",
            base_out_str,
            "--json",
        ])
        .output()?;
    assert!(base_run.status.success());
    let base_json: Value = serde_json::from_slice(&base_run.stdout)?;
    assert_eq!(
        base_json.pointer("/cases/0/passed_trials"),
        Some(&Value::from(0))
    );

    assert_generic_expect_fix_and_latency(dir.path(), suite_str, base_out_str)
}

#[test]
fn cli_bench_accepts_unified_suite_run_result_baseline() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "bench-unified",
            "cases": [
                {
                    "id": "case-a",
                    "assertions": [{ "kind": "exit_code", "expected": 0 }]
                },
                {
                    "id": "case-b",
                    "assertions": [{ "kind": "exit_code", "expected": 0 }]
                }
            ]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite")?;
    let base_file = dir.path().join("base.json");
    let cand_file = dir.path().join("cand.json");
    let base_str = base_file.to_str().ok_or("bad base")?;
    let cand_str = cand_file.to_str().ok_or("bad cand")?;

    let _ = run_json_cli(&[
        "run", suite_str, "--cmd", "true", "--out", base_str, "--json",
    ])?;
    let _ = run_json_cli(&[
        "run",
        suite_str,
        "--cmd",
        "if [ \"$CEVAL_CASE_ID\" = \"case-b\" ]; then exit 1; fi",
        "--allow-failures",
        "--out",
        cand_str,
        "--json",
    ])?;

    // Bench with unified SuiteRunResult baseline passes when candidate matches baseline.
    let bench_pass = run_json_cli(&[
        "bench",
        base_str,
        "--baseline",
        base_str,
        "--max-miss",
        "0",
        "--json",
    ])?;
    assert_eq!(bench_pass.get("gate_passed"), Some(&Value::Bool(true)));

    // Bench with unified SuiteRunResult baseline fails closed on regression.
    let bench_fail = scrubbed_cmd()
        .args([
            "bench",
            cand_str,
            "--baseline",
            base_str,
            "--max-miss",
            "0",
            "--json",
        ])
        .output()?;
    assert!(!bench_fail.status.success());
    let bench_fail_json: Value = serde_json::from_slice(&bench_fail.stdout)?;
    assert_eq!(
        bench_fail_json.get("gate_passed"),
        Some(&Value::Bool(false))
    );
    Ok(())
}

#[test]
fn cli_capture_step_from_run_jsonl_writes_suite_case() -> TestResult {
    let dir = TempDir::new()?;
    let store_dir = dir.path().join("store");
    seed_base_run(&store_dir, "cap-run")?;

    let run_jsonl = store_dir.join("runs/cap-run.jsonl");
    let out_case = dir.path().join("case.json");
    let out = scrubbed_cmd()
        .args([
            "capture",
            run_jsonl.to_str().ok_or("bad jsonl")?,
            "--step",
            "2",
            "--case-id",
            "captured-s2",
            "--out",
            out_case.to_str().ok_or("bad out")?,
            "--json",
        ])
        .output()?;
    assert!(
        out.status.success(),
        "ceval capture failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out_case.is_file());
    let captured: Value = serde_json::from_str(&fs::read_to_string(&out_case)?)?;
    assert_eq!(
        captured.get("id").and_then(Value::as_str),
        Some("captured-s2")
    );
    assert_eq!(
        captured.pointer("/tags/0").and_then(Value::as_str),
        Some("captured")
    );
    assert!(
        captured
            .get("input")
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("Review PR #10"))
    );
    Ok(())
}

#[test]
fn cli_report_suite_ab_embeds_png_artifacts_and_telemetry_deltas() -> TestResult {
    // Minimal valid 1x1 PNG file bytes.
    const TINY_PNG: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, b'I', b'D', b'A', b'T', 0x08, 0xD7, 0x63, 0xF8,
        0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00,
        0x00, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
    ];

    let dir = TempDir::new()?;
    let artifacts_dir = dir.path().join("artifacts");
    fs::create_dir_all(&artifacts_dir)?;
    let base_png = artifacts_dir.join("base-shot.png");
    let cand_png = artifacts_dir.join("cand-shot.png");
    fs::write(&base_png, TINY_PNG)?;
    fs::write(&cand_png, TINY_PNG)?;

    let suite_path = dir.path().join("visual-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "visual-ab",
            "cases": [{
                "id": "home-page",
                "assertions": [{ "kind": "exit_code", "expected": 0 }]
            }]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite")?;
    let base_res = dir.path().join("base.json");
    let cand_res = dir.path().join("cand.json");
    let base_str = base_res.to_str().ok_or("bad base")?;
    let cand_str = cand_res.to_str().ok_or("bad cand")?;

    let base_payload = serde_json::json!({
        "prompt_tokens": 100,
        "total_tokens": 200,
        "tool_calls": 2,
        "refused_tool_calls": [],
        "artifacts": ["artifacts/base-shot.png"]
    })
    .to_string();
    let cand_payload = serde_json::json!({
        "prompt_tokens": 150,
        "total_tokens": 300,
        "tool_calls": 4,
        "refused_tool_calls": ["delete_db"],
        "artifacts": ["artifacts/cand-shot.png"]
    })
    .to_string();

    let _ = run_json_cli(&[
        "run",
        suite_str,
        "--cmd",
        &format!("printf '%s' '{base_payload}' > \"$CEVAL_OUTPUT_FILE\""),
        "--out",
        base_str,
        "--json",
    ])?;
    let _ = run_json_cli(&[
        "run",
        suite_str,
        "--cmd",
        &format!("printf '%s' '{cand_payload}' > \"$CEVAL_OUTPUT_FILE\""),
        "--out",
        cand_str,
        "--json",
    ])?;

    let html_path = dir.path().join("visual-diff.html");
    let rep_out = scrubbed_cmd()
        .args([
            "report",
            "--suite-base",
            base_str,
            "--suite-cand",
            cand_str,
            "--out",
            html_path.to_str().ok_or("bad html")?,
        ])
        .output()?;
    assert!(
        rep_out.status.success(),
        "report failed: {}",
        String::from_utf8_lossy(&rep_out.stderr)
    );
    let html = fs::read_to_string(&html_path)?;
    assert!(html.contains("Mean Tokens"));
    assert!(html.contains("Tool Calls"));
    assert!(html.contains("Refused Tools"));
    assert!(html.contains("Baseline vs Candidate Artifacts"));
    assert!(html.contains("base-shot.png"));
    assert!(html.contains("cand-shot.png"));
    assert!(html.contains("data:image/png;base64,"));
    Ok(())
}

#[test]
fn cli_run_fails_closed_by_default_and_allows_failures_with_flag() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("fail-default-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "fail-default",
            "cases": [{
                "id": "must-pass",
                "assertions": [{ "kind": "exit_code", "expected": 0 }]
            }]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite")?;

    // Default (no --strict, no --baseline): failing case exits non-zero (1).
    let default_fail = scrubbed_cmd()
        .args(["run", suite_str, "--cmd", "exit 1", "--json"])
        .output()?;
    assert_eq!(default_fail.status.code(), Some(1));

    // Opt-in --allow-failures exits 0 for exploratory or baseline collection.
    let allowed = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--cmd",
            "exit 1",
            "--allow-failures",
            "--json",
        ])
        .output()?;
    assert!(
        allowed.status.success(),
        "expected exit 0 with --allow-failures, stderr: {}",
        String::from_utf8_lossy(&allowed.stderr)
    );
    let parsed: Value = serde_json::from_slice(&allowed.stdout)?;
    assert_eq!(
        parsed.pointer("/cases/0/passed_trials"),
        Some(&Value::from(0))
    );
    Ok(())
}

#[test]
fn cli_run_isolates_state_dir_per_trial() -> TestResult {
    let dir = TempDir::new()?;
    let state_dir = dir.path().join("fixture-state");
    fs::create_dir_all(state_dir.join("nested"))?;
    fs::write(state_dir.join("seed.txt"), "clean")?;
    fs::write(state_dir.join("nested/item.txt"), "nested-ok")?;

    let suite_path = dir.path().join("state-isolation-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "state-isolation",
            "cases": [{
                "id": "isolated-case",
                "state_dir": state_dir.to_str().ok_or("bad state_dir")?,
                "assertions": [
                    { "kind": "exit_code", "expected": 0 },
                    { "kind": "file_exists", "path": "dirty.txt" }
                ]
            }]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite")?;

    let script = dir.path().join("mutate_state.sh");
    fs::write(
        &script,
        r#"#!/bin/sh
set -eu
if [ -e "$CEVAL_STATE_DIR/dirty.txt" ]; then
  echo "state leaked from earlier trial" >&2
  exit 2
fi
test -f "$CEVAL_STATE_DIR/seed.txt"
test -f "$CEVAL_STATE_DIR/nested/item.txt"
printf 'trial-%s' "$CEVAL_TRIAL" > "$CEVAL_STATE_DIR/dirty.txt"
"#,
    )?;
    let cmd = format!("sh {}", script.to_str().ok_or("bad script")?);

    let out = run_json_cli(&[
        "run",
        suite_str,
        "--trials",
        "2",
        "--concurrency",
        "1",
        "--cmd",
        &cmd,
        "--json",
    ])?;
    assert_eq!(out.pointer("/cases/0/passed_trials"), Some(&Value::from(2)));
    assert!(!state_dir.join("dirty.txt").exists());
    assert_eq!(fs::read_to_string(state_dir.join("seed.txt"))?, "clean");
    Ok(())
}

#[test]
fn cli_run_displays_failure_reason_in_terminal_output() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("missing-script-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "missing-script",
            "cases": [
                {
                    "id": "exit-code-case",
                    "assertions": [{ "kind": "exit_code", "expected": 0 }]
                },
                {
                    "id": "stderr-error-case",
                    "assertions": [{ "kind": "text_contains", "needle": "Ana", "target": "stdout" }]
                }
            ]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite")?;

    let out = scrubbed_cmd()
        .args(["run", suite_str, "--cmd", "./nonexistent-script-xyz.sh"])
        .output()?;
    assert!(!out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Detail"),
        "missing Detail column:\n{stdout}"
    );
    assert!(
        stdout.contains("127"),
        "expected exit code 127 in failure detail:\n{stdout}"
    );
    assert!(
        stdout.contains("nonexistent-script-xyz.sh"),
        "expected script error detail in output:\n{stdout}"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn cli_run_preserves_in_tree_symlinks_in_state_dir_copy() -> TestResult {
    let dir = TempDir::new()?;
    let st = dir.path().join("st");
    fs::create_dir_all(st.join("app"))?;
    fs::create_dir_all(st.join("ws"))?;
    fs::write(st.join("app/f"), "ok")?;

    let canonical_st = fs::canonicalize(&st)?;
    std::os::unix::fs::symlink("../app", st.join("ws/app"))?;
    std::os::unix::fs::symlink(canonical_st.join("app"), st.join("ws/abs_app"))?;

    let suite_path = dir.path().join("symlink-state-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "symlink-state",
            "cases": [{
                "id": "symlink-case",
                "state_dir": st.to_str().ok_or("bad st path")?,
                "assertions": [{ "kind": "exit_code", "expected": 0 }]
            }]
        })
        .to_string(),
    )?;

    let check_script = dir.path().join("check_symlinks.sh");
    fs::write(
        &check_script,
        r#"#!/bin/sh
set -eu
[ -L ws/app ]
[ -L ws/abs_app ]
[ "$(cat ws/app/f)" = "ok" ]
[ "$(cat ws/abs_app/f)" = "ok" ]
target="$(readlink ws/abs_app)"
case "$target" in
  "$CEVAL_STATE_DIR"/*) ;;
  *)
    echo "abs_app target escaped trial state_dir: $target (expected under $CEVAL_STATE_DIR)" >&2
    exit 1
    ;;
esac
"#,
    )?;
    let cmd = format!("sh {}", check_script.to_str().ok_or("bad script path")?);

    let out = run_json_cli(&[
        "run",
        suite_path.to_str().ok_or("bad suite path")?,
        "--cmd",
        &cmd,
        "--json",
    ])?;
    assert_eq!(out.pointer("/cases/0/passed_trials"), Some(&Value::from(1)));
    Ok(())
}

#[test]
fn cli_run_persists_relative_and_absolute_artifacts_for_report_and_warns_missing() -> TestResult {
    const TINY_PNG: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, b'I', b'D', b'A', b'T', 0x08, 0xD7, 0x63, 0xF8,
        0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00,
        0x00, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
    ];
    let dir = TempDir::new()?;
    let results_dir = dir.path().join("results");
    let outside_dir = dir.path().join("outside");
    let state_dir = dir.path().join("seed-state");
    fs::create_dir_all(&results_dir)?;
    fs::create_dir_all(&outside_dir)?;
    fs::create_dir_all(&state_dir)?;

    let seed_png = dir.path().join("seed.png");
    fs::write(&seed_png, TINY_PNG)?;
    let abs_png = outside_dir.join("external-shot.png");
    let state_str = state_dir.to_str().ok_or("bad state dir")?;
    let suite_path = dir.path().join("artifact-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "artifact-persist",
            "cases": [
                { "id": "img-case", "state_dir": state_str, "assertions": [{ "kind": "exit_code", "expected": 0 }] },
                { "id": "missing-case", "state_dir": state_str, "assertions": [{ "kind": "exit_code", "expected": 0 }] }
            ]
        })
        .to_string(),
    )?;

    let script = dir.path().join("emit_artifacts.sh");
    fs::write(
        &script,
        format!(
            "#!/bin/sh\nset -eu\nif [ \"$CEVAL_CASE_ID\" = \"missing-case\" ]; then\n  printf '{{\"artifacts\": [\"artifacts/does-not-exist.png\"]}}\\n' > \"$CEVAL_OUTPUT_FILE\"\n  exit 0\nfi\nmkdir -p artifacts\nrel=\"artifacts/${{CEVAL_CASE_ID}}-t${{CEVAL_TRIAL}}.png\"\ncp \"{}\" \"$rel\"\ncp \"{}\" \"{}\"\nprintf '{{\"artifacts\": [\"%s\", \"{}\"]}}\\n' \"$rel\" > \"$CEVAL_OUTPUT_FILE\"\n",
            seed_png.display(),
            seed_png.display(),
            abs_png.display(),
            abs_png.display(),
        ),
    )?;
    let cmd = format!("sh {}", script.to_str().ok_or("bad script")?);
    let suite_str = suite_path.to_str().ok_or("bad suite")?;
    let base_out = results_dir.join("base.json");
    let cand_out = results_dir.join("cand.json");
    let base_str = base_out.to_str().ok_or("bad base")?;
    let cand_str = cand_out.to_str().ok_or("bad cand")?;
    let expected_warn =
        "warning: missing artifact for missing-case trial 1: artifacts/does-not-exist.png";

    let base_run = scrubbed_cmd()
        .args(["run", suite_str, "--cmd", &cmd, "--out", base_str])
        .output()?;
    assert!(base_run.status.success());
    assert!(String::from_utf8_lossy(&base_run.stderr).contains(expected_warn));
    assert!(String::from_utf8_lossy(&base_run.stdout).contains(expected_warn));

    let cand_run = scrubbed_cmd()
        .args(["run", suite_str, "--cmd", &cmd, "--out", cand_str, "--json"])
        .output()?;
    assert!(cand_run.status.success());
    assert!(String::from_utf8_lossy(&cand_run.stderr).contains(expected_warn));

    for stem in ["base-artifacts", "cand-artifacts"] {
        let art_dir = results_dir.join(stem);
        assert!(art_dir.join("img-case-t1-0-img-case-t1.png").is_file());
        assert!(art_dir.join("img-case-t1-1-external-shot.png").is_file());
    }

    let html_path = results_dir.join("diff.html");
    let rep_out = scrubbed_cmd()
        .args([
            "report",
            "--suite-base",
            base_str,
            "--suite-cand",
            cand_str,
            "--out",
            html_path.to_str().ok_or("bad html")?,
        ])
        .output()?;
    assert!(rep_out.status.success());
    let html = fs::read_to_string(&html_path)?;
    assert_eq!(html.matches("data:image/png;base64,").count(), 4);
    Ok(())
}

#[test]
fn cli_run_baseline_gate_passes_flaky_match_and_strict_rejects() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("flaky-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "flaky-gate",
            "cases": [{ "id": "flaky-case", "assertions": [{ "kind": "exit_code", "expected": 0 }] }]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite path")?;
    let base_out = dir.path().join("base.json");
    let base_str = base_out.to_str().ok_or("bad base path")?;
    let two_of_three = "if [ \"$CEVAL_TRIAL\" = \"3\" ]; then exit 1; fi";
    let one_of_three = "if [ \"$CEVAL_TRIAL\" != \"1\" ]; then exit 1; fi";

    // Baseline passes 2/3 trials.
    let base_json = run_json_cli(&[
        "run",
        suite_str,
        "--trials",
        "3",
        "--cmd",
        two_of_three,
        "--allow-failures",
        "--out",
        base_str,
        "--json",
    ])?;
    assert_eq!(
        base_json.pointer("/cases/0/passed_trials"),
        Some(&Value::from(2))
    );

    // Candidate matching 2/3 exits 0 with Ship Gate PASS without --allow-failures.
    let match_run = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--trials",
            "3",
            "--baseline",
            base_str,
            "--cmd",
            two_of_three,
        ])
        .output()?;
    assert!(
        match_run.status.success(),
        "expected exit 0 for 2/3 vs 2/3 match, stderr: {}",
        String::from_utf8_lossy(&match_run.stderr)
    );
    let match_stdout = String::from_utf8_lossy(&match_run.stdout);
    assert!(match_stdout.contains("Ship Gate") && match_stdout.contains("PASS"));
    assert!(!match_stdout.contains("REGRESSION"));

    // Same 2/3 candidate with --baseline --strict exits 1 with Ship Gate FAIL.
    let strict_run = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--trials",
            "3",
            "--baseline",
            base_str,
            "--strict",
            "--cmd",
            two_of_three,
        ])
        .output()?;
    assert_eq!(strict_run.status.code(), Some(1));
    let strict_stdout = String::from_utf8_lossy(&strict_run.stdout);
    assert!(strict_stdout.contains("Ship Gate") && strict_stdout.contains("FAIL"));

    // Candidate dropping to 1/3 regresses against 2/3 baseline -> exits 1 with REGRESSION.
    let regress_run = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--trials",
            "3",
            "--baseline",
            base_str,
            "--cmd",
            one_of_three,
        ])
        .output()?;
    assert_eq!(regress_run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&regress_run.stdout).contains("REGRESSION"));
    Ok(())
}

#[test]
fn cli_run_uses_reported_latency_ms_for_results_and_budget() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("latency-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "reported-latency",
            "cases": [{
                "id": "action-latency",
                "assertions": [{ "kind": "exit_code", "expected": 0 }]
            }]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite path")?;
    let base_out = dir.path().join("base.json");
    let cand_out = dir.path().join("cand.json");
    let base_str = base_out.to_str().ok_or("bad base path")?;
    let cand_str = cand_out.to_str().ok_or("bad cand path")?;

    let base_cmd = r#"printf '{"output":{"ok":true},"latency_ms":100}\n' > "$CEVAL_OUTPUT_FILE""#;
    let cand_cmd = r#"printf '{"output":{"ok":true},"latency_ms":350}\n' > "$CEVAL_OUTPUT_FILE""#;

    let base_run = scrubbed_cmd()
        .args(["run", suite_str, "--cmd", base_cmd, "--out", base_str])
        .output()?;
    assert!(
        base_run.status.success(),
        "baseline run failed: {}",
        String::from_utf8_lossy(&base_run.stderr)
    );
    let base_json: Value = serde_json::from_slice(&fs::read(&base_out)?)?;
    assert_eq!(
        base_json.pointer("/trials/0/latency_ms"),
        Some(&Value::from(100))
    );

    let cand_run = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--cmd",
            cand_cmd,
            "--baseline",
            base_str,
            "--max-latency-ratio",
            "2.0",
            "--out",
            cand_str,
        ])
        .output()?;
    assert_eq!(
        cand_run.status.code(),
        Some(1),
        "expected exit 1 on latency budget breach, stdout: {}, stderr: {}",
        String::from_utf8_lossy(&cand_run.stdout),
        String::from_utf8_lossy(&cand_run.stderr)
    );
    let cand_json: Value = serde_json::from_slice(&fs::read(&cand_out)?)?;
    assert_eq!(
        cand_json.pointer("/trials/0/latency_ms"),
        Some(&Value::from(350))
    );
    let cand_stdout = String::from_utf8_lossy(&cand_run.stdout);
    assert!(
        cand_stdout.contains("action-latency") && cand_stdout.contains("mean_latency_ms"),
        "expected case latency budget reason in output:\n{cand_stdout}"
    );
    Ok(())
}

#[test]
fn cli_run_honors_per_case_trials_and_mixed_pass_k_math() -> TestResult {
    let dir = TempDir::new()?;

    let invalid_suite = dir.path().join("invalid-trials.json");
    fs::write(
        &invalid_suite,
        serde_json::json!({
            "name": "invalid-trials",
            "cases": [{
                "id": "zero-case",
                "trials": 0,
                "assertions": [{ "kind": "exit_code", "expected": 0 }]
            }]
        })
        .to_string(),
    )?;
    let invalid_run = scrubbed_cmd()
        .args([
            "run",
            invalid_suite.to_str().ok_or("bad invalid suite path")?,
            "--cmd",
            "true",
        ])
        .output()?;
    assert!(!invalid_run.status.success());
    assert!(String::from_utf8_lossy(&invalid_run.stderr).contains("trials=0"));

    let suite_path = dir.path().join("mixed-trials.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "mixed-trials",
            "cases": [
                { "id": "click-case", "assertions": [{ "kind": "exit_code", "expected": 0 }] },
                { "id": "model-case", "trials": 3, "assertions": [{ "kind": "exit_code", "expected": 0 }] }
            ]
        })
        .to_string(),
    )?;
    let out_path = dir.path().join("mixed-out.json");
    let out_str = out_path.to_str().ok_or("bad out path")?;
    let cmd = "if [ \"$CEVAL_CASE_ID\" = \"model-case\" ] && [ \"$CEVAL_TRIAL\" = \"3\" ]; then exit 1; fi";

    let run_json = run_json_cli(&[
        "run",
        suite_path.to_str().ok_or("bad suite path")?,
        "--trials",
        "1",
        "--cmd",
        cmd,
        "--allow-failures",
        "--out",
        out_str,
        "--json",
    ])?;

    assert_eq!(
        run_json.pointer("/aggregate/completed_trials"),
        Some(&Value::from(4))
    );
    assert_eq!(
        run_json.pointer("/cases/0/completed_trials"),
        Some(&Value::from(1))
    );
    assert_eq!(
        run_json.pointer("/cases/0/passed_trials"),
        Some(&Value::from(1))
    );
    assert_eq!(
        run_json.pointer("/cases/1/completed_trials"),
        Some(&Value::from(3))
    );
    assert_eq!(
        run_json.pointer("/cases/1/passed_trials"),
        Some(&Value::from(2))
    );

    let assert_near = |val: &Value, ptr: &str, expected: f64| -> TestResult {
        let actual = val.pointer(ptr).and_then(Value::as_f64).ok_or(ptr)?;
        assert!(
            (actual - expected).abs() < 1e-12,
            "{ptr}: got {actual}, expected {expected}"
        );
        Ok(())
    };
    assert_near(&run_json, "/cases/0/pass_at_k", 1.0)?;
    assert_near(&run_json, "/cases/0/pass_pow_k", 1.0)?;
    assert_near(&run_json, "/cases/1/pass_at_k", 1.0)?;
    assert_near(&run_json, "/cases/1/pass_pow_k", 0.0)?;
    assert_near(&run_json, "/aggregate/mean_pass_at_k", 1.0)?;
    assert_near(&run_json, "/aggregate/mean_pass_pow_k", 0.5)?;

    let bench_json = run_json_cli(&["bench", out_str, "--k", "3", "--json"])?;
    assert_eq!(bench_json.get("completed_trials"), Some(&Value::from(4)));
    assert_near(&bench_json, "/mean_pass_at_k", 1.0)?;
    assert_near(&bench_json, "/mean_pass_pow_k", 0.5)?;
    let se = bench_json
        .pointer("/clustered_stats/standard_error")
        .and_then(Value::as_f64)
        .ok_or("missing clustered_stats.standard_error")?;
    assert!(se.is_finite());
    Ok(())
}

#[test]
fn cli_run_case_filter_runs_named_subset_against_full_baseline() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("case-filter-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "case-filter",
            "cases": [
                { "id": "case-a", "assertions": [{ "kind": "exit_code", "expected": 0 }] },
                { "id": "case-b", "assertions": [{ "kind": "exit_code", "expected": 0 }] },
                { "id": "case-c", "assertions": [{ "kind": "exit_code", "expected": 0 }] }
            ]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite path")?;
    let base_out = dir.path().join("full-base.json");
    let base_str = base_out.to_str().ok_or("bad base path")?;

    let base_json = run_json_cli(&[
        "run", suite_str, "--cmd", "true", "--out", base_str, "--json",
    ])?;
    assert_eq!(
        base_json
            .get("cases")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(3)
    );

    let subset_out = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--case",
            "case-a",
            "--case",
            "case-c",
            "--baseline",
            base_str,
            "--cmd",
            "true",
            "--json",
        ])
        .output()?;
    assert!(
        subset_out.status.success(),
        "expected exit 0 for --case subset against full baseline, stderr: {}",
        String::from_utf8_lossy(&subset_out.stderr)
    );
    let subset_json: Value = serde_json::from_slice(&subset_out.stdout)?;
    assert_eq!(
        subset_json
            .get("cases")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(2)
    );
    assert_eq!(
        subset_json
            .pointer("/cases/0/case_id")
            .and_then(Value::as_str),
        Some("case-a")
    );
    assert_eq!(
        subset_json
            .pointer("/cases/1/case_id")
            .and_then(Value::as_str),
        Some("case-c")
    );
    assert_eq!(
        subset_json.pointer("/baseline_regression/passed"),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        subset_json
            .pointer("/baseline_regression/regressed_cases")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(0)
    );

    let unknown_out = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--case",
            "does-not-exist",
            "--cmd",
            "true",
        ])
        .output()?;
    assert_eq!(unknown_out.status.code(), Some(1));
    let unknown_stderr = String::from_utf8_lossy(&unknown_out.stderr);
    assert!(
        unknown_stderr.contains("does-not-exist"),
        "expected unknown case ID in stderr, got: {unknown_stderr}"
    );
    Ok(())
}

fn assert_chain_cycle_rejected(dir: &Path) -> TestResult {
    let cycle_suite = dir.join("cycle-suite.json");
    let cycle_marker = dir.join("cycle-ran.txt");
    let cycle_marker_str = cycle_marker.to_str().ok_or("bad cycle marker path")?;
    fs::write(
        &cycle_suite,
        serde_json::json!({
            "name": "cycle-suite",
            "cases": [
                { "id": "a", "after": "b", "assertions": [{ "kind": "exit_code", "expected": 0 }] },
                { "id": "b", "after": "a", "assertions": [{ "kind": "exit_code", "expected": 0 }] }
            ]
        })
        .to_string(),
    )?;
    let cycle_str = cycle_suite.to_str().ok_or("bad cycle suite path")?;
    let cycle_cmd = format!("printf 'ran' > '{cycle_marker_str}'");
    let cycle_out = scrubbed_cmd()
        .args(["run", cycle_str, "--cmd", &cycle_cmd])
        .output()?;
    assert_eq!(cycle_out.status.code(), Some(1));
    assert!(!cycle_marker.exists(), "cycle must fail before running cmd");
    let cycle_stderr = String::from_utf8_lossy(&cycle_out.stderr);
    assert!(cycle_stderr.to_ascii_lowercase().contains("cycle"));
    Ok(())
}

#[test]
fn cli_run_chains_pass_mutated_state_and_mark_downstream_not_run() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("chain-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "chain-suite",
            "cases": [
                { "id": "step1", "assertions": [{ "kind": "exit_code", "expected": 0 }] },
                {
                    "id": "step2",
                    "after": "step1",
                    "assertions": [
                        { "kind": "exit_code", "expected": 0 },
                        { "kind": "file_exists", "path": "session.txt" }
                    ]
                }
            ]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite path")?;
    let step2_marker = dir.path().join("step2-ran.txt");
    let marker_str = step2_marker.to_str().ok_or("bad marker path")?;

    // 1. Linear chain step1 -> step2 passes mutated state_dir from step1 to step2.
    let pass_cmd = format!(
        "if [ \"$CEVAL_CASE_ID\" = \"step1\" ]; then printf 'tok-1' > \"$CEVAL_STATE_DIR/session.txt\"; else test -f \"$CEVAL_STATE_DIR/session.txt\" && printf 'ran' > '{marker_str}'; fi"
    );
    let pass_json = run_json_cli(&["run", suite_str, "--cmd", &pass_cmd, "--json"])?;
    assert_eq!(
        pass_json.pointer("/cases/0/passed_trials"),
        Some(&Value::from(1))
    );
    assert_eq!(
        pass_json.pointer("/cases/1/passed_trials"),
        Some(&Value::from(1))
    );
    assert_eq!(
        pass_json.pointer("/aggregate/not_run_trials"),
        Some(&Value::from(0))
    );
    assert!(step2_marker.exists());

    // 2. Selecting --case step2 automatically expands and runs step1 first.
    fs::remove_file(&step2_marker)?;
    let filter_json = run_json_cli(&[
        "run", suite_str, "--case", "step2", "--cmd", &pass_cmd, "--json",
    ])?;
    assert_eq!(
        filter_json.pointer("/cases/0/case_id"),
        Some(&Value::from("step1"))
    );
    assert_eq!(
        filter_json.pointer("/cases/1/case_id"),
        Some(&Value::from("step2"))
    );
    assert_eq!(
        filter_json.pointer("/cases/1/passed_trials"),
        Some(&Value::from(1))
    );
    assert!(step2_marker.exists());

    // 3. When step1 fails, step2 is NOT executed and is recorded as status "not_run".
    fs::remove_file(&step2_marker)?;
    let fail_cmd = format!(
        "if [ \"$CEVAL_CASE_ID\" = \"step1\" ]; then exit 1; else printf 'ran' > '{marker_str}'; fi"
    );
    let fail_json = run_json_cli(&[
        "run",
        suite_str,
        "--cmd",
        &fail_cmd,
        "--allow-failures",
        "--json",
    ])?;
    assert!(
        !step2_marker.exists(),
        "step2 must not run when step1 fails"
    );
    assert_eq!(
        fail_json.pointer("/cases/1/not_run_trials"),
        Some(&Value::from(1))
    );
    assert_eq!(
        fail_json.pointer("/aggregate/not_run_trials"),
        Some(&Value::from(1))
    );
    let step2_trial = fail_json
        .get("trials")
        .and_then(Value::as_array)
        .and_then(|arr| {
            arr.iter()
                .find(|t| t.get("case_id") == Some(&Value::from("step2")))
        })
        .ok_or("missing step2 trial")?;
    assert_eq!(step2_trial.get("status"), Some(&Value::from("not_run")));
    assert_eq!(step2_trial.get("passed"), Some(&Value::Bool(false)));
    assert_eq!(step2_trial.get("latency_ms"), Some(&Value::from(0)));

    let table_out = scrubbed_cmd()
        .args(["run", suite_str, "--cmd", &fail_cmd, "--allow-failures"])
        .output()?;
    assert!(table_out.status.success());
    assert!(String::from_utf8_lossy(&table_out.stdout).contains("NOT RUN"));

    // 4. Cycle detection fails cleanly before executing any command.
    assert_chain_cycle_rejected(dir.path())
}

#[test]
fn cli_run_and_report_hide_review_metrics_for_app_suites() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("app-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "checkout-app",
            "cases": [
                {
                    "id": "apply-coupon",
                    "assertions": [
                        { "kind": "exit_code", "expected": 0 },
                        { "kind": "text_contains", "needle": "SAVE20" }
                    ]
                }
            ]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite path")?;
    let base_out = dir.path().join("base.json");
    let cand_out = dir.path().join("cand.json");
    let base_str = base_out.to_str().ok_or("bad base path")?;
    let cand_str = cand_out.to_str().ok_or("bad cand path")?;

    let run_out = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--cmd",
            "printf 'applied SAVE20'",
            "--out",
            base_str,
        ])
        .output()?;
    assert!(
        run_out.status.success(),
        "ceval run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(!stdout.contains("Score (F1)"), "unexpected F1 in: {stdout}");
    assert!(
        !stdout.contains("Precision / Recall"),
        "unexpected Precision/Recall in: {stdout}"
    );
    assert!(
        !stdout.contains("TP/FP/FN"),
        "unexpected TP/FP/FN in: {stdout}"
    );
    assert!(
        !stdout.contains("Clean-PR False Alarms"),
        "unexpected Clean-PR False Alarms in: {stdout}"
    );
    assert!(
        stdout.contains("Pass Rate"),
        "missing Pass Rate in: {stdout}"
    );
    assert!(stdout.contains("Checks"), "missing Checks in: {stdout}");
    assert!(stdout.contains("2/2"), "missing 2/2 checks in: {stdout}");

    fs::copy(&base_out, &cand_out)?;
    let html_path = dir.path().join("app-diff.html");
    let html_str = html_path.to_str().ok_or("bad html path")?;
    let report_out = scrubbed_cmd()
        .args([
            "report",
            "--suite-base",
            base_str,
            "--suite-cand",
            cand_str,
            "--out",
            html_str,
        ])
        .output()?;
    assert!(
        report_out.status.success(),
        "ceval report failed: {}",
        String::from_utf8_lossy(&report_out.stderr)
    );
    let html = fs::read_to_string(&html_path)?;
    assert!(!html.contains("TP/FP/FN"));
    assert!(!html.contains("TP / FP / FN"));
    assert!(!html.contains("Clean-PR FA"));
    assert!(!html.contains("Clean-PR False Alarm"));
    assert!(!html.contains("F1 Score"));
    assert!(!html.contains("Precision / Recall"));
    assert!(html.contains("Pass Rate"));
    assert!(html.contains("Checks"));
    Ok(())
}

#[test]
fn cli_run_enforces_max_memory_mb_parallel_budget() -> TestResult {
    let dir = TempDir::new()?;
    let suite_path = dir.path().join("mem-suite.json");
    fs::write(
        &suite_path,
        serde_json::json!({
            "name": "mem-budget",
            "cases": [
                {
                    "id": "heavy-a",
                    "memory_mb": 600,
                    "assertions": [{ "kind": "exit_code", "expected": 0 }]
                },
                {
                    "id": "heavy-b",
                    "memory_mb": 600,
                    "assertions": [{ "kind": "exit_code", "expected": 0 }]
                }
            ]
        })
        .to_string(),
    )?;
    let suite_str = suite_path.to_str().ok_or("bad suite path")?;

    // 1. Upfront rejection when a case exceeds --max-memory-mb (must not execute cmd).
    let ran_marker = dir.path().join("ran-marker.txt");
    let marker_str = ran_marker.to_str().ok_or("bad marker path")?;
    let marker_cmd = format!("printf 'ran' > '{marker_str}'");
    let too_small = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--concurrency",
            "2",
            "--max-memory-mb",
            "500",
            "--cmd",
            &marker_cmd,
        ])
        .output()?;
    assert!(!too_small.status.success());
    assert!(
        !ran_marker.exists(),
        "command must not run when case exceeds --max-memory-mb"
    );
    let err_text = String::from_utf8_lossy(&too_small.stderr);
    assert!(
        err_text.contains("heavy-a") && err_text.contains("max-memory-mb"),
        "expected case name and flag in stderr, got: {err_text}"
    );

    // 2. Two 600 MB cases under --concurrency 2 --max-memory-mb 1000 must never overlap.
    let lock_dir = dir.path().join("active.lock");
    let overlap_file = dir.path().join("overlap.txt");
    let lock_str = lock_dir.to_str().ok_or("bad lock path")?;
    let overlap_str = overlap_file.to_str().ok_or("bad overlap path")?;
    let overlap_cmd = format!(
        "if ! mkdir '{lock_str}' 2>/dev/null; then printf 'overlap' > '{overlap_str}'; exit 1; fi; sleep 0.2; rmdir '{lock_str}'"
    );
    let ok_out = scrubbed_cmd()
        .args([
            "run",
            suite_str,
            "--concurrency",
            "2",
            "--max-memory-mb",
            "1000",
            "--cmd",
            &overlap_cmd,
        ])
        .output()?;
    assert!(
        ok_out.status.success(),
        "expected serialized memory-bounded run to pass, stderr: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    assert!(
        !overlap_file.exists(),
        "cases exceeded memory budget and overlapped concurrently"
    );
    assert!(!lock_dir.exists());
    Ok(())
}
