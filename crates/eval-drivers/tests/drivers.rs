//! High-signal load-bearing tests for Layer-2 `eval-drivers`.

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;

use eval_core::grade::TrialStatus;
use eval_core::keys::{CaseId, RunId, SetupHash, StepSeq, sha256_bytes};
use eval_core::protocol::{
    BlobStore as _, InferenceContentPart, InferenceFailureKind, InferenceMessage, InferenceRequest,
    InferenceRole, LogEntry, LogEvent, LogStore as _, RunFinishStatus, StopReason, SystemOneBand,
    SystemOneQuestion, ToolSpec,
};
use eval_core::suite::{AssertionTarget, CaseAssertion, SuiteCase, evaluate_case_assertions};
use eval_drivers::git_pack::{
    DEFAULT_MAX_DIFF_BYTES, GitPackError, compute_git_diff_files, ensure_cached_remote_repo,
    infer_pr_number_from_case_id, is_remote_repo_url, parse_unified_diff, prepare_isolated_repo,
};
use eval_drivers::harbor::{HarborDriverError, import_harbor_dir, run_harbor_verifier};
use eval_drivers::inference::{
    InferenceClient, InferenceDriverError, MAX_CA_CERT_BYTES, MAX_INFERENCE_RESPONSE_BYTES,
    ProviderConfig, ProviderKind, build_provider_payload, classify_http_failure,
    format_authorization_header, load_image_data_url, parse_provider_response,
    resolve_provider_url,
};
use eval_drivers::martian::{
    MartianFalseNegative, MartianPrToolEval, MartianTruePositive, score_one_martian_pr,
};
use eval_drivers::mirror::{MirrorError, MirrorOptions, neutralize_mentions, plan_mirror};
use eval_drivers::pair_cache::{PairCache, PairJudgeEntry};
use eval_drivers::store::{FsBlobStore, FsLogStore};
use eval_drivers::subject::{SubjectCommand, run_subject};
use eval_drivers::suite::{
    GenericTrialPayload, ScoreGenericCaseParams, TriageMetricsPayload,
    collect_assertion_observation, is_generic_case, score_generic_case,
};
use eval_drivers::system_one::{
    MAX_SYSTEM_ONE_RESPONSE_BYTES, SystemOneClient, SystemOneOutcome, SystemOneQuestionKind,
    SystemOneTypedRequest, parse_system_one_response,
};
use eval_sim::config::{CommentSeed, GitHubSeed, IssueSeed, PullSeed, RepoSeed};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpListener;

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn fs_log_and_blob_store_atomic_roundtrip_and_integrity() -> TestResult {
    let dir = TempDir::new()?;
    let mut logs = FsLogStore::open(dir.path())?;
    let run_id = RunId::new("run-fs-1")?;

    logs.append(
        &run_id,
        LogEntry {
            seq: StepSeq::new(0),
            event: LogEvent::RunStarted {
                run_id: run_id.clone(),
                case_id: CaseId::new("case/one")?,
                setup_hash: SetupHash::new(sha256_bytes(b"setup")),
                director_hash: sha256_bytes(b"director"),
                parent_run: None,
                fork_after_step: None,
                fork_mode: None,
                prefix_rewritten: false,
                projected_prefix_end_seq: None,
                overrides: Vec::new(),
            },
        },
    )?;
    logs.append(
        &run_id,
        LogEntry {
            seq: StepSeq::new(1),
            event: LogEvent::RunFinished {
                status: RunFinishStatus::Completed,
                final_world_hash: None,
                summary: "done".to_owned(),
            },
        },
    )?;

    assert_eq!(logs.list_runs()?, vec![run_id.clone()]);
    assert_eq!(logs.read_log(&run_id)?.len(), 2);
    assert_eq!(logs.read_prefix(&run_id, StepSeq::new(0))?.len(), 1);

    // open_existing must not create missing directories and must refuse writes.
    let missing_root = dir.path().join("does-not-exist");
    assert!(FsLogStore::open_existing(&missing_root).is_err());
    assert!(!missing_root.exists());
    let mut ro = FsLogStore::open_existing(dir.path())?;
    assert_eq!(ro.list_runs()?, vec![run_id.clone()]);
    assert!(ro.write_run_atomic(&run_id, &[]).is_err());

    let mut blobs = FsBlobStore::open(dir.path())?;
    let payload = b"immutable-evidence-blob";
    let hash = blobs.put(payload)?;
    assert!(blobs.exists(&hash)?);
    assert_eq!(blobs.get(&hash)?, payload);

    // Corrupting the on-disk blob must fail closed with InvalidData.
    let shard = hash.as_str().get(..2).unwrap_or("00");
    let blob_file = dir.path().join("blobs").join(shard).join(hash.as_str());
    fs::write(&blob_file, b"tampered")?;
    assert!(blobs.get(&hash).is_err());
    Ok(())
}

#[tokio::test]
async fn git_pack_real_diff_and_isolated_repo_scrubs_remotes_and_future() -> TestResult {
    let src_dir = TempDir::new()?;
    let iso_dir = TempDir::new()?;
    let repo = src_dir.path();

    run_git_sync(repo, &["init", "-b", "main"])?;
    run_git_sync(repo, &["config", "user.email", "eval@example.com"])?;
    run_git_sync(repo, &["config", "user.name", "Eval Bot"])?;
    run_git_sync(
        repo,
        &[
            "remote",
            "add",
            "origin",
            "https://example.invalid/repo.git",
        ],
    )?;

    fs::write(
        repo.join("auth.rs"),
        "pub fn check() -> bool {\n    true\n}\n",
    )?;
    run_git_sync(repo, &["add", "auth.rs"])?;
    run_git_sync(repo, &["commit", "-m", "initial"])?;
    let base_sha = run_git_sync(repo, &["rev-parse", "HEAD"])?
        .trim()
        .to_owned();

    fs::write(
        repo.join("auth.rs"),
        "pub fn check(token: &str) -> bool {\n    !token.is_empty()\n}\n",
    )?;
    run_git_sync(repo, &["add", "auth.rs"])?;
    run_git_sync(repo, &["commit", "-m", "require token"])?;
    let head_sha = run_git_sync(repo, &["rev-parse", "HEAD"])?
        .trim()
        .to_owned();
    run_git_sync(repo, &["tag", "v-future-leak"])?;

    let files = compute_git_diff_files(repo, &base_sha, &head_sha, DEFAULT_MAX_DIFF_BYTES).await?;
    assert_eq!(files.len(), 1);
    let first = files.first().ok_or("missing diff file")?;
    assert_eq!(first.filename, "auth.rs");
    assert_eq!(first.status, "modified");
    assert_eq!(first.additions, 2);
    assert_eq!(first.deletions, 2);
    assert!(first.patch.contains("@@"));
    assert!(first.patch.contains("+pub fn check(token: &str) -> bool {"));

    let isolated = prepare_isolated_repo(repo, iso_dir.path(), &base_sha).await?;
    assert_eq!(isolated.pinned_commit, base_sha);
    assert_eq!(isolated.remotes_scrubbed, 1);
    let remotes_after = run_git_sync(iso_dir.path(), &["remote"])?;
    assert_eq!(remotes_after.trim(), "");
    let tags_after = run_git_sync(iso_dir.path(), &["tag"])?;
    assert_eq!(tags_after.trim(), "");
    let log_count = run_git_sync(iso_dir.path(), &["rev-list", "--count", "HEAD"])?;
    assert_eq!(log_count.trim(), "1");

    let parsed = parse_unified_diff(
        "diff --git a/old.txt b/new.txt\nrename from old.txt\nrename to new.txt\n@@ -1 +1 @@\n-a\n+b\n",
    );
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed.first().map(|f| f.status.as_str()), Some("renamed"));
    Ok(())
}

#[tokio::test]
async fn ensure_cached_remote_repo_fetches_pr_ref_caches_and_rejects_option_injection() -> TestResult
{
    let work_dir = TempDir::new()?;
    let bare_origin = TempDir::new()?;
    let cache_dir = TempDir::new()?;
    let iso_dir = TempDir::new()?;

    let work = work_dir.path();
    run_git_sync(work, &["init", "-b", "main"])?;
    run_git_sync(work, &["config", "user.email", "eval@example.com"])?;
    run_git_sync(work, &["config", "user.name", "Eval Bot"])?;
    run_git_sync(work, &["config", "commit.gpgsign", "false"])?;

    fs::write(work.join("lib.rs"), "pub fn version() -> u32 { 1 }\n")?;
    run_git_sync(work, &["add", "lib.rs"])?;
    run_git_sync(work, &["commit", "-m", "base commit"])?;
    let base_sha = run_git_sync(work, &["rev-parse", "HEAD"])?
        .trim()
        .to_owned();

    run_git_sync(work, &["checkout", "-b", "pr-42"])?;
    fs::write(work.join("lib.rs"), "pub fn version() -> u32 { 2 }\n")?;
    run_git_sync(work, &["add", "lib.rs"])?;
    run_git_sync(work, &["commit", "-m", "pr 42 change"])?;
    let head_sha = run_git_sync(work, &["rev-parse", "HEAD"])?
        .trim()
        .to_owned();

    let bare_path = bare_origin.path().join("origin.git");
    let work_str = work.to_string_lossy().into_owned();
    let bare_str = bare_path.to_string_lossy().into_owned();
    run_git_sync(work, &["clone", "--bare", &work_str, &bare_str])?;
    run_git_sync(&bare_path, &["update-ref", "refs/pull/42/head", &head_sha])?;
    run_git_sync(&bare_path, &["branch", "-D", "pr-42"])?;

    let remote_url = format!("file://{}", bare_path.display());
    assert!(is_remote_repo_url(&remote_url));
    assert_eq!(infer_pr_number_from_case_id("acme-widget-42"), Some(42));
    assert_eq!(infer_pr_number_from_case_id("no-number"), None);

    let cached_bare = ensure_cached_remote_repo(
        &remote_url,
        Some(&base_sha),
        Some(&head_sha),
        Some(42),
        cache_dir.path(),
    )
    .await?;
    assert!(cached_bare.join("HEAD").is_file());

    // Second call hits the warm cache at the exact same deterministic path.
    let cached_again = ensure_cached_remote_repo(
        &remote_url,
        Some(&base_sha),
        Some(&head_sha),
        Some(42),
        cache_dir.path(),
    )
    .await?;
    assert_eq!(cached_bare, cached_again);

    let isolated = prepare_isolated_repo(&cached_bare, iso_dir.path(), &head_sha).await?;
    assert_eq!(isolated.pinned_commit, head_sha);
    assert_eq!(run_git_sync(iso_dir.path(), &["remote"])?.trim(), "");
    assert_eq!(run_git_sync(iso_dir.path(), &["tag"])?.trim(), "");
    assert_eq!(
        fs::read_to_string(iso_dir.path().join("lib.rs"))?,
        "pub fn version() -> u32 { 2 }\n"
    );

    // Reject option-injection URLs and disallowed schemes.
    let opt_err =
        ensure_cached_remote_repo("--upload-pack=evil", None, None, None, cache_dir.path()).await;
    assert!(matches!(opt_err, Err(GitPackError::InvalidRemoteUrl(_))));

    let http_err = ensure_cached_remote_repo(
        "http://example.invalid/repo.git",
        None,
        None,
        None,
        cache_dir.path(),
    )
    .await;
    assert!(matches!(http_err, Err(GitPackError::InvalidRemoteUrl(_))));
    Ok(())
}

#[tokio::test]
async fn subject_runner_enforces_timeout_and_fail_closed_status() -> TestResult {
    let ok_out = run_subject(&SubjectCommand {
        program: "sh".to_owned(),
        args: vec!["-c".to_owned(), "echo hello-corbits".to_owned()],
        cwd: None,
        env: BTreeMap::new(),
        clear_env: false,
        timeout_ms: 5_000,
        max_output_bytes: 64 * 1024,
    })
    .await?;
    assert_eq!(ok_out.status, TrialStatus::Completed);
    assert_eq!(ok_out.stdout.trim(), "hello-corbits");

    let timed_out = run_subject(&SubjectCommand {
        program: "sh".to_owned(),
        args: vec!["-c".to_owned(), "sleep 5".to_owned()],
        cwd: None,
        env: BTreeMap::new(),
        clear_env: false,
        timeout_ms: 150,
        max_output_bytes: 64 * 1024,
    })
    .await?;
    assert_eq!(timed_out.status, TrialStatus::Timeout);
    Ok(())
}

#[test]
fn system_one_parses_bands_and_fails_closed_on_invalid_payloads() {
    let matched = parse_system_one_response(
        "q1",
        &SystemOneQuestionKind::Boolean,
        br#"{"probability":0.85,"rationale":"exact match"}"#,
    );
    assert!(matches!(
        matched,
        SystemOneOutcome::Decision(d) if d.band == SystemOneBand::Match
    ));

    let escalated = parse_system_one_response(
        "q2",
        &SystemOneQuestionKind::Score {
            min: 0.0,
            max: 10.0,
        },
        br#"{"score":5.0,"rationale":"ambiguous"}"#,
    );
    assert!(matches!(
        escalated,
        SystemOneOutcome::Decision(d) if d.band == SystemOneBand::Escalate
    ));

    let no_match = parse_system_one_response(
        "q3",
        &SystemOneQuestionKind::Choice {
            choices: vec!["yes".to_owned(), "no".to_owned()],
        },
        br#"{"probability":0.2,"rationale":"unrelated"}"#,
    );
    assert!(matches!(
        no_match,
        SystemOneOutcome::Decision(d) if d.band == SystemOneBand::NoMatch
    ));

    let fallback = parse_system_one_response("q4", &SystemOneQuestionKind::Boolean, b"not-json");
    assert!(matches!(fallback, SystemOneOutcome::Fallback { .. }));
}

#[test]
fn inference_four_providers_and_fail_closed_pair_cache() -> TestResult {
    let req = InferenceRequest {
        model: "gpt-5.2".to_owned(),
        system: Some("Judge accurately.".to_owned()),
        messages: vec![InferenceMessage {
            role: InferenceRole::User,
            content: vec![InferenceContentPart::Text {
                text: "Compare golden vs candidate.".to_owned(),
            }],
        }],
        tools: vec![ToolSpec {
            name: "emit_verdict".to_owned(),
            description: "Emit verdict".to_owned(),
            input_schema: serde_json::json!({ "type": "object" }),
        }],
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        max_tokens: Some(256),
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };

    for (kind, base, expected_suffix) in [
        (
            ProviderKind::OpenAiResponses,
            "https://api.openai.com",
            "/v1/responses",
        ),
        (
            ProviderKind::GoogleGenAi,
            "https://generativelanguage.googleapis.com",
            "/v1beta/models/gpt-5.2:generateContent",
        ),
        (
            ProviderKind::AnthropicMessages,
            "https://api.anthropic.com",
            "/v1/messages",
        ),
        (
            ProviderKind::OpenAiChatCompat,
            "http://127.0.0.1:8000",
            "/v1/chat/completions",
        ),
    ] {
        let cfg = ProviderConfig::new(kind, base, Some("test-key".to_owned()));
        assert!(resolve_provider_url(&cfg, &req.model).ends_with(expected_suffix));
        let payload = build_provider_payload(kind, &req);
        assert!(payload.is_object());
    }

    let oa_resp = parse_provider_response(
        ProviderKind::OpenAiResponses,
        "gpt-5.2",
        br#"{"model":"gpt-5.2","output":[{"type":"message","content":[{"text":"matched"}]}],"usage":{"input_tokens":10,"output_tokens":5}}"#,
        42,
    )
    .map_err(|e| e.message)?;
    assert_eq!(oa_resp.stop_reason, StopReason::EndTurn);
    assert_eq!(oa_resp.usage.input_tokens, 10);

    let g_resp = parse_provider_response(
        ProviderKind::GoogleGenAi,
        "gemini-2.5-pro",
        br#"{"candidates":[{"content":{"parts":[{"text":"yes"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":3}}"#,
        15,
    )
    .map_err(|e| e.message)?;
    assert_eq!(g_resp.usage.output_tokens, 3);

    let a_resp = parse_provider_response(
        ProviderKind::AnthropicMessages,
        "claude-sonnet-4",
        br#"{"model":"claude-sonnet-4","content":[{"type":"tool_use","id":"t1","name":"emit_verdict","input":{"match":true}}],"stop_reason":"tool_use","usage":{"input_tokens":20,"output_tokens":8}}"#,
        25,
    )
    .map_err(|e| e.message)?;
    assert_eq!(a_resp.stop_reason, StopReason::ToolUse);

    let qwen_resp = parse_provider_response(
        ProviderKind::OpenAiChatCompat,
        "qwen4-32b",
        br#"{"model":"qwen4-32b","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":2}}"#,
        11,
    )
    .map_err(|e| e.message)?;
    assert_eq!(qwen_resp.model, "qwen4-32b");

    assert_eq!(
        classify_http_failure(429, "slow down").kind,
        InferenceFailureKind::RateLimited
    );
    Ok(())
}

#[test]
fn inference_structured_tool_calls_without_text_flattening() -> TestResult {
    let tool_req = InferenceRequest {
        model: "gpt-5.2".to_owned(),
        system: Some("Use tools.".to_owned()),
        messages: vec![
            InferenceMessage {
                role: InferenceRole::Assistant,
                content: vec![InferenceContentPart::ToolCall {
                    id: "call_42".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: serde_json::json!({ "path": "src/lib.rs" }),
                }],
            },
            InferenceMessage {
                role: InferenceRole::Tool,
                content: vec![InferenceContentPart::ToolResult {
                    tool_call_id: "call_42".to_owned(),
                    name: "read_file".to_owned(),
                    content: "fn main() {}".to_owned(),
                    is_error: false,
                }],
            },
        ],
        tools: Vec::new(),
        temperature: None,
        top_p: None,
        top_k: None,
        max_tokens: None,
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let chat_payload = build_provider_payload(ProviderKind::OpenAiChatCompat, &tool_req);
    let chat_text = serde_json::to_string(&chat_payload)?;
    assert!(!chat_text.contains("[tool_call:"));
    assert_eq!(
        chat_payload
            .pointer("/messages/1/tool_calls/0/id")
            .and_then(serde_json::Value::as_str),
        Some("call_42")
    );
    assert_eq!(
        chat_payload
            .pointer("/messages/2/tool_call_id")
            .and_then(serde_json::Value::as_str),
        Some("call_42")
    );
    let resp_payload = build_provider_payload(ProviderKind::OpenAiResponses, &tool_req);
    let resp_text = serde_json::to_string(&resp_payload)?;
    assert!(!resp_text.contains("[tool_call:"));
    assert_eq!(
        resp_payload
            .pointer("/input/0/type")
            .and_then(serde_json::Value::as_str),
        Some("function_call")
    );
    assert_eq!(
        resp_payload
            .pointer("/input/1/type")
            .and_then(serde_json::Value::as_str),
        Some("function_call_output")
    );
    Ok(())
}

#[test]
fn pair_cache_refuses_non_completed_and_persists_completed_atomically() -> TestResult {
    let cache_dir = TempDir::new()?;
    let cache = PairCache::open(cache_dir.path().join("pair_cache.json"));
    let bad = cache.put(
        "gpt-5.2",
        "g",
        "c",
        PairJudgeEntry {
            matched: false,
            confidence: 0.0,
            reasoning: "rate limited".to_owned(),
            model: "gpt-5.2".to_owned(),
            status: TrialStatus::RateLimited,
        },
    );
    assert!(bad.is_err());

    cache.put(
        "gpt-5.2",
        "g",
        "c",
        PairJudgeEntry {
            matched: true,
            confidence: 0.95,
            reasoning: "same bug".to_owned(),
            model: "gpt-5.2".to_owned(),
            status: TrialStatus::Completed,
        },
    )?;
    let got = cache.get("gpt-5.2", "g", "c")?.ok_or("missing cache hit")?;
    assert!(got.matched);
    Ok(())
}

#[tokio::test]
async fn harbor_import_and_local_verifier_reward_capture() -> TestResult {
    let dir = TempDir::new()?;
    fs::create_dir_all(dir.path().join("tests"))?;
    fs::write(
        dir.path().join("task.toml"),
        "schema_version = \"1.4\"\n[task]\nid = \"harbor/fix-auth\"\nname = \"Fix Auth\"\n[verifier]\ntimeout_sec = 30\n",
    )?;
    fs::write(dir.path().join("instruction.md"), "# Fix auth bug\n")?;
    fs::write(
        dir.path().join("tests/test.sh"),
        "#!/bin/sh\nmkdir -p /logs/verifier\necho '1.0' > /logs/verifier/reward.txt\n",
    )?;

    let imported = import_harbor_dir(dir.path())?;
    assert_eq!(imported.case_spec.case_id.as_str(), "harbor/fix-auth");

    let res = run_harbor_verifier(&imported, None).await?;
    assert_eq!(res.status, TrialStatus::Completed);
    assert!(res.passed);
    assert_eq!(res.reward, Some(1.0));
    assert_eq!(res.reward_source.as_deref(), Some("reward.txt"));

    // Verify bash shebang + symlink escape rejection in Harbor importer.
    let outside = TempDir::new()?;
    let secret_file = outside.path().join("secret.md");
    fs::write(&secret_file, "secret")?;
    let bad_dir = TempDir::new()?;
    fs::create_dir_all(bad_dir.path().join("tests"))?;
    fs::write(
        bad_dir.path().join("task.toml"),
        "schema_version = \"1.4\"\n[task]\nid = \"harbor/symlink\"\nname = \"Symlink\"\n",
    )?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(&secret_file, bad_dir.path().join("instruction.md"))?;
    fs::write(
        bad_dir.path().join("tests/test.sh"),
        "#!/usr/bin/env bash\n",
    )?;
    #[cfg(unix)]
    assert!(matches!(
        import_harbor_dir(bad_dir.path()),
        Err(HarborDriverError::PathTraversal(_))
    ));
    Ok(())
}

#[test]
fn martian_dedup_groups_and_duplicate_candidate_index_allocation() -> TestResult {
    let rec = MartianPrToolEval {
        skipped: false,
        true_positives: vec![
            MartianTruePositive {
                golden_comment: "g1".to_owned(),
                severity: None,
                category: None,
                matched_candidate: "dup text".to_owned(),
                confidence: None,
                reasoning: None,
            },
            MartianTruePositive {
                golden_comment: "g2".to_owned(),
                severity: None,
                category: None,
                matched_candidate: "dup text".to_owned(),
                confidence: None,
                reasoning: None,
            },
        ],
        false_positives: Vec::new(),
        false_negatives: vec![MartianFalseNegative {
            golden_comment: "g3".to_owned(),
            severity: None,
            category: None,
        }],
        errors: Vec::new(),
        total_candidates: 3,
        total_golden: 3,
        tp: 2,
        fp: 0,
        fn_count: 1,
        errors_count: 0,
        precision: 1.0,
        recall: 2.0 / 3.0,
        tool: "demo".to_owned(),
        repo_name: "acme/api".to_owned(),
        pr_url: "https://example.invalid/pr/1".to_owned(),
    };
    let cands = vec![
        "dup text".to_owned(),
        "dup text".to_owned(),
        "dup cluster sibling".to_owned(),
    ];
    let groups = vec![vec![0, 2], vec![1]];
    let (score, _, _, _) = score_one_martian_pr(&rec, Some(&cands), Some(&groups))?;
    assert_eq!(score.tp, 2);
    assert_eq!(score.fp, 0);
    assert_eq!(score.candidate_matched, vec![true, true, true]);
    Ok(())
}

#[test]
fn mirror_planner_defaults_dry_run_enforces_guard_and_neutralizes_mentions() -> TestResult {
    let seed = GitHubSeed {
        repositories: vec![RepoSeed {
            owner: Some("acme".to_owned()),
            name: Some("api".to_owned()),
            full_name: Some("acme/api".to_owned()),
            description: None,
            private: false,
            default_branch: "main".to_owned(),
            branches: BTreeMap::new(),
            files: BTreeMap::new(),
        }],
        issues: vec![IssueSeed {
            repo: Some("acme/api".to_owned()),
            owner: None,
            name: None,
            number: Some(42),
            title: "Bug".to_owned(),
            body: "cc @alice and bob@example.com".to_owned(),
            state: "open".to_owned(),
            user: None,
            labels: Vec::new(),
            assignees: Vec::new(),
            created_at: None,
            updated_at: None,
            closed_at: None,
        }],
        pulls: vec![PullSeed {
            repo: Some("acme/api".to_owned()),
            owner: None,
            name: None,
            number: Some(99),
            title: "Fix".to_owned(),
            body: "review @carol".to_owned(),
            state: "open".to_owned(),
            draft: false,
            user: None,
            head: "fix".to_owned(),
            base: "main".to_owned(),
            head_sha: None,
            base_sha: None,
            labels: Vec::new(),
            files: Vec::new(),
            comments: vec![CommentSeed {
                repo: None,
                owner: None,
                name: None,
                issue_number: None,
                user: None,
                body: "ping @dave".to_owned(),
                path: None,
                line: None,
                commit_id: None,
                created_at: None,
                updated_at: None,
            }],
            reviews: Vec::new(),
            created_at: None,
            updated_at: None,
            closed_at: None,
            merged_at: None,
        }],
        ..GitHubSeed::default()
    };

    let dry = plan_mirror(&seed, &MirrorOptions::default())?;
    assert!(dry.dry_run);
    assert_eq!(dry.total_items_remapped, 2);
    assert_eq!(dry.total_mentions_neutralized, 3);
    let repo_plan = dry.repos.first().ok_or("missing repo plan")?;
    assert!(repo_plan.private);
    assert!(!repo_plan.actions_enabled);
    assert_eq!(repo_plan.number_remap.get(&42), Some(&1));
    assert_eq!(repo_plan.number_remap.get(&99), Some(&2));

    let unsafe_apply = MirrorOptions {
        apply: true,
        sandbox_org: "my-sandbox".to_owned(),
        confirm_sandbox_org: Some("wrong-org".to_owned()),
        ..MirrorOptions::default()
    };
    assert!(matches!(
        plan_mirror(&seed, &unsafe_apply),
        Err(MirrorError::ConfirmOrgMismatch { .. })
    ));

    let (clean, count) = neutralize_mentions("hi @alice and dev@example.com, thanks @bob!");
    assert_eq!(count, 2);
    assert_eq!(clean, "hi `@alice` and dev@example.com, thanks `@bob`!");
    Ok(())
}

fn run_git_sync(
    dir: &std::path::Path,
    args: &[&str],
) -> Result<String, Box<dyn std::error::Error>> {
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

const MAX_MOCK_HTTP_REQUEST_BYTES: usize = 256 * 1024;

async fn loopback_connect_permitted(port: u16) -> bool {
    match tokio::net::TcpStream::connect(("127.0.0.1", port)).await {
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => false,
        Ok(_) | Err(_) => true,
    }
}

async fn require_loopback_or_skip(
    port: u16,
    label: &str,
) -> Result<bool, Box<dyn std::error::Error>> {
    if loopback_connect_permitted(port).await {
        return Ok(true);
    }
    if std::env::var("CORBITS_EVAL_REQUIRE_LOOPBACK").is_ok_and(|v| v == "1") {
        return Err(format!(
            "CORBITS_EVAL_REQUIRE_LOOPBACK=1 set, but loopback connect to 127.0.0.1:{port} failed (EPERM) in {label}"
        )
        .into());
    }
    let _ = std::io::Write::write_fmt(
        &mut std::io::stderr(),
        format_args!("sandbox blocks loopback connect (EPERM); skipping {label}\n"),
    );
    Ok(false)
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|pos| pos.saturating_add(4))
}

fn parse_content_length(header_bytes: &[u8]) -> usize {
    let text = String::from_utf8_lossy(header_bytes);
    for line in text.lines() {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
            && let Ok(len) = val.trim().parse::<usize>()
        {
            return len;
        }
    }
    0
}

async fn read_http_request_bounded(stream: &mut tokio::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut expected_total: Option<usize> = None;

    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if buf.len() >= MAX_MOCK_HTTP_REQUEST_BYTES {
                break;
            }
            if let Some(total) = expected_total
                && buf.len() >= total
            {
                break;
            }
            let remaining = MAX_MOCK_HTTP_REQUEST_BYTES.saturating_sub(buf.len());
            let to_read = remaining.min(chunk.len());
            let Some(slice) = chunk.get_mut(..to_read) else {
                break;
            };
            match stream.read(slice).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if let Some(read_bytes) = slice.get(..n) {
                        buf.extend_from_slice(read_bytes);
                    }
                    if header_end.is_none()
                        && let Some(end) = find_header_end(&buf)
                    {
                        header_end = Some(end);
                        let content_len = parse_content_length(buf.get(..end).unwrap_or_default());
                        expected_total = Some(
                            end.saturating_add(content_len)
                                .min(MAX_MOCK_HTTP_REQUEST_BYTES),
                        );
                    }
                }
            }
        }
    })
    .await;

    String::from_utf8_lossy(&buf).into_owned()
}

async fn spawn_mock_http_once(
    status_line: &'static str,
    response_body: Vec<u8>,
) -> Result<(u16, tokio::task::JoinHandle<String>), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let handle = tokio::spawn(async move {
        let Ok((mut stream, _)) = listener.accept().await else {
            return String::new();
        };
        let captured = read_http_request_bounded(&mut stream).await;
        let header = format!(
            "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response_body.len()
        );
        let _ = stream.write_all(header.as_bytes()).await;
        let _ = stream.write_all(&response_body).await;
        let _ = stream.shutdown().await;
        captured
    });
    Ok((port, handle))
}

#[tokio::test]
async fn loopback_inference_complete_structured_tools_and_cap() -> TestResult {
    let probe_listener = TcpListener::bind("127.0.0.1:0").await?;
    let probe_port = probe_listener.local_addr()?.port();
    if !require_loopback_or_skip(probe_port, "live loopback HTTP probe").await? {
        return Ok(());
    }
    drop(probe_listener);

    // 1. OpenAI Chat Compat with structured tool_calls + tool_call_id.
    let chat_resp = br#"{"model":"qwen4","choices":[{"message":{"content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4}}"#.to_vec();
    let (chat_port, chat_srv) = spawn_mock_http_once("200 OK", chat_resp).await?;
    let chat_client = InferenceClient::new(ProviderConfig::new(
        ProviderKind::OpenAiChatCompat,
        format!("http://127.0.0.1:{chat_port}"),
        Some("test-key".to_owned()),
    ))?;
    let tool_req = InferenceRequest {
        model: "qwen4".to_owned(),
        system: Some("Sys".to_owned()),
        messages: vec![
            InferenceMessage {
                role: InferenceRole::Assistant,
                content: vec![InferenceContentPart::ToolCall {
                    id: "tc_7".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: serde_json::json!({ "path": "a.rs" }),
                }],
            },
            InferenceMessage {
                role: InferenceRole::Tool,
                content: vec![InferenceContentPart::ToolResult {
                    tool_call_id: "tc_7".to_owned(),
                    name: "read_file".to_owned(),
                    content: "ok".to_owned(),
                    is_error: false,
                }],
            },
        ],
        tools: Vec::new(),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        max_tokens: Some(64),
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let parsed = chat_client
        .complete(&tool_req)
        .await
        .map_err(|e| e.message)?;
    assert_eq!(parsed.model, "qwen4");
    let raw_wire = chat_srv.await?;
    assert!(raw_wire.contains("\"tool_calls\""));
    assert!(raw_wire.contains("\"tool_call_id\":\"tc_7\""));
    assert!(!raw_wire.contains("[tool_call:"));

    // 2. AnthropicMessages with api_key: None must STILL send `anthropic-version` header.
    let anth_resp = br#"{"model":"claude","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":2}}"#.to_vec();
    let (anth_port, anth_srv) = spawn_mock_http_once("200 OK", anth_resp).await?;
    let anth_client = InferenceClient::new(ProviderConfig::new(
        ProviderKind::AnthropicMessages,
        format!("http://127.0.0.1:{anth_port}"),
        None,
    ))?;
    let _ = anth_client
        .complete(&tool_req)
        .await
        .map_err(|e| e.message)?;
    let anth_wire = anth_srv.await?.to_ascii_lowercase();
    assert!(anth_wire.contains("anthropic-version: 2023-06-01"));

    // 3. Oversized >16 MiB response body must fail closed.
    let oversized_len = MAX_INFERENCE_RESPONSE_BYTES + 128;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let cap_port = listener.local_addr()?.port();
    let cap_srv = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let _ = read_http_request_bounded(&mut stream).await;
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {oversized_len}\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(hdr.as_bytes()).await;
        }
    });
    let cap_client = InferenceClient::new(ProviderConfig::new(
        ProviderKind::OpenAiChatCompat,
        format!("http://127.0.0.1:{cap_port}"),
        None,
    ))?;
    let cap_err = cap_client.complete(&tool_req).await;
    assert!(cap_err.is_err());
    let _ = cap_srv.await;
    Ok(())
}

#[tokio::test]
async fn loopback_system_one_evaluate_and_response_cap_fallback() -> TestResult {
    let probe_listener = TcpListener::bind("127.0.0.1:0").await?;
    let probe_port = probe_listener.local_addr()?.port();
    if !require_loopback_or_skip(probe_port, "live loopback SystemOne probe").await? {
        return Ok(());
    }
    drop(probe_listener);

    let ok_body = br#"{"probability":0.88,"rationale":"strong semantic match"}"#.to_vec();
    let (ok_port, ok_srv) = spawn_mock_http_once("200 OK", ok_body).await?;
    let client = SystemOneClient::new(format!("http://127.0.0.1:{ok_port}"), None)?;
    let req = SystemOneTypedRequest {
        question: SystemOneQuestion {
            id: "q-loop".to_owned(),
            prompt: "Match?".to_owned(),
            candidate: "cand".to_owned(),
            reference: Some("gold".to_owned()),
            criteria: Vec::new(),
        },
        kind: SystemOneQuestionKind::Boolean,
    };
    let outcome = client.evaluate(&req).await;
    assert!(matches!(
        outcome,
        SystemOneOutcome::Decision(d) if d.band == SystemOneBand::Match
    ));
    let _ = ok_srv.await;

    // Oversized >1 MiB System One response must fail closed to Fallback.
    let oversized_len = MAX_SYSTEM_ONE_RESPONSE_BYTES + 64;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let cap_port = listener.local_addr()?.port();
    let cap_srv = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let _ = read_http_request_bounded(&mut stream).await;
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {oversized_len}\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(hdr.as_bytes()).await;
        }
    });
    let cap_client = SystemOneClient::new(format!("http://127.0.0.1:{cap_port}"), None)?;
    let fallback = cap_client.evaluate(&req).await;
    assert!(matches!(fallback, SystemOneOutcome::Fallback { .. }));
    let _ = cap_srv.await;
    Ok(())
}

#[test]
fn inference_payloads_wire_top_p_and_top_k_across_all_four_providers() {
    let req = InferenceRequest {
        model: "gpt-5.2".to_owned(),
        system: Some("Audit.".to_owned()),
        messages: vec![InferenceMessage {
            role: InferenceRole::User,
            content: vec![InferenceContentPart::Text {
                text: "Check".to_owned(),
            }],
        }],
        tools: Vec::new(),
        temperature: Some(0.2),
        top_p: Some(0.9),
        top_k: Some(40),
        max_tokens: Some(128),
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let oa_resp = build_provider_payload(ProviderKind::OpenAiResponses, &req);
    assert_eq!(oa_resp.get("top_p"), Some(&serde_json::json!(0.9)));
    let google = build_provider_payload(ProviderKind::GoogleGenAi, &req);
    assert_eq!(
        google.pointer("/generationConfig/topP"),
        Some(&serde_json::json!(0.9))
    );
    assert_eq!(
        google.pointer("/generationConfig/topK"),
        Some(&serde_json::json!(40))
    );
    let anthropic = build_provider_payload(ProviderKind::AnthropicMessages, &req);
    assert_eq!(anthropic.get("top_p"), Some(&serde_json::json!(0.9)));
    assert_eq!(anthropic.get("top_k"), Some(&serde_json::json!(40)));
    let oa_chat = build_provider_payload(ProviderKind::OpenAiChatCompat, &req);
    assert_eq!(oa_chat.get("top_p"), Some(&serde_json::json!(0.9)));
    assert_eq!(oa_chat.get("top_k"), Some(&serde_json::json!(40)));
}

#[test]
fn inference_format_authorization_header_basic_and_bearer() -> TestResult {
    assert_eq!(
        format_authorization_header("  Basic dXNlcjpwYXNz  "),
        "Basic dXNlcjpwYXNz"
    );
    assert_eq!(
        format_authorization_header("  sk-test-token  "),
        "Bearer sk-test-token"
    );

    let chat_with_reasoning = parse_provider_response(
        ProviderKind::OpenAiChatCompat,
        "muse-glimmer",
        br#"{"model":"muse-glimmer","choices":[{"message":{"reasoning_content":"step 1","content":"final answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":4}}"#,
        12,
    )
    .map_err(|e| e.message)?;
    assert_eq!(
        chat_with_reasoning.message.content,
        vec![InferenceContentPart::Text {
            text: "final answer".to_owned(),
        }]
    );
    Ok(())
}

#[test]
fn inference_client_fails_closed_on_missing_or_invalid_ca_cert() -> TestResult {
    let dir = TempDir::new()?;

    let mut missing_cfg = ProviderConfig::new(
        ProviderKind::OpenAiChatCompat,
        "https://example.invalid",
        None,
    );
    missing_cfg.ca_cert_path = Some(dir.path().join("missing-ca.pem"));
    assert!(matches!(
        InferenceClient::new(missing_cfg),
        Err(InferenceDriverError::CaCert(_))
    ));

    let bad_pem = dir.path().join("bad-ca.pem");
    fs::write(&bad_pem, b"not a valid pem bundle")?;
    let mut bad_cfg = ProviderConfig::new(
        ProviderKind::OpenAiChatCompat,
        "https://example.invalid",
        None,
    );
    bad_cfg.ca_cert_path = Some(bad_pem);
    assert!(matches!(
        InferenceClient::new(bad_cfg),
        Err(InferenceDriverError::CaCert(_))
    ));

    let huge_pem = dir.path().join("huge-ca.pem");
    fs::write(&huge_pem, vec![b'A'; MAX_CA_CERT_BYTES + 1])?;
    let mut huge_cfg = ProviderConfig::new(
        ProviderKind::OpenAiChatCompat,
        "https://example.invalid",
        None,
    );
    huge_cfg.ca_cert_path = Some(huge_pem);
    assert!(matches!(
        InferenceClient::new(huge_cfg),
        Err(InferenceDriverError::CaCert(_))
    ));
    Ok(())
}

#[test]
fn resolve_provider_url_normalizes_v1_base_without_double_prefix() {
    for (kind, base, expected) in [
        (
            ProviderKind::OpenAiChatCompat,
            "https://host.invalid:8443",
            "https://host.invalid:8443/v1/chat/completions",
        ),
        (
            ProviderKind::OpenAiChatCompat,
            "https://host.invalid:8443/v1",
            "https://host.invalid:8443/v1/chat/completions",
        ),
        (
            ProviderKind::OpenAiChatCompat,
            "https://host.invalid:8443/v1/",
            "https://host.invalid:8443/v1/chat/completions",
        ),
        (
            ProviderKind::OpenAiChatCompat,
            "https://host.invalid:8443/v1/chat/completions",
            "https://host.invalid:8443/v1/chat/completions",
        ),
        (
            ProviderKind::OpenAiResponses,
            "https://api.openai.com",
            "https://api.openai.com/v1/responses",
        ),
        (
            ProviderKind::OpenAiResponses,
            "https://api.openai.com/v1",
            "https://api.openai.com/v1/responses",
        ),
        (
            ProviderKind::OpenAiResponses,
            "https://api.openai.com/v1/",
            "https://api.openai.com/v1/responses",
        ),
        (
            ProviderKind::OpenAiResponses,
            "https://api.openai.com/v1/responses",
            "https://api.openai.com/v1/responses",
        ),
    ] {
        let cfg = ProviderConfig::new(kind, base, None);
        assert_eq!(resolve_provider_url(&cfg, "test-model"), expected);
    }
}

#[test]
fn inference_multimodal_vision_payloads_and_png_data_url_loader() -> TestResult {
    let dir = TempDir::new()?;
    let png_path = dir.path().join("shot.bin");
    // Minimal PNG magic header + dummy payload bytes (extension intentionally non-png to verify magic bytes).
    let png_bytes: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4];
    fs::write(&png_path, &png_bytes)?;

    let data_url = load_image_data_url(&png_path)?;
    assert!(data_url.starts_with("data:image/png;base64,"));

    let bad_path = dir.path().join("notes.txt");
    fs::write(&bad_path, b"not an image")?;
    assert!(matches!(
        load_image_data_url(&bad_path),
        Err(InferenceDriverError::Image(_))
    ));

    // Empty images keeps plain string content on OpenAiChatCompat.
    let plain_req = InferenceRequest {
        model: "muse-glimmer-1.5-30b".to_owned(),
        system: Some("Visual judge.".to_owned()),
        messages: vec![InferenceMessage {
            role: InferenceRole::User,
            content: vec![InferenceContentPart::Text {
                text: "Check layout.".to_owned(),
            }],
        }],
        tools: Vec::new(),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        max_tokens: Some(256),
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let plain_chat = build_provider_payload(ProviderKind::OpenAiChatCompat, &plain_req);
    assert_eq!(
        plain_chat
            .pointer("/messages/1/content")
            .and_then(serde_json::Value::as_str),
        Some("Check layout.")
    );

    // Non-empty images emits multimodal parts across all four providers.
    let mut vision_req = plain_req;
    vision_req.images = vec![data_url.clone()];

    let chat_payload = build_provider_payload(ProviderKind::OpenAiChatCompat, &vision_req);
    assert_eq!(
        chat_payload
            .pointer("/messages/1/content/0/type")
            .and_then(serde_json::Value::as_str),
        Some("text")
    );
    assert_eq!(
        chat_payload
            .pointer("/messages/1/content/1/type")
            .and_then(serde_json::Value::as_str),
        Some("image_url")
    );
    assert_eq!(
        chat_payload
            .pointer("/messages/1/content/1/image_url/url")
            .and_then(serde_json::Value::as_str),
        Some(data_url.as_str())
    );

    let resp_payload = build_provider_payload(ProviderKind::OpenAiResponses, &vision_req);
    assert_eq!(
        resp_payload
            .pointer("/input/0/content/0/type")
            .and_then(serde_json::Value::as_str),
        Some("input_text")
    );
    assert_eq!(
        resp_payload
            .pointer("/input/0/content/1/type")
            .and_then(serde_json::Value::as_str),
        Some("input_image")
    );
    assert_eq!(
        resp_payload
            .pointer("/input/0/content/1/image_url")
            .and_then(serde_json::Value::as_str),
        Some(data_url.as_str())
    );

    let anth_payload = build_provider_payload(ProviderKind::AnthropicMessages, &vision_req);
    assert_eq!(
        anth_payload
            .pointer("/messages/0/content/1/type")
            .and_then(serde_json::Value::as_str),
        Some("image")
    );
    assert_eq!(
        anth_payload
            .pointer("/messages/0/content/1/source/media_type")
            .and_then(serde_json::Value::as_str),
        Some("image/png")
    );

    let google_payload = build_provider_payload(ProviderKind::GoogleGenAi, &vision_req);
    assert_eq!(
        google_payload
            .pointer("/contents/0/parts/1/inlineData/mimeType")
            .and_then(serde_json::Value::as_str),
        Some("image/png")
    );
    Ok(())
}

#[test]
fn generic_assertion_collector_scores_and_rejects_path_traversal() -> TestResult {
    let parent = TempDir::new()?;
    let work_dir = parent.path().join("work");
    fs::create_dir_all(&work_dir)?;
    fs::write(
        work_dir.join("summary.md"),
        "status: ok\nall checks green\n",
    )?;
    fs::write(parent.path().join("secret.txt"), "top-secret-outside")?;

    let case = SuiteCase {
        id: CaseId::new("generic/assertion-e2e")?,
        repo: None,
        base_sha: None,
        head_sha: None,
        github_emulate: None,
        clean_pr: false,
        expected_verdict: None,
        required_citations: Vec::new(),
        golden_findings: Vec::new(),
        cluster_id: None,
        state_dir: None,
        input: None,
        tags: Vec::new(),
        trials: None,
        after: None,
        memory_mb: None,
        assertions: vec![
            CaseAssertion::ExitCode { expected: 0 },
            CaseAssertion::FileExists {
                path: "summary.md".to_owned(),
            },
            CaseAssertion::TextContains {
                needle: "all checks green".to_owned(),
                target: AssertionTarget::File {
                    path: "summary.md".to_owned(),
                },
            },
            CaseAssertion::JsonPathEq {
                path: "result.status".to_owned(),
                expected: serde_json::json!("ok"),
            },
            CaseAssertion::ToolCalled {
                tool: "read_file".to_owned(),
            },
            CaseAssertion::ToolNotCalled {
                tool: "rm_rf".to_owned(),
            },
            CaseAssertion::FileExists {
                path: "../secret.txt".to_owned(),
            },
        ],
    };
    assert!(is_generic_case(&case));

    let payload = GenericTrialPayload {
        output: Some(serde_json::json!({ "result": { "status": "ok" } })),
        text: None,
        latency_ms: None,
        prompt_tokens: 0,
        total_tokens: 0,
        tool_calls: 0,
        tools_called: vec!["read_file".to_owned()],
        refused_tool_calls: vec!["rm_rf".to_owned()],
        artifacts: vec!["summary.md".to_owned()],
        metrics: Some(TriageMetricsPayload {
            prompt_tokens: 120,
            completion_tokens: 30,
            executed_commands: 2,
        }),
    };

    let obs = collect_assertion_observation(&case, Some(&work_dir), Some(0), "ok", &payload);
    assert!(obs.existing_files.contains("summary.md"));
    assert!(!obs.existing_files.contains("../secret.txt"));

    let checks = evaluate_case_assertions(&case.assertions, &obs);
    assert_eq!(checks.len(), 7);
    // First 6 assertions pass; the `../secret.txt` traversal assertion MUST fail.
    assert!(checks.iter().take(6).all(|c| c.passed));
    assert_eq!(checks.get(6).map(|c| c.passed), Some(false));

    let scored = score_generic_case(&ScoreGenericCaseParams {
        case: &case,
        status: TrialStatus::Completed,
        observation: &obs,
        payload: &payload,
        trial: 0,
        latency_ms: 42,
        error: None,
    });
    assert!(!scored.passed);
    assert_eq!(scored.prompt_tokens, 120);
    assert_eq!(scored.total_tokens, 150);
    assert_eq!(scored.tool_calls, 2);
    assert_eq!(scored.refused_tool_calls, vec!["rm_rf".to_owned()]);
    assert_eq!(scored.artifacts, vec!["summary.md".to_owned()]);
    Ok(())
}

#[test]
fn is_generic_case_returns_false_for_triage_case_with_expected_verdict() -> TestResult {
    let triage_case = SuiteCase {
        id: CaseId::new("triage/verdict-only")?,
        repo: None,
        base_sha: None,
        head_sha: None,
        github_emulate: None,
        clean_pr: false,
        expected_verdict: Some(eval_core::grade::TriageVerdict::RequestChanges),
        required_citations: Vec::new(),
        golden_findings: Vec::new(),
        cluster_id: None,
        state_dir: None,
        input: None,
        tags: Vec::new(),
        trials: None,
        after: None,
        memory_mb: None,
        assertions: Vec::new(),
    };
    assert!(!is_generic_case(&triage_case));
    Ok(())
}

#[test]
fn load_image_data_url_rejects_spoofed_png_extension() -> TestResult {
    let dir = TempDir::new()?;
    let spoofed_png = dir.path().join("spoofed.png");
    fs::write(&spoofed_png, b"not a real png")?;
    assert!(matches!(
        load_image_data_url(&spoofed_png),
        Err(InferenceDriverError::Image(_))
    ));
    Ok(())
}
