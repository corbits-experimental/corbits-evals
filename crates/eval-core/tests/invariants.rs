//! High-signal invariant tests for `eval-core`.

use std::collections::BTreeMap;

use eval_core::blend::{
    BlendError, BlendInput, MinGate, ParetoFrontier, SliceRollup, WeightedAverage, blend_inputs,
};
use eval_core::clean::{CleanOptions, clean_run_log, redact_text};
use eval_core::export::{
    CEVAL_TOKEN_PREFIX, ExportError, MAX_CEVAL_TOKEN_BYTES, compile_static_eval,
    decode_ceval_token, encode_ceval_token,
};
use eval_core::grade::{
    ClusterObservation, Finding, MatchEdge, RegressionBudget, TriageVerdict, TrialOutcome,
    TrialStatus, check_anchor_hit, check_clean_pr, check_collateral_damage, check_context_citation,
    check_verdict, clustered_standard_error, evaluate_regression_budget, pass_at_k, pass_pow_k,
    score_findings_indexed,
};
use eval_core::harbor::{HarborError, parse_harbor_toml};
use eval_core::keys::{
    CaseId, ContentHash, PluginId, RunId, SetupHash, StepSeq, sha256_bytes, sha256_parts,
};
use eval_core::label::{LabelRule, default_label_rules, label_run};
use eval_core::otel::{IngestOptions, TraceFormat, ingest_trace};
use eval_core::protocol::{
    CheckRecord, InferenceContentPart, InferenceMessage, InferenceParams, InferenceRequest,
    InferenceResponse, InferenceRole, InferenceUsage, LogEntry, LogEvent, LogStore as _,
    MemoryLogStore, ModelOutcome, ReduceError, RunFinishStatus, RunLog, RunPhase, StopReason,
    SystemOneBand, SystemOneDecision, ToolSpec, classify_system_one, replay,
};
use eval_core::waterfall::{
    ForkMode, ForkSpec, Override, Setup, SweepAxis, SweepPlan, TurnDiffOp, WaterfallError,
    apply_overrides, diff_runs, expand_sweep_cells, load_and_prepare_prefix,
    validate_inference_params, verify_prefix_replay,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn sample_tool(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_owned(),
        description: format!("Tool {name}"),
        input_schema: serde_json::json!({ "type": "object" }),
    }
}

fn sample_model_pair(tool_name: &str, cost_micros: u64) -> (InferenceRequest, InferenceResponse) {
    let req = InferenceRequest {
        model: "gemini-2.5-pro".to_owned(),
        system: Some("Review carefully.".to_owned()),
        messages: vec![InferenceMessage {
            role: InferenceRole::User,
            content: vec![InferenceContentPart::Text {
                text: "Inspect PR #42".to_owned(),
            }],
        }],
        tools: vec![sample_tool(tool_name)],
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        max_tokens: Some(1024),
        images: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let resp = InferenceResponse {
        model: "gemini-2.5-pro".to_owned(),
        message: InferenceMessage {
            role: InferenceRole::Assistant,
            content: vec![InferenceContentPart::ToolCall {
                id: "tc-1".to_owned(),
                name: tool_name.to_owned(),
                arguments: serde_json::json!({ "path": "src/lib.rs" }),
            }],
        },
        stop_reason: StopReason::ToolUse,
        usage: InferenceUsage {
            input_tokens: 120,
            output_tokens: 40,
            cached_input_tokens: 60,
        },
        latency_ms: 250,
        cost_micros,
    };
    (req, resp)
}

const fn entry(seq: u64, event: LogEvent) -> LogEntry {
    LogEntry {
        seq: StepSeq::new(seq),
        event,
    }
}

fn sample_run_entries(
    run_id: &RunId,
    tool_name: &str,
    final_tool_arg: &str,
    verdict: &str,
    world_seed: &[u8],
    cost_micros: u64,
) -> Result<Vec<LogEntry>, Box<dyn std::error::Error>> {
    let (req, resp) = sample_model_pair(tool_name, cost_micros);
    Ok(vec![
        entry(
            0,
            LogEvent::RunStarted {
                run_id: run_id.clone(),
                case_id: CaseId::new("triage/pr-42")?,
                setup_hash: SetupHash::new(sha256_bytes(b"setup-v1")),
                director_hash: sha256_bytes(b"director-v1"),
                parent_run: None,
                fork_after_step: None,
                fork_mode: None,
                prefix_rewritten: false,
                projected_prefix_end_seq: None,
                overrides: Vec::new(),
            },
        ),
        entry(
            1,
            LogEvent::ClockRead {
                call_id: "clk-1".to_owned(),
                unix_ms: 1_767_225_600_000,
            },
        ),
        entry(
            2,
            LogEvent::RandomDrawn {
                call_id: "rng-1".to_owned(),
                bytes_hex: "deadbeef".to_owned(),
            },
        ),
        entry(
            3,
            LogEvent::ModelCalled {
                call_id: "m-1".to_owned(),
                request: req,
            },
        ),
        entry(
            4,
            LogEvent::ModelReplied {
                call_id: "m-1".to_owned(),
                outcome: ModelOutcome::Ok { response: resp },
            },
        ),
        entry(
            5,
            LogEvent::ToolCalled {
                call_id: "tc-1".to_owned(),
                tool_name: tool_name.to_owned(),
                arguments: serde_json::json!({ "path": "src/lib.rs" }),
            },
        ),
        entry(
            6,
            LogEvent::ToolReplied {
                call_id: "tc-1".to_owned(),
                tool_name: tool_name.to_owned(),
                output: serde_json::json!({ "ok": true }),
                is_error: false,
            },
        ),
        entry(
            7,
            LogEvent::ToolCalled {
                call_id: "tc-2".to_owned(),
                tool_name: tool_name.to_owned(),
                arguments: serde_json::json!({ "path": final_tool_arg }),
            },
        ),
        entry(
            8,
            LogEvent::ToolReplied {
                call_id: "tc-2".to_owned(),
                tool_name: tool_name.to_owned(),
                output: serde_json::json!({ "done": true }),
                is_error: false,
            },
        ),
        entry(
            9,
            LogEvent::CheckEvaluated {
                check_name: "verdict".to_owned(),
                passed: true,
                score: Some(1.0),
                detail: verdict.to_owned(),
            },
        ),
        entry(
            10,
            LogEvent::RunFinished {
                status: RunFinishStatus::Completed,
                final_world_hash: Some(sha256_bytes(world_seed)),
                summary: verdict.to_owned(),
            },
        ),
    ])
}

#[test]
fn keys_framing_and_validation() {
    assert_ne!(sha256_parts(&[b"ab", b"c"]), sha256_parts(&[b"a", b"bc"]));
    assert_ne!(sha256_parts(&[b"a", b""]), sha256_parts(&[b"a"]));
    assert!(RunId::new("").is_err());
    assert!(RunId::new("bad id with space").is_err());
    for bad in [
        ".",
        "..",
        "/leading",
        "trailing/",
        "a/../b",
        "a/./b",
        "a//b",
    ] {
        assert!(RunId::new(bad).is_err(), "RunId must reject {bad:?}");
        assert!(CaseId::new(bad).is_err(), "CaseId must reject {bad:?}");
        assert!(PluginId::new(bad).is_err(), "PluginId must reject {bad:?}");
    }
    assert!(PluginId::new("corbits/github-sim").is_ok());
    assert!(ContentHash::parse("not-hex").is_err());
}

#[test]
fn reducer_determinism_and_system_one_thresholds() -> TestResult {
    let run_id = RunId::new("run-det-1")?;
    let entries = sample_run_entries(&run_id, "read_file", "src/main.rs", "approve", b"w1", 500)?;

    let (state_a, snap_a) = verify_prefix_replay(&entries, None)?;
    let (state_b, snap_b) = verify_prefix_replay(&entries, Some(&state_a.state_hash))?;
    assert_eq!(state_a, state_b);
    assert_eq!(snap_a, snap_b);
    assert_eq!(state_a.clock_reads, vec![1_767_225_600_000]);
    assert_eq!(state_a.random_draws, vec!["deadbeef".to_owned()]);
    assert_eq!(state_a.usage.input_tokens, 120);
    assert_eq!(state_a.usage.cost_micros, 500);

    let mut bad_entries = entries;
    bad_entries.push(entry(
        11,
        LogEvent::ClockRead {
            call_id: "late".to_owned(),
            unix_ms: 1,
        },
    ));
    assert_eq!(replay(&bad_entries), Err(ReduceError::AlreadyFinished));

    assert_eq!(classify_system_one(0.7)?, SystemOneBand::Match);
    assert_eq!(classify_system_one(0.3)?, SystemOneBand::NoMatch);
    assert_eq!(classify_system_one(0.5)?, SystemOneBand::Escalate);
    assert!(classify_system_one(f64::NAN).is_err());
    assert!(classify_system_one(1.1).is_err());
    let decision = SystemOneDecision::new("q1", 0.82, "strong evidence")?;
    assert_eq!(decision.band, SystemOneBand::Match);
    Ok(())
}

#[test]
fn waterfall_prefix_replay_and_projected_tool_rename() -> TestResult {
    let base_id = RunId::new("run-base")?;
    let base_entries = sample_run_entries(
        &base_id,
        "read_file",
        "src/old.rs",
        "request_changes",
        b"world-a",
        1_000,
    )?;

    let mut store = MemoryLogStore::new();
    for item in &base_entries {
        store.append(&base_id, item.clone())?;
    }

    let suffix_bad = ForkSpec::new(
        base_id.clone(),
        StepSeq::new(6),
        vec![Override::RenameTool {
            from: "read_file".to_owned(),
            to: "inspect_file".to_owned(),
        }],
        ForkMode::SuffixOnly,
    );
    assert!(matches!(
        load_and_prepare_prefix(&store, &suffix_bad),
        Err(WaterfallError::IncompatibleOverrideInSuffixOnly {
            override_kind: "rename_tool"
        })
    ));

    let suffix_ok = ForkSpec::new(
        base_id.clone(),
        StepSeq::new(6),
        vec![Override::SystemPrompt {
            prompt: "Be concise.".to_owned(),
        }],
        ForkMode::SuffixOnly,
    );
    let suffix_proof = load_and_prepare_prefix(&store, &suffix_ok)?;
    assert_eq!(suffix_proof.projected_rewrites, 0);
    assert_eq!(suffix_proof.prefix_entries.len(), 7);
    assert_eq!(suffix_proof.max_step_horizon, 57);

    let projected_spec = ForkSpec::new(
        base_id.clone(),
        StepSeq::new(6),
        vec![Override::RenameTool {
            from: "read_file".to_owned(),
            to: "inspect_file".to_owned(),
        }],
        ForkMode::Projected,
    );
    let projected_proof = load_and_prepare_prefix(&store, &projected_spec)?;
    assert!(projected_proof.projected_rewrites >= 4);
    assert!(projected_proof.prefix_rewritten);
    assert_eq!(
        projected_proof.projected_prefix_end_seq,
        Some(StepSeq::new(6))
    );
    let saw_renamed_tool = projected_proof.prefix_entries.iter().any(|item| {
        matches!(
            &item.event,
            LogEvent::ToolCalled { tool_name, .. } if tool_name == "inspect_file"
        )
    });
    assert!(saw_renamed_tool);
    Ok(())
}

fn stamp_fork_lineage(
    entries: &mut [LogEntry],
    fork_id: &RunId,
    spec: &ForkSpec,
    prefix_rewritten: bool,
    projected_end: Option<StepSeq>,
) {
    if let Some(first) = entries.first_mut()
        && let LogEvent::RunStarted {
            run_id,
            parent_run,
            fork_after_step,
            fork_mode,
            prefix_rewritten: rewritten,
            projected_prefix_end_seq,
            overrides,
            ..
        } = &mut first.event
    {
        *run_id = fork_id.clone();
        *parent_run = Some(spec.parent_run.clone());
        *fork_after_step = Some(spec.fork_after_step);
        *fork_mode = Some(spec.mode);
        *rewritten = prefix_rewritten;
        *projected_prefix_end_seq = projected_end;
        overrides.clone_from(&spec.overrides);
    }
}

#[test]
fn waterfall_projected_remove_and_lineage_diff() -> TestResult {
    let base_id = RunId::new("run-base-rem")?;
    let base_entries = sample_run_entries(
        &base_id,
        "read_file",
        "src/old.rs",
        "request_changes",
        b"world-a",
        1_000,
    )?;
    let mut store = MemoryLogStore::new();
    for item in &base_entries {
        store.append(&base_id, item.clone())?;
    }

    let seq_remove_spec = ForkSpec::new(
        base_id.clone(),
        StepSeq::new(6),
        vec![
            Override::RenameTool {
                from: "read_file".to_owned(),
                to: "inspect_file".to_owned(),
            },
            Override::RemoveTool {
                name: "inspect_file".to_owned(),
            },
        ],
        ForkMode::Projected,
    );
    let removed_proof = load_and_prepare_prefix(&store, &seq_remove_spec)?;
    assert_eq!(removed_proof.prefix_entries.len(), 5);
    assert_eq!(
        removed_proof.projected_prefix_end_seq,
        Some(StepSeq::new(4))
    );
    assert!(!removed_proof.prefix_entries.iter().any(|e| matches!(
        e.event,
        LogEvent::ToolCalled { .. } | LogEvent::ToolReplied { .. }
    )));

    let fork_id = RunId::new("run-removed-fork")?;
    let mut fork_entries = removed_proof.prefix_entries;
    stamp_fork_lineage(
        &mut fork_entries,
        &fork_id,
        &seq_remove_spec,
        removed_proof.prefix_rewritten,
        removed_proof.projected_prefix_end_seq,
    );
    let (mut next_req, _) = sample_model_pair("other_tool", 100);
    next_req.system = Some("Changed system prompt".to_owned());
    fork_entries.push(entry(
        5,
        LogEvent::ModelCalled {
            call_id: "m-post".to_owned(),
            request: next_req,
        },
    ));
    fork_entries.push(entry(
        6,
        LogEvent::CheckEvaluated {
            check_name: "verdict".to_owned(),
            passed: true,
            score: Some(1.0),
            detail: "approve".to_owned(),
        },
    ));
    fork_entries.push(entry(
        7,
        LogEvent::RunFinished {
            status: RunFinishStatus::Completed,
            final_world_hash: Some(sha256_bytes(b"world-b")),
            summary: "approve".to_owned(),
        },
    ));

    let base_log = RunLog {
        run_id: base_id,
        entries: base_entries,
    };
    let fork_log = RunLog {
        run_id: fork_id,
        entries: fork_entries,
    };
    let diff = diff_runs(&base_log, &fork_log, None)?;
    assert_eq!(diff.fork_lineage.fork_after_step, Some(StepSeq::new(6)));
    assert_eq!(
        diff.fork_lineage.projected_prefix_end_seq,
        Some(StepSeq::new(4))
    );
    assert!(diff.fork_lineage.prefix_rewritten);
    assert!(diff.suffix.operations.iter().any(|op| matches!(
        op,
        TurnDiffOp::Insert { signature }
            if signature.kind == eval_core::waterfall::TurnKind::ModelCall
    )));
    Ok(())
}

#[test]
fn waterfall_setup_override_and_two_layer_diff() -> TestResult {
    let base_setup = Setup {
        system_prompt: "v1".to_owned(),
        model: "gemini-2.5-pro".to_owned(),
        tools: vec![sample_tool("read_file")],
        adapters: BTreeMap::new(),
        inference: InferenceParams::default(),
        env_snapshot_hash: sha256_bytes(b"env-1"),
    };
    let next_setup = apply_overrides(
        &base_setup,
        &[Override::RenameTool {
            from: "read_file".to_owned(),
            to: "inspect_file".to_owned(),
        }],
    )?;
    assert_ne!(base_setup.setup_hash()?, next_setup.setup_hash()?);

    let base_id = RunId::new("run-diff-base")?;
    let fork_id = RunId::new("run-diff-fork")?;
    let base_log = RunLog {
        entries: sample_run_entries(
            &base_id,
            "read_file",
            "src/old.rs",
            "request_changes",
            b"world-a",
            1_000,
        )?,
        run_id: base_id,
    };
    let fork_log = RunLog {
        entries: sample_run_entries(
            &fork_id,
            "read_file",
            "src/new.rs",
            "approve",
            b"world-b",
            1_450,
        )?,
        run_id: fork_id,
    };

    let diff = diff_runs(&base_log, &fork_log, Some(StepSeq::new(6)))?;
    assert!(diff.milestone.verdict_changed);
    assert_eq!(diff.milestone.cost_micros_delta, 450);
    assert!(diff.milestone.world_hash_changed);
    assert_eq!(diff.suffix.first_divergence, Some(0));
    let has_delete = diff
        .suffix
        .operations
        .iter()
        .any(|op| matches!(op, TurnDiffOp::Delete { .. }));
    let has_insert = diff
        .suffix
        .operations
        .iter()
        .any(|op| matches!(op, TurnDiffOp::Insert { .. }));
    assert!(has_delete && has_insert);

    // Changing only `system` on ModelCalled must diverge in Layer-2 turn signatures.
    let mut prompt_changed_log = base_log.clone();
    if let Some(LogEntry {
        event: LogEvent::ModelCalled { request, .. },
        ..
    }) = prompt_changed_log.entries.get_mut(3)
    {
        request.system = Some("Different prompt.".to_owned());
    }
    let prompt_diff = diff_runs(&base_log, &prompt_changed_log, Some(StepSeq::new(2)))?;
    assert_eq!(prompt_diff.suffix.first_divergence, Some(0));
    Ok(())
}

#[test]
fn martian_three_bug_regression_scorer() -> TestResult {
    // Bug 1: Index-keyed candidate_matched keeps duplicate-text candidates distinct.
    let dup_score = score_findings_indexed(
        TrialStatus::Completed,
        1,
        2,
        &[MatchEdge {
            golden_idx: 0,
            candidate_idx: 0,
        }],
    )?;
    assert_eq!(dup_score.tp, 1);
    assert_eq!(dup_score.fp, 1);
    assert_eq!(dup_score.candidate_matched, vec![true, false]);
    assert!((dup_score.precision - 0.5).abs() < 1e-12);

    // Bug 2: Multi-match credit without false FP penalty.
    let multi_cand = score_findings_indexed(
        TrialStatus::Completed,
        1,
        2,
        &[
            MatchEdge {
                golden_idx: 0,
                candidate_idx: 0,
            },
            MatchEdge {
                golden_idx: 0,
                candidate_idx: 1,
            },
        ],
    )?;
    assert_eq!(multi_cand.tp, 1);
    assert_eq!(multi_cand.fp, 0);
    assert_eq!(multi_cand.candidate_matched, vec![true, true]);
    assert!((multi_cand.precision - 1.0).abs() < 1e-12);
    assert!((multi_cand.f1 - 1.0).abs() < 1e-12);

    // Bug 3: Single consistent tp / (tp + fp) precision formula.
    let multi_golden = score_findings_indexed(
        TrialStatus::Completed,
        2,
        2,
        &[
            MatchEdge {
                golden_idx: 0,
                candidate_idx: 0,
            },
            MatchEdge {
                golden_idx: 1,
                candidate_idx: 0,
            },
        ],
    )?;
    assert_eq!(multi_golden.tp, 2);
    assert_eq!(multi_golden.fp, 1);
    assert!((multi_golden.precision - (2.0 / 3.0)).abs() < 1e-12);
    assert!(score_findings_indexed(TrialStatus::RateLimited, 0, 0, &[]).is_err());
    Ok(())
}

#[test]
fn gate_one_checks_and_benchmark_statistics() -> TestResult {
    assert!(!check_clean_pr(TrialStatus::RateLimited, &[]).passed);
    assert!(!check_clean_pr(TrialStatus::Timeout, &[]).passed);
    assert!(!check_clean_pr(TrialStatus::InfraError, &[]).passed);
    assert!(check_clean_pr(TrialStatus::Completed, &[]).passed);

    let finding = Finding {
        id: "f1".to_owned(),
        fingerprint: "fp1".to_owned(),
        file: Some("src/auth.rs".to_owned()),
        line: Some(42),
        severity: "high".to_owned(),
        message: "missing token check".to_owned(),
    };
    assert!(
        check_verdict(
            TrialStatus::Completed,
            TriageVerdict::RequestChanges,
            Some(TriageVerdict::RequestChanges)
        )
        .passed
    );
    let h1 = sha256_bytes(b"clean");
    let h2 = sha256_bytes(b"dirty");
    assert!(check_collateral_damage(&h1, &h1).passed);
    assert!(!check_collateral_damage(&h1, &h2).passed);
    assert!(check_anchor_hit(TrialStatus::Completed, &[finding], "src/auth.rs", 40, 45).passed);
    assert!(
        check_context_citation(
            "See src/auth.rs and verify_token()",
            &["src/auth.rs", "verify_token"]
        )
        .passed
    );

    assert!((pass_at_k(5, 2, 2)? - 0.7).abs() < 1e-12);
    assert!((pass_pow_k(5, 3, 2)? - 0.3).abs() < 1e-12);
    let c1 = CaseId::new("c1")?;
    let c2 = CaseId::new("c2")?;
    let verdict = evaluate_regression_budget(
        2,
        &[c1.clone(), c2.clone()],
        &[c1],
        &RegressionBudget {
            max_miss: 0,
            max_drop: 0.05,
        },
    )?;
    assert!(!verdict.passed);
    assert_eq!(verdict.newly_missed, vec![c2]);

    let clusters = vec![
        ClusterObservation {
            cluster_id: "repo-a/pr-1".to_owned(),
            trials: vec![
                TrialOutcome {
                    status: TrialStatus::Completed,
                    passed: true,
                },
                TrialOutcome {
                    status: TrialStatus::Completed,
                    passed: true,
                },
            ],
        },
        ClusterObservation {
            cluster_id: "repo-b/pr-2".to_owned(),
            trials: vec![
                TrialOutcome {
                    status: TrialStatus::Completed,
                    passed: false,
                },
                TrialOutcome {
                    status: TrialStatus::RateLimited,
                    passed: false,
                },
            ],
        },
    ];
    assert!(clustered_standard_error(&clusters, true).is_err());
    let stats = clustered_standard_error(&clusters, false)?;
    assert_eq!(stats.cluster_count, 2);
    assert_eq!(stats.completed_trials, 3);
    assert_eq!(stats.excluded_non_completed, 1);
    assert!(stats.standard_error > 0.0);
    Ok(())
}

#[test]
fn harbor_task_toml_parse_and_case_spec_conversion() -> TestResult {
    let raw = r#"
schema_version = "1.4"

[task]
id = "harbor/fix-auth-race"
name = "Fix Auth Token Race"
description = "Eliminate token refresh race under concurrent requests."
cutoff = "2026-03-01T00:00:00Z"

[metadata]
author_name = "Ada"
difficulty = "hard"
category = "concurrency"
tags = ["rust", "auth"]

[environment]
build_timeout_sec = 180
cpus = 2.0
memory_mb = 2048
storage_mb = 4096
allow_internet = false
docker_image = "rust:1.91-slim"

[agent]
timeout_sec = 300
max_steps = 40

[verifier]
timeout_sec = 120
"#;

    let parsed = parse_harbor_toml(raw)?;
    let spec = parsed.into_case_spec(None)?;
    assert_eq!(spec.case_id.as_str(), "harbor/fix-auth-race");
    assert_eq!(spec.agent_timeout_sec, 300);
    assert_eq!(spec.verifier_timeout_sec, 120);
    assert_eq!(spec.max_steps, Some(40));
    assert_eq!(spec.resource_limits.memory_mb, Some(2048));
    assert!(!spec.allow_internet);
    assert_eq!(spec.tags, vec!["rust".to_owned(), "auth".to_owned()]);
    assert!(parse_harbor_toml("schema_version = \"2.0\"\n").is_err());
    Ok(())
}

#[test]
fn harbor_older_format_without_task_table_converts() -> TestResult {
    let raw = r#"
version = "1.0"

[metadata]
tags = "finance"

[verifier]
timeout_sec = 900.0

[agent]
timeout_sec = 90.5

[environment]
build_timeout_sec = 600.0
cpus = 1
memory = "2G"
storage = "512M"
"#;
    let spec = parse_harbor_toml(raw)?.into_case_spec(Some(CaseId::new("hello")?))?;
    assert_eq!(spec.instruction_ref, "instruction.md");
    assert_eq!(spec.verifier_ref, "tests/test.sh");
    assert_eq!(spec.verifier_timeout_sec, 900);
    assert_eq!(spec.agent_timeout_sec, 91);
    assert_eq!(spec.resource_limits.memory_mb, Some(2048));
    assert_eq!(spec.resource_limits.storage_mb, Some(512));
    assert_eq!(spec.tags, vec!["finance".to_owned()]);
    assert!(spec.allow_internet);

    let network = |environment: &str, agent: &str| -> Result<bool, Box<dyn std::error::Error>> {
        let raw = format!("[environment]\n{environment}\n[agent]\n{agent}\n");
        Ok(parse_harbor_toml(&raw)?
            .into_case_spec(Some(CaseId::new("net")?))?
            .allow_internet)
    };
    let public = "network_mode = \"public\"";
    let offline = "network_mode = \"no-network\"";
    assert!(network(public, "")?);
    assert!(!network(offline, "")?);
    assert!(!network("network_mode = \"allowlist\"", "")?);
    assert!(!network(public, offline)?);
    assert!(network(offline, public)?);

    let steps = parse_harbor_toml("[[steps]]\nname = \"one\"\n")?;
    assert!(matches!(
        steps.into_case_spec(Some(CaseId::new("steps")?)),
        Err(HarborError::MultiStep)
    ));
    Ok(())
}

#[test]
fn inference_params_turn_overrides_and_bounded_sweep_expansion() -> TestResult {
    let base_id = RunId::new("run-turns")?;
    let base_entries = sample_run_entries(
        &base_id,
        "read_file",
        "src/old.rs",
        "approve",
        b"world-turns",
        1_000,
    )?;
    let mut store = MemoryLogStore::new();
    for item in &base_entries {
        store.append(&base_id, item.clone())?;
    }

    let suffix_params = ForkSpec::new(
        base_id.clone(),
        StepSeq::new(6),
        vec![Override::InferenceParams {
            params: InferenceParams {
                temperature: Some(0.3),
                top_p: Some(0.85),
                top_k: Some(40),
                max_tokens: Some(512),
            },
        }],
        ForkMode::SuffixOnly,
    );
    assert!(load_and_prepare_prefix(&store, &suffix_params).is_ok());

    let suffix_drop = ForkSpec::new(
        base_id.clone(),
        StepSeq::new(6),
        vec![Override::DropTurn {
            seq: StepSeq::new(3),
        }],
        ForkMode::SuffixOnly,
    );
    assert!(matches!(
        load_and_prepare_prefix(&store, &suffix_drop),
        Err(WaterfallError::IncompatibleOverrideInSuffixOnly {
            override_kind: "drop_turn"
        })
    ));

    let projected_spec = ForkSpec::new(
        base_id.clone(),
        StepSeq::new(6),
        vec![
            Override::DropTurn {
                seq: StepSeq::new(3),
            },
            Override::EditTurn {
                seq: StepSeq::new(6),
                message: InferenceMessage {
                    role: InferenceRole::Tool,
                    content: vec![InferenceContentPart::Text {
                        text: "edited tool result".to_owned(),
                    }],
                },
            },
            Override::InjectTurn {
                after_seq: StepSeq::new(6),
                message: InferenceMessage {
                    role: InferenceRole::User,
                    content: vec![InferenceContentPart::Text {
                        text: "Double check error paths.".to_owned(),
                    }],
                },
            },
        ],
        ForkMode::Projected,
    );
    let proof = load_and_prepare_prefix(&store, &projected_spec)?;
    assert!(proof.prefix_rewritten);
    assert_eq!(proof.prefix_entries.len(), 5);
    assert!(proof.state.pending_model_calls.is_empty());
    assert_eq!(proof.pending_injected_messages.len(), 1);
    for (idx, item) in proof.prefix_entries.iter().enumerate() {
        assert_eq!(item.seq, StepSeq::new(u64::try_from(idx)?));
    }
    assert!(replay(&proof.prefix_entries).is_ok());

    let base_log = RunLog {
        run_id: base_id.clone(),
        entries: base_entries,
    };
    let mut temp_log = base_log.clone();
    if let Some(LogEntry {
        event: LogEvent::ModelCalled { request, .. },
        ..
    }) = temp_log.entries.get_mut(3)
    {
        request.top_p = Some(0.75);
    }
    let param_diff = diff_runs(&base_log, &temp_log, Some(StepSeq::new(2)))?;
    assert_eq!(param_diff.suffix.first_divergence, Some(0));
    Ok(())
}

#[test]
fn bounded_sweep_expansion_enforces_optional_max_cells() -> TestResult {
    let base_id = RunId::new("run-sweep-cap")?;
    let axis = SweepAxis {
        models: vec!["gpt-5.2".to_owned(), "gemini-2.5-pro".to_owned()],
        temperatures: vec![0.0, 0.5],
        top_ps: vec![0.9],
        ..SweepAxis::default()
    };
    let unbounded = expand_sweep_cells(std::slice::from_ref(&base_id), &axis, 2, None)?;
    let bounded = expand_sweep_cells(std::slice::from_ref(&base_id), &axis, 2, Some(16))?;
    assert_eq!(unbounded.len(), 8);
    assert_eq!(unbounded, bounded);
    assert!(matches!(
        expand_sweep_cells(std::slice::from_ref(&base_id), &axis, 2, Some(4)),
        Err(WaterfallError::SweepCellLimitExceeded {
            requested: 8,
            max_cells: 4
        })
    ));
    assert!(matches!(
        expand_sweep_cells(&[base_id], &axis, 2, Some(0)),
        Err(WaterfallError::InvalidSweep { .. })
    ));
    Ok(())
}

#[test]
fn otel_otlp_and_posthog_ingestion_verifies_via_replay() -> TestResult {
    let otlp = r#"{
      "resourceSpans": [{
        "scopeSpans": [{
          "spans": [
            {
              "traceId": "otlp-trace-01",
              "spanId": "sp-model",
              "startTimeUnixNano": "1000000000",
              "endTimeUnixNano": "1250000000",
              "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                {"key": "gen_ai.provider.name", "value": {"stringValue": "openai"}},
                {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-5.2"}},
                {"key": "gen_ai.request.temperature", "value": {"doubleValue": 0.2}},
                {"key": "gen_ai.request.top_p", "value": {"doubleValue": 0.9}},
                {"key": "gen_ai.request.top_k", "value": {"intValue": "40"}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "150"}},
                {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 45}},
                {"key": "gen_ai.system_instructions", "value": {"stringValue": "Audit carefully."}},
                {"key": "gen_ai.input.messages", "value": {"stringValue": "[{\"role\":\"user\",\"parts\":[{\"type\":\"text\",\"content\":\"Check auth.rs\"}]}]"}},
                {"key": "gen_ai.output.messages", "value": {"stringValue": "[{\"role\":\"assistant\",\"parts\":[{\"type\":\"text\",\"content\":\"Looks safe.\"}]}]"}}
              ]
            },
            {
              "traceId": "otlp-trace-01",
              "spanId": "sp-tool",
              "startTimeUnixNano": "1300000000",
              "endTimeUnixNano": "1350000000",
              "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                {"key": "gen_ai.tool.name", "value": {"stringValue": "read_file"}},
                {"key": "gen_ai.tool.call.id", "value": {"stringValue": "tc-otlp-1"}},
                {"key": "gen_ai.tool.call.arguments", "value": {"stringValue": "{\"path\":\"auth.rs\"}"}},
                {"key": "gen_ai.tool.call.result", "value": {"stringValue": "fn auth() {}"}}
              ]
            }
          ]
        }]
      }],
      "resourceLogs": [{
        "scopeLogs": [{
          "logRecords": [{
            "traceId": "otlp-trace-01",
            "eventName": "gen_ai.evaluation.result",
            "attributes": [
              {"key": "gen_ai.evaluation.name", "value": {"stringValue": "verdict"}},
              {"key": "gen_ai.evaluation.score.value", "value": {"doubleValue": 1.0}},
              {"key": "gen_ai.evaluation.score.label", "value": {"stringValue": "pass"}}
            ]
          }]
        }]
      }]
    }"#;
    let otlp_rep = ingest_trace(otlp, &IngestOptions::default())?;
    assert_eq!(otlp_rep.detected_format, TraceFormat::OtlpJson);
    assert_eq!(otlp_rep.model_calls, 1);
    assert_eq!(otlp_rep.tool_calls, 1);
    assert_eq!(otlp_rep.checks, 1);
    assert_eq!(otlp_rep.usage.input_tokens, 150);
    assert_eq!(otlp_rep.usage.output_tokens, 45);
    assert_eq!(otlp_rep.usage.latency_ms, 250);
    assert_eq!(
        replay(&otlp_rep.run_log.entries)?.state_hash,
        otlp_rep.state_hash
    );

    let posthog = r#"[
      {"event":"$ai_generation","properties":{"$ai_trace_id":"ph-1","$ai_model":"claude-sonnet-4","$ai_input":"Hi","$ai_output_choices":[{"role":"assistant","content":"Hello"}],"$ai_input_tokens":80,"$ai_output_tokens":20,"$ai_latency":0.42,"$ai_total_cost_usd":0.0025,"$ai_is_error":false}},
      {"event":"$ai_span","properties":{"$ai_trace_id":"ph-1","$ai_span_name":"lookup","$ai_input_state":{"k":"v"},"$ai_output_state":{"ok":true}}}
    ]"#;
    let posthog_rep = ingest_trace(posthog, &IngestOptions::default())?;
    assert_eq!(posthog_rep.detected_format, TraceFormat::PostHogAi);
    assert_eq!(posthog_rep.model_calls, 1);
    assert_eq!(posthog_rep.tool_calls, 1);
    assert_eq!(posthog_rep.usage.cost_micros, 2_500);
    assert_eq!(posthog_rep.usage.latency_ms, 420);
    Ok(())
}

#[test]
fn otel_claude_codex_and_agy_ingestion_verifies_via_replay() -> TestResult {
    let claude = concat!(
        r#"{"type":"system","sessionId":"cc-1","content":"Be brief."}"#,
        "\n",
        r#"{"type":"user","sessionId":"cc-1","message":{"content":[{"type":"text","text":"Run check"}]}}"#,
        "\n",
        r#"{"type":"assistant","sessionId":"cc-1","costUSD":0.001,"message":{"model":"claude-sonnet-4","usage":{"input_tokens":60,"output_tokens":15},"content":[{"type":"tool_use","id":"tu-1","name":"bash","input":{"cmd":"ls"}}]}}"#,
        "\n",
        r#"{"type":"user","sessionId":"cc-1","message":{"content":[{"type":"tool_result","tool_use_id":"tu-1","content":"ok","is_error":false}]}}"#,
        "\n",
        r#"{"type":"summary","sessionId":"cc-1","summary":"completed check"}"#
    );
    let claude_rep = ingest_trace(claude, &IngestOptions::default())?;
    assert_eq!(claude_rep.detected_format, TraceFormat::ClaudeCodeJsonl);
    assert_eq!(claude_rep.model_calls, 1);
    assert_eq!(claude_rep.tool_calls, 1);
    assert_eq!(claude_rep.usage.cost_micros, 1_000);

    let codex = concat!(
        r#"{"type":"session_meta","payload":{"id":"codex-1","model":"gpt-5.2"}}"#,
        "\n",
        r#"{"type":"turn_context","payload":{"instructions":"Fix bug"}}"#,
        "\n",
        r#"{"type":"event_msg","payload":{"type":"UserMessage","message":"Inspect main.rs"}}"#,
        "\n",
        r#"{"type":"response_item","payload":{"type":"function_call","call_id":"fc-1","name":"read_file","arguments":"{\"path\":\"main.rs\"}"}}"#,
        "\n",
        r#"{"type":"response_item","payload":{"type":"function_call_output","call_id":"fc-1","output":"fn main(){}"}}"#,
        "\n",
        r#"{"type":"event_msg","payload":{"type":"TokenCount","info":{"last_token_usage":{"input_tokens":90,"output_tokens":30}}}}"#,
        "\n",
        r#"{"type":"event_msg","payload":{"type":"AgentMessage","message":"Done"}}"#
    );
    let codex_rep = ingest_trace(codex, &IngestOptions::default())?;
    assert_eq!(codex_rep.detected_format, TraceFormat::CodexJsonl);
    assert_eq!(codex_rep.model_calls, 1);
    assert_eq!(codex_rep.tool_calls, 1);
    assert_eq!(codex_rep.usage.input_tokens, 90);

    let agy = concat!(
        r#"{"role":"user","parts":[{"text":"Check diff"}]}"#,
        "\n",
        r#"{"role":"model","model":"gemini-2.5-pro","parts":[{"functionCall":{"id":"g1","name":"read_file","args":{"path":"lib.rs"}}}],"usageMetadata":{"promptTokenCount":70,"candidatesTokenCount":12}}"#,
        "\n",
        r#"{"role":"user","parts":[{"functionResponse":{"id":"g1","name":"read_file","response":{"ok":true}}}]}"#,
        "\n",
        r#"{"role":"model","model":"gemini-2.5-pro","parts":[{"text":"All clean."}],"usageMetadata":{"promptTokenCount":85,"candidatesTokenCount":8}}"#
    );
    let agy_rep = ingest_trace(agy, &IngestOptions::default())?;
    assert_eq!(agy_rep.detected_format, TraceFormat::AgyJsonl);
    assert_eq!(agy_rep.model_calls, 2);
    assert_eq!(agy_rep.tool_calls, 1);
    assert_eq!(agy_rep.usage.input_tokens, 155);
    Ok(())
}

#[test]
fn clean_redacts_secrets_and_collapses_identical_retries() -> TestResult {
    let raw = concat!(
        "Authorization: Bearer tok_supersecret123456 ",
        "key=sk-proj-abcdef1234567890 ",
        "gh=ghp_1234567890abcdef ",
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c ",
        "mail=alice@example.invalid ",
        "custom=CORP_SECRET_99 ",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
    );
    let opts = CleanOptions {
        custom_literals: vec!["CORP_SECRET_99".to_owned()],
        ..CleanOptions::default()
    };
    let (cleaned_str, count) = redact_text(raw, &opts);
    assert!(count >= 7);
    assert!(!cleaned_str.contains("tok_supersecret123456"));
    assert!(!cleaned_str.contains("sk-proj-abcdef1234567890"));
    assert!(!cleaned_str.contains("ghp_1234567890abcdef"));
    assert!(!cleaned_str.contains("eyJhbGciOiJIUzI1NiJ9"));
    assert!(!cleaned_str.contains("alice@example.invalid"));
    assert!(!cleaned_str.contains("CORP_SECRET_99"));
    assert!(!cleaned_str.contains("MIIEowIBAAKCAQEA"));

    // Build a run with a secret and two consecutive identical tool retry pairs.
    let run_id = RunId::new("run-clean-1")?;
    let log = RunLog {
        run_id: run_id.clone(),
        entries: vec![
            entry(
                0,
                LogEvent::RunStarted {
                    run_id,
                    case_id: CaseId::new("clean/case")?,
                    setup_hash: SetupHash::new(sha256_bytes(b"s")),
                    director_hash: sha256_bytes(b"d"),
                    parent_run: None,
                    fork_after_step: None,
                    fork_mode: None,
                    prefix_rewritten: false,
                    projected_prefix_end_seq: None,
                    overrides: Vec::new(),
                },
            ),
            entry(
                1,
                LogEvent::ToolCalled {
                    call_id: "tc-1".to_owned(),
                    tool_name: "fetch".to_owned(),
                    arguments: serde_json::json!({"auth": "Bearer secret_token_99999"}),
                },
            ),
            entry(
                2,
                LogEvent::ToolReplied {
                    call_id: "tc-1".to_owned(),
                    tool_name: "fetch".to_owned(),
                    output: serde_json::json!({"email": "bob@example.invalid"}),
                    is_error: true,
                },
            ),
            entry(
                3,
                LogEvent::ToolCalled {
                    call_id: "tc-2".to_owned(),
                    tool_name: "fetch".to_owned(),
                    arguments: serde_json::json!({"auth": "Bearer secret_token_99999"}),
                },
            ),
            entry(
                4,
                LogEvent::ToolReplied {
                    call_id: "tc-2".to_owned(),
                    tool_name: "fetch".to_owned(),
                    output: serde_json::json!({"email": "bob@example.invalid"}),
                    is_error: true,
                },
            ),
            entry(
                5,
                LogEvent::RunFinished {
                    status: RunFinishStatus::Completed,
                    final_world_hash: None,
                    summary: "done".to_owned(),
                },
            ),
        ],
    };

    let rep = clean_run_log(&log, &CleanOptions::default())?;
    assert!(rep.redactions >= 4);
    assert_eq!(rep.collapsed_entries, 2);
    assert_eq!(rep.run_log.entries.len(), 4);
    assert_eq!(replay(&rep.run_log.entries)?.state_hash, rep.state_hash);
    Ok(())
}

#[test]
fn label_rules_and_ceval1_export_roundtrip() -> TestResult {
    let base_id = RunId::new("run-base-lbl")?;
    let base_log = RunLog {
        entries: sample_run_entries(&base_id, "read_file", "a.rs", "approve", b"w1", 500)?,
        run_id: base_id,
    };
    let mut reg_entries = sample_run_entries(
        &RunId::new("run-reg-lbl")?,
        "read_file",
        "b.rs",
        "block",
        b"w2",
        2_000_000,
    )?;
    if let Some(LogEntry {
        event: LogEvent::CheckEvaluated { passed, .. },
        ..
    }) = reg_entries.get_mut(9)
    {
        *passed = false;
    }
    let reg_log = RunLog {
        run_id: RunId::new("run-reg-lbl")?,
        entries: reg_entries,
    };

    let mut rules = default_label_rules();
    rules.push(LabelRule::ToolUsed {
        tool_name: "read_file".to_owned(),
        label: "used_reader".to_owned(),
    });
    rules.push(LabelRule::TextContains {
        needle: "block".to_owned(),
        label: "saw_block".to_owned(),
    });

    let base_labels = label_run(&base_log, None, &rules)?;
    assert!(base_labels.labels.contains(&"clean_pass".to_owned()));
    assert!(base_labels.labels.contains(&"used_reader".to_owned()));

    let reg_labels = label_run(&reg_log, Some(&base_log), &rules)?;
    assert!(reg_labels.labels.contains(&"regression".to_owned()));
    assert!(reg_labels.labels.contains(&"check_failed".to_owned()));
    assert!(reg_labels.labels.contains(&"high_cost".to_owned()));
    assert!(reg_labels.labels.contains(&"saw_block".to_owned()));

    let manifest = compile_static_eval(&base_log, base_labels.labels)?;
    let token = encode_ceval_token(&manifest)?;
    assert!(token.starts_with(CEVAL_TOKEN_PREFIX));
    let decoded = decode_ceval_token(&token)?;
    assert_eq!(decoded, manifest);

    let mut tampered = token;
    let replacement = if tampered.ends_with('A') { 'B' } else { 'A' };
    tampered.pop();
    tampered.push(replacement);
    assert!(matches!(
        decode_ceval_token(&tampered),
        Err(ExportError::ChecksumMismatch | ExportError::InvalidBase64(_))
    ));

    let oversized = format!("{CEVAL_TOKEN_PREFIX}{}", "A".repeat(MAX_CEVAL_TOKEN_BYTES));
    assert!(matches!(
        decode_ceval_token(&oversized),
        Err(ExportError::PayloadTooLarge { .. })
    ));
    Ok(())
}

#[test]
fn blend_four_strategies_and_fail_closed_non_completed() -> TestResult {
    let inputs = vec![
        BlendInput {
            id: "fast-good".to_owned(),
            label: "fast".to_owned(),
            slice: "repo-a".to_owned(),
            status: TrialStatus::Completed,
            pass_rate: 0.9,
            cost_micros: 100,
            latency_ms: 50,
            metrics: BTreeMap::from([("pass_rate".to_owned(), 0.9)]),
        },
        BlendInput {
            id: "slow-dominated".to_owned(),
            label: "slow".to_owned(),
            slice: "repo-a".to_owned(),
            status: TrialStatus::Completed,
            pass_rate: 0.85,
            cost_micros: 500,
            latency_ms: 200,
            metrics: BTreeMap::from([("pass_rate".to_owned(), 0.85)]),
        },
        BlendInput {
            id: "infra-fail".to_owned(),
            label: "err".to_owned(),
            slice: "repo-b".to_owned(),
            status: TrialStatus::RateLimited,
            pass_rate: 1.0,
            cost_micros: 10,
            latency_ms: 10,
            metrics: BTreeMap::from([("pass_rate".to_owned(), 1.0)]),
        },
    ];
    let weighted = blend_inputs(&inputs, &WeightedAverage::default())?;
    assert_eq!(weighted.winner.as_deref(), Some("fast-good"));
    let pareto = blend_inputs(&inputs, &ParetoFrontier)?;
    assert_eq!(pareto.winner.as_deref(), Some("fast-good"));
    assert_eq!(pareto.ranked.iter().filter(|c| c.pareto_optimal).count(), 1);
    let gated = blend_inputs(
        &inputs,
        &MinGate {
            min_pass_rate: 0.88,
            max_cost_micros: Some(200),
            max_latency_ms: Some(100),
        },
    )?;
    assert_eq!(gated.winner.as_deref(), Some("fast-good"));
    assert_eq!(gated.ranked.iter().filter(|c| c.passed_gate).count(), 1);
    let sliced = blend_inputs(&inputs, &SliceRollup)?;
    assert_eq!(sliced.slices.len(), 2);
    assert_eq!(sliced.winner.as_deref(), Some("repo-a"));
    Ok(())
}

#[test]
fn clean_redacts_trailing_dot_email_unterminated_pem_new_prefixes_and_preserves_ok_calls()
-> TestResult {
    let opts = CleanOptions::default();
    let (mail_out, mail_count) = redact_text("mail user@example.com. Thanks", &opts);
    assert_eq!(mail_out, "mail [REDACTED_EMAIL]. Thanks");
    assert_eq!(mail_count, 1);

    let unterminated = "lead -----BEGIN EC PRIVATE KEY-----\nMHcCAQEEIPartialBodyWithoutFooter";
    let (pem_out, pem_count) = redact_text(unterminated, &opts);
    assert_eq!(pem_out, "lead [REDACTED_PEM_KEY]");
    assert_eq!(pem_count, 1);

    let prefixed = concat!(
        "a=sk_live_1234567890abcdef ",
        "b=glpat-abcdef123456 ",
        "c=ghs_1234567890abcd ",
        "d=hf_1234567890abcd ",
        "e=npm_1234567890abcd ",
        "f=ASIA1234567890ABCDEF"
    );
    let (sec_out, sec_count) = redact_text(prefixed, &opts);
    assert_eq!(sec_count, 6);
    for raw_secret in [
        "sk_live_1234567890abcdef",
        "glpat-abcdef123456",
        "ghs_1234567890abcd",
        "hf_1234567890abcd",
        "npm_1234567890abcd",
        "ASIA1234567890ABCDEF",
    ] {
        assert!(!sec_out.contains(raw_secret));
    }

    // Two identical consecutive successful tool calls must NEVER be collapsed.
    let run_id = RunId::new("run-ok-parallel")?;
    let log = RunLog {
        run_id: run_id.clone(),
        entries: vec![
            entry(
                0,
                LogEvent::RunStarted {
                    run_id,
                    case_id: CaseId::new("clean/ok")?,
                    setup_hash: SetupHash::new(sha256_bytes(b"s")),
                    director_hash: sha256_bytes(b"d"),
                    parent_run: None,
                    fork_after_step: None,
                    fork_mode: None,
                    prefix_rewritten: false,
                    projected_prefix_end_seq: None,
                    overrides: Vec::new(),
                },
            ),
            entry(
                1,
                LogEvent::ToolCalled {
                    call_id: "tc-1".to_owned(),
                    tool_name: "ping".to_owned(),
                    arguments: serde_json::json!({}),
                },
            ),
            entry(
                2,
                LogEvent::ToolReplied {
                    call_id: "tc-1".to_owned(),
                    tool_name: "ping".to_owned(),
                    output: serde_json::json!({"ok": true}),
                    is_error: false,
                },
            ),
            entry(
                3,
                LogEvent::ToolCalled {
                    call_id: "tc-2".to_owned(),
                    tool_name: "ping".to_owned(),
                    arguments: serde_json::json!({}),
                },
            ),
            entry(
                4,
                LogEvent::ToolReplied {
                    call_id: "tc-2".to_owned(),
                    tool_name: "ping".to_owned(),
                    output: serde_json::json!({"ok": true}),
                    is_error: false,
                },
            ),
            entry(
                5,
                LogEvent::RunFinished {
                    status: RunFinishStatus::Completed,
                    final_world_hash: None,
                    summary: "ok".to_owned(),
                },
            ),
        ],
    };
    let rep = clean_run_log(&log, &opts)?;
    assert_eq!(rep.collapsed_entries, 0);
    assert_eq!(rep.run_log.entries.len(), 6);
    Ok(())
}

#[test]
fn waterfall_rejects_invalid_params_and_oom_sweep_caps() -> TestResult {
    assert!(matches!(
        validate_inference_params(&InferenceParams {
            temperature: Some(-0.1),
            ..InferenceParams::default()
        }),
        Err(WaterfallError::InvalidInferenceParams { .. })
    ));
    assert!(matches!(
        validate_inference_params(&InferenceParams {
            top_p: Some(0.0),
            ..InferenceParams::default()
        }),
        Err(WaterfallError::InvalidInferenceParams { .. })
    ));
    assert!(matches!(
        validate_inference_params(&InferenceParams {
            top_k: Some(0),
            ..InferenceParams::default()
        }),
        Err(WaterfallError::InvalidInferenceParams { .. })
    ));
    assert!(matches!(
        validate_inference_params(&InferenceParams {
            max_tokens: Some(0),
            ..InferenceParams::default()
        }),
        Err(WaterfallError::InvalidInferenceParams { .. })
    ));

    // Large user-chosen sweeps (>10,000 cells, e.g., 100 models x 500 PRs) are allowed with no
    // arbitrary hard ceiling, while extreme unallocatable or overflowing inputs fail cleanly via
    // checked arithmetic and fallible try_reserve_exact without panicking or OOMing.
    let large_runs: Vec<RunId> = (0..500)
        .map(|i| RunId::new(format!("pr-{i:04}")))
        .collect::<Result<Vec<_>, _>>()?;
    let large_models: Vec<String> = (0..100).map(|i| format!("model-{i:03}")).collect();
    let large_axis = SweepAxis {
        models: large_models.clone(),
        ..SweepAxis::default()
    };
    let large_plan = SweepPlan::new(&large_runs, &large_axis, 1, None)?;
    assert_eq!(large_plan.total_cells(), 50_000);

    let expanded_runs: Vec<RunId> = (0..105)
        .map(|i| RunId::new(format!("run-{i:03}")))
        .collect::<Result<Vec<_>, _>>()?;
    let expanded = expand_sweep_cells(&expanded_runs, &large_axis, 1, None)?;
    assert_eq!(expanded.len(), 10_500);
    assert!(expanded.windows(2).all(|pair| matches!(
        pair,
        [a, b] if a.case_run_id < b.case_run_id
            || (a.case_run_id == b.case_run_id && a.setup_label <= b.setup_label)
    )));

    // Unallocatable cell vector (500 runs x 100 models x u32::MAX repeats) fails via
    // try_reserve_exact / capacity check without allocating or OOMing.
    assert!(matches!(
        expand_sweep_cells(&large_runs, &large_axis, u32::MAX, None),
        Err(WaterfallError::InvalidSweep { .. })
    ));
    assert!(matches!(
        expand_sweep_cells(&large_runs, &large_axis, u32::MAX, Some(usize::MAX)),
        Err(WaterfallError::InvalidSweep { .. })
    ));

    // Arithmetic overflow across axes fails before any setup allocation.
    let overflow_axis = SweepAxis {
        models: large_models,
        temperatures: (0..100).map(|i| f64::from(i) * 0.01).collect(),
        top_ps: (1..=100).map(|i| f64::from(i) * 0.01).collect(),
        top_ks: (1..=100).collect(),
        max_tokens: (1..=100).collect(),
        system_prompts: Vec::new(),
    };
    let run_id = RunId::new("run-cap")?;
    assert!(matches!(
        SweepPlan::new(
            std::slice::from_ref(&run_id),
            &overflow_axis,
            u32::MAX,
            None
        ),
        Err(WaterfallError::InvalidSweep { .. })
    ));
    assert!(matches!(
        expand_sweep_cells(
            std::slice::from_ref(&run_id),
            &SweepAxis {
                temperatures: vec![0.1, 0.1],
                ..SweepAxis::default()
            },
            1,
            Some(16)
        ),
        Err(WaterfallError::InvalidSweep { .. })
    ));
    Ok(())
}

#[test]
fn waterfall_rejects_bad_edit_drop_and_inject_turn_overrides() -> TestResult {
    let run_id = RunId::new("run-turn-err")?;
    let base_entries = sample_run_entries(&run_id, "read_file", "a.rs", "approve", b"w", 100)?;
    let mut store = MemoryLogStore::new();
    for item in &base_entries {
        store.append(&run_id, item.clone())?;
    }

    // EditTurn role mismatch must fail closed instead of clobbering a User message with Assistant.
    let bad_edit = ForkSpec::new(
        run_id.clone(),
        StepSeq::new(6),
        vec![Override::EditTurn {
            seq: StepSeq::new(3),
            message: InferenceMessage {
                role: InferenceRole::Assistant,
                content: vec![InferenceContentPart::Text {
                    text: "wrong role".to_owned(),
                }],
            },
        }],
        ForkMode::Projected,
    );
    assert!(matches!(
        load_and_prepare_prefix(&store, &bad_edit),
        Err(WaterfallError::InvalidTurnOverride { seq, .. }) if seq == StepSeq::new(3)
    ));

    // DropTurn on ToolCalled whose ToolReplied is past fork_after_step must fail naming seq + call_id.
    let unmatched_drop = ForkSpec::new(
        run_id.clone(),
        StepSeq::new(5),
        vec![Override::DropTurn {
            seq: StepSeq::new(5),
        }],
        ForkMode::Projected,
    );
    match load_and_prepare_prefix(&store, &unmatched_drop) {
        Err(WaterfallError::InvalidTurnOverride { seq, reason }) => {
            assert_eq!(seq, StepSeq::new(5));
            assert!(reason.contains("tc-1"));
        }
        other => return Err(format!("expected InvalidTurnOverride, got {other:?}").into()),
    }

    // InjectTurn(Tool) without explicit ToolCall + ToolResult must refuse (no fake injected_tool).
    let fake_tool_inject = ForkSpec::new(
        run_id,
        StepSeq::new(6),
        vec![Override::InjectTurn {
            after_seq: StepSeq::new(6),
            message: InferenceMessage {
                role: InferenceRole::Tool,
                content: vec![InferenceContentPart::Text {
                    text: "no tool metadata".to_owned(),
                }],
            },
        }],
        ForkMode::Projected,
    );
    assert!(matches!(
        load_and_prepare_prefix(&store, &fake_tool_inject),
        Err(WaterfallError::InvalidTurnOverride { .. })
    ));
    Ok(())
}

#[test]
fn export_rejects_mismatched_manifest_metadata_and_blend_rejects_unknown_weight() -> TestResult {
    let base_id = RunId::new("run-exp-verify")?;
    let base_log = RunLog {
        entries: sample_run_entries(&base_id, "read_file", "a.rs", "approve", b"w1", 200)?,
        run_id: base_id,
    };
    let manifest = compile_static_eval(&base_log, vec!["ok".to_owned()])?;

    let mut bad_case = manifest.clone();
    bad_case.case_id = CaseId::new("forged/case")?;
    assert!(matches!(
        encode_ceval_token(&bad_case),
        Err(ExportError::ManifestMismatch {
            field: "case_id",
            ..
        })
    ));

    let mut bad_run = manifest.clone();
    bad_run.source_run_id = RunId::new("forged-run")?;
    assert!(matches!(
        encode_ceval_token(&bad_run),
        Err(ExportError::ManifestMismatch {
            field: "source_run_id",
            ..
        })
    ));

    let mut bad_checks = manifest;
    bad_checks.checks.push(CheckRecord {
        seq: StepSeq::new(99),
        check_name: "forged".to_owned(),
        passed: true,
        score: Some(1.0),
        detail: "tampered".to_owned(),
    });
    assert!(matches!(
        encode_ceval_token(&bad_checks),
        Err(ExportError::ManifestMismatch {
            field: "checks",
            ..
        })
    ));

    let inputs = vec![BlendInput {
        id: "c1".to_owned(),
        label: "c1".to_owned(),
        slice: "default".to_owned(),
        status: TrialStatus::Completed,
        pass_rate: 1.0,
        cost_micros: 100,
        latency_ms: 50,
        metrics: BTreeMap::new(),
    }];
    let mut bad_weights = BTreeMap::new();
    bad_weights.insert("nonexistent_metric".to_owned(), 1.0);
    assert!(matches!(
        blend_inputs(
            &inputs,
            &WeightedAverage {
                weights: bad_weights
            }
        ),
        Err(BlendError::UnknownMetric { metric }) if metric == "nonexistent_metric"
    ));
    Ok(())
}

#[test]
fn otel_keeps_all_output_messages_dedups_codex_exec_and_errors_unclosed_tools() -> TestResult {
    let otlp = r#"{
      "resourceSpans": [{
        "scopeSpans": [{
          "spans": [{
            "traceId": "multi-out-1",
            "spanId": "sp-1",
            "startTimeUnixNano": "1000000000",
            "endTimeUnixNano": "1100000000",
            "attributes": [
              {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
              {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-5.2"}},
              {"key": "gen_ai.output.messages", "value": {"stringValue": "[{\"role\":\"assistant\",\"parts\":[{\"type\":\"text\",\"content\":\"first chunk\"}]},{\"role\":\"assistant\",\"parts\":[{\"type\":\"text\",\"content\":\"second chunk\"}]}]"}}
            ]
          }]
        }]
      }]
    }"#;
    let otlp_rep = ingest_trace(otlp, &IngestOptions::default())?;
    let reply_parts = otlp_rep
        .run_log
        .entries
        .iter()
        .find_map(|e| match &e.event {
            LogEvent::ModelReplied {
                outcome: ModelOutcome::Ok { response },
                ..
            } => Some(&response.message.content),
            _ => None,
        })
        .ok_or("missing model reply")?;
    assert_eq!(reply_parts.len(), 2);

    // Codex trace with function_call + function_call_output + duplicate exec_command_end for same call_id,
    // plus one unclosed function_call.
    let codex = concat!(
        r#"{"type":"session_meta","payload":{"id":"codex-dedup","model":"gpt-5.2"}}"#,
        "\n",
        r#"{"type":"response_item","payload":{"type":"function_call","call_id":"fc-1","name":"shell","arguments":"{\"command\":\"ls\"}"}}"#,
        "\n",
        r#"{"type":"response_item","payload":{"type":"function_call_output","call_id":"fc-1","output":"ok"}}"#,
        "\n",
        r#"{"type":"event_msg","payload":{"type":"exec_command_end","call_id":"fc-1","command":"ls","output":"ok","exit_code":0}}"#,
        "\n",
        r#"{"type":"response_item","payload":{"type":"function_call","call_id":"fc-unclosed","name":"shell","arguments":"{\"command\":\"sleep\"}"}}"#
    );
    let codex_rep = ingest_trace(codex, &IngestOptions::default())?;
    // Exactly 2 tool calls total (fc-1 deduplicated, fc-unclosed closed as error).
    assert_eq!(codex_rep.tool_calls, 2);
    let unclosed_reply = codex_rep
        .run_log
        .entries
        .iter()
        .find_map(|e| match &e.event {
            LogEvent::ToolReplied {
                call_id,
                output,
                is_error,
                ..
            } if call_id == "fc-unclosed" => Some((output.clone(), *is_error)),
            _ => None,
        })
        .ok_or("missing unclosed tool reply")?;
    assert!(unclosed_reply.1);
    assert_eq!(
        unclosed_reply.0,
        serde_json::Value::String("unclosed tool call".to_owned())
    );
    let state = replay(&codex_rep.run_log.entries)?;
    assert_eq!(
        state.phase,
        RunPhase::Finished {
            status: RunFinishStatus::InfraError
        }
    );
    Ok(())
}
