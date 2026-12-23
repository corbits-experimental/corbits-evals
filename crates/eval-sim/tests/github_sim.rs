//! High-signal invariant tests for `eval-sim` (`vercel-labs/emulate`-compatible GitHub sim).

use eval_sim::config::{
    DEFAULT_ADMIN_TOKEN, DEFAULT_USER1_TOKEN, load_config_auto, load_config_yaml,
};
use eval_sim::github::{GitHubSim, SimRequest, SimSnapshot};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const FLAT_YAML: &str = r#"
tokens:
  custom_ro_token:
    user: viewer
    scopes:
      - read:user
github:
  strict_scopes: true
  rate_limit: 50
  repositories:
    - owner: acme
      name: payments
      description: Core payments service
      default_branch: main
  issues:
    - repo: acme/payments
      number: 1
      title: Old issue closed after cutoff
      body: Needs idempotency key check
      state: closed
      user: admin
      labels: [bug, billing]
      created_at: "2026-01-10T10:00:00Z"
      closed_at: "2026-02-05T12:00:00Z"
    - repo: acme/payments
      number: 2
      title: Future issue after cutoff
      body: Created after February 1
      state: open
      user: user1
      created_at: "2026-02-10T09:00:00Z"
  pulls:
    - repo: acme/payments
      number: 10
      title: Guard webhook signature check
      body: Prevents empty HMAC bypass
      state: open
      user: user1
      head: fix/hmac
      base: main
      created_at: "2026-01-20T08:00:00Z"
      files:
        - filename: src/webhook.rs
          status: modified
          additions: 4
          deletions: 1
          patch: |
            @@ -12,4 +12,7 @@
            -pub fn verify(sig: &str) -> bool { true }
            +pub fn verify(sig: &str, expected: &str) -> bool {
            +    !sig.is_empty() && sig == expected
            +}
        - filename: tests/webhook_test.rs
          status: added
          additions: 6
          deletions: 0
          patch: |
            @@ -0,0 +1,6 @@
            +#[test]
            +fn rejects_empty_sig() {}
      reviews:
        - user: admin
          body: Early look good
          state: COMMENTED
          submitted_at: "2026-01-21T08:00:00Z"
        - user: admin
          body: Future approval leaked after cutoff
          state: APPROVED
          submitted_at: "2026-02-12T08:00:00Z"
  comments:
    - repo: acme/payments
      issue_number: 1
      user: user1
      body: Repro confirmed before cutoff
      created_at: "2026-01-12T08:00:00Z"
    - repo: acme/payments
      issue_number: 1
      user: admin
      body: Root cause revealed after cutoff
      created_at: "2026-02-04T08:00:00Z"
"#;

const STRUCTURED_YAML: &str = r"
services:
  github:
    emulator: github
    port: 4123
    baseUrl: http://127.0.0.1:4123
    seed:
      repositories:
        - fullName: corbits/eval-demo
          defaultBranch: main
      issues:
        - repo: corbits/eval-demo
          title: Structured seed issue 1
        - repo: corbits/eval-demo
          title: Structured seed issue 2
        - repo: corbits/eval-demo
          title: Structured seed issue 3
";

#[test]
fn emulate_flat_and_structured_configs_with_real_diffs_and_pagination() -> TestResult {
    // 1. Structured services.github layout + DEFAULT_TOKENS + RFC 5988 Link pagination.
    let structured_cfg = load_config_auto(STRUCTURED_YAML)?;
    assert_eq!(structured_cfg.port, 4123);
    assert_eq!(structured_cfg.base_url, "http://127.0.0.1:4123");
    assert!(structured_cfg.tokens.contains_key(DEFAULT_ADMIN_TOKEN));
    assert!(structured_cfg.tokens.contains_key(DEFAULT_USER1_TOKEN));

    let mut structured_sim = GitHubSim::from_config(structured_cfg)?;
    let page1 = structured_sim.handle(
        SimRequest::get("/repos/corbits/eval-demo/issues?page=1&per_page=2")
            .with_query("q", "hello world\r\n<bad>")
            .with_bearer(DEFAULT_ADMIN_TOKEN),
    );
    assert_eq!(page1.status, 200);
    let items: Vec<serde_json::Value> = page1.json()?;
    assert_eq!(items.len(), 2);
    let link = page1.header("Link").ok_or("missing Link header")?;
    assert!(link.contains("rel=\"next\""));
    assert!(link.contains("rel=\"last\""));
    assert!(link.contains("http://127.0.0.1:4123/repos/corbits/eval-demo/issues"));
    assert!(link.contains("q=hello%20world%0D%0A%3Cbad%3E"));
    assert!(!link.contains('\r') && !link.contains('\n'));
    assert_eq!(page1.header("X-RateLimit-Limit"), Some("5000"));
    assert_eq!(page1.header("X-RateLimit-Remaining"), Some("4999"));

    // 2. Flat config: real /pulls/:n/files precomputed git patches + Accept diff + strict_scopes.
    let flat_cfg = load_config_yaml(FLAT_YAML)?;
    let mut sim = GitHubSim::from_config(flat_cfg)?;

    let files_resp = sim.handle(
        SimRequest::get("/repos/acme/payments/pulls/10/files").with_bearer(DEFAULT_USER1_TOKEN),
    );
    assert_eq!(files_resp.status, 200);
    let files: Vec<serde_json::Value> = files_resp.json()?;
    assert_eq!(files.len(), 2);
    let first_file = files.first().ok_or("expected first PR file")?;
    assert_eq!(
        first_file
            .get("filename")
            .and_then(serde_json::Value::as_str),
        Some("src/webhook.rs")
    );
    let patch_text = first_file
        .get("patch")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing patch string")?;
    assert!(patch_text.contains("pub fn verify(sig: &str, expected: &str)"));

    // Accept: application/vnd.github.diff returns real unified git diff.
    let diff_resp = sim.handle(
        SimRequest::get("/repos/acme/payments/pulls/10")
            .with_bearer(DEFAULT_USER1_TOKEN)
            .with_header("Accept", "application/vnd.github.diff"),
    );
    assert_eq!(diff_resp.status, 200);
    let unified = diff_resp.text()?;
    assert!(unified.contains("diff --git a/src/webhook.rs b/src/webhook.rs"));
    assert!(unified.contains("diff --git a/tests/webhook_test.rs b/tests/webhook_test.rs"));
    assert!(unified.contains("+++ b/tests/webhook_test.rs"));

    // strict_scopes rejects read-only token on POST, allows admin token.
    let denied = sim.handle(
        SimRequest::post("/repos/acme/payments/issues")
            .with_bearer("custom_ro_token")
            .with_json(&serde_json::json!({ "title": "blocked" }))?,
    );
    assert_eq!(denied.status, 403);
    assert_eq!(denied.header("X-Accepted-OAuth-Scopes"), Some("repo"));

    let bad_auth = sim.handle(SimRequest::get("/repos/acme/payments").with_bearer("wrong"));
    assert_eq!(bad_auth.status, 401);
    Ok(())
}

#[test]
fn temporal_cutoff_time_travel() -> TestResult {
    let cfg = load_config_yaml(FLAT_YAML)?;
    let mut sim = GitHubSim::from_config(cfg)?;

    let issue1_no_cut: serde_json::Value = sim
        .handle(SimRequest::get("/repos/acme/payments/issues/1"))
        .json()?;
    assert_eq!(
        issue1_no_cut
            .get("state")
            .and_then(serde_json::Value::as_str),
        Some("closed")
    );
    assert_eq!(
        sim.handle(SimRequest::get("/repos/acme/payments/issues/2"))
            .status,
        200
    );
    let reviews_all: Vec<serde_json::Value> = sim
        .handle(SimRequest::get("/repos/acme/payments/pulls/10/reviews"))
        .json()?;
    assert_eq!(reviews_all.len(), 2);

    sim.set_cutoff(Some("2026-02-01T00:00:00Z".to_owned()))?;

    let issue1_cut: serde_json::Value = sim
        .handle(SimRequest::get("/repos/acme/payments/issues/1"))
        .json()?;
    assert_eq!(
        issue1_cut.get("state").and_then(serde_json::Value::as_str),
        Some("open")
    );
    assert!(
        issue1_cut
            .get("closed_at")
            .is_some_and(serde_json::Value::is_null)
    );
    assert_eq!(
        sim.handle(SimRequest::get("/repos/acme/payments/issues/2"))
            .status,
        404
    );
    assert_eq!(
        sim.handle(
            SimRequest::patch("/repos/acme/payments/issues/2")
                .with_bearer(DEFAULT_ADMIN_TOKEN)
                .with_json(&serde_json::json!({ "title": "should not mutate future issue" }))?
        )
        .status,
        404
    );
    sim.set_cutoff(Some("2026-01-15T00:00:00Z".to_owned()))?;
    assert_eq!(
        sim.handle(
            SimRequest::patch("/repos/acme/payments/pulls/10")
                .with_bearer(DEFAULT_ADMIN_TOKEN)
                .with_json(&serde_json::json!({ "title": "should not mutate future pr" }))?
        )
        .status,
        404
    );
    sim.set_cutoff(Some("2026-02-01T00:00:00Z".to_owned()))?;

    let comments_cut: Vec<serde_json::Value> = sim
        .handle(SimRequest::get("/repos/acme/payments/issues/1/comments"))
        .json()?;
    assert_eq!(comments_cut.len(), 1);
    let first_comment = comments_cut.first().ok_or("missing comment")?;
    assert_eq!(
        first_comment
            .get("body")
            .and_then(serde_json::Value::as_str),
        Some("Repro confirmed before cutoff")
    );

    let reviews_cut: Vec<serde_json::Value> = sim
        .handle(SimRequest::get("/repos/acme/payments/pulls/10/reviews"))
        .json()?;
    assert_eq!(reviews_cut.len(), 1);

    let search_cut: serde_json::Value = sim
        .handle(SimRequest::get(
            "/search/issues?q=repo:acme/payments+is:open",
        ))
        .json()?;
    assert_eq!(
        search_cut
            .get("total_count")
            .and_then(serde_json::Value::as_u64),
        Some(2)
    );
    Ok(())
}

#[test]
fn control_plane_snapshot_restore_reset_and_check_runs() -> TestResult {
    let cfg = load_config_yaml(FLAT_YAML)?;
    let mut sim = GitHubSim::from_config(cfg)?;

    let health = sim.handle(SimRequest::get("/_emulate/health"));
    assert_eq!(health.status, 200);

    let snap_resp = sim.handle(SimRequest::get("/_emulate/snapshot"));
    assert_eq!(snap_resp.status, 200);
    let snap: SimSnapshot = snap_resp.json()?;
    let before_full = sim.state_hash();
    let before_protected = sim.protected_state_hash(Some(("acme", "payments", 10)));

    let review_post = sim.handle(
        SimRequest::post("/repos/acme/payments/pulls/10/reviews")
            .with_bearer(DEFAULT_ADMIN_TOKEN)
            .with_json(&serde_json::json!({
                "body": "Looks solid",
                "event": "APPROVE"
            }))?,
    );
    assert_eq!(review_post.status, 200);
    assert_ne!(sim.state_hash(), before_full);
    assert_eq!(
        sim.protected_state_hash(Some(("acme", "payments", 10))),
        before_protected
    );

    let created_check: serde_json::Value = sim
        .handle(
            SimRequest::post("/repos/acme/payments/check-runs")
                .with_bearer(DEFAULT_ADMIN_TOKEN)
                .with_json(&serde_json::json!({
                    "name": "corbits-eval",
                    "head_sha": "abc123",
                    "status": "in_progress"
                }))?,
        )
        .json()?;
    let check_id = created_check
        .get("id")
        .and_then(serde_json::Value::as_u64)
        .ok_or("missing check id")?;
    let patched_check: serde_json::Value = sim
        .handle(
            SimRequest::patch(format!("/repos/acme/payments/check-runs/{check_id}"))
                .with_bearer(DEFAULT_ADMIN_TOKEN)
                .with_json(&serde_json::json!({
                    "status": "completed",
                    "conclusion": "success",
                    "output": { "summary": "all checks green" }
                }))?,
        )
        .json()?;
    assert_eq!(
        patched_check
            .get("conclusion")
            .and_then(serde_json::Value::as_str),
        Some("success")
    );
    let listed_checks: serde_json::Value = sim
        .handle(SimRequest::get(
            "/repos/acme/payments/commits/abc123/check-runs",
        ))
        .json()?;
    assert_eq!(
        listed_checks
            .get("total_count")
            .and_then(serde_json::Value::as_u64),
        Some(1)
    );

    let restore = sim.handle(SimRequest::post("/_emulate/restore").with_json(&snap)?);
    assert_eq!(restore.status, 200);
    assert_eq!(sim.state_hash(), before_full);

    let reset = sim.handle(SimRequest::post("/_emulate/reset"));
    assert_eq!(reset.status, 200);
    assert_eq!(sim.state_hash(), before_full);
    Ok(())
}
