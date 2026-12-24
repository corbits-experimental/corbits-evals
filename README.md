# Corbits Evals (`ceval`)

Corbits Evals (`ceval`) is a stateless, local-first evaluation engine shipped as a single Rust binary. It runs black-box suites, deterministic checks, LLM-judged scoring, GitHub simulation, trace replays, and offline HTML diffs with no database or daemon.

## Install & Build

Requires Rust 1.91 or later.

```sh
cargo build --release --bin ceval
```

The binary builds to `target/release/ceval`.

## Recipes

### 1. Evaluate an App or Agent (Generic Cases + Deterministic Checks)

Define cases in `suite.json` with `state_dir`, `input`, `tags`, and deterministic `assertions`. Each trial receives `CEVAL_CASE_ID`, `CEVAL_STATE_DIR`, `CEVAL_INPUT`, `CEVAL_OUTPUT_FILE`, and `CEVAL_TRIAL` in its environment (or via `{state_dir}` and `{input}` placeholders).

```json
{
  "name": "checkout-agent",
  "cases": [
    {
      "id": "apply-coupon",
      "state_dir": "./fixtures/cart-seed",
      "input": "Apply code SAVE20 and confirm the discounted total.",
      "tags": ["fast", "checkout"],
      "assertions": [
        { "kind": "exit_code", "expected": 0 },
        { "kind": "file_exists", "path": "receipt.json" },
        { "kind": "text_contains", "needle": "SAVE20", "target": "stdout" },
        { "kind": "json_path_eq", "path": "status", "expected": "ok" },
        { "kind": "tool_called", "tool": "apply_coupon" }
      ]
    },
    {
      "id": "mobile-checkout-ui",
      "state_dir": "./fixtures/cart-seed",
      "input": "Complete checkout on a 390px viewport and save screenshot.png.",
      "trials": 3,
      "tags": ["browser", "checkout"],
      "assertions": [
        { "kind": "exit_code", "expected": 0 },
        { "kind": "file_exists", "path": "screenshot.png" }
      ]
    }
  ]
}
```

`ceval` gives each trial an isolated copy of `state_dir` in `$CEVAL_STATE_DIR` (cleaned up automatically after the trial). Chain multi-step cases with `"after"` so a case continues from its prerequisite's mutated `$CEVAL_STATE_DIR` (or is recorded as `not_run` if the prerequisite fails):

```json
{
  "id": "confirm-order",
  "after": "apply-coupon",
  "input": "Submit the discounted order and verify the confirmation.",
  "assertions": [
    { "kind": "file_exists", "path": "order-confirmed.json" }
  ]
}
```

Wrap your app in a short adapter script (`eval-app.sh`) that boots on a free port, runs your agent, records telemetry and screenshots, and cleans up on exit:

```sh
#!/usr/bin/env bash
set -euo pipefail
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')"
./my-app --state "$CEVAL_STATE_DIR" --port "$PORT" &
APP_PID=$!
trap 'kill "$APP_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
  curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && break
  sleep 0.2
done

mkdir -p artifacts
SHOT="artifacts/${CEVAL_CASE_ID}-t${CEVAL_TRIAL}.png"
./my-agent --url "http://127.0.0.1:$PORT" --prompt "${PROMPT:-prompts/a.md}" \
  --input "$CEVAL_INPUT" --screenshot "$SHOT" --out "$CEVAL_OUTPUT_FILE"
```

Write trial output, telemetry, and relative artifact paths as JSON to `$CEVAL_OUTPUT_FILE` (optional `latency_ms` replaces wall time so app startup does not hide slow actions):

```json
{
  "output": { "status": "ok", "total": 80 },
  "text": "Applied SAVE20. New total is $80.",
  "latency_ms": 140,
  "prompt_tokens": 420,
  "total_tokens": 580,
  "tool_calls": 2,
  "tools_called": ["apply_coupon", "confirm_order"],
  "refused_tool_calls": [],
  "artifacts": ["artifacts/mobile-checkout-ui-t1.png"]
}
```

Run fast checks during development, run browser checks before release, or compare two prompts side by side. Set optional `"memory_mb"` on heavy cases and pass `--max-memory-mb` to cap concurrent RAM usage alongside `--concurrency`. Note that `--cmd` runs inside the trial working directory, so pass an absolute path (such as `"$PWD/eval-app.sh"`) for local scripts. By default `ceval run` exits non-zero when any case fails or does not complete; pass `--allow-failures` to exit `0` when collecting an exploratory baseline.

```sh
ceval run suite.json --tag fast --cmd "$PWD/eval-app.sh" --out fast.json
ceval run suite.json --case apply-coupon --cmd "$PWD/eval-app.sh" --out single.json
ceval run suite.json --tag browser --cmd "$PWD/eval-app.sh" --out browser.json

# Prompt A/B tuning with offline HTML diff (includes token, tool, and screenshot diffs)
PROMPT=prompts/a.md ceval run suite.json --cmd "$PWD/eval-app.sh" --trials 3 --out prompt-a.json
PROMPT=prompts/b.md ceval run suite.json --cmd "$PWD/eval-app.sh" --trials 3 --out prompt-b.json
ceval report --suite-base prompt-a.json --suite-cand prompt-b.json --out prompt-diff.html
```

### 2. Evaluate Code Review & Benchmarks

Remote `repo` URLs (`https://`, `ssh://`, `git@`, `file://`) are shallow-cached as bare repos under `--repo-cache` before per-trial checkout isolation. For internal gateways such as Muse that require a private CA or HTTP Basic auth, set `CEVAL_CA_CERT` (or `SSL_CERT_FILE`) and pass a `Basic ...` value in the `--judge-api-key-env` variable:

```sh
export CEVAL_CA_CERT=/etc/ssl/certs/internal-ca.pem
export MUSE_AUTH="Basic $(printf '%s:%s' "$MUSE_USER" "$MUSE_TOKEN" | base64)"

ceval run review-suite.json \
  --cmd './my-reviewer --repo "$CEVAL_REPO_DIR" --github "$CEVAL_GITHUB_URL" --out "$CEVAL_OUTPUT_FILE"' \
  --repo-cache ~/.cache/ceval/repos \
  --judge-provider openai-responses \
  --judge-base-url https://muse.internal/v1 \
  --judge-model gpt-5.2 \
  --judge-api-key-env MUSE_AUTH \
  --judge-cache judge-cache.json \
  --trials 3 \
  --out candidate.json
```

### 3. Gate Regressions & Resource Budgets

Pass a previous `SuiteRunResult` JSON to `--baseline` to fail closed on pass-rate regressions, verify expected fixes flipped to 100% pass, and enforce suite-wide and per-case latency, token, and tool-call ratio budgets. With `--baseline`, `ceval run` exits `0` when the baseline gate passes and all trials complete, even when flaky cases match their baseline pass rate; add `--strict` to require every trial to pass. When combined with `--tag` or `--case`, `ceval run` compares only the played subset against its matching baseline cases. Both `ceval run` and `ceval bench` accept the exact same baseline file:

```sh
ceval run suite.json \
  --cmd "$PWD/eval-app.sh" \
  --trials 3 \
  --baseline baseline.json \
  --max-miss 0 \
  --max-drop 0.02 \
  --expect-fix apply-coupon \
  --max-latency-ratio 1.5 \
  --max-tokens-ratio 1.25 \
  --max-tool-calls-ratio 1.5 \
  --out candidate.json

ceval bench candidate.json --k 3 --baseline baseline.json --max-miss 0 --max-drop 0.02
```

### 4. Turn Real Failures into Cases & Replay Step k

Ingest a production trace, extract step `k` into a reusable `SuiteCase` stub, then fork or sweep parameters from that exact step without re-running the prefix:

```sh
# 1. Ingest a trace (OTLP/JSON, PostHog $ai_*, Claude Code, Codex, or AGY)
ceval ingest trace.json --store .ceval --run-id prod-fail-1

# 2. Capture prompt and event context up to step 8 as a SuiteCase JSON stub
ceval capture prod-fail-1 --store .ceval --step 8 --case-id prod-fail-s8 --out case-s8.json

# 3. Replay from step 8 with a new prompt or sweep models and temperatures
ceval fork --store .ceval --run prod-fail-1 --step 8 --mode projected --system-prompt "Check edge cases."
ceval sweep --store .ceval --run prod-fail-1 --step 8 --model gpt-5.2 --model gemini-2.5-pro --temperature 0.0 --temperature 0.4 --blend pareto
```

## Commands

| Command | Description |
| --- | --- |
| `run` | Runs a stateless evaluation suite against any black-box command with tag filters and regression/budget gates. |
| `score` | Scores run logs, Triage JSON reports, Martian 50 evaluations, or Gate 2/3 judge pairs. |
| `bench` | Computes `pass@k`, `pass^k`, clustered standard errors, and regression gates with fail-closed trial isolation. |
| `capture` | Extracts prompt and event context up to step `k` from a run log into a `SuiteCase` JSON stub. |
| `report` | Generates a self-contained offline HTML report for suite A/B diffs (with artifacts) or run waterfalls. |
| `emulate` | Serves the pure-Rust GitHub simulator over localhost HTTP with `/_emulate/*` control routes. |
| `fork` | Forks a recorded run from step `k` with verified prefix replay and two-layer diffing. |
| `sweep` | Runs a bounded concurrent parameter sweep from a prefix step with optional result blending. |
| `ingest` | Imports OTLP/JSON, PostHog `$ai_*`, Claude Code, Codex, or AGY traces into a verified run log. |
| `clean` | Redacts secrets and PII and collapses consecutive identical retries in a run log. |
| `label` | Evaluates stateless labeling and baseline regression rules over a run log. |
| `blend` | Ranks runs or metric inputs via weighted average, Pareto frontier, min-gate, or slice rollup. |
| `export` | Compiles, encodes, and decodes self-verifying `ceval1_` portable proof tokens. |
| `import-harbor` | Imports a single-step Harbor task directory (`task.toml`, `instruction.md`, `tests/test.sh`). `--run` runs only its verifier, on this machine and not in the task's container. |
| `mirror` | Plans a dry-run-by-default GitHub sandbox mirror with issue remapping and mention neutralization. |
| `mcp` | Starts the read-only JSON-RPC 2.0 stdio MCP server confined to a store root. |

## Output & Automation

- Interactive terminals render styled cards and aligned tables.
- Piped stdout and stderr switch to compact TOON output automatically.
- Pass `--json` on supported commands for machine-readable JSON output and structured errors.
- Run `ceval --llms` for a compact command reference or `ceval --schema` for the full CLI JSON schema.
- Run `ceval mcp --store .ceval` for a read-only JSON-RPC 2.0 stdio MCP server exposing run listing, scoring, diffing, fork planning, and Harbor import.

## Workspace Architecture

A four-crate directed acyclic graph enforced by `crates/eval-cli/tests/workspace_boundaries.rs`:

```text
eval-core (L0, WASM-clean) -> eval-sim (L1, WASM-clean) -> eval-drivers (L2) -> eval-cli (L3)
```

- `eval-core` (L0, WASM-clean): Append-only event log, deterministic replay, Gate 1 and generic assertions, baseline policy gating, `pass@k` and `pass^k`, prefix replay, trace ingestion, redaction, labeling, blending, Harbor parsing, and `ceval1_` tokens.
- `eval-sim` (L1, WASM-clean): Pure-Rust GitHub HTTP simulator with `emulate` YAML/JSON config loading, unified diff serving, pagination, temporal cutoffs, and canonical state hashing.
- `eval-drivers` (L2): Host I/O for atomic JSONL and content-addressed stores, bare-repo caching and isolated git checkouts, subprocess execution, Gate 2 System One and Gate 3 multi-provider inference with locked pair caching, Harbor execution, and mirror planning.
- `eval-cli` (L3): The `ceval` binary wiring all 16 subcommands, terminal and JSON formatting, offline HTML report generation, and stdio MCP transport.

## Development

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
