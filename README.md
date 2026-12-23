# ceval

`ceval` is a stateless, local-first evaluation engine shipped as a single Rust binary. It runs black-box evaluation suites, deterministic and LLM-judged scoring, GitHub simulation, trace pipelines, and offline HTML diffs with no external database or background daemon.

## Install & Build

Requires Rust 1.91 or later.

```sh
cargo build --release --bin ceval
```

The binary builds to `target/release/ceval`.

## Quick Start

Run a suite against any black-box subject command, score reports with fail-closed Gate 1 checks and optional cached Gate 2/3 judging, gate regressions with clustered statistics, and render an offline A/B HTML diff:

```sh
# 1. Run a stateless black-box suite (3 trials per case, isolated checkouts)
ceval run suite.json \
  --cmd './my-agent --repo "$CEVAL_REPO_DIR" --out "$CEVAL_OUTPUT_FILE"' \
  --trials 3 \
  --concurrency 4 \
  --out candidate.json

# 2. Score a report with fail-closed Gate 1 checks and cached Gate 2/3 judging
ceval score report.json \
  --case case.json \
  --judge-provider openai-responses \
  --judge-api-key-env OPENAI_API_KEY \
  --judge-cache judge-cache.json \
  --json

# 3. Compute pass@k, pass^k, clustered 95% CI, and check a baseline regression budget
ceval bench candidate.json \
  --k 3 \
  --baseline baseline-passed.json \
  --max-miss 0 \
  --max-drop 0.02

# 4. Generate a self-contained offline HTML A/B diff report
ceval report --suite-base base.json --suite-cand candidate.json --out diff.html
```

## Commands

| Command | Description |
| --- | --- |
| `run` | Runs a stateless single-shot evaluation suite against an opaque black-box command. |
| `score` | Scores run logs, Triage JSON reports, Martian 50 evaluations, or Gate 2/3 judge pairs. |
| `bench` | Computes `pass@k`, `pass^k`, clustered standard errors, and regression gates with fail-closed trial isolation. |
| `report` | Generates a self-contained offline HTML report for suite A/B diffs or run waterfalls. |
| `emulate` | Serves the pure-Rust GitHub simulator over localhost HTTP with `/_emulate/*` control routes. |
| `fork` | Forks a recorded run from step `k` with verified prefix replay and two-layer diffing. |
| `sweep` | Runs a bounded concurrent parameter sweep from a prefix step with optional result blending. |
| `ingest` | Imports OTLP/JSON, PostHog `$ai_*`, Claude Code, Codex, or AGY traces into a verified run log. |
| `clean` | Redacts secrets and PII and collapses consecutive identical retries in a run log. |
| `label` | Evaluates stateless labeling and baseline regression rules over a run log. |
| `blend` | Ranks runs or metric inputs via weighted average, Pareto frontier, min-gate, or slice rollup. |
| `export` | Compiles, encodes, and decodes self-verifying `ceval1_` portable proof tokens. |
| `import-harbor` | Imports a Harbor task directory (`task.toml`, `instruction.md`, `tests/test.sh`) and optionally runs its verifier. |
| `mirror` | Plans a dry-run-by-default GitHub sandbox mirror with issue remapping and mention neutralization. |
| `mcp` | Starts the read-only JSON-RPC 2.0 stdio MCP server confined to a store root. |

## Suite Format

`ceval run` accepts JSON or TOML suite manifests (`SuiteManifest`). Remote `repo` URLs (`https://`, `ssh://`, `git@`, `file://`) are shallow-cached as bare repos under `--repo-cache` (default `$TMPDIR/ceval-repo-cache`) before per-trial isolation. Each trial receives `CEVAL_CASE_ID`, `CEVAL_REPO_DIR`, `CEVAL_BASE_SHA`, `CEVAL_HEAD_SHA`, `CEVAL_GITHUB_URL`, `CEVAL_OUTPUT_FILE`, and `CEVAL_TRIAL` in its environment.

```json
{
  "name": "auth-review-smoke",
  "cases": [
    {
      "id": "auth-sig-check",
      "repo": "./fixtures/auth-repo",
      "base_sha": "HEAD~1",
      "head_sha": "HEAD",
      "expected_verdict": "request_changes",
      "cluster_id": "auth-repo",
      "golden_findings": [
        {
          "id": "missing-sig-verify",
          "file": "src/auth.rs",
          "line": 42,
          "severity": "high",
          "description": "Missing token signature verification"
        }
      ]
    },
    {
      "id": "clean-refactor",
      "repo": "./fixtures/auth-repo",
      "clean_pr": true,
      "expected_verdict": "approve",
      "cluster_id": "auth-repo"
    }
  ]
}
```

## Output & Automation

- Interactive terminals render styled tables and cards.
- Piped stdout and stderr switch to compact TOON output automatically.
- Pass `--json` on supported commands for machine-readable JSON output and structured errors.
- Run `ceval --llms` for a compact command reference or `ceval --schema` for the full CLI JSON schema.
- Run `ceval mcp --store .ceval` for a read-only JSON-RPC 2.0 stdio MCP server exposing run listing, scoring, diffing, fork planning, and Harbor import.

## Workspace Architecture

The workspace is a four-crate directed acyclic graph enforced by `crates/eval-cli/tests/workspace_boundaries.rs`:

```text
eval-core (L0, WASM-clean) -> eval-sim (L1, WASM-clean) -> eval-drivers (L2) -> eval-cli (L3)
```

- `eval-core` (L0, WASM-clean): Append-only event log, deterministic state replay, Gate 1 checks, suite scoring, `pass@k` and `pass^k` statistics, prefix replay, trace ingestion, redaction, labeling, blending, Harbor parsing, and `ceval1_` tokens.
- `eval-sim` (L1, WASM-clean): Pure-Rust GitHub HTTP simulator with `emulate` YAML/JSON config loading, unified diff serving, pagination, temporal cutoffs, and canonical state hashing.
- `eval-drivers` (L2): Host I/O for atomic JSONL and content-addressed stores, isolated git checkouts, black-box subprocess execution, Gate 2 System One and Gate 3 multi-provider inference with locked pair caching, Harbor execution, and mirror planning.
- `eval-cli` (L3): The `ceval` binary wiring all 15 subcommands, terminal and JSON formatting, offline HTML report generation, and stdio MCP transport.

## Development

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```
