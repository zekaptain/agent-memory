# nucifraga documentation

User documentation for **nucifraga**, a local, shared, auditable memory ledger
for AI coding agents built on DuckDB 2.0 and served over Quack.

## User guides

### [Getting started](getting-started.md)

- [Install](getting-started.md#install) (PyPI, Homebrew, or from a checkout)
- [Initialize, start, and verify](getting-started.md#initialize-start-and-verify)
- [Install commands for use outside a checkout](getting-started.md#install-commands-for-use-outside-a-checkout)
- [Choose a home and port](getting-started.md#choose-a-home-and-port)
- [Run the server at login](getting-started.md#run-the-server-at-login-macos-and-linux) (`launchd` and `systemd --user`)
- [Capture sessions](getting-started.md#capture-sessions) (Droid transcript import, Droid hooks, omp / Corvus, spool recovery)
- [Connect your agent through MCP](getting-started.md#connect-your-agent-through-mcp)

### [Usage and operations](usage.md)

- [MCP recall and memory behavior](usage.md#mcp-recall-and-memory-behavior) (`recall`, `recall_events`, `event_context`, `sources`, quarantine, corrections, deduplication)
- [Memories awaiting approval](usage.md#memories-awaiting-approval) (`mem review`)
- [Relations and the graph](usage.md#relations-and-the-graph) (`mem graph entities`, `show`, `resolve`)
- [Asking why](usage.md#asking-why) (`session_summary`, `why_answer`, `memory_history`, Parquet queries)
- [Judge experiments](usage.md#judge-experiments)
- [Admit lessons into memory](usage.md#admit-lessons-into-memory) (`mem admit`)
- [Data directory](usage.md#data-directory)
- [Backups and maintenance](usage.md#backups-and-maintenance) (Parquet snapshots, memory limits, migrations, `--direct`)
- [Migration safety](usage.md#migration-safety) (`mem audit check`, rollout, rollback)
- [Security](usage.md#security)

### [Frequently asked questions](faq.md)

- Naming (`nucifraga` vs. `agent-memory` / `mem`)
- Single-owner `mem serve` lock and when to stop the server
- Quarantine and human-only approval rules
- Droid MCP session IDs and `cite` linking
- What `why_answer` does and does not prove
- Backups (Parquet snapshots vs. `blobs/`)
- Upgrading across v1–v3 and v4 judge runs

### [Contributing](contributing.md)

- [Development checks](contributing.md#development-checks) (`pytest`, `ruff`, `pyrefly`, `mem smoke`)
- [omp capture extension tests](contributing.md#omp-capture-extension-tests)
- [Go labeling helper checks and cache](contributing.md#go-labeling-helper-checks-and-cache)
- [CI workflow](contributing.md#ci-workflow)
- [Schema changes](contributing.md#schema-changes)

## Specs and technical reference

Design documents, specs, and decision records live under
[`docs/agents/`](../agents/).

- [Architecture](../agents/architecture.md): runtime, data model, security
  model, and DuckDB 2.0 behavior.
- [Roadmap](../agents/roadmap.md): planned work, known defects, and open
  decisions.
- [Glossary](../../GLOSSARY.md): project terminology.
- [Decision records](../agents/adr/): choices that are hard to reverse, with
  their reasons.
- [Capture spec](../agents/phase-1-spec.md): payloads, adapters, spool, and
  MCP tools.
- [Judge how-to](../agents/judge-how-to.md): step-by-step judge experiment
  commands.
- [Judge experiment spec](../agents/judge-experiment-spec.md): design for new
  runs and dated as-built notes. The
  [logs of earlier runs](../agents/archive/judge-experiments.md) are archived.
- [Admission spec](../agents/admission-spec.md): calibration, the fitted
  approver, admission review, and safeguards.
- [Contract hardening](../agents/logic-hardening-spec.md): lifecycle, coverage,
  attribution, preflight, and rollout policy.
- [Usefulness experiment](../agents/memory-utility-evaluation-spec.md): design,
  build plan, and dated as-built notes for implemented pieces.
