<div align="center">

# nucifraga

[Install](#install) • [Documentation](docs/humans/index.md) • [FAQ](docs/humans/faq.md) • [Roadmap](#roadmap) • [Contribute](#contribute)

[![PyPI](https://img.shields.io/pypi/v/nucifraga?style=flat-square&color=58839b)](https://pypi.org/project/nucifraga/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blueviolet?style=flat-square)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/zekaptain/nucifraga/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/zekaptain/nucifraga/actions/workflows/ci.yml)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue?style=flat-square)](LICENSE)

</div>

---

### Table of Contents
- [Introduction](#introduction)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Install](#install)
- [Roadmap](#roadmap)
- [Getting help](#getting-help)
- [Contribute](#contribute)
- [License](#license)

# Introduction

> [!NOTE]
> Nutcracker birds ([*Nucifraga*](https://en.wikipedia.org/wiki/Nutcracker_(bird)))
> are known to store up to 98,000 pine nuts in a season, some as
> far as 20 mi away from the parent trees, and then correctly remember
> where 75% to over 90% of them are buried 7–8 months later!


Named after the Nutcracker bird genus, **nucifraga** is a local, shared, auditable
memory ledger for AI coding agents. It stores session history and curated memories in
DuckDB 2.0 and serves local clients over Quack.

Its design follows four principles:

- **Append-only history.** Corrections supersede or retire records; nothing is
  overwritten or deleted in place.
- **Provenance first.** Trace what an agent was shown, where that information
  came from, and which memories or events it declared it used.
- **Local by default.** One server process listens only on loopback with a
  private bearer token. Remote model calls require explicit opt-in.
- **Human-gated trust.** Tool-derived memories start quarantined until a human
  approves them. Agents cannot approve their own writes.

Check the [FAQ](docs/humans/faq.md) for answers to common questions about the
rename, locking, quarantine, backups, and attribution limits.

# Features

- **Append-only DuckDB 2.0 + Quack ledger** with deterministic capture IDs,
  secret redaction, content-addressed `blobs/` spill over 16 KiB, and offline
  [Parquet snapshots](docs/humans/usage.md#backups-and-maintenance).
- **Session capture** for Factory Droid (hooks and transcript import),
  oh-my-pi via [Corvus](https://github.com/zekaptain/corvus) (or legacy
  `mem extension`), and MCP-only harnesses (Amp, JetBrains Junie).
  Offline writes queue in `spool/` and replay automatically.
  See [Capture sessions](docs/humans/getting-started.md#capture-sessions).
- **MCP server (`mem-mcp`)** exposing `recall`, `recall_events`,
  `event_context`, `remember`, `cite`, `review`, `relate`, `graph`, `sources`,
  and `status`. See
  [MCP setup](docs/humans/getting-started.md#connect-your-agent-through-mcp)
  and [recall behavior](docs/humans/usage.md#mcp-recall-and-memory-behavior).
- **Human review and quarantine** via the interactive `mem review` terminal UI
  (or `--plain` and scriptable `list`/`approve`/`retire` subcommands). See
  [Memories awaiting approval](docs/humans/usage.md#memories-awaiting-approval).
- **Relation graph and local entity resolution** built on ordinary `fact`
  memories, browsable with `mem graph` and merged with local Ollama via
  `mem graph resolve`. See
  [Relations and the graph](docs/humans/usage.md#relations-and-the-graph).
- **Provenance and coverage SQL views** (`session_summary`, `why_answer`,
  `memory_history`) queryable live with `mem sql` or offline against Parquet
  exports. See [Asking why](docs/humans/usage.md#asking-why).
- **Managed login services** for macOS (`launchd`) and Linux (`systemd --user`)
  with in-process log rotation, scoped labels, and safe `mem service upgrade`
  migrations. See
  [Run the server at login](docs/humans/getting-started.md#run-the-server-at-login-macos-and-linux).
- **Judge experiments and lesson admission** to evaluate candidate lessons in
  a separate home and admit calibrated lessons into memory as quarantined
  entries. See the [judge how-to](docs/agents/judge-how-to.md) and
  [admission spec](docs/agents/admission-spec.md).

# Prerequisites

- **Required:**
  - macOS or Linux
  - [uv](https://docs.astral.sh/uv/) or Homebrew
  - Python 3.12 or newer (uv installs it if needed)
  - Network access on the first `mem init`, to download the DuckDB `fts` and
    `quack` extensions
- **Optional:**
  - Local [Ollama](https://ollama.com/) for `mem graph resolve`, judge runs,
    and lesson admission
  - Go 1.26.4 or newer for the full-screen blinded labeling interface
    (`--plain` works without Go)
  - DuckDB CLI for querying exported Parquet files without the server

# Install

```sh
uv tool install nucifraga
# or
brew install zekaptain/tap/nucifraga

mem init
mem serve
```

Then read [Getting started](docs/humans/getting-started.md) to run the server
at login, install from a checkout, wire session capture, and configure MCP.

Other `mem` commands you will use often:

- `mem service install` to run `mem serve` automatically at login (`launchd` or
  `systemd --user`).
- `mem hooks install` to wire Factory Droid session capture into
  `~/.factory/hooks.json`.
- `mem review` to triage quarantined memories awaiting human approval.
- `mem sql "..."` to query `session_summary`, `why_answer`, and
  `memory_history`.
- `mem smoke --live` to run a read-only check against the running server.
- `mem audit check` to run read-only migration preflight diagnostics.

> [!NOTE]
> Formerly published as `agent-memory`. CLI commands (`mem`, `mem-mcp`), the
> Python import path (`agent_memory`), the default home (`~/.agent-memory`),
> environment variables (`AGENT_MEMORY_*`), OS service labels
> (`com.agent-memory.serve`, `agent-memory.service`), and the default MCP
> server name (`agent-memory`) keep their existing names.

# Roadmap

Storage, capture (Droid hooks + transcript import, omp extension), MCP tools,
the relation graph, lifecycle/coverage/attribution hardening, judge
experiments, and production lesson admission are implemented.

- [Roadmap](docs/agents/roadmap.md): planned work, known defects, and open
  decisions.
- [Architecture](docs/agents/architecture.md): runtime, data model, security
  model, and DuckDB 2.0 behavior.
- [Glossary](GLOSSARY.md): project terms.
- [Decision records](docs/agents/adr/): hard-to-reverse decisions and their
  reasons.

# Getting help

- Browse the [user documentation](docs/humans/index.md):
  - [Getting started](docs/humans/getting-started.md): install, login service,
    capture, spool recovery, and MCP setup.
  - [Usage and operations](docs/humans/usage.md): recall semantics, review,
    graph, SQL queries, judge/admission, backups, migration safety, and
    security.
  - [FAQ](docs/humans/faq.md): common questions on naming, locking,
    quarantine, Droid sessions, backups, and judge versions.
- Add `--help` to any command (for example `mem ingest --help`).
- Run `mem smoke --live` to verify server connectivity, `mem spool status` to
  check queued or rejected records, and `mem audit check` before upgrading.
- Search or open an issue on
  [GitHub Issues](https://github.com/zekaptain/nucifraga/issues).

# Contribute

Contributions are welcome. Read the
[Contributing guide](docs/humans/contributing.md) for development checks
(`pytest`, `ruff`, `pyrefly`, `mem smoke`), omp extension tests, Go labeling
helper checks, schema migration rules, and the
[CI workflow](.github/workflows/ci.yml).

# License

nucifraga is licensed under the [GNU Affero General Public License](LICENSE),
version 3 or any later version (`AGPL-3.0-or-later`). This license grants no
rights to the memories or session data stored in your ledger.
