# Frequently asked questions

## Why is the package called `nucifraga` while commands and paths use `mem` and `agent-memory`?

nucifraga was formerly published as `agent-memory`. To avoid breaking existing
installations, CLI commands (`mem`, `mem-mcp`), the Python import path
(`agent_memory`), the default home (`~/.agent-memory`), environment variables
(`AGENT_MEMORY_*`), OS service labels (`com.agent-memory.serve`,
`agent-memory.service`), and the default MCP server name (`agent-memory`)
keep their existing names.

## Why must `mem serve` be the only process opening `memory.duckdb`?

DuckDB enforces a single-writer file lock, and `mem serve` is the only process
designed to hold that lock during normal operation. Hooks, `mem-mcp`, and CLI
commands talk to it over Quack (`localhost:9494` by default) so multiple agents
can read and write concurrently.

Stop the server only for direct file access: `mem migrate`,
`mem sql --direct`, `mem export --direct`, and `mem audit check --direct`.
If you run a login service, `mem service upgrade` handles the stop, migrate,
restart, and verify cycle for you.

## Why do tool-derived memories start quarantined, and why can't an agent approve them?

Tool output is untrusted input, so memories derived from tools stay quarantined
and are excluded from recall until a human approves them with `mem review`.
The MCP `review` tool refuses `approve` so an agent cannot approve its own
quarantined writes. Every client shares the same local bearer token, so this
boundary binds agents using the tools rather than a process writing directly
to the database.

## Why doesn't `AGENT_MEMORY_SESSION` auto-populate in Droid's MCP config?

Droid's MCP `env` block expands shell variables only, not the current Droid
session ID. MCP therefore writes under its own partial session. Captured
`cite` results carry the returned placeholder ID, which links the reply to the
retrieval without requiring the MCP and Droid sessions to match.

## What does `why_answer` prove, and what does it not prove?

`why_answer` records what was returned by recall, what was captured in context,
and what the agent declared it used via `cite`. Those are separate
observations. They trace provenance and attribution, not the model's internal
reasoning.

Ambiguous or MCP-only attribution remains unresolved, and cited zero-result
searches remain visible with `returned = 0`.

## Are automatic Parquet exports a complete backup?

No. The daily snapshots in `~/.agent-memory/export/<timestamp>/` copy the
append-only database tables on the same disk as the database. They do not
include `blobs/` (content over 16 KiB), and no command restores from a Parquet
snapshot. For a safe upgrade or backup, keep a consistent copy of both
`memory.duckdb` and `blobs/` (see [Migration safety](usage.md#migration-safety)).

## How do older v1–v3 judge runs work after upgrading?

New runs use v4 questions and labels, including whole-rule support and a
separate human judgment of whether to store the exact draft. Historical
v1–v3 reports keep their original definitions, and their draft, decide, and
label operations are read-only in the current version. Finish ongoing v3
labeling with the previous application version before upgrading the judge.
Ledger migrations do not rewrite run files.
