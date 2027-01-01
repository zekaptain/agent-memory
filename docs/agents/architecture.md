# agent-memory architecture

One local, shared, auditable memory database for AI coding agents, built on
DuckDB 2.0. Every harness writes to the same append-only ledger, so for any
reply an agent gave you can ask: what was it shown, where did that come from,
and what did it do next.

Inspirations: Karpathy's "LLM wiki" idea (curated, human-readable memory that
compounds), duckbrain (DuckDB as an agent brain), and the episodic events /
profile facts / retrieval log split in `example-memory-db-schema.sql`.

This document describes what is built. The project's terms are defined in
[GLOSSARY.md](../../GLOSSARY.md). Planned work, known defects, and open
questions are in [roadmap.md](roadmap.md). Decisions a reader would
otherwise wonder about are recorded under [adr/](adr/). Each subsystem has
its own spec: [capture and in-session tools](phase-1-spec.md), [lifecycle,
coverage, and attribution](logic-hardening-spec.md), [the judge
experiment](judge-experiment-spec.md), and [admission](admission-spec.md).

## Harnesses

| Harness          | Tier | Integration           | Capture                                                     |
|------------------|------|-----------------------|-------------------------------------------------------------|
| Factory Droid    | A    | `hooks.json` + MCP    | Prompts, notifications, and session boundaries from hooks in real time; replies, tool calls, and compactions from the transcript file hooks point at, imported by the same hook command when a turn or the session ends. |
| Mistral Vibe     | A    | `hooks.toml` + MCP    | Tool hooks in real time; prompts and replies from the transcript file. No session or compaction hooks. |
| oh-my-pi (omp)   | A    | TypeScript extension + MCP | Planned. An extension is handed every message, tool call, and compaction in omp's process, as recorded on 2026-11-24. A session stopped by a signal or a time limit raises no stop event. |
| Amp              | B    | plugin API + MCP      | Complete per turn (`agent.end` carries every message); no compaction or session-end events. Threads also live server-side. |
| JetBrains Junie  | C    | MCP only              | Only what the agent logs through MCP tools. Sessions are `capture_completeness = 'partial'`. |

The tier is stored on `agents` and describes capability, not observed
coverage. Only the Droid adapter is shipped (hook payloads and transcript
import). omp's payloads were recorded on 2026-11-24 and its adapter is
not built. The rest of the table describes integrations known from
documentation alone.
`capture_observations` supplies bounded coverage evidence.
`session_summary` keeps recorded completeness separate from observed coverage.
Any registered agent can use the `mem-mcp` tools today. The adapters still
to build are in [roadmap.md](roadmap.md#phases).

## Runtime

```mermaid
flowchart LR
  subgraph each harness
    H[hooks / plugin / extension] --> M[mem-mcp, stdio]
  end
  M -->|quack:localhost:9494 + token| S
  CLI[mem CLI] --> S
  S[mem serve<br/>launchd] --> DB[(memory.duckdb)]
  S --> X[export/latest/*.parquet]
  X --> N[duckdb CLI, notebooks, Znote]
  M -. server down .-> SP[spool/*.jsonl] -. replay .-> M
```

- `mem serve` is the only process that opens `memory.duckdb`. It calls
  `quack_serve` on localhost, then locks itself down (below). It also writes a
  Parquet snapshot when the newest is 24 hours old, because it holds the
  only connection.
- Clients attach with `ATTACH 'quack:localhost:9494' AS mem (TOKEN ...)` and
  run statements on the server. Many clients can write at once; each
  transaction is atomic across tables. Two kinds of client: harness hooks
  call the `mem` CLI directly (`mem event`; a hook takes 0.4 to 0.6 s from
  start to exit, of Droid's 60 s default hook timeout), and
  `mem-mcp` exposes recall, remember, cite, review, relate, graph, and status
  to the agent mid-session. Both fall back to `spool/` when the server is
  unreachable.
- Admin work (migrations, direct export, `mem sql --direct`) opens the file
  directly and needs the server stopped. DuckDB's file lock enforces this and
  the CLI explains it.
- Parquet exports are the offline path: auditing, notebooks, and backups never
  need the server or the token.

Measured on the development machine during Phase 0: about 4 to 5 ms per
single-row insert over Quack, by `mem smoke`.

## Capture

Specified in [phase-1-spec.md](phase-1-spec.md). One
normalised *capture record* (JSONL) feeds a shared pipeline: redaction, blob
spill over 16 KiB, deterministic ids (`uuid5` over agent, harness session,
kind, and source key), pre-read plus insert in one transaction, or the spool
when the server is down. `mem event --harness droid` takes one hook
payload on stdin; `mem ingest --transcript` imports a Droid session file
(every entry type mapped; thinking opt-in). For Droid the transcript is the
record of replies, tool calls, and compactions: a Droid hook names no tool
call, so `mem event` records none from a payload. At `Stop` and
`SessionEnd` it imports what the session's transcript has gained since the
last import, so one hook command does all of capture. `mem hooks install`
writes that command into Droid's hooks file and leaves every other hook
there as it is. `mem records` takes capture records as lines on stdin
from a harness extension, for as long as its input stays open.
`mem ingest --spool` replays, and
`mem serve` drains the spool at startup. A record the ledger rejects, or a
spool line it cannot read, becomes a `capture_error` event and is kept under
`spool/failed/` while the rest of its batch is written. A real transcript
of 999 events imports in about 1.0 s and imports again in 0.65 s; either
command takes 0.3 s to start. No other
harness has an adapter (see [roadmap.md](roadmap.md#phases)).

## In-session tools

`mem-mcp` (stdio, `mcp>=2`) offers `recall`, `remember`, `cite`, `review`,
`relate`, `graph`, and `status`. A recall writes a `memory_recall` event, a
`retrievals` row, and one `retrieval_items` row per memory returned with its
`status_at_recall`, and returns a `retrieval_id` for `cite`. Its strategy is
`fts_bm25_v2` for a query (`fts_bm25_v1` where the database has not had
migration 0010), `recent_v1` for an empty query, and
`graph_hop_v1` for a walk of relations with `graph`. `remember` and `review`
write a `memory_write` event; `remember` dedupes on `(scope, content_hash)`
with a `confirm` action. When the server is down, `recall` returns
`degraded`, and `remember` and `review` queue a spool record that replay
turns into the real memory or review action. `review` refuses `approve`: only
the `human` agent approves a memory, at `mem review`, and replay rejects
a queued approval from any other agent.
`AGENT_MEMORY_AGENT` names the agent; `AGENT_MEMORY_SESSION` shares the
ledger session with hooks when the harness can pass it, otherwise the server
opens its own `partial` session.

The capture writer, these tools, `mem graph`, `mem review`, and admission
take their session and event rows from one module, `capture/session.py`. A
session is therefore the same row whether it is opened online or from the
spool, and every event's content is hashed, measured, and moved to a blob
by one rule.

## Data model

Every table is append-only. Nothing is ever updated or deleted, so the
database is its own audit log. Migration 0001 created the tables and views
below unless a later migration is named.

Vocabulary (seeded by migrations, not writable by clients):
`agents`, `event_kinds`, `memory_types`, `memory_action_types`.

Ledger:

- `sessions`: one row per session (a conversation in a harness, a judge
  run, a day of admission, a `mem graph` command, or an approval or
  retirement at `mem review`), with agent, model,
  project, cwd, `capture_completeness`, and a `VARIANT` metadata column.
- `events`: everything that happened, ordered by `seq` within a session.
  Kinds include `user_msg`, `assistant_msg`, `system_context`, `tool_call`,
  `tool_result`, `memory_recall`, `memory_write`, `compaction`, `decision`,
  `outcome`, and `capture_error`. Large content goes to `blobs/` with
  `blob_ref`, `content_hash`, and `truncated`. `redactions` counts what the
  spool scrubbed. `parent_event_id` links results to calls.
- `capture_observations` (0003): what a capture run actually covered in a
  session: source mode, covered range, parse errors, and exclusions.
  Coverage is read from these rows, not inferred from the agent's tier.

Memory:

- `memories`: curated statements with `scope`, `type`, `key`, `confidence`,
  `importance`, `trust_level` (`user`, `agent`, `tool`, `imported`), validity
  and expiry times, and `supersedes` for corrections.
- `memory_sources`: which events a memory came from (`user_stated`,
  `derived_from`, `supports`, `contradicts`).
- `memory_actions`: the review actions (`quarantine`, `approve`, `retire`,
  `confirm`, `flag_contradiction`, and from 0002 `propose_correction` and
  `merge_lineage`), with actor and reason.
- `memory_deduplications` (0002): a memory recorded as a duplicate of a
  canonical memory.
- `memory_replacements` (0002): an accepted correction. Only this row marks
  the predecessor superseded.
- `memory_correction_work` and `memory_correction_closures` (0002): proposed
  corrections due for acceptance, and the record that closes each one.
  Clients cannot insert correction work; a ledger trigger does.

Retrievals and citations:

- `retrievals`: each recall, with query, scopes, strategy, SQL, params,
  candidate and returned counts, latency.
- `retrieval_items`: each ranked result, its score breakdown, whether it was
  injected into context, and its status at recall time.
- `context_links`: what a reply was based on. A link points at a retrieval,
  a cited memory, or a context event (for example an injected AGENTS.md).
  `link_id` gives each link a stable identity so a replayed capture can skip
  what it already wrote.
- `answer_bindings` (0004, allowed across sessions by 0006): which captured
  reply a `cite` placeholder turned out to be. A later binding can supersede
  an earlier one.

Replay safety: `sessions` is unique on `(agent_id, harness_session_id)`,
because harnesses fire their "session start" hook more than once per session
(resume, clear, after compaction). `events.seq` is the capturer's best-effort
order; hooks can run concurrently, so audits order by `(ts, recorded_at)`.

Derived views:

- `memory_status`: current status of each memory, one of `retired`,
  `deduplicated`, `superseded`, `expired`, `quarantined`, `pending`, or
  `active`, checked in that order. `pending` covers a future `valid_from`
  and a correction that has not been accepted. A proposed correction does
  not hide its predecessor. Memories with `trust_level = 'tool'` require
  approval; confirmation does not approve.
- `active_memories`: what recall may return.
- `memory_eligibility` (0002): the status a memory has on its own merits,
  before an unaccepted correction marks it `pending`.
- `memory_proposal_status` (0002): each proposed correction as `accepted`,
  `conflict`, or `pending`, with the reason a pending one is waiting.
- `memory_history`: one feed of creations, supersessions, and review actions.
- `session_summary`: per-session counts of replies, recalls, compactions, and
  capture errors, plus capability tier and separately observed coverage.
  Placeholders are not counted as captured replies. A session starts at the
  earlier of its row's start and its first event (0008); the row's own start
  is `recorded_started_at`. A session's model, project, title, caller
  (`calling_session_id`), and harness version are what a transcript import
  said of it, then what the latest other observation said, then its row
  (0009).
- `why_answer`: for a reply, every retrieval item, cited memory, and
  context event behind it, each memory's source events and agent, its status
  at recall, and its status now.
- `effective_answer_bindings` and `effective_context_links` (0004): the
  latest binding for each placeholder, and the context links resolved
  through it.

Full-text search: an incremental FTS index on `memories(content, key)`. A
word is a run of letters and digits (0010). The index of 0001 dropped the
digits, and a recall by words names which of the two it read.

Relation graph (no schema change): a relation is a `fact` memory whose `key`
is the normalized triple `subject|predicate|object` and whose `metadata.graph`
holds the display names, entity types, and aliases merged into either end.
`mem-mcp` records them with `relate` and walks them with `graph`, a recursive
CTE over `active_memories` logged as strategy `graph_hop_v1`. Entity resolution
(`mem graph resolve`) reads the relations as a `graph_relations_v1` retrieval,
proposes clusters with a local Ollama model and records
each merge as a superseding row or a `retire` action, so the graph has the same
provenance, status derivation, and `why_answer` coverage as every other memory.
This is the first step of the knowledge-graph layer from Anthropic's cookbook,
adapted to the ledger: extraction is done by the harness agent itself, storage
is append-only, and resolution never rewrites a row. Dedicated `entities` and
`relations` tables are deferred until the trial shows the graph earns them.

## Security model

- Local only. The server listens on localhost, and `AGENT_MEMORY_HOST` must be
  a loopback address.
- One bearer token in `~/.agent-memory/token`, mode 0600. The data directory is
  0700. The CLI refuses a token file that other users can read.
- The token admits every client alike, so the server cannot tell one agent
  from another. A rule about who may do what is kept by the code that
  writes: the MCP tools and spool replay refuse an approval from any agent
  but `human`. It binds agents that use the tools, not a process that
  inserts into the ledger directly.
- Every client statement passes the `mem_authorize` macro. It strips quoted
  literals and identifiers, then allows only `SELECT`, `WITH`, `FROM`,
  `DESCRIBE`, `SHOW`, `EXPLAIN`, `SUMMARIZE`, transaction control, and
  `INSERT` into the thirteen client-writable tables. It rejects comments,
  dollar quotes, `E''` strings, multiple statements in one text, DDL,
  `UPDATE`, `DELETE`, `COPY`, `SET`, `CALL`, `PRAGMA`, `ATTACH`, `query()`,
  and `quack_*` functions.
- After `quack_serve` starts, the server sets `allowed_directories` to the
  export directory, turns off extension autoload and autoinstall, sets
  `enable_external_access = false`, and then `lock_configuration = true`.
  Clients cannot read files even with an allowed `SELECT`, and nobody can
  change those settings.
- The policy applies to both ways a client can reach the server: statements
  run through `CONNECT`, and statements against the attached catalog
  (`INSERT INTO mem.main.agents ...`, `DROP TABLE mem.main.events`, and so
  on). Both are tested.
- Quack on localhost is plain HTTP. The token is a bearer token on the loopback
  interface; it never leaves the machine, and it is not echoed in settings or
  in connection error messages (tested).
- Append-only triggers are the last line: even a direct admin connection cannot
  rewrite history without dropping triggers in a migration.
- The CLI disables local variables in tracebacks, so a crash cannot print the
  token.
- Redaction runs before spool, blobs, and database writes, including observed
  coverage and attribution metadata, and again at replay.

## Verified DuckDB 2.0.0 behavior

Each of these was probed against DuckDB 2.0.0 (CLI and Python wheel) before the
schema was written. The tests pin the ones the design depends on.

| Behavior | Consequence |
|----------|-------------|
| Trigger bodies must be DML; `SELECT` is not allowed. | Guards raise with `INSERT INTO _append_only_guard SELECT error(...) FROM o`. |
| `BEFORE` triggers cannot use transition tables. | Guards are `AFTER ... REFERENCING OLD TABLE ... FOR EACH STATEMENT`. Zero-row updates and deletes pass. |
| A trigger cannot modify its own table ("recursive trigger chain"). | Status cannot be kept in a column updated by triggers. Status is derived in views instead. |
| `INSERT OR IGNORE` and `ON CONFLICT` run as `MERGE`, which fails on tables with triggers. | Idempotent writes pre-read existing ids and insert only the missing rows (below). |
| An `INSERT ... SELECT ... WHERE NOT EXISTS (SELECT ... FROM mem.main.t)` through the attached Quack catalog fails: "multiple streaming scans + insert in the same query are not currently supported". | The writer looks up incoming event IDs and their parent IDs in batches of 500, filters client-side, and inserts. Deterministic ids make a lost race a duplicate-key error, which triggers a re-read and a retry, up to three times. |
| Within one `INSERT` statement, a self-referencing foreign key (`events.parent_event_id`) is checked before the statement's own rows are indexed, so a child in the same statement as its parent fails. | `MemoryClient.insert` accepts ordered `(table, rows)` pairs; the writer sends one statement per parent depth, parents first, all in one transaction. |
| A column alias on `match_bm25(...)` cannot be referenced ("expression has side effects"). | Recall wraps the FTS call in a CTE and joins on it. The FTS tokenizer keeps curly quotes attached to words, so queries are lowercased and stripped of punctuation first. |
| Bound parameters are not forwarded through the attached catalog either (`WHERE x = ?` fails). | Lookups by id use `sql_literal` over validated UUIDs; content never enters SQL text except the recall query, which is literal-quoted and tested against injection. |
| Foreign keys (including self-references) work with the guards, and are checked before `AFTER` triggers. | FKs are on. Changing a referenced row fails with a foreign-key error before the guard fires; both reject it. |
| Incremental FTS triggers coexist with the guards; a UUID key works. | FTS on `memories` with `incremental = 1`. |
| The default `ignore` pattern of `create_fts_index` drops every character that is not a letter. `drop_fts_index` and `create_fts_index` run inside a transaction, on a guarded table that holds rows. | Migration 0010 builds the index again with a pattern that keeps digits, so a number is a word. |
| `ALTER TABLE ... ADD COLUMN` works on guarded tables and keeps the guards. | Future migrations can add columns. |
| `VARIANT` round-trips through Parquet and over Quack. | Payload and metadata columns are `VARIANT`. |
| Quack does not forward bound parameters, and `RETURNING` does not work for Quack inserts. | The client stages rows in a local temp table with normal parameters, then runs `INSERT INTO mem.main.t SELECT ... FROM stage`, which Quack streams as data. Values never appear in SQL text. |
| The Python client splits a multi-statement string and sends each statement separately. | Each statement is authorized on its own, so a denied statement cannot ride behind an allowed one. Earlier statements in the batch still run. |
| `now()` is fixed per transaction, and `uuidv7()` is not monotonic within a millisecond. | Review order uses `(created_at, rowid)`. On append-only tables `rowid` follows insertion order within a transaction and commit order across transactions. |
| `enable_external_access`, `allowed_directories`, and `lock_configuration` can be set after `quack_serve`. | Lockdown happens after the listener is up. |
| The Python client needs `pytz` to fetch `TIMESTAMPTZ`. | `pytz` is a dependency. |
| A `COPY` to Parquet that keeps a table's order holds what it has read and not yet written, 122,880 rows on every thread, and fails under a memory limit smaller than that. With `PRESERVE_ORDER false` and `ROW_GROUP_SIZE_BYTES` it writes as it reads. | `events` is copied unordered in row groups of 8 MB (see "Operations"). |
| `memory_limit` counts the pages DuckDB keeps and what a query works with, not all the process holds. | The server holds more than its limit, and far more while a client takes a large result (see "Operations"). |
| DuckDB removes its temporary files when it closes. A process that is killed leaves them, and they stay until a later process first writes temporary files of its own. | `mem serve` deletes them when it starts. |

## Operations

- Install the user service with `mem service install` (`launchd` on macOS,
  `systemd --user` on Linux; see [getting-started.md](../humans/getting-started.md#run-the-server-at-login-macos-and-linux)). `scripts/com.agent-memory.serve.plist`
  is kept as a reference template. On stop or unload, the service manager sends
  `SIGTERM`; the server stops Quack, checkpoints, and closes the file.
- Migrations: run `mem service upgrade` (read-only `mem audit check`, stop,
  `migrate`, restart, `mem smoke --live`), or stop the service, run
  `mem migrate`, and start it again. Applied migrations are checksummed and
  immutable; edits require a new migration.
- Backups: the daily Parquet snapshot in `export/<timestamp>/`, with
  `export/latest` pointing at the newest. A snapshot is two things: what
  is read without the server, and a second copy of the tables. Both need
  only the newest, because the tables only grow and a snapshot holds all
  that an older one does. So the server keeps the newest two
  (`--export-keep`), the second for a reader that opened it as the latest
  and in case the newest cannot be read. It kept 14 until 2026-11-14,
  which were about three quarters of what a home took on disk. A snapshot
  is on the same disk as the database and holds no blobs, and no command
  restores from one. A snapshot holds the ledger as it was at one
  moment. The server, and `mem export --direct`, copy every
  table in one transaction. `mem export` through a running server cannot
  hold the tables still, because each statement a client sends sees the
  server as it is then. It counts every table in one statement after
  copying them, which is enough because the tables only grow, copies them
  again if one grew meanwhile, and after three tries publishes nothing and
  exits 1. A file copy of `memory.duckdb` is only consistent while the
  server is stopped.
- The server exports when its newest snapshot is as old as the interval
  (`--export-interval-hours`, 24 by default). It tells the snapshot's
  age from the name of its directory and the wall clock: when it
  starts, so a home with no snapshot gets one then, and an interval
  after each export from then on. Until 2026-11-22 it counted the
  interval from its own start, on a clock that stops while the machine
  sleeps (`time.monotonic`). A server restarted every day never
  exported, and on one laptop that clock was 83 hours behind the wall
  clock 290 hours after boot. A snapshot named in the future, by a
  clock that was wrong, puts the next export off by one interval at
  most. A failed export is logged and tried again ten minutes later, or
  an interval later where that is sooner; it does not stop the server.
- Every table but `events` is copied in the order its rows were written,
  which views break ties by (`rowid`). `events.parquet` holds every
  event, not in that order: events are copied as they are read, in row
  groups of 8 MB. Copied in order, DuckDB holds what it has read and
  not yet written, 122,880 rows at a time on every thread. That was 15
  to 35 GB for a million events, and under a memory limit the copy ran
  out of memory, in the server and in `mem export` alike. Nothing reads
  the order events were written in. Each event has its `seq`, no view
  breaks a tie between two events by `rowid`, and an event cannot be
  inserted in the statement that inserts its parent, whatever the order.
- Memory: `mem serve` sets DuckDB's `memory_limit` before it serves, to
  10% of the machine's memory unless `--memory-limit` gives a size or
  another share. DuckDB's own limit is 80%, and it keeps what it reads
  until it holds that much: on 10 million events the server process
  held 26 GiB after a content search and an audit, and went on holding
  it. Limited to 10%, which was 4.7 GiB there, it held 5.7 GiB after
  the same reads, and hooks took what they did before. Past the limit
  DuckDB lets go of what it read. A query that needs more than the
  limit at once writes the rest to `memory.duckdb.tmp/` beside the
  database, or fails with an out-of-memory error when what it holds
  cannot be written there. The default is a share because what a query
  needs grows with the threads it runs on, one for each core: on 18
  threads and 10 million events the judge's read of every turn failed
  with 1 GB and completed with 2. The limit is set before the
  configuration is locked, so no client can raise it. It bounds what
  DuckDB counts, which is not all the process holds: about 1 GiB more at
  rest, and 20 GiB while `mem export` copied those events through a
  server limited to 4.7. "Growth" in the [roadmap](roadmap.md) has the
  measurements.
- A server that is killed while a query writes to `memory.duckdb.tmp/`
  leaves its temporary files there, 4 GB of them in one case. DuckDB
  removes them only when a later process first writes temporary files
  of its own, so `mem serve` deletes them when it starts and says how
  much they held.
- While it serves, `mem serve` also applies corrections that have come due,
  once a second. A failed pass, like a failed export, is printed with the
  name of the step and tried again; neither stops the server.
- Health: `mem smoke --live` runs read-only checks against the running server.
  `mem spool status` shows what is waiting for the server and what it
  rejected; `mem ingest --spool` replays the waiting records (the server
  also does this at startup). Rejected records are kept under
  `spool/failed/` and recorded as `capture_error` events; `mem spool retry`
  returns them to the spool. A replayed file moves to `spool/done/`, and
  every replay deletes the files replayed more than 30 days ago. Only a
  replay adds to that directory, so no timer is needed to keep it bounded.
- Redaction runs in the capture pipeline (`agent_memory.capture.redact`),
  before the spool and before the ledger, and again at replay so a rule added
  later still covers queued records. The server token is always a rule.

## Migrations after 0001

See [logic-hardening-spec.md](logic-hardening-spec.md) for the approved
transition rules and
[memory-utility-evaluation-spec.md](memory-utility-evaluation-spec.md) for
the usefulness experiment, which is designed and not built.

- Migration 0002 separates correction proposal from durable acceptance,
  preserves queued identities through deduplication links, and records due
  work without reviving withdrawn predecessors.
- Migration 0003 adds append-only capture observations and bounded coverage.
- Migration 0004 adds correctable bindings and keeps misses in
  `why_answer`. Historical retrieval status snapshots remain intact.
- Migration 0005 registers the `judge` agent, so that a verdict is recorded
  as a machine's work, and removes `memory_correction_work` from the
  tables a client may insert into.
- Migration 0006 lets a binding join a placeholder and a captured
  reply that belong to different harness sessions.
- Migration 0007 registers the `admission` agent, so that admission no
  longer writes as `judge`
  ([ADR 0009](adr/0009-admission-writes-as-its-own-agent.md)).
- `mem audit check` provides read-only, ID-based preflight diagnostics,
  including an old-schema direct mode. Live rollout requires separate
  approval and a verified backup including blobs.
- Judge v4 adds exact-rule support and draft-specific admission ground truth.
  Its release is separate from schema migration; finish existing labeling
  with the prior application version first.
