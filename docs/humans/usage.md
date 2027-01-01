# Usage and operations

Daily workflows, querying, judge and admission commands, backups, migration
safety, and the security model for **nucifraga**.

For installation, login services, capture setup, and MCP configuration, see
[Getting started](getting-started.md).

## MCP recall and memory behavior

`recall` matches whole words, and a word is a run of letters and digits:
`0009` finds a memory about migration 0009, and `python` does not find
`python3`. A home that has not had migration 0010 finds nothing by a
number (see [Migration safety](#migration-safety)).

`recall_events` searches past captured events by text with no
write-maintained index (`strategy = "event_text_v1"`), recording a
retrieval, one `retrieval_event_items` row per returned event, and
misses on the same recall path. It returns matching `user_msg` and
`assistant_msg` events grouped by session, each with its best match and
surrounding context (`context_window`, default `1`), bounded by
`max_sessions` (default `5`) and `max_chars` (default `6000`). By
default it reads sessions of the caller's project only (`[<project>]`);
pass other project names or `["*"]` in `scopes` to read outside the
current project, and pass `since` (ISO-8601 timestamp) to bound the
scan by time span. `memory_recall` and `memory_write` events are never
returned; `tool_call` and `tool_result` require `include_tools=true`
and are framed as untrusted data. Every returned event passes
`quarantine.screen_text` and blob-spilled content is named by
reference. Pass `retrieval_id` and `context_event_ids` to `cite` when
relying on returned events so `why_answer` records the citation with
its retrieval. `mem bridge` exposes the same `recall_events` operation
over NDJSON stdio.

`event_context` reads further into a captured session after recalling an
event, without a new text query. Pass `event_id` to read a bounded number
of events before and after it in the same session (`before` and `after`,
default `2`, clamped to `0..10`; recorded under
`strategy = "event_neighbors_v1"`), or pass `session_id` to read the
session's opening and closing messages (`first` and `last`, default `3`,
clamped to `0..10`; recorded under `strategy = "session_edges_v1"`). Both
modes record `retrieval_event_items` through `run_recall`, default
`scopes` to `[<project>]` only, bound output by `max_chars` (default
`6000`, clamped to `200..16000`) and report `truncated`, omit
`tool_call`/`tool_result` unless `include_tools=true` (framed as untrusted
data), screen raw text with `quarantine.screen_text`, and name blob-spilled
content by reference (`blob_ref`, `blob_hash`, `content_spilled=true`)
without inlining it. `mem bridge` exposes the same `event_context`
operation over NDJSON stdio.

`sources` expands the linked events behind an active memory through the
recorded recall path (`strategy = "memory_sources_v1"`), returning a
`retrieval_id` for `cite`. By default it returns `user_msg` and
`assistant_msg` events only; `tool_call` and `tool_result` events require
`include_tools=true` and are framed as untrusted data. Every raw event
passes `quarantine.screen_text` before return (flagged text is replaced
with a quarantine placeholder), content spilled to `blobs/` is named by
reference rather than inlined, truncation is reported when `max_events` or
`max_chars` is reached, and project scopes default to `["global",
<project>]` so events from another project are withheld unless explicitly
requested. `mem bridge` exposes the same `recall` fields and `sources`
operation over NDJSON stdio.

Memories derived from tools start quarantined. Only a human approves one,
with `mem review` (see
[Memories awaiting approval](#memories-awaiting-approval)). The
`review` tool refuses `approve` and tells the agent to ask you. If the
server is down, `recall` returns `degraded: true` and writes are queued
to the spool.

A correction proposes a replacement. The previous fact stays available
until the replacement is approved when required, valid, and accepted.
Acceptance permanently supersedes the previous fact. Retiring, expiring,
or quarantining the replacement does not restore it. A future-dated fact is
not eligible before `valid_from`; `valid_to` and `expires_at` are exclusive
upper bounds. Confirmation is evidence, not approval.

Queued write IDs remain traceable if replay finds a duplicate. Inspect
`memory_deduplications` for their canonical identity; ordinary supersession
does not redirect later review actions.

## Memories awaiting approval

A quarantined memory is not recalled until a human approves it. With the
server running, triage waiting memories interactively at a terminal:

```sh
uv run mem review --scope my-project
```

`mem review` walks through waiting memories oldest first, lets you
approve or retire each one with an optional custom audit reason (or a
default reason when left blank), and opens full provenance (`p`) and the
review guide (`?`) on demand. Use `--limit N` to cap a sitting, `--scope`
(repeatable) to filter scopes, or `--plain` for numbered prompts without
the full-screen terminal UI. Interactive review requires a human at a
terminal and refuses piped input even with `--plain`.

You can also list waiting memories or act on one by its ID:

```sh
uv run mem review list --scope my-project
uv run mem review approve <memory-id> --reason "checked against the runbook"
uv run mem review retire <memory-id> --reason "the service was renamed"
```

`list` prints each memory awaiting approval with its scope, the agent
that wrote it, why it awaits approval, and any memory that approving it
would replace. Without `--scope` it reads every scope. `approve` shows
the memory and asks for `y` typed at a terminal. It refuses piped input,
and it refuses a memory that is not awaiting approval. `retire` withdraws
any memory for good and does not ask. Both require `--reason` and are
recorded as a review action by the `human` agent.

For the lessons that admission wrote, use admission review
(`mem admit review`) instead (see
[Admit lessons into memory](#admit-lessons-into-memory)). It also keeps
your answer as an example for the fitted approver.

## Relations and the graph

Use the MCP `relate` tool to record facts such as
`("payments-api", "owned by", "Dana")`.

### Browse relations

Replace `my-project` and `payments-api` with your scope and entity:

```sh
uv run mem graph entities --scope my-project
uv run mem graph show payments-api --hops 2 --scope my-project
```

Traversal follows active relations in either direction, from 1 to 3 hops.
Name matching ignores case and punctuation. Results include a `retrieval_id`
for `cite`; even searches with no results are logged for `why_answer`.
`entities` reads every relation in the scopes, and that read is logged as a
retrieval too.

### Merge names that refer to the same entity

Have Ollama running with `qwen3:8b` installed. Use `--model` and `--host`
to choose a different model or local endpoint.

First, preview the proposed merges:

```sh
uv run mem graph resolve --scope my-project
```

After reading the proposal, rerun with `--apply` to record merges:

```sh
uv run mem graph resolve --scope my-project --apply
```

Each run logs the relations it read as a retrieval and prints its id. A
recorded merge names that retrieval, so you can see later what the proposal
was drawn from.

The model is asked about one block of entities at a time. If it returns
no usable clusters for a block, the merges from the other blocks are still
shown, and recorded with `--apply`. The command then names the block that
failed and why, and exits 1. If a block keeps failing, a smaller
`--block-size` gives the model less to cluster at once. If the model
server cannot be reached, the remaining blocks are not tried and the
output says how many.

Nothing is rewritten in place:

- Relations are ordinary `fact` memories, not separate graph tables.
  Repeating the same triple in the same scope confirms it.
- A merge accepts relations under the canonical name, preserving aliases
  and sources even when the canonical relation already exists. A relation
  between the two merged names is retired.
- Unmatched names stay unchanged. Correct a bad merge by superseding again.

See the [architecture](../agents/architecture.md#data-model) for storage details.

## Asking why

Use these queries to inspect the ledger. Replace `<event id>` with the
event ID of the reply you want to trace:

```sh
# Recent sessions, with capture tier and counts
uv run mem sql "SELECT * FROM session_summary ORDER BY started_at DESC LIMIT 10"

# What a reply was based on, and where each memory came from
uv run mem sql "SELECT via, rank, memory_content, status_at_recall, memory_status_now,
                       source_kind, source_agent_id, source_content
                FROM why_answer WHERE answer_event_id = '<event id>'"

# Everything that happened to memories, in order
uv run mem sql "SELECT * FROM memory_history ORDER BY ts DESC LIMIT 20"
```

Add `--json` to `mem sql` for JSON output. Use `-` as the query to read SQL
from stdin.

Harness tier describes capability. `session_summary.capture_completeness`
comes from observations, while `recorded_capture_completeness` preserves the
original session assertion. Transcript imports report their coverage
boundary and exclusions; they do not prove coverage of later activity.
Old full-capture assertions without evidence are labeled unverified.
`session_summary.started_at` is the earliest the ledger knows of a
session: its row's start or its first event, whichever is earlier.
`recorded_started_at` is the row's own. The summary's `model`, `project`,
`title`, `calling_session_id`, and `harness_version` are what a
transcript import said of the session where one did: a hook knows few
of them.

`cite` can return a placeholder before the reply has been imported.
`answer_bindings` records a reply only when captured turn evidence uniquely
identifies it. `why_answer` exposes the effective reply, original
placeholder, and raw link IDs. Ambiguous or MCP-only attribution remains
unresolved. Cited zero-result searches remain visible with `returned = 0`.
Returned, captured in context, and declared used are separate observations,
not proof of the model's reasoning.

If you have the DuckDB CLI installed, you can query an export without the
server or token. First create the export while the server is running:

```sh
uv run mem export
duckdb -c "FROM '$HOME/.agent-memory/export/latest/events.parquet' LIMIT 5"
```

## Judge experiments

See [Running judge experiments](../agents/judge-how-to.md) for the command order,
options, model choices, and how to resume a run. Experiments use a separate
home and port; drafted lessons never enter the memory ledger.

- The default labeling interface is full-screen and blinded.
  It requires Go 1.26.4 or newer; its first build may need network access.
- Add `--plain` to `judge label` for numbered prompts without Go or cursor
  controls. Pipes and `TERM=dumb` select this mode automatically.
- Both interfaces use the same labeling, resume, and edit-history rules.
  Never label against the production home.

New runs use v4 questions and labels, including whole-rule support and a
separate human judgment of whether to store the exact draft. Turn-level
worth is not draft admission ground truth. Historical v1–v3 reports keep
their original definitions; their draft/decide/label operations are
read-only in the new version. Finish ongoing v3 labeling with the previous
application version before upgrading the judge. Ledger migrations do not
rewrite run files.

## Admit lessons into memory

Admission is separate from the sealed judge experiment. It reads captured
production turns and writes their lessons as quarantined memories, which
then await approval. Auto mode is off by default.

First create, human-label and freeze a **v4** experiment run such as
`exp5`. Older turn labels and unlabeled model verdicts cannot train the
approver. Then, with the production server running:

```sh
uv run mem admit import-labels --from "$HOME/.agent-memory-judge/judge/exp5"
uv run mem admit fit
uv run mem admit status
uv run mem admit enable --shadow
uv run mem admit run
uv run mem admit review --day 2026-11-10
```

Defaults use local Ollama models: `gemma4:26b` for drafting and judging,
`nomic-embed-text` for lesson embeddings. All commands need the
`admission` agent row, which migration 0007 adds, and `mem admit run`
reads sessions through the view of migration 0009. If either is missing,
stop the server, run `mem migrate`, then restart it.

Admission review approves or retires exact lessons and samples 30
discarded ones by default. Add `--plain` for numbered prompts, or
`--again` to correct saved answers. Refit afterwards to refresh the
approver and its held-out estimate. `mem admit enable --auto` refuses
unless held-out precision is at least 0.8 over 20 scored writes. A refit
returns to shadow mode.

See the [admission spec](../agents/admission-spec.md) for calibration commands,
provenance, safety rules, and an opt-in daily launchd template. No
production run or scheduler is enabled by installing the code.

## Data directory

```text
~/.agent-memory/          mode 0700
  memory.duckdb           the database; only mem serve opens it
  memory.duckdb.tmp/      what a query needed beyond the server's memory limit
  token                   Quack bearer token, mode 0600
  export/<timestamp>/     Parquet snapshots, one file per table
  export/latest           symlink to the newest snapshot
  spool/<agent>/*.jsonl   records waiting for the server
  spool/done/<agent>/     replayed files, deleted 30 days after their replay
  spool/failed/<agent>/   records the ledger rejected, kept until mem spool retry
  blobs/<xx>/<sha256>.txt event content over 16 KiB, content-addressed
```

## Backups and maintenance

The running server writes a Parquet snapshot when the newest one is 24
hours old, and keeps the newest two. It looks when it starts, so a home
with no snapshot, or with an old one, gets one then, and the hours a
machine slept count. The tables only grow, so the newest snapshot holds
everything an older one does; the one before it is kept in case the
newest cannot be read. A snapshot is a copy of the tables on the same disk
as the database. It does not hold the blobs, and no command restores from
one. A failed export is logged and tried again ten minutes later.

| Task | Command or option |
|---|---|
| Export now | `uv run mem export` |
| Keep only N snapshots after export | `uv run mem export --keep N` |
| Change the automatic interval | `mem serve --export-interval-hours N` (`0` disables it) |
| Change automatic retention | `mem serve --export-keep N` |
| Change the server's memory limit | `mem serve --memory-limit SIZE` (`2GB`, or a share such as `25%`) |

Exports go to `export/<timestamp>/`; `export/latest` points to the newest.
Each one holds the ledger as it was at one moment. `events.parquet` holds
every event, but not in the order they were written; order them by `ts`
and `seq` when the order matters. `mem export` checks that no table grew
while it copied them and copies them again if one did. If the ledger is
written to during three tries in a row, it exits 1 and leaves `latest`
where it was; run it again when no agent is writing.

The server keeps in memory what it has read of the database, up to a
limit: 10% of the machine's memory unless `--memory-limit` says otherwise.
Past the limit it lets go of what it read. A query that needs more than
the limit at once writes the rest to `memory.duckdb.tmp/` and removes it
when it is done, or fails with an out-of-memory error; capture and recall
need far less. The limit covers what DuckDB counts, so the process holds
somewhat more, and much more while a client takes a result of millions of
rows, as `mem export` does. A server that was killed leaves its temporary
files, and the next one deletes them when it starts and says how much
they held.

Stop the server before checking or applying migrations:

```sh
uv run mem migrate --status
uv run mem migrate
```

The server must also be stopped for direct file access:

- `mem sql --direct QUERY` reads the file without the server.
  Add `--write` only when you intend to write.
- `mem export --direct` exports without the server.

## Migration safety

Run preflight before upgrading an existing home:

```sh
# Against the running server, read-only.
uv run mem audit check --json
# Or against an old database with its server stopped, read-only.
uv run mem audit check --direct --json
```

Diagnostics contain IDs and reason codes, not transcript text. Ambiguous
legacy correction histories need a person to check them; an old
`supersedes` edge is not proof of approval or acceptance.

The check exits 1 when it finds an error and 2 when it could not complete.
Warnings about capture coverage and attribution are listed without failing
it, because a session that only used the MCP tools always has them. Add
`--strict` to exit 1 on a warning too.

A live rollout is a separate operation: read the preflight, verify a
consistent backup of the database **and blobs**, stop the server, migrate,
restart, and verify read-only. Parquet exports alone do not back up blobs.
Restore the backup with its matching application version for rollback.
Do not delete a home or run reverse migrations to resolve a failed upgrade.

## Security

- The server listens only on loopback and requires a private token.
  Traffic is plain HTTP; the token is not printed in settings or errors.
- The shared token authenticates access, not each agent's claimed identity.
- Clients can read and insert ledger records, not update or delete them.
  The policy also blocks schema changes, settings changes, file access,
  comments, and multiple SQL statements in one text.
- Triggers enforce the append-only ledger. Corrections use superseding
  memories or review actions.
- Tool-derived memories remain quarantined until a human approves them
  with `mem review`. The MCP tools and spool replay refuse an approval
  from any other agent. Every client holds the same token, so this binds
  agents that use the tools, not a process that writes to the ledger
  directly.
- Capture redacts secrets before writing to the ledger, blobs, or spool.
  `events.redactions` counts removals.
- Recall text is literal-quoted before entering SQL. The policy strips
  literals before checking the statement.
