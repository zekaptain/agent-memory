# Opt-in session-start context runs as a second hook beside capture

`mem hooks install` adds only the capture hooks (`mem event`) by default.
When asked with `--session-start-context`, it installs a second command
at `SessionStart` (`mem context --from-hook --agent factory-droid`)
instead of letting `mem event` print on stdout. Mixing capture and
context output in one command would break
[ADR 0008](0008-capture-never-drops-or-blocks.md), where capture never
writes to stdout and never blocks the agent. Keeping them as separate
hook commands lets capture stay silent and leaves context injection
opt-in, so installing capture alone does not change an agent's prompts
or baseline measurements.

Verified against Droid, `SessionStart` fires on `startup`, `clear`,
`resume`, and `compact`, and Droid adds plain text printed on stdout
with exit 0 into the model's context. `mem context --from-hook` reads
the hook payload from stdin and prints the bounded memory block only
when `source` is `startup` or `clear`. Printing on `resume` or
`compact` would re-inject the block mid-session and break prompt caching.
When active memories are shown, the call runs through `run_recall` with
strategy `session_start_v1` ([ADR 0007](0007-one-recorded-recall-path.md))
in the same deterministic `factory-droid` ledger session as capture, and
includes `retrieval_id` alongside each `memory_id` so the agent can cite
what it relied on.

## Consequences

- `mem context --from-hook` fails open under a bounded deadline (2 s by
  default): on `resume`, `compact`, malformed input, an unreachable
  server, or timeout, it prints nothing on stdout, exits 0, and never
  exits 2 (which Droid reads as blocking the agent).
- Droid records the stdout of a `SessionStart` hook in its session
  transcript as an `llm_only` `user_msg` (`hook-context-<id>-SessionStart`).
  How `judge/` and `admission/` treat or filter those injected context
  messages so lessons are not re-extracted from previously injected
  memories remains an open question.
