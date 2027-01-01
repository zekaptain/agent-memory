# Working on harness adapters, `mem hooks`, and `mem extension`

This guide applies to changes under `adapters/`, `hooks.py`, and
`extension.py`, on top of the root `AGENTS.md` and
`src/agent_memory/AGENTS.md`. How records reach the ledger is in
`src/agent_memory/capture/AGENTS.md`. The spec is
`docs/agents/phase-1-spec.md`. Paths here are relative to `src/agent_memory/`
unless they start with `docs/` or `tests/`.

- Write an adapter from payloads and transcripts recorded from the
  harness itself, never from its documentation alone. Droid's real
  payloads contradicted the hook mapping written from its documentation,
  and the Vibe adapter, written the same way and never checked, was
  removed.
- For Droid the transcript is the record of replies, tool calls,
  compactions, and what a subagent reports when its task is finished. A
  Droid hook payload carries no id for a tool call or for a finished
  task (checked against real payloads), so `PostToolUse` and
  `SubagentStop` record nothing and `PreCompact` records a note. Do not
  make a hook write an event the transcript also holds unless both carry
  the same harness id, as a prompt's `message_id` and a new session's id
  are. A hook-only event is keyed on `message_id` only when that id
  places it in the session (a resume, a request to compact). One that a
  message can raise several times, each saying something else, such as a
  notification, is keyed on the time the hook ran.
- An event of the conversation holds what the agent was given. Where
  Droid keeps a second text for the user's screen, as it does for the
  result of an edit (`content` beside `model_content`), the event holds
  the agent's. What Droid showed the user and did not give the agent
  (`visibility` `user_only`) is a `note`, never a `user_msg`: a turn
  starts at each `user_msg`.
- One hook command does all of Droid's capture. `mem event` records the
  hook's own event and, at the hook events the adapter names
  (`transcript_due`: `Stop` and `SessionEnd`), imports what the
  transcript has gained since its last import. Do not give a hook a
  second command to run: `mem ingest` prints on stdout and can exit 2.
  The hook events to install at come from the adapter
  (`DroidAdapter.hook_events`); do not list them a second time.
- Droid's hooks file is its user's. `mem hooks` changes only a hook
  whose whole command is `mem ... event ...` or (when opt-in session-start
  context injection is enabled) `mem ... context --from-hook ...`. Every
  other hook stays as it is and where it is, also one that runs `mem event`
  or `mem context` inside a longer command. The file is written in one step,
  and one that is not in Droid's format is refused. Test `mem hooks` with
  `--file` in a temporary directory, never against `~/.factory/hooks.json`.
- For omp (`adapters/omp/`), the TypeScript extension runs inside omp's
  embedded Bun runtime with zero external npm dependencies and cannot
  import `@oh-my-pi/*` at runtime. Keep redaction, ids, spool, and
  delivery in `mem records`, never duplicated in TypeScript. Every hook
  handler must return synchronously without waiting for `mem` or the
  ledger; keep the `mem records` child unref'd, track in-flight pipe
  bytes through write callbacks (Bun leaves `writableLength` at 0), and
  report a missing, dead, or stalled `mem` once.
- `mem extension` owns only `<dir>/agent-memory/` (marked by
  `managed_by: "agent-memory"` in `config.json`), refuses foreign
  directories or unexpected user files, and leaves every other file in
  omp's folders untouched. Test `mem extension` with `--dir` in a
  temporary directory, never against `~/.omp/`. Run the extension's
  tests with `bun test src/agent_memory/adapters/omp/omp.test.ts`.
