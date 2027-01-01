# Getting started

This guide walks through installing **nucifraga**, initializing and verifying
the ledger, running `mem serve` at login, capturing sessions, and connecting
an AI coding agent over MCP.

For daily workflows (`mem review`, `mem graph`, `mem sql`, `mem admit`),
backups, migrations, and the security model, see [Usage and operations](usage.md).

## Requirements

- macOS or Linux
- [uv](https://docs.astral.sh/uv/) (or Homebrew)
- Python 3.12 or newer (uv installs it if needed)
- Network access the first time you run `mem init`, to download the DuckDB
  `fts` and `quack` extensions

## Install

### From PyPI or Homebrew

```sh
uv tool install nucifraga
# or
brew install zekaptain/tap/nucifraga
```

Then continue to [Initialize, start, and verify](#initialize-start-and-verify)
(using `mem` directly instead of `uv run mem`), or set up the login service
with `mem service install`.

### From a checkout

Run these commands from the repository root:

```sh
uv sync
```

Use `uv run mem` for the commands below, or follow
[Install commands for use outside a checkout](#install-commands-for-use-outside-a-checkout)
so hooks, MCP clients, and login services run a pinned copy of `mem` and
`mem-mcp`.

## Initialize, start, and verify

### 1. Initialize the database

```sh
uv run mem init
```

This creates `~/.agent-memory`, a private token, and the database.
`init` is safe to rerun with the server stopped. It applies pending
migrations; it does not reset your data.

For an existing home, run the read-only preflight and follow the
[migration safety steps](usage.md#migration-safety) before applying new
migrations.

### 2. Start the server

```sh
uv run mem serve
```

Leave this terminal open. The server runs until you stop it with Ctrl-C.
(To run it automatically in the background at login, see
[Run the server at login](#run-the-server-at-login-macos-and-linux).)

### 3. Check the connection

Open another terminal at the repository root:

```sh
uv run mem smoke --live
uv run mem sql "SELECT agent_id, capture_tier FROM agents"
```

The smoke check is read-only. The query lists the registered agents.

To run a full end-to-end check without using your database, run
`uv run mem smoke` without `--live`. It uses a throwaway home and a free port.

## Install commands for use outside a checkout

Hooks, MCP clients, and the login service run `mem` and `mem-mcp` from
outside this checkout. Install a copy of both, built from the checkout
and held to the dependency versions in `uv.lock`:

```sh
uv export --no-dev --no-emit-project --no-hashes --frozen --quiet \
    --output-file /tmp/agent-memory-constraints.txt
uv tool install --reinstall --python "$(cat .python-version)" \
    --constraints /tmp/agent-memory-constraints.txt --from . nucifraga
```

Without the constraints, `uv tool install` resolves the dependencies
anew, to versions the tests may not have run on.

After installation, you can use `mem` instead of `uv run mem`. The copy
does not change when the checkout does, so a hook and the server keep
running the version you installed. Run the two commands again to bring
the copy up to date. If the update adds a migration, stop the server
first and run `mem migrate` before you start it again: `mem serve`
refuses to start while a migration is pending.

`uv tool install --editable .` installs commands that run the checkout's
code as it is at that moment. That suits development. A hook or a server
installed that way runs whatever the checkout has checked out.

Hooks do not need the `PATH`: `mem hooks install` writes the full path
of the `mem` it runs from, so run it from the installed `mem`.

## Choose a home and port

Defaults work for normal use. To change them:

| Setting | CLI option | Environment variable | Default |
|---|---|---|---|
| Data directory | `--home PATH` | `AGENT_MEMORY_HOME` | `~/.agent-memory` |
| Server port | `--port N` | `AGENT_MEMORY_PORT` | `9494` |
| Server host | None | `AGENT_MEMORY_HOST` | `localhost` |

CLI options take precedence over environment variables. Put `--home` and
`--port` before the subcommand:

```sh
uv run mem --home "$HOME/.agent-memory" --port 9494 smoke --live
```

Use the same settings for the server and its clients. A different home
does not select a different port. The host must be `localhost`, `127.0.0.1`,
or `::1`.

Add `--help` to any command to see its options, for example
`uv run mem ingest --help`.

## Run the server at login (macOS and Linux)

Stop any manually started server first. Install the commands (see
[Install commands for use outside a checkout](#install-commands-for-use-outside-a-checkout))
and initialize the home:

```sh
mem init
```

Install the user service (`launchd` on macOS, `systemd --user` on Linux):

```sh
mem service install
mem service status
```

On macOS, `mem service install` writes and loads
`~/Library/LaunchAgents/com.agent-memory.serve.plist` (it starts immediately).
On Linux, it writes `~/.config/systemd/user/agent-memory.service`, runs
`systemctl --user daemon-reload`, and enables the unit; start it with:

```sh
mem service start
```

Manage the service and logs with:

```sh
mem service status --json   # machine-readable status (platform, manager, pid, paths)
mem service logs --lines 50
mem service logs --follow
mem service restart
mem service stop
mem service uninstall       # removes only the service unit; keeps ledger and token
```

Managed services pass `--log-file <home>/serve.log` to `mem serve`, which
rotates `serve.log` in-process (default 10 MiB per file, 3 backups:
`serve.log.1`..`serve.log.3`, ~40 MiB ceiling). `launchd` and `systemd` send
stdout to `/dev/null` and pre-Python startup errors to `<home>/serve.err.log`
so they never hold an open file descriptor to `serve.log` across rotation.
Pass `--log-max-bytes` and `--log-backups` to `mem service install` (or
`mem serve`) to change the limits; `mem serve` without `--log-file` still
writes to the terminal. Re-run `mem service install` to update an existing
service unit to use rotation.

Passing a non-default `--home` or `--port` before `service` derives a
deterministic scoped label (`com.agent-memory.serve.<hash>` on macOS,
`agent-memory-<hash>.service` on Linux) so test and alternate homes never
collide with the default service. `mem service` never touches unrelated units
such as `com.agent-memory.admit.plist`.

Use `mem service upgrade` after updating `nucifraga` to run the safe
migration workflow:

```sh
mem service upgrade
```

It runs read-only `mem audit check` first (aborting without stopping the
service on failure), stops the running service, applies pending migrations,
restarts the service, and verifies it with `mem smoke --live`. If migration
fails, it leaves the service stopped and prints recovery steps rather than
restarting against an unmigrated database.

`scripts/com.agent-memory.serve.plist` remains in the repository as a
reference launchd template.

## Capture sessions

| Harness | Capture available now |
|---|---|
| Factory Droid | Hooks, written by `mem hooks install`, and transcript import. |
| oh-my-pi (omp) | [Corvus](https://github.com/zekaptain/corvus) (`corvus setup`, recommended); legacy built-in `mem extension install` (deprecated). |
| Amp and JetBrains Junie | MCP tools only, recorded as partial capture. |

### Import a Droid session

Keep the server running. Replace `PROJECT_SLUG` and `SESSION_ID` with an
existing directory and file under `~/.factory/sessions`:

```sh
uv run mem ingest --harness droid \
  --transcript "$HOME/.factory/sessions/PROJECT_SLUG/SESSION_ID.jsonl"
uv run mem sql "SELECT * FROM session_summary"
```

- Reimporting the same transcript does not duplicate events.
- `--since-key MESSAGE_ID` imports only what follows that entry.
- `--include-thinking` also imports thinking blocks.

Use this for a session from before the hooks were installed. With the
hooks in place a session is imported as it goes, without its thinking
blocks; `--include-thinking` on its transcript adds them.

### Wire capture into Droid hooks

`mem hooks install` writes capture into Droid's hooks file,
`~/.factory/hooks.json`. Install the commands first (see
[Install commands for use outside a checkout](#install-commands-for-use-outside-a-checkout)),
so that a hook runs the installed copy and not this checkout's `.venv`.
Initialize the home and start the server too. Without a server, a hook keeps
what it records in the spool.

```sh
mem hooks install
mem hooks status
```

`install` adds one hook at each of six hook events: `SessionStart`,
`SessionEnd`, `UserPromptSubmit`, `PreCompact`, `Notification`, and
`Stop`. Each runs the same command, `mem event --harness droid`, written
with the full path of `mem` and the home and port in use, because a hook
runs with Droid's environment and not your shell's. To change the home,
the port, or a flag, run `install` again:

```sh
mem --home "$HOME/.agent-memory" --port 9494 hooks install --keep-raw
```

- Every other hook in the file stays as it is. `install` replaces only a
  hook whose whole command is `mem ... event ...`. One that runs
  `mem event` inside a longer command is left alone and reported, because
  capture then runs twice at that hook event.
- The file is rewritten as indented JSON. Its hooks and their order are
  kept; its line layout is not.
- `mem hooks status` shows each hook event as installed, missing, or
  different from what `install` would write, and names any event at
  which `settings.json` beside `hooks.json` declares hooks that
  `hooks.json` hides. It exits 1 unless all capture events are
  installed. `mem hooks uninstall` takes mem's hooks out again.
- `--file PATH` names another hooks file, such as a project's
  `.factory/hooks.json`. `--mem PATH` names the `mem` a hook runs.
- `install` changes nothing in a file that is not in Droid's format.
  Droid runs a hook event from `settings.json` only when `hooks.json`
  beside it does not define that event. `install` refuses, naming the
  events, whenever writing capture would hide a hook in `settings.json`
  that runs now, whether or not `hooks.json` exists yet, and does not
  refuse over hooks at events capture does not use. Neither command
  changes `settings.json`. `install` also refuses to create `hooks.json`
  while the earlier `hooks/hooks.json` exists.
- A Droid session that is already running may use the change at once or
  keep the hooks it started with. `/hooks` in Droid shows the hooks a
  session runs.

For Droid the transcript is the record of replies, tool calls,
compactions, and what a subagent reports when its task is finished. A
Droid hook does not carry the reply and does not name the tool call or
the task it reports. The hooks therefore record a prompt, a
notification, the start and end of a session, and the request to compact
(as a note; the compaction comes from the transcript). At `Stop` and
`SessionEnd`, `mem event` also imports what the transcript has gained
since its last import. No hook is installed at `PostToolUse` or
`SubagentStop`, where there is nothing to record.

Droid writes a turn's outcome just after `Stop` has run. That outcome
arrives with the next turn's `Stop`, or with `SessionEnd`, which the
Droid app raises 30 minutes after a session was last used.

`--keep-raw` keeps the full payload with each event, redacted like
everything else. A payload kept this way stays with its record while the
record waits in the spool. `--record-pre-tool` also installs a hook at
`PreToolUse` and records a note for each tool call. That costs one
process per call and is meant for debugging.
See the [capture spec](../agents/phase-1-spec.md) for payload and adapter details.

`mem event` is made to run as a hook. It prints nothing on stdout, because a
harness can add a hook's stdout to the agent's context, and it reports
problems on stderr. It exits 0 once every record is kept somewhere and 1
when nothing could be kept. It never exits 2, which a harness reads as an
instruction to block the agent.

### Capture from an extension (oh-my-pi)

oh-my-pi (omp) runs no hook commands. It loads TypeScript extensions
into its own process.

For omp users, [Corvus](https://github.com/zekaptain/corvus) is the
recommended extension; install and configure it with `corvus setup`.

The built-in `mem extension install` command is soft-deprecated and emits
a deprecation warning on stderr. It remains available only for minimal
capture-only setups, copying mem's capture extension into
`~/.omp/agent/extensions/agent-memory/` and configuring it for the `mem`
binary, home, and port in use:

```sh
mem extension install
mem extension status
```

`mem extension status` and `mem extension uninstall` remain fully
supported (including for migrating away from a legacy install):

- Every other extension and file in `~/.omp/agent/extensions/` stays as
  it is. `mem extension` refuses to overwrite or remove a directory that
  it did not install or that holds extra user files.
- `--dir PATH` names another extensions directory, such as a project's
  `.omp/extensions`. `--mem PATH` names the `mem` command the extension
  runs.
- `mem extension status` exits 0 when the installed extension matches
  this version of `nucifraga` and the active home, port, and `mem`
  path, and 1 otherwise. `mem extension uninstall` removes it again.

The extension keeps one `mem records` child process running for the omp
process, writing capture records as JSON lines without waiting for the
ledger. `mem records` prints nothing on stdout and handles redaction,
deterministic ids, and spooling. If `mem` is missing, slow, or stops,
omp keeps working and the failure is reported once. The record format
and event mapping are in the [capture spec](../agents/phase-1-spec.md).

### Recover queued records

If the server is down, capture saves records under `spool/` instead.
Starting `mem serve` replays pending records. You can also check and replay
them yourself:

```sh
uv run mem spool status
uv run mem ingest --spool
```

A replayed file moves to `spool/done/`. Every replay, the one `mem serve`
makes when it starts included, deletes the files replayed more than 30 days
ago. Add `--purge-done DAYS` to the replay command to change that age for
one replay.

A record the ledger rejects does not hold up the rest of its batch. It is
kept under `spool/failed/`, and the ledger records the reason as a
`capture_error` event in the same session. `mem spool status` lists rejected
records next to pending ones. Once the cause is fixed, return them to the
spool and replay:

```sh
uv run mem spool retry
uv run mem ingest --spool
```

Before saving, capture redacts known secret patterns, including API keys,
tokens, JWTs, private keys, URL credentials, and password assignments.
Content over 16 KiB goes to `blobs/`; the event keeps a 4 KiB prefix and hash.

## Connect your agent through MCP

Install `mem-mcp` on the harness's `PATH` (see
[Install commands for use outside a checkout](#install-commands-for-use-outside-a-checkout)),
then add a stdio server to its MCP configuration. For example:

```json
{
  "mcpServers": {
    "agent-memory": {
      "command": "mem-mcp",
      "env": {
        "AGENT_MEMORY_AGENT": "factory-droid",
        "AGENT_MEMORY_PROJECT": "my-project"
      }
    }
  }
}
```

Set the environment for your harness:

| Variable | Use |
|---|---|
| `AGENT_MEMORY_AGENT` | Required. One of `factory-droid`, `oh-my-pi`, `amp`, or `jetbrains-junie`. `mem-mcp` does not start as `human`, the agent that `mem review` writes as. |
| `AGENT_MEMORY_PROJECT` | Default recall scope. Defaults to the working directory's name. |
| `AGENT_MEMORY_SESSION` | Harness session ID, when available. Joins MCP activity to the captured session. MCP-only coverage remains partial even when this ID is present. |
| `AGENT_MEMORY_MCP_SERVER_NAME` | Optional capture setting when the MCP server is named something other than `agent-memory`. Attribution requires that exact server identity; a bare `cite` without recorded server identity stays unresolved. |

Droid's MCP `env` expands shell variables only, not the current Droid
session ID. `AGENT_MEMORY_SESSION` therefore cannot supply that session
automatically. MCP uses its own partial session instead. Captured `cite`
results carry the returned placeholder ID, which links the reply without
requiring the MCP and Droid sessions to match.

If you changed the database home or port, include `AGENT_MEMORY_HOME` and
`AGENT_MEMORY_PORT` in the MCP environment too.

| Tool | What it does |
|---|---|
| `recall` | Search active memories with full-text ranking, returning recorded `source_event_ids`, structured lesson `claims` (when present), and a `retrieval_id` for `cite`. |
| `recall_events` | Search past captured user messages and replies by text, grouped by session around the best match, with a `retrieval_id` and event IDs for `cite`. |
| `event_context` | Read bounded events before and after a recalled event in the same session, or a session's first and last messages, with a `retrieval_id` and event IDs for `cite`. |
| `remember` | Store a memory. Identical content is confirmed, not duplicated. |
| `cite` | Record which retrieved memories or events a reply used. |
| `review` | Quarantine, retire, confirm, or flag a contradiction. It refuses to approve. |
| `relate` | Record a relation between two entities. |
| `graph` | Retrieve relations around an entity. |
| `sources` | Read a bounded, quarantine-screened slice of the recorded source events behind an active memory. |
| `status` | Check the server connection, the spool, and rejected records. |

For detailed recall semantics, quarantine rules, and correction behavior, see
[MCP recall and memory behavior](usage.md#mcp-recall-and-memory-behavior).
