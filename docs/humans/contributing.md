# Contributing

Thanks for contributing to **nucifraga**. Before sending a change, read the
root [`AGENTS.md`](../../AGENTS.md) and the architecture and decision docs
under [`docs/agents/`](../agents/).

## Development checks

Use `uv`, Python 3.12+, Typer for CLI work, Rich for judge terminal output,
Ruff for lint/format, and Pyrefly for typing. From the repository root:

```sh
uv sync
uv run pytest            # unit, schema, policy, and end-to-end Quack tests
uv run ruff check .      # lint
uv run ruff format --check .
uv run pyrefly check     # type check
uv run mem smoke         # end-to-end check against a throwaway server
```

To fix formatting, run `uv run ruff format` with the paths of the files you
changed.

## omp capture extension tests

If you touch `src/agent_memory/adapters/omp/`, run the TypeScript extension
tests with Bun:

```sh
bun test src/agent_memory/adapters/omp/omp.test.ts
```

## Go labeling helper checks and cache

For the Go labeling helper under `src/agent_memory/judge/label_ui/`, start at
the repository root:

```sh
cd src/agent_memory/judge/label_ui
gofmt -l .
go test ./...
go vet ./...
go build -mod=readonly -o /tmp/agent-memory-label-ui .
```

The Python wheel and source distribution include the Go sources.
The first sitting with pending work builds a private cached helper:

- macOS: `~/Library/Caches/agent-memory/label-ui`
- Linux: `${XDG_CACHE_HOME:-~/.cache}/agent-memory/label-ui`

Unchanged launches reuse it. Source, dependency, protocol, platform, or
Go toolchain changes trigger a rebuild. Experiment text is not passed
in command arguments or logs.

## CI workflow

CI runs lint/type checks, tests and `mem smoke` (on both Linux and macOS),
Go checks, and omp extension tests on every push to `main` and on pull
requests that touch files outside `docs/` and `*.md`. Documentation-only pull
requests skip the Linux and macOS test matrix.

See [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml).

## Schema changes

Add a new `NNNN_name.sql` file under `src/agent_memory/migrations/`.
Applied migrations are checksummed and must not be edited.

## Technical references

- [Repository guidelines](../../AGENTS.md)
- [Architecture](../agents/architecture.md)
- [Decision records](../agents/adr/)
- [Roadmap](../agents/roadmap.md)
