# TypeScript DuckDB 2.0 and Quack verification (MEM-32)

Verified on 2026-11-30 against throwaway `/tmp` homes and a throwaway scratch directory (`/tmp/mem-32-verify`). No existing ledger homes, `~/.omp`, `~/.factory`, or migration SQL files were modified.

## Environment and versions tested

| Component | Version | Notes |
| --- | --- | --- |
| `@duckdb/node-api` | `2.0.1-r.1` | `npm`/`bun` `latest` tag; `@duckdb/node-bindings` `2.0.1-r.1`, `@duckdb/node-bindings-darwin-arm64` `2.0.1-r.1` |
| Native DuckDB (`@duckdb/node-api`) | `v2.0.1` | Reported by `SELECT version()` and `duckdb.version()` |
| Python `duckdb` | `2.0.0` (`v2.0.0`) | From repo `.venv` (`pyproject.toml` `duckdb>=2.0.0`) |
| Bun | `1.4.5` (`/opt/homebrew/bin/bun`) | Native arm64 macOS |
| Node.js | `v25.9.0` (`/Users/zoeelkins/.nvm/versions/node/v25.9.0/bin/node`) | Native TypeScript type stripping, no extra flags |
| `omp` | `v19.4.0` (`/opt/homebrew/bin/omp`) | Mach-O arm64 compiled Bun `1.4.5` binary |

Package resolution note: installing `@duckdb/node-api@^2.0.0` fails in Bun (`No version matching "^2.0.0" found`) because the 2.0.x releases carry `-r.1` prerelease tags (`2.0.0-r.1`, `2.0.1-r.1`). Installing `@duckdb/node-api@latest` or `@duckdb/node-api@2.0.1-r.1` resolves `2.0.1-r.1`.

## Summary of acceptance criteria

| Criterion | Status | Summary |
| --- | --- | --- |
| 1. Migrations `0001` to `0010` via `@duckdb/node-api` | Pass (Bun and Node) | SHA-256 checksums match Python `available_migrations()`; all 10 apply in transactions on a fresh DB |
| 2. `VARIANT`, FTS, triggers, Parquet export under lockdown | Pass (Bun and Node) | Writes/reads `VARIANT`, FTS digit search (`0010`), append-only guards, and `allowed_directories` lockdown all work |
| 3. TypeScript Quack client vs Python `mem serve` + `mem_authorize` | Pass (Bun and Node) | Reads and streamed `TEMP TABLE` inserts work; `mem_authorize` rejects disallowed SQL; bound params still unforwarded |
| 4. Bidirectional DuckDB `2.0.0` <-> `2.0.1` file compatibility | Pass | `2.0.1` DB opens in `2.0.0` (`mem audit check --direct` 0 errors) and vice versa with `VARIANT` and FTS intact |
| 5. Loading `@duckdb/node-api` inside `omp` binary vs separate process | Pass with dependency caveat | Loads in `omp` via bare specifier only when `node_modules` is in directory ancestry; separate Bun/Node also work |

## 1. Migrations 0001 to 0010 with `@duckdb/node-api`

Tested under both Bun `1.4.5` and Node `v25.9.0`:

- Loaded all 10 `NNNN_*.sql` files from `src/agent_memory/migrations/` (`0001_init` through `0010_recall_digits`).
- Computed UTF-8 SHA-256 checksums and confirmed an exact match with Python `agent_memory.db.available_migrations()` for every file:
  - `0001_init`: `de6ab6d643bc47cb09e110c883b5ea4d3f51d67e78e74497a3ed175c31c64134`
  - `0002_memory_lifecycle`: `1507d044db5727506a7efeee06aa784a07afd950a4897728d169c349fd93ff74`
  - `0003_capture_observations`: `6368c10fb4fab913302e6997aa94a44bd851eaccd8d17fedf870af32308e9cfe`
  - `0004_answer_bindings`: `e1c999271f9564fa49366b1675c89c14b2caea980a902d3596504eb5709777aa`
  - `0005_judge_agent_policy`: `687ad9c880f06208b9aa7374dd29a7916a9cdce08f294793f4e4d265c29001a7`
  - `0006_cross_session_answer_bindings`: `656ecf5a5c6321d98f43d7ea4cd541ac8bee602d077c2d4259254064e6da43ad`
  - `0007_admission_agent`: `d27ec4d14afc2e3538c949673a9a6af2f33f537b5682028da364b9f374b58e22`
  - `0008_session_start`: `81ea3cdcb024dc2cee6e5fc0f2a9ce29bc569f8b98f1912070b8823b87afc133`
  - `0009_session_facts`: `36791e89a16983f8ee0280747b9a1937b4a0cc107d162adf91e91ce3d81fd9e5`
  - `0010_recall_digits`: `4722b6d7c2003b78a2a504d75306bbba2667d8c8e53386dacb15eba054a76b06`
- Ran `INSTALL fts`, `LOAD fts`, created `schema_migrations`, and applied `0001` through `0010` sequentially inside `BEGIN TRANSACTION` ... `COMMIT` using `con.run(sql)` for multi-statement SQL and `con.run('INSERT INTO schema_migrations ...', [version, name, checksum])` for tracking rows.
- `0002_memory_lifecycle.sql` note: on a fresh empty database with no legacy rows, executing `0002_memory_lifecycle.sql` directly as a single multi-statement script succeeds without error. Python's `_migrate_lifecycle` preflight split (at `CREATE TRIGGER memories_valid_interval`) is only required when migrating an existing `0001` database that already contains `memories` rows with `supersedes IS NOT NULL`.

## 2. `VARIANT`, FTS, triggers, and Parquet export under lockdown

Tested on the migrated database under both Bun and Node after setting:

```sql
SET memory_limit = '512MB';
SET allowed_directories = ['<export_dir>/'];
SET autoinstall_known_extensions = false;
SET autoload_known_extensions = false;
SET enable_external_access = false;
SET lock_configuration = true;
```

Verified behaviors:

- **`VARIANT` writes and reads**: inserting `sessions.metadata`, `events.payload`, and `memories.metadata` via `?::JSON::VARIANT` succeeds in both Bun and Node. Read-back shape depends on the `@duckdb/node-api` reader method:
  - `getRowObjects()` returns wrapped DuckDB value objects (`{ value: { entries: ... }, type: ... }`).
  - `getRowObjectsJS()` returns plain JS objects, with JSON integers converted to JS `bigint` (`typeof nested.count === 'bigint'`, value `42n`) because `JSON::VARIANT` stores integers as DuckDB `UBIGINT`/`BIGINT`. Standard `JSON.stringify` throws on `bigint` without a replacer.
  - `getRowObjectsJson()` serializes `bigint` as decimal strings (`"42"`).
  - Selecting `metadata::JSON::VARCHAR` returns canonical JSON text (`'{"nested":{"count":42,"ok":true},...}'`), matching `src/agent_memory/mcp_server/ranking.py`.
- **FTS with migration `0010` digit tokens**: querying via a direct `WHERE score IS NOT NULL` alias fails in DuckDB `v2.0.1` with `Binder Error: Alias "score" referenced - but the expression has side effects. This is not yet supported.` Using the `WITH hits AS (SELECT memory_id, fts_main_memories.match_bm25(memory_id, ...) AS bm25 FROM memories)` CTE pattern from `src/agent_memory/mcp_server/ranking.py` works cleanly. Verified queries:
  - `'0008'`, `'9494'`, and `'sha256'` matched the `port_9494_migration_0008` memory (`bm25` `0.3747` for `0008`/`9494`, `0.2576` for `sha256`).
  - `'python'` matched `sha1_python` (`bm25` `0.4626`) and did not match the memory containing `python3`.
- **Append-only triggers**:
  - `UPDATE memories SET content = 'mutated'` -> `Invalid Input Error: memories is append-only`
  - `DELETE FROM memories` -> `Invalid Input Error: memories is append-only`
  - `UPDATE events SET content = 'mutated'` -> `Invalid Input Error: events is append-only`
  - `UPDATE sessions` / `DELETE FROM sessions` on a session referenced by `events` hits DuckDB's foreign-key check first (`Constraint Error: Violates foreign key constraint because key "session_id: ..." is still referenced by a foreign key in a different table...`).
- **Parquet export and external-access lockdown**:
  - Exporting all 19 tables via `COPY (SELECT * FROM <table>) TO '<export_dir>/snap1/<table>.parquet' (...)` (with `FORMAT parquet, PRESERVE_ORDER false, ROW_GROUP_SIZE_BYTES '8MB'` for `events`) succeeded, and `read_parquet` inside `<export_dir>` returned the expected count (`2`).
  - `COPY` to `/tmp/mem-32-outside-*.parquet` failed with `Permission Error: Cannot access file ... - file system operations are disabled by configuration`.
  - `read_parquet` on an existing Parquet file outside `allowed_directories` failed with the same `Permission Error`.
  - `SET enable_external_access = true` failed with `Invalid Input Error: Cannot change configuration option "enable_external_access" - the configuration has been locked`.

## 3. TypeScript client over Quack against Python `mem serve` and `mem_authorize`

Initialized a throwaway home with `mem init` (Python DuckDB `v2.0.0`), started `mem serve` on a free port (`63895`), and connected from `@duckdb/node-api` (`v2.0.1`) under both Bun and Node:

- **Connection and reads**: `LOAD quack`, `ATTACH 'quack:localhost:<port>' AS mem (TOKEN '<token>')`, and `CONNECT mem` succeeded. `SELECT` on `agents` (8 rows), `active_memories`, and `session_summary` succeeded.
- **Bound parameters over Quack**: Quack in DuckDB `2.0.1` still does not forward bound parameters:
  - Under `CONNECT mem`, `con.runAndReadAll('SELECT ?::VARCHAR AS x', ['hello'])` and `INSERT INTO sessions ... VALUES (?::UUID, ...)` fail with `Failed to bind value: Invalid Input Error: Can not bind to parameter number 1, statement only has 0 parameter(s)`.
  - Without `CONNECT mem`, `INSERT INTO mem.main.sessions ... VALUES (?::UUID, ...)` fails with `Invalid Input Error: Values were not provided for the following parameters: 1, 2, 3`.
- **Authorized inserts**:
  - Literal SQL `INSERT INTO sessions (...) VALUES (...)` under `CONNECT mem` succeeded.
  - Streamed inserts mirroring `MemoryClient.insert` (parameterized `INSERT` into local `TEMP TABLE stage_*`, then `BEGIN TRANSACTION`, `INSERT INTO mem.main.<table> (...) SELECT ... FROM stage_*` for `sessions`, `events`, and `memories`, then `COMMIT`) succeeded in both Bun and Node. Python `mem sql` immediately observed all inserted rows and `VARIANT` metadata.
- **`mem_authorize` refusals** (verified under `CONNECT mem`, and checked for `UPDATE`/`DELETE`/`INSERT INTO agents` via `mem.main.*`):
  - `UPDATE`, `DELETE`, `DROP`, `INSERT INTO agents`, `PRAGMA`, `SET`, line comment `--`, block comment `/*`, `COPY`, `SELECT quack_version()`, and `CALL quack_stop(...)` all failed with `Invalid Input Error: Authorization failed`.
  - Multi-statement `;` nuance: both `@duckdb/node-api`'s `con.runAndReadAll('SELECT 1; SELECT 2')` and Python's `con.execute('SELECT 1; SELECT 2')` split `;`-separated statements client-side before sending each statement over Quack (`runAndReadAll` returned the first result `[{ "1": 1 }]`; Python returned the last `[(2,)]`). When a second statement is disallowed (`SELECT 1; DROP TABLE memories`), the `DROP` is rejected with `Invalid Input Error: Authorization failed`. Directly evaluating `mem_authorize(NULL, 'SELECT 1; SELECT 2')` returns `false`, and `con.prepare('SELECT 1; SELECT 2')` fails locally with `Invalid Input Error: Cannot prepare multiple statements at once!`.

## 4. Bidirectional DuckDB 2.0.0 <-> 2.0.1 file compatibility

- **Case A (`2.0.1` created -> `2.0.0` Python -> `2.0.1` TypeScript)**:
  - Opened the `@duckdb/node-api` `v2.0.1` database in Python `duckdb 2.0.0` via `open_direct`.
  - `pending_migrations(con)` returned `[]`; `applied_migrations(con)` matched all 10 `available_migrations()` checksums.
  - Python read `VARIANT` columns written by TypeScript (`sessions.metadata`, `events.payload`), ran `fts_main_memories.match_bm25` on TypeScript-indexed rows (`'0008'` -> `port_9494_migration_0008`), and wrote new `sessions`, `events`, and `memories` rows.
  - `mem audit check --direct` exited 0 (`audit: warnings (0 errors, 6 warnings)` from synthetic test sessions lacking `capture_observations` and `assistant_msg` rows).
  - Re-opened the file in `@duckdb/node-api` `v2.0.1` and queried the Python-written memory by FTS (`'py2000'`) and `::JSON::VARCHAR`.
- **Case B (`2.0.0` Python -> `2.0.1` TypeScript -> `2.0.0` Python)**:
  - Initialized a fresh home with `mem init` (`v2.0.0`) and populated `sessions`, `events`, and `memories` with `VARIANT` and FTS.
  - Opened in `@duckdb/node-api` `v2.0.1`: read Python `VARIANT` values, ran FTS (`'2000'` -> `py_2000_origin`), and wrote new `sessions`, `events`, and `memories` rows.
  - Re-opened in Python `duckdb 2.0.0`: `pending_migrations(con)` was `[]`, Python read the TypeScript `VARIANT` row and matched the TypeScript memory via FTS (`'2001'` -> `ts_2001_compat`), and `mem audit check --direct` exited 0 (`0 errors, 6 warnings`).

## 5. Loading `@duckdb/node-api` inside `omp` vs separate process

Tested `/opt/homebrew/bin/omp` (`v19.4.0`, compiled Bun `1.4.5` binary) in RPC mode (`--mode rpc --no-ui --no-title --no-session --no-extensions -e <ext.ts>`) with empty stdin and isolated `HOME`/`XDG_CONFIG_HOME`/`PI_CODING_AGENT_DIR` (no model call, no writes to `~/.omp`).

Observed results inside `omp`:

1. **Without `node_modules` in directory ancestry** (extension placed in `/tmp/mem-32-iso/`): `await import('@duckdb/node-api')` fails with `ResolveMessage: Cannot find package '@duckdb/node-api'`. `omp` does not expose its internal dependencies to extensions.
2. **With `node_modules/@duckdb/node-api` in directory ancestry** (`/tmp/mem-32-verify/node_modules/`):
   - Bare package specifier (`import { DuckDBInstance } from '@duckdb/node-api'` or `await import('@duckdb/node-api')`) **succeeds inside `omp`'s compiled Bun runtime**, loads the native `@duckdb/node-bindings-darwin-arm64/duckdb.node` addon, executes queries on `DuckDBInstance.create(':memory:')` (`v2.0.1`), loads `fts` and `quack`, and `ATTACH`es + queries Python's `mem serve` over Quack (`SELECT count(*) FROM agents` -> `8`).
   - Absolute path import (`import('/.../node_modules/@duckdb/node-api/lib/index.js')`) fails inside `omp` with `ResolveMessage: Cannot find module '@duckdb/node-bindings'`.
   - `createRequire('/.../package.json')('@duckdb/node-api')` fails inside `omp` with `ResolveMessage: Cannot find module '@duckdb/node-api'`.
   - `import.meta.resolve('@duckdb/node-api')` fails inside `omp` with `ResolveMessage: Cannot find package '@duckdb/node-api'`.
3. **Separate Bun (`1.4.5`) and Node (`v25.9.0`) processes**: `@duckdb/node-api` loads and passes all migration, `VARIANT`, FTS, export, lockdown, Quack, and file-compatibility checks cleanly in both.

Design implication for `src/agent_memory/adapters/omp/`: although `omp`'s embedded Bun runtime can physically load `@duckdb/node-api`'s `.node` addon when `@duckdb/node-api` is installed in `node_modules` beside the extension and imported by bare package name, `adapters/omp/` is constrained to zero external npm dependencies (`src/agent_memory/adapters/AGENTS.md`). Using `@duckdb/node-api` without adding npm dependencies to `~/.omp/agent/extensions/agent-memory/` therefore still requires a separate Bun/Node process (or the existing `mem` CLI bridge).
