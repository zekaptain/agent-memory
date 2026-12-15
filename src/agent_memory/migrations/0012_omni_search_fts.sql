-- 0012_omni_search_fts: enrich memory FTS with search_text and add server-owned message FTS cache.
--
-- 1. Adds `search_text VARCHAR` to `memories`, backfills existing rows from content, key,
--    metadata.lesson.claims, and graph triple/alias tokens, then rebuilds `fts_main_memories`
--    over (content, key, search_text) keeping digits and incremental maintenance.
-- 2. Adds `message_fts_docs` and `message_fts_meta` as server-owned derived cache tables
--    (deliberately excluded from WRITABLE_TABLES, mem_authorize INSERT allowlist, and ALL_TABLES).

PRAGMA drop_fts_index('memories');

ALTER TABLE memories ADD COLUMN search_text VARCHAR;

DROP TRIGGER memories_no_update ON memories;

UPDATE memories
SET search_text = NULLIF(
    trim(
        regexp_replace(
            concat_ws(
                ' ',
                coalesce(content, ''),
                coalesce(replace(key, '|', ' '), ''),
                coalesce(
                    (
                        SELECT string_agg(
                            trim(
                                concat_ws(
                                    ' ',
                                    coalesce(json_extract_string(c.value, '$.text'), ''),
                                    coalesce(json_extract_string(c.value, '$.claim'), ''),
                                    coalesce(json_extract_string(c.value, '$.statement'), ''),
                                    coalesce(json_extract_string(c.value, '$.rule'), ''),
                                    CASE
                                        WHEN json_type(c.value) = 'VARCHAR'
                                        THEN coalesce(json_extract_string(c.value, '$'), '')
                                        ELSE ''
                                    END
                                )
                            ),
                            ' '
                        )
                        FROM json_each(
                            CASE
                                WHEN metadata IS NOT NULL
                                     AND json_type(json_extract(metadata::JSON, '$.lesson.claims')) = 'ARRAY'
                                THEN json_extract(metadata::JSON, '$.lesson.claims')
                                ELSE '[]'::JSON
                            END
                        ) AS c
                    ),
                    ''
                ),
                coalesce(json_extract_string(metadata::JSON, '$.graph.subject'), ''),
                coalesce(json_extract_string(metadata::JSON, '$.graph.predicate'), ''),
                coalesce(json_extract_string(metadata::JSON, '$.graph.object'), ''),
                coalesce(
                    (
                        SELECT string_agg(DISTINCT a.alias, ' ' ORDER BY a.alias)
                        FROM memory_aliases a
                        WHERE a.memory_id = memories.memory_id
                    ),
                    ''
                )
            ),
            '\s+',
            ' ',
            'g'
        )
    ),
    ''
);

CREATE TRIGGER memories_no_update AFTER UPDATE ON memories REFERENCING OLD TABLE AS o FOR EACH STATEMENT
    INSERT INTO _append_only_guard SELECT error('memories is append-only') FROM o;

PRAGMA create_fts_index('memories', 'memory_id', 'content', 'key', 'search_text',
    ignore = '(\\.|[^a-z0-9])+', incremental = 1);

CREATE TABLE message_fts_docs (
    event_id    UUID PRIMARY KEY,
    session_id  UUID NOT NULL,
    scope       VARCHAR NOT NULL,
    project     VARCHAR,
    kind        VARCHAR NOT NULL,
    ts          TIMESTAMPTZ NOT NULL,
    content     VARCHAR NOT NULL
);

CREATE INDEX message_fts_docs_scope_ts ON message_fts_docs (scope, ts);
CREATE INDEX message_fts_docs_project_ts ON message_fts_docs (project, ts);

CREATE TABLE message_fts_meta (
    singleton       INTEGER PRIMARY KEY CHECK (singleton = 1),
    last_indexed_ts TIMESTAMPTZ,
    built_at        TIMESTAMPTZ,
    doc_count       BIGINT NOT NULL DEFAULT 0
);

INSERT INTO message_fts_meta (singleton, last_indexed_ts, built_at, doc_count)
VALUES (1, NULL, NULL, 0);

PRAGMA create_fts_index('message_fts_docs', 'event_id', 'content',
    ignore = '(\\.|[^a-z0-9])+', overwrite = 1);
