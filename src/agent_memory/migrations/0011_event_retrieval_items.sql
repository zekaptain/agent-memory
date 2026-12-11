-- 0011_event_retrieval_items: append-only event retrieval items for event recall (MEM-3).
--
-- Records each event returned by an event recall strategy (e.g. event_text_v1) on the
-- one recorded recall path (ADR 0007), updates why_answer so cited events link back to
-- the retrieval behind them, and adds retrieval_event_items to mem_authorize.
-- Deliberately adds no index on events (see MEM-2 growth measurements).

CREATE TABLE retrieval_event_items (
    retrieval_id      UUID NOT NULL REFERENCES retrievals (retrieval_id),
    rank              INTEGER NOT NULL,
    event_id          UUID NOT NULL REFERENCES events (event_id),
    score             DOUBLE,
    score_components  VARIANT,
    injected          BOOLEAN NOT NULL,
    PRIMARY KEY (retrieval_id, rank)
);

CREATE INDEX retrieval_event_items_event ON retrieval_event_items (event_id);

CREATE TRIGGER retrieval_event_items_no_update AFTER UPDATE ON retrieval_event_items REFERENCING OLD TABLE AS o FOR EACH STATEMENT
    INSERT INTO _append_only_guard SELECT error('retrieval_event_items is append-only') FROM o;
CREATE TRIGGER retrieval_event_items_no_delete AFTER DELETE ON retrieval_event_items REFERENCING OLD TABLE AS o FOR EACH STATEMENT
    INSERT INTO _append_only_guard SELECT error('retrieval_event_items is append-only') FROM o;

CREATE OR REPLACE VIEW why_answer AS
WITH retrieval_entries AS (
    SELECT
        ri.retrieval_id,
        ri.rank,
        ri.score,
        ri.injected,
        ri.status_at_recall,
        ri.memory_id AS shown_memory_id,
        NULL::UUID AS shown_event_id
    FROM retrieval_items ri
    UNION ALL
    SELECT
        rei.retrieval_id,
        rei.rank,
        rei.score,
        rei.injected,
        NULL::VARCHAR AS status_at_recall,
        NULL::UUID AS shown_memory_id,
        rei.event_id AS shown_event_id
    FROM retrieval_event_items rei
),
shown AS (
    SELECT cl.*, 'retrieval' AS via, r.query_text, r.strategy, r.returned,
           re.rank, re.score, re.injected, re.status_at_recall,
           re.shown_memory_id, re.shown_event_id
    FROM effective_context_links cl
    JOIN retrievals r ON r.retrieval_id = cl.retrieval_id
    LEFT JOIN retrieval_entries re ON re.retrieval_id = r.retrieval_id
    WHERE cl.link_type = 'retrieval'
    UNION ALL
    SELECT cl.*, 'cited_memory', NULL, NULL, NULL, NULL, NULL, NULL, NULL,
           cl.memory_id, NULL::UUID
    FROM effective_context_links cl WHERE cl.link_type = 'cited_memory'
    UNION ALL
    SELECT cl.*, 'context_event', NULL, NULL, NULL, NULL, NULL, NULL, NULL,
           NULL::UUID, cl.context_event_id
    FROM effective_context_links cl WHERE cl.link_type = 'context_event'
)
SELECT sh.answer_event_id, a.session_id AS answer_session_id, a.ts AS answered_at,
    sh.via, sh.retrieval_id, sh.query_text, sh.strategy, sh.rank, sh.score, sh.injected,
    EXISTS (
        SELECT 1 FROM effective_context_links c2
        WHERE c2.answer_event_id = sh.answer_event_id
          AND (
              (sh.shown_memory_id IS NOT NULL AND c2.link_type = 'cited_memory'
               AND c2.memory_id = sh.shown_memory_id)
              OR (sh.shown_event_id IS NOT NULL AND c2.link_type = 'context_event'
                  AND c2.context_event_id = sh.shown_event_id)
          )
    ) AS cited,
    m.memory_id, m.type AS memory_type, m.scope AS memory_scope,
    m.content AS memory_content, m.trust_level, sh.status_at_recall,
    st.status AS memory_status_now, ms.relation AS source_relation,
    src.event_id AS source_event_id, src.kind AS source_kind, src.ts AS source_ts,
    src.content AS source_content, src.session_id AS source_session_id,
    src_s.agent_id AS source_agent_id,
    sh.link_id AS original_link_id, sh.original_answer_event_id, sh.placeholder_event_id,
    sh.binding_id, sh.binding_reason, sh.returned,
    CASE WHEN sh.returned = 0 THEN 'miss'
         WHEN sh.returned > 0 THEN 'returned' END AS recall_outcome,
    CASE WHEN sh.binding_id IS NOT NULL AND sh.retrieval_id IS NOT NULL
         AND EXISTS (
             SELECT 1 FROM answer_bindings b WHERE b.binding_id = sh.binding_id
             AND list_contains(b.captured_retrieval_ids, sh.retrieval_id)
         ) THEN true END AS captured_in_context,
    EXISTS (
        SELECT 1 FROM effective_context_links c2
        WHERE c2.answer_event_id = sh.answer_event_id
          AND (
              (sh.shown_memory_id IS NOT NULL AND c2.link_type = 'cited_memory'
               AND c2.memory_id = sh.shown_memory_id)
              OR (sh.shown_event_id IS NOT NULL AND c2.link_type = 'context_event'
                  AND c2.context_event_id = sh.shown_event_id)
          )
    ) AS declared_used
FROM shown sh
JOIN events a ON a.event_id = sh.answer_event_id
LEFT JOIN memories m ON m.memory_id = sh.shown_memory_id
LEFT JOIN memory_status st ON st.memory_id = m.memory_id
LEFT JOIN memory_sources ms ON ms.memory_id = m.memory_id
LEFT JOIN events src ON src.event_id = coalesce(ms.event_id, sh.shown_event_id)
LEFT JOIN sessions src_s ON src_s.session_id = src.session_id;

CREATE OR REPLACE MACRO mem_authorize(sid, q) AS (
    regexp_full_match(mem_sql_normalize(q),
        ' ?(select|with|from|insert|begin|commit|rollback|abort|end|describe|show|explain|summarize)\b.*')
    AND NOT regexp_matches(mem_sql_normalize(q), '--|/\*|\$[a-z0-9_]*\$|\be''''')
    AND NOT regexp_matches(regexp_replace(mem_sql_normalize(q), '[; ]+$', ''), ';')
    AND NOT regexp_matches(mem_sql_normalize(q),
        '\b(update|delete|drop|alter|create|attach|detach|copy|export|import|install|load|pragma|set|reset|call|vacuum|checkpoint|force_checkpoint|truncate|merge|grant|revoke|use|connect|disconnect|prepare|execute|deallocate|query|query_table|enable_logging|disable_logging|truncate_duckdb_logs|enable_profiling|disable_profiling)\b')
    AND NOT regexp_matches(mem_sql_normalize(q), '\bquack_[a-z0-9_]*\s*\(')
    AND (NOT regexp_matches(mem_sql_normalize(q), '\binsert\b')
        OR regexp_full_match(mem_sql_normalize(q),
            ' ?insert into (main\.)?(sessions|events|memories|memory_sources|memory_actions|retrievals|retrieval_items|retrieval_event_items|context_links|memory_deduplications|memory_replacements|memory_correction_closures|capture_observations|answer_bindings)\b.*'))
);
