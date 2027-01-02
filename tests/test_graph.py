"""The relation graph: relations as memories, hop traversal, and entity resolution."""

from __future__ import annotations

import copy
import json

import pytest

from agent_memory import endpoints
from agent_memory.cli import main
from agent_memory.db import MemoryServer, sql_literal
from agent_memory.graph import Relation, hop_sql, normalize_entity, relations_sql
from agent_memory.graph.resolve import (
    Cluster,
    Entity,
    FailedBlock,
    OllamaResolver,
    Proposal,
    ResolveError,
    ResolverUnavailable,
    blocks,
    cluster_prompt,
    collect_entities,
    parse_clusters,
    plan_merges,
    propose,
)
from agent_memory.mcp_server import MemoryTools, ToolError
from agent_memory.review import reviewer

# model


def test_relation_normalization_metadata_validation_and_rename():
    assert normalize_entity("  Neil  Armstrong! ") == "neil armstrong"
    assert normalize_entity("\uff2e\uff21\uff33\uff21") == "nasa"  # fullwidth NASA
    assert normalize_entity("src/agent_memory/db.py") == "src/agent memory/db.py"
    assert "|" not in normalize_entity("a|b")
    assert normalize_entity("...") == ""

    rel = Relation(" Neil Armstrong ", "Commanded", "Apollo 11", "person", None)
    assert rel.key == "neil armstrong|commanded|apollo 11"
    assert rel.sentence == "Neil Armstrong Commanded Apollo 11"
    assert rel.triple == "(Neil Armstrong) --[Commanded]--> (Apollo 11)"
    assert rel.subject_type == "PERSON"
    again = Relation.from_metadata(json.loads(json.dumps(rel.metadata())))
    assert again == rel
    assert Relation.from_metadata({"other": 1}) is None
    assert Relation.from_metadata({"graph": {"subject": "a"}}) is None
    assert Relation.from_metadata(None) is None

    for subject, predicate, obj in (
        ("", "is", "b"),
        ("a", "", "b"),
        ("a", "is", "A"),
        ("a", "is", "!!!"),
    ):
        with pytest.raises(ValueError, match="must"):
            Relation(subject, predicate, obj)

    rel = Relation("Armstrong", "walked on", "Moon", "PERSON", "LOCATION")
    merged = rel.renamed("armstrong", "Neil Armstrong")
    assert merged.subject == "Neil Armstrong"
    assert merged.object == "Moon"
    assert merged.subject_type == "PERSON"
    assert merged.aliases == ("Armstrong",)
    assert merged.key == "neil armstrong|walked on|moon"
    assert rel.renamed("nobody", "X") is rel
    twice = merged.renamed("moon", "the Moon", "PLACE")
    assert twice.aliases == ("Armstrong", "Moon")
    assert twice.object_type == "PLACE"


# resolution helpers


def _entity(name: str, etype: str | None = None) -> Entity:
    return Entity(normalize_entity(name), name, etype, 1, (f"{name} did a thing",), (name,))


def test_entity_collection_blocking_prompt_and_cluster_repair():
    rels = [
        Relation("Armstrong", "commanded", "Apollo 11", "PERSON", "EVENT"),
        Relation("armstrong", "walked on", "Moon", None, "LOCATION"),
        Relation("Aldrin", "flew on", "Apollo 11", "PERSON"),
    ]
    found = collect_entities(rels)
    by_norm = {e.norm: e for e in found}
    assert by_norm["armstrong"].name == "Armstrong"
    assert by_norm["armstrong"].mentions == 2
    assert by_norm["armstrong"].forms == ("Armstrong", "armstrong")
    assert by_norm["apollo 11"].entity_type == "EVENT"
    assert by_norm["moon"].entity_type == "LOCATION"
    grouped = blocks(found, block_size=1)
    assert [(t, [e.name for e in members]) for t, members in grouped] == [
        ("EVENT", ["Apollo 11"]),
        ("LOCATION", ["Moon"]),
        ("PERSON", ["Aldrin"]),
        ("PERSON", ["Armstrong"]),
    ]
    prompt = cluster_prompt("PERSON", [by_norm["armstrong"], by_norm["aldrin"]])
    assert "- Armstrong: Armstrong commanded Apollo 11; armstrong walked on Moon" in prompt
    assert "PERSON entities" in prompt

    names = ["Edwin Aldrin", "Buzz Aldrin", "Jim Lovell", "NASA"]
    data = {
        "clusters": [
            {"canonical": "Buzz Aldrin", "aliases": ["edwin aldrin", "Buzz Aldrin"]},
            {"canonical": "Made Up", "aliases": ["Jim Lovell", "Edwin Aldrin", "Ghost"]},
            "garbage",
        ]
    }
    clusters = parse_clusters(data, names)
    assert clusters[0] == Cluster("Buzz Aldrin", ("Edwin Aldrin", "Buzz Aldrin"))
    # Edwin was already placed; Ghost is not an input; Made Up is not in its own cluster.
    assert clusters[1] == Cluster("Jim Lovell", ("Jim Lovell",))
    # NASA was dropped by the model and keeps its own cluster instead of vanishing.
    assert clusters[2] == Cluster("NASA", ("NASA",))
    merges = plan_merges(clusters, "PERSON")
    assert [(m.alias, m.canonical, m.entity_type) for m in merges] == [
        ("Edwin Aldrin", "Buzz Aldrin", "PERSON")
    ]


def test_propose_block_filtering_and_partial_failure_handling():
    calls: list[tuple[str, list[str]]] = []

    class RecordingStub:
        name = "stub"

        def clusters(self, entity_type, entities):
            calls.append((entity_type, [e.name for e in entities]))
            names = [e.name for e in entities]
            return parse_clusters({"clusters": [{"canonical": names[0], "aliases": names}]}, names)

    single_block_rels = [
        Relation("Neil Armstrong", "commanded", "Apollo 11", "PERSON", "EVENT"),
        Relation("Armstrong", "walked on", "Moon", "PERSON", "LOCATION"),
        Relation("Apollo 11", "landed on", "Moon", "EVENT", "LOCATION"),
    ]
    proposal = propose(single_block_rels, RecordingStub())
    assert calls == [("PERSON", ["Armstrong", "Neil Armstrong"])]
    assert [(m.alias, m.canonical) for m in proposal.merges] == [("Neil Armstrong", "Armstrong")]
    assert proposal.failed == []
    assert propose(single_block_rels, RecordingStub(), entity_type="event") == Proposal([], [])

    multi_block_rels = [
        Relation("Neil Armstrong", "commanded", "Apollo 11", "PERSON", "EVENT"),
        Relation("Armstrong", "flew", "Apollo Eleven", "PERSON", "EVENT"),
        Relation("Houston", "tracked", "Apollo 11", "LOCATION", "EVENT"),
        Relation("Mission Control", "tracked", "Apollo Eleven", "LOCATION", "EVENT"),
    ]
    asked: list[str] = []

    class FailingStub:
        name = "stub"

        def __init__(self, failure: ResolveError) -> None:
            self.failure = failure

        def clusters(self, entity_type, entities):
            asked.append(entity_type)
            if entity_type == "LOCATION":
                raise self.failure
            names = [e.name for e in entities]
            return parse_clusters({"clusters": [{"canonical": names[0], "aliases": names}]}, names)

    # One block's reply is unusable: the blocks around it still count.
    proposal = propose(multi_block_rels, FailingStub(ResolveError("model ran out of tokens")))
    assert asked == ["EVENT", "LOCATION", "PERSON"]
    assert [(m.alias, m.canonical) for m in proposal.merges] == [
        ("Apollo Eleven", "Apollo 11"),
        ("Neil Armstrong", "Armstrong"),
    ]
    assert proposal.failed == [
        FailedBlock("LOCATION", ("Houston", "Mission Control"), "model ran out of tokens")
    ]
    assert proposal.untried == 0

    # A server that cannot be asked will not answer the next block either.
    asked.clear()
    proposal = propose(multi_block_rels, FailingStub(ResolverUnavailable("connection refused")))
    assert asked == ["EVENT", "LOCATION"]
    assert [m.alias for m in proposal.merges] == ["Apollo Eleven"]
    assert [f.reason for f in proposal.failed] == ["connection refused"]
    assert proposal.untried == 1


def test_ollama_resolver_takes_three_attempts_before_giving_up(monkeypatch):
    seen: list[dict] = []
    replies: list[dict] = []

    def post(url, body, **_):
        seen.append({"url": url, **copy.deepcopy(body)})
        return replies.pop(0), 1.0

    monkeypatch.setattr(endpoints, "post_json", post)
    done = {"message": {"content": 'Sure: {"clusters": []} done'}}
    cut = {"message": {"content": "{", "thinking": "x" * 9000}, "done_reason": "length"}
    resolver = OllamaResolver("tiny", host="http://ollama.test")
    people = [_entity("A"), _entity("B")]
    apart = [Cluster("A", ("A",)), Cluster("B", ("B",))]

    replies[:] = [done]
    assert resolver.clusters("PERSON", people) == apart
    assert seen[0]["url"] == "http://ollama.test/api/chat"
    assert seen[0]["model"] == "tiny"
    assert seen[0]["format"] == "json"
    assert "- A: A did a thing" in seen[0]["messages"][0]["content"]
    # Nothing is said about thinking at first: the server decides.
    assert "think" not in seen[0]

    # Cut off: once more with room, then with thinking off and no grammar.
    seen.clear()
    replies[:] = [cut, cut, done]
    assert resolver.clusters("PERSON", people) == apart
    assert [b["options"]["num_predict"] for b in seen] == [4096, 12288, 4096]
    assert [b.get("think", "absent") for b in seen] == ["absent", "absent", False]
    assert [b.get("format", "absent") for b in seen] == ["json", "json", "absent"]

    # Still cut off: the error says where the budget went.
    seen.clear()
    replies[:] = [cut, cut, cut]
    with pytest.raises(ResolveError, match="ran out of tokens after 9000 chars of thinking"):
        resolver.clusters("PERSON", people)
    assert len(seen) == 3

    # An object without clusters is no answer either.
    replies[:] = [{"message": {"content": '{"nope": 1}'}}]
    with pytest.raises(ResolveError, match="no clusters list"):
        resolver.clusters("PERSON", people)

    # A server that cannot be asked is its own failure, after one request.
    seen.clear()

    def down(url, body, **_):
        seen.append(body)
        raise endpoints.EgressError(f"{url}: connection refused")

    monkeypatch.setattr(endpoints, "post_json", down)
    with pytest.raises(ResolverUnavailable, match="connection refused"):
        resolver.clusters("PERSON", people)
    assert len(seen) == 1


# live: relate, graph, merge


@pytest.fixture
def tools(live_cfg):
    t = MemoryTools(live_cfg, "factory-droid", harness_session_id="graph-1", project="apollo")
    yield t
    t.close()


@pytest.fixture
def human(live_cfg):
    t = reviewer(live_cfg)
    yield t
    t.close()


def q(client, sql):
    return client.query(sql)[1]


def _seed(tools, *, scope: str | None = None) -> dict[str, str]:
    ids = {}
    for s, p, o, st, ot in [
        ("Neil Armstrong", "commanded", "Apollo 11", "PERSON", "EVENT"),
        ("Apollo 11", "landed on", "the Moon", "EVENT", "LOCATION"),
        ("Armstrong", "walked on", "the Moon", "PERSON", "LOCATION"),
        ("Edwin Aldrin", "flew on", "Apollo 11", "PERSON", "EVENT"),
        ("the Moon", "orbits", "Earth", "LOCATION", "LOCATION"),
    ]:
        ids[f"{s}|{p}|{o}"] = tools.relate(s, p, o, st, ot, scope=scope)["memory_id"]
    return ids


def test_relate_metadata_dedupe_validation_and_redaction(tools, live_client):
    first = tools.relate("payments-api", "owned by", "Dana", "SERVICE", "person", scope="own")
    assert first["status"] == "active"
    assert first["key"] == "payments-api|owned by|dana"
    assert first["triple"] == "(payments-api) --[owned by]--> (Dana)"
    assert not first["deduplicated"]
    row = q(
        live_client,
        "SELECT type, key, content, metadata::JSON::VARCHAR FROM memories "
        f"WHERE memory_id = {sql_literal(first['memory_id'])}",
    )[0]
    assert row[:3] == ("fact", "payments-api|owned by|dana", "payments-api owned by Dana")
    graph = json.loads(row[3])["graph"]
    assert graph["subject_type"] == "SERVICE"
    assert graph["object_type"] == "PERSON"
    assert graph["object_norm"] == "dana"

    # Same edge, different surface forms and prose: confirmed, not duplicated.
    again = tools.relate(
        "Payments API".replace("Payments API", "PAYMENTS-API"),
        "Owned By",
        "dana!",
        content="Dana is the on-call owner of payments-api",
        scope="own",
    )
    assert again["deduplicated"]
    assert again["memory_id"] == first["memory_id"]
    assert q(
        live_client,
        "SELECT action, reason FROM memory_actions "
        f"WHERE memory_id = {sql_literal(first['memory_id'])}",
    ) == [("confirm", "relate() with the same subject, predicate, and object")]

    quarantined = tools.relate("x-lib", "depends on", "y-lib", trust_level="tool", scope="own")
    assert quarantined["status"] == "quarantined"
    with pytest.raises(ToolError):
        tools.relate("same", "is", "SAME")
    with pytest.raises(ToolError):
        tools.relate("a", "b", "c", trust_level="imported")

    # Built at runtime so no token-shaped literal sits in the source.
    fake_token = "ghp_" + "x" * 36
    stored = tools.relate("deploy job", "uses token", fake_token, scope="secret")
    redacted_row = q(
        live_client,
        "SELECT key, content, metadata::JSON::VARCHAR FROM memories "
        f"WHERE memory_id = {sql_literal(stored['memory_id'])}",
    )[0]
    assert all("ghp_" not in cell for cell in redacted_row)


def test_graph_walks_hops_logs_the_retrieval_and_misses_unresolved_aliases(tools, live_client):
    scope = "walk-hops"
    ids = _seed(tools, scope=scope)
    one = tools.graph("NEIL ARMSTRONG", hops=1, scopes=[scope])
    assert one["strategy"] == "graph_hop_v1"
    assert one["triples"] == ["(Neil Armstrong) --[commanded]--> (Apollo 11)"]
    assert one["entities"] == ["Apollo 11", "Neil Armstrong"]

    two = tools.graph("neil armstrong", hops=2, scopes=[scope])
    keys = {i["key"]: i["depth"] for i in two["items"]}
    assert keys == {
        "neil armstrong|commanded|apollo 11": 0,
        "apollo 11|landed on|the moon": 1,
        "edwin aldrin|flew on|apollo 11": 1,
    }
    # "Armstrong" is a different node until it is merged, and Earth is three hops out.
    assert "armstrong|walked on|the moon" not in keys
    assert "the moon|orbits|earth" not in keys
    assert two["candidates"] == 3
    assert "status" not in two["items"][0]
    assert two["items"][0]["score"] == 1.0
    assert two["items"][-1]["score_components"] == {"depth": 1.0}

    retrieval = q(
        live_client,
        "SELECT strategy, query_text, candidates, returned, params::JSON::VARCHAR, sql_used "
        f"FROM retrievals WHERE retrieval_id = {sql_literal(two['retrieval_id'])}",
    )[0]
    assert retrieval[:4] == ("graph_hop_v1", "neil armstrong", 3, 3)
    assert json.loads(retrieval[4])["hops"] == 2
    assert "WITH RECURSIVE" in retrieval[5]
    items = q(
        live_client,
        "SELECT rank, memory_id::VARCHAR, score, status_at_recall FROM retrieval_items "
        f"WHERE retrieval_id = {sql_literal(two['retrieval_id'])} ORDER BY rank",
    )
    assert items[0] == (1, ids["Neil Armstrong|commanded|Apollo 11"], 1.0, "active")
    assert len(items) == 3
    event = q(
        live_client,
        "SELECT kind, content, payload::JSON::VARCHAR FROM events "
        f"WHERE event_id = {sql_literal(two['request_event_id'])}",
    )[0]
    assert event[:2] == ("memory_recall", "neil armstrong")
    assert json.loads(event[2])["graph"] == {"entity_norm": "neil armstrong", "hops": 2}

    cited = tools.cite(retrieval_id=two["retrieval_id"], memory_ids=[items[0][1]])
    why = q(
        live_client,
        "SELECT via, memory_id::VARCHAR FROM why_answer "
        f"WHERE answer_event_id = {sql_literal(cited['answer_event_id'])}",
    )
    assert ("cited_memory", items[0][1]) in why

    nothing = tools.graph("nobody here", hops=3, scopes=[scope])
    assert nothing["items"] == []
    assert nothing["candidates"] == 0
    assert nothing["retrieval_id"] is not None  # misses are logged too
    with pytest.raises(ToolError):
        tools.graph("   ")


def test_listing_relations_and_graph_sql_policy_through_quack(tools, live_client):
    first = tools.relate("Ada", "wrote", "the parser", "PERSON", "MODULE", scope="listing")
    second = tools.relate("the parser", "feeds", "the planner", "MODULE", "MODULE", scope="listing")
    tools.relate("x-lib", "wraps", "y-lib", trust_level="tool", scope="listing")  # quarantined

    listed = tools.relations(scopes=["listing"])
    assert not listed["degraded"]
    assert listed["strategy"] == "graph_relations_v1"
    assert listed["candidates"] == 2
    assert [i["memory_id"] for i in listed["items"]] == [first["memory_id"], second["memory_id"]]
    assert listed["items"][0]["triple"] == "(Ada) --[wrote]--> (the parser)"
    assert "status" not in listed["items"][0]

    wanted = sql_literal(listed["retrieval_id"])
    assert q(
        live_client,
        "SELECT strategy, query_text, scopes, candidates, returned, session_id::VARCHAR "
        f"FROM retrievals WHERE retrieval_id = {wanted}",
    ) == [("graph_relations_v1", None, ["listing"], 2, 2, tools.session_id)]
    # A listing does not rank, so its items carry no score.
    assert q(
        live_client,
        "SELECT rank, memory_id::VARCHAR, score, injected, status_at_recall "
        f"FROM retrieval_items WHERE retrieval_id = {wanted} ORDER BY rank",
    ) == [
        (1, first["memory_id"], None, True, "active"),
        (2, second["memory_id"], None, True, "active"),
    ]
    assert q(
        live_client,
        "SELECT kind, content FROM events "
        f"WHERE event_id = {sql_literal(listed['request_event_id'])}",
    ) == [("memory_recall", None)]

    nothing = tools.relations(scopes=["listing-nothing"])
    assert nothing["items"] == []
    assert nothing["retrieval_id"] is not None  # misses are logged too

    # Both graph SQL statements classify as SELECT-style after literal stripping.
    assert live_client.query(hop_sql("x|y", 3, ["global"], ["fact"]))[1] == []
    assert live_client.query(relations_sql(["global"], ["x"], ["fact"]))[1] == []


def test_a_merge_names_the_recall_it_was_proposed_from(tools, live_client):
    tools.relate("Kat", "maintains", "the indexer", scope="named")
    listed = tools.relations(scopes=["named"])
    with pytest.raises(ToolError, match="retrieval_id"):
        tools.merge_entity("Kat", "Katherine", "same person", ["named"], retrieval_id="latest")

    named = tools.merge_entity(
        "Kat", "Katherine", "same person", ["named"], retrieval_id=listed["retrieval_id"]
    )
    plain = tools.merge_entity("Katherine", "Katherine Wu", "full name", ["named"])
    payloads = [
        json.loads(
            q(
                live_client,
                "SELECT payload::JSON::VARCHAR FROM events "
                f"WHERE event_id = {sql_literal(result['event_id'])}",
            )[0][0]
        )["merge"]
        for result in (named, plain)
    ]
    assert payloads[0]["retrieval_id"] == listed["retrieval_id"]
    assert "retrieval_id" not in payloads[1]


def test_merge_entity_supersedes_rewrites_and_retires_as_history(tools, human, live_client):
    scope = "merge-history"
    ids = _seed(tools, scope=scope)
    recall = tools.recall("anything", scopes=[scope])
    source = recall["request_event_id"]
    # A tool-derived relation that was approved must stay approved after the merge.
    approved = tools.relate(
        "Armstrong",
        "trained at",
        "Edwards AFB",
        "PERSON",
        "LOCATION",
        scope=scope,
        trust_level="tool",
        source_event_ids=[source],
    )
    human.review("approve", approved["memory_id"], "checked")

    result = tools.merge_entity(
        "armstrong", "Neil Armstrong", "same astronaut", scopes=[scope], canonical_type="PERSON"
    )
    assert not result["degraded"]
    superseded = {s["memory_id"]: s for s in result["superseded"]}
    assert set(superseded) == {ids["Armstrong|walked on|the Moon"], approved["memory_id"]}
    assert result["retired"] == []

    walked = superseded[ids["Armstrong|walked on|the Moon"]]
    assert walked["key"] == "neil armstrong|walked on|the moon"
    new_row = q(
        live_client,
        "SELECT content, supersedes::VARCHAR, trust_level, metadata::JSON::VARCHAR, "
        "ms.status FROM memories m JOIN memory_status ms USING (memory_id) "
        f"WHERE memory_id = {sql_literal(walked['by'])}",
    )[0]
    assert new_row[0] == "Neil Armstrong walked on the Moon"
    assert new_row[1] == ids["Armstrong|walked on|the Moon"]
    assert json.loads(new_row[3])["graph"]["aliases"] == ["Armstrong"]
    assert new_row[4] == "active"
    statuses = dict(
        q(
            live_client,
            "SELECT memory_id::VARCHAR, status FROM memory_status WHERE memory_id IN "
            f"({sql_literal(ids['Armstrong|walked on|the Moon'])}, "
            f"{sql_literal(approved['memory_id'])})",
        )
    )
    assert set(statuses.values()) == {"superseded"}

    carried = superseded[approved["memory_id"]]["by"]
    assert q(
        live_client,
        f"SELECT trust_level, ms.status FROM memories m JOIN memory_status ms USING (memory_id) "
        f"WHERE memory_id = {sql_literal(carried)}",
    ) == [("tool", "active")]
    sources = q(
        live_client,
        "SELECT event_id::VARCHAR, relation FROM memory_sources "
        f"WHERE memory_id = {sql_literal(carried)} ORDER BY event_id",
    )
    assert (source, "derived_from") in sources
    assert (result["event_id"], "derived_from") in sources
    assert len(sources) == 3  # original write event, the source, and the merge event

    # The graph is now connected through the canonical node.
    two = tools.graph("Neil Armstrong", hops=1, scopes=[scope])
    assert sorted(i["key"] for i in two["items"]) == [
        "neil armstrong|commanded|apollo 11",
        "neil armstrong|trained at|edwards afb",
        "neil armstrong|walked on|the moon",
    ]

    # Merging into a relation that already exists retires the duplicate instead.
    buzz = tools.relate("Buzz", "flew on", "Apollo 11", "PERSON", "EVENT", scope=scope)
    second = tools.merge_entity("Buzz", "Edwin Aldrin", "nickname", scopes=[scope])
    assert second["superseded"] == []
    assert second["retired"] == [
        {"memory_id": buzz["memory_id"], "into": ids["Edwin Aldrin|flew on|Apollo 11"]}
    ]
    action = q(
        live_client,
        "SELECT action, related_memory_id::VARCHAR, actor FROM memory_actions "
        f"WHERE memory_id = {sql_literal(buzz['memory_id'])}",
    )
    assert action == [("retire", ids["Edwin Aldrin|flew on|Apollo 11"], "factory-droid")]

    assert (
        tools.merge_entity("Nobody", "Someone", "no such entity", scopes=[scope])["superseded"]
        == []
    )
    with pytest.raises(ToolError):
        tools.merge_entity("Same", "same", "x")
    with pytest.raises(ToolError):
        tools.merge_entity("a", "b", "  ")


@pytest.mark.parametrize(
    ("subject", "predicate", "obj"),
    [("PG", "is short for", "PostgreSQL"), ("PostgreSQL", "is also called", "PG")],
)
def test_merge_entity_retires_a_relation_that_links_the_two_names(
    tools, live_client, subject, predicate, obj
):
    scope = f"links-{subject.lower()}"  # The module shares one ledger; each case needs its own.
    link = tools.relate(subject, predicate, obj, "DATABASE", "DATABASE", scope=scope)
    other = tools.relate("PG", "backs", "billing-svc", "DATABASE", "SERVICE", scope=scope)

    result = tools.merge_entity("PG", "PostgreSQL", "same database", scopes=[scope])

    assert not result["degraded"]
    assert result["retired"] == [{"memory_id": link["memory_id"], "into": None}]
    assert [s["memory_id"] for s in result["superseded"]] == [other["memory_id"]]
    assert q(
        live_client,
        "SELECT ms.status, a.action, a.related_memory_id, a.event_id::VARCHAR "
        "FROM memory_status ms JOIN memory_actions a USING (memory_id) "
        f"WHERE memory_id = {sql_literal(link['memory_id'])}",
    ) == [("retired", "retire", None, result["event_id"])]
    # The alias is no longer a node of its own beside the canonical name.
    assert [i["key"] for i in tools.graph("PostgreSQL", hops=2, scopes=[scope])["items"]] == [
        "postgresql|backs|billing-svc"
    ]


def _merged_content(tools, live_client, alias, canonical, **relation):
    note = tools.relate(**relation)
    (renamed,) = tools.merge_entity(alias, canonical, "same entity")["superseded"]
    assert renamed["memory_id"] == note["memory_id"]
    return q(
        live_client, f"SELECT content FROM memories WHERE memory_id = {sql_literal(renamed['by'])}"
    )[0][0]


def test_merge_entity_prose_replacement_word_boundaries_and_backslashes(tools, live_client):
    # The alias is also the start of other words, and part of a longer entity name.
    content = _merged_content(
        tools,
        live_client,
        "Al",
        "Alice Liddell",
        subject="Al",
        predicate="maintains",
        object="the alerting rules",
        content="Al also maintains the alerting rules, with al-bot. Ask Al.",
    )
    assert (
        content
        == "Alice Liddell also maintains the alerting rules, with al-bot. Ask Alice Liddell."
    )

    escaped = _merged_content(
        tools,
        live_client,
        "Dana",
        r"CORP\dana",
        subject="payments-api",
        predicate="owned by",
        object="Dana",
        content="payments-api is owned by Dana",
    )
    assert escaped == r"payments-api is owned by CORP\dana"


# live: CLI


def test_mem_graph_cli_entities_show_and_resolve(live_cfg, monkeypatch, capsys):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    seed = MemoryTools(live_cfg, "oh-my-pi", harness_session_id="cli-seed", project="cli")
    try:
        seed.relate("Alice Chen", "owns", "billing-svc", "PERSON", "SERVICE")
        seed.relate("A. Chen", "reviews", "billing-svc", "PERSON", "SERVICE")
        seed.relate("billing-svc", "depends on", "ledger-db", "SERVICE", "DATABASE")
    finally:
        seed.close()

    def mem(*args: str) -> tuple[int, str]:
        code = main(["--home", str(live_cfg.home), "--port", str(live_cfg.port), "graph", *args])
        return code, capsys.readouterr().out

    code, out = mem("entities", "--scope", "cli")
    assert code == 0
    assert "Alice Chen" in out
    assert "A. Chen" in out
    assert "4 entities" in out

    code, out = mem("show", "billing-svc", "--hops", "1", "--scope", "cli")
    assert code == 0
    assert "(Alice Chen) --[owns]--> (billing-svc)" in out
    assert "3 of 3 edges" in out

    def post(url, body, **_):
        prompt = body["messages"][0]["content"]
        if "Alice Chen" in prompt:
            cluster = {"canonical": "Alice Chen", "aliases": ["Alice Chen", "A. Chen"]}
            content = {"clusters": [cluster]}
        else:
            content = {"clusters": []}
        return {"message": {"content": json.dumps(content)}}, 1.0

    monkeypatch.setattr(endpoints, "post_json", post)
    code, out = mem("resolve", "--scope", "cli", "--model", "stub")
    assert code == 0
    assert "A. Chen  ->  Alice Chen  (PERSON)" in out
    assert "proposal only" in out

    code, out = mem("resolve", "--scope", "cli", "--model", "stub", "--apply")
    assert code == 0
    assert "merged 'A. Chen' into 'Alice Chen': 1 superseded, 0 retired" in out

    code, out = mem("show", "Alice Chen", "--hops", "1", "--scope", "cli")
    assert "(Alice Chen) --[reviews]--> (billing-svc)" in out
    assert "(Alice Chen) --[owns]--> (billing-svc)" in out

    code, out = mem("resolve", "--scope", "cli", "--model", "stub")
    assert code == 0
    assert "proposes no merges" in out

    code, out = mem("entities", "--scope", "nothing-here")
    assert code == 0
    assert "no relations" in out


def test_mem_graph_resolve_keeps_the_merges_of_blocks_that_worked(live_cfg, monkeypatch, capsys):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    seed = MemoryTools(live_cfg, "oh-my-pi", harness_session_id="partial-seed", project="partial")
    try:
        seed.relate("Cy Ng", "owns", "auth-svc", "PERSON", "SERVICE")
        seed.relate("C. Ng", "reviews", "auth-api", "PERSON", "SERVICE")
    finally:
        seed.close()

    def mem(*args: str) -> tuple[int, str]:
        code = main(["--home", str(live_cfg.home), "--port", str(live_cfg.port), "graph", *args])
        return code, capsys.readouterr().out

    def post(url, body, **_):
        if "SERVICE entities" in body["messages"][0]["content"]:
            return {"message": {"content": "{"}, "done_reason": "length"}, 1.0
        cluster = {"canonical": "Cy Ng", "aliases": ["Cy Ng", "C. Ng"]}
        return {"message": {"content": json.dumps({"clusters": [cluster]})}}, 1.0

    monkeypatch.setattr(endpoints, "post_json", post)
    failed = (
        "mem graph: could not cluster 2 SERVICE entities ('auth-api' to 'auth-svc'): "
        "model ran out of tokens; JSON incomplete: '{'"
    )
    code, out = mem("resolve", "--scope", "partial", "--model", "stub")
    assert code == 1
    assert "C. Ng  ->  Cy Ng  (PERSON)" in out
    assert "proposal only" in out
    assert out.splitlines()[-1] == failed

    code, out = mem("resolve", "--scope", "partial", "--model", "stub", "--apply")
    assert code == 1
    assert "merged 'C. Ng' into 'Cy Ng': 1 superseded, 0 retired" in out
    assert out.splitlines()[-1] == failed
    code, out = mem("show", "Cy Ng", "--hops", "1", "--scope", "partial")
    assert "(Cy Ng) --[reviews]--> (auth-api)" in out

    # Nothing left to merge, and the block that failed is still reported.
    code, out = mem("resolve", "--scope", "partial", "--model", "stub")
    assert code == 1
    assert "proposes no merges" not in out
    assert out.splitlines() == [failed]

    # A server that cannot be asked: the first block is named, the rest are not tried.
    seed = MemoryTools(live_cfg, "oh-my-pi", harness_session_id="partial-seed-2", project="partial")
    try:
        seed.relate("Di Wu", "owns", "auth-svc", "PERSON", "SERVICE")
    finally:
        seed.close()
    asked: list[str] = []

    def down(url, body, **_):
        asked.append(url)
        raise endpoints.EgressError(f"{url}: connection refused")

    monkeypatch.setattr(endpoints, "post_json", down)
    code, out = mem(
        "resolve", "--scope", "partial", "--model", "stub", "--host", "http://localhost:1"
    )
    assert code == 1
    assert out.splitlines() == [
        "mem graph: could not cluster 2 PERSON entities ('Cy Ng' to 'Di Wu'): "
        "http://localhost:1/api/chat: connection refused",
        "mem graph: 1 more block was not tried",
    ]
    assert len(asked) == 1


def test_mem_graph_entities_and_resolve_record_what_they_read(
    live_cfg, live_client, monkeypatch, capsys
):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    seed = MemoryTools(live_cfg, "oh-my-pi", harness_session_id="recorded-seed", project="recorded")
    try:
        owns = seed.relate("Bo Li", "owns", "search-svc", "PERSON", "SERVICE")["memory_id"]
        reviews = seed.relate("B. Li", "reviews", "search-svc", "PERSON", "SERVICE")["memory_id"]
    finally:
        seed.close()

    def mem(*args: str) -> tuple[int, str]:
        code = main(["--home", str(live_cfg.home), "--port", str(live_cfg.port), "graph", *args])
        return code, capsys.readouterr().out

    def listings() -> list[tuple]:
        return q(
            live_client,
            "SELECT r.retrieval_id::VARCHAR, r.returned, s.agent_id FROM retrievals r "
            "JOIN sessions s USING (session_id) WHERE r.strategy = 'graph_relations_v1' "
            "AND list_contains(r.scopes, 'recorded') ORDER BY r.created_at",
        )

    code, out = mem("entities", "--scope", "recorded")
    assert code == 0
    assert listings() == [(listings()[0][0], 2, "human")]
    assert f"3 entities; retrieval {listings()[0][0]}" in out

    def post(url, body, **_):
        cluster = {"canonical": "Bo Li", "aliases": ["Bo Li", "B. Li"]}
        return {"message": {"content": json.dumps({"clusters": [cluster]})}}, 1.0

    monkeypatch.setattr(endpoints, "post_json", post)
    code, out = mem("resolve", "--scope", "recorded", "--model", "stub")
    assert code == 0
    assert len(listings()) == 2
    assert f"proposed from 2 relations; retrieval {listings()[-1][0]}" in out

    code, out = mem("resolve", "--scope", "recorded", "--model", "stub", "--apply")
    assert code == 0
    assert "merged 'B. Li' into 'Bo Li': 1 superseded, 0 retired" in out
    assert len(listings()) == 3
    shown_to_the_model = listings()[-1][0]
    # The merge says which recall it was proposed from, and that recall says what was read.
    assert q(
        live_client,
        "SELECT json_extract_string(payload::JSON, '$.merge.retrieval_id') FROM events "
        "WHERE kind = 'memory_write' "
        "AND json_extract_string(payload::JSON, '$.merge.alias') = 'B. Li'",
    ) == [(shown_to_the_model,)]
    assert q(
        live_client,
        "SELECT memory_id::VARCHAR, status_at_recall FROM retrieval_items "
        f"WHERE retrieval_id = {sql_literal(shown_to_the_model)} ORDER BY rank",
    ) == [(owns, "active"), (reviews, "active")]

    code, out = mem("entities", "--scope", "recorded-nothing")
    assert code == 0
    assert "no relations" in out
    assert q(
        live_client,
        "SELECT returned FROM retrievals WHERE strategy = 'graph_relations_v1' "
        "AND list_contains(scopes, 'recorded-nothing')",
    ) == [(0,)]


def test_mem_graph_with_an_unknown_agent_fails_in_one_line(
    live_cfg, live_client, monkeypatch, capsys
):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)
    base = ["--home", str(live_cfg.home), "--port", str(live_cfg.port), "graph"]
    for args in (["entities"], ["show", "anything"], ["resolve", "--model", "stub"]):
        assert main([*base, *args, "--agent", "nobody-registered"]) == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert err.splitlines() == [
            "mem: unknown agent 'nobody-registered'; set AGENT_MEMORY_AGENT, "
            "or --agent at the CLI, to a registered agent"
        ]
    assert q(live_client, "SELECT count(*) FROM sessions WHERE agent_id = 'nobody-registered'") == [
        (0,)
    ]


def test_mem_graph_cli_degraded_and_empty_resolve(live_cfg, down_cfg, cfg, monkeypatch, capsys):
    for var in ("AGENT_MEMORY_HOME", "AGENT_MEMORY_HOST", "AGENT_MEMORY_PORT"):
        monkeypatch.delenv(var, raising=False)

    def run(target_cfg, *args: str) -> tuple[int, str, str]:
        code = main(
            ["--home", str(target_cfg.home), "--port", str(target_cfg.port), "graph", *args]
        )
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    # Unreachable server produces degraded exit 1 with a single `mem graph:` message.
    for args in (
        ("entities", "--scope", "empty"),
        ("show", "billing-svc", "--scope", "empty"),
        ("resolve", "--scope", "empty", "--model", "stub"),
    ):
        code, out, _ = run(down_cfg, *args)
        assert code == 1
        assert "mem graph:" in out

    # Empty scope on a live server reports no relations without invoking the model.
    called = False

    def unexpected_post(*_a, **_kw):
        nonlocal called
        called = True
        raise AssertionError("model should not be called when there are no relations")

    monkeypatch.setattr(endpoints, "post_json", unexpected_post)
    code, out, _ = run(live_cfg, "resolve", "--scope", "empty-resolve-scope", "--model", "stub")
    assert code == 0
    assert "no relations recorded in these scopes" in out
    assert not called

    # Server disappearing between listing and `--apply` reports the degraded merge cleanly.
    server = MemoryServer(cfg, export_interval_hours=0)
    server.start()
    try:
        seed = MemoryTools(cfg, "oh-my-pi", harness_session_id="drop-seed", project="drop")
        try:
            seed.relate("Alpha Service", "calls", "db", "SERVICE", "DATABASE", scope="drop")
            seed.relate("Alpha Svc", "reads", "db", "SERVICE", "DATABASE", scope="drop")
        finally:
            seed.close()

        def post_and_stop(url, body, **_):
            server.stop()
            cluster = {"canonical": "Alpha Service", "aliases": ["Alpha Service", "Alpha Svc"]}
            return {"message": {"content": json.dumps({"clusters": [cluster]})}}, 1.0

        monkeypatch.setattr(endpoints, "post_json", post_and_stop)
        code, out, _ = run(cfg, "resolve", "--scope", "drop", "--model", "stub", "--apply")
        assert code == 1
        assert "mem graph:" in out
    finally:
        server.stop()
