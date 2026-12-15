"""Unit tests for modular multi-subgraph edge recall, reranking, and sparse hub budgeting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bcg.construct.unified.edge_recall import (
    ModularEdgePolicy,
    are_same_external_site,
    build_assistant_candidate_pool,
    build_tool_candidate_pool,
    enforce_sparse_edge_budget,
    is_atomic_factual_node,
    registrable_site,
    semantic_node_text,
)
from bcg.construct.unified.extract import build_modular_relation_extraction_prompt
from bcg.construct.unified.stream import StreamOptions, StreamingBeliefBuilder


class _StubEmbedder:
    """Deterministic bag-of-keywords embedder for offline unit tests."""

    _VOCAB = (
        "land",
        "revenue",
        "budget",
        "tax",
        "housing",
        "migrant",
        "hukou",
        "panel",
        "cities",
        "debt",
    )

    def set_log_path(self, _path: Any) -> None:
        return None

    def embed(self, texts: list[str], purpose: str = "") -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            low = t.lower()
            vec = [1.0 if w in low else 0.0 for w in self._VOCAB]
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = [x / norm for x in vec]
            out.append(vec)
        return out


class _StubReranker:
    """Deterministic cross-encoder stub scoring exact topic-pair relevance."""

    def __init__(self, score_fn):
        self._fn = score_fn
        self.calls: list[list[tuple[str, str]]] = []

    def score_pairs(self, pairs: list[tuple[str, str]], **kwargs) -> list[float]:
        self.calls.append(list(pairs))
        return [float(self._fn(q, d)) for q, d in pairs]


def _make_node(
    nid: int,
    *,
    role: str = "tool",
    turn_id: int = 1,
    belief: str = "",
    task_role: str | None = "evidence",
    extraction_method: str | None = "compact_llm_tool_result",
    host: str = "",
    confidence: float = 0.70,
    entities: list[str] | None = None,
    source_component: str | None = None,
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "id": nid,
        "node_type": "belief",
        "role": role,
        "belief": belief,
        "task_role": task_role,
        "extraction_method": extraction_method,
        "confidence": confidence,
        "initial_confidence": confidence,
        "entities": entities or [],
        "source": {"turn_id": turn_id},
    }
    if host:
        node["source_host"] = host
        node["source_url"] = f"https://{host}/article/{nid}"
    if source_component:
        node["source_component"] = source_component
    return node


def test_tool_candidate_pool_filters_blobs_same_host_and_nonfactual_thinking():
    policy = ModularEdgePolicy(
        strategy="modular_rerank",
        tool_max_candidates=20,
        tool_max_thinking=4,
        tool_max_recent=4,
        tool_max_recalled=12,
        max_per_host=2,
        reranker_threshold=0.50,
    )
    active = [
        _make_node(0, role="user", turn_id=0, belief="Research China land finance", task_role="other", extraction_method=None),
        # Step 2 (turn 2): independent land revenue anchors + 3 from same host (host cap = 2)
        _make_node(10, turn_id=2, belief="Land transfer revenue reached 30% of local budget in 2021", host="piie.com", confidence=0.80, entities=["land transfer revenue"]),
        _make_node(11, turn_id=2, belief="Land revenue grew 43% from 1991 to 2008", host="lincolninst.edu", confidence=0.85, entities=["land revenue"]),
        _make_node(12, turn_id=2, belief="Land revenue detail 2 from Lincoln", host="lincolninst.edu", confidence=0.75, entities=["land revenue"]),
        _make_node(13, turn_id=2, belief="Land revenue detail 3 from Lincoln", host="lincolninst.edu", confidence=0.60, entities=["land revenue"]),
        # Unrelated subtopic (should be gated out by reranker < 0.50)
        _make_node(14, turn_id=2, belief="Migrant workers face hukou housing barriers in Shenzhen", host="polyu.edu.hk", confidence=0.73, entities=["hukou"]),
        # Same-host echo as new fact (must be excluded from cross-source recalled pool)
        _make_node(15, turn_id=3, belief="Land transfer revenue rose to 42% in 2020 (earlier excerpt)", host="ckgsb.edu.cn", confidence=0.73, entities=["land transfer revenue"]),
        # Legacy rule_tool_result dump blob (must NEVER enter recalled pool)
        _make_node(16, turn_id=3, belief="web_search returned 10 results about land revenue budget", extraction_method="rule_tool_result", host="dump.org", confidence=0.50),
        # Current step (turn 10): 1 substantive conclusion + 1 procedural plan (plan must be excluded)
        _make_node(20, role="assistant", turn_id=10, belief="Verify whether land share was 30% or 42%", task_role="conclusion", extraction_method=None, source_component="thinking"),
        _make_node(21, role="assistant", turn_id=10, belief="Run English web_search queries next", task_role="plan", extraction_method=None, source_component="thinking"),
        # Current tool turn (turn 11): new fact
        _make_node(30, turn_id=11, belief="Land transfer revenue rose from 5.9% to 42% of budget", host="ckgsb.edu.cn", confidence=0.73, entities=["land transfer revenue"]),
    ]
    reranker = _StubReranker(lambda q, d: 0.92 if "land" in d.lower() else 0.05)
    selected, diag = build_tool_candidate_pool(
        new_facts=[active[-1]],
        active_nodes=active,
        current_turn_idx=11,
        step_thinking_ids={20, 21},
        policy=policy,
        embedder=_StubEmbedder(),
        reranker=reranker,
    )
    assert diag["used_reranker"] is True
    assert 20 in selected  # substantive thinking kept
    assert 21 not in selected  # plan filtered out
    assert 0 not in selected  # user ROOT excluded
    assert 16 not in selected  # rule_tool_result dump blob excluded
    assert 15 not in selected  # same host as B30 (ckgsb.edu.cn) excluded
    assert 14 not in selected  # unrelated subtopic gated out by reranker (< 0.50)
    assert 10 in selected  # piie.com recalled
    lincoln_in = [nid for nid in (11, 12, 13) if nid in selected]
    assert len(lincoln_in) == 2  # max_per_host = 2 enforced


def test_tool_candidate_pool_round_robin_fairness():
    """One dominant new fact must not monopolize all 12 recalled slots."""
    policy = ModularEdgePolicy(
        strategy="modular_rerank",
        tool_max_candidates=12,
        tool_max_thinking=0,
        tool_max_recent=0,
        tool_max_recalled=6,
        max_per_host=2,
        reranker_threshold=0.50,
    )
    active = []
    for i in range(6):
        active.append(
            _make_node(i + 1, turn_id=1, belief=f"Land revenue stat {i}", host=f"land{i}.org", confidence=0.80, entities=["land revenue"])
        )
    active.append(
        _make_node(10, turn_id=1, belief="Migrant hukou housing policy in 2010", host="migrant0.edu", confidence=0.75, entities=["hukou"])
    )
    new_land = _make_node(50, turn_id=12, belief="Land revenue 42% of local budget", host="newland.org", entities=["land revenue"])
    new_migrant = _make_node(51, turn_id=12, belief="Migrant hukou housing opened in 2010", host="newmig.org", entities=["hukou"])
    active.extend([new_land, new_migrant])

    reranker = _StubReranker(
        lambda q, d: 0.99 if ("land" in q.lower() and "land" in d.lower())
        else (0.75 if ("hukou" in q.lower() and "hukou" in d.lower()) else 0.01)
    )
    selected, _ = build_tool_candidate_pool(
        new_facts=[new_land, new_migrant],
        active_nodes=active,
        current_turn_idx=12,
        step_thinking_ids=set(),
        policy=policy,
        embedder=_StubEmbedder(),
        reranker=reranker,
    )
    assert 10 in selected  # migrant fact got its top anchor despite land having 6 higher-scoring matches!


def test_enforce_sparse_edge_budget_and_same_turn_cross_source():
    policy = ModularEdgePolicy(
        strategy="modular_rerank",
        allow_same_turn_cross_source=True,
        max_edges_per_new_node=2,
        extra_contradicts_per_new_node=1,
    )
    nodes = {
        10: _make_node(10, turn_id=2, belief="Old A", host="a.gov", confidence=0.88),
        11: _make_node(11, turn_id=2, belief="Old B", host="b.edu", confidence=0.75),
        12: _make_node(12, turn_id=2, belief="Old C", host="c.org", confidence=0.55),
        13: _make_node(13, turn_id=2, belief="Old D", host="d.com", confidence=0.45),
        20: _make_node(20, turn_id=10, belief="New 1", host="e.edu", confidence=0.73),
        21: _make_node(21, turn_id=10, belief="New 2 diff host", host="f.org", confidence=0.73),
        22: _make_node(22, turn_id=10, belief="New 3 same host", host="e.edu", confidence=0.73),
    }
    raw = [
        # 1 contradiction + 3 supplements for node 20 -> must keep 1 contra + top 2 supplements (3 total)
        {"from_id": 20, "to_id": 10, "type": "contradicts", "note": "42% vs 30%"},
        {"from_id": 20, "to_id": 11, "type": "supplements", "note": "corroborates"},
        {"from_id": 20, "to_id": 12, "type": "supplements", "note": "adds detail"},
        {"from_id": 20, "to_id": 13, "type": "supplements", "note": "low-conf extra (should prune)"},
        # Same-turn cross-source (21 -> 20, f.org vs e.edu) ALLOWED
        {"from_id": 21, "to_id": 20, "type": "contradicts", "note": "policy vs practice"},
        # Same-turn SAME-source (22 -> 20, e.edu vs e.edu) BLOCKED
        {"from_id": 22, "to_id": 20, "type": "supplements", "note": "same page echo"},
        # Reversed cross-turn (10 -> 21) normalized to (21 -> 10)
        {"from_id": 10, "to_id": 21, "type": "supplements", "note": "reversed direction"},
    ]
    kept, stats = enforce_sparse_edge_budget(
        raw,
        new_ids={20, 21, 22},
        candidate_ids={10, 11, 12, 13},
        nodes_by_id=nodes,
        policy=policy,
        is_tool_turn=True,
    )
    from_20 = [r for r in kept if r["from_id"] == 20]
    assert len(from_20) == 3  # 2 normal + 1 extra contradicts
    assert {r["to_id"] for r in from_20} == {10, 11, 12}
    assert stats["dropped_budget"] == 1
    assert stats["dropped_same_source_intra"] == 1
    assert any(r["from_id"] == 21 and r["to_id"] == 20 for r in kept)
    assert any(r["from_id"] == 21 and r["to_id"] == 10 for r in kept)
    assert not any(r["from_id"] == 22 for r in kept)


def test_assistant_candidate_pool_lifts_single_layer_restriction():
    policy = ModularEdgePolicy(
        strategy="modular_rerank",
        assistant_max_candidates=18,
        assistant_max_prev_tool=9,
        max_per_host=2,
        reranker_threshold=0.50,
    )
    active = [
        _make_node(0, role="user", turn_id=0, belief="Main research prompt", task_role="other", extraction_method=None),
        _make_node(5, turn_id=2, belief="Step 1 land revenue share was 43% in 2008", host="lincolninst.edu", confidence=0.85, entities=["land revenue"]),
        _make_node(25, turn_id=9, belief="Step 5 latest land revenue was 8.7T in 2021", host="stats.gov.cn", confidence=0.88, entities=["land revenue"]),
        _make_node(30, role="assistant", turn_id=10, belief="Synthesizing 2008 43% land revenue share with 2021 8.7T peak shows sustained reliance", task_role="conclusion", extraction_method=None, source_component="thinking"),
    ]
    reranker = _StubReranker(lambda q, d: 0.95 if "land" in d.lower() else 0.05)
    selected, diag = build_assistant_candidate_pool(
        new_thinking=[active[-1]],
        active_nodes=active,
        current_turn_idx=10,
        previous_tool_turn_idx=9,
        policy=policy,
        embedder=_StubEmbedder(),
        reranker=reranker,
    )
    # Both prev tool turn (turn 9: B25) AND distant Step 1 anchor (turn 2: B5) present in ONE pool!
    assert 25 in selected
    assert 5 in selected
    assert diag["prev_tool_candidates"] == 1
    assert diag["recalled_candidates"] == 1


def test_stream_builder_modular_skips_no_thinking_assistant_and_links_no_thinking_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end StreamingBeliefBuilder verification under modular_rerank."""
    relation_calls: list[dict[str, Any]] = []

    def fake_extract_nodes(client, model, *, role, content=None, sentences=None, **kwargs):
        txt = content or "\n".join(sentences or [])
        if role == "user":
            return {
                "nodes": [{"tmp_id": "n0", "node_type": "belief", "belief": "Analyze China land finance.", "stance": "confirmed", "entities": ["China"], "task_role": "other"}],
                "beliefs": [{"tmp_id": "n0", "node_type": "belief", "belief": "Analyze China land finance.", "stance": "confirmed", "entities": ["China"], "task_role": "other"}],
                "decisions": [],
                "relations": [],
                "raw_output": "{}",
                "skipped": False,
            }
        if "<tool_call>" in txt and "<thinking>" not in txt:
            return {
                "nodes": [{
                    "tmp_id": "n0", "node_type": "belief", "belief": "Assistant calls web_search for land revenue",
                    "stance": "confirmed", "entities": ["web_search"], "extraction_method": "rule_tool_call",
                    "tool_name": "web_search", "tool_call_id": "call_1", "tool_call_index": 0, "task_role": "other",
                }],
                "beliefs": [{
                    "tmp_id": "n0", "node_type": "belief", "belief": "Assistant calls web_search for land revenue",
                    "stance": "confirmed", "entities": ["web_search"], "extraction_method": "rule_tool_call",
                    "tool_name": "web_search", "tool_call_id": "call_1", "tool_call_index": 0, "task_role": "other",
                }],
                "decisions": [],
                "relations": [],
                "raw_output": None,
                "skipped": False,
                "extraction_method": "rule_tool_call",
            }
        return {"nodes": [], "beliefs": [], "decisions": [], "relations": [], "raw_output": "{}", "skipped": False}

    def fake_compact_tool_batch(client, model, *, items, **kwargs):
        out = []
        for idx, it in enumerate(items):
            body = str(it.get("content") or "")
            if "30%" in body:
                out.append({
                    "nodes": [{
                        "tmp_id": "n0", "node_type": "belief",
                        "belief": "Land sale revenue accounted for 30% of local government revenue in 2021.",
                        "stance": "confirmed", "entities": ["land sale revenue"],
                        "extraction_method": "compact_llm_tool_result", "tool_name": "web_search",
                        "tool_call_id": "call_1", "tool_result_index": idx,
                        "source_host": "worldbank.org", "source_url": "https://worldbank.org/1",
                        "source_rank": 1, "tool_result_items": [{"rank": 1, "url": "https://worldbank.org/1", "title": "World Bank"}],
                        "source_coefficient": 0.88, "task_role": "evidence",
                    }],
                    "beliefs": [], "decisions": [], "relations": [], "raw_output": "{}", "skipped": False,
                })
                out[-1]["beliefs"] = out[-1]["nodes"]
            else:
                out.append({
                    "nodes": [{
                        "tmp_id": "n0", "node_type": "belief",
                        "belief": "Land transfer revenue rose to 42% of local government revenue in 2020.",
                        "stance": "confirmed", "entities": ["land transfer revenue"],
                        "extraction_method": "compact_llm_tool_result", "tool_name": "web_search",
                        "tool_call_id": "call_1", "tool_result_index": idx,
                        "source_host": "nature.com", "source_url": "https://nature.com/2",
                        "source_rank": 1, "tool_result_items": [{"rank": 1, "url": "https://nature.com/2", "title": "Nature"}],
                        "source_coefficient": 0.78, "task_role": "evidence",
                    }],
                    "beliefs": [], "decisions": [], "relations": [], "raw_output": "{}", "skipped": False,
                })
                out[-1]["beliefs"] = out[-1]["nodes"]
        return out

    def fake_modular_relations(client, model, *, role, candidate_nodes_str, current_nodes_str, new_node_ids, reasoning_effort=None, **kwargs):
        relation_calls.append({"role": role, "effort": reasoning_effort, "new_ids": set(new_node_ids), "cands": json.loads(candidate_nodes_str)})
        cands = json.loads(candidate_nodes_str)
        if cands and new_node_ids:
            return {
                "relations": [{"from": min(new_node_ids), "to": cands[0]["id"], "type": "contradicts", "note": "42% vs 30% share discrepancy"}],
                "raw_output": "{}",
                "skipped": False,
            }
        return {"relations": [], "raw_output": "{}", "skipped": False}

    def fake_compact_tool_single(client, model, *, content, **kwargs):
        return fake_compact_tool_batch(client, model, items=[{"content": content}], **kwargs)[0]

    monkeypatch.setattr("bcg.construct.unified.stream.extract_nodes", fake_extract_nodes)
    monkeypatch.setattr("bcg.construct.unified.stream.extract_compact_tool_result_nodes", fake_compact_tool_single)
    monkeypatch.setattr("bcg.construct.unified.stream.extract_compact_tool_result_nodes_batch", fake_compact_tool_batch)
    monkeypatch.setattr("bcg.construct.unified.stream.extract_modular_relations", fake_modular_relations)

    opts = StreamOptions(
        incremental_merge=False,
        task_state_enabled=True,
        edge_generation={
            "strategy": "modular_rerank",
            "reasoning_effort": "low",
            "skip_no_thinking_assistant": True,
            "allow_same_turn_cross_source": True,
            "dense_fallback_threshold": 0.30,
        },
    )
    builder = StreamingBeliefBuilder(
        client=object(),
        model="gpt-6-luna",
        item_id="test_mod",
        out_dir=tmp_path,
        options=opts,
        embedder=_StubEmbedder(),
    )
    builder.ingest_turn("user", "Analyze China land finance.")

    # Step 1: pure tool-call assistant (NO thinking) + tool result (30%, piie.com)
    r_asst1 = builder.ingest_turn("assistant", '<tool_call>{"id":"call_1","name":"web_search","arguments":{"q":"land"}}</tool_call>')
    assert "skipped semantic edges" in (r_asst1.get("edge_skip_reason") or "")
    assert len(relation_calls) == 0  # skipped!

    builder.ingest_turn("tool", '<tool_result tool_call_id="call_1" name="web_search">30% revenue https://worldbank.org/1</tool_result>')

    # Step 2: pure tool-call assistant (NO thinking) + tool result (42%, nature.com)
    r_asst2 = builder.ingest_turn("assistant", '<tool_call>{"id":"call_1","name":"web_search","arguments":{"q":"land 2"}}</tool_call>')
    assert "skipped semantic edges" in (r_asst2.get("edge_skip_reason") or "")

    r_tool2 = builder.ingest_turn("tool", '<tool_result tool_call_id="call_1" name="web_search">42% revenue https://nature.com/2</tool_result>')
    # Tool turn WITH NO THINKING still ran modular_tool_rerank with effort=low and linked across sources!
    assert len(relation_calls) == 1
    assert relation_calls[0]["role"] == "tool"
    assert relation_calls[0]["effort"] == "low"
    contra_edges = [r for r in builder.graph.relations if r.get("type") == "contradicts"]
    assert len(contra_edges) == 1
    # Confidence propagation actually lowered the contradicted older fact!
    old_fact = builder.graph.beliefs[contra_edges[0]["to_id"]]
    assert old_fact["confidence"] < old_fact["initial_confidence"]
    assert any(a.get("strategy") == "modular_tool_rerank" for a in (r_tool2.get("edge_attempts") or []))


def test_rule_tool_result_filter_retains_clean_single_source_reads_and_excludes_noise():
    # Clean single-source deep reads MUST be kept as atomic factual nodes
    clean_fetch = _make_node(
        101,
        turn_id=4,
        extraction_method="rule_tool_result",
        host="oqmd.org",
        belief=(
            "The web_fetch tool returned: [S16 https://oqmd.org/] "
            "The OQMD is a database of DFT calculated thermodynamic properties of 1,407,395 materials."
        ),
    )
    clean_fetch["tool_name"] = "web_fetch"
    assert is_atomic_factual_node(clean_fetch) is True
    assert semantic_node_text(clean_fetch).startswith("The OQMD is a database")

    clean_read = _make_node(
        102,
        turn_id=5,
        extraction_method="rule_tool_result",
        host="climatepolicyinitiative.org",
        belief=(
            "The read_source tool returned: [S1 https://climatepolicyinitiative.org/report.pdf] "
            "L1500: Green bonds are exempt from issuance quotas and granted special review."
        ),
    )
    clean_read["tool_name"] = "read_source"
    assert is_atomic_factual_node(clean_read) is True

    # Multi-snippet web_search, python output, errors, empty reads, anti-bot pages MUST be excluded
    noisy_cases = [
        ("web_search", "worldbank.org", "The web_search tool returned 10 result(s) about green bonds in China."),
        ("run_python_code", "local", "The run_python_code tool returned: mean=42.1 std=3.2 median=41.5 across 120 samples."),
        ("web_fetch", "", "The web_fetch tool returned: [tool call skipped] exceeded the per-turn tool-call cap of 5."),
        ("web_fetch", "", "The web_fetch tool returned: Fetch unavailable (HTTP 403)."),
        ("find_in_source", "climatebonds.net", "The find_in_source tool returned: [S3 https://www.climatebonds.net/r.pdf] (no readable text)"),
        ("web_fetch", "pmc.ncbi.nlm.nih.gov", "The web_fetch tool returned: [S9 https://pmc.ncbi.nlm.nih.gov/a] Checking your browser before accessing pmc.ncbi.nlm.nih.gov"),
        ("web_fetch", "pubmed.ncbi.nlm.nih.gov", "The web_fetch tool returned: [S9 https://pubmed.ncbi.nlm.nih.gov/a] Cookies must be enabled to continue viewing this site."),
    ]
    for idx, (tool_name, host, belief) in enumerate(noisy_cases, start=200):
        node = _make_node(idx, turn_id=6, extraction_method="rule_tool_result", host=host, belief=belief)
        node["tool_name"] = tool_name
        assert is_atomic_factual_node(node) is False, f"Expected excluded: {tool_name} / {belief[:50]}"


def test_modular_prompt_excludes_bibliographic_and_growth_contradicts():
    prompt = build_modular_relation_extraction_prompt(
        role="tool",
        candidate_nodes="[]",
        current_nodes="[]",
    )
    assert "SUBSTANTIVE domain conflicts" in prompt
    assert "bibliographic or metadata trivia" in prompt
    assert "database size growth" in prompt
    assert "DIFFERENT external websites" in prompt


def test_registrable_site_and_same_site_supplements_pruning():
    assert registrable_site("docs.materialsproject.org") == "materialsproject.org"
    assert registrable_site("next-gen.materialsproject.org") == "materialsproject.org"
    assert registrable_site("www.climatebonds.net") == "climatebonds.net"
    # Multi-part public suffixes must stay distinct organizations!
    assert registrable_site("english.ckgsb.edu.cn") == "ckgsb.edu.cn"
    assert registrable_site("www.pku.edu.cn") == "pku.edu.cn"
    assert registrable_site("gks.mof.gov.cn") == "mof.gov.cn"
    assert registrable_site("www.stats.gov.cn") == "stats.gov.cn"
    assert registrable_site("users.physics.ox.ac.uk") == "ox.ac.uk"

    policy = ModularEdgePolicy(
        strategy="modular_rerank",
        allow_same_turn_cross_source=True,
        max_edges_per_new_node=2,
        extra_contradicts_per_new_node=1,
    )
    nodes = {
        10: _make_node(10, turn_id=2, belief="Materials Project API", host="docs.materialsproject.org", confidence=0.73),
        11: _make_node(11, turn_id=2, belief="CBI Q1 2019 newsletter", host="www.climatebonds.net", confidence=0.83),
        12: _make_node(12, turn_id=2, belief="Nature paper on MP", host="www.nature.com", confidence=0.73),
        20: _make_node(20, turn_id=6, belief="Materials Project next-gen", host="next-gen.materialsproject.org", confidence=0.73),
        21: _make_node(21, turn_id=6, belief="CBI 2019 annual report", host="www.climatebonds.net", confidence=0.83),
    }
    raw = [
        # Same registrable site (subdomain -> subdomain) supplements MUST be dropped!
        {"from_id": 20, "to_id": 10, "type": "supplements", "note": "same org docs"},
        # True cross-site supplements MUST be kept!
        {"from_id": 20, "to_id": 12, "type": "supplements", "note": "independent nature paper"},
        # Same-site different-report CONTRADICTS MUST STILL be kept!
        {"from_id": 21, "to_id": 11, "type": "contradicts", "note": "annual report vs Q1 newsletter"},
    ]
    kept, stats = enforce_sparse_edge_budget(
        raw,
        new_ids={20, 21},
        candidate_ids={10, 11, 12},
        nodes_by_id=nodes,
        policy=policy,
        is_tool_turn=True,
    )
    assert stats["dropped_same_site_supplements"] == 1
    assert any(r["from_id"] == 20 and r["to_id"] == 12 for r in kept)
    assert not any(r["from_id"] == 20 and r["to_id"] == 10 for r in kept)
    assert any(r["from_id"] == 21 and r["to_id"] == 11 and r["type"] == "contradicts" for r in kept)


def test_tool_recent_bucket_excludes_same_cached_page_and_prioritizes_independent_sites():
    policy = ModularEdgePolicy(
        strategy="modular_rerank",
        tool_max_candidates=10,
        tool_max_thinking=0,
        tool_max_recent=2,
        tool_max_recalled=4,
        max_per_host=2,
        reranker_threshold=0.50,
    )
    same_page = _make_node(10, turn_id=8, belief="Land revenue chunk 1 from Lincoln", host="www.lincolninst.edu", confidence=0.80)
    same_page["source_id"] = "S6"
    same_page["source_url"] = "https://www.lincolninst.edu/paper.pdf"

    diff_site_1 = _make_node(11, turn_id=8, belief="Land revenue from World Bank", host="worldbank.org", confidence=0.83)
    diff_site_2 = _make_node(12, turn_id=9, belief="Land revenue from OECD", host="oecd.org", confidence=0.83)

    new_chunk = _make_node(20, turn_id=10, belief="Land revenue chunk 2 from Lincoln", host="www.lincolninst.edu", confidence=0.80)
    new_chunk["source_id"] = "S6"
    new_chunk["source_url"] = "https://www.lincolninst.edu/paper.pdf"

    selected, _ = build_tool_candidate_pool(
        new_facts=[new_chunk],
        active_nodes=[same_page, diff_site_1, diff_site_2, new_chunk],
        current_turn_idx=10,
        step_thinking_ids=set(),
        policy=policy,
        embedder=_StubEmbedder(),
        reranker=None,
    )
    assert 10 not in selected  # exact same cached page S6 excluded from recent bucket!
    assert 11 in selected and 12 in selected


def test_tool_candidate_pool_dynamic_caps_scale_with_parallel_new_facts():
    """Large parallel tool turns (K=15 new facts) scale preselect & candidate caps smoothly."""
    hist = [
        _make_node(
            i + 1,
            turn_id=2,
            belief=f"Land transfer revenue budget tax housing cities stat {i}",
            host=f"hist{i}.org",
            confidence=0.80,
            entities=["land revenue"],
        )
        for i in range(40)
    ]
    new_facts = [
        _make_node(
            200 + j,
            turn_id=12,
            belief=f"Land revenue budget tax cities finding {j} reached {10 + j}%",
            host=f"new{j}.edu",
            confidence=0.78,
            entities=["land revenue"],
        )
        for j in range(15)
    ]
    reranker = _StubReranker(lambda _q, _d: 0.88)

    dyn_policy = ModularEdgePolicy(
        strategy="modular_rerank",
        preselect_top_k=30,
        tool_max_candidates=20,
        tool_max_thinking=4,
        tool_max_recent=4,
        tool_max_recalled=12,
        dynamic_candidate_caps=True,
        preselect_max_cap=96,
        tool_dynamic_max_candidates=36,
    )
    sel_dyn, diag_dyn = build_tool_candidate_pool(
        new_facts=new_facts,
        active_nodes=hist + new_facts,
        current_turn_idx=12,
        step_thinking_ids=set(),
        policy=dyn_policy,
        embedder=_StubEmbedder(),
        reranker=reranker,
    )
    assert diag_dyn["effective_preselect_cap"] == 90  # min(96, max(30, 6 * 15))
    assert diag_dyn["effective_max_candidates"] == 36  # min(36, max(20, 8 + 2 * 15))
    assert len(sel_dyn) == 32  # 12 + (36 - 20) + 4 (no thinking) = 32 recalled anchors!

    static_policy = ModularEdgePolicy(
        strategy="modular_rerank",
        preselect_top_k=30,
        tool_max_candidates=20,
        tool_max_thinking=4,
        tool_max_recent=4,
        tool_max_recalled=12,
        dynamic_candidate_caps=False,
    )
    sel_static, diag_static = build_tool_candidate_pool(
        new_facts=new_facts,
        active_nodes=hist + new_facts,
        current_turn_idx=12,
        step_thinking_ids=set(),
        policy=static_policy,
        embedder=_StubEmbedder(),
        reranker=reranker,
    )
    assert diag_static["effective_preselect_cap"] == 30
    assert diag_static["effective_max_candidates"] == 20
    assert len(sel_static) == 16  # legacy static cap (12 + 4 = 16)


def test_global_priority_competition_beats_marginal_noise_and_pairs_best_query():
    """High-priority core facts beat marginal (<0.70) noise hits while strong sub-queries keep guarantee."""
    policy = ModularEdgePolicy(
        strategy="modular_rerank",
        tool_max_candidates=8,
        tool_max_thinking=0,
        tool_max_recent=0,
        tool_max_recalled=4,
        max_per_host=2,
        reranker_threshold=0.50,
        high_conf_guarantee_threshold=0.70,
        dynamic_candidate_caps=False,
    )
    # 3 strong historical land anchors + 1 strong hukou anchor + 3 marginal debt anchors
    h_land = [
        _make_node(10 + i, turn_id=2, belief=f"Land revenue 42% budget anchor {i}", host=f"land{i}.gov", confidence=0.85, entities=["land revenue"])
        for i in range(3)
    ]
    h_hukou = _make_node(20, turn_id=2, belief="Migrant hukou housing reform 2010", host="hukou.edu", confidence=0.82, entities=["hukou"])
    h_noise = [
        _make_node(30 + i, turn_id=2, belief=f"Peripheral debt note {i}", host=f"noise{i}.com", confidence=0.45, entities=["debt"])
        for i in range(3)
    ]
    # Notice noise snippets come BEFORE core_land in extraction order!
    q_noise = [
        _make_node(100 + i, turn_id=10, belief=f"Vague debt mention {i}", host=f"qnoise{i}.com", confidence=0.38, entities=["debt"])
        for i in range(3)
    ]
    # Also give q_noise[0] weak lexical overlap on "land revenue" so it tries to touch h_land[0] first!
    q_noise[0]["entities"] = ["debt", "land revenue"]
    q_core_land = _make_node(
        110,
        turn_id=10,
        belief="Land revenue reached 42.5% of local budget across 70 cities",
        task_role="conclusion",
        host="coreland.gov",
        confidence=0.88,
        entities=["land revenue", "local budget"],
    )
    q_sub_hukou = _make_node(
        111,
        turn_id=10,
        belief="Migrant hukou housing reform expanded in 2010",
        host="subhukou.edu",
        confidence=0.78,
        entities=["hukou"],
    )

    def _score(q: str, d: str) -> float:
        ql, dl = q.lower(), d.lower()
        if "42.5%" in ql and "land revenue" in dl:
            return 0.95
        if "hukou" in ql and "hukou" in dl:
            return 0.82  # >= 0.70 -> guaranteed 1 slot
        if "vague debt" in ql and "peripheral debt" in dl:
            return 0.53  # passes 0.50 threshold, but < 0.70 guarantee floor!
        return 0.05

    reranker = _StubReranker(_score)
    new_facts = q_noise + [q_core_land, q_sub_hukou]
    selected, _ = build_tool_candidate_pool(
        new_facts=new_facts,
        active_nodes=h_land + [h_hukou] + h_noise + new_facts,
        current_turn_idx=10,
        step_thinking_ids=set(),
        policy=policy,
        embedder=_StubEmbedder(),
        reranker=reranker,
    )
    # Budget is 4 recalled anchors:
    # - h_hukou (20) MUST get its 1 guaranteed sub-query slot (0.82 >= 0.70)
    # - All 3 strong h_land anchors (10, 11, 12) MUST win the remaining 3 slots over the 0.53 marginal debt hits!
    assert set(selected) == {10, 11, 12, 20}


def test_assistant_dynamic_prev_tool_cap_and_subdomain_host_diversity():
    """Assistant turn expands prev_tool cap up to 14 and folds subdomains under max_per_host."""
    policy = ModularEdgePolicy(
        strategy="modular_rerank",
        assistant_max_candidates=18,
        assistant_max_prev_tool=9,
        assistant_dynamic_max_candidates=28,
        assistant_dynamic_max_prev_tool=14,
        max_per_host=2,
        reranker_threshold=0.50,
        dynamic_candidate_caps=True,
    )
    # 3 historical anchors from different subdomains of materialsproject.org -> at most 2 may enter recalled
    sub_hosts = ["docs.materialsproject.org", "api.materialsproject.org", "next-gen.materialsproject.org"]
    hist_mp = [
        _make_node(10 + i, turn_id=2, belief=f"Land revenue panel {i}", host=sub_hosts[i], confidence=0.80, entities=["land revenue"])
        for i in range(3)
    ]
    # 13 atomic tool facts in previous tool turn (turn 9)
    prev_tool = [
        _make_node(50 + i, turn_id=9, belief=f"Budget tax debt cities finding {i}", host=f"prev{i}.org", confidence=0.76, entities=["budget"])
        for i in range(13)
    ]
    thinking = [
        _make_node(
            99,
            role="assistant",
            turn_id=10,
            belief="Synthesizing land revenue panel with budget tax debt cities findings",
            task_role="conclusion",
            extraction_method=None,
            source_component="thinking",
        )
    ]
    reranker = _StubReranker(lambda _q, _d: 0.90)
    selected, diag = build_assistant_candidate_pool(
        new_thinking=thinking,
        active_nodes=hist_mp + prev_tool + thinking,
        current_turn_idx=10,
        previous_tool_turn_idx=9,
        policy=policy,
        embedder=_StubEmbedder(),
        reranker=reranker,
    )
    assert diag["prev_tool_candidates"] == 13  # expanded from static 9 to all 13 (<= 14)!
    mp_selected = [nid for nid in (10, 11, 12) if nid in selected]
    assert len(mp_selected) == 2  # subdomains collapsed to registrable_site materialsproject.org (max_per_host=2)!
