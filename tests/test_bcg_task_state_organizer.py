"""Tests for the opt-in grounded LLM task-state organizer."""
from __future__ import annotations

import json
from typing import Any

from bcg.config.loader import defaults_dict
from bcg.config.schema import BCGSettings as GraphSettings
from bcg.construct._shared.session import StreamingTrajectorySession
from bcg.construct.unified import extract, stream
from bcg.construct.unified.task_state import build_task_state, render_task_state
from bcg.construct.unified.task_state_organizer import (
    collect_organizer_candidates,
    normalize_organizer_config,
    parse_and_validate_organized_state,
    should_organize_task_state,
)
from workflows.stateful_react_agent.bcg.compaction import _active_task_state_seeds


def _node(
    nid: int,
    task_role: str,
    belief: str,
    *,
    role: str = "assistant",
    turn_id: int = 1,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": nid,
        "node_type": "belief",
        "role": role,
        "belief": belief,
        "task_role": task_role,
        "task_ids": [],
        "entities": extra.pop("entities", ["VIX", "GVZ"]),
        "supporting_excerpts": [belief],
        "source": {"turn_id": turn_id},
        **extra,
    }


def _sample_snapshot() -> dict[str, Any]:
    nodes = [
        _node(1, "constraint", "Do not access or cite the excluded flight-to-safety article.", role="user", turn_id=1),
        _node(10, "evidence",
              "FRED, Yahoo Finance, DataHub, and WRDS might provide VIXCLS, GVZCLS, and OVXCLS historical volatility series.",
              turn_id=2),
        _node(15, "evidence",
              "VIX measures 30-day S&P 500 implied volatility; GVZ tracks GLD gold ETF volatility across CBOE markets.",
              turn_id=3),
        _node(20, "evidence",
              "Downloaded VIX (2760 rows) and GVZ (2756 rows) daily series covering 2010-03-12 to 2021-02-26.",
              turn_id=4),
        _node(22, "evidence", "Still needs to verify definitions of VIX and GVZ.", turn_id=2,
              task_scope="root", gap_quote="verify definitions of VIX and GVZ"),
        _node(24, "evidence", "Still needs to fetch OVX daily series and compute descriptive statistics.", turn_id=4,
              task_scope="root", gap_quote="fetch OVX daily series and compute descriptive statistics"),
        _node(25, "evidence", "OVX historical data and summary statistics remain to be computed.", turn_id=4,
              task_scope="root", gap_quote="OVX historical data and summary statistics remain to be computed"),
        _node(30, "tool_action", 'The assistant is using web_fetch to fetch "https://datahub.io/vix.csv".',
              turn_id=3, extraction_method="rule_tool_call", tool_call_id="c1", tool_name="web_fetch"),
        _node(31, "evidence", "HTTP 404 failed to fetch https://datahub.io/vix.csv",
              role="tool", turn_id=3, extraction_method="rule_tool_result", tool_call_id="c1", tool_name="web_fetch"),
        _node(36, "plan", "Fetch CBOE OVX history CSV next.", turn_id=6, task_scope="root",
              next_action_quote="Fetch CBOE OVX history CSV next"),
        _node(38, "plan", "Parse OVX CSV starting at line 15.", turn_id=7, task_scope="root",
              next_action_quote="Parse OVX CSV starting at line 15"),
        _node(40, "intermediate_conclusion", "Latest window synthesis.", turn_id=8),
    ]
    snap = {"nodes": nodes, "relations": []}
    snap["task_state"] = build_task_state(snap)
    return snap


def test_organizer_schema_is_opt_in_and_backwards_compatible() -> None:
    defaults = defaults_dict()
    defaults.setdefault("pipeline", {})["task_state"] = {
        "enabled": True,
        "organizer": {"enabled": True, "min_turns": 3, "interval_turns": 4, "max_output_tokens": 900},
    }
    validated = GraphSettings.model_validate(defaults)
    assert validated.pipeline.task_state.organizer.enabled is True
    assert validated.pipeline.task_state.organizer.interval_turns == 4

    opts = stream.StreamOptions()
    opts.apply_belief_graph_config(defaults["pipeline"])
    assert opts.task_state_organizer["enabled"] is True
    assert opts.to_dict()["task_state"]["organizer"]["interval_turns"] == 4

    # Disabled organizer keeps StreamOptions.to_dict()["task_state"] identical to v5.
    off_opts = stream.StreamOptions(task_state_enabled=True)
    assert off_opts.to_dict()["task_state"] == {"enabled": True}


def test_validation_strips_hallucinated_ids_and_enforces_grounding() -> None:
    snap = _sample_snapshot()
    # Add a substantive factual conflict [R7] and a fake task-vs-evidence conflict [R8]
    snap["nodes"].append(_node(42, "task", "Confirm OVX source list", turn_id=5))
    snap["relations"] = [
        {"id": 7, "from_id": 20, "to_id": 15, "type": "contradicts", "note": "Date range mismatch"},
        {"id": 8, "from_id": 20, "to_id": 42, "type": "contradicts", "note": "Fake task conflict"},
    ]
    snap["task_state"] = build_task_state(snap)
    candidates = collect_organizer_candidates(snap)
    # Only substantive evidence/conclusion conflict [R7] enters candidate conflicts; fake task conflict [R8] is ignored.
    assert [c["id"] for c in candidates["conflicts"]] == [7]

    raw = json.dumps({
        "deliverables": [
            {"item": "Definitions of VIX, GVZ, OVX", "status": "covered",
             "evidence_ids": [10, 15, 20, 40, 15, 99999]},
            # Claiming "covered" without valid evidence must downgrade to "missing".
            {"item": "Descriptive statistics & correlation matrix", "status": "covered", "evidence_ids": [88888],
             "missing_detail": "Need OVX data and stats"},
        ],
        "focus": "DataHub failed [B30] [B99999]; inspect CBOE CSV directly for OVX.",
        "resolved_conflict_ids": [7, 999],
    })
    validated = parse_and_validate_organized_state(
        raw, candidates, assistant_turns=4, trigger_reason="initial"
    )
    assert validated is not None
    assert validated["deliverables"][0]["status"] == "strong"
    assert validated["deliverables"][0]["evidence_ids"] == [10, 15, 20, 40]
    assert validated["deliverables"][1]["status"] == "missing"
    assert "[B99999]" not in validated["focus"] and "[B30]" in validated["focus"]
    assert validated["resolved_conflict_ids"] == [7]
    assert "ready_to_write" not in validated
    assert "keep_finding_ids" not in validated


def test_render_task_state_organized_layout_freshness_conflicts_and_cleanup() -> None:
    snap = _sample_snapshot()
    # Assign realistic confidence & source authority plus a downstream depends_on node tainted by conflict [R9]
    for n in snap["nodes"]:
        if n["id"] == 15:
            n.update(confidence=0.827, source_category="primary_official", source_host="cboe.com", role="tool")
        elif n["id"] == 20:
            n.update(confidence=0.545, source_category="general_web", source_host="blog.example", role="tool")
        elif n["id"] == 40:
            n.update(confidence=0.481, source_category="assistant")
    # Add cached sources: one valid (120 lines, unread preview with noisy query string) + one 5-line stub
    snap["nodes"].extend([
        {
            "id": 41, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch",
            "extraction_method": "compact_llm_body_result", "source": {"turn_id": 4},
            "confidence": 0.827, "source_category": "primary_official", "source_host": "cdn.cboe.com",
            "source_cache": {
                "source_id": "S1", "url": "https://cdn.cboe.com/data/OVX_History.csv?token=abc&foo=bar",
                "python_path": "/sources/S1.txt", "total_lines": 120, "preview_truncated": True,
            },
            "belief": "CBOE OVX daily history starts 2007 [S1].",
        },
        {
            "id": 42, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch",
            "extraction_method": "compact_llm_body_result", "source": {"turn_id": 4},
            "source_cache": {
                "source_id": "S2", "url": "https://example.org/challenge?redirect=1",
                "python_path": "/sources/S2.txt", "total_lines": 5, "preview_truncated": False,
            },
            "belief": "Stub redirect page.",
        },
        # Self-referential meta-chatter must be filtered from findings
        _node(43, "conclusion", "Information in the earlier graph may be sufficient, making direct IDs unnecessary.", turn_id=4),
    ])
    snap["relations"] = [
        {"id": 9, "from_id": 20, "to_id": 15, "type": "contradicts", "note": "Window count 2760 vs 2756"},
        {"id": 10, "from_id": 40, "to_id": 20, "type": "depends_on", "note": "Derived from B20 row counts"},
    ]
    snap["task_state"] = build_task_state(snap)

    candidates = collect_organizer_candidates(snap)
    assert all(f["id"] != 43 for f in candidates["candidate_findings"])
    assert [s["source_id"] for s in candidates["cached_sources"]] == ["S1"]  # 5-line stub S2 filtered out
    f_by_id = {f["id"]: f for f in candidates["candidate_findings"]}
    assert f_by_id[40]["tainted_by_conflicts"] == [9]  # Multi-hop conflict taint along depends_on!
    assert candidates["conflicts"][0]["tainted_downstream_ids"] == [40]

    from bcg.construct.unified.task_state_organizer import build_organizer_prompt

    prompt = build_organizer_prompt("Compare VIX, GVZ, OVX.", candidates, None, assistant_turns=4)
    assert "## UNRESOLVED CONFLICTS" in prompt and "[R9]" in prompt and "taints downstream: [B40]" in prompt
    assert "TAINTED_BY:[R9]" in prompt
    assert "high 0.83, primary_official" in prompt
    assert "standard textbook definitions" in prompt
    assert "## CACHED SOURCES" in prompt and "S1 (120 lines, preview only — unread)" in prompt
    assert "token=abc" not in prompt
    assert "## ACTIVE SUBTASKS" not in prompt
    assert "## CANDIDATE OPEN GAPS" not in prompt
    assert "ready_to_write" not in prompt

    prompt_mem = build_organizer_prompt(
        "Compare VIX, GVZ, OVX.", candidates, None, assistant_turns=4, memory_control=True
    )
    assert "avoid 1-2 step dribbles" in prompt_mem

    organized = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "VIX & GVZ definitions and daily series", "status": "strong",
                 "evidence_ids": [10, 15, 20, 40, 41]},
                {"item": "OVX series & correlation statistics", "status": "partial", "evidence_ids": [41],
                 "missing_detail": "Inspect S1 and compute summary stats"},
            ],
            "verify_finding_ids": [40, 41, 99999],  # 41 is untainted high-confidence -> guardrail drops it!
            "backbone_finding_ids": [15, 41, 40],  # 40 already in verify_finding_ids -> deduplicated
            "next_explore": "Inspect S1 (/sources/S1.txt) for OVX series and reconcile [B20] vs [B15].",
            "synthesis_angle": "Contrast equity (VIX) vs commodity (GVZ, OVX) implied-volatility spikes during stress regimes.",
            "resolved_conflict_ids": [],
        }),
        candidates,
        assistant_turns=4,
        trigger_reason="initial",
    )
    assert organized is not None
    assert organized["verify_finding_ids"] == [40]
    assert organized["backbone_finding_ids"] == [15, 41]
    snap["task_state"]["organized"] = organized

    # Lag == 0 (just assessed): up to date
    all_vis = {10, 15, 20, 40, 41, 42}
    org_fresh, *_ = render_task_state(snap, None, already_visible_node_ids=all_vis, current_step=4)
    assert "up to date through your latest turn" in org_fresh
    assert "synthesize clear causal mechanisms" in org_fresh
    assert "### Deliverables & evidence strength" in org_fresh
    assert "### Verification & conflict radar" in org_fresh and "[R9]" in org_fresh and "taints [B40]" in org_fresh
    assert "Verify [B40] (low 0.48, tainted by [R9])" in org_fresh
    assert "### High-confidence reasoning backbone" in org_fresh and "- [B15] (high)" in org_fresh
    assert "### Cached sources" in org_fresh and "S1 (/sources/S1.txt, 120 lines, preview only — unread)" in org_fresh
    assert "https://cdn.cboe.com/data/OVX_History.csv" in org_fresh  # Full official URL preserved in registry
    assert "S2 (" not in org_fresh  # 5-line uninspected stub excluded
    assert "token=abc" not in org_fresh  # Sensitive auth token query stripped
    assert "`next_explore`" in prompt and "`synthesis_angle`" in prompt
    assert "- Next explore: Inspect S1 (/sources/S1.txt)" in org_fresh
    assert "- Synthesis angle: Contrast equity (VIX) vs commodity (GVZ, OVX)" in org_fresh
    assert "Continue targeted searching and reading" in org_fresh
    assert "### Recent blocked / failed attempts" in org_fresh and "[B30]" in org_fresh
    assert "Subtasks:" not in org_fresh and "Open gaps" not in org_fresh and "Latest plan" not in org_fresh
    assert "Readiness:" not in org_fresh
    # Deliverable citations capped to at most 4 most recent IDs in rendering (no 30-ID waterfalls)
    assert "B15, B20, B40, B41" in org_fresh and "B10, B15" not in org_fresh

    # Lag == 2 (two turns later before next organizer call): relative turn lag shown cleanly
    org_lag, *_ = render_task_state(snap, None, already_visible_node_ids=all_vis, current_step=6)
    assert "assessed 2 turns ago — reconcile with your last 2 turns above" in org_lag

    # Once Organizer resolves conflict [R9], it disappears from <task_state> and prompt carries previous focus/missing_detail
    prompt2 = build_organizer_prompt("Compare VIX, GVZ, OVX.", candidates, organized, assistant_turns=6)
    assert "## PREVIOUS ORGANIZED STATE" in prompt2
    assert "Inspect S1 and compute summary stats" in prompt2
    assert "Inspect S1 (/sources/S1.txt)" in prompt2
    assert "Contrast equity (VIX) vs commodity (GVZ, OVX)" in prompt2

    organized2 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": organized["deliverables"],
            "verify_finding_ids": [],
            "backbone_finding_ids": [15, 41],
            "focus": "Compute full-sample correlation matrix.",
            "resolved_conflict_ids": [9],
        }),
        candidates,
        assistant_turns=6,
        trigger_reason="interval",
        previous_organized=organized,
    )
    assert organized2 is not None and organized2["resolved_conflict_ids"] == [9]
    snap["task_state"]["organized"] = organized2
    org_resolved, *_ = render_task_state(snap, None, already_visible_node_ids=all_vis, current_step=6)
    assert "### Verification & conflict radar" not in org_resolved


def test_trigger_cadence_and_session_batch_accounting(tmp_path: Any, monkeypatch: Any) -> None:
    cfg = normalize_organizer_config({"enabled": True, "min_turns": 2, "interval_turns": 2})
    cands = {"max_node_id": 12, "candidate_findings": [{"id": 5}], "conflicts": [], "cached_sources": [], "raw_attempt_ids": []}
    assert should_organize_task_state(
        cfg, assistant_turns=1, last_organized_assistant_turn=0, candidates=cands, last_organized_node_id=-1
    ) == (False, "before_min_turns")
    assert should_organize_task_state(
        cfg, assistant_turns=2, last_organized_assistant_turn=0, candidates=cands, last_organized_node_id=-1
    ) == (True, "initial")
    assert should_organize_task_state(
        cfg, assistant_turns=3, last_organized_assistant_turn=2,
        candidates={**cands, "max_node_id": 15}, last_organized_node_id=12
    ) == (False, "cooldown")
    # Cooldown is strictly respected so multi-step fetch/code plans are not disrupted mid-flight.
    assert should_organize_task_state(
        cfg, assistant_turns=3, last_organized_assistant_turn=2,
        candidates={**cands, "max_node_id": 16, "raw_attempt_ids": [14, 15]}, last_organized_node_id=12
    ) == (False, "cooldown")
    assert should_organize_task_state(
        cfg, assistant_turns=4, last_organized_assistant_turn=2,
        candidates={**cands, "max_node_id": 16, "raw_attempt_ids": [14, 15]}, last_organized_node_id=12
    ) == (True, "interval")

    # End-to-end session push_many check: organizer runs at step boundary (not mid-batch or on finalize)
    # and records its usage under t*.task_state_organizer.
    organizer_prompts: list[str] = []

    turn_texts = [
        "Compare Metric A and Metric B.",
        "Metric A is 42% across 120 samples.",
        "Metric B is 19% across 120 samples.",
        "Final report.",
    ]
    extract_idx = 0

    def fake_call_model(client: Any, model: str, prompt: str, **kwargs: Any) -> str:
        nonlocal extract_idx
        label = kwargs.get("usage_label") or ""
        extract.llm.USAGE.record(
            model=model,
            prompt_tokens=200,
            completion_tokens=50,
            total_tokens=250,
            label=label or None,
        )
        if "task_state_organizer" in label:
            organizer_prompts.append(prompt)
            return json.dumps({
                "deliverables": [{"item": "Compare A and B", "status": "covered", "evidence_ids": [1, 2]}],
                "focus": "Cross-check sample definitions for Metric A and Metric B.",
                "resolved_conflict_ids": [],
            })
        text = turn_texts[min(extract_idx, len(turn_texts) - 1)]
        extract_idx += 1
        return json.dumps({
            "beliefs": [{
                "belief": text,
                "stance": "confirmed",
                "entities": ["Metric A", "Metric B"],
                "supporting_sentence_indices": [0],
                "task_role": "intermediate_conclusion",
            }]
        })

    monkeypatch.setattr(extract.llm, "call_model", fake_call_model)
    monkeypatch.setattr(stream, "extract_layered_relations", lambda *a, **kw: {"relations": []})
    monkeypatch.setattr(stream, "extract_relations", lambda *a, **kw: {"relations": []})

    opts = stream.StreamOptions(
        task_state_enabled=True,
        task_state_organizer={"enabled": True, "min_turns": 2, "interval_turns": 2},
        incremental_merge=False,
        tool_result_semantic_extraction=False,
    )
    sess = StreamingTrajectorySession(
        "org_test",
        client=None,
        model="fixture-model",
        output_root=tmp_path,
        options=opts,
        embedder=None,
        builder_cls=stream.StreamingBeliefBuilder,
        options_cls=stream.StreamOptions,
    )
    sess.push_many([
        {"problem_id": "org_test", "role": "user", "content": turn_texts[0]},
        {"problem_id": "org_test", "role": "assistant", "content": turn_texts[1]},
    ])
    assert len(organizer_prompts) == 0, "below min_turns=2"

    snap2 = sess.push_many([
        {"problem_id": "org_test", "role": "assistant", "content": turn_texts[2]},
    ])
    assert len(organizer_prompts) == 1, "triggered once at assistant turn 2"
    assert snap2["task_state"]["organized"]["focus"] == "Cross-check sample definitions for Metric A and Metric B."
    by_label = snap2["token_usage"]["by_label"]
    assert any("task_state_organizer" in k for k in by_label)

    # Finalizing must NOT trigger an extra wasted organizer call.
    sess.push({"problem_id": "org_test", "role": "assistant", "content": turn_texts[3], "is_trajectory_end": True})
    assert len(organizer_prompts) == 1


def test_tool_evidence_parity_and_honest_stagnation_accounting() -> None:
    snap = _sample_snapshot()
    # Add a distilled tool evidence node and a concrete CSV/source-index lead node.
    snap["nodes"].extend([
        _node(
            21,
            "evidence",
            "Cached S15.txt provides GitHub vix-daily.csv and https://fred.stlouisfed.org/graph/fredgraph.csv?id=OVXCLS.",
            turn_id=4,
        ),
        _node(
            42,
            "evidence",
            "StVG §18 creates a rebuttable presumption of driver fault in Germany [S4 https://gesetze-im-internet.de/stvg].",
            role="tool",
            turn_id=7,
            extraction_method="compact_llm_body_result",
        ),
    ])
    snap["task_state"] = build_task_state(snap)
    candidates = collect_organizer_candidates(snap)
    assert any(f["id"] == 42 and f["source_role"] == "tool" for f in candidates["candidate_findings"])
    assert 42 in candidates["all_evidence_ids"]
    candidates["total_tool_calls"] = 28
    candidates["tool_counts"] = {"web_search": 22, "web_fetch": 6}

    # 1) Tool evidence B42 can cover deliverables cleanly.
    org1 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Definitions", "status": "covered", "evidence_ids": [15, 42]},
                {"item": "13-index daily series", "status": "missing", "evidence_ids": [],
                 "missing_detail": "Unavailable raw series"},
            ],
            "focus": "Try direct CSV download for remaining daily series.",
            "resolved_conflict_ids": [],
        }),
        candidates,
        assistant_turns=12,
        trigger_reason="interval",
    )
    assert org1 is not None
    assert 42 in org1["deliverables"][0]["evidence_ids"]
    assert org1["stagnant_cycles"] == 0

    # 2) Stagnation accounting tracks cycles honestly WITHOUT forcibly mutating "missing" into "blocked".
    org2 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Definitions", "status": "covered", "evidence_ids": [15, 42]},
                {"item": "13-index daily series", "status": "missing", "evidence_ids": [],
                 "missing_detail": "No full daily series"},
            ],
            "focus": "Check alternative public repositories.",
            "resolved_conflict_ids": [],
        }),
        candidates,
        assistant_turns=16,
        trigger_reason="interval",
        previous_organized=org1,
    )
    assert org2 is not None and org2["stagnant_cycles"] == 1

    org3 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Definitions", "status": "covered", "evidence_ids": [15, 42]},
                {"item": "13-index daily series", "status": "missing", "evidence_ids": [],
                 "missing_detail": "No full daily series"},
            ],
            "focus": "Document series availability gap.",
            "resolved_conflict_ids": [],
        }),
        candidates,
        assistant_turns=20,
        trigger_reason="interval",
        previous_organized=org2,
    )
    assert org3 is not None
    assert org3["stagnant_cycles"] == 2
    assert org3["deliverables"][1]["status"] == "missing"

    snap["task_state"]["organized"] = org3
    # When already_visible_node_ids is empty (e.g. omitted early history), key omitted findings resurface.
    rendered, ids, _, _ = render_task_state(snap, None)
    assert 42 in ids and "StVG §18" in rendered
    assert "[missing] 13-index daily series" in rendered


def test_event_driven_organizer_wakeup_and_memory_action_guardrails() -> None:
    snap = _sample_snapshot()
    # Build 6 completed steps (turn pairs: 1/2, 3/4, 5/6, 7/8, 9/10, 11/12) with distinct profiles:
    # Step 1: foundational source S1 reused at Step 5 (HOT)
    # Step 2: dead-end blocked fetch
    # Step 3: cold evidence (reused nowhere)
    # Step 4: dead-end blocked fetch + unresolved contradiction
    # Step 5: reuses S1 from Step 1 + conclusion
    # Step 6: latest step (topic shift to unrelated entity)
    snap["nodes"] = [
        {"id": 0, "role": "user", "task_role": "other", "belief": "Analyze X and Y.", "source": {"turn_id": 0}},
        _node(1, "task", "Analyze domain X", turn_id=1),
        {
            "id": 2, "role": "tool", "task_role": "evidence",
            "belief": "Foundational dataset X=42% [S1 https://example.org/x].",
            "extraction_method": "compact_llm_body_result",
            "source_cache": {"source_id": "S1", "url": "https://example.org/x"},
            "entities": ["DomainX"], "task_ids": [1], "source": {"turn_id": 2},
        },
        {
            "id": 3, "role": "assistant", "task_role": "other", "extraction_method": "rule_tool_call",
            "tool_name": "web_fetch", "belief": "web_fetch https://blocked.example/1",
            "source": {"turn_id": 3},
        },
        {
            "id": 4, "role": "tool", "task_role": "evidence",
            "belief": "[BLOCKED] HTTP 403 unavailable for this task",
            "extraction_method": "rule_tool_result", "source": {"turn_id": 4},
        },
        _node(5, "other", "Checking side note Z", turn_id=5),
        {
            "id": 6, "role": "tool", "task_role": "evidence",
            "belief": "Side note Z=10% [S2 https://example.org/z].",
            "extraction_method": "compact_llm_body_result",
            "entities": ["SideZ"], "source": {"turn_id": 6},
        },
        {
            "id": 7, "role": "assistant", "task_role": "other", "extraction_method": "rule_tool_call",
            "tool_name": "web_fetch", "belief": "web_fetch https://blocked.example/2",
            "source": {"turn_id": 7},
        },
        {
            "id": 8, "role": "tool", "task_role": "evidence",
            "belief": "Conflicting value X=99% [S3 https://example.org/c].",
            "extraction_method": "compact_llm_body_result",
            "entities": ["DomainX"], "source": {"turn_id": 8},
        },
        {
            "id": 9, "role": "assistant", "task_role": "conclusion",
            "belief": "Synthesized DomainX trend from S1 confirming 42% baseline.",
            "entities": ["DomainX"], "task_ids": [1], "source": {"turn_id": 9},
        },
        {
            "id": 10, "role": "tool", "task_role": "evidence",
            "belief": "Read S1 table confirming 42% [S1 https://example.org/x].",
            "extraction_method": "compact_llm_body_result",
            "source_cache": {"source_id": "S1", "url": "https://example.org/x"},
            "entities": ["DomainX"], "source": {"turn_id": 10},
        },
        {
            "id": 11, "role": "assistant", "task_role": "task",
            "belief": "Now investigate completely separate DomainY legislation.",
            "entities": ["DomainY"], "source": {"turn_id": 11},
        },
    ]
    snap["relations"] = [
        {"id": 1, "from_id": 10, "to_id": 2, "type": "supplements", "note": "[same_source:S1] Additional evidence."},
        {"id": 2, "from_id": 8, "to_id": 2, "type": "contradicts", "note": "42% vs 99%"},
    ]
    trajectory = [
        {"role": "user", "content": "Analyze X and Y."},
        {"role": "assistant", "content": "Step 1 " * 100}, {"role": "tool", "content": "X data " * 600},
        {"role": "assistant", "content": "Step 2 " * 100}, {"role": "tool", "content": "Blocked " * 400},
        {"role": "assistant", "content": "Step 3 " * 100}, {"role": "tool", "content": "Z data " * 800},
        {"role": "assistant", "content": "Step 4 " * 100}, {"role": "tool", "content": "Conflict " * 500},
        {"role": "assistant", "content": "Step 5 " * 100}, {"role": "tool", "content": "S1 detail " * 500},
        {"role": "assistant", "content": "Step 6 " * 100},
    ]
    snap["task_state"] = build_task_state(snap)
    candidates = collect_organizer_candidates(snap, trajectory=trajectory)
    profiles = {p["step"]: p for p in candidates["step_profiles"]}
    assert profiles[1]["last_reused_step"] == 5
    assert profiles[2]["is_dead_end"] is True
    assert profiles[4]["has_unresolved_contradiction"] is True
    assert profiles[5]["has_conclusion"] is True

    cfg = normalize_organizer_config({
        "enabled": True,
        "min_turns": 3,
        "trigger_mode": "event",
        "memory_control": True,
        "context_limit_tokens": 53248,
    })
    # Initial event fires when never organized yet
    ok0, r0 = should_organize_task_state(
        cfg, assistant_turns=6, last_organized_assistant_turn=0,
        candidates=candidates, last_organized_node_id=-1,
    )
    assert ok0 is True and r0 == "initial_event"

    # Phase boundary from Graph LLM wakes organizer after >= 2 steps since last organize
    ok_no, r_no = should_organize_task_state(
        cfg, assistant_turns=6, last_organized_assistant_turn=4,
        candidates=candidates, last_organized_node_id=8, phase_boundary_steps={3, 4},
    )
    assert ok_no is False and r_no == "no_bcg_event"
    ok_pb, r_pb = should_organize_task_state(
        cfg, assistant_turns=6, last_organized_assistant_turn=4,
        candidates=candidates, last_organized_node_id=8, phase_boundary_steps={6},
    )
    assert ok_pb is True and r_pb == "phase_boundary_event"

    # Prompt includes Working Memory Catalog and instruction 7
    from bcg.construct.unified.task_state_organizer import build_organizer_prompt

    prompt = build_organizer_prompt(
        "Analyze X and Y.", candidates, None, assistant_turns=6, memory_control=True, context_limit_tokens=53248,
    )
    assert "## UNCOMPACTED RAW STEPS" in prompt
    assert "estimated headroom:" in prompt
    assert "downstream_raw ~" in prompt
    assert "DEAD-END" in prompt and "CONFLICT(keep raw)" in prompt and "HOT(reused@Step 5)" in prompt
    assert "`memory_action`" in prompt

    # Guardrail 1: strips latest step (6) & conflict step (4); keeps valid targeted steps [2, 3]
    org = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Domain X", "status": "covered", "evidence_ids": [2, 9]},
                {"item": "Domain Y", "status": "missing", "evidence_ids": []},
            ],
            "drop_finding_ids": [],
            "keep_gap_ids": [],
            "retired_gap_ids": [],
            "ready_to_write": False,
            "readiness_reason": "Need Domain Y",
            "memory_action": {
                "decision": "compact",
                "compact_step_ids": [2, 3, 4, 6],
                "reason": "Fold dead-end Step 2 and cold Step 3",
            },
        }),
        candidates,
        assistant_turns=6,
        trigger_reason="topic_shift_event",
        memory_control=True,
        context_limit_tokens=53248,
    )
    assert org is not None
    ma = org["memory_action"]
    assert ma["decision"] == "compact"
    assert ma["newly_compacted_step_ids"] == [2, 3]
    assert ma["compacted_step_ids"] == [2, 3]

    # Resolving conflict [R2] immediately unlocks Step 4 for compaction in the same or later cycle!
    org_resolved_conflict = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Domain X", "status": "covered", "evidence_ids": [2, 9]},
                {"item": "Domain Y", "status": "missing", "evidence_ids": []},
            ],
            "focus": "Investigate Domain Y next.",
            "resolved_conflict_ids": [2],
            "memory_action": {
                "decision": "compact",
                "compact_step_ids": [4],
                "reason": "Conflict R2 settled by S1 table; Step 4 can now be folded",
            },
        }),
        candidates,
        assistant_turns=6,
        trigger_reason="phase_boundary_event",
        memory_control=True,
        context_limit_tokens=53248,
    )
    assert org_resolved_conflict is not None
    assert org_resolved_conflict["resolved_conflict_ids"] == [2]
    assert org_resolved_conflict["memory_action"]["decision"] == "compact"
    assert org_resolved_conflict["memory_action"]["newly_compacted_step_ids"] == [4]

    # Guardrail 2: respects autonomous model decision without hardcoded ratio overrides;
    # only converts to hold when zero eligible steps survive filtering (e.g., latest/conflict only).
    org_empty = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Domain X", "status": "covered", "evidence_ids": [2, 9]},
                {"item": "Domain Y", "status": "missing", "evidence_ids": []},
            ],
            "drop_finding_ids": [],
            "keep_gap_ids": [],
            "retired_gap_ids": [],
            "ready_to_write": False,
            "memory_action": {
                "decision": "compact",
                "compact_step_ids": [4, 6],
                "reason": "Attempted conflict and latest steps only",
            },
        }),
        candidates,
        assistant_turns=6,
        trigger_reason="dead_end_event",
        memory_control=True,
        context_limit_tokens=53248,
    )
    assert org_empty is not None
    assert org_empty["memory_action"]["decision"] == "hold"
    assert org_empty["memory_action"]["guardrail"] == "no_eligible_steps"
    assert org_empty["memory_action"]["compacted_step_ids"] == []

    # Client telemetry synchronization: real headroom_steps and client-compacted steps flow into
    # prompt, pressure wakeup, and monotonic compacted_step_ids without server/client drift.
    ctx_state = {
        "current_tokens": 41_200,
        "input_limit_tokens": 53_248,
        "remaining_tokens": 12_048,
        "recent_step_tokens": 4_800,
        "headroom_steps": 2.5,
        "compacted_step_ids": [2],
        "steps_since_last_compaction": 3,
        "calibrated": True,
    }
    ok_p, r_p = should_organize_task_state(
        cfg, assistant_turns=6, last_organized_assistant_turn=4,
        candidates=candidates, last_organized_node_id=8, context_state=ctx_state,
    )
    assert ok_p is True and r_p == "pressure_event"

    prompt_tel = build_organizer_prompt(
        "Analyze X and Y.", candidates, None, assistant_turns=6,
        memory_control=True, context_limit_tokens=53248, context_state=ctx_state,
    )
    assert "~41.2K / 53.2K tok" in prompt_tel
    assert "estimated headroom: ~2.5 steps before window limit" in prompt_tel
    assert "Already compacted steps: [2] (3 steps since last compaction)" in prompt_tel
    assert "- Step 2 (" not in prompt_tel  # already compacted on client -> excluded from raw catalog

    org_sync = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [{"item": "Domain X", "status": "covered", "evidence_ids": [2, 9]}],
            "drop_finding_ids": [],
            "keep_gap_ids": [],
            "retired_gap_ids": [],
            "ready_to_write": False,
            "readiness_reason": "Continue",
            "memory_action": {
                "decision": "hold",
                "compact_step_ids": [],
                "reason": "Keep active tail intact for now",
            },
        }),
        candidates,
        assistant_turns=6,
        trigger_reason="pressure_event",
        memory_control=True,
        context_limit_tokens=53248,
        context_state=ctx_state,
    )
    assert org_sync is not None
    assert org_sync["memory_action"]["decision"] == "hold"
    assert org_sync["memory_action"]["compacted_step_ids"] == [2]

    # Guardrail 3: unknown/legacy decisions like synthesis_flush are treated cleanly as hold (strictly two-state)
    org_legacy = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Domain X", "status": "covered", "evidence_ids": [2, 9]},
            ],
            "drop_finding_ids": [],
            "keep_gap_ids": [],
            "retired_gap_ids": [],
            "ready_to_write": True,
            "readiness_reason": "Ready to write",
            "memory_action": {
                "decision": "synthesis_flush",
                "compact_step_ids": [1, 2, 3, 5],
                "reason": "Legacy flush value",
            },
        }),
        candidates,
        assistant_turns=6,
        trigger_reason="conclusion_event",
        memory_control=True,
        context_limit_tokens=53248,
    )
    assert org_legacy is not None
    assert org_legacy["memory_action"]["decision"] == "hold"
    assert org_legacy["memory_action"]["compacted_step_ids"] == []


def test_graph_llm_phase_boundary_prompt_and_minimal_wakeup_contract() -> None:
    from bcg.construct.unified.prompts import build_node_extraction_prompt

    asst_prompt = build_node_extraction_prompt(
        "assistant",
        mode="sentences",
        sentences_block="[0] Finished verifying domain X and shifting to domain Y.",
        task_state_enabled=True,
    )
    assert asst_prompt is not None and '"phase_boundary": false' in asst_prompt
    user_prompt = build_node_extraction_prompt(
        "user",
        mode="sentences",
        sentences_block="[0] Analyze X and Y.",
        task_state_enabled=True,
    )
    assert user_prompt is not None and "phase_boundary" not in user_prompt

    cfg = normalize_organizer_config({
        "enabled": True,
        "min_turns": 3,
        "trigger_mode": "event",
        "memory_control": True,
        "context_limit_tokens": 53248,
    })
    cands = {
        "max_node_id": 20,
        "candidate_findings": [{"id": 10, "turn": 4, "role": "evidence", "text": "x"}],
        "candidate_gaps": [],
        "step_profiles": [
            {"step": 3, "est_tokens": 1000, "entities": ["alpha"], "task_ids": [], "created_sources": [], "reused_sources": []},
            {"step": 4, "est_tokens": 1000, "entities": ["beta"], "task_ids": [], "created_sources": [], "reused_sources": []},
            {"step": 5, "est_tokens": 1000, "entities": ["gamma"], "task_ids": [], "created_sources": [], "reused_sources": []},
        ],
    }
    # Without phase_boundary, pressure, or heartbeat, no noisy heuristic triggers fire.
    assert should_organize_task_state(
        cfg, assistant_turns=5, last_organized_assistant_turn=3, last_organized_node_id=10,
        candidates=cands, phase_boundary_steps=set(),
    ) == (False, "no_bcg_event")
    # Model-emitted phase_boundary wakes organizer cleanly.
    assert should_organize_task_state(
        cfg, assistant_turns=5, last_organized_assistant_turn=3, last_organized_node_id=10,
        candidates=cands, phase_boundary_steps={5},
    ) == (True, "phase_boundary_event")
    # Cooldown prevents back-to-back wakeups even if phase_boundary is set on consecutive steps.
    assert should_organize_task_state(
        cfg, assistant_turns=4, last_organized_assistant_turn=3, last_organized_node_id=10,
        candidates=cands, phase_boundary_steps={4},
    ) == (False, "event_cooldown")
    # Heartbeat fallback still wakes after 6 steps.
    assert should_organize_task_state(
        cfg, assistant_turns=9, last_organized_assistant_turn=3, last_organized_node_id=10,
        candidates=cands, phase_boundary_steps=set(),
    ) == (True, "heartbeat_event")


def test_stream_deterministic_source_reuse_edges_and_task_id_inheritance(tmp_path, monkeypatch) -> None:
    from bcg.construct._shared.session import StreamingTrajectorySession
    from bcg.construct.unified import extract, stream

    call_n = 0

    def fake_call_model(client, model, prompt, **kwargs):
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            return json.dumps({
                "beliefs": [{
                    "belief": "Compare Chinese and EU green bond regulatory frameworks and certification rules.",
                    "stance": "confirmed",
                    "entities": ["GreenBond"],
                    "supporting_sentence_indices": [0],
                }]
            })
        if call_n == 2:
            return json.dumps({
                "beliefs": [{
                    "belief": "Verify Chinese green bond regulatory supervision across PBoC and CSRC.",
                    "stance": "confirmed",
                    "entities": ["GreenBond", "PBoC"],
                    "supporting_sentence_indices": [0],
                    "task_role": "task",
                    "task_scope": "root",
                    "root_refinement": {
                        "kind": "narrower_scope",
                        "parent_quote": "Chinese and EU green bond regulatory frameworks",
                        "child_quote": "Chinese green bond regulatory supervision across PBoC and CSRC",
                    },
                }]
            })
        return json.dumps({"beliefs": [], "phase_boundary": True})

    monkeypatch.setattr(extract.llm, "call_model", fake_call_model)
    monkeypatch.setattr(stream, "extract_layered_relations", lambda *a, **kw: {"relations": []})
    monkeypatch.setattr(stream, "extract_relations", lambda *a, **kw: {"relations": []})

    opts = stream.StreamOptions(
        task_state_enabled=True,
        incremental_merge=False,
        tool_result_semantic_extraction=False,
    )
    sess = StreamingTrajectorySession(
        "reuse_test",
        client=None,
        model="fixture-model",
        output_root=tmp_path,
        options=opts,
        embedder=None,
        builder_cls=stream.StreamingBeliefBuilder,
        options_cls=stream.StreamOptions,
    )
    tc1 = json.dumps({"id": "c1", "name": "web_fetch", "arguments": {"url": "https://example.org/gb"}})
    tr1 = json.dumps({
        "tool_call_id": "c1",
        "name": "web_fetch",
        "content": (
            "Source: https://example.org/gb\n"
            "Source ID: S1\nTitle: Green Bond Guide\n100 lines, 5000 characters; cached source.\n"
            "Read-only Python file: /sources/S1.txt\n\nPBoC oversees green financial bonds."
        ),
    })
    tc2 = json.dumps({"id": "c2", "name": "read_source", "arguments": {"source_id": "S1", "start_line": 1, "end_line": 50}})
    tr2 = json.dumps({
        "tool_call_id": "c2",
        "name": "read_source",
        "content": (
            "Source: https://example.org/gb\n"
            "Source ID: S1\nTitle: Green Bond Guide\n100 lines, 5000 characters; cached source.\n"
            "Read-only Python file: /sources/S1.txt\n\nCSRC oversees corporate green bonds."
        ),
    })
    snap = sess.push_many([
        {"problem_id": "reuse_test", "role": "user", "content": "Compare Chinese and EU green bond regulatory frameworks and certification rules."},
        {"problem_id": "reuse_test", "role": "assistant", "content": f"<thinking>\nI will first verify Chinese green bond regulatory supervision across PBoC and CSRC before checking EU rules.\n</thinking>\n\n<tool_call>\n{tc1}\n</tool_call>"},
        {"problem_id": "reuse_test", "role": "tool", "content": f"<tool_result>\n{tr1}\n</tool_result>"},
        {"problem_id": "reuse_test", "role": "assistant", "content": f"<thinking>\nReading S1 in depth to extract CSRC rules for corporate green bonds.\n</thinking>\n\n<tool_call>\n{tc2}\n</tool_call>"},
        {"problem_id": "reuse_test", "role": "tool", "content": f"<tool_result>\n{tr2}\n</tool_result>", "context_state": {
            "current_tokens": 18500, "input_limit_tokens": 53248, "remaining_tokens": 34748,
            "recent_step_tokens": 3200, "headroom_steps": 10.9, "compacted_step_ids": [], "steps_since_last_compaction": 2,
        }},
    ])
    # 1) Tool result from Step 1 inherited task_ids from Step 1's assistant task node
    step1_tool = [n for n in snap["nodes"] if n.get("role") == "tool" and (n.get("source") or {}).get("turn_id") == 2]
    assert step1_tool and step1_tool[0].get("task_ids") and step1_tool[0].get("task_ids_inherited") is True
    # 2) Deterministic [reuses_source:S1] depends_on (zero-weight) and [same_source:S1] supplements edges exist
    rels = snap["relations"]
    reuse_edges = [r for r in rels if str(r.get("note") or "").startswith("[reuses_source:S1]")]
    same_edges = [r for r in rels if str(r.get("note") or "").startswith("[same_source:S1]")]
    assert reuse_edges and reuse_edges[0]["type"] == "depends_on" and reuse_edges[0]["weight"] == 0.0
    assert same_edges and same_edges[0]["type"] == "supplements" and same_edges[0]["weight"] is None
    # 3) Client working-memory telemetry flowed into builder state cleanly
    assert sess._builder is not None
    assert sess._builder._client_context_state["headroom_steps"] == 10.9
    assert sess._builder._client_context_state["current_tokens"] == 18500
    assert 2 in sess._builder._phase_boundary_steps


def test_symmetric_epistemic_signals_and_registrable_site_dedup() -> None:
    from bcg.construct.unified.task_state import compute_epistemic_signals

    nodes = {
        1: {"id": 1, "role": "tool", "task_role": "evidence", "source_host": "www.imf.org", "confidence": 0.78},
        2: {"id": 2, "role": "tool", "task_role": "evidence", "source_host": "data.worldbank.org", "confidence": 0.78},
        3: {"id": 3, "role": "tool", "task_role": "evidence", "source_host": "nature.com", "confidence": 0.733},
        4: {"id": 4, "role": "tool", "task_role": "evidence", "source_host": "docs.nature.com", "confidence": 0.733},
        5: {"id": 5, "role": "tool", "task_role": "evidence", "source_host": "stats.gov.cn", "confidence": 0.827},
        6: {"id": 6, "role": "tool", "task_role": "evidence", "source_host": "ndrc.gov.cn", "confidence": 0.827},
    }
    edges = {
        1: {"id": 1, "from_id": 2, "to_id": 1, "type": "supplements", "note": "World Bank corroborates IMF"},
        2: {"id": 2, "from_id": 4, "to_id": 3, "type": "supplements", "note": "Same site subdomain"},
        3: {"id": 3, "from_id": 6, "to_id": 5, "type": "supplements", "note": "Two distinct .gov.cn ministries"},
    }
    signals, _ = compute_epistemic_signals(nodes, edges)
    # Cross-site supplements symmetrically give BOTH endpoints independent_sources == 2
    assert signals[1]["independent_sources"] == 2 and signals[2]["independent_sources"] == 2
    assert signals[1]["corroboration_degree"] == 1 and signals[2]["corroboration_degree"] == 1
    # Subdomains of the same registrable site collapse to 1 source
    assert signals[3]["independent_sources"] == 1 and signals[4]["independent_sources"] == 1
    # Two-part public suffix (.gov.cn) keeps distinct ministries separate
    assert signals[5]["independent_sources"] == 2 and signals[6]["independent_sources"] == 2


def test_step2_star_hub_retention_orthogonal_site_tags_and_balanced_backbone() -> None:
    from bcg.construct.unified.task_state_organizer import build_organizer_prompt

    # Build >64 distinct historical findings where node 2 is an early 3-site star hub
    nodes = [
        {"id": 0, "role": "user", "task_role": "task", "belief": "Compare fiscal deficit and tourism metrics across portals.", "source": {"turn_id": 0}},
        {"id": 1, "role": "assistant", "task_role": "task", "belief": "Check tourism and fiscal portals.", "source": {"turn_id": 1}},
        {"id": 2, "role": "tool", "task_role": "evidence", "source_host": "statistics.gr", "source_category": "general_web",
         "confidence": 0.736, "belief": "Greek non-resident arrivals reached 13,275,962 in 2010.", "source": {"turn_id": 2}},
        {"id": 3, "role": "tool", "task_role": "evidence", "source_host": "insete.gr", "source_category": "general_web",
         "confidence": 0.663, "belief": "INSETE portal confirms 2010 border survey arrivals at 13.28 million.", "source": {"turn_id": 4}},
        {"id": 4, "role": "tool", "task_role": "evidence", "source_host": "bankofgreece.gr", "source_category": "general_web",
         "confidence": 0.663, "belief": "Bank of Greece travel balance table reports 13,276 thousand visitors in 2010.", "source": {"turn_id": 6}},
    ]
    def _word(seed: int) -> str:
        chars = []
        val = seed + 26**4
        for _ in range(5):
            chars.append(chr(ord("a") + (val % 26)))
            val //= 26
        return "".join(chars)

    # Add 75 distinct later single-source findings across turns 7..81
    for k in range(10, 85):
        w1, w2, w3, w4 = _word(k * 7), _word(k * 13 + 3), _word(k * 19 + 5), _word(k * 29 + 11)
        nodes.append({
            "id": k,
            "role": "tool",
            "task_role": "evidence",
            "source_host": f"portal-{k}.org",
            "source_category": "scholarly_publisher" if k == 50 else "general_web",
            "confidence": 0.733 if k == 50 else 0.545,
            "belief": f"Institute {w1} measured {w2} output {k * 17}% across {w3} and {w4} regions.",
            "source": {"turn_id": k},
        })
    relations = [
        {"id": 1, "from_id": 3, "to_id": 2, "type": "supplements", "note": "INSETE corroborates 2010 arrivals"},
        {"id": 2, "from_id": 4, "to_id": 2, "type": "supplements", "note": "Bank of Greece corroborates 2010 arrivals"},
    ]
    snap = {"nodes": nodes, "relations": relations}
    snap["task_state"] = build_task_state(snap)

    # Simulate an incremental organizer cycle where prev_as_of was 55 (so 56..84 are new, 2..55 are older)
    prev_org = {"as_of_node_id": 55, "deliverables": [], "backbone_finding_ids": [], "verify_finding_ids": []}
    candidates = collect_organizer_candidates(snap, previous_organized=prev_org)
    cand_ids = {f["id"] for f in candidates["candidate_findings"]}
    assert len(cand_ids) == 64
    # Early star hub B2 (turn 2, 3 independent sites, hub_deg=2) MUST survive historical pruning!
    assert 2 in cand_ids

    prompt = build_organizer_prompt("Compare fiscal deficit and tourism metrics.", candidates, prev_org, assistant_turns=12, memory_control=True)
    assert "indep_src=3, hub_deg=2" in prompt

    # Organizer puts only B50 into backbone_finding_ids, omitting Deliverable 2's star hub B2
    organized = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Macro indicator alpha-50 series", "status": "strong", "evidence_ids": [50]},
                {"item": "Greek 2010 non-resident tourism arrivals", "status": "partial",
                 "evidence_ids": [2, 3], "missing_detail": "Add quarterly breakdown"},
            ],
            "verify_finding_ids": [],
            "backbone_finding_ids": [50],
            "next_explore": "Fetch quarterly 2010 Bank of Greece travel table.",
            "synthesis_angle": "Cross-check border survey totals against central-bank balance-of-payments series.",
            "resolved_conflict_ids": [],
        }),
        candidates,
        assistant_turns=12,
        trigger_reason="interval",
        previous_organized=prev_org,
    )
    assert organized is not None
    # Subgraph-balanced backbone safety net deterministically preserves B2 for Deliverable 2!
    assert organized["backbone_finding_ids"] == [50, 2]

    snap["task_state"]["organized"] = organized
    rendered, *_ = render_task_state(snap, None, already_visible_node_ids=set(), current_step=12)
    assert "[B2, B3 | high, 3 sites]" in rendered
    assert "- [B2] (high, 3 sites)" in rendered
    assert "- [B50] (high)" in rendered
