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

    from bcg.construct.unified.task_state_organizer import (
        build_organizer_prompt,
        build_organizer_system_prompt,
    )

    sys_prompt = build_organizer_system_prompt(memory_control=False)
    prompt = build_organizer_prompt("Compare VIX, GVZ, OVX.", candidates, None, assistant_turns=4)
    assert prompt.startswith("## ORIGINAL USER REQUEST (ROOT)\nCompare VIX, GVZ, OVX.\n")
    assert "## UNRESOLVED CONFLICTS" in prompt and "[R9]" in prompt and "taints downstream: [B40]" in prompt
    assert "TAINTED_BY:[R9]" in prompt
    assert "high 0.83, primary_official" in prompt
    assert "Constructive Synthesis" in sys_prompt
    assert "## CACHED SOURCES" in prompt and "S1 (120 lines, preview only — unread)" in prompt
    assert "token=abc" not in prompt
    assert "## ACTIVE SUBTASKS" not in prompt
    assert "## CANDIDATE OPEN GAPS" not in prompt
    assert "ready_to_write" not in prompt and "ready_to_write" not in sys_prompt

    sys_prompt_mem = build_organizer_system_prompt(memory_control=True)
    prompt_mem = build_organizer_prompt(
        "Compare VIX, GVZ, OVX.", candidates, None, assistant_turns=4, memory_control=True
    )
    assert "1–2 step dribbles" in sys_prompt_mem
    assert '"memory_action"' in sys_prompt_mem and '"memory_action"' not in sys_prompt

    organized = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "VIX & GVZ definitions and daily series", "status": "strong",
                 "evidence_ids": [10, 15, 20, 40, 41],
                 "synthesis": "Official CBOE VIX/GVZ methodology [B15] aligns with OVX start date [B41], whereas [B20] row count diverges."},
                {"item": "OVX series & correlation statistics", "status": "contested", "evidence_ids": [41],
                 "synthesis": "OVX daily series starts in 2007 [B41], enabling joint stress-window comparison.",
                 "missing_detail": "Resolve R9 row-count discrepancy and inspect S1"},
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
    assert "[B20] vs [B15]" in organized["deliverables"][1]["missing_detail"]
    assert "R9" not in organized["deliverables"][1]["missing_detail"]
    snap["task_state"]["organized"] = organized

    # Lag == 0 (just assessed): up to date
    all_vis = {10, 15, 20, 40, 41, 42}
    org_fresh, *_ = render_task_state(snap, None, already_visible_node_ids=all_vis, current_step=4)
    assert "up to date through your latest turn" in org_fresh
    assert "complete causal mechanisms" in org_fresh
    assert "### Deliverables, analytical synthesis & evidence map" in org_fresh
    assert "Core evidence:" in org_fresh and "(high confidence)" in org_fresh and "(contested)" in org_fresh
    assert "Cross-step findings by step:" in org_fresh
    assert "Cross-step synthesis: Official CBOE VIX/GVZ methodology [B15]" in org_fresh
    assert "### Open contradictions & claims to verify" in org_fresh
    assert "Contradiction:" in org_fresh and "[B20]" in org_fresh and "[B15]" in org_fresh
    assert "Downstream conclusions relying on this disputed premise: [B40]" in org_fresh
    # No cryptic [R9] codes, no `| high` pipe shorthands, and no duplicate Verify [B40] when B40 is already shown above
    assert "[R9]" not in org_fresh and "| high]" not in org_fresh
    assert "Needs verification: Step" not in org_fresh  # B40 already listed under downstream conclusions of conflict!
    # All nodes are in `all_vis`, so evicted-window safety net is NOT redundantly pasted
    assert "### Earlier findings outside current window" not in org_fresh
    assert "### Cached sources" in org_fresh and "S1 (/sources/S1.txt, 120 lines, preview only — unread)" in org_fresh
    assert "https://cdn.cboe.com/data/OVX_History.csv" in org_fresh  # Full official URL preserved in registry
    assert "S2 (" not in org_fresh  # 5-line uninspected stub excluded
    assert "token=abc" not in org_fresh  # Sensitive auth token query stripped
    assert '"next_explore"' in sys_prompt and '"synthesis_angle"' in sys_prompt
    assert "- Next explore: Inspect S1 (/sources/S1.txt)" in org_fresh
    assert "- Overall synthesis: Contrast equity (VIX) vs commodity (GVZ, OVX)" in org_fresh
    assert "Continue targeted searching and reading" in org_fresh
    assert "### Recent blocked / failed attempts" in org_fresh and "[B30]" in org_fresh
    assert "Subtasks:" not in org_fresh and "Open gaps" not in org_fresh and "Latest plan" not in org_fresh
    assert "Readiness:" not in org_fresh

    # When an older node (e.g., B15) is evicted outside the visible window, safety net surfaces it cleanly
    org_evicted, *_ = render_task_state(snap, None, already_visible_node_ids={20, 40, 41, 42}, current_step=4)
    assert "### Earlier findings outside current window" in org_evicted and "[B15]" in org_evicted

    # Lag == 2 (two turns later before next organizer call): relative turn lag shown cleanly
    org_lag, *_ = render_task_state(snap, None, already_visible_node_ids=all_vis, current_step=6)
    assert "assessed 2 turns ago — reconcile with your last 2 turns above" in org_lag

    # Once Organizer resolves conflict [R9], it disappears from <task_state> and prompt carries previous focus/missing_detail
    prompt2 = build_organizer_prompt("Compare VIX, GVZ, OVX.", candidates, organized, assistant_turns=6)
    assert "## PREVIOUS ORGANIZED STATE" in prompt2
    assert "inspect S1" in prompt2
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
    assert "### Open contradictions & claims to verify" not in org_resolved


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

    # User prompt includes Working Memory Ledger while static system prompt defines memory_action
    from bcg.construct.unified.task_state_organizer import (
        build_organizer_prompt,
        build_organizer_system_prompt,
    )

    sys_mem = build_organizer_system_prompt(memory_control=True)
    prompt = build_organizer_prompt(
        "Analyze X and Y.", candidates, None, assistant_turns=6, memory_control=True, context_limit_tokens=53248,
    )
    assert "## UNCOMPACTED RAW STEPS (Working Memory Ledger)" in prompt
    assert "estimated headroom:" in prompt
    assert "low-loss foldable pool:" in prompt
    assert "save ~" in prompt and "downstream_raw ~" in prompt
    assert "DEAD-END" in prompt and "CONFLICT(keep raw)" in prompt and "HOT(reused@Step 5)" in prompt
    assert '"memory_action"' in sys_mem
    assert "settling a sub-phase is NOT a reason to fold early" in sys_mem
    assert "distinct exploration sub-phase has cleanly settled" not in sys_mem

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

    # While Step 4 is still within the protected 3-step recent tail (Steps 4..6), it stays raw;
    # once Step 7 arrives (tail becomes Steps 5..7), resolving conflict [R2] unlocks Step 4 for compaction!
    org_still_in_tail = parse_and_validate_organized_state(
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
                "reason": "Attempted Step 4 while still in recent 3-step tail",
            },
        }),
        candidates,
        assistant_turns=6,
        trigger_reason="phase_boundary_event",
        memory_control=True,
        context_limit_tokens=53248,
    )
    assert org_still_in_tail is not None
    assert org_still_in_tail["memory_action"]["decision"] == "hold"

    candidates_7 = {
        **candidates,
        "step_profiles": [
            *candidates["step_profiles"],
            {
                "step": 7,
                "est_tokens": 900,
                "graph_tokens": 30,
                "is_dead_end": False,
                "is_data_dense": False,
                "last_reused_step": 7,
                "reused_by_steps": [],
                "has_unresolved_contradiction": False,
                "tools": {"web_search": 1},
                "fact_ids": [],
                "created_sources": [],
                "task_ids": [],
            },
        ],
    }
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
                "compact_step_ids": [4, 5, 6, 7],
                "reason": "Conflict R2 settled by S1 table; Step 4 can now be folded while Steps 5..7 stay raw",
            },
        }),
        candidates_7,
        assistant_turns=7,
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
        "current_tokens": 43_200,
        "input_limit_tokens": 53_248,
        "remaining_tokens": 10_048,
        "recent_step_tokens": 4_800,
        "headroom_steps": 2.1,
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
    assert "~43.2K / 53.2K tok" in prompt_tel
    assert "estimated headroom: ~2.1" in prompt_tel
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


def test_directed_epistemic_signals_and_registrable_site_dedup() -> None:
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
    # Directed entailment: target 1 gets independent_sources == 2, while 2 keeps 1 (no reverse back-wash)
    assert signals[1]["independent_sources"] == 2 and signals[2]["independent_sources"] == 1
    assert signals[1]["corroboration_degree"] == 1 and signals[2]["corroboration_degree"] == 0
    # Subdomains of the same registrable site collapse to 1 source
    assert signals[3]["independent_sources"] == 1 and signals[4]["independent_sources"] == 1
    # Two-part public suffix (.gov.cn) keeps distinct ministries separate on target 5
    assert signals[5]["independent_sources"] == 2 and signals[6]["independent_sources"] == 1


def test_half_empty_window_fetch_spike_does_not_trigger_false_pressure_and_marks_data_dense() -> None:
    from bcg.construct.unified.task_state_organizer import (
        build_organizer_prompt,
        collect_organizer_candidates,
        normalize_organizer_config,
        should_organize_task_state,
    )
    from bcg.construct.unified.task_state import build_task_state

    cfg = normalize_organizer_config({
        "enabled": True,
        "min_turns": 3,
        "trigger_mode": "event",
        "memory_control": True,
        "context_limit_tokens": 57344,
    })
    snap = {
        "nodes": [
            {"id": 0, "role": "user", "belief": "Compile 2015-2023 rail table.", "source": {"turn_id": 0}},
            {"id": 1, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch", "belief": "web_fetch", "source": {"turn_id": 1}},
            {"id": 2, "role": "tool", "task_role": "evidence", "belief": "2023 total mileage was 11,224.54 km [S1].", "source_cache": {"source_id": "S1", "url": "https://camet.org.cn/2023"}, "source": {"turn_id": 2}},
            {"id": 3, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_search", "belief": "web_search", "source": {"turn_id": 3}},
            {"id": 4, "role": "tool", "task_role": "evidence", "belief": "59 cities operated rail transit.", "source": {"turn_id": 4}},
        ],
        "relations": [],
    }
    trajectory = [
        {"role": "user", "content": "Compile 2015-2023 rail table."},
        {"role": "assistant", "content": "<tool_call>fetch</tool_call>"},
        {"role": "tool", "content": "row " * 4000},  # ~4K tokens raw vs short 1-sentence belief -> DATA-DENSE!
        {"role": "assistant", "content": "<tool_call>search</tool_call>"},
        {"role": "tool", "content": "short result"},
    ]
    snap["task_state"] = build_task_state(snap)
    cands = collect_organizer_candidates(snap, trajectory=trajectory)
    assert cands["step_profiles"][0]["is_data_dense"] is True

    # At only 35% window usage (20K / 57.3K), even if a transient spike pushed headroom_steps to 2.7,
    # pressure_event MUST NOT fire prematurely on a 65%-empty window!
    spike_ctx = {
        "current_tokens": 20_000,
        "input_limit_tokens": 57_344,
        "remaining_tokens": 37_344,
        "recent_step_tokens": 13_800,
        "median_step_tokens": 2_400,
        "headroom_steps": 2.7,
        "typical_headroom_steps": 15.6,
        "compacted_step_ids": [],
    }
    assert should_organize_task_state(
        cfg,
        assistant_turns=5,
        last_organized_assistant_turn=3,
        last_organized_node_id=1,
        candidates=cands,
        context_state=spike_ctx,
    ) == (False, "no_bcg_event")

    prompt = build_organizer_prompt(
        "Compile 2015-2023 rail table.",
        cands,
        None,
        assistant_turns=5,
        memory_control=True,
        context_limit_tokens=57344,
        context_state=spike_ctx,
    )
    assert "typical median ~2.4K tok/step -> estimated headroom: ~2.7–15.6 steps before window limit" in prompt
    assert "DATA-DENSE(raw>>graph)" in prompt


def test_bilingual_thematic_evidence_expansion_raw_step_tags_and_guideline(tmp_path: Any) -> None:
    from workflows.stateful_react_agent.bcg.runtime import BCGMemory, BCGSettings

    snap = {
        "nodes": [
            {"id": 0, "role": "user", "belief": "比较上海与重庆房产税试点税率及财政收入占比。", "source": {"turn_id": 0}},
            {"id": 1, "role": "assistant", "task_role": "plan", "belief": "Search Shanghai property tax.", "source": {"turn_id": 1}},
            {
                "id": 2, "role": "tool", "task_role": "evidence", "extraction_method": "compact_llm_body_result",
                "confidence": 0.85, "source_category": "primary_official", "source_host": "shanghai.gov.cn",
                "source_cache": {"source_id": "S1", "url": "https://shanghai.gov.cn/tax/2011", "total_lines": 60},
                "entities": ["上海", "房产税"],
                "belief": "上海2011年试点适用0.6%与0.4%两档税率 [S1 https://shanghai.gov.cn/tax/2011]。",
                "source": {"turn_id": 2},
            },
            {
                "id": 3, "role": "tool", "task_role": "evidence", "extraction_method": "compact_llm_body_result",
                "confidence": 0.84, "source_category": "primary_official", "source_host": "shanghai.gov.cn",
                "source_cache": {"source_id": "S1", "url": "https://shanghai.gov.cn/tax/2011", "total_lines": 60},
                "entities": ["上海", "人均60平方米"],
                "belief": "上海本市居民家庭新购住房给予人均60平方米免税面积扣除 [S1 https://shanghai.gov.cn/tax/2011]。",
                "source": {"turn_id": 2},
            },
            {"id": 4, "role": "assistant", "task_role": "plan", "belief": "Search Chongqing property tax.", "source": {"turn_id": 3}},
            {
                "id": 5, "role": "tool", "task_role": "evidence", "extraction_method": "compact_llm_body_result",
                "confidence": 0.83, "source_category": "primary_official", "source_host": "cq.gov.cn",
                "source_cache": {"source_id": "S2", "url": "https://cq.gov.cn/tax/2011", "total_lines": 55},
                "entities": ["重庆", "独栋商品住宅"],
                "belief": "重庆试点针对独栋商品住宅及高档住房实行0.5%、1%、1.2%累进税率 [S2 https://cq.gov.cn/tax/2011]。",
                "source": {"turn_id": 4},
            },
            {
                "id": 6, "role": "tool", "task_role": "evidence", "extraction_method": "compact_llm_body_result",
                "confidence": 0.56, "source_category": "general_web", "source_host": "finance.example.com",
                "entities": ["重庆", "免税面积"],
                "belief": "重庆存量独栋住宅免税面积为180平方米，新购为100平方米。",
                "source": {"turn_id": 4},
            },
            {
                "id": 7, "role": "assistant", "task_role": "conclusion",
                "confidence": 0.42, "source_category": "assistant",
                "belief": "推测2023年两地个人住房房产税占一般公共预算收入均不足1%。",
                "source": {"turn_id": 5},
            },
        ],
        "relations": [
            {"id": 1, "from_id": 3, "to_id": 2, "type": "supplements", "note": "Adds per-capita exemption rule"},
            {"id": 2, "from_id": 6, "to_id": 5, "type": "supplements", "note": "Adds Chongqing area deduction"},
        ],
    }
    snap["task_state"] = build_task_state(snap)
    snap["task_state"]["organized"] = {
        "version": 1,
        "as_of_node_id": 7,
        "assistant_turns": 3,
        "deliverables": [
            {
                "item": "上海试点税率与免税面积规则",
                "status": "strong",
                "evidence_ids": [2],  # Organizer only cited B2; B3 must be auto-indexed via edge & CJK bigrams!
                "synthesis": "上海按交易价格分设0.4%/0.6%税率 [B2]，并配人均60平方米免税扣除保护刚需 [B3]。",
            },
            {
                "item": "重庆试点税率与免税面积规则",
                "status": "partial",
                "evidence_ids": [5],  # Organizer only cited B5; B6 must be auto-indexed in Step 2 (raw)!
                "synthesis": "重庆聚焦高端独栋住宅实行0.5%–1.2%三档累进税率 [B5]，按存量与新购区分免税面积 [B6]。",
                "missing_detail": "核实两地财政占比官方决算数据",
            },
        ],
        "verify_finding_ids": [7],
        "backbone_finding_ids": [2, 5],
        "next_explore": "查询上海与重庆财政局决算表核实房产税收入占比。",
        "synthesis_angle": "上海侧重增量普惠宽税基低税率，重庆侧重高端存量+增量累进调节。",
        "resolved_conflict_ids": [],
    }
    rendered, r_nids, *_ = render_task_state(
        snap,
        None,
        already_visible_node_ids={2, 3, 5, 6, 7},
        current_step=3,
        node_steps={2: 1, 3: 1, 5: 2, 6: 2, 7: 3},
        compacted_step_ids={1},  # Step 1 is folded into <belief_graph>, Step 2 & 3 remain raw!
    )
    assert "Step 1 [B2->S1, B3->S1]" in rendered
    assert "Step 2 (raw, S2)" in rendered
    assert "Sources: S1" in rendered and "Sources: S2" in rendered
    assert "Cross-step synthesis: 上海按交易价格分设0.4%/0.6%税率 [B2]" in rendered
    assert "Needs verification: Step 3 [B7] (low confidence; assistant inference with no external source yet):" in rendered
    # Inline URLs stripped from snippets; full URLs appear only in Cached sources
    assert "shanghai.gov.cn/tax/2011]。" not in rendered
    assert "https://shanghai.gov.cn/tax/2011" in rendered
    assert {2, 3, 5, 6, 7} <= set(r_nids)

    settings = BCGSettings(
        url="http://127.0.0.1:8000",
        retrieval="compaction",
        compaction_route="semantic_targeted",
        task_state_enabled=True,
    )
    mem = BCGMemory(settings, tmp_path, "scope-guide", render_style="v1")
    assert "<context_blocks_guide>" in mem.context_guide
    assert "The trailing <task_state> developer message (reconcile with any newer verbatim steps)" in mem.context_guide
    assert "never discard or label externally sourced medium-confidence facts as 'unverified'" in mem.context_guide
    for hardcoded_tool in ("web_search", "web_fetch", "read_source", "find_in_source", "run_python_code"):
        assert hardcoded_tool not in mem.context_guide


def test_organizer_exposes_host_unread_source_and_anti_premature_closure_rules() -> None:
    from bcg.construct.unified.task_state_organizer import build_organizer_prompt

    snap = {
        "nodes": [
            {"id": 0, "role": "user", "belief": "Compare international tourist arrivals 2015-2022.", "source": {"turn_id": 0}},
            {"id": 1, "role": "assistant", "task_role": "plan", "belief": "Fetch OWID tourism page.", "source": {"turn_id": 1}},
            {
                "id": 2,
                "role": "tool",
                "task_role": "evidence",
                "tool_name": "web_fetch",
                "extraction_method": "compact_llm_body_result",
                "confidence": 0.78,
                "source_category": "scholarly_publisher",
                "source_host": "ourworldindata.org",
                "source_cache": {
                    "source_id": "S1",
                    "url": "https://ourworldindata.org/tourism",
                    "total_lines": 240,
                    "preview_truncated": True,
                },
                "belief": "France recorded 89.4 million overnight international tourists in 2018 [S1 https://ourworldindata.org/tourism].",
                "source": {"turn_id": 2},
            },
        ],
        "relations": [],
    }
    snap["task_state"] = build_task_state(snap)
    cands = collect_organizer_candidates(snap)
    assert cands["candidate_findings"][0]["source_host"] == "ourworldindata.org"
    assert cands["candidate_findings"][0]["source_id"] == "S1"
    assert cands["candidate_findings"][0]["source_unread"] is True

    from bcg.construct.unified.task_state_organizer import (
        build_organizer_prompt,
        build_organizer_system_prompt,
    )

    sys_prompt = build_organizer_system_prompt(memory_control=True)
    prompt_unread = build_organizer_prompt("Compare international tourist arrivals 2015-2022.", cands, None, assistant_turns=2)
    assert "host=ourworldindata.org, indep_src=1, src=S1[unread]" in prompt_unread
    assert "definition alignment across sources" in sys_prompt
    assert "preview only — unread" in sys_prompt

    # Once read_source inspects S1, `src=S1[unread]` transitions cleanly to `src=S1`
    snap["nodes"].append({
        "id": 3,
        "role": "tool",
        "task_role": "evidence",
        "tool_name": "read_source",
        "extraction_method": "compact_llm_body_result",
        "confidence": 0.80,
        "source_category": "scholarly_publisher",
        "source_host": "ourworldindata.org",
        "source_cache": {
            "source_id": "S1",
            "tool_name": "read_source",
            "url": "https://ourworldindata.org/tourism",
            "total_lines": 240,
            "preview_truncated": False,
        },
        "belief": "Footnote notes OWID series excludes same-day excursionists included in World Bank WDI ST.INT.ARVL [S1].",
        "source": {"turn_id": 4},
    })
    snap["task_state"] = build_task_state(snap)
    cands_read = collect_organizer_candidates(snap)
    assert all(f["source_unread"] is False for f in cands_read["candidate_findings"])
    prev_org = {
        "deliverables": [
            {
                "item": "2015-2022 arrivals series",
                "status": "partial",
                "evidence_ids": [2, 3],
                "synthesis": "OWID covers overnight tourists only [B2, B3].",
                "missing_detail": "Cross-check World Bank WDI ST.INT.ARVL total arrivals",
            }
        ]
    }
    prompt_read = build_organizer_prompt("Compare international tourist arrivals 2015-2022.", cands_read, prev_org, assistant_turns=3)
    assert "src=S1[unread]" not in prompt_read
    assert "src=S1," in prompt_read
    assert "OWID covers overnight tourists only [B2, B3]." in prompt_read

    # After >= 4 inspection calls on S1, organizer prompt marks S1 thoroughly searched so it stops dead-ending on S1
    for k in range(5):
        snap["nodes"].append({
            "id": 10 + k,
            "role": "assistant",
            "extraction_method": "rule_tool_call",
            "tool_name": "find_in_source" if k % 2 == 0 else "read_source",
            "tool_arguments": {"source_id": "S1", "start_line": 1 + k * 20},
            "belief": f'read_source S1 chunk {k}',
            "source": {"turn_id": 5 + k * 2},
        })
    snap["task_state"] = build_task_state(snap)
    cands_exhausted = collect_organizer_candidates(snap)
    assert cands_exhausted["cached_sources"][0]["inspect_calls"] == 5
    prompt_exhausted = build_organizer_prompt(
        "Compare international tourist arrivals 2015-2022.", cands_exhausted, prev_org, assistant_turns=8
    )
    assert "S1 (240 lines, inspected 5 calls — thoroughly searched)" in prompt_exhausted
    assert "Stop-Loss & Pivot Discipline" in sys_prompt
    assert "thoroughly searched" in sys_prompt


def test_compaction_80pct_floor_3step_tail_and_tool_only_no_meta_blurb_scope(monkeypatch) -> None:
    from bcg.construct.unified import extract
    from bcg.construct.unified.prompts import build_node_extraction_prompt
    from bcg.construct.unified.task_state_organizer import (
        build_organizer_prompt,
        normalize_organizer_config,
        parse_and_validate_organized_state,
        should_organize_task_state,
    )
    from workflows.stateful_react_agent.bcg.messages import xml_json

    cfg = normalize_organizer_config({
        "enabled": True,
        "min_turns": 3,
        "trigger_mode": "event",
        "memory_control": True,
        "context_limit_tokens": 57344,
    })
    cands = {
        "max_node_id": 20,
        "all_node_ids": [1, 2, 10, 12],
        "all_evidence_ids": [2, 10, 12],
        "candidate_findings": [
            {"id": 2, "turn": 2, "role": "evidence", "text": "Early finding A"},
            {"id": 10, "turn": 8, "role": "evidence", "text": "Recent finding B"},
        ],
        "step_profiles": [
            {"step": s, "est_tokens": 3000, "graph_tokens": 40, "is_dead_end": (s == 2), "is_data_dense": False,
             "last_reused_step": s, "reused_by_steps": [], "has_unresolved_contradiction": False,
             "tools": {"web_search": 1}, "fact_ids": [2] if s == 1 else [], "created_sources": [], "task_ids": []}
            for s in range(1, 7)
        ],
    }

    # 1) No hardcoded 80% compaction floor: when headroom genuinely tightens (2.8 recent steps / ~4.8 typical steps),
    #    pressure_event wakes organizer AND autonomous model compaction decisions are honored without percentage clamping!
    below_ctx = {
        "current_tokens": 43_000,
        "input_limit_tokens": 57_344,
        "remaining_tokens": 14_344,
        "recent_step_tokens": 5_200,
        "headroom_steps": 2.8,
        "compacted_step_ids": [],
    }
    assert should_organize_task_state(
        cfg, assistant_turns=6, last_organized_assistant_turn=4, last_organized_node_id=10,
        candidates=cands, context_state=below_ctx,
    ) == (True, "pressure_event")

    below_prompt = build_organizer_prompt(
        "Research fiscal rules.", cands, None, assistant_turns=6,
        memory_control=True, context_limit_tokens=57344, context_state=below_ctx,
    )
    assert "below 80% compaction floor" not in below_prompt
    assert "80%" not in below_prompt
    assert "RECENT-TAIL(keep raw)" in below_prompt

    autonomous_org = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [{"item": "Fiscal rules", "status": "partial", "evidence_ids": [2, 10], "synthesis": "A + B [B2, B10]."}],
            "next_explore": "Check S3.",
            "memory_action": {"decision": "compact", "compact_step_ids": [1, 2], "reason": "Phase 1 settled; fold dead-end & early search"},
        }),
        cands,
        assistant_turns=6,
        trigger_reason="heartbeat_event",
        memory_control=True,
        context_limit_tokens=57344,
        context_state=below_ctx,
    )
    assert autonomous_org is not None
    assert autonomous_org["deliverables"][0]["item"] == "Fiscal rules"
    assert autonomous_org["memory_action"]["decision"] == "compact"
    assert "guardrail" not in autonomous_org["memory_action"]
    assert autonomous_org["memory_action"]["compacted_step_ids"] == [1, 2]

    # 2) At >= 80% window usage (47K / 57.3K = 82.0%): pressure_event fires, Steps 1..3 can fold, Steps 4..6 stay protected raw!
    above_ctx = {
        "current_tokens": 47_000,
        "input_limit_tokens": 57_344,
        "remaining_tokens": 10_344,
        "recent_step_tokens": 4_200,
        "headroom_steps": 2.5,
        "compacted_step_ids": [],
    }
    assert should_organize_task_state(
        cfg, assistant_turns=6, last_organized_assistant_turn=4, last_organized_node_id=10,
        candidates=cands, context_state=above_ctx,
    ) == (True, "pressure_event")

    comp_org = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [{"item": "Fiscal rules", "status": "partial", "evidence_ids": [2, 10]}],
            "memory_action": {"decision": "compact", "compact_step_ids": [2, 3, 4, 5, 6], "reason": "Fold old steps"},
        }),
        cands,
        assistant_turns=6,
        trigger_reason="pressure_event",
        memory_control=True,
        context_limit_tokens=57344,
        context_state=above_ctx,
    )
    assert comp_org is not None
    assert comp_org["memory_action"]["decision"] == "compact"
    assert comp_org["memory_action"]["newly_compacted_step_ids"] == [2, 3]

    # 3) Strictly scoped anti-meta-blurb rule: present in tool-result extraction prompts, ABSENT from assistant Thought prompt!
    captured_prompts: list[str] = []

    def _capture_llm(client, model, prompt, **kwargs):
        captured_prompts.append(prompt)
        return json.dumps({"items": [{"item_index": 0, "beliefs": []}]})

    monkeypatch.setattr(extract.llm, "call_model", _capture_llm)
    body_wire = xml_json(
        "tool_result",
        {
            "tool_call_id": "tc1",
            "name": "read_source",
            "content": (
                "Source: https://imf.org/2012.pdf\nSource ID: S3\nTitle: IMF Fiscal Frameworks\n"
                "120 lines, 5000 characters; cached source.\n\n" + ("Bird-in-hand rule caps spending at asset yield. " * 20)
            ),
            "is_error": False,
        },
    )
    extract.extract_body_tool_result_nodes_batch(None, "gpt-test", items=[{"content": body_wire}], mode="sentences", task="Fiscal rules")
    search_wire = xml_json(
        "tool_result",
        {
            "tool_call_id": "tc2",
            "name": "web_search",
            "content": "## Search Results\n[1] **IMF Paper**\nBird-in-hand rule details.\nURL: https://imf.org/2012.pdf",
            "is_error": False,
        },
    )
    extract.extract_compact_tool_result_nodes_batch(None, "gpt-test", items=[{"content": search_wire, "query": "IMF rule"}], mode="sentences")
    assert len(captured_prompts) == 2
    assert all("NEVER emit" in p and "table-of-contents" in p for p in captured_prompts)

    asst_thought_prompt = build_node_extraction_prompt(
        "assistant",
        mode="sentences",
        sentences_block="[0] I should inspect the IMF report's discussion of the Bird-in-Hand rule next.",
        task_state_enabled=True,
    )
    assert asst_thought_prompt is not None
    assert "table-of-contents" not in asst_thought_prompt


def test_task_state_refresh_heartbeat_4steps_source_inspected_wakeup_and_lag_note() -> None:
    cfg = normalize_organizer_config({
        "enabled": True,
        "min_turns": 3,
        "interval_turns": 4,
        "trigger_mode": "event",
        "memory_control": True,
        "context_limit_tokens": 57344,
    })
    cands_unread = {
        "max_node_id": 15,
        "all_node_ids": [1, 2, 10, 15],
        "all_evidence_ids": [2, 10, 15],
        "candidate_findings": [{"id": 2, "turn": 2, "role": "evidence", "text": "Preview of S1"}],
        "cached_sources": [
            {"source_id": "S1", "total_lines": 180, "preview_truncated": True, "inspected": False, "inspect_calls": 0}
        ],
        "step_profiles": [
            {"step": s, "est_tokens": 2000, "graph_tokens": 40, "is_dead_end": False, "is_data_dense": False,
             "last_reused_step": s, "reused_by_steps": [], "has_unresolved_contradiction": False,
             "tools": {"web_fetch": 1}, "fact_ids": [2] if s == 1 else [], "created_sources": ["S1"] if s == 1 else [], "task_ids": []}
            for s in range(1, 4)
        ],
    }
    low_ctx = {
        "current_tokens": 24_000,
        "input_limit_tokens": 57_344,
        "remaining_tokens": 33_344,
        "recent_step_tokens": 3_000,
        "headroom_steps": 11.1,
        "compacted_step_ids": [],
    }
    org_step3 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [{"item": "Methodology", "status": "partial", "evidence_ids": [2], "missing_detail": "Read S1 full text"}],
            "next_explore": "Call read_source on S1 to check methodology tables.",
            "memory_action": {"decision": "hold", "compact_step_ids": [], "reason": "Plentiful headroom"},
        }),
        cands_unread,
        assistant_turns=3,
        trigger_reason="initial_event",
        memory_control=True,
        context_limit_tokens=57344,
        context_state=low_ctx,
    )
    assert org_step3 is not None
    assert org_step3["inspected_source_ids"] == []

    # Heartbeat fallback aligns to interval_turns=4 (not hardcoded 6):
    # steps_since == 3 without new events -> no wakeup; steps_since == 4 -> heartbeat_event.
    cands_step6 = {**cands_unread, "max_node_id": 22}
    assert should_organize_task_state(
        cfg, assistant_turns=6, last_organized_assistant_turn=3, last_organized_node_id=15,
        candidates=cands_step6, previous_organized=org_step3, context_state=low_ctx,
    ) == (False, "no_bcg_event")
    assert should_organize_task_state(
        cfg, assistant_turns=7, last_organized_assistant_turn=3, last_organized_node_id=15,
        candidates=cands_step6, previous_organized=org_step3, context_state=low_ctx,
    ) == (True, "heartbeat_event")

    # Newly deep-reading S1 via read_source/find_in_source wakes organizer immediately after cooldown (steps_since >= 2)
    # so stale "unread S1" prompts are refreshed without premature compaction.
    cands_inspected = {
        **cands_unread,
        "max_node_id": 25,
        "cached_sources": [
            {"source_id": "S1", "total_lines": 180, "preview_truncated": True, "inspected": True, "inspect_calls": 1}
        ],
        "step_profiles": [
            *cands_unread["step_profiles"],
            {"step": 4, "est_tokens": 2000, "graph_tokens": 40, "is_dead_end": False, "is_data_dense": False,
             "last_reused_step": 4, "reused_by_steps": [], "has_unresolved_contradiction": False,
             "tools": {"read_source": 1}, "fact_ids": [], "created_sources": [], "task_ids": []},
            {"step": 5, "est_tokens": 2000, "graph_tokens": 40, "is_dead_end": False, "is_data_dense": False,
             "last_reused_step": 5, "reused_by_steps": [], "has_unresolved_contradiction": False,
             "tools": {"web_search": 1}, "fact_ids": [], "created_sources": [], "task_ids": []},
        ],
    }
    assert should_organize_task_state(
        cfg, assistant_turns=5, last_organized_assistant_turn=3, last_organized_node_id=15,
        candidates=cands_inspected, previous_organized=org_step3, context_state=low_ctx,
    ) == (True, "source_inspected_event")

    org_step5 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [{"item": "Methodology", "status": "strong", "evidence_ids": [2], "synthesis": "S1 confirms methodology [B2]."}],
            "next_explore": "Search external benchmark dataset.",
            "memory_action": {"decision": "compact", "compact_step_ids": [1], "reason": "Autonomous fold of settled Step 1"},
        }),
        cands_inspected,
        assistant_turns=5,
        trigger_reason="source_inspected_event",
        previous_organized=org_step3,
        memory_control=True,
        context_limit_tokens=57344,
        context_state=low_ctx,
    )
    assert org_step5 is not None
    assert org_step5["inspected_source_ids"] == ["S1"]
    assert org_step5["memory_action"]["decision"] == "compact"
    assert org_step5["memory_action"]["compacted_step_ids"] == [1]

    # Once S1 is recorded in inspected_source_ids, another read on the SAME S1 does not re-trigger source_inspected_event.
    assert should_organize_task_state(
        cfg, assistant_turns=7, last_organized_assistant_turn=5, last_organized_node_id=25,
        candidates={**cands_inspected, "max_node_id": 30}, previous_organized=org_step5, context_state=low_ctx,
    ) == (False, "no_bcg_event")

    # Lag-aware Next explore rendering: unadorned when lag == 0, explicit anti-repeat step span when lag >= 1.
    snap = _sample_snapshot()
    snap["task_state"]["organized"] = org_step3
    fresh_txt, *_ = render_task_state(snap, None, current_step=3)
    assert "- Next explore: Call read_source on S1 to check methodology tables.\n" in fresh_txt + "\n"
    lag1_txt, *_ = render_task_state(snap, None, current_step=4)
    assert "(from Step 3; skip actions already completed in Step 4 above)" in lag1_txt
    lag2_txt, *_ = render_task_state(snap, None, current_step=5)
    assert "(from Step 3; skip actions already completed in Steps 4-5 above)" in lag2_txt


def test_superseded_early_assistant_guess_excluded_from_conflicts_and_medium_confidence_calibrated(tmp_path) -> None:
    from bcg.construct.unified.task_state import collect_substantive_conflicts
    from bcg.construct.unified.task_state_organizer import build_organizer_prompt
    from tests.test_bcg_routes import _make_memory

    nodes = {
        2: _node(2, "evidence", "Ballot line E was probably Right to Life party.", role="assistant", turn_id=1),
        69: _node(
            69, "evidence", "1998 NY ballot line E was Tax Cut Now (Alfonse D'Amato / Betsy McCaughey Ross) [S1].",
            role="tool", turn_id=12, source_host="en.wikipedia.org",
            source_cache={"source_id": "S1", "url": "https://en.wikipedia.org/wiki/1998_New_York_gubernatorial_election"},
        ),
        72: _node(
            72, "conclusion", "Wikipedia confirms line E belonged to Tax Cut Now.",
            role="assistant", turn_id=13,
        ),
        80: _node(
            80, "evidence", "Another external archive lists line E under a different fusion label.",
            role="tool", turn_id=14, source_host="archive.example.org",
        ),
    }
    edges = {
        1: {"id": 1, "from_id": 69, "to_id": 2, "type": "contradicts", "note": "Tax Cut Now vs Right to Life guess"},
        2: {"id": 2, "from_id": 72, "to_id": 69, "type": "depends_on", "note": "Grounded on S1"},
        3: {"id": 3, "from_id": 72, "to_id": 2, "type": "contradicts", "note": "S1-backed synthesis refutes early guess"},
        4: {"id": 4, "from_id": 80, "to_id": 69, "type": "contradicts", "note": "External archive discrepancy"},
    }
    conflicts = collect_substantive_conflicts(nodes, edges)
    # Edges 1 and 3 (refuting early unbacked assistant guess B2) are auto-superseded; genuine external conflict 4 stays!
    assert [c["id"] for c in conflicts] == [4]

    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=57344)
    assert "never discard or label externally sourced medium-confidence facts as 'unverified'" in mem.context_guide

    from workflows.stateful_react_agent.bcg.runtime import _with_system_memory
    from workflows.stateful_react_agent.prompts import get_react_system_prompt

    legacy_tail_raw = (
        "Report benchmark contract: produce the COMPLETE research report as your final Markdown response. "
        "Specialists must still return their findings through submit_report. "
        "Search and fetch budgets are shared across the whole team.\n\n"
        "RESEARCH FILESYSTEM: /sources is READ-ONLY approved source text."
    )
    expected_clean_tail = (
        "Report benchmark contract: produce the COMPLETE research report as your final Markdown response.\n\n"
        "RESEARCH FILESYSTEM: /sources is READ-ONLY approved source text."
    )
    legacy_drb2 = get_react_system_prompt() + "\n\n" + legacy_tail_raw
    orig_messages = [
        {"role": "system", "content": legacy_drb2},
        {"role": "user", "content": "问题"},
    ]

    # Mode A: task_contract_placement="system" (legacy BCG / Default 64K placement)
    rewritten_sys = _with_system_memory(
        orig_messages,
        mem.context_guide,
        replace_legacy_base=True,
        task_contract_placement="system",
    )
    sys_a = rewritten_sys[0]["content"]
    user_a = rewritten_sys[1]["content"]
    assert sys_a.startswith("In this environment you have access to a set of tools")
    assert "ALL search queries MUST be in English" not in sys_a
    assert "submit_report" not in sys_a
    assert "across the whole team" not in sys_a
    assert expected_clean_tail in sys_a
    assert "<context_blocks_guide>" in sys_a
    assert user_a == "问题"
    assert _with_system_memory(rewritten_sys, mem.context_guide, replace_legacy_base=True, task_contract_placement="system")[0]["content"] == sys_a

    # Mode B: task_contract_placement="user" (CLM placement)
    rewritten_usr = _with_system_memory(
        orig_messages,
        mem.context_guide,
        replace_legacy_base=True,
        task_contract_placement="user",
    )
    sys_out = rewritten_usr[0]["content"]
    user_out = rewritten_usr[1]["content"]
    assert sys_out.startswith("In this environment you have access to a set of tools")
    assert "ALL search queries MUST be in English" not in sys_out
    assert "submit_report" not in sys_out
    assert "Report benchmark contract" not in sys_out
    assert "RESEARCH FILESYSTEM" not in sys_out
    for hardcoded_tool in ("web_search", "web_fetch", "read_source", "find_in_source", "run_python_code"):
        assert hardcoded_tool not in sys_out
    assert "<context_blocks_guide>" in sys_out
    assert user_out == f"问题\n\n{expected_clean_tail}"
    assert orig_messages[1]["content"] == "问题"
    rewritten_twice = _with_system_memory(
        rewritten_usr, mem.context_guide, replace_legacy_base=True, task_contract_placement="user"
    )
    assert rewritten_twice[1]["content"] == user_out

    from bcg.construct.unified.task_state_organizer import build_organizer_system_prompt

    snap = _sample_snapshot()
    candidates = collect_organizer_candidates(snap)
    sys_p = build_organizer_system_prompt(memory_control=True)
    prompt = build_organizer_prompt("Compare lidar vendor specs and election records.", candidates, None, assistant_turns=4)
    assert "entity's own primary documentation" in sys_p
    assert "denied (HTTP 403)" in sys_p
    assert "transient timeout" in sys_p
    assert prompt.startswith("## ORIGINAL USER REQUEST (ROOT)\nCompare lidar vendor specs and election records.\n")

    from bcg.construct.unified.task_state import collect_failed_attempts

    fail_nodes = {
        10: {
            "id": 10, "role": "assistant", "extraction_method": "rule_tool_call",
            "tool_call_id": "tc1", "tool_name": "web_fetch", "url": "https://data.worldbank.org/indicator/ST.INT.ARVL",
        },
        11: {
            "id": 11, "role": "tool", "extraction_method": "rule_tool_result",
            "tool_call_id": "tc1", "belief": "The web_fetch tool returned: Fetch unavailable (HTTP 403).",
        },
        12: {
            "id": 12, "role": "assistant", "extraction_method": "rule_tool_call",
            "tool_call_id": "tc2", "tool_name": "web_fetch", "url": "https://api.worldbank.org/v2/country/ALB;BIH/indicator/AG.LND.TOTL.K2",
        },
        13: {
            "id": 13, "role": "tool", "extraction_method": "rule_tool_result",
            "tool_call_id": "tc2", "belief": "The web_fetch tool returned: Fetch unavailable (ReadTimeout).",
        },
        14: {
            "id": 14, "role": "assistant", "extraction_method": "rule_tool_call",
            "tool_call_id": "tc3", "tool_name": "web_fetch", "url": "https://blocked.example.org/data",
        },
        15: {
            "id": 15, "role": "tool", "extraction_method": "rule_tool_result",
            "tool_call_id": "tc3", "belief": "[BLOCKED] This source is unavailable for this task.",
        },
    }
    clusters, _ = collect_failed_attempts(fail_nodes)
    by_id = {c["id"]: c["outcome"] for c in clusters}
    assert by_id[10] == "denied (HTTP 403)"
    assert by_id[12] == "transient timeout (retryable once with smaller scope)"
    assert by_id[14] == "blocked"


def test_organizer_system_user_wire_split_no_patches_and_binary_cache_filter() -> None:
    from types import SimpleNamespace

    from bcg.construct.unified.task_state import collect_cached_sources
    from bcg.construct.unified.task_state_organizer import (
        build_organizer_prompt,
        build_organizer_system_prompt,
        collect_organizer_candidates,
        normalize_organizer_config,
        organize_task_state,
    )

    sys_prompt = build_organizer_system_prompt(memory_control=True)
    for banned in (
        "web_search",
        "web_fetch",
        "read_source",
        "find_in_source",
        "run_python_code",
        "bcg_recover",
        "ourworldindata",
        "statista",
        "macrotrends",
        "site:gov.cn",
        ".xlsx",
        "overnight visitors",
        "80%",
    ):
        assert banned not in sys_prompt

    # Binary .xlsx cache is excluded from unread prompts, and Python reading /sources/S2.txt marks S2 inspected
    nodes = {
        1: {
            "id": 1, "role": "tool", "task_role": "evidence",
            "source_cache": {
                "source_id": "S1", "url": "https://gov.example.org/table2023.xlsx",
                "total_lines": 400, "preview_truncated": True,
            },
            "belief": "PK\x03\x04 raw binary workbook.",
            "source": {"turn_id": 2},
        },
        2: {
            "id": 2, "role": "tool", "task_role": "evidence",
            "source_cache": {
                "source_id": "S2", "url": "https://gov.example.org/api.json",
                "total_lines": 1, "preview_truncated": True,
            },
            "belief": "World Bank 1-line 30KB JSON response [S2].",
            "source": {"turn_id": 2},
        },
        3: {
            "id": 3, "role": "assistant", "extraction_method": "rule_tool_call",
            "tool_name": "run_python_code",
            "tool_arguments": {"code": "import json; d = json.load(open('/sources/S2.txt'))"},
            "belief": "Parse /sources/S2.txt",
            "source": {"turn_id": 3},
        },
    }
    cs = collect_cached_sources(nodes, min_lines=10)
    assert [c["source_id"] for c in cs] == ["S2"]
    assert cs[0]["inspected"] is True and cs[0]["inspect_calls"] == 1

    # Real client wire call receives separated [system, user] messages
    seen_kwargs: list[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(kwargs)
            payload = json.dumps({
                "deliverables": [{"item": "Core metrics", "status": "partial", "evidence_ids": [15], "synthesis": "Anchor [B15]."}],
                "verify_finding_ids": [],
                "backbone_finding_ids": [15],
                "next_explore": "Verify cohort B.",
                "synthesis_angle": "Compare A and B.",
                "resolved_conflict_ids": [],
                "memory_action": {"decision": "hold", "compact_step_ids": [], "reason": "Comfortable headroom"},
            })
            return SimpleNamespace(
                id="chatcmpl-test",
                choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
                usage=SimpleNamespace(prompt_tokens=600, completion_tokens=180, total_tokens=780, completion_tokens_details=None),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    snap = _sample_snapshot()
    cands = collect_organizer_candidates(snap)
    cfg = normalize_organizer_config({"enabled": True, "memory_control": True, "reasoning_effort": "high"})
    res = organize_task_state(
        client=fake_client,
        model="gpt-6-luna",
        snapshot=snap,
        original_task="Compare A and B.",
        previous_organized=None,
        organizer_cfg={**cfg, "reasoning_effort": "high"},
        assistant_turns=4,
        turn_index=8,
        trigger_reason="initial_event",
        candidates=cands,
    )
    assert res is not None and res["deliverables"][0]["item"] == "Core metrics"
    assert len(seen_kwargs) == 1
    msgs = seen_kwargs[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == sys_prompt
    assert msgs[1]["content"] == build_organizer_prompt(
        "Compare A and B.", cands, None, assistant_turns=4, memory_control=True
    )
    assert seen_kwargs[0]["temperature"] == 1


def test_anti_sawtooth_data_dense_old_conflict_urgent_wakeup_and_deep_safety_valve() -> None:
    from types import SimpleNamespace

    from bcg.construct.unified.task_state_organizer import (
        build_organizer_prompt,
        collect_organizer_candidates,
        normalize_organizer_config,
        organize_task_state,
        parse_and_validate_organized_state,
        should_organize_task_state,
    )
    from workflows.stateful_react_agent.bcg.routes import _tokens_of, resolve_semantic_targeted_steps

    # 1) Search hit lists and cached fetch dumps (with source_cache S1) are NOT mislabeled DATA-DENSE,
    #    whereas large un-cached computation / multi-excerpt reading steps ARE DATA-DENSE.
    trajectory = [
        {"role": "user", "content": "Audit multi-year indicators."},
        {"role": "assistant", "content": "Search overview"},
        {"role": "tool", "content": "Search snippet " * 600},  # Step 1: ~2.2K search
        {"role": "assistant", "content": "Fetch primary report"},
        {"role": "tool", "content": "Cached report preview " * 2400},  # Step 2: ~13K fetch backed by S1
        {"role": "assistant", "content": "Compute derived regression"},
        {"role": "tool", "content": "Regression table " * 300},  # Step 3: ~1.3K python computation
        {"role": "assistant", "content": "Deep excerpt table"},
        {"role": "tool", "content": "Table row " * 1600},  # Step 4: ~4K read_source without new Sx
        {"role": "assistant", "content": "Follow-up 5"},
        {"role": "tool", "content": "ok"},
        {"role": "assistant", "content": "Follow-up 6"},
        {"role": "tool", "content": "ok"},
        {"role": "assistant", "content": "Follow-up 7"},
        {"role": "tool", "content": "ok"},
        {"role": "assistant", "content": "Follow-up 8"},
        {"role": "tool", "content": "ok"},
    ]
    snap = {
        "nodes": [
            {"id": 0, "role": "user", "belief": "Audit multi-year indicators.", "source": {"turn_id": 0}},
            {"id": 1, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_search", "belief": "search", "source": {"turn_id": 1}},
            {"id": 2, "role": "tool", "task_role": "evidence", "belief": "Claim A = 10%.", "confidence": 0.78, "source": {"turn_id": 2}},
            {"id": 3, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch", "belief": "fetch", "source": {"turn_id": 3}},
            {"id": 4, "role": "tool", "task_role": "evidence", "belief": "Official SEC filing S1 reports Q4 operating margin reached 14.2%.", "confidence": 0.85, "source_cache": {"source_id": "S1", "url": "https://sec.gov/a"}, "source": {"turn_id": 4}},
            {"id": 5, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "run_python_code", "belief": "code", "source": {"turn_id": 5}},
            {"id": 6, "role": "tool", "task_role": "evidence", "belief": "Computed CAGR = 4.2%.", "confidence": 0.80, "source": {"turn_id": 6}},
            {"id": 7, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "read_source", "belief": "read", "source": {"turn_id": 7}},
            {"id": 8, "role": "tool", "task_role": "evidence", "belief": "2021-2023 annual revenue rose from $12.4B to $18.9B.", "confidence": 0.86, "source": {"turn_id": 8}},
            {"id": 9, "role": "tool", "task_role": "evidence", "belief": "Recent conflict side 1: rate is 3%.", "confidence": 0.75, "source": {"turn_id": 12}},
            {"id": 10, "role": "tool", "task_role": "evidence", "belief": "Recent conflict side 2: rate is 5%.", "confidence": 0.75, "source": {"turn_id": 14}},
        ],
        "relations": [
            {"id": 1, "type": "contradicts", "from_id": 4, "to_id": 2, "note": "14% vs 10%"},  # Old conflict on Steps 1 & 2 (<= 8 - 5 = 3)
            {"id": 2, "type": "contradicts", "from_id": 10, "to_id": 9, "note": "5% vs 3%"},  # Recent conflict on Steps 6 & 7 (>= 8 - 4 = 4)
        ],
    }
    cands = collect_organizer_candidates(snap, trajectory=trajectory)
    p_by_s = {p["step"]: p for p in cands["step_profiles"]}
    assert p_by_s[1]["is_data_dense"] is False  # pure search hit list -> never DATA-DENSE
    assert p_by_s[2]["is_data_dense"] is True and p_by_s[2]["created_sources"] == ["S1"]  # dense fetch, but recoverable via S1
    assert p_by_s[3]["is_data_dense"] is True   # un-cached python computation
    assert p_by_s[4]["is_data_dense"] is True   # un-cached multi-thousand-token read_source table

    # 2) Old conflict steps (Steps 1, 2 at latest_step=8) are tagged OLD-CONFLICT and unlocked for deep sweeps,
    #    whereas recent conflict steps (Step 6, 7) stay protected as CONFLICT(keep raw).
    prompt = build_organizer_prompt(
        "Audit multi-year indicators.", cands, None, assistant_turns=8, memory_control=True, context_limit_tokens=57344
    )
    assert "full eligible sweep pool:" in prompt
    assert "Step 2 (" in prompt and "OLD-CONFLICT(claims in graph)" in prompt
    assert "Step 6 (" in prompt and "CONFLICT(keep raw)" in prompt

    validated = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [{"item": "Indicators", "status": "partial", "evidence_ids": [2, 4, 6, 8]}],
            "memory_action": {"decision": "compact", "compact_step_ids": [1, 2, 3, 5, 6, 7], "reason": "Deep sweep of settled steps"},
        }),
        cands,
        assistant_turns=8,
        trigger_reason="pressure_event",
        memory_control=True,
        context_limit_tokens=57344,
    )
    assert validated is not None
    # Steps 1, 2 (old conflicts), 3, 5 fold cleanly; Steps 6, 7 (recent tail + recent conflict) are stripped!
    assert validated["memory_action"]["newly_compacted_step_ids"] == [1, 2, 3, 5]

    # 3) Urgent high-water override wakes Organizer on steps_since == 1 after a "hold" turn,
    #    but respects cooldown right after a real compaction sweep.
    cfg = normalize_organizer_config({
        "enabled": True, "trigger_mode": "event", "min_turns": 3, "interval_turns": 4,
        "memory_control": True, "context_limit_tokens": 57344,
    })
    prev_hold = {"as_of_node_id": 8, "memory_action": {"decision": "hold", "newly_compacted_step_ids": [], "compacted_step_ids": []}}
    urgent_ctx = {
        "current_tokens": 52_000, "input_limit_tokens": 57_344, "remaining_tokens": 5_344,
        "recent_step_tokens": 9_000, "median_step_tokens": 3_000, "headroom_steps": 1.1,
        "typical_headroom_steps": 1.8, "compacted_step_ids": [], "steps_since_last_compaction": 5,
    }
    assert should_organize_task_state(
        cfg, assistant_turns=8, last_organized_assistant_turn=7, last_organized_node_id=8,
        candidates={**cands, "max_node_id": 12}, previous_organized=prev_hold, context_state=urgent_ctx,
    ) == (True, "pressure_event")

    prev_just_folded = {"as_of_node_id": 8, "memory_action": {"decision": "compact", "newly_compacted_step_ids": [1, 2], "compacted_step_ids": [1, 2]}}
    assert should_organize_task_state(
        cfg, assistant_turns=8, last_organized_assistant_turn=7, last_organized_node_id=8,
        candidates={**cands, "max_node_id": 12}, previous_organized=prev_just_folded,
        context_state={**urgent_ctx, "steps_since_last_compaction": 1},
    ) == (False, "event_cooldown")

    # 4) Fallback retry at medium effort when high-effort internal reasoning truncates JSON.
    calls_made: list[str] = []

    class _TruncThenValid:
        def create(self, **kwargs):
            calls_made.append(str(kwargs.get("reasoning_effort")))
            txt = "" if len(calls_made) == 1 else json.dumps({
                "deliverables": [{"item": "Indicators", "status": "partial", "evidence_ids": [2, 4]}],
                "memory_action": {"decision": "compact", "compact_step_ids": [1, 2], "reason": "Recovered deep sweep"},
            })
            return SimpleNamespace(
                id="chatcmpl-r",
                choices=[SimpleNamespace(message=SimpleNamespace(content=txt))],
                usage=SimpleNamespace(prompt_tokens=500, completion_tokens=200, total_tokens=700, completion_tokens_details=None),
            )

    retry_res = organize_task_state(
        client=SimpleNamespace(chat=SimpleNamespace(completions=_TruncThenValid())),
        model="gpt-6-luna",
        snapshot=snap,
        original_task="Audit multi-year indicators.",
        previous_organized=None,
        organizer_cfg={**cfg, "reasoning_effort": "high"},
        assistant_turns=8,
        turn_index=16,
        trigger_reason="pressure_event",
        candidates=cands,
        context_state=urgent_ctx,
    )
    assert calls_made == ["high", "medium"]
    assert retry_res is not None and retry_res["memory_action"]["newly_compacted_step_ids"] == [1, 2]

    # 5) Physical safety valve sweeps settled non-tail steps deeply down to ~60% without touching the 3-step active tail.
    msgs: list[dict] = [{"role": "user", "content": "Audit.", "bcg_origin": "user"}]
    for idx in range(1, 9):
        cid = f"c{idx}"
        msgs.append({"role": "assistant", "content": f"Step {idx}", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"evidence token block {idx} " * 2200})  # ~8.8K tok each -> ~70K total > 0.94 * 57.3K
    comp_set, meta = resolve_semantic_targeted_steps(
        msgs,
        {"task_state": {"organized": {"memory_action": {"decision": "hold", "compacted_step_ids": []}}}},
        current_compacted=set(),
        frozen_blocks={},
        input_limit=57_344,
        total_steps=8,
    )
    # High-retention safety valve folds non-tail settled steps down to ~82% while keeping Steps 6, 7, 8 untouched!
    assert meta["safety_valve_added_steps"] == [1, 2, 3, 4, 5]
    assert meta["est_tokens_after_resolve"] <= int(57_344 * 0.82)
    assert {6, 7, 8}.isdisjoint(comp_set)


def test_extraction_and_relation_system_user_split_patch_free_and_organizer_streamlined(tmp_path) -> None:
    from types import SimpleNamespace

    from bcg.construct.unified import extract, llm, stream
    from bcg.construct.unified.edge_recall import is_substantive_thinking_node
    from workflows.stateful_react_agent.bcg.messages import xml_json

    captured_calls: list[list[dict[str, str]]] = []
    captured_kwargs: list[dict] = []

    class _MockCompletions:
        def create(self, **kwargs):
            msgs = kwargs["messages"]
            captured_calls.append(msgs)
            captured_kwargs.append(kwargs)
            sys_txt = msgs[0]["content"]
            usr_txt = msgs[1]["content"]
            if "current USER turn" in sys_txt:
                payload = {"beliefs": [{"belief": "The user wants an empirical policy comparison.", "stance": "confirmed", "entities": [], "supporting_sentence_indices": [0]}]}
            elif "BELIEFS and DECISIONS from the ASSISTANT turn" in sys_txt:
                payload = {
                    "beliefs": [
                        {
                            "belief": "The assistant needs to establish the 2020-2024 baseline delinquency rate across tiers.",
                            "stance": "unknown",
                            "entities": ["delinquency rate"],
                            "task_role": "task",
                            "supporting_sentence_indices": [0],
                        },
                        {
                            "belief": "Items to investigate next:",
                            "stance": "unknown",
                            "entities": [],
                            "task_role": "task",
                            "supporting_sentence_indices": [1],
                        },
                        {
                            "belief": "The assistant notes missing audited breakdown for Tier-3 municipal issuers.",
                            "stance": "unknown",
                            "entities": ["Tier-3 municipal issuers"],
                            "task_role": "evidence",
                            "gap_quote": "missing audited breakdown for Tier-3 municipal issuers",
                            "supporting_sentence_indices": [2],
                        },
                    ],
                    "decisions": [],
                    "phase_boundary": True,
                }
            elif usr_txt.startswith("Query:\n"):
                payload = {"beliefs": [{"belief": "Report A states delinquency rose to 2.4% in 2023.", "stance": "possible", "entities": ["Report A"], "source_rank": 1}]}
            elif usr_txt.startswith("Items:\n"):
                items_in = json.loads(usr_txt.split("Items:\n", 1)[1])
                payload = {
                    "items": [
                        {
                            "item_index": it["item_index"],
                            "beliefs": [{"belief": f"Source {it['item_index']} reports 2.4% rate in 2023.", "stance": "confirmed", "entities": ["2023"], "source_rank": 1}],
                        }
                        for it in items_in
                    ]
                }
            elif usr_txt.startswith("Research Task:\n"):
                items_in = json.loads(usr_txt.split("Items:\n", 1)[1])
                payload = {
                    "items": [
                        {
                            "item_index": it["item_index"],
                            "beliefs": [{"belief": "Primary table (2021-2023): 2021=1.8%; 2022=2.1%; 2023=2.4%.", "stance": "confirmed", "entities": ["Primary table"]}],
                        }
                        for it in items_in
                    ]
                }
            else:
                payload = {"relations": []}
            return SimpleNamespace(
                id="chatcmpl-graph",
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
                usage=SimpleNamespace(prompt_tokens=300, completion_tokens=80, total_tokens=380, completion_tokens_details=None),
            )

    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=_MockCompletions()))

    # 1) Direct verification across all 6 call types: [system, user] separation & static system invariance.
    search_wire_1 = xml_json(
        "tool_result",
        {"tool_call_id": "s1", "name": "web_search", "content": "## Search Results\n[1] **Study A**\nRate reached 2.4%.\nURL: https://a.org/1", "is_error": False},
    )
    search_wire_2 = xml_json(
        "tool_result",
        {"tool_call_id": "s2", "name": "web_search", "content": "## Search Results\n[1] **Study B**\nRate reached 3.1%.\nURL: https://b.org/2", "is_error": False},
    )
    extract.extract_compact_tool_result_nodes(mock_client, "gpt-6-luna", role="tool", content=search_wire_1, mode="sentences", query="alpha query")
    extract.extract_compact_tool_result_nodes(mock_client, "gpt-6-luna", role="tool", content=search_wire_2, mode="sentences", query="completely different beta query")
    assert [m["role"] for m in captured_calls[0]] == ["system", "user"]
    assert captured_calls[0][0]["content"] == captured_calls[1][0]["content"]
    assert "alpha query" not in captured_calls[0][0]["content"] and "alpha query" in captured_calls[0][1]["content"]

    extract.extract_compact_tool_result_nodes_batch(
        mock_client, "gpt-6-luna", items=[{"content": search_wire_1, "query": "q1"}], mode="sentences"
    )
    extract.extract_compact_tool_result_nodes_batch(
        mock_client, "gpt-6-luna", items=[{"content": search_wire_2, "query": "q2"}], mode="sentences"
    )
    assert captured_calls[2][0]["content"] == captured_calls[3][0]["content"]

    body_text = (
        "Source: https://imf.org/report.pdf\nSource ID: S1\nTitle: Annual Report\n"
        "90 lines, 4200 characters; cached source.\n\n" + (" Tier-1 delinquency stood at 2.4% across 180 issuers in 2023." * 12)
    )
    body_wire = xml_json("tool_result", {"tool_call_id": "b1", "name": "read_source", "content": body_text, "is_error": False})
    extract.extract_body_tool_result_nodes_batch(
        mock_client, "gpt-6-luna", items=[{"content": body_wire}], mode="sentences", task="Task One: Banking stability"
    )
    extract.extract_body_tool_result_nodes_batch(
        mock_client, "gpt-6-luna", items=[{"content": body_wire}], mode="sentences", task="Task Two: Astrophysics spectra"
    )
    assert [m["role"] for m in captured_calls[4]] == ["system", "user"]
    # Static system prompt is identical even across two completely different tasks!
    assert captured_calls[4][0]["content"] == captured_calls[5][0]["content"]
    assert "Task One" not in captured_calls[4][0]["content"]
    # User prompt places stable Research Task prefix BEFORE per-turn Items!
    assert captured_calls[4][1]["content"].index("Research Task:\n") < captured_calls[4][1]["content"].index("Items:\n")

    extract.extract_modular_relations(
        mock_client, "gpt-6-luna", role="tool", candidate_nodes_str='[{"id":1,"content":"a"}]', current_nodes_str='[{"id":2,"content":"b"}]', new_node_ids={2}
    )
    extract.extract_modular_relations(
        mock_client, "gpt-6-luna", role="assistant", candidate_nodes_str='[{"id":1,"content":"a"}]', current_nodes_str='[{"id":3,"content":"c"}]', new_node_ids={3}
    )
    assert [m["role"] for m in captured_calls[6]] == ["system", "user"]
    assert [m["role"] for m in captured_calls[7]] == ["system", "user"]
    assert "## EXISTING_EDGES" not in captured_calls[6][0]["content"] and "## EXISTING_EDGES" in captured_calls[6][1]["content"]

    # 2) End-to-end StreamingBeliefBuilder with Organizer enabled: streamlined assistant prompt & static system across steps.
    opts = stream.StreamOptions(
        incremental_merge=False,
        task_state_enabled=True,
        task_state_organizer={"enabled": True, "min_turns": 10, "interval_turns": 4},
        edge_generation={"strategy": "modular_rerank"},
    )
    opts.apply_belief_graph_config({"tool_results": {"max_body_calls": 5, "max_semantic_calls": 5}})
    builder = stream.StreamingBeliefBuilder(client=mock_client, model="gpt-6-luna", options=opts, item_id="clean_split", out_dir=tmp_path)
    long_user_task = "Compare regional credit delinquency frameworks in detail. " * 25
    builder.ingest_turn("user", long_user_task)

    asst_turn_1 = (
        "We must establish the 2020-2024 baseline delinquency rate across tiers.\n"
        "Items to investigate next:\n"
        "Currently there is a missing audited breakdown for Tier-3 municipal issuers."
    )
    builder.ingest_turn("assistant", asst_turn_1)
    builder.ingest_turn("assistant", asst_turn_1)

    asst_calls = [msgs for msgs in captured_calls if "BELIEFS and DECISIONS from the ASSISTANT turn" in msgs[0]["content"]]
    assert len(asst_calls) == 2
    # Assistant system prompt is byte-for-byte identical between earlier-empty and earlier-populated steps!
    assert asst_calls[0][0]["content"] == asst_calls[1][0]["content"]
    asst_sys = asst_calls[0][0]["content"]
    for dropped_heavy_field in ("root_refinement", "task_refinements", "parent_quote", "child_quote", "closes_gaps"):
        assert dropped_heavy_field not in asst_sys
    for kept_light_field in ("task_role", "task_status", "gap_quote", "phase_boundary"):
        assert kept_light_field in asst_sys
    # Long ROOT user prompt is NOT stuffed into every assistant turn's Earlier belief nodes when Organizer is enabled!
    assert '"ref": "ROOT"' not in asst_calls[1][1]["content"]

    # Substantive research task survives without root_refinement, while bare header is demoted to other!
    active_asst = [n for n in builder.graph.active() if n.get("role") == "assistant"]
    substantive_task = next(n for n in active_asst if "baseline delinquency rate" in n["belief"])
    bare_header = next(n for n in active_asst if "Items to investigate" in n["belief"])
    gap_node = next(n for n in active_asst if "Tier-3 municipal issuers" in n["belief"])
    assert substantive_task["task_role"] == "task"
    assert is_substantive_thinking_node(substantive_task) is True
    assert bare_header["task_role"] == "other"
    assert gap_node.get("gap_quote") == "missing audited breakdown for Tier-3 municipal issuers"
    assert 1 in builder._phase_boundary_steps

    # 3) Zero hardcoded tool names or historical task-patch examples in ANY extraction/relation system prompt!
    banned_patches_and_tools = (
        "urban rail",
        "ex-China",
        "green rule",
        "42% vs 30%",
        "40,000 entries",
        "2010 vs 2014",
        "PMC/Nature",
        "ODI match",
        "first poet",
        "winning team",
        "!Kung",
        "a tower",
        "S1/S5",
        "web_search",
        "web_fetch",
        "read_source",
        "find_in_source",
        "run_python_code",
        "bcg_recover",
    )
    for idx, msgs in enumerate(captured_calls):
        sys_content = msgs[0]["content"]
        for banned in banned_patches_and_tools:
            assert banned not in sys_content, f"Found banned patch/tool {banned!r} in call #{idx} system prompt"

    # Prompt audit log records separated system_prompt and user prompt, and effort=none keeps greedy temperature=0.0!
    assert all(kw.get("temperature") == 0.0 and kw.get("reasoning_effort") == "none" for kw in captured_kwargs)
    extract.extract_modular_relations(
        mock_client, "gpt-6-luna", role="tool", candidate_nodes_str='[{"id":1,"content":"a"}]', current_nodes_str='[{"id":2,"content":"b"}]', new_node_ids={2}, reasoning_effort="low"
    )
    assert captured_kwargs[-1].get("temperature") == 1 and captured_kwargs[-1].get("reasoning_effort") == "low"
    prompt_logs = [json.loads(line) for line in (tmp_path / "logs" / "prompts.jsonl").read_text().splitlines() if line.strip()]
    assert prompt_logs and all("system_prompt" in rec and rec["system_prompt_len"] > 0 for rec in prompt_logs)


def test_organizer_output_contract_preservation_and_rendering() -> None:
    from bcg.construct.unified.task_state import render_task_state
    from bcg.construct.unified.task_state_organizer import (
        _bounded_root,
        collect_organizer_candidates,
        parse_and_validate_organized_state,
    )

    long_prompt = ("A" * 2000) + "\n## Required Headings: 1. Overview 2. Comparison Table [Name | Goal | Mechanism]\n" + ("B" * 2000)
    assert "Required Headings: 1. Overview 2. Comparison Table" in _bounded_root(long_prompt)

    snap = _sample_snapshot()
    pool = collect_organizer_candidates(snap)
    first = parse_and_validate_organized_state(
        json.dumps(
            {
                "deliverables": [
                    {
                        "item": "Compare core frameworks",
                        "status": "partial",
                        "evidence_ids": [3, 4],
                        "synthesis": "Framework A emphasizes [B3] while Framework B targets [B4].",
                        "missing_detail": "Check primary evaluation metrics.",
                    }
                ],
                "verify_finding_ids": [],
                "backbone_finding_ids": [3, 4],
                "next_explore": "Inspect primary evaluation study.",
                "synthesis_angle": "Contrast mechanism -> functional purpose across frameworks.",
                "output_contract": "4 sections ('Historical Background', 'Core Mechanisms', 'Case Studies', 'Comparative Analysis'); table columns: [Scheme | Objective | Mechanism | Trade-offs].",
                "resolved_conflict_ids": [],
            }
        ),
        pool,
        assistant_turns=4,
        trigger_reason="initial_event",
    )
    assert first is not None
    assert "Historical Background" in first["output_contract"]

    # Subsequent update omitting output_contract preserves prior output_contract automatically.
    second = parse_and_validate_organized_state(
        json.dumps(
            {
                "deliverables": [
                    {
                        "item": "Compare core frameworks",
                        "status": "strong",
                        "evidence_ids": [3, 4],
                        "synthesis": "Framework A emphasizes [B3] while Framework B targets [B4].",
                        "missing_detail": "",
                    }
                ],
                "verify_finding_ids": [],
                "backbone_finding_ids": [3, 4],
                "next_explore": "",
                "synthesis_angle": "Contrast mechanism -> functional purpose across frameworks.",
                "resolved_conflict_ids": [],
            }
        ),
        pool,
        assistant_turns=8,
        trigger_reason="heartbeat_event",
        previous_organized=first,
    )
    assert second is not None
    assert second.get("output_contract") == first["output_contract"]

    snap_with_org = dict(snap)
    snap_with_org["task_state"] = {"version": 2, "organized": second}
    rendered, _, _, _ = render_task_state(snap_with_org, budget=8000)
    assert "Required output structure & schema (from user request):" in rendered
    assert "Historical Background" in rendered
    static_prefix = rendered.split("### Recent blocked")[0]
    for hardcoded_tool in ("web_search", "web_fetch", "read_source", "find_in_source", "run_python_code"):
        assert hardcoded_tool not in static_prefix


