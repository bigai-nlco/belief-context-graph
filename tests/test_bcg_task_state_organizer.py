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


def test_validation_strips_hallucinated_ids_and_prevents_premature_stop() -> None:
    snap = _sample_snapshot()
    candidates = collect_organizer_candidates(snap)
    raw = json.dumps({
        "deliverables": [
            {"item": "Definitions of VIX, GVZ, OVX", "status": "covered", "evidence_ids": [15, 99999]},
            # Claiming "covered" without valid evidence must downgrade to "missing".
            {"item": "Descriptive statistics & correlation matrix", "status": "covered", "evidence_ids": [88888],
             "missing_detail": "Need OVX data and stats"},
        ],
        "keep_finding_ids": [20, 77777],  # 15 must be auto-retained because deliverable #1 cites it!
        "keep_gap_ids": [24],
        "retired_gap_ids": [22, 25],
        "completed_subtask_ids": [12345],
        "strategy_note": "Stop retrying DataHub [B30] [B99999]; use CBOE CSV instead.",
        "ready_to_write": True,  # Must be forced False because deliverable #2 downgraded to missing!
        "readiness_reason": "Focus on OVX download and stats calculation.",
    })
    validated = parse_and_validate_organized_state(
        raw, candidates, assistant_turns=4, trigger_reason="initial"
    )
    assert validated is not None
    assert validated["deliverables"][0]["status"] == "covered"
    assert validated["deliverables"][0]["evidence_ids"] == [15]
    assert validated["deliverables"][1]["status"] == "missing"
    assert validated["keep_finding_ids"] == [15, 20]
    assert validated["keep_gap_ids"] == [24]
    assert set(validated["retired_gap_ids"]) == {22, 25}
    assert validated["ready_to_write"] is False
    assert "[B99999]" not in validated["strategy_note"] and "[B30]" in validated["strategy_note"]


def test_render_task_state_applies_organizer_pruning_and_incremental_overlay() -> None:
    snap = _sample_snapshot()
    _baseline_text, baseline_ids, _, _ = render_task_state(snap, None)
    assert 10 in baseline_ids and 22 in baseline_ids

    candidates = collect_organizer_candidates(snap)
    organized = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "VIX & GVZ definitions and daily series", "status": "covered", "evidence_ids": [15, 20]},
                {"item": "OVX series & correlation statistics", "status": "missing", "evidence_ids": [],
                 "missing_detail": "Fetch OVX and run Python stats"},
            ],
            "keep_finding_ids": [15, 20],  # Prunes obsolete scaffolding B10
            "keep_gap_ids": [24],          # Retires resolved B22 and duplicate B25
            "retired_gap_ids": [22, 25],
            "strategy_note": "DataHub CSV failed [B30]; fetch OVX from CBOE directly.",
            "ready_to_write": False,
            "readiness_reason": "Obtain OVX series and compute full/COVID statistics next.",
        }),
        candidates,
        assistant_turns=4,
        trigger_reason="initial",
    )
    assert organized is not None
    snap["task_state"]["organized"] = organized

    # Simulate an intermediate turn BEFORE the next organizer call (node_id > as_of_node_id=40):
    snap["nodes"].append(
        _node(45, "intermediate_conclusion",
              "COVID-19 subsample VIX-GVZ correlation rose to 0.48 from 0.19.",
              turn_id=9)
    )
    snap["task_state"] = build_task_state(snap)
    snap["task_state"]["organized"] = organized

    org_text, org_ids, _, _ = render_task_state(snap, None)
    assert "Deliverable coverage (against original request):" in org_text
    assert "[covered] VIX &amp; GVZ definitions and daily series [B15, B20]" in org_text
    assert "Priority focus: Obtain OVX series and compute full/COVID statistics next." in org_text
    assert "Strategy note: DataHub CSV failed [B30]; fetch OVX from CBOE directly." in org_text
    assert 10 not in org_ids  # Obsolete FRED/WRDS speculation pruned
    assert 15 in org_ids and "- [B15]" in org_text  # Cited evidence still prints its full body in Findings!
    assert 20 in org_ids and "- [B20]" in org_text
    assert 22 not in org_ids and 25 not in org_ids  # Resolved + duplicate gaps retired
    assert 24 in org_ids  # Genuine open gap kept
    assert 45 in org_ids and "- [B45]" in org_text  # Incremental finding > as_of_node_id preserved!

    seeds = _active_task_state_seeds(snap, org_ids)
    assert 22 not in seeds and 25 not in seeds and 24 in seeds


def test_trigger_cadence_and_session_batch_accounting(tmp_path: Any, monkeypatch: Any) -> None:
    cfg = normalize_organizer_config({"enabled": True, "min_turns": 2, "interval_turns": 2})
    cands = {"max_node_id": 12, "candidate_findings": [{"id": 5}], "candidate_gaps": [], "raw_attempt_ids": []}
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
                "keep_finding_ids": [1, 2],
                "keep_gap_ids": [],
                "retired_gap_ids": [],
                "completed_subtask_ids": [],
                "strategy_note": "",
                "ready_to_write": True,
                "readiness_reason": "Both A and B metrics are verified.",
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
    assert snap2["task_state"]["organized"]["ready_to_write"] is True
    by_label = snap2["token_usage"]["by_label"]
    assert any("task_state_organizer" in k for k in by_label)

    # Finalizing must NOT trigger an extra wasted organizer call.
    sess.push({"problem_id": "org_test", "role": "assistant", "content": turn_texts[3], "is_trajectory_end": True})
    assert len(organizer_prompts) == 1


def test_tool_evidence_parity_concrete_lead_protection_and_no_false_blocking() -> None:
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

    # 1) Concrete URL/S15.txt lead protection retains B21 and tool evidence B42 can cover deliverables.
    org1 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Definitions", "status": "covered", "evidence_ids": [15, 42]},
                {"item": "13-index daily series", "status": "missing", "evidence_ids": [],
                 "missing_detail": "Unavailable raw series"},
            ],
            "drop_finding_ids": [10, 21],
            "keep_gap_ids": [24],
            "retired_gap_ids": [22, 25],
            "strategy_note": "",
            "ready_to_write": False,
            "readiness_reason": "Try direct CSV.",
        }),
        candidates,
        assistant_turns=12,
        trigger_reason="interval",
    )
    assert org1 is not None
    assert 10 not in org1["keep_finding_ids"]
    assert 21 in org1["keep_finding_ids"]
    assert 42 in org1["deliverables"][0]["evidence_ids"]
    assert org1["stagnant_cycles"] == 0

    # 2) Stagnation accounting tracks cycles honestly WITHOUT forcibly mutating "missing" into "blocked"
    #    or fabricating ready_to_write=True when deliverables are still missing.
    org2 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Definitions", "status": "covered", "evidence_ids": [15, 42]},
                {"item": "13-index daily series", "status": "missing", "evidence_ids": [],
                 "missing_detail": "No full daily series"},
            ],
            "drop_finding_ids": [10],
            "keep_gap_ids": [24],
            "retired_gap_ids": [22, 25],
        }),
        candidates,
        assistant_turns=16,
        trigger_reason="interval",
        previous_organized=org1,
    )
    assert org2 is not None and org2["stagnant_cycles"] == 1 and org2["ready_to_write"] is False

    org3 = parse_and_validate_organized_state(
        json.dumps({
            "deliverables": [
                {"item": "Definitions", "status": "covered", "evidence_ids": [15, 42]},
                {"item": "13-index daily series", "status": "missing", "evidence_ids": [],
                 "missing_detail": "No full daily series"},
            ],
            "drop_finding_ids": [10],
            "keep_gap_ids": [24],
            "retired_gap_ids": [22, 25],
        }),
        candidates,
        assistant_turns=20,
        trigger_reason="interval",
        previous_organized=org2,
    )
    assert org3 is not None
    assert org3["stagnant_cycles"] == 2
    assert org3["deliverables"][1]["status"] == "missing"
    assert org3["ready_to_write"] is False

    snap["task_state"]["organized"] = org3
    rendered, ids, _, _ = render_task_state(snap, None)
    assert 42 in ids and "StVG §18" in rendered
    assert "[missing] 13-index daily series" in rendered
