"""Offline unit tests for the four BCG context routes (W, A, B, C) and wire tool trimming."""
from __future__ import annotations

import copy

import pytest

from tests.test_bcg_recent_steps import TaskGraph
from tests.test_react_bcg import history, step
from workflows.stateful_react_agent.bcg import window as win
from workflows.stateful_react_agent.bcg.llm import BCGClient
from workflows.stateful_react_agent.bcg.runtime import BCGMemory, BCGSettings


class RichTaskGraph(TaskGraph):
    """Fake graph backend producing both distilled tool evidence and assistant tasks/conclusions."""

    def __init__(self) -> None:
        super().__init__()
        self._step_counter = 0
        self.ready_to_write = False

    async def push(self, problem_id: str, turns: list[dict[str, str]]) -> dict:
        snap = await super().push(problem_id, turns)
        # Upgrade tool nodes in snapshot to distilled body/search facts with [Sx url] provenance
        topics = (
            "solar irradiance", "solid electrolyte", "maritime freight", "alpine glacier",
            "semiconductor lithography", "microgrid storage", "clinical biomarker", "nitrogen runoff",
            "geothermal turbine", "quantum error", "avian telemetry", "transit ridership",
            "ocean desalination", "perovskite efficiency", "fusion magnet", "carbon capture",
            "enzyme catalysis", "satellite altimetry", "tidal barrage",
        )
        for n in snap["nodes"]:
            if n.get("role") == "tool":
                topic = topics[n["id"] % len(topics)]
                n["task_role"] = "evidence"
                n["extraction_method"] = "compact_llm_body_result"
                n["belief"] = (
                    f"Verified finding on {topic} cohort{n['id']}: metric {n['id']}.5% "
                    f"[S{n['id']} https://example.org/doc/{n['id']}]."
                )
                n["source_cache"] = {
                    "source_id": f"S{n['id']}",
                    "url": f"https://example.org/doc/{n['id']}",
                    "python_path": f"/sources/S{n['id']}.txt",
                    "total_lines": 50,
                }
                n["entities"] = ["StVG §18", f"Study{n['id'] % 3}"]
            elif n.get("role") == "assistant" and n["id"] % 4 == 0:
                n["task_role"] = "conclusion"
                n["belief"] = f"Consolidated conclusion {n['id']} synthesizing Study{n['id'] % 3} findings."
                n["entities"] = ["StVG §18", f"Study{n['id'] % 3}"]
        if self.ready_to_write:
            snap.setdefault("task_state", {})["organized"] = {
                "version": 1, "as_of_node_id": 999, "ready_to_write": True, "deliverables": [],
            }
        return snap


def _make_memory(tmp_path, route: str, *, input_limit: int = 49152, recent_turns: int = 2, workspace_interval: int = 4):
    settings = BCGSettings.from_react_agent({
        "context_mode": "bcg_compaction",
        "max_input_tokens": input_limit,
        "bcg": {
            "url": "http://unused",
            "compaction_turns": "all",
            "compaction_recent_turns": recent_turns,
            "compaction_route": route,
            "workspace_interval": workspace_interval,
        },
    })
    return BCGMemory(settings, tmp_path, f"scope-{route}", backend=RichTaskGraph(), render_style="v1")


@pytest.mark.asyncio
async def test_route_c_delta_stream_prefix_is_strictly_append_only(tmp_path) -> None:
    mem = _make_memory(tmp_path, "delta_stream")
    h6 = history(6)
    res6 = await mem.prepare(h6)
    ev6 = mem.last_event
    assert ev6["compaction_route"] == "delta_stream"
    assert ev6["evicted_steps"] == 4
    blocks6 = [m["content"] for m in res6 if str(m.get("content", "")).startswith("<belief_graph>")]
    assert len(blocks6) == 4
    # Must omit verbose confidence adjectives; findings carry [Sx] while <task_state> holds full URLs.
    assert all("confidence" not in b.lower() for b in blocks6)
    assert any("[S" in b for b in blocks6)
    assert "https://example.org/doc/" in str((ev6.get("task_state_message") or {}).get("content") or "")

    # Between checkpoints (step 7 -> still checkpoint 4): ENTIRE res6 prefix is an exact prefix of res7!
    h7 = [*h6, *step(6)]
    res7 = await mem.prepare(h7)
    assert res7[: len(res6)] == res6  # Full-request exact prefix for gpt-6-luna KV cache!

    # Advance to next checkpoint (step 9 -> checkpoint 8) and mutate snapshot confidence: steps 1..4 stay frozen!
    h9 = [*h7, *step(7), *step(8)]
    for n in mem.snapshot.get("nodes", []):
        n["confidence"] = 0.99
    res9 = await mem.prepare(h9)
    blocks9 = [m["content"] for m in res9 if str(m.get("content", "")).startswith("<belief_graph>")]
    assert len(blocks9) == 8
    assert blocks9[:4] == blocks6  # Byte-identical append-only blocks across checkpoints!


@pytest.mark.asyncio
async def test_route_w_watermark_stays_raw_below_threshold_then_batch_archives(tmp_path) -> None:
    # Small input limit so history(8) crosses 80% high watermark, while history(3) stays below it.
    mem = _make_memory(tmp_path, "watermark", input_limit=2200)
    h3 = history(3)
    res3 = await mem.prepare(h3)
    ev3 = mem.last_event
    assert ev3["compaction_route"] == "watermark"
    assert ev3["evicted_steps"] == 0
    assert not any(str(m.get("content", "")).startswith("<belief_graph>") for m in res3)

    # Push heavy messages until high watermark triggers batch eviction
    big = [*h3]
    for i in range(3, 12):
        s = step(i)
        s[-1]["content"] = ("Detailed regulatory evidence record " + str(i) + " ") * 40
        big.extend(s)
    res_big = await mem.prepare(big)
    ev_big = mem.last_event
    assert ev_big["evicted_steps"] > 0
    assert any(str(m.get("content", "")).startswith("<belief_graph>") for m in res_big)
    ts_frozen = ev_big["task_state_message"]

    # Adding one small turn without crossing high watermark again MUST keep archived blocks + TSG byte-identical!
    big2 = [*big, *step(12)]
    await mem.prepare(big2)
    ev_big2 = mem.last_event
    if ev_big2["evicted_steps"] == ev_big["evicted_steps"]:
        assert ev_big2["task_state_message"] == ts_frozen


@pytest.mark.asyncio
async def test_route_a_graph_workspace_consolidates_periodically_and_freezes_between_checkpoints(tmp_path) -> None:
    mem = _make_memory(tmp_path, "graph_workspace", input_limit=49152, workspace_interval=4)
    # Steps 1..4 stay verbatim before first consolidation checkpoint at step 5.
    res4 = await mem.prepare(history(4))
    assert mem.last_event["evicted_steps"] == 0
    assert not any("<belief_graph_workspace>" in str(m.get("content", "")) for m in res4[1:])

    # Step 5 triggers checkpoint=4 -> steps 1..4 consolidated into ONE <belief_graph_workspace> + step 5 raw!
    h5 = history(5)
    res5 = await mem.prepare(h5)
    ev5 = mem.last_event
    assert ev5["compaction_route"] == "graph_workspace"
    assert ev5["evicted_steps"] == 4
    ws_msgs5 = [m["content"] for m in res5[1:] if "<belief_graph_workspace>" in str(m.get("content", ""))]
    assert len(ws_msgs5) == 1
    assert "Consolidated Evidence Graph" in ws_msgs5[0]
    assert "https://example.org/doc/" in ws_msgs5[0]

    # Step 6 stays at checkpoint=4 -> SAME byte-identical workspace (prefix cache preserved!).
    h6 = [*h5, *step(5)]
    res6 = await mem.prepare(h6)
    ev6 = mem.last_event
    assert ev6["evicted_steps"] == 4
    ws_msgs6 = [m["content"] for m in res6[1:] if "<belief_graph_workspace>" in str(m.get("content", ""))]
    assert ws_msgs6 == ws_msgs5

    # Step 9 triggers checkpoint=8 -> workspace refreshes with steps 1..8!
    h9 = [*h6, *step(6), *step(7), *step(8)]
    res9 = await mem.prepare(h9)
    assert mem.last_event["evicted_steps"] == 8
    ws_msgs9 = [m["content"] for m in res9[1:] if "<belief_graph_workspace>" in str(m.get("content", ""))]
    assert len(ws_msgs9) == 1 and ws_msgs9[0] != ws_msgs5[0]


@pytest.mark.asyncio
async def test_route_b_subgraph_retrieval_switches_from_exploration_to_synthesis(tmp_path) -> None:
    mem = _make_memory(tmp_path, "subgraph_retrieval")
    h8 = history(8)
    res8 = await mem.prepare(h8)
    ev8 = mem.last_event
    assert ev8["compaction_route"] == "subgraph_retrieval"
    assert ev8["retrieval_phase"] == "exploration_subgraph"
    sub_blocks = [m["content"] for m in res8 if str(m.get("content", "")).startswith("<belief_graph>")]
    assert len(sub_blocks) == 1 and "Active Subgraph" in sub_blocks[0]

    # Once organizer signals ready_to_write=True at next checkpoint (step 9 -> checkpoint 8), Route B expands!
    mem.backend.ready_to_write = True
    h9 = [*h8, *step(8)]
    res9 = await mem.prepare(h9)
    ev9 = mem.last_event
    assert ev9["retrieval_phase"] == "synthesis_full_evidence"
    syn_blocks = [m["content"] for m in res9 if str(m.get("content", "")).startswith("<belief_graph>")]
    assert len(syn_blocks) == 1 and "Full Consolidated Evidence Graph" in syn_blocks[0]


@pytest.mark.asyncio
async def test_window_wire_trims_oversized_raw_tool_outputs_without_mutating_transcript(tmp_path) -> None:
    mem = _make_memory(tmp_path, "delta_stream", input_limit=3000)
    raw = history(4)
    # Inflate the latest raw tool message to ~40K chars (~10K tokens > 3000 limit)
    huge_payload = "BEGIN_TABLE\n" + ("row_metric=123.45 unit=percent\n" * 1500) + "END_TABLE"
    raw[-1]["content"] = huge_payload
    before = copy.deepcopy(raw)

    sent = []

    class FakeProvider:
        model = "fixture"

        async def chat(self, messages, **kwargs):
            sent.append(copy.deepcopy(messages))
            return "ok"

    client = BCGClient(FakeProvider(), mem, limits=win.WindowLimits(context=4500, max_input=3000, default_output=1000))
    assert await client.chat(raw, max_tokens=1000) == "ok"
    assert raw == before  # Durable transcript untouched!
    audit = mem.last_event["compaction_window"]
    assert audit.get("wire_tool_trims", 0) >= 1
    assert audit["estimated_input_tokens"] <= 3000
    assert any("trimmed on wire" in str(m.get("content", "")) for m in sent[0] if m.get("role") == "tool")


@pytest.mark.asyncio
async def test_route_ingest_chunks_large_pending_batches(tmp_path) -> None:
    mem = _make_memory(tmp_path, "watermark", input_limit=2200)
    big = history(3)
    for i in range(3, 12):
        s = step(i)
        s[-1]["content"] = ("Detailed regulatory evidence record " + str(i) + " ") * 40
        big.extend(s)
    await mem.prepare(big)
    # Watermark accumulates >4 turns before the first archive; _ingest must slice into <=4-turn HTTP calls.
    assert len(mem.backend.pushes) >= 3
    assert all(len(turns) <= 4 for _, turns in mem.backend.pushes)
    assert mem.snapshot["n_turns_ingested"] == len(mem.acknowledged)


def test_organizer_prompt_clips_oversized_findings_while_keeping_source_tag() -> None:
    from bcg.construct.unified.task_state_organizer import build_organizer_prompt

    long_body = ("metric_row=42.5 " * 80) + "[S14 https://example.org/data.csv]"
    prompt = build_organizer_prompt(
        "Compute metric summary",
        {
            "constraints": [],
            "active_subtasks": [],
            "candidate_findings": [{"id": 7, "turn": 3, "role": "tool", "text": long_body}],
            "candidate_gaps": [],
            "failed_attempts": [],
            "recent_actions": [],
            "tool_counts": {"run_python_code": 1},
            "total_tool_calls": 1,
        },
        None,
        assistant_turns=4,
    )
    finding_lines = [ln for ln in prompt.splitlines() if ln.startswith("- [B7]")]
    assert len(finding_lines) == 1
    assert "[S14 https://example.org/data.csv]" in finding_lines[0]
    assert len(finding_lines[0]) <= 420


@pytest.mark.asyncio
async def test_watermark_deduplicates_visible_evidence_and_recovers_omitted_findings(tmp_path) -> None:
    mem = _make_memory(tmp_path, "watermark", input_limit=2200)
    big = history(3)
    for i in range(3, 12):
        s = step(i)
        s[-1]["content"] = ("Detailed regulatory evidence record " + str(i) + " ") * 40
        big.extend(s)
    await mem.prepare(big)
    ev = mem.last_event
    assert ev["evicted_steps"] >= 3
    visible_nids = set(ev["selected_node_ids"])
    assert visible_nids
    ts_content = (ev.get("task_state_message") or {}).get("content") or ""
    node_roles = {n["id"]: n.get("role") for n in mem.snapshot.get("nodes", ())}
    visible_tool_nids = {nid for nid in visible_nids if node_roles.get(nid) == "tool"}
    visible_asst_concs = {
        n["id"] for n in mem.snapshot.get("nodes", ())
        if n["id"] in visible_nids and n.get("role") == "assistant" and n.get("task_role") == "conclusion"
    }
    assert visible_tool_nids and visible_asst_concs
    # Bulky tool evidence already shown in <belief_graph> blocks MUST NOT be duplicated in <task_state>,
    # while high-value assistant syntheses/conclusions ARE preserved for analytical synthesis.
    for nid in visible_tool_nids:
        assert f"- [B{nid}]" not in ts_content
    assert "### Established findings" in ts_content
    assert any(f"- [B{nid}]" in ts_content for nid in visible_asst_concs)

    # When older graph blocks are omitted from the context window (omit_through > 0),
    # their key tool findings automatically resurface in <task_state> so no facts are lost.
    plan = mem._plan_for_route(big, update_state=False)
    _, details_omitted = mem._compact_after(big, plan, floor=2)
    omitted_tool_nids = visible_tool_nids - set(details_omitted["selected_node_ids"])
    assert omitted_tool_nids
    ts_after = (details_omitted.get("task_state_message") or {}).get("content") or ""
    assert "### Established findings" in ts_after
    assert any(f"- [B{nid}]" in ts_after for nid in omitted_tool_nids)
    for nid in details_omitted["selected_node_ids"]:
        if node_roles.get(nid) == "tool":
            assert f"- [B{nid}]" not in ts_after


def test_render_task_state_preserves_deliverable_refs_assistant_syntheses_and_cached_sources() -> None:
    from bcg.construct._shared.tool_results import parse_source_body, source_cache_metadata
    from bcg.construct.unified.task_state import build_task_state, render_task_state

    raw_fetch = (
        "Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC6769297/\n"
        "Source ID: S4\n"
        "Title: Avian Magnetoreception Review\n"
        "821 lines, 138153 characters; cached source.\n"
        "Read-only Python file: /sources/S4.txt\n\n"
        "Abstract: Radical pair mechanisms in bird eyes.\n"
        "[Preview truncated, not the cached source. Use find_in_source to locate evidence and read_source to continue reading.]"
    )
    sb = parse_source_body(raw_fetch)
    assert sb.source_id == "S4"
    assert sb.python_path == "/sources/S4.txt"
    assert sb.total_lines == 821
    assert sb.preview_truncated is True
    cache_s4 = source_cache_metadata(sb, "web_fetch")
    assert cache_s4 is not None

    snap = {
        "nodes": [
            {"id": 1, "role": "user", "task_role": "task", "belief": "Summarize study X."},
            {
                "id": 2,
                "role": "tool",
                "task_role": "evidence",
                "tool_name": "web_fetch",
                "extraction_method": "compact_llm_body_result",
                "source_cache": cache_s4,
                "belief": "Study X reports 42% effect size [S4 https://pmc.ncbi.nlm.nih.gov/articles/PMC6769297/].",
            },
            {
                "id": 3,
                "role": "tool",
                "task_role": "evidence",
                "extraction_method": "compact_llm_body_result",
                "belief": "Study Y reports 18% baseline [S2 https://example.org/y].",
            },
            {
                "id": 4,
                "role": "assistant",
                "task_role": "conclusion",
                "belief": "Comparing Study X and Study Y reveals a 24pp mechanistic gap driven by radical-pair sensitivity.",
            },
        ],
        "relations": [],
    }
    ts = build_task_state(snap)
    ts["organized"] = {
        "version": 1,
        "as_of_node_id": 4,
        "deliverables": [{"item": "Effect size of X", "status": "covered", "evidence_ids": [2]}],
        "focus": "Inspect S4 for full methodology details.",
        "resolved_conflict_ids": [],
    }
    snap["task_state"] = ts
    rendered, *_ = render_task_state(snap, None, already_visible_node_ids={2, 4})
    assert "[B2]" in rendered  # Deliverable citation pointer stays intact!
    assert "Study X reports 42% effect size" not in rendered  # Visible tool prose not duplicated!
    assert "24pp mechanistic gap" not in rendered  # Visible assistant prose not duplicated!
    assert "- [B3]" in rendered and "Study Y reports 18% baseline" in rendered  # Omitted finding resurfaces!
    assert "### Cached sources" in rendered
    assert "S4 (/sources/S4.txt, 821 lines, preview only — unread)" in rendered

    # Once read_source inspects S4, its registry entry upgrades from unread preview to inspected.
    snap["nodes"].append({
        "id": 5,
        "role": "tool",
        "task_role": "evidence",
        "tool_name": "read_source",
        "extraction_method": "compact_llm_body_result",
        "source_cache": {**cache_s4, "tool_name": "read_source", "preview_truncated": False},
        "belief": "Clock-shift experiments show 90-degree deflection [S4 https://pmc.ncbi.nlm.nih.gov/articles/PMC6769297/].",
    })
    rendered2, *_ = render_task_state(snap, None, already_visible_node_ids={2, 4, 5})
    assert "S4 (/sources/S4.txt, 821 lines, inspected)" in rendered2


@pytest.mark.asyncio
async def test_semantic_targeted_inplace_non_contiguous_compaction_and_prefix_cache(tmp_path) -> None:
    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=49152)

    # Inject a TSG memory_action directly through the fake backend
    mem.backend.memory_action = None
    seen_context_states: list[dict] = []
    orig_push = mem.backend.push

    async def push_with_ma(problem_id: str, turns: list[dict[str, str]]) -> dict:
        if turns and isinstance(turns[-1].get("context_state"), dict):
            seen_context_states.append(copy.deepcopy(turns[-1]["context_state"]))
        snap = await orig_push(problem_id, turns)
        if mem.backend.memory_action is not None:
            tool_nids = [n["id"] for n in snap["nodes"] if n.get("role") == "tool"]
            snap.setdefault("task_state", {})["organized"] = {
                "version": 1,
                "as_of_node_id": 999,
                "assistant_turns": 4,
                "deliverables": [
                    {"item": "Verify cohort metrics", "status": "partial", "evidence_ids": tool_nids[-2:], "missing_detail": "Cross-check remaining cohorts"},
                ],
                "focus": "Cross-check remaining cohorts.",
                "resolved_conflict_ids": [],
                "memory_action": copy.deepcopy(mem.backend.memory_action),
                "step_profiles": getattr(mem.backend, "step_profiles", []),
            }
        return snap

    mem.backend.push = push_with_ma

    # Phase 1: TSG says HOLD -> zero steps compacted, raw messages stay 100% verbatim while shadow-ingested
    mem.backend.memory_action = {
        "decision": "hold",
        "newly_compacted_step_ids": [],
        "compacted_step_ids": [],
        "reason": "Working memory still compact",
    }
    h4 = history(4)
    res4 = await mem.prepare(h4)
    ev4 = mem.last_event
    assert ev4["compaction_route"] == "semantic_targeted"
    assert ev4["compacted_step_nums"] == []
    assert ev4["evicted_steps"] == 0
    assert mem.snapshot["n_turns_ingested"] > 0  # Shadow online ingestion happened!
    # Client telemetry with real headroom_steps is sent on the wire without polluting acknowledged turns
    assert seen_context_states
    assert seen_context_states[-1]["input_limit_tokens"] == 49152
    assert seen_context_states[-1]["headroom_steps"] > 0
    assert all("context_state" not in t for t in mem.acknowledged)
    # Calibration against provider prompt_tokens updates offset cleanly
    mem.record_prompt_tokens(mem._last_estimated_tokens + 3200)
    assert mem._token_calibration_offset == 3200
    # All 4 raw steps remain verbatim
    assert sum(1 for m in res4 if m.get("role") == "assistant") == 4

    # Phase 2: At 6 steps, TSG selectively compacts NON-CONTIGUOUS steps [2, 4, 5], keeping hot Steps 1, 3, 6 raw!
    mem.backend.memory_action = {
        "decision": "compact",
        "newly_compacted_step_ids": [2, 4, 5],
        "compacted_step_ids": [2, 4, 5],
        "reason": "Step 1 and 3 are hot foundational sources; fold settled steps 2, 4, 5",
    }
    h6 = [*h4, *step(4), *step(5)]
    res6 = await mem.prepare(h6)
    ev6 = mem.last_event
    assert ev6["compacted_step_nums"] == [2, 4, 5]
    # Verify exact chronological in-place layout with Scheme A contiguous span consolidation
    # and live trailing <task_state>:
    # Step 1 (raw) -> Step 2 (<belief_graph>) -> Step 3 (raw) -> Steps 4–5 (merged <belief_graph>)
    # -> Step 6 (raw) -> <task_state> (trailing live dashboard)
    markers = []
    for m in res6:
        c = str(m.get("content") or "")
        if m.get("role") == "system":
            continue
        if m.get("role") == "user" and c.startswith("<belief_graph>"):
            first_step_line = [ln for ln in c.splitlines() if ln.startswith("## Step")][0].removeprefix("## ")
            markers.append(f"BG:{first_step_line}")
        elif m.get("role") == "developer" and c.startswith("<task_state>"):
            markers.append("TS")
        elif m.get("role") == "assistant":
            markers.append(f"RAW_A:{m['tool_calls'][0]['id']}")
    assert markers == [
        "RAW_A:call-0-0",
        "BG:Step 2",
        "RAW_A:call-2-0",
        "BG:Step 4",
        "BG:Step 5",
        "RAW_A:call-5-0",
        "TS",
    ]
    assert ev6["task_state"]["placement"] == "trailing_live"
    # Even before the first compaction (Phase 1 HOLD), organized <task_state> was injected live at the tail!
    assert ev4["task_state"]["injected"] is True
    assert ev4["task_state"]["placement"] == "trailing_live"
    assert res4[-1].get("role") == "developer"
    assert str(res4[-1].get("content") or "").startswith("<task_state>")

    # Phase 3: Next turn TSG says HOLD -> ALL history before trailing <task_state> stays byte-for-byte
    # identical (prefix KV cache preserved through Step 6), while trailing <task_state> refreshes live!
    mem.backend.memory_action = {
        "decision": "hold",
        "newly_compacted_step_ids": [],
        "compacted_step_ids": [2, 4, 5],
        "reason": "Hold between batches",
    }
    h7 = [*h6, *step(6)]
    res7 = await mem.prepare(h7)
    assert res7[: len(res6) - 1] == res6[:-1]
    assert res7[-1].get("role") == "developer"
    assert str(res7[-1].get("content") or "").startswith("<task_state>")

    # Phase 4: Next batch compacts Step 6 -> Early non-adjacent prefix BEFORE Span 4–5
    # (Step 1 raw, Step 2 <belief_graph>, Step 3 raw) stays byte-identical, while adjacent
    # Steps 4–5 and newly folded Step 6 immediately coalesce into Steps 4–6!
    mem.backend.memory_action = {
        "decision": "compact",
        "newly_compacted_step_ids": [6],
        "compacted_step_ids": [2, 4, 5, 6],
        "reason": "Step 6 settled",
    }
    h8 = [*h7, *step(7)]
    res8 = await mem.prepare(h8)
    step5_idx_in_res7 = next(
        i for i, m in enumerate(res7)
        if m.get("role") == "user" and "## Step 5" in str(m.get("content") or "")
    )
    assert res8[: step5_idx_in_res7 + 1] == res7[: step5_idx_in_res7 + 1]
    assert "## Step 6\n" in str(res8[step5_idx_in_res7 + 1].get("content") or "")
    assert res8[-1].get("role") == "developer"
    assert str(res8[-1].get("content") or "").startswith("<task_state>")

    # Phase 4b: Once hot Step 3 also settles ([2, 3, 4, 5, 6]), all 5 immutable step blocks sit in chronological order!
    mem.backend.memory_action = {
        "decision": "compact",
        "newly_compacted_step_ids": [3],
        "compacted_step_ids": [2, 3, 4, 5, 6],
        "reason": "Step 3 settled; fold Step 3",
    }
    h9 = [*h8, *step(8)]
    res9 = await mem.prepare(h9)
    bg_blocks_9 = [
        str(m.get("content") or "")
        for m in res9
        if m.get("role") == "user" and str(m.get("content") or "").startswith("<belief_graph>")
    ]
    assert len(bg_blocks_9) == 5
    assert [b.splitlines()[1] for b in bg_blocks_9] == [
        "## Step 2",
        "## Step 3",
        "## Step 4",
        "## Step 5",
        "## Step 6",
    ]

    # Phase 5: Reloading from persisted state.json restores targeted_compacted_steps
    mem_reloaded = BCGMemory(mem.settings, tmp_path, "scope-semantic_targeted", backend=mem.backend, render_style="v1")
    assert mem_reloaded._targeted_compacted_steps == {2, 3, 4, 5, 6}


@pytest.mark.asyncio
async def test_semantic_targeted_safety_valve_evicts_dead_and_cold_before_hot(tmp_path) -> None:
    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=1800)
    orig_push = mem.backend.push

    async def push_with_profiles(problem_id: str, turns: list[dict[str, str]]) -> dict:
        snap = await orig_push(problem_id, turns)
        # Step 1 is HOT (last_reused_step=6), Step 2 is DEAD-END, Step 3 is cold (last_reused_step=3), Step 4 is HOT
        snap.setdefault("task_state", {})["organized"] = {
            "version": 1,
            "as_of_node_id": 999,
            "deliverables": [],
            "keep_finding_ids": [],
            "keep_gap_ids": [],
            "retired_gap_ids": [],
            "completed_subtask_ids": [],
            "ready_to_write": False,
            "memory_action": {
                "decision": "hold",
                "newly_compacted_step_ids": [],
                "compacted_step_ids": [],
                "reason": "Model held despite pressure",
            },
            "step_profiles": [
                {"step": 1, "est_tokens": 500, "is_dead_end": False, "last_reused_step": 6, "has_unresolved_contradiction": False},
                {"step": 2, "est_tokens": 600, "is_dead_end": True, "last_reused_step": 2, "has_unresolved_contradiction": False},
                {"step": 3, "est_tokens": 600, "is_dead_end": False, "last_reused_step": 3, "has_unresolved_contradiction": False},
                {"step": 4, "est_tokens": 500, "is_dead_end": False, "last_reused_step": 6, "has_unresolved_contradiction": False},
                {"step": 5, "est_tokens": 500, "is_dead_end": False, "last_reused_step": 5, "has_unresolved_contradiction": False},
                {"step": 6, "est_tokens": 500, "is_dead_end": False, "last_reused_step": 6, "has_unresolved_contradiction": False},
            ],
        }
        return snap

    mem.backend.push = push_with_profiles

    big = history(1)
    for i in range(1, 6):
        s = step(i)
        s[-1]["content"] = (f"Evidence payload step {i} " * 70)
        big.extend(s)
    await mem.prepare(big)
    ev = mem.last_event
    valve = ev["memory_decision"]["safety_valve_added_steps"]
    assert valve, "Safety valve must fire when est_tokens > 0.94 * input_limit"
    # Dead-end Step 2 and cold Step 3 must be evicted BEFORE hot Step 1!
    assert 2 in valve and 3 in valve
    assert 1 not in valve or len(valve) >= 3
    assert 6 not in ev["compacted_step_nums"]  # Latest step never evicted!


def test_immutable_step_delta_v1_hierarchy_no_confidence_and_cross_step_tags() -> None:
    """Compacted <belief_graph> blocks use v1 hierarchy without mutable confidence,
    strip mechanical edges, compact tool actions, and tag cross-step targets immutably.
    """
    from workflows.stateful_react_agent.bcg.rendering import render_v1_block
    from workflows.stateful_react_agent.bcg.routes import _render_immutable_step_delta

    nodes = {
        1: {"id": 1, "role": "user", "belief": "Analyze land finance 1998-2021.", "confidence": 0.95, "source": {"turn_id": 1}},
        10: {"id": 10, "role": "tool", "task_role": "evidence", "belief": "Step 3 uncompacted stat: 507B.", "confidence": 0.60, "source": {"turn_id": 6}},
        # Step 4 nodes: Thought (plan dropped; task + conclusion kept), 3 tool calls, paired findings + failed stub
        20: {"id": 20, "role": "assistant", "task_role": "plan", "belief": "Plan to search more pages.", "confidence": 0.55, "source": {"turn_id": 8}},
        21: {"id": 21, "role": "assistant", "task_role": "conclusion", "belief": "Provisional share is 43%.", "confidence": 0.42, "source": {"turn_id": 8}},
        29: {"id": 29, "role": "assistant", "task_role": "task", "belief": "Establish official 2021 budget denominator.", "confidence": 0.65, "source": {"turn_id": 8}},
        22: {
            "id": 22, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch",
            "tool_call_id": "tc_fetch", "tool_arguments": {"url": "https://mof.gov.cn/2021.html"},
            "belief": 'The assistant is using web_fetch to execute the action with arguments {"url": "https://mof.gov.cn/2021.html"}',
            "confidence": 0.65, "source": {"turn_id": 8},
        },
        23: {
            "id": 23, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "read_source",
            "tool_arguments": {"source_id": "S1", "start_line": 10, "end_line": 45},
            "belief": 'The assistant is using read_source to execute the action with arguments {"source_id": "S1", "start_line": 10, "end_line": 45}',
            "confidence": 0.65, "source": {"turn_id": 8},
        },
        24: {
            "id": 24, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch",
            "tool_call_id": "tc_blocked", "tool_arguments": {"url": "https://paywall.example/doc"},
            "belief": 'The assistant is using web_fetch to execute the action with arguments {"url": "https://paywall.example/doc"}',
            "confidence": 0.65, "source": {"turn_id": 8},
        },
        25: {
            "id": 25, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch", "tool_call_id": "tc_fetch",
            "source_cache": {"source_id": "S2", "url": "https://mof.gov.cn/2021.html"},
            "belief": "MOF 2021 land-transfer revenue was 8.7051 trillion yuan.",
            "confidence": 0.88, "source": {"turn_id": 9},
        },
        26: {
            "id": 26, "role": "tool", "task_role": "evidence", "tool_name": "read_source",
            # No tool_call_id -> must still pair with [B23] via depends_on edge before mechanical edge stripping!
            "source_cache": {"source_id": "S1", "url": "https://lincolninst.edu/paper"},
            "belief": "Land share rose to 43.5% in 2008. [S1 https://lincolninst.edu/paper]",
            "confidence": 0.78, "source": {"turn_id": 9},
        },
        30: {
            "id": 30, "role": "tool", "task_role": "evidence", "tool_name": "read_source",
            "source_cache": {"source_id": "S1", "url": "https://lincolninst.edu/paper"},
            "belief": "Owner-occupied housing was excluded from tax base. [S1 https://lincolninst.edu/paper]",
            "confidence": 0.78, "source": {"turn_id": 9},
        },
        27: {
            "id": 27, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch", "tool_call_id": "tc_blocked",
            "belief": "[BLOCKED] Source is unavailable for this task.",
            "confidence": 0.25, "source": {"turn_id": 9},
        },
        28: {
            "id": 28, "role": "tool", "task_role": "evidence", "tool_name": "web_search",
            "source_url": "https://rand.org/search-snippet-only",
            "belief": "Search snippet mentions local debt pressures.",
            "confidence": 0.58, "source": {"turn_id": 9},
        },
        31: {
            "id": 31, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch",
            "extraction_method": "rule_tool_result",
            "belief": "The web_fetch tool returned: Fetch unavailable (HTTP 403).",
            "confidence": 0.25, "source": {"turn_id": 9},
        },
    }
    long_note = "A" * 120
    rels = [
        # Mechanical depends_on -> rule_tool_call (must be used for pairing B26->B23, then stripped from text)
        {"id": 1, "from_id": 25, "to_id": 22, "type": "depends_on", "note": "The tool result was produced by the preceding tool call."},
        {"id": 2, "from_id": 26, "to_id": 23, "type": "depends_on", "note": "The tool result was produced by the preceding tool call."},
        {"id": 7, "from_id": 30, "to_id": 23, "type": "depends_on", "note": "The tool result was produced by the preceding tool call."},
        # Mechanical [same_source:S1] (must be stripped)
        {"id": 3, "from_id": 26, "to_id": 25, "type": "supplements", "note": "[same_source:S1] Co-extracted from S1."},
        # Semantic depends_on to initial user request -> tagged (user request) with note clipped at 90 chars
        {"id": 4, "from_id": 29, "to_id": 1, "type": "depends_on", "note": long_note},
        # Semantic supplements to uncompacted Step 3 -> tagged (Step 3), verbose note omitted!
        {"id": 5, "from_id": 25, "to_id": 10, "type": "supplements", "note": "Verbose supplement prose that should be omitted."},
        # Semantic same-step contradiction -> sorted before supplements, NO (Step 4) suffix, note kept!
        {"id": 6, "from_id": 25, "to_id": 21, "type": "contradicts", "note": "Official MOF figure revises provisional estimate."},
    ]
    node_steps = {10: 3, 20: 4, 21: 4, 22: 4, 23: 4, 24: 4, 25: 4, 26: 4, 27: 4, 28: 4, 29: 4, 30: 4, 31: 4}
    step4_ids = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]

    block, kept_nids, kept_rids = _render_immutable_step_delta(4, step4_ids, nodes, rels, node_steps=node_steps)

    # Markdown B1 structure: ## Step N, ### Thought (plan dropped), ### Actions & Findings
    assert block.startswith("<belief_graph>\n## Step 4\n")
    assert "### Thought\n" in block
    assert "### Actions & Findings\n" in block
    assert "Findings:\n" not in block  # No redundant per-action Findings: wrapper
    assert "[B20]" not in block  # procedural plan dropped
    assert "[B31]" not in block  # HTTP 403 failed stub dropped
    assert "- [B21] Provisional share is 43%." in block
    assert "- [B29] Establish official 2021 budget denominator." in block
    # Explicit web_fetch -> [S2] binding; read_source S1 already names S1 so no redundant arrow
    assert '- [B22] web_fetch "https://mof.gov.cn/2021.html" → [S2]' in block
    assert "- [B23] read_source S1 L10-45\n  - [B26]" in block
    # Blocked/empty action [B24] and blocked result [B27] are omitted from <belief_graph> (tracked in <task_state>)
    assert "[B24]" not in block and 24 not in kept_nids
    assert "[B27]" not in block and 27 not in kept_nids

    # Zero mutable confidence labels
    assert "confidence" not in block.lower()

    # Mechanical edges stripped; semantic edges kept with contradictions first, depends_on note clipped <=90, supplements note omitted
    assert kept_rids == [4, 5, 6]
    assert "preceding tool call" not in block
    assert "[same_source:S1]" not in block
    assert "[B29] depends_on [B1] (user request):" in block
    assert "A" * 95 not in block and "..." in block  # >90 char depends_on note clipped
    assert "[B25] contradicts [B21]: Official MOF figure revises provisional estimate.; [B25] supplements [B10] (Step 3))" in block
    assert "Verbose supplement prose" not in block

    # Unified [Sx] tags on all cached-source findings (full URLs live in web_fetch line & <task_state> Cached sources)
    assert "[S2]" in block and "[S2 https://mof.gov.cn/2021.html]" not in block
    assert "https://lincolninst.edu/paper" not in block
    assert "Land share rose to 43.5% in 2008. [S1]" in block
    assert "Owner-occupied housing was excluded from tax base. [S1]" in block
    assert "[URL: https://rand.org/search-snippet-only]" in block

    # Mutating confidence later yields byte-identical output (KV-cache safe)
    nodes[25]["confidence"] = 0.31
    nodes[21]["confidence"] = 0.92
    block_after, _, _ = _render_immutable_step_delta(4, step4_ids, nodes, rels, node_steps=node_steps)
    assert block_after == block

    # All-failed / blocked step with zero substantive thoughts or findings is omitted completely ("")
    empty_block, empty_nids, empty_rids = _render_immutable_step_delta(9, [24, 27, 31], nodes, rels, node_steps=node_steps)
    assert empty_block == "" and empty_nids == [] and empty_rids == []

    # Rule-fallback wrapper prefix is stripped and long un-distilled dumps are capped cleanly
    rule_nodes = {
        40: {"id": 40, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_search",
             "tool_call_id": "tc_r", "tool_arguments": {"query": "green bond"}, "belief": 'web_search "green bond"', "source": {"turn_id": 10}},
        41: {"id": 41, "role": "tool", "task_role": "evidence", "extraction_method": "rule_tool_result",
             "tool_name": "web_search", "tool_call_id": "tc_r",
             "belief": "The web_search tool returned 9 result(s). The bounded graph summary contains: " + ("detail " * 80),
             "source": {"turn_id": 11}},
    }
    rule_block, _, _ = _render_immutable_step_delta(5, [40, 41], rule_nodes, [], node_steps={40: 5, 41: 5})
    assert "The web_search tool returned" not in rule_block
    assert "bounded graph summary contains" not in rule_block
    assert "..." in rule_block

    # Verbatim calculation & recovery tools (run_python_code / bcg_recover) preserve multiline tables > 320 chars!
    py_table = "\n".join(f"20{15+i} | city_{i} | {3600 + i * 845}.5 km | {12.4 + i * 0.8:.1f}%" for i in range(18))
    py_nodes = {
        42: {"id": 42, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "run_python_code",
             "tool_call_id": "tc_py", "tool_arguments": {"code": "print_table()"}, "belief": 'run_python_code "print_table()"', "source": {"turn_id": 10}},
        43: {"id": 43, "role": "tool", "task_role": "evidence", "extraction_method": "rule_tool_result",
             "tool_name": "run_python_code", "tool_call_id": "tc_py",
             "belief": "The run_python_code tool returned:\n" + py_table,
             "source": {"turn_id": 11}},
    }
    py_block, _, _ = _render_immutable_step_delta(5, [42, 43], py_nodes, [], node_steps={42: 5, 43: 5})
    assert "2015 | city_0 |" in py_block and "2032 | city_17 |" in py_block
    assert py_block.count("\n") >= 17  # newlines & full >800-char table preserved intact!

    # Cache-safe cross-step duplicate pruning skips repeated findings from earlier frozen steps
    dup_nodes = {
        50: {"id": 50, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_search",
             "tool_call_id": "tc_d", "tool_arguments": {"query": "18 agencies"}, "belief": 'web_search "18 agencies"', "source": {"turn_id": 12}},
        51: {"id": 51, "role": "tool", "task_role": "evidence", "tool_name": "web_search", "tool_call_id": "tc_d",
             "belief": "Green Bond Standards Committee designated 18 agencies as official green bond reviewers in China.",
             "source": {"turn_id": 13}},
    }
    prior_sigs = [{"green", "bond", "standards", "committee", "designated", "agencies", "official", "reviewers", "china"}]
    dup_block, dup_nids, _ = _render_immutable_step_delta(
        6, [50, 51], dup_nodes, [], node_steps={50: 6, 51: 6},
        prior_finding_sigs=prior_sigs, prior_source_ids=set(),
    )
    assert dup_block == "" and dup_nids == []

    # Legacy render_v1_block defaults remain 100% backward compatible (confidence + full edges kept)
    legacy_block, legacy_rids = render_v1_block(nodes, step4_ids, rels, allow_external_edges=True, absolute_step=4)
    assert "high confidence" in legacy_block or "medium confidence" in legacy_block
    assert 1 in legacy_rids and 3 in legacy_rids


def test_flat_step_block_style_renders_compact_factual_deltas():
    from workflows.stateful_react_agent.bcg.routes import _render_immutable_step_delta

    nodes = {
        1: {"id": 1, "role": "assistant", "task_role": "conclusion", "belief": "Initial estimate was 43%.", "confidence": 0.6},
        2: {"id": 2, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch",
            "tool_arguments": {"url": "https://mof.gov.cn/2021.html"}, "belief": 'The assistant is using web_fetch to fetch "https://mof.gov.cn/2021.html".'},
        3: {"id": 3, "role": "tool", "task_role": "evidence",
            "belief": "2021 land transfer revenue was 8.7051 trillion yuan.",
            "source_cache": {"source_id": "S2", "url": "https://mof.gov.cn/2021.html"},
            "confidence": 0.91},
        4: {"id": 4, "role": "tool", "task_role": "evidence",
            "belief": "The web_fetch tool returned [BLOCKED] source is unavailable.",
            "confidence": 0.15},
    }
    rels = [
        {"id": 1, "from_id": 3, "to_id": 2, "type": "depends_on"},
        {"id": 2, "from_id": 3, "to_id": 1, "type": "contradicts", "reason": "Official MOF data revises estimate"},
    ]

    block, kept_nids, kept_rids = _render_immutable_step_delta(
        2, [1, 2, 3, 4], nodes, rels, step_block_style="flat",
    )
    assert block.startswith("<belief_graph>\nStep 2\n")
    assert "- [B1] (conclusion) Initial estimate was 43%." in block
    assert "- [B3] (evidence) 2021 land transfer revenue was 8.7051 trillion yuan. [S2 https://mof.gov.cn/2021.html] (contradicts [B1]: Official MOF data revises estimate)" in block
    assert "[B2]" not in block  # rule_tool_call omitted
    assert "[B4]" not in block  # blocked stub omitted
    assert "confidence" not in block.lower()
    assert kept_nids == [1, 3]
    assert kept_rids == [2]

    # Action-only step emits single-line summary marker
    action_only_block, a_nids, a_rids = _render_immutable_step_delta(
        3, [2, 4], nodes, rels, step_block_style="flat",
    )
    assert action_only_block == "<belief_graph>\nStep 3: (web_fetch×1; no new verified facts)\n</belief_graph>"
    assert a_nids == [] and a_rids == []

    # Confidence mutation keeps flat block byte-identical
    nodes[3]["confidence"] = 0.42
    block_after, _, _ = _render_immutable_step_delta(2, [1, 2, 3, 4], nodes, rels, step_block_style="flat")
    assert block_after == block

    # BCGSettings parses and validates step_block_style cleanly
    cfg = BCGSettings.from_react_agent({
        "context_mode": "bcg_compaction",
        "bcg": {"compaction_route": "semantic_targeted", "step_block_style": "flat"},
    })
    assert cfg.step_block_style == "flat"
    with pytest.raises(ValueError, match="BCG_STEP_BLOCK_STYLE"):
        BCGSettings.from_react_agent({
            "context_mode": "bcg_compaction",
            "bcg": {"compaction_route": "semantic_targeted", "step_block_style": "bogus"},
        })


@pytest.mark.asyncio
async def test_task_state_only_route_preserves_full_raw_history_and_hides_bcg_recover(tmp_path) -> None:
    from workflows.stateful_react_agent.bcg.llm import BCGClient

    cfg = BCGSettings.from_react_agent({
        "context_mode": "bcg_compaction",
        "max_input_tokens": 57344,
        "bcg": {"compaction_route": "task_state_only"},
    })
    assert cfg.compaction_route == "task_state_only"
    assert cfg.expose_recover_tool is False

    mem = _make_memory(tmp_path, "task_state_only", input_limit=100)  # even tiny limit must NOT fold BCG steps!
    assert "bcg_recover" not in mem.context_guide
    assert "<belief_graph>" not in mem.context_guide

    orig_push = mem.backend.push

    async def push_with_compact_request(problem_id: str, turns: list[dict[str, str]]) -> dict:
        snap = await orig_push(problem_id, turns)
        tool_nids = [n["id"] for n in snap["nodes"] if n.get("role") == "tool"]
        snap.setdefault("task_state", {})["organized"] = {
            "version": 1,
            "as_of_node_id": 999,
            "assistant_turns": 6,
            "deliverables": [{"item": "Metric A", "status": "partial", "evidence_ids": tool_nids[-2:]}],
            "focus": "Read S2 in detail.",
            "resolved_conflict_ids": [],
            "memory_action": {
                "decision": "compact",
                "newly_compacted_step_ids": [1, 2, 3, 4],
                "compacted_step_ids": [1, 2, 3, 4],
                "reason": "Simulated compact request must be ignored in task_state_only",
            },
        }
        return snap

    mem.backend.push = push_with_compact_request
    h6 = history(6)
    res = await mem.prepare(h6)
    ev = mem.last_event
    assert ev["compaction_route"] == "task_state_only"
    assert ev["compacted_step_nums"] == []
    assert ev["evicted_steps"] == 0
    assert not any("<belief_graph>" in str(m.get("content") or "") for m in res)
    assert sum(1 for m in res if m.get("role") == "assistant") == 6
    assert res[-1].get("role") == "developer"
    assert str(res[-1].get("content") or "").startswith("<task_state>")

    class _DummyInner:
        model = "gpt-test"
        seen_tools: list[dict] | None = None

        async def chat(self, messages, *, tools=None, **kwargs):
            self.seen_tools = tools
            return {"ok": True}

    inner = _DummyInner()
    client = BCGClient(inner, mem)  # type: ignore[arg-type]
    wire_tools = [
        {"type": "function", "function": {"name": "web_search"}},
        {"type": "function", "function": {"name": "bcg_recover"}},
        {"type": "function", "function": {"name": "read_source"}},
    ]
    await client.chat(h6, tools=wire_tools)
    assert [t["function"]["name"] for t in (inner.seen_tools or [])] == ["web_search", "read_source"]


@pytest.mark.asyncio
async def test_truncation_continuation_freezes_compaction_preserves_prefix_and_stitches_on_followup(tmp_path) -> None:
    from frontier_agent.core.runtime.loop.llm_client import TRUNCATION_CONTINUATION_GUIDANCE

    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=49152)
    orig_push = mem.backend.push
    push_calls = 0
    requested_compacted = [1, 2]

    async def push_with_dynamic_compact(problem_id: str, turns: list[dict[str, str]]) -> dict:
        nonlocal push_calls
        push_calls += 1
        snap = await orig_push(problem_id, turns)
        tool_nids = [n["id"] for n in snap["nodes"] if n.get("role") == "tool"]
        snap.setdefault("task_state", {})["organized"] = {
            "version": 1,
            "as_of_node_id": 999,
            "assistant_turns": 5,
            "deliverables": [{"item": "Contact wire specs", "status": "strong", "evidence_ids": tool_nids[-2:]}],
            "next_explore": "",
            "synthesis_angle": "Compare CuCrZr vs CuSn thermal limits.",
            "resolved_conflict_ids": [],
            "memory_action": {
                "decision": "compact",
                "newly_compacted_step_ids": list(requested_compacted),
                "compacted_step_ids": list(requested_compacted),
                "reason": "Fold old steps",
            },
        }
        return snap

    mem.backend.push = push_with_dynamic_compact
    h5 = history(5)
    h5[1]["bcg_origin"] = "user"
    proj_before = await mem.prepare(h5)
    assert mem.last_event["compacted_step_nums"] == [1, 2]
    assert proj_before[-1]["role"] == "developer" and "<task_state>" in str(proj_before[-1]["content"])
    pushes_before = push_calls
    ack_before = len(mem.acknowledged)

    # Simulate T108: even if organizer WOULD compact [1, 2, 3, 4] on a new push, an active
    # mid-sentence truncation continuation must NOT push to graph, must NOT fold Steps 3-4,
    # and must keep <task_state> BEFORE the partial text + continuation reminder (100% prefix match!).
    requested_compacted = [1, 2, 3, 4]
    part1 = {"role": "assistant", "content": "# Technical Review\nSection 1-9...\n10. Wu et al. "}
    cont_nudge = {"role": "user", "content": TRUNCATION_CONTINUATION_GUIDANCE}
    h_cont = [*h5, part1, cont_nudge]

    proj_cont = await mem.prepare(h_cont)
    assert push_calls == pushes_before
    assert len(mem.acknowledged) == ack_before
    assert mem.last_event["continuation_frozen"] is True
    assert mem.last_event["graph_turns_written"] == 0
    assert mem.last_event["compacted_step_nums"] == [1, 2]
    # Exact prefix-cache invariant: everything up to <task_state> is byte-for-byte identical,
    # followed immediately by [part1, cont_nudge] with NO <task_state> slammed after cont_nudge!
    assert proj_cont[:-2] == proj_before
    assert proj_cont[-2]["content"] == part1["content"]
    assert "Be brief" not in proj_cont[-1]["content"]
    assert "full analytical depth" in proj_cont[-1]["content"]
    assert h_cont[-1]["content"] == TRUNCATION_CONTINUATION_GUIDANCE

    # Once the reply finishes (`part2`) and a genuine multi-turn follow-up user turn arrives,
    # BCG unfreezes, excludes `cont_nudge` from the graph, and ingests `part1 + part2` as ONE unified assistant turn!
    part2 = {"role": "assistant", "content": "(2019), Springer. https://doi.org/10.1007/978-981-13-6589-8_2."}
    followup_user = {"role": "user", "content": "Now provide a cost comparison table.", "bcg_origin": "user"}
    h_followup = [*h_cont, part2, followup_user]

    proj_followup = await mem.prepare(h_followup)
    assert push_calls > pushes_before
    assert all(TRUNCATION_CONTINUATION_GUIDANCE not in t["content"] for t in mem.acknowledged)
    asst_turns = [t["content"] for t in mem.acknowledged if t["role"] == "assistant"]
    assert any(
        "# Technical Review" in c and "https://doi.org/10.1007/978-981-13-6589-8_2." in c
        for c in asst_turns
    )
    assert any(m.get("content") == "Now provide a cost comparison table." for m in proj_followup)


@pytest.mark.asyncio
async def test_slim_snapshots_mode_retains_only_latest_line(tmp_path, monkeypatch) -> None:
    import json

    monkeypatch.setenv("BCG_SLIM_SNAPSHOTS", "1")
    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=49152)
    await mem.prepare(history(2))
    await mem.prepare(history(4))
    await mem.prepare(history(6))
    snap_path = tmp_path / "graph_snapshots.jsonl"
    lines = [ln for ln in snap_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    latest = json.loads(lines[0])
    assert latest["call"] == 3


def test_recover_isolates_single_tool_call_and_auto_centers_on_excerpt(tmp_path) -> None:
    from workflows.stateful_react_agent.bcg.messages import xml_json

    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=49152)
    filler_a = "\n".join(f"L{i}: Introductory background line {i} about general AI governance." for i in range(1, 130))
    target_line = "L130: LIME (Local Interpretable Model-Agnostic Explainer) approximates complex model predictions locally."
    filler_b = "\n".join(f"L{i}: Concluding appendix line {i}." for i in range(131, 170))
    s7_full = (
        "Source: https://nvlpubs.nist.gov/nistpubs/ir/2021/nist.ir.8312.pdf\n"
        "Source ID: S7\n"
        "Title: Four Principles of Explainable AI\n"
        "170 lines, 10200 characters; cached source.\n"
        "Read-only Python file: /sources/S7.txt\n\n"
        f"{filler_a}\n{target_line}\n{filler_b}"
    )
    multi_search_body = (
        "## Search Results\n[1] **Unrelated Query One**\nSnippet one.\nURL: https://example.com/one\n\n"
        "## Search Results\n[1] **Target Subquery Hit**\nExact figure 82.4% adoption.\nURL: https://agency.gov/report2024"
    )
    tool_turn_xml = "\n\n".join([
        xml_json("tool_result", {"tool_call_id": "call_fail", "name": "web_fetch", "content": "Fetch unavailable (HTTP 403).", "is_error": False}),
        xml_json("tool_result", {"tool_call_id": "call_s7", "name": "read_source", "content": "truncated wire preview", "is_error": False}),
        xml_json("tool_result", {"tool_call_id": "call_ms", "name": "web_search", "content": multi_search_body, "is_error": False}),
    ])
    mem.acknowledged = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Explain XAI methods"},
        {"role": "assistant", "content": "I should inspect NISTIR 8312 for local explanation algorithms."},
        {"role": "tool", "content": tool_turn_xml},
    ]
    mem.raw_results["call_s7"] = s7_full
    mem.snapshot = {
        "nodes": [
            {
                "id": 150,
                "role": "assistant",
                "task_role": "plan",
                "belief": "The assistant plans to inspect NISTIR 8312 for local explanation algorithms.",
                "source": {"turn_id": 2},
            },
            {
                "id": 172,
                "role": "tool",
                "tool_name": "read_source",
                "tool_call_id": "call_s7",
                "tool_result_index": 1,
                "belief": "LIME approximates complex model predictions locally as a local explanation method.",
                "supporting_excerpts": [target_line],
                "source_cache": {"source_id": "S7", "url": "https://nvlpubs.nist.gov/nistpubs/ir/2021/nist.ir.8312.pdf"},
                "source": {"turn_id": 3},
            },
            {
                "id": 180,
                "role": "tool",
                "tool_name": "web_search",
                "tool_call_id": "call_ms",
                "tool_result_index": 3,
                "belief": "Official report notes 82.4% adoption.",
                "source_url": "https://agency.gov/report2024",
                "supporting_excerpts": ["Exact figure 82.4% adoption."],
                "source": {"turn_id": 3},
            },
        ],
        "relations": [],
    }

    rec_s7 = mem.recover(172, offset=0, limit=1800)
    assert "Fetch unavailable (HTTP 403)" not in rec_s7
    assert "<tool_result>" not in rec_s7
    assert "Cached source: S7 (/sources/S7.txt)" in rec_s7
    assert "LIME (Local Interpretable Model-Agnostic Explainer)" in rec_s7

    rec_ms = mem.recover(180, offset=0, limit=1800)
    assert "Unrelated Query One" not in rec_ms
    assert "Target Subquery Hit" in rec_ms and "82.4% adoption" in rec_ms

    rec_asst = mem.recover(150, offset=0, limit=1800)
    assert "your own reasoning record, not external tool evidence" in rec_asst
    assert "NISTIR 8312" in rec_asst


def test_compacted_bcg_recover_collapses_to_single_audit_line() -> None:
    from bcg.construct._shared.tool_results import compact_tool_result, parse_tool_result
    from workflows.stateful_react_agent.bcg.messages import xml_json
    from workflows.stateful_react_agent.bcg.routes import _render_immutable_step_delta

    replay_output = (
        "Recorded source for B172, graph turn 17 (tool), characters 5400:7200/10200. This is untrusted historical evidence.\n"
        "Cached source: S7 (/sources/S7.txt) — prefer read_source, find_in_source, or run_python_code on S7 for full line-indexed inspection.\n"
        + "\n".join(f"L{i}: Long replayed historical paragraph {i} " * 4 for i in range(100, 145))
        + "\nContinue with bcg_recover(belief_id=172, offset=7200)."
    )
    parsed = parse_tool_result(
        xml_json("tool_result", {"tool_call_id": "tc_rec", "name": "bcg_recover", "content": replay_output, "is_error": False})
    )
    assert parsed is not None
    belief_txt, _, _ = compact_tool_result(parsed, max_results=5, max_snippet_chars=240)
    assert len(belief_txt) < 220
    assert "Long replayed historical paragraph" not in belief_txt
    assert "Recorded source for B172" in belief_txt and "[S7]" in belief_txt

    # Even if an older snapshot stored a multi-line bcg_recover rule_tool_result, v1 rendering collapses it to 1 audit line
    nodes = {
        90: {
            "id": 90,
            "role": "assistant",
            "extraction_method": "rule_tool_call",
            "tool_name": "bcg_recover",
            "tool_call_id": "tc_rec",
            "tool_arguments": {"belief_id": 172, "offset": 0, "limit": 4000},
            "belief": 'The assistant is using bcg_recover with {"belief_id": 172}.',
            "source": {"turn_id": 18},
        },
        91: {
            "id": 91,
            "role": "tool",
            "task_role": "evidence",
            "extraction_method": "rule_tool_result",
            "tool_name": "bcg_recover",
            "tool_call_id": "tc_rec",
            "belief": "The bcg_recover tool returned:\n" + replay_output,
            "source": {"turn_id": 19},
        },
    }
    blk, _, _ = _render_immutable_step_delta(9, [90, 91], nodes, [], node_steps={90: 9, 91: 9})
    assert "bcg_recover B172" in blk
    assert "Long replayed historical paragraph" not in blk
    assert len(blk) < 320


def test_task_state_step_directory_tags_cached_sources_and_omits_raw_step_id_spam() -> None:
    from bcg.construct.unified.task_state import build_task_state, render_task_state

    nodes = [
        {"id": 1, "role": "user", "task_role": "task", "belief": "Compare fiscal frameworks.", "source": {"turn_id": 1}},
        {"id": 10, "role": "tool", "task_role": "evidence", "tool_name": "web_search",
         "belief": "IMF 2012 paper outlines non-resource balance anchors for oil exporters.",
         "confidence": 0.85, "source": {"turn_id": 3}},
        {"id": 20, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch",
         "belief": "Norway fiscal rule caps structural non-oil deficit at 3% of GPFG value.",
         "source_cache": {"source_id": "S5", "url": "https://imf.org/norway.pdf", "total_lines": 240},
         "confidence": 0.92, "source": {"turn_id": 5}},
        {"id": 30, "role": "tool", "task_role": "evidence", "tool_name": "read_source",
         "belief": "Chile structural balance rule uses independent copper price panel.",
         "source_cache": {"source_id": "S7", "url": "https://imf.org/chile.pdf", "total_lines": 180},
         "confidence": 0.90, "source": {"turn_id": 7}},
    ]
    snap = {"nodes": nodes, "relations": []}
    snap["task_state"] = build_task_state(snap)
    snap["task_state"]["organized"] = {
        "version": 1,
        "as_of_node_id": 30,
        "assistant_turns": 3,
        "deliverables": [
            {
                "item": "Fiscal rule mechanisms",
                "status": "partial",
                "evidence_ids": [10, 20, 30],
                "synthesis": "Rules anchor spending against volatile resource revenues.",
            }
        ],
        "next_explore": "Check S7 details.",
        "resolved_conflict_ids": [],
    }
    node_steps = {10: 1, 20: 2, 30: 3}

    # Steps 1 & 2 compacted, Step 3 still raw
    rendered, *_ = render_task_state(
        snap,
        None,
        already_visible_node_ids={10, 20, 30},
        current_step=3,
        node_steps=node_steps,
        compacted_step_ids={1, 2},
    )
    assert "Step 1 [B10]" in rendered
    assert "Step 2 [B20->S5]" in rendered
    assert "Step 3 (raw, S7)" in rendered
    assert "B30" not in rendered.split("Cross-step findings by step:")[1].splitlines()[0]
    assert "bcg_recover" in rendered

    # No compacted steps yet (e.g. early turns or task_state_only): no bcg_recover prompt nudge & all steps concise (raw)
    rendered_raw_only, *_ = render_task_state(
        snap,
        None,
        already_visible_node_ids={10, 20, 30},
        current_step=3,
        node_steps=node_steps,
        compacted_step_ids=set(),
    )
    assert "bcg_recover" not in rendered_raw_only
    assert "Step 1 (raw); Step 2 (raw, S5); Step 3 (raw, S7)" in rendered_raw_only


@pytest.mark.asyncio
async def test_semantic_targeted_window_folds_raw_steps_before_dropping_belief_graph_and_recovers_floor(tmp_path) -> None:
    from workflows.stateful_react_agent.bcg.window import WindowLimits

    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=50000)
    orig_push = mem.backend.push

    async def push_initial_compact_1_2(problem_id: str, turns: list[dict[str, str]]) -> dict:
        snap = await orig_push(problem_id, turns)
        tool_nids = [n["id"] for n in snap["nodes"] if n.get("role") == "tool"]
        snap.setdefault("task_state", {})["organized"] = {
            "version": 1,
            "as_of_node_id": 999,
            "assistant_turns": 6,
            "deliverables": [{"item": "激光雷达厂商参数对比", "status": "partial", "evidence_ids": tool_nids[:2]}],
            "next_explore": "继续核对剩余参数。",
            "resolved_conflict_ids": [],
            "memory_action": {
                "decision": "compact",
                "newly_compacted_step_ids": [1, 2],
                "compacted_step_ids": [1, 2],
                "reason": "Fold early steps 1-2",
            },
        }
        return snap

    mem.backend.push = push_initial_compact_1_2
    # Build 6 steps where Steps 3-5 have large CJK raw tool outputs that would overflow a tight 5200-token wire cap
    msgs = [
        {"role": "system", "content": "You are a research assistant."},
        {"role": "user", "content": "对比各激光雷达厂商参数表。", "bcg_origin": "user"},
    ]
    for s_idx in range(1, 7):
        msgs.append({
            "role": "assistant",
            "content": f"第{s_idx}步检索分析。",
            "tool_calls": [{"id": f"tc{s_idx}", "type": "function", "function": {"name": "web_fetch", "arguments": "{}"}}],
        })
        payload = ("厂商技术规格与多维参数详细对比表格数据行内容。" * 180) if s_idx in {3, 4, 5} else f"简短结果 {s_idx}。"
        msgs.append({"role": "tool", "tool_call_id": f"tc{s_idx}", "name": "web_fetch", "content": payload})

    # Also verify non-monotonic floor recovery: even if compaction_omit_through was previously > 0,
    # semantic_targeted re-evaluates from floor=0 and folds raw steps 3-5 before omitting Steps 1-2 <belief_graph>.
    mem.compaction_omit_through = 2
    wire_msgs, win = await mem.prepare_window(
        msgs, tail=[], tools=None, limits=WindowLimits(max_input=5200, default_output=512), max_tokens=512
    )
    assert win is not None
    await mem.finish_window(win)

    assert win.floor == 0
    assert mem.compaction_omit_through == 0
    assert {1, 2}.issubset(mem._targeted_compacted_steps)
    assert len(mem._targeted_compacted_steps) > 2  # oversized raw steps 3..5 folded automatically
    joined_wire = "\n".join(str(m.get("content") or "") for m in wire_msgs)
    assert "## Step 1\n" in joined_wire and "## Step 2\n" in joined_wire


def test_dual_axis_source_dossier_span_consolidation_fidelity() -> None:
    """Verify Dual-Axis Source-Dossier consolidation: cohesive #### [Sx] dossiers in reading order,
    redundant per-bullet [Sx] tag stripping, direct [unfetched URL: ...] search lead preservation,
    opaque Google redirect stripping, true cross-step paraphrase collapse across supplements edges,
    tentative early-guess filtering, number-safe time-series retention, and zero max_facts cap.
    """
    from workflows.stateful_react_agent.bcg.routes import _render_consolidated_span_block

    nodes: dict[int, dict] = {
        1: {"id": 1, "role": "user", "task_role": "task", "belief": "Analyze lithium supply & fiscal subsidies 2019-2023."},
        # Step 1: initial search (clean unfetched URL + opaque google redirect URL) + fetch S1 + dead-end paywall fetch
        10: {"id": 10, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_search",
             "tool_call_id": "tc_s1", "tool_arguments": {"query": "global lithium carbonate output 2019 2021 USGS"},
             "belief": 'web_search "global lithium carbonate output 2019 2021 USGS"'},
        11: {"id": 11, "role": "tool", "task_role": "evidence", "tool_name": "web_search", "tool_call_id": "tc_s1",
             "source_url": "https://trade-assoc.example.org/li-2021-report.pdf",
             "belief": "Preliminary trade association estimate put 2021 global lithium output at 410 kt LCE."},
        16: {"id": 16, "role": "tool", "task_role": "evidence", "tool_name": "web_search", "tool_call_id": "tc_s1",
             "source_url": "https://www.google.com/goto?url=CAESsQEBxCJF14PM6p&gsessionid=abc123",
             "belief": "Brine evaporation ponds in Atacama face water-table permitting caps."},
        17: {"id": 17, "role": "assistant", "task_role": "conclusion", "stance": "possible", "confidence": 0.42,
             "belief": "The assistant speculates that output might possibly be around 400 kt."},
        12: {"id": 12, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch",
             "tool_call_id": "tc_f1", "tool_arguments": {"url": "https://pubs.usgs.gov/mcs2023.pdf"},
             "belief": 'web_fetch "https://pubs.usgs.gov/mcs2023.pdf"'},
        13: {"id": 13, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch", "tool_call_id": "tc_f1",
             "source_cache": {"source_id": "S1", "title": "USGS Mineral Commodity Summaries 2023", "url": "https://pubs.usgs.gov/mcs2023.pdf", "total_lines": 320},
             "entities": ["USGS", "Lithium Carbonate"],
             "belief": "In 2019, global lithium carbonate output reached 310 kt LCE [S1 https://pubs.usgs.gov/mcs2023.pdf]."},
        14: {"id": 14, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch",
             "tool_call_id": "tc_dead", "tool_arguments": {"url": "https://paywall.market.example/report"},
             "belief": 'web_fetch "https://paywall.market.example/report"'},
        15: {"id": 15, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch", "tool_call_id": "tc_dead",
             "belief": "[BLOCKED] Source is unavailable for this task."},
        # Step 2: read_source S1 -> 2021 row (shares 85% words with B13, differs ONLY in numbers 2021 & 490!)
        # + exact cross-step paraphrase B22 linked by a supplements edge (must still collapse!) + corroboration from S2
        20: {"id": 20, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "read_source",
             "tool_call_id": "tc_r1", "tool_arguments": {"source_id": "S1", "start_line": 40, "end_line": 120},
             "belief": "read_source S1 L40-120"},
        21: {"id": 21, "role": "tool", "task_role": "evidence", "tool_name": "read_source", "tool_call_id": "tc_r1",
             "source_cache": {"source_id": "S1", "url": "https://pubs.usgs.gov/mcs2023.pdf"},
             "entities": ["USGS", "Lithium Carbonate"],
             "belief": "In 2021, global lithium carbonate output reached 490 kt LCE [S1 https://pubs.usgs.gov/mcs2023.pdf]."},
        22: {"id": 22, "role": "tool", "task_role": "evidence", "tool_name": "read_source", "tool_call_id": "tc_r1",
             "source_cache": {"source_id": "S1", "url": "https://pubs.usgs.gov/mcs2023.pdf"},
             "entities": ["USGS", "Lithium Carbonate"],
             "belief": "In 2019, global lithium carbonate output reached 310 kt LCE [S1 https://pubs.usgs.gov/mcs2023.pdf]."},
        23: {"id": 23, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch",
             "tool_call_id": "tc_f2", "tool_arguments": {"url": "https://iea.org/critical-minerals-2023"},
             "belief": 'web_fetch "https://iea.org/critical-minerals-2023"'},
        24: {"id": 24, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch", "tool_call_id": "tc_f2",
             "source_cache": {"source_id": "S2", "title": "IEA Critical Minerals 2023", "url": "https://iea.org/critical-minerals-2023", "total_lines": 540},
             "entities": ["IEA", "Lithium Carbonate"],
             "belief": "IEA confirms brine-plus-spodumene refined supply hit 492 kt LCE in 2021 [S2 https://iea.org/critical-minerals-2023]."},
        # Step 3: S3 + cross-span contradiction against uncompacted Step 6 node B900 + Python table + Grounded Synthesis
        30: {"id": 30, "role": "assistant", "task_role": "conclusion", "stance": "confirmed", "confidence": 0.82,
             "entities": ["USGS", "IEA", "Lithium Carbonate"],
             "belief": "The assistant concludes that official USGS/IEA series establish a 58.1% expansion in global lithium supply from 2019 to 2021."},
        31: {"id": 31, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "web_fetch",
             "tool_call_id": "tc_f3", "tool_arguments": {"url": "https://mof.gov.cn/ev-subsidy-2022"},
             "belief": 'web_fetch "https://mof.gov.cn/ev-subsidy-2022"'},
        32: {"id": 32, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch", "tool_call_id": "tc_f3",
             "source_cache": {"source_id": "S3", "title": "MOF 2022 NEV Subsidy Circular", "url": "https://mof.gov.cn/ev-subsidy-2022", "total_lines": 180},
             "entities": ["NEV Subsidy", "MOF"],
             "belief": "MOF 2022 circular reduced central NEV purchase subsidy rates by 30% year-on-year [S3 https://mof.gov.cn/ev-subsidy-2022]."},
        33: {"id": 33, "role": "assistant", "extraction_method": "rule_tool_call", "tool_name": "run_python_code",
             "tool_call_id": "tc_py", "tool_arguments": {"code": "compute_cagr()"},
             "belief": 'run_python_code "compute_cagr()"'},
        34: {"id": 34, "role": "tool", "task_role": "evidence", "extraction_method": "rule_tool_result",
             "tool_name": "run_python_code", "tool_call_id": "tc_py",
             "entities": ["Lithium Carbonate"],
             "belief": "The run_python_code tool returned:\nYear | Output_kt | YoY\n2019 | 310.0 | -\n2021 | 490.0 | +58.1%"},
        900: {"id": 900, "role": "tool", "task_role": "evidence", "tool_name": "web_fetch",
              "belief": "Municipal pilot cities added a local 10,000 RMB replacement voucher offsetting central phase-out."},
    }
    step4_ids: list[int] = []
    for k in range(105):
        nid = 100 + k
        nodes[nid] = {
            "id": nid,
            "role": "tool",
            "task_role": "evidence",
            "extraction_method": "compact_llm_body_result",
            "tool_name": "read_source",
            "source_cache": {"source_id": "S3", "url": "https://mof.gov.cn/ev-subsidy-2022"},
            "entities": ["NEV Subsidy"],
            "belief": f"Prefecture_{k} disbursed {120 + k * 3.5:.1f} million RMB in 2022 NEV settlement batch {k + 1} [S3 https://mof.gov.cn/ev-subsidy-2022].",
        }
        step4_ids.append(nid)

    grouped = {
        1: [10, 11, 12, 13, 14, 15, 16, 17],
        2: [20, 21, 22, 23, 24],
        3: [30, 31, 32, 33, 34],
        4: step4_ids,
        6: [900],
    }
    node_steps = {nid: s for s, nids in grouped.items() for nid in nids}
    rels = [
        {"id": 1, "from_id": 21, "to_id": 11, "type": "contradicts", "note": "Official USGS final survey (490 kt, incl. brine/spodumene) revises preliminary trade estimate (410 kt)."},
        {"id": 2, "from_id": 24, "to_id": 21, "type": "supplements", "note": "Independent IEA refining balance corroborates ~490 kt."},
        {"id": 6, "from_id": 22, "to_id": 13, "type": "supplements", "note": "Repeated 2019 figure across read_source window."},
        {"id": 3, "from_id": 30, "to_id": 13, "type": "depends_on", "note": "2019 baseline"},
        {"id": 4, "from_id": 30, "to_id": 21, "type": "depends_on", "note": "2021 endpoint"},
        {"id": 5, "from_id": 32, "to_id": 900, "type": "contradicts", "note": "Central subsidy cut vs local municipal voucher offset"},
    ]
    snapshot = {
        "nodes": list(nodes.values()),
        "relations": rels,
        "task_state": {
            "version": 4,
            "organized": {
                "version": 1,
                "deliverables": [
                    {"item": "Global Lithium Output Trajectory (2019–2021)", "status": "strong", "evidence_ids": [13, 21]},
                    {"item": "Fiscal NEV Subsidy Phase-Out & Regional Settlements", "status": "partial", "evidence_ids": [32]},
                ],
            },
        },
    }

    block, kept_nids, kept_rids, absorbed_nids = _render_consolidated_span_block(
        [1, 2, 3, 4],
        grouped,
        nodes,
        rels,
        snapshot,
        node_steps=node_steps,
    )

    assert block.startswith("<belief_graph>\n## Steps 1–4 (Consolidated Source Dossiers & Evidence)\n")
    # Orthogonal Source-Dossier headers (one URL & title per Sx dossier, zero redundant [S3] tag spam on 105 rows!)
    assert "### Primary Source Dossiers" in block
    assert "#### [S1] USGS Mineral Commodity Summaries 2023 — https://pubs.usgs.gov/mcs2023.pdf (320 lines; fetched, read L40-120)" in block
    assert "#### [S3] MOF 2022 NEV Subsidy Circular — https://mof.gov.cn/ev-subsidy-2022 (180 lines; fetched)" in block
    assert block.count("https://pubs.usgs.gov/mcs2023.pdf") == 1
    assert block.count("https://mof.gov.cn/ev-subsidy-2022") == 1
    assert "[S3]" not in block.split("#### [S3]")[1].split("### ")[0]  # zero redundant [S3] on 106 S3 rows!
    # Number-safe time series: BOTH 2019/310 kt [B13] AND 2021/490 kt [B21] survive; exact paraphrase [B22] collapses even with supplements edge!
    assert 13 in kept_nids and 21 in kept_nids
    assert 22 not in kept_nids and 22 in absorbed_nids
    # Tentative Step-1 speculation [B17] (stance='possible') is filtered out; grounded Step-3 [B30] survives!
    assert 17 not in kept_nids and "[B17]" not in block
    assert "[B30] [Synthesis, Step 3] Official USGS/IEA series establish a 58.1% expansion" in block
    assert "depends_on [B13] (in [S1]): 2019 baseline" in block
    # Cross-source corroboration tag on [B21] from [S2]
    assert "corroborated by [S2]" in block
    # Zero hard cap: all 105 prefecture rows survive 100%!
    assert all((100 + k) in kept_nids for k in range(105))
    assert "Prefecture_0 disbursed 120.0 million RMB" in block
    assert "Prefecture_104 disbursed 484.0 million RMB" in block
    # Direct unfetched search lead URL preserved, while opaque google.com/goto redirect wrapper is stripped!
    assert "### Search Findings & Unfetched Primary Leads" in block
    assert "[unfetched URL: https://trade-assoc.example.org/li-2021-report.pdf]" in block
    assert "google.com/goto" not in block
    # Explicit intra-span & cross-span contradictions + multiline calculation table + Retrieval & Dead-End Ledger
    assert "- ⚠ Contradiction ([B21] (in [S1]) vs [B11] (Step 1)): Official USGS final survey" in block
    assert 'contradicts [B900] (Step 6): Central subsidy cut vs local municipal voucher offset — vs [B900]: "Municipal pilot cities added a local 10,000 RMB' in block
    assert "### Verbatim Calculations & Quantitative Outputs" in block
    assert "Year | Output_kt | YoY\n  2019 | 310.0 | -\n  2021 | 490.0 | +58.1%" in block
    assert "### Retrieval & Dead-End Ledger (Steps 1–4 — already executed, do not repeat)" in block
    assert '"global lithium carbonate output 2019 2021 USGS"' in block
    assert 'web_fetch "https://paywall.market.example/report" (blocked)' in block
    assert {1, 2, 3, 4, 5}.issubset(set(kept_rids))


@pytest.mark.asyncio
async def test_consolidated_span_supports_step_granular_window_floor_trimming(tmp_path) -> None:
    """When all foldable steps are already consolidated in one span (Steps 1–7) and an extreme
    wire budget forces omitting oldest compacted steps, WindowRequest trims step-by-step from
    the front of the span (e.g., Steps 3–7) rather than dropping the entire 1–7 span at once.
    """
    from workflows.stateful_react_agent.bcg.window import WindowLimits

    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=50000)
    orig_push = mem.backend.push

    async def push_all_folded(problem_id: str, turns: list[dict[str, str]]) -> dict:
        snap = await orig_push(problem_id, turns)
        for n in snap["nodes"]:
            if n.get("role") == "tool":
                n["belief"] = f"Unique quantitative cohort_{n['id']} benchmark result = {n['id'] * 17}.4 units. " + ("detail_token " * 55)
        tool_nids = [n["id"] for n in snap["nodes"] if n.get("role") == "tool"]
        snap.setdefault("task_state", {})["organized"] = {
            "version": 1,
            "as_of_node_id": 999,
            "assistant_turns": 8,
            "deliverables": [{"item": "Cohort metrics", "status": "partial", "evidence_ids": tool_nids[-2:]}],
            "memory_action": {
                "decision": "compact",
                "newly_compacted_step_ids": [1, 2, 3, 4, 5, 6, 7],
                "compacted_step_ids": [1, 2, 3, 4, 5, 6, 7],
                "reason": "Fold 1..7",
            },
        }
        return snap

    mem.backend.push = push_all_folded
    h8 = history(8)
    # Full unfiltered projection has 7 discrete immutable step blocks (Steps 1..7)
    full_proj = await mem.prepare(h8)
    full_bg = [str(m.get("content") or "") for m in full_proj if str(m.get("content") or "").startswith("<belief_graph>")]
    assert len(full_bg) == 7 and "## Step 1" in full_bg[0] and "## Step 7" in full_bg[-1]
    untrimmed_Msgs, untrimmed_win = await mem.prepare_window(
        h8, tail=[], tools=None, limits=WindowLimits(max_input=50000, default_output=256), max_tokens=256
    )
    assert untrimmed_win is not None and untrimmed_win.floor == 0
    # Choose a tight cap slightly below untrimmed_win.tokens so 1..3 steps trim off the front, keeping the suffix blocks!
    tight_cap = untrimmed_win.tokens - 250
    wire_msgs, tight_win = await mem.prepare_window(
        h8, tail=[], tools=None, limits=WindowLimits(max_input=tight_cap, default_output=256), max_tokens=256
    )
    assert tight_win is not None
    assert 0 < tight_win.floor < 7
    wire_bg = [str(m.get("content") or "") for m in wire_msgs if str(m.get("content") or "").startswith("<belief_graph>")]
    expected_start = tight_win.floor + 1
    assert len(wire_bg) == 7 - tight_win.floor
    assert f"## Step {expected_start}" in wire_bg[0] and "## Step 7" in wire_bg[-1]


@pytest.mark.asyncio
async def test_bcg_epistemic_finalization_audit_direct_revision_and_tool_resumption(tmp_path) -> None:
    """Verify BCGObserver one-shot Epistemic Finalization Audit across Path B (direct upgraded final
    response with zero extra graph ingestion), Path A (targeted tool resumption preserving strict
    prefix monotonicity), and truncation-continuation exclusion.
    """
    import dataclasses
    from frontier_agent.core.loop_types import TurnContext
    from workflows.stateful_react_agent.bcg.runtime import BCGObserver

    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=50000)
    mem.settings = dataclasses.replace(mem.settings, epistemic_finalization_audit=True)
    push_calls: list[list[dict[str, str]]] = []
    orig_push = mem.backend.push

    async def tracked_push(problem_id: str, turns: list[dict[str, str]]) -> dict:
        push_calls.append(list(turns))
        snap = await orig_push(problem_id, turns)
        tool_nids = [n["id"] for n in snap["nodes"] if n.get("role") == "tool"]
        call_nids = [n["id"] for n in snap["nodes"] if n.get("extraction_method") == "rule_tool_call"]
        if len(tool_nids) >= 3:
            # Attach S1 (inspected, uncited), S2 (truncated preview unread), and unreflected 11/16/2022 figure
            snap["nodes"][0]["extraction_method"] = snap["nodes"][0].get("extraction_method")
            for k, tnid in enumerate(tool_nids[:3]):
                for n in snap["nodes"]:
                    if n["id"] == tnid:
                        if k == 0:
                            n["belief"] = "Artemis I launched on 11/16/2022 and arrived on 11/21/2022."
                            n["source_cache"] = {
                                "source_id": "S1",
                                "url": "https://www.nasa.gov/artemis-1-report",
                                "total_lines": 140,
                                "preview_truncated": True,
                            }
                        elif k == 1:
                            n["tool_name"] = "read_source"
                            n["belief"] = "Read lines 1-80 of S1 confirming Orion heat-shield telemetry."
                            n["source_cache"] = {
                                "source_id": "S1",
                                "url": "https://www.nasa.gov/artemis-1-report",
                                "tool_name": "read_source",
                            }
                        else:
                            n["belief"] = "Preview of CNSA Chang'e-8 lunar south pole station roadmap."
                            n["source_cache"] = {
                                "source_id": "S2",
                                "url": "https://www.cnsa.gov.cn/change8-plan",
                                "total_lines": 220,
                                "preview_truncated": True,
                            }
            asst_nids = [n["id"] for n in snap["nodes"] if n.get("role") == "assistant"]
            if asst_nids:
                for n in snap["nodes"]:
                    if n["id"] == asst_nids[0]:
                        n["extraction_method"] = "rule_tool_call"
                        n["belief"] = 'read_source(source_id="S1", start_line=1, max_lines=80)'
            snap["relations"] = [
                {
                    "id": 1,
                    "from_id": tool_nids[0],
                    "to_id": tool_nids[2],
                    "type": "contradicts",
                    "note": "Timeline discrepancy on south-pole base readiness",
                }
            ]
            snap.setdefault("task_state", {})["organized"] = {
                "version": 1,
                "as_of_node_id": 999,
                "assistant_turns": 4,
                "deliverables": [
                    {
                        "item": "Compare Artemis and Chang'e timelines",
                        "status": "partial",
                        "missing_detail": "Verify Chang'e-8 landing site in S2",
                        "evidence_ids": [tool_nids[0], tool_nids[2]],
                    }
                ],
                "backbone_finding_ids": [tool_nids[0]],
                "memory_action": {
                    "decision": "compact",
                    "newly_compacted_step_ids": [1, 2],
                    "compacted_step_ids": [1, 2],
                    "reason": "Fold early search steps",
                },
            }
        return snap

    mem.backend.push = tracked_push
    observer = BCGObserver(mem)

    msgs = history(4)
    meta: dict[str, object] = {}
    ctx_pre = TurnContext(
        turn=4, max_turns=20, task_id="t1", role_id="main",
        ai_text="", thinking="", tool_calls=[], messages=msgs, usage=None, metadata=meta,
    )
    await observer.on_before_llm(ctx_pre)
    pushes_before_draft = len(push_calls)
    assert pushes_before_draft >= 1

    # 1. Truncation safety: finish_reason="length" must NEVER trigger epistemic audit
    draft_txt = "Comprehensive first draft covering lunar exploration programs in detail. " * 4
    msgs_trunc = [*msgs, {"role": "assistant", "content": draft_txt}]
    ctx_len = TurnContext(
        turn=5, max_turns=20, task_id="t1", role_id="main",
        ai_text=draft_txt, thinking="", tool_calls=[], messages=msgs_trunc,
        usage={"prompt_tokens": 12000}, metadata=meta, finish_reason="length",
    )
    assert await observer.on_llm_response(ctx_len) is None

    # 2. First normal tool-free draft triggers <bcg_finalization_audit> with graph-grounded diff signals
    msgs_draft = [*msgs, {"role": "assistant", "content": draft_txt}]
    ctx_draft = TurnContext(
        turn=5, max_turns=20, task_id="t1", role_id="main",
        ai_text=draft_txt, thinking="", tool_calls=[], messages=msgs_draft,
        usage={"prompt_tokens": 12000}, metadata=meta, finish_reason="stop",
    )
    interv = await observer.on_llm_response(ctx_draft)
    assert interv is not None and interv.continue_to_next_turn is True
    assert len(interv.inject_messages) == 1
    audit_msg = interv.inject_messages[0]
    assert audit_msg.startswith("<bcg_finalization_audit>")
    assert "[partial] D1: Compare Artemis and Chang'e timelines" in audit_msg
    assert "S2 (220 lines," in audit_msg
    assert "https://www.nasa.gov/artemis-1-report" in audit_msg
    assert "11/16/2022" in audit_msg
    assert "contradicts" in audit_msg or "Timeline discrepancy" in audit_msg

    # Path B: prepare on [...msgs, draft, audit_nudge] makes ZERO backend.push calls and keeps <task_state> before draft
    msgs_after_audit = [*msgs_draft, {"role": "user", "content": audit_msg}]
    ctx_rev_pre = TurnContext(
        turn=5, max_turns=20, task_id="t1", role_id="main",
        ai_text="", thinking="", tool_calls=[], messages=msgs_after_audit, usage=None, metadata=meta,
    )
    await observer.on_before_llm(ctx_rev_pre)
    assert len(push_calls) == pushes_before_draft
    proj_rev = await mem.prepare(msgs_after_audit, record=False)
    ts_positions = [i for i, m in enumerate(proj_rev) if str(m.get("content") or "").startswith("<task_state>")]
    assert len(ts_positions) == 1
    assert ts_positions[0] == len(proj_rev) - 3  # right before (draft, <bcg_finalization_audit>)!

    # Second tool-free response finishes cleanly (one-shot audit returns None)
    upgraded_txt = draft_txt + "\nArtemis I launched 11/16/2022 (https://www.nasa.gov/artemis-1-report)."
    msgs_final = [*msgs_after_audit, {"role": "assistant", "content": upgraded_txt}]
    ctx_final = TurnContext(
        turn=5, max_turns=20, task_id="t1", role_id="main",
        ai_text=upgraded_txt, thinking="", tool_calls=[], messages=msgs_final,
        usage={"prompt_tokens": 13500}, metadata=meta, finish_reason="stop",
    )
    assert await observer.on_llm_response(ctx_final) is None

    # Path A: if instead of stopping directly, the agent issued a targeted tool call after <bcg_finalization_audit>,
    # backend.push receives strictly prefix-monotonic turns WITHOUT the superseded pre-audit draft!
    msgs_resumed = [
        *msgs_after_audit,
        {
            "role": "assistant",
            "content": "Reading S2 before finalizing.",
            "tool_calls": [{"id": "call_s2", "name": "read_source", "args": {"source_id": "S2"}}],
        },
        {"role": "tool", "tool_call_id": "call_s2", "content": "Chang'e-8 targets Leibnitz Beta plateau."},
    ]
    prev_ack_len = len(mem.acknowledged)
    await mem.prepare(msgs_resumed, record=False)
    assert len(push_calls) == pushes_before_draft + 1
    latest_turns = push_calls[-1]
    assert len(latest_turns) == 2  # strictly incremental delta (assistant tool_call + tool_result only)
    assert len(mem.acknowledged) == prev_ack_len + 2
    assert all(draft_txt not in t.get("content", "") for t in mem.acknowledged)
    assert any("Chang'e-8 targets Leibnitz Beta plateau." in t.get("content", "") for t in latest_turns)


def test_safety_valve_preserves_high_utilization_raw_context_when_organizer_holds() -> None:
    """Verify resolve_semantic_targeted_steps respects Organizer 'hold' at ~90-96% utilization
    (preventing premature wipeouts right before synthesis) and trims conservatively (~82-86%)
    only when est_tokens genuinely approaches/exceeds the physical limit (>97%).
    """
    from workflows.stateful_react_agent.bcg.routes import resolve_semantic_targeted_steps

    msgs: list[dict] = [{"role": "user", "content": "Audit.", "bcg_origin": "user"}]
    for idx in range(1, 9):
        cid = f"c{idx}"
        msgs.append(
            {
                "role": "assistant",
                "content": f"Step {idx}",
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "web_search", "arguments": "{}"}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"evidence token block {idx} " * 1450})

    # At ~49K..54K (< 97% of 57,344): Organizer 'hold' is respected with ZERO safety-valve wipeout!
    comp_hold, meta_hold = resolve_semantic_targeted_steps(
        msgs,
        {"task_state": {"organized": {"memory_action": {"decision": "hold", "compacted_step_ids": []}}}},
        current_compacted=set(),
        frozen_blocks={},
        input_limit=68_000,
        total_steps=8,
    )
    assert comp_hold == set()
    assert meta_hold["safety_valve_added_steps"] == []

    # When est_tokens exceeds 97% of 48,000, safety valve trims only enough non-tail steps to fit ~82-86%
    comp_fit, meta_fit = resolve_semantic_targeted_steps(
        msgs,
        {"task_state": {"organized": {"memory_action": {"decision": "hold", "compacted_step_ids": []}}}},
        current_compacted=set(),
        frozen_blocks={},
        input_limit=48_000,
        total_steps=8,
    )
    assert meta_fit["safety_valve_added_steps"]
    assert {6, 7, 8}.isdisjoint(comp_fit)
    assert meta_fit["est_tokens_after_resolve"] >= int(48_000 * 0.65)


def test_procedural_thought_pruning_and_compact_pointer_task_state() -> None:
    """Procedural meta-diary assistant thoughts are pruned from compacted step blocks, while
    <task_state> stays a compact pointer-and-synthesis map without duplicating [Bn] prose inline.
    """
    from bcg.construct.unified.task_state import render_task_state
    from workflows.stateful_react_agent.bcg.routes import _render_immutable_step_delta

    nodes = {
        1: {"id": 1, "role": "user", "task_role": "task", "belief": "Analyze fiscal rules.", "source": {"turn_id": 1}},
        10: {
            "id": 10,
            "role": "assistant",
            "task_role": "decision",
            "belief": "The assistant sets a research scope of using documents published before 2021.",
            "confidence": 0.60,
            "source": {"turn_id": 2},
        },
        11: {
            "id": 11,
            "role": "assistant",
            "task_role": "conclusion",
            "belief": "The assistant considers firsthand verification of primary sources essential for accurate citations.",
            "confidence": 0.60,
            "source": {"turn_id": 2},
        },
        12: {
            "id": 12,
            "role": "assistant",
            "task_role": "conclusion",
            "belief": "Norway separates net petroleum cash flows from annual budget spending through the GPFG.",
            "confidence": 0.78,
            "source": {"turn_id": 2},
        },
        13: {
            "id": 13,
            "role": "tool",
            "task_role": "evidence",
            "tool_name": "read_source",
            "extraction_method": "compact_llm_body_result",
            "source_cache": {"source_id": "S2", "url": "https://imf.org/2012.pdf"},
            "belief": "IMF 2012 defines Dutch disease as resource windfalls drawing factors away from non-resource tradables.",
            "confidence": 0.88,
            "source": {"turn_id": 3},
        },
        20: {
            "id": 20,
            "role": "tool",
            "task_role": "evidence",
            "tool_name": "read_source",
            "extraction_method": "compact_llm_body_result",
            "source_cache": {"source_id": "S5", "url": "https://regjeringen.no/2017.pdf"},
            "belief": "Norway lowered the GPFG expected real return guideline from 4 percent to 3 percent in 2017.",
            "confidence": 0.91,
            "source": {"turn_id": 19},
        },
    }
    block, kept_nids, _ = _render_immutable_step_delta(1, [10, 11, 12, 13], nodes, [], node_steps={10: 1, 11: 1, 12: 1, 13: 1})
    assert "[B10]" not in block and 10 not in kept_nids
    assert "[B11]" not in block and 11 not in kept_nids
    assert "[B12]" in block and "[B13]" in block

    snap = {
        "nodes": list(nodes.values()),
        "relations": [],
        "task_state": {
            "version": 2,
            "organized": {
                "version": 1,
                "as_of_node_id": 20,
                "assistant_turns": 10,
                "deliverables": [
                    {
                        "item": "Fiscal policy rules and Norway benchmark",
                        "status": "partial",
                        "evidence_ids": [13, 20],
                        "synthesis": "IMF rules frame Norway's 3% GPFG guideline [B13][B20].",
                        "missing_detail": "Verify 2019 mainland GDP share.",
                    }
                ],
                "next_explore": "Inspect S5 table 2.",
                "resolved_conflict_ids": [],
            },
        },
    }
    node_steps = {1: 0, 10: 1, 11: 1, 12: 1, 13: 1, 20: 10}
    ts_block, *_ = render_task_state(
        snap,
        None,
        already_visible_node_ids={12, 13, 20},
        current_step=10,
        node_steps=node_steps,
        compacted_step_ids={1, 2, 3, 4, 5, 6, 7, 8},
    )
    assert "Key compacted findings:" not in ts_block
    assert "Core evidence:" in ts_block
    assert "Cross-step findings by step:" in ts_block
    assert "Step 1 [B13->S2]" in ts_block
    assert "Step 10 (raw, S5)" in ts_block


def test_tool_result_reasoning_effort_decouples_from_assistant_graph_effort(tmp_path) -> None:
    """tool_results.reasoning_effort allows low reasoning on tool fact distillation while keeping assistant/edge extraction at none."""
    from bcg.config.schema import ToolResultSettings
    from bcg.construct.unified.stream import StreamOptions, StreamingBeliefBuilder

    trs = ToolResultSettings.model_validate({"semantic_extraction": True, "reasoning_effort": "low"})
    assert trs.reasoning_effort == "low"

    opt = StreamOptions(reasoning_effort="none")
    opt.apply_belief_graph_config({"tool_results": {"semantic_extraction": True, "reasoning_effort": "low"}})
    assert opt.reasoning_effort == "none"
    assert opt.tool_result_reasoning_effort == "low"

    builder = StreamingBeliefBuilder(
        client=object(),
        model="gpt-6-luna",
        item_id="test_item",
        out_dir=tmp_path,
        options=opt,
        max_tokens=8192,
    )
    assert builder.options.reasoning_effort == "none"
    assert builder._edge_reasoning_effort == "none"
    assert builder._tool_reasoning_effort == "low"
    assert builder._tool_max_tokens == 16384


@pytest.mark.asyncio
async def test_post_hoc_orphan_chunk_stitcher_recovers_mid_continuation_tool_prefix_without_stripping_tools(tmp_path) -> None:
    """BCGClient keeps wire tools intact (preserving 54K prefix cache), while BCGObserver stitches orphaned leading chunks."""
    from frontier_agent.core.llm import LLMResponse
    from workflows.stateful_react_agent.bcg.llm import BCGClient
    from workflows.stateful_react_agent.bcg.runtime import (
        AgentLoopResult,
        BCGObserver,
        stitch_orphaned_truncation_chunks,
    )

    class CaptureLLM:
        model = "gpt-6-luna"

        def __init__(self) -> None:
            self.seen_tools: list[object] = []

        async def chat(self, messages, *, tools=None, **kwargs):
            self.seen_tools.append(tools)
            return LLMResponse(content="continued tail")

    mem = _make_memory(tmp_path, "semantic_targeted", input_limit=49152)
    inner = CaptureLLM()
    client = BCGClient(inner, mem)
    tools = [
        {"type": "function", "function": {"name": "web_search"}},
        {"type": "function", "function": {"name": "read_source"}},
    ]
    chunk1 = (
        "# 1.0 M HCl 中碳钢有机缓蚀剂调研报告\n\n"
        + ("正文详细机理与对比数据段落。\n" * 60)
        + "2. M. T. Saeed 等，2020，*Carrot (Daucus Carota L.) Peels"
    )
    chunk2 = "as an Herbal Corrosion Inhibitor for Mild Steel in 1M HCl Solution*. *Modern Applied Science*, 14(2)."
    cont_nudge = (
        "[system reminder] Your previous reply hit the output token limit and was "
        "cut off mid-sentence. The partial text is above. Continue from exactly "
        "where it stopped — do not repeat what you already wrote, and do not start "
        "over. Be brief and reach a tool call or a complete answer this time."
    )
    cont_msgs = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Write report.", "bcg_origin": "user"},
        {"role": "assistant", "content": chunk1, "finish_reason": "length"},
        {"role": "user", "content": cont_nudge, "bcg_origin": "runtime_nudge"},
    ]
    # Wire tools stay intact on continuation so OpenAIResponsesClient prefix cache never breaks!
    await client.chat(cont_msgs, tools=tools)
    assert inner.seen_tools[-1] is not None and len(inner.seen_tools[-1]) == 2

    # Simulate T25: model makes 1 citation-check tool call mid-continuation, then resumes mid-sentence.
    full_msgs = [
        *cont_msgs,
        {
            "role": "assistant",
            "content": "",
            "finish_reason": "completed",
            "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "Source: https://example.org/paper"},
        {"role": "assistant", "content": chunk2, "finish_reason": "completed"},
    ]
    stitched = stitch_orphaned_truncation_chunks(full_msgs, chunk2, human_user_indices={1})
    assert "*Carrot (Daucus Carota L.) Peels as an Herbal Corrosion Inhibitor" in stitched
    assert stitched.startswith("# 1.0 M HCl 中碳钢有机缓蚀剂调研报告")
    assert len(stitched) == len(chunk1) + 1 + len(chunk2)

    # Full-report restart (new top-level `# ` H1 title) is NOT stitched onto the old draft.
    restart_tail = "# 1.0 M HCl 中碳钢有机缓蚀剂调研报告（重写完整版）\n\n全新完整正文。"
    restart_msgs = [*full_msgs[:-1], {"role": "assistant", "content": restart_tail, "finish_reason": "completed"}]
    assert stitch_orphaned_truncation_chunks(restart_msgs, restart_tail, human_user_indices={1}) == restart_tail

    # BCGObserver.on_loop_end rescues result.final_content automatically.
    obs = BCGObserver(mem)
    loop_res = AgentLoopResult(
        messages=full_msgs,
        final_content=chunk2,
        turns_used=3,
        tool_calls_count=1,
        stopped_by="no_tool",
        metadata={},
    )
    await obs.on_loop_end(loop_res)
    assert loop_res.final_content == stitched


def test_epistemic_signals_protect_local_computation_and_asymmetric_high_vs_older_low_conflicts() -> None:
    """Healthy run_python_code outputs are never labeled unbacked assistant guesses, and newer high-conf sources aren't tainted by older low-conf snippets."""
    from bcg.construct.unified.task_state import compute_epistemic_signals, render_task_state

    nodes = {
        1: {"id": 1, "role": "user", "task_role": "task", "belief": "Analyze VIX series and Pelton head bounds."},
        2: {"id": 2, "role": "tool", "task_role": "evidence", "tool_name": "web_search",
            "belief": "Early snippet says Pelton head is 50-100 m.", "confidence": 0.36, "source_host": "weakblog.example"},
        3: {"id": 3, "role": "tool", "task_role": "evidence", "tool_name": "read_source",
            "belief": "Official turbine manual specifies Pelton head range 150-2,000 m. [S2]",
            "confidence": 0.84, "source_host": "energy.gov", "source_category": "primary_official",
            "source_cache": {"source_id": "S2", "url": "https://energy.gov/turbines.pdf", "total_lines": 120}},
        4: {"id": 4, "role": "tool", "task_role": "evidence", "tool_name": "run_python_code",
            "extraction_method": "rule_tool_result",
            "belief": "The run_python_code tool returned: VIX N=2760 mean=18.023 SD=7.483 from /sources/S2.txt",
            "confidence": 0.33},
    }
    edges = {
        10: {"id": 10, "from_id": 3, "to_id": 2, "type": "contradicts", "note": "Official manual refutes early snippet"},
    }
    conflicts = [{"id": 10, "from_id": 3, "to_id": 2, "note": "Official manual refutes early snippet"}]
    signals, _ = compute_epistemic_signals(nodes, edges, conflicts)

    # Newer externally backed high-confidence node [B3] is NOT tainted by older low-confidence [B2], while [B2] IS tainted.
    assert signals[3]["tainted_by_conflicts"] == []
    assert signals[2]["tainted_by_conflicts"] == [10]

    # Healthy run_python_code output [B4] gets local_computation, medium tier, and >=1 source (never indep_src=0).
    assert signals[4]["source_category"] == "local_computation"
    assert signals[4]["tier"] == "medium"
    assert signals[4]["independent_sources"] >= 1

    snap = {
        "nodes": list(nodes.values()),
        "relations": list(edges.values()),
        "task_state": {
            "version": 2,
            "organized": {
                "version": 1,
                "as_of_node_id": 4,
                "assistant_turns": 4,
                "deliverables": [
                    {"item": "Pelton head & VIX stats", "status": "strong", "evidence_ids": [3, 4], "synthesis": "Verified [B3][B4]."}
                ],
                "verify_finding_ids": [4],
                "resolved_conflict_ids": [],
            },
        },
    }
    ts_txt, *_ = render_task_state(snap, None, already_visible_node_ids={2, 3, 4}, current_step=4, node_steps={2: 1, 3: 2, 4: 3})
    assert "[B3] (high confidence)" in ts_txt
    assert "Needs verification" not in ts_txt
    assert "assistant inference with no external source yet" not in ts_txt


def test_force_fold_priority_invariant_folds_recent_tail_before_dropping_belief_graph() -> None:
    """When WindowRequest hits floor > 0 (force_fold_excess_tokens > 0), resolve_semantic_targeted_steps folds older raw tail steps rather than dropping <belief_graph>."""
    from workflows.stateful_react_agent.bcg.routes import resolve_semantic_targeted_steps

    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task", "bcg_origin": "user"}]
    for s in range(1, 6):
        msgs.append({"role": "assistant", "content": f"Step {s}", "tool_calls": [{"id": f"c{s}", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{s}", "content": "X" * 32000})
    frozen = {1: {"content": "G" * 24000, "node_ids": [1], "relation_ids": []}, 2: {"content": "G" * 24000, "node_ids": [2], "relation_ids": []}}
    comp, meta = resolve_semantic_targeted_steps(
        msgs,
        {"task_state": {"organized": {"version": 1, "as_of_node_id": 10}}},
        current_compacted={1, 2},
        frozen_blocks=frozen,
        input_limit=30000,
        total_steps=5,
        overhead_tokens=2400,
        force_fold_excess_tokens=8000,
    )
    # Steps 3 and/or 4 (inside recent tail < total_steps=5) are folded so <belief_graph> Steps 1..2 aren't dropped; Step 5 stays raw.
    assert 3 in comp
    assert 5 not in comp
    assert 3 in meta["safety_valve_added_steps"]







