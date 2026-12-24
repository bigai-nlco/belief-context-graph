"""End-to-end integration tests for monotonic prefix graph construction and organization."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agent_core.runtime.loop.model_profile import HistoryPolicy, ModelProfile

from bcg.construct.unified.graph_builder import BeliefGraphBuilder
from bcg.construct.unified.online import SessionManager
from bcg.construct.unified.options import GraphBuildSettings
from frontier_agent.core.llm import LLMResponse
from frontier_agent.core.loop_types import LoopConfig, LoopPolicy
from frontier_agent.core.runtime.loop.agent_loop import run_agent_loop
from frontier_agent.core.tool import tool
from workflows.stateful_react_agent.bcg.llm import BCGClient
from workflows.stateful_react_agent.bcg.runtime import (
    BCGMemory,
    BCGObserver,
    BCGSettings,
    PreserveTranscriptPolicy,
)
from workflows.stateful_react_agent.bcg.window import WindowLimits


class FakeResponsesEndpoint:
    def __init__(self, *, hold_only: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.hold_only = hold_only

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        inp = kwargs.get("input") or []
        sys_txt = next((x.get("content", "") for x in inp if isinstance(x, dict) and x.get("role") == "system"), "")
        user_txts = [x.get("content", "") for x in inp if isinstance(x, dict) and x.get("role") == "user"]
        last_user = user_txts[-1] if user_txts else ""
        out_txt: str

        if "Belief Graph Step Extractor" in sys_txt:
            if "TARGET Step 1 " in last_user:
                payload = {
                    "step_intent": "Plan Subtask 1 (2021 land revenue share) and Subtask 2 (1998-2008 CAGR); start with budget search.",
                    "assistant_beliefs": [
                        {"belief": "Working hypothesis: 1998-2008 CAGR is around 34%.", "stance": "possible", "entities": ["CAGR"]}
                    ],
                    "evidence_beliefs": [
                        {
                            "call_index": 1,
                            "source_rank": 1,
                            "cited_source_id": None,
                            "belief": "China 2021 national general public budget revenue was 20,253.9 billion yuan.",
                            "stance": "probable",
                            "entities": ["China"],
                        }
                    ],
                }
            elif "TARGET Step 2 " in last_user:
                payload = {
                    "step_intent": "Advance Subtask 1 by fetching NBS 2021 official communique (S1) to verify 20,253.9B figure.",
                    "assistant_beliefs": [],
                    "evidence_beliefs": [
                        {
                            "call_index": 1,
                            "source_rank": None,
                            "cited_source_id": None,
                            "belief": "China's 2021 national general public budget revenue totaled 20,253.9 billion yuan.",
                            "stance": "confirmed",
                            "entities": ["China"],
                        }
                    ],
                }
            elif "TARGET Step 3 " in last_user:
                payload = {
                    "step_intent": "Compute exact 1998-2008 CAGR and 2021 land-revenue ratio in Python for Subtasks 1 and 2.",
                    "assistant_beliefs": [],
                    "evidence_beliefs": [
                        {
                            "call_index": 1,
                            "source_rank": None,
                            "cited_source_id": None,
                            "belief": "Using 1998=507B and 2008=9600B, the 1998-2008 CAGR is 34.19%.",
                            "stance": "confirmed",
                            "entities": ["CAGR"],
                        },
                        {
                            "call_index": 1,
                            "source_rank": None,
                            "cited_source_id": None,
                            "belief": "With 8,705.18B land revenue over 20,253.89B national budget, the ratio is 42.98%.",
                            "stance": "confirmed",
                            "entities": ["China"],
                        },
                    ],
                }
            else:
                payload = {
                    "step_intent": "Cross-check alternate budget tracker estimates before writing final report.",
                    "assistant_beliefs": [],
                    "evidence_beliefs": [
                        {
                            "call_index": 1,
                            "source_rank": 1,
                            "cited_source_id": None,
                            "belief": "An alternate tracker reports 2021 budget revenue at 19,100.0 billion yuan.",
                            "stance": "possible",
                            "entities": ["China"],
                        }
                    ],
                }
            out_txt = json.dumps(payload, ensure_ascii=False)
        elif "Belief Graph Linker" in sys_txt:
            h_part = last_user.split("## HISTORICAL_BELIEFS\n", 1)[1].split("\n\n## NEW_BELIEFS\n", 1)[0]
            n_part = last_user.split("## NEW_BELIEFS\n", 1)[1].split("\n\n## ACTIVE_CONFLICTS\n", 1)[0].split("\n\nIdentify", 1)[0]
            h_nodes = json.loads(h_part)
            n_nodes = json.loads(n_part)
            eqs = []
            rels = []
            for nn in n_nodes:
                if "totaled 20,253.9" in nn["belief"]:
                    for hn in h_nodes:
                        if "20,253.9" in hn["belief"] and hn["role"] == "tool":
                            eqs.append({
                                "new_id": nn["id"],
                                "target_id": hn["id"],
                                "merged_belief": "China 2021 national general public budget revenue was 20,253.9 billion yuan.",
                            })
                elif "34.19%" in nn["belief"]:
                    for hn in h_nodes:
                        if "34%" in hn["belief"] and hn["role"] == "assistant":
                            rels.append({"from": nn["id"], "to": hn["id"], "type": "supplements", "note": "verifies 34% CAGR"})
                elif "42.98%" in nn["belief"]:
                    for hn in h_nodes:
                        if "20,253.9" in hn["belief"] and hn["role"] == "tool":
                            rels.append({"from": nn["id"], "to": hn["id"], "type": "depends_on", "note": "uses 20,253.9B denominator"})
                elif "19,100.0" in nn["belief"]:
                    for hn in h_nodes:
                        if "20,253.9" in hn["belief"] and hn["role"] == "tool":
                            rels.append({"from": nn["id"], "to": hn["id"], "type": "contradicts", "note": "19,100B vs 20,253.9B"})
            out_txt = json.dumps({"equivalents": eqs, "relations": rels, "resolved_conflicts": []}, ensure_ascii=False)
        elif "Prefix Working-Memory Fold Judge" in sys_txt:
            if self.hold_only:
                payload = {"decision": "hold", "fold_upto_step": None, "reason": "Headroom comfortable; keep raw steps."}
            else:
                payload = {"decision": "fold", "fold_upto_step": 3, "reason": "Fold settled lookup & calculation Steps 1..3."}
            out_txt = json.dumps(payload, ensure_ascii=False)
        else:
            # Direct-Context Task State Organizer (emits raw <task_state>...</task_state> directly!)
            b_sec = last_user.split("### Beliefs\n", 1)[1].split("\n\nOutput ", 1)[0]
            b_rows = [
                (int(line.split("[B", 1)[1].split("]", 1)[0]), line)
                for line in b_sec.splitlines()
                if line.startswith("- [B")
            ]
            sub1_ids = [bid for bid, ln in b_rows if "20,253" in ln or "42.98%" in ln]
            sub2_ids = [bid for bid, ln in b_rows if "CAGR" in ln or "34" in ln]
            b_sub1 = ", ".join(f"[B{i}]" for i in sub1_ids) or f"[B{b_rows[0][0]}]"
            b_sub2 = ", ".join(f"[B{i}]" for i in sub2_ids) or f"[B{b_rows[-1][0]}]"
            out_txt = (
                "<task_state>\n"
                "## Folded Task State (Steps 1..3; continue with raw Step 4+ below)\n\n"
                "### 1. Sub-task Progress & I/O Ledger\n"
                "1. **2021 Land Revenue Ratio & General Budget Denominator**\n"
                f"   - Ready inputs: {b_sub1} (S1 preview_only unread; [B999] S99 phantom guard test)\n"
                "   - Needed inputs: Inspect full lines of S1 if breakdown is needed\n"
                "   - Pending outputs: Explain cross-budget scale ratio (42.98%) vs internal budget share in final report\n"
                "2. **1998-2008 Land Revenue CAGR**\n"
                f"   - Ready inputs: {b_sub2} (computed)\n"
                "   - Needed inputs: None (external inputs ready)\n"
                "   - Pending outputs: Present 1998-2008 34.19% CAGR derivation and sustainability analysis\n\n"
                "### 2. Ruled-Out Assumptions & Constraints\n"
                "- Land transfer revenue belongs to government-managed funds, not general public budget.\n\n"
                "### 3. Step 3 Handoff Focus\n"
                "- Cross-check alternate tracker figures before writing the complete Markdown report.\n"
                "</task_state>"
            )

        return SimpleNamespace(
            id="resp_test",
            status="completed",
            model="gpt-6-luna",
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text=out_txt)],
                )
            ],
            output_text=out_txt,
            usage=SimpleNamespace(
                input_tokens=1200,
                output_tokens=300,
                total_tokens=1500,
                output_tokens_details=SimpleNamespace(reasoning_tokens=120),
            ),
            incomplete_details=None,
        )


class FakeGraphOpenAI:
    def __init__(self, *, hold_only: bool = False) -> None:
        self.responses = FakeResponsesEndpoint(hold_only=hold_only)


class InProcessGraphBackend:
    """ASGI-free direct bridge to SessionManager using BeliefGraphBuilder."""

    def __init__(self, manager: SessionManager) -> None:
        self.manager = manager

    async def push(self, problem_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
        payload = [{**t, "problem_id": problem_id, "is_message_end": True, "is_trajectory_end": False} for t in turns]
        res = await asyncio.to_thread(self.manager.push_many, payload)
        return res["latest"][problem_id]

    async def get(self, problem_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.manager.get_graph, problem_id)

    async def select(self, problem_id: str, query: str, question: str, budget: int) -> dict[str, Any]:
        return {}

    async def close(self) -> None:
        return None


class ScriptedAgentLLM:
    model = "gpt-6-luna"

    def __init__(self) -> None:
        self.turn = 0
        self.seen_requests: list[list[dict[str, Any]]] = []

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.seen_requests.append(json.loads(json.dumps(messages)))
        self.turn += 1
        t = self.turn
        if t <= 6:
            cid = f"call_{t}"
            tname = "web_search" if t in (1, 4, 5, 6) else ("web_fetch" if t == 2 else "run_python_code")
            targs = (
                json.dumps({"q": f"budget query {t}"})
                if tname == "web_search"
                else (json.dumps({"url": "https://www.stats.gov.cn/2021.html"}) if t == 2 else json.dumps({"code": "print(8705.18/20253.89)"}))
            )
            blocks = [
                {
                    "type": "reasoning",
                    "id": f"rs_{t}",
                    "encrypted_content": f"ENC_STEP_{t}_SECRET",
                    "summary": [],
                },
                {
                    "type": "function_call",
                    "call_id": cid,
                    "name": tname,
                    "arguments": targs,
                },
            ]
            return LLMResponse(
                content=blocks,
                tool_calls=[{"id": cid, "type": "function", "function": {"name": tname, "arguments": targs}}],
                reasoning_content="",
                finish_reason="tool_calls",
                model=self.model,
                usage={"prompt_tokens": 4000 * t, "completion_tokens": 200, "total_tokens": 4000 * t + 200},
            )
        return LLMResponse(
            content=[{"type": "text", "text": "# Final Research Report\nComplete verified report."}],
            tool_calls=[],
            reasoning_content="",
            finish_reason="stop",
            model=self.model,
            usage={"prompt_tokens": 12000, "completion_tokens": 600, "total_tokens": 12600},
        )


@pytest.mark.asyncio
async def test_prefix_graph_end_to_end(tmp_path: Path) -> None:
    fake_openai = FakeGraphOpenAI()
    opts = GraphBuildSettings()
    opts.engine = "belief_v2"
    opts.task_state_enabled = True
    opts.task_state_organizer = {
        "enabled": True,
        "wakeup_mode": "periodic",
        "min_turns": 4,
        "interval_turns": 4,
        "reasoning_effort": "medium",
        "memory_control": True,
        "context_limit_tokens": 57344,
    }
    manager = SessionManager(
        output_root=tmp_path / "graphs",
        options=opts,
        client=fake_openai,
        model="gpt-6-luna",
        embedder=None,
    )
    backend = InProcessGraphBackend(manager)

    settings = BCGSettings(
        url="http://127.0.0.1:19999",
        retrieval="compaction",
        compaction_turns="all",
        recent_turns=2,
        task_state_enabled=True,
        compaction_route="prefix_graph",
        input_limit_tokens=57344,
        task_contract_placement="user",
    )
    memory = BCGMemory(settings, tmp_path / "bcg_state", "task_1", backend=backend, render_style="v1")
    observer = BCGObserver(memory)
    agent_llm = ScriptedAgentLLM()
    bcg_llm = BCGClient(agent_llm, memory, limits=WindowLimits(context=65536, max_input=57344, default_output=8192))

    @tool
    async def web_search(q: str) -> str:
        await asyncio.sleep(0.05)  # simulate real network tool window while background lag-1 runs
        if "4" in q:
            return "## Search Results\n[1] **Alt Tracker**\n2021 revenue 19,100.0B\nURL: https://alt.example.org/2021"
        return "## Search Results\n[1] **IMF China**\n2021 budget 20,253.9 billion yuan\nURL: https://dsbb.imf.org/chn"

    @tool
    async def web_fetch(url: str) -> str:
        await asyncio.sleep(0.05)
        return (
            f"Source: {url}\nSource ID: S1\nTitle: NBS 2021 Communique\n"
            "120 lines, 18000 characters; cached source.\nL1: National general public budget revenue 20,253.9 billion yuan."
        )

    @tool
    async def run_python_code(code: str) -> str:
        await asyncio.sleep(0.05)
        return "CAGR=34.19%, ratio=42.98%"

    retention = PreserveTranscriptPolicy()
    res = await run_agent_loop(
        system_prompt=(
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            "You only have access to the tools provided. You can use multiple tools per message, and will receive the results of those tools in the user's next response. You use tools step-by-step to accomplish a given task. \n"
            "# General Objective\n\n"
            "You accomplish a given task iteratively, breaking it down into clear steps and working through them methodically.\n\n"
            "Report benchmark contract: return complete Markdown report."
        ),
        user_message="Analyze China's land finance share in 2021 and 1998-2008 CAGR.",
        llm=bcg_llm,
        tools=[web_search, web_fetch, run_python_code, memory.recovery_tool()],
        config=LoopConfig(
            max_turns=10,
            compactor=retention,
            compaction_policy=retention,
            loop_policy=LoopPolicy(no_tool_behavior="stop"),
        ),
        model_profile=ModelProfile("gpt-6-luna", "openai", thinking_format="content_block"),
        history_policy=HistoryPolicy(thinking_in_history=True),
        observers=[observer],
    )
    await memory.flush_final(res.messages)
    await memory.close()

    assert "Final Research Report" in (res.final_content or "")

    # 1. Verify 1.5-turn lookahead encrypted_content reached the Step Extractor!
    extract_calls = [
        c for c in fake_openai.responses.calls
        if any("Belief Graph Step Extractor" in str(x.get("content", "")) for x in (c.get("input") or []) if isinstance(x, dict))
    ]
    assert len(extract_calls) == 5  # Steps 1..5 extracted during Steps 2..6; Step 6 NOT extracted on final report turn!
    first_ext_items = extract_calls[0]["input"]
    enc_items = [x for x in first_ext_items if isinstance(x, dict) and x.get("type") == "reasoning"]
    # Step 1 target reasoning + Step 2 lookahead reasoning both replayed with encrypted_content!
    assert [x.get("encrypted_content") for x in enc_items] == ["ENC_STEP_1_SECRET", "ENC_STEP_2_SECRET"]

    # 2. Verify equivalence merge + semantic edges + internal graph confidence construction preserved in snapshot
    snap = memory.snapshot
    substantive = [n for n in snap["nodes"] if n.get("extraction_method") != "rule_tool_call"]
    merged_budget = next(n for n in substantive if "20,253.9" in n["belief"])
    assert len(merged_budget["evidences_meta"]) == 2  # IMF search snippet + NBS S1 merged!
    assert merged_budget["stance"] == "confirmed"
    assert isinstance(merged_budget.get("confidence"), float) and merged_budget["confidence"] > 0.5
    assert "initial_confidence" in merged_budget and "factor_confidence" in merged_budget

    # 2b. Verify confidence & stance are 100% stripped from ALL downstream model inputs (Linker, TSG, Main Agent)
    linker_calls = [
        c for c in fake_openai.responses.calls
        if any("Belief Graph Linker" in str(x.get("content", "")) for x in (c.get("input") or []) if isinstance(x, dict))
    ]
    assert linker_calls
    for lc in linker_calls:
        lu = next(str(x.get("content", "")) for x in lc["input"] if isinstance(x, dict) and x.get("role") == "user")
        assert '"stance"' not in lu and '"confidence"' not in lu

    judge_calls = [
        c for c in fake_openai.responses.calls
        if any("Prefix Working-Memory Fold Judge" in str(x.get("content", "")) for x in (c.get("input") or []) if isinstance(x, dict))
    ]
    assert judge_calls
    for jc in judge_calls:
        ju = next(str(x.get("content", "")) for x in jc["input"] if isinstance(x, dict) and x.get("role") == "user")
        assert "## UNFOLDED STEP CATALOG & FOLDING LADDER" in ju
        assert "Plan Subtask 1" in ju  # step_intent surfaced from Step 1 encrypted_content!

    tsg_calls = [
        c for c in fake_openai.responses.calls
        if any("Task State Organizer for a multi-step research agent" in str(x.get("content", "")) for x in (c.get("input") or []) if isinstance(x, dict))
    ]
    assert len(tsg_calls) == 1  # Invoked ONLY when Fold Judge chose "fold"!
    for tc in tsg_calls:
        ts_sys = next(str(x.get("content", "")) for x in tc["input"] if isinstance(x, dict) and x.get("role") == "system")
        ts_usr = next(str(x.get("content", "")) for x in tc["input"] if isinstance(x, dict) and x.get("role") == "user")
        assert "confidence" not in ts_sys.lower()
        assert "stance=" not in ts_usr and "confidence" not in ts_usr.lower()
        assert "## NEWLY FOLDED AGENT REASONING & PLAN TRACE (Steps 1..3)" in ts_usr
        assert "form=primary_doc" in ts_usr and "form=computed" in ts_usr

    # 3. Verify Paired Frozen Prefix Layout & Byte-Frozen Prefix Cache across Turn 6 and Turn 7 (hold turn)
    # Before folding (Turns 1..4): zero <belief_graph> and zero <task_state> injected!
    for early_req in agent_llm.seen_requests[:4]:
        assert not any(
            isinstance(m, dict) and m.get("role") == "developer" and str(m.get("content", "")).startswith(("<belief_graph>", "<task_state>"))
            for m in early_req
        )

    req_turn6 = agent_llm.seen_requests[5]  # 0-based index 5 = Turn 6 (first turn after Fold Judge folded Steps 1..3)
    req_turn7 = agent_llm.seen_requests[6]  # 0-based index 6 = Turn 7 (final report turn; Step 5 ingested in bg, fold held at 3!)
    assert req_turn6[0]["role"] == "system" and "<memory_guide>" in req_turn6[0]["content"]
    assert "confidence" not in req_turn6[0]["content"].lower()
    assert req_turn6[1]["role"] == "user" and "Report benchmark contract:" in req_turn6[1]["content"]

    # Paired Prefix Block 1: <belief_graph> (pure epistemic beliefs clustered by the agent's sub-tasks; no duplicate cache ledger)
    assert req_turn6[2]["role"] == "developer" and req_turn6[2]["content"].startswith("<belief_graph>")
    assert "Steps 1..3" in req_turn6[2]["content"]
    assert "### 1. 2021 Land Revenue Ratio & General Budget Denominator" in req_turn6[2]["content"]
    assert "### 2. 1998-2008 Land Revenue CAGR" in req_turn6[2]["content"]
    assert "\n  - [B" in req_turn6[2]["content"]  # Standard nested Markdown list indentation (no custom arrow symbol)!
    assert "↳" not in req_turn6[2]["content"]
    assert "(evidence)" in req_turn6[2]["content"]
    assert "(computed, depends_on [B" in req_turn6[2]["content"] or "(computed, supplements [B" in req_turn6[2]["content"]
    assert "(thought)" in req_turn6[2]["content"]
    assert "snippet: https://dsbb.imf.org/chn)" in req_turn6[2]["content"]
    assert "· high" not in req_turn6[2]["content"] and "· medium" not in req_turn6[2]["content"] and "· low" not in req_turn6[2]["content"]
    assert "Cached S1" not in req_turn6[2]["content"]  # Cache ledger moved exclusively into <task_state> Section 4!

    # Paired Prefix Block 2: <task_state> (Organizer's direct prose + code-appended deterministic cache/dead-end ledger)
    assert req_turn6[3]["role"] == "developer" and req_turn6[3]["content"].startswith("<task_state>")
    assert "### 1. Sub-task Progress & I/O Ledger" in req_turn6[3]["content"]
    assert "[B999]" not in req_turn6[3]["content"] and "S99" not in req_turn6[3]["content"]  # Phantom IDs sanitized!
    assert "### Cached Documents & Failed Attempts Ledger (Steps 1..3, runtime-recorded)" in req_turn6[3]["content"]
    assert "Cached S1 (/sources/S1.txt, 120 lines, preview_only — unread): NBS 2021 Communique — https://www.stats.gov.cn/2021.html" in req_turn6[3]["content"]
    assert "confidence" not in req_turn6[3]["content"].lower()

    # Byte-frozen prefix guarantee: BOTH <belief_graph> and <task_state> are 100% byte-identical between Turn 6 and Turn 7!
    assert req_turn7[2]["role"] == "developer" and req_turn7[2]["content"] == req_turn6[2]["content"]
    assert req_turn7[3]["role"] == "developer" and req_turn7[3]["content"] == req_turn6[3]["content"]

    # Active raw tail on Turn 7: raw Steps 4, 5, and 6 retain verbatim encrypted_content right up to the tail (no tail <task_state>!)
    raw_assts = [m for m in req_turn7 if m["role"] == "assistant"]
    assert len(raw_assts) == 3
    assert [m["content"][0]["encrypted_content"] for m in raw_assts] == [
        "ENC_STEP_4_SECRET",
        "ENC_STEP_5_SECRET",
        "ENC_STEP_6_SECRET",
    ]
    assert req_turn7[-1]["role"] == "tool"  # Pure append-only tail!

    # 4. Verify multi-evidence bcg_recover on the merged belief node (zero confidence/stance in header)
    recovered = memory.recover(merged_budget["id"])
    assert "IMF China" in recovered
    assert "S1" in recovered and "/sources/S1.txt" in recovered
    assert "confidence=" not in recovered and "stance=" not in recovered


def test_fold_judge_hold_skips_task_state_organizer(tmp_path: Path) -> None:
    """When Fold Judge decides 'hold', Task State Organizer must NOT be called (0 tokens spent)."""
    fake_openai = FakeGraphOpenAI(hold_only=True)
    opts = GraphBuildSettings()
    opts.engine = "belief_v2"
    opts.task_state_enabled = True
    opts.task_state_organizer = {
        "enabled": True,
        "min_turns": 4,
        "interval_turns": 4,
        "reasoning_effort": "medium",
        "memory_control": True,
        "context_limit_tokens": 57344,
    }
    manager = SessionManager(
        output_root=tmp_path / "graphs_hold",
        options=opts,
        client=fake_openai,
        model="gpt-6-luna",
        embedder=None,
    )
    turns: list[dict[str, Any]] = [
        {"problem_id": "p_hold", "role": "user", "content": "Analyze China's land finance share in 2021.", "is_message_end": True, "is_trajectory_end": False},
    ]
    for s in range(1, 5):
        cid = f"c_{s}"
        turns.append({
            "problem_id": "p_hold",
            "role": "assistant",
            "content": f"<tool_call>{json.dumps({'id': cid, 'name': 'web_search', 'arguments': {'q': f'q{s}'}})}</tool_call>",
            "step_num": s,
            "is_message_end": True,
            "is_trajectory_end": False,
        })
        turns.append({
            "problem_id": "p_hold",
            "role": "tool",
            "content": f"<tool_result>{json.dumps({'tool_call_id': cid, 'name': 'web_search', 'content': '[1] **IMF**\\n2021 revenue\\nURL: https://dsbb.imf.org/chn', 'is_error': False})}</tool_result>",
            "step_num": s,
            "context_state": {
                "current_tokens": 18000 if s < 4 else 43000,
                "input_limit_tokens": 57344,
                "folded_upto_step": 0,
                "total_completed_steps": s,
                "upcoming_completed_steps": s + 1,
                "headroom_steps": 12.0 if s < 4 else 4.5,
            },
            "is_message_end": True,
            "is_trajectory_end": False,
        })
    for t in turns:
        snap = manager.push(t)

    judge_calls = [
        c for c in fake_openai.responses.calls
        if any("Prefix Working-Memory Fold Judge" in str(x.get("content", "")) for x in (c.get("input") or []) if isinstance(x, dict))
    ]
    org_calls = [
        c for c in fake_openai.responses.calls
        if any("Task State Organizer for a multi-step research agent" in str(x.get("content", "")) for x in (c.get("input") or []) if isinstance(x, dict))
    ]
    assert len(judge_calls) == 1
    assert len(org_calls) == 0
    assert snap["task_state"]["organized"]["fold_upto_step"] == 0


def test_sanitize_redirect_urls_and_merge_cleanup() -> None:
    from bcg.construct.unified.graph_builder import (
        merge_evidence_metas,
        normalize_doc_url,
        sanitize_citation_url,
    )

    opaque = "https://www.google.com/url?opi=89978449&q=CAEScwHEIkXX4JX_yP4GChUk8sYUS77U&sa=U"
    wrapped = "https://www.google.com/url?q=https://news.cgtn.com/news/2025-06-30/p.html&sa=U"
    assert sanitize_citation_url(opaque) == ""
    assert normalize_doc_url(opaque) == ""
    assert sanitize_citation_url(wrapped) == "https://news.cgtn.com/news/2025-06-30/p.html"

    merged = merge_evidence_metas(
        [{"kind": "search_snippet", "source_id": None, "url": opaque, "step": 2}],
        [{"kind": "cached_source", "source_id": "S11", "url": "https://news.cgtn.com/news/2025-06-30/p.html", "step": 5}],
    )
    assert len(merged) == 1 and merged[0]["source_id"] == "S11"


@pytest.mark.asyncio
async def test_nonblocking_async_background_during_ample_headroom(tmp_path: Path) -> None:
    import time

    class SlowBackend:
        def __init__(self) -> None:
            self.pushes = 0

        async def push(self, problem_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            await asyncio.sleep(0.15)
            self.pushes += 1
            return {"problem_id": problem_id, "engine": "belief_v2", "ingested_steps": max(0, self.pushes - 1), "nodes": [], "relations": []}

        async def get(self, problem_id: str) -> dict[str, Any] | None:
            return {"problem_id": problem_id, "engine": "belief_v2", "ingested_steps": max(0, self.pushes - 1), "nodes": [], "relations": []}

        async def select(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

        async def close(self) -> None:
            return None

    settings = BCGSettings(
        url="http://127.0.0.1:19999",
        retrieval="compaction",
        compaction_turns="all",
        recent_turns=2,
        task_state_enabled=True,
        compaction_route="prefix_graph",
        input_limit_tokens=57344,
        task_contract_placement="user",
    )
    backend = SlowBackend()
    memory = BCGMemory(settings, tmp_path / "nb_state", "nb_task", backend=backend, render_style="v1")
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "t1", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "r1"},
        {"role": "assistant", "content": "t2", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
    ]
    memory.launch_background_ingest(msgs)
    msgs_after_fast_tool = [*msgs, {"role": "tool", "tool_call_id": "c2", "content": "r2"}]
    t0 = time.monotonic()
    await memory.prepare(msgs_after_fast_tool)
    dt = time.monotonic() - t0
    # Must NOT block on the 300ms (init + step 1) SlowBackend push when headroom is ample!
    assert dt < 0.08
    assert memory.last_event.get("bg_async_nonblocking") is True
    await memory.flush_final([*msgs_after_fast_tool, {"role": "assistant", "content": "done"}])
    await memory.close()
    assert backend.pushes >= 2


def test_sanitize_and_parse_bold_io_bullets_and_ranges() -> None:
    from bcg.construct.unified.task_organizer import sanitize_and_parse_direct_task_state

    raw_md = """<task_state>
## 第一部分：子任务进展与输入/输出台账

1. **土地财政的财政规模与可持续性**
 - **已就绪输入：** [B3]、[B9]、[B57]–[B60] primary_doc: S1、S4 inspected
 - **还需要的输入：** 核实 [B78] 与 [B163] 端点差异
 - **还没完成的输出：** 报告 1998-2008 年均复合增长率与 2021 占比

## 第二部分：子任务进展与输入/输出台账

2. **增量模式的转型机制**
 - **已就绪输入：** [B19、B21–B23, B25] search_snippet only
 - **还需要的输入：** 无（外部输入已齐）
 - **还没完成的输出：** 说明利润税与改善型住房土地出让金机制

## 已排除假设与约束
- 不得混淆政府性基金预算与一般公共预算。

## Step 14 交接重点
- 继续核查端点差异后撰写完整报告。
</task_state>"""
    _clean, clusters, pruned = sanitize_and_parse_direct_task_state(
        raw_md + "\n<pruned_beliefs>[B19], [B900]</pruned_beliefs>",
        allowed_belief_ids={3, 9, 19, 21, 22, 23, 25, 57, 58, 59, 60, 78, 163, 900},
        allowed_sids={"S1", "S4"},
    )
    assert "<pruned_beliefs>" not in _clean  # Stripped from Main Agent wire text!
    assert pruned == [900]  # [B19] was cited in <task_state>, so deterministically protected from pruning!
    assert [c["title"] for c in clusters] == [
        "土地财政的财政规模与可持续性",
        "增量模式的转型机制",
    ]
    assert clusters[0]["belief_ids"] == [3, 9, 57, 58, 59, 60, 78, 163]
    assert clusters[1]["belief_ids"] == [19, 21, 22, 23, 25]


def test_physical_budget_zone_wakeup_tiers() -> None:
    from types import SimpleNamespace

    from bcg.construct.unified.task_organizer import should_wake_organizer

    def mk_builder(step: int, cur_tok: int, headroom: float, last_judged: int = 0) -> Any:
        nodes = {1: {"id": 1, "belief": "x", "created_step": 1}}
        return SimpleNamespace(
            options=SimpleNamespace(task_state_organizer={"enabled": True, "memory_control": True, "context_limit_tokens": 57344, "agent_max_output_tokens": 8192}),
            graph=SimpleNamespace(beliefs=nodes, task_state_organized=None),
            _step_counter=step,
            _last_judged_step=last_judged,
            _last_organized_step=0,
            _force_organize=False,
            _client_context_state={
                "current_tokens": cur_tok,
                "input_limit_tokens": 57344,
                "folded_upto_step": 0,
                "total_completed_steps": step,
                "upcoming_completed_steps": step + 1,
                "headroom_steps": headroom,
            },
        )

    # 1. Ample headroom (> 2 * 8192 = 16384 remaining and > 5 steps): silent even at Step 8
    assert should_wake_organizer(mk_builder(8, 35000, 8.0)) == (False, "below_proactive_zone")
    # 2. Entering proactive buffer (<= 16384 remaining, > 8192 remaining): wakes & rechecks every 2 steps
    assert should_wake_organizer(mk_builder(8, 42000, 4.5, last_judged=0)) == (True, "initial_proactive")
    assert should_wake_organizer(mk_builder(9, 43500, 4.0, last_judged=8)) == (False, "proactive_cooldown")
    assert should_wake_organizer(mk_builder(10, 45000, 3.5, last_judged=8)) == (True, "proactive_recheck")
    # 3. Entering emergency buffer (<= 8192 remaining): wakes immediately on very next step even during 1-step cooldown!
    assert should_wake_organizer(mk_builder(9, 50000, 2.2, last_judged=8)) == (True, "pressure_wakeup")


def test_thinking_blocks_serialization_and_token_estimation() -> None:
    """Verify real serialized trajectory messages (`content=""` + `thinking_blocks=[...]`) round-trip encrypted_content."""
    from workflows.stateful_react_agent.bcg.messages import _parse_history
    from workflows.stateful_react_agent.bcg.prefix_graph import (
        _estimate_msg_tokens,
        build_step_wire_turns,
        extract_native_assistant_blocks,
    )

    asst_s1 = {
        "role": "assistant",
        "content": "",
        "thinking_blocks": [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "A" * 2400, "summary": []},
            {"type": "function_call", "call_id": "call_1", "name": "read_source", "arguments": '{"source_id":"S3"}'},
        ],
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_source", "arguments": '{"source_id":"S3"}'}},
        ],
    }
    asst_s2 = {
        "role": "assistant",
        "content": "",
        "thinking_blocks": [
            {"type": "reasoning", "id": "rs_2", "encrypted_content": "B" * 1800, "summary": []},
        ],
        "tool_calls": [
            {"id": "call_2", "type": "function", "function": {"name": "read_source", "arguments": '{"source_id":"S7"}'}},
        ],
    }
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        asst_s1,
        {"role": "tool", "tool_call_id": "call_1", "content": "S3 content"},
        asst_s2,
    ]
    steps, active, *_ = _parse_history(msgs)
    assert len(steps) == 1 and active is not None
    wire_turns = build_step_wire_turns(1, steps[0], active.assistant)
    assert wire_turns[0]["native_blocks"][0]["encrypted_content"] == "A" * 2400
    assert wire_turns[1]["lookahead_blocks"][0]["encrypted_content"] == "B" * 1800
    assert wire_turns[1]["lookahead_blocks"][1]["type"] == "function_call"
    # Token estimator must account for the 2400-char encrypted reasoning block (~400 tokens)
    assert _estimate_msg_tokens(asst_s1) >= 400
    assert extract_native_assistant_blocks({"role": "assistant", "content": "plain"}) is None


def test_zero_arbitrary_truncations_and_conflict_reconciliation() -> None:
    """Verify: (1) full long questions/tool outputs/beliefs without arbitrary slicing, (2) same-doc merge recall,
    (3) Linker conflict reconciliation removing resolved conflicts from Unresolved Conflicts, and (4) lossless (S#) URL dedup.
    """
    from types import SimpleNamespace

    import numpy as np

    from bcg.construct.unified.graph_builder import (
        BeliefGraphBuilder,
        fit_step_tool_outputs_to_window,
        recall_historical_candidates,
    )
    from bcg.construct.unified.task_organizer import (
        build_fold_judge_user_prompt,
        build_tsg_organizer_direct_user_prompt,
    )
    from workflows.stateful_react_agent.bcg.prefix_graph import (
        render_deterministic_cache_and_deadends_section,
        render_merged_prefix_belief_graph,
    )

    # 1. Single-step 65,000-char primary document output stays 100% untruncated inside 57,344 window
    big_doc = "Primary clause detail. " * 2800  # ~64,400 chars (~15K tokens)
    kept = fit_step_tool_outputs_to_window([big_doc], wire_overhead_tokens=3000, context_limit_tokens=57344)
    assert kept == [big_doc]
    # Extreme 400,000-char single-step burst safely triggers physical window ceiling guard
    extreme_doc = "Extreme burst text. " * 20000
    guarded = fit_step_tool_outputs_to_window([extreme_doc], wire_overhead_tokens=3000, context_limit_tokens=57344)
    assert len(guarded[0]) < len(extreme_doc) and "truncated" in guarded[0]

    # 2. Same-document historical beliefs are NEVER capped at max_per_doc=3 during re-read deduplication
    class DummyEmbedder:
        def embed(self, texts: list[str]) -> Any:
            vecs = []
            for t in texts:
                idx = int(t.split("#")[-1]) if "#" in t else 0
                v = np.zeros(16, dtype=np.float32)
                v[idx % 16] = 1.0
                v[0] += 0.5
                vecs.append(v)
            return vecs

    hist_s3 = [
        {"id": i, "belief": f"S3 proposition #{i}", "evidences_meta": [{"kind": "cached_source", "source_id": "S3", "url": "https://ex.org/s3"}]}
        for i in range(1, 11)
    ]
    hist_other = [
        {"id": 100 + i, "belief": f"Other doc #{i}", "evidences_meta": [{"kind": "cached_source", "source_id": "S9", "url": "https://ex.org/s9"}]}
        for i in range(1, 35)
    ]
    new_s3 = [
        {"id": 200 + i, "belief": f"S3 proposition #{i}", "evidences_meta": [{"kind": "cached_source", "source_id": "S3", "url": "https://ex.org/s3"}]}
        for i in range(1, 9)
    ]
    recalled = recall_historical_candidates(new_s3, hist_s3 + hist_other, DummyEmbedder(), None, max_candidates=36, max_per_doc=4)
    recalled_s3_cnt = sum(1 for n in recalled if n["id"] <= 10)
    recalled_s9_cnt = sum(1 for n in recalled if n["id"] > 100)
    assert recalled_s3_cnt >= 8  # Same-doc S3 candidates NOT capped at 3 or 4!
    assert recalled_s9_cnt <= 4  # Cross-doc S9 candidates still diversified at max_per_doc=4!

    # 3. End-to-end conflict reconciliation + zero question/belief/90-node truncation + lossless (S#) URL dedup
    long_q = "Comprehensive multi-part research question with tail constraint. " * 140 + "FINAL_TAIL_MARKER_XYZ"
    assert len(long_q) > 9000

    class ReconcileFakeEndpoint:
        def __init__(self) -> None:
            self.step = 0

        def create(self, **kwargs: Any) -> Any:
            inp = kwargs.get("input") or []
            sys_txt = next((x.get("content", "") for x in inp if isinstance(x, dict) and x.get("role") == "system"), "")
            last_user = [x.get("content", "") for x in inp if isinstance(x, dict) and x.get("role") == "user"][-1]
            if "Belief Graph Step Extractor" in sys_txt:
                self.step += 1
                if self.step == 1:
                    p = {
                        "step_intent": "Read S1 and S2.",
                        "assistant_beliefs": [],
                        "evidence_beliefs": [
                            {"call_index": 1, "source_rank": None, "cited_source_id": None, "belief": "Passage A in S1 states Sentient beings are not identical to Buddha-nature as a fixed entity. " + ("detail " * 60) + "BELIEF_END_A", "stance": "confirmed", "entities": ["Jizang"]},
                            {"call_index": 2, "source_rank": None, "cited_source_id": None, "belief": "Passage B in S2 states Sentient beings are Buddha-nature to reject externalizing Buddha-nature.", "stance": "confirmed", "entities": ["Jizang"]},
                        ],
                    }
                else:
                    p = {
                        "step_intent": "Reconciled apparent contradiction between S1 and S2: S1 rejects fixed-entity identity while S2 rejects spatial separation.",
                        "assistant_beliefs": [
                            {"belief": "S1's rejection of equating sentient beings with Buddha-nature targets fixed-entity reification, whereas S2's statement targets externalizing Buddha-nature outside sentient beings; the two passages are complementary pedagogical layers.", "stance": "almost_certain", "entities": ["Jizang"]}
                        ],
                        "evidence_beliefs": [],
                    }
                out_txt = json.dumps(p, ensure_ascii=False)
            else:
                if "## ACTIVE_CONFLICTS" not in last_user:
                    n_nodes = json.loads(last_user.split("## NEW_BELIEFS\n", 1)[1].split("\n\nIdentify", 1)[0])
                    p = {
                        "equivalents": [],
                        "relations": [{"from": n_nodes[1]["id"], "to": n_nodes[0]["id"], "type": "contradicts", "note": "Apparent conflict on sentient beings vs Buddha-nature"}],
                        "resolved_conflicts": [],
                    }
                else:
                    ac = json.loads(last_user.split("## ACTIVE_CONFLICTS\n", 1)[1].split("\n\nIdentify", 1)[0])
                    n_nodes = json.loads(last_user.split("## NEW_BELIEFS\n", 1)[1].split("\n\n## ACTIVE_CONFLICTS", 1)[0])
                    p = {
                        "equivalents": [],
                        "relations": [{"from": n_nodes[0]["id"], "to": ac[0]["from"], "type": "depends_on", "note": "reconciles S1 and S2"}],
                        "resolved_conflicts": [{"relation_id": ac[0]["relation_id"], "resolved_by": n_nodes[0]["id"], "resolution": "Complementary non-reification vs non-separation contexts across S1 and S2"}],
                    }
                out_txt = json.dumps(p, ensure_ascii=False)
            return SimpleNamespace(
                id="r1", status="completed", model="gpt-6-luna",
                output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=out_txt)])],
                output_text=out_txt,
                usage=SimpleNamespace(input_tokens=500, output_tokens=200, total_tokens=700, output_tokens_details=SimpleNamespace(reasoning_tokens=50)),
                incomplete_details=None,
            )

    client = SimpleNamespace(responses=ReconcileFakeEndpoint())
    opts = GraphBuildSettings()
    opts.engine = "belief_v2"
    opts.task_state_enabled = True
    builder = BeliefGraphBuilder(client=client, model="gpt-6-luna", item_id="t_rec", options=opts)
    builder.ingest_turn("user", long_q)

    # Step 1 creates conflict between S1 and S2
    builder.ingest_turn(
        "assistant", "",
        turn_meta={
            "step_num": 1,
            "calls_list": [
                {"call_id": "c1", "name": "web_fetch", "arguments": {"url": "https://long.example.org/doc-s1-canonical-path"}},
                {"call_id": "c2", "name": "web_fetch", "arguments": {"url": "https://long.example.org/doc-s2-canonical-path"}},
            ],
        },
    )
    builder.ingest_turn(
        "tool", "",
        turn_meta={
            "step_num": 1,
            "tool_results_list": [
                {"tool_call_id": "c1", "name": "web_fetch", "content": "Source: https://long.example.org/doc-s1-canonical-path\nSource ID: S1\nTitle: Primary Treatise One\n100 lines, 5000 characters\nText A", "is_error": False},
                {"tool_call_id": "c2", "name": "web_fetch", "content": "Source: https://long.example.org/doc-s2-canonical-path\nSource ID: S2\nTitle: Primary Treatise Two\n100 lines, 5000 characters\nText B", "is_error": False},
            ],
        },
    )
    contras_s1 = [r for r in builder.graph.relations if r["type"] == "contradicts"]
    assert len(contras_s1) == 1 and not contras_s1[0].get("resolved")

    # Step 2 assistant reasoning reconciles the conflict
    builder.ingest_turn(
        "assistant", "",
        turn_meta={"step_num": 2, "calls_list": [{"call_id": "c3", "name": "read_source", "arguments": {"source_id": "S1"}}]},
    )
    builder.ingest_turn(
        "tool", "",
        turn_meta={
            "step_num": 2,
            "tool_results_list": [{"tool_call_id": "c3", "name": "read_source", "content": "Source: https://long.example.org/doc-s1-canonical-path\nSource ID: S1\nMore context", "is_error": False}],
            "context_state": {"current_tokens": 45000, "input_limit_tokens": 57344, "folded_upto_step": 0, "total_completed_steps": 2, "upcoming_completed_steps": 3, "headroom_steps": 3.0},
        },
    )
    assert contras_s1[0].get("resolved") is True

    # Add 95 extra substantive nodes (including >40 search snippets) to verify ZERO 84-node or 36-snippet truncation!
    for i in range(95):
        nid = builder.graph.allocate_id()
        builder.graph.add_belief({
            "id": nid, "node_type": "belief", "role": "tool",
            "belief": f"Search snippet proposition #{i}",
            "stance": "possible", "step": 1, "created_step": 1, "last_updated_step": 1,
            "evidences_meta": [{"kind": "search_snippet", "url": f"https://snip.example.org/{i}", "step": 1}],
            "evidence_ids": [],
        })

    j_prompt, _ = build_fold_judge_user_prompt(builder, None, limit_tokens=57344)
    o_prompt, _ = build_tsg_organizer_direct_user_prompt(builder, None, prev_fold=0, new_fold=2)
    assert "FINAL_TAIL_MARKER_XYZ" in j_prompt  # Full 9000+ char question preserved in Judge!
    assert "FINAL_TAIL_MARKER_XYZ" in o_prompt  # Full 9000+ char question preserved in Organizer!
    assert "BELIEF_END_A" in o_prompt  # Full >450 char belief preserved without 360-char truncation!
    assert "### Unresolved Conflicts" not in o_prompt
    assert "### Reconciled Discrepancies" in o_prompt
    assert "Search snippet proposition #94" in o_prompt  # All 98 beliefs shown without 84-node cap!

    snap = builder.graph.snapshot(extra=builder.extra_snapshot_fields())
    bg_md = render_merged_prefix_belief_graph(snap, fold_upto_step=2)
    ledger_md = render_deterministic_cache_and_deadends_section(snap, fold_upto_step=2)
    assert "### Unresolved Conflicts" not in bg_md  # Resolved conflict cleared from Unresolved Conflicts!
    assert "Search snippet proposition #94" in bg_md  # No >36 search_snippet deletion!
    assert "(S1)" in bg_md and "(S1 https://long.example.org/doc-s1-canonical-path)" not in bg_md  # Lossless (S1) URL dedup!
    assert "https://long.example.org/doc-s1-canonical-path" in ledger_md  # Full URL preserved in paired ledger!


def test_surgical_pruning_input_readiness_and_failed_attempts() -> None:
    """Verify: (1) intra-step duplicate merge, (2) URL-superseded search snippet projection filter,
    (3) meta-empty non-belief rejection, (4) pressure wakeup independent of input readiness, and
    (5) failed/zero-yield attempts surfaced to Task State Organizer.
    """
    from types import SimpleNamespace

    from bcg.construct.unified.graph_builder import BeliefGraphBuilder, is_meta_empty_non_belief
    from bcg.construct.unified.task_organizer import (
        are_all_subtask_external_inputs_ready,
        build_tsg_organizer_direct_user_prompt,
        should_wake_organizer,
    )
    from workflows.stateful_react_agent.bcg.prefix_graph import render_merged_prefix_belief_graph

    assert is_meta_empty_non_belief("无：该工具调用因超出单轮工具调用上限而跳过，没有返回可用研究证据。")
    assert is_meta_empty_non_belief("《续高僧传》卷十五所读页面没有提供吉藏生卒、个人传记或其佛性思想的可用证据。")
    assert is_meta_empty_non_belief("S4的检索结果未提供关于“两种常”的可用文本证据。")
    assert not is_meta_empty_non_belief("吉藏（549—623）是隋代三论宗集大成者。")

    # Input readiness remains observable independently of scheduling.
    ready_ts = """<task_state>
1. **背景**
- **已就绪输入**：[B1]
- **还需要的输入**：无（外部输入已齐）。
- **还没完成的输出**：写背景
2. **正见**
- **已就绪输入**：[B2]
- **还需要的输入**：无（外部输入已齐）。
- **还没完成的输出**：写正见
</task_state>"""
    unready_ts = ready_ts.replace("无（外部输入已齐）。", "核实 S3 原文", 1)
    assert are_all_subtask_external_inputs_ready(ready_ts) is True
    assert are_all_subtask_external_inputs_ready(unready_ts) is False

    def mk_builder(cur_tok: int, ts_md: str) -> Any:
        return SimpleNamespace(
            options=SimpleNamespace(task_state_organizer={"enabled": True, "memory_control": True, "context_limit_tokens": 57344, "agent_max_output_tokens": 8192}),
            graph=SimpleNamespace(
                beliefs={1: {"id": 1, "belief": "x", "created_step": 1}},
                task_state_organized={"fold_upto_step": 5, "task_state_markdown": ts_md},
            ),
            _step_counter=8,
            _last_judged_step=5,
            _last_organized_step=5,
            _force_organize=False,
            _client_context_state={
                "current_tokens": cur_tok,
                "input_limit_tokens": 57344,
                "folded_upto_step": 5,
                "total_completed_steps": 8,
                "upcoming_completed_steps": 9,
                "headroom_steps": 1.4,
            },
        )

    # The client handles the 95% valve. The server sees identical pressure in either state.
    for tokens in (51000, 55000):
        for md in (ready_ts, unready_ts):
            assert should_wake_organizer(mk_builder(tokens, md)) == (True, "pressure_wakeup")

    # Intra-step equivalence merge + URL-superseded snippet filter + failed attempts in Organizer prompt
    class IntraMergeEndpoint:
        def create(self, **kwargs: Any) -> Any:
            inp = kwargs["input"]
            sys_txt = next((x.get("content", "") for x in inp if isinstance(x, dict) and x.get("role") == "system"), "")
            last_u = [x.get("content", "") for x in inp if isinstance(x, dict) and x.get("role") == "user"][-1]
            if "Belief Graph Step Extractor" in sys_txt:
                p = {
                    "step_intent": "Parallel read of S1.",
                    "assistant_beliefs": [],
                    "evidence_beliefs": [
                        {"call_index": 1, "source_rank": None, "cited_source_id": None, "belief": "CAPS selects encoder presets per segment using DCT features.", "stance": "confirmed", "entities": ["CAPS"]},
                        {"call_index": 2, "source_rank": None, "cited_source_id": None, "belief": "CAPS predicts per-segment encoder presets from DCT energy features.", "stance": "confirmed", "entities": ["CAPS"]},
                        {"call_index": 2, "source_rank": None, "cited_source_id": None, "belief": "无：该工具调用因超出单轮工具调用上限而跳过，没有返回可用研究证据。", "stance": "possible", "entities": []},
                    ],
                }
            else:
                n_nodes = json.loads(last_u.split("## NEW_BELIEFS\n", 1)[1].split("\n\nIdentify", 1)[0])
                p = {
                    "equivalents": [
                        {"new_id": n_nodes[1]["id"], "target_id": n_nodes[0]["id"], "merged_belief": "CAPS predicts per-segment encoder presets using DCT energy features."}
                    ],
                    "relations": [],
                    "resolved_conflicts": [],
                }
            out_txt = json.dumps(p, ensure_ascii=False)
            return SimpleNamespace(
                id="r_intra", status="completed", model="gpt-6-luna",
                output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=out_txt)])],
                output_text=out_txt,
                usage=SimpleNamespace(input_tokens=300, output_tokens=150, total_tokens=450, output_tokens_details=SimpleNamespace(reasoning_tokens=30)),
                incomplete_details=None,
            )

    b = BeliefGraphBuilder(client=SimpleNamespace(responses=IntraMergeEndpoint()), model="gpt-6-luna", item_id="t_intra")
    b.ingest_turn("user", "Test video coding CAPS")
    b.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [
        {"call_id": "c1", "name": "find_in_source", "arguments": {"source_id": "S1"}},
        {"call_id": "c2", "name": "read_source", "arguments": {"source_id": "S1"}},
    ]})
    b.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [
        {"tool_call_id": "c1", "name": "find_in_source", "content": "Source: https://acm.org/caps\nSource ID: S1\nTitle: CAPS Paper\n50 lines, 2000 characters\nCAPS DCT", "is_error": False},
        {"tool_call_id": "c2", "name": "read_source", "content": "Source: https://acm.org/caps\nSource ID: S1\nTitle: CAPS Paper\n50 lines, 2000 characters\nCAPS DCT details", "is_error": False},
    ]})
    active_sub = [n for n in b.graph.active() if n.get("extraction_method") != "rule_tool_call"]
    assert len(active_sub) == 1  # Intra-step duplicate merged AND meta-empty non-belief rejected!

    # Add an old search_snippet from https://acm.org/caps (superseded by S1!) + a snippet with unique metric + a useful unfetched snippet + an off-topic pruned node + failed attempt
    sid_sup = b.graph.allocate_id()
    b.graph.add_belief({
        "id": sid_sup, "node_type": "belief", "role": "tool", "belief": "Search preview of CAPS paper using DCT.",
        "stance": "possible", "step": 1, "created_step": 1,
        "evidences_meta": [{"kind": "search_snippet", "url": "https://www.acm.org/caps?utm_source=x", "step": 1}],
        "evidence_ids": [],
    })
    sid_snip_num = b.graph.allocate_id()
    b.graph.add_belief({
        "id": sid_snip_num, "node_type": "belief", "role": "tool", "belief": "CAPS reduces encoding energy by 31.4% on UHD clips.",
        "stance": "possible", "step": 1, "created_step": 1,
        "evidences_meta": [{"kind": "search_snippet", "url": "https://www.acm.org/caps?utm_source=x", "step": 1}],
        "evidence_ids": [],
    })
    sid_keep = b.graph.allocate_id()
    b.graph.add_belief({
        "id": sid_keep, "node_type": "belief", "role": "tool", "belief": "COBIRAS combines instant encoding with dense bitrate slider.",
        "stance": "possible", "step": 1, "created_step": 1,
        "evidences_meta": [{"kind": "search_snippet", "url": "https://ieee.org/cobiras", "step": 1}],
        "evidence_ids": [],
    })
    sid_off = b.graph.allocate_id()
    b.graph.add_belief({
        "id": sid_off, "node_type": "belief", "role": "tool", "belief": "Shang dynasty oracle bones trivia.",
        "stance": "confirmed", "step": 1, "created_step": 1,
        "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://acm.org/caps", "step": 1}],
        "evidence_ids": [],
    })
    b.failed_attempts.append({"step": 1, "tool": "web_fetch", "target": "https://paywall.org/roman2016", "outcome": "http_403"})
    o_prompt, _ = build_tsg_organizer_direct_user_prompt(b, None, prev_fold=0, new_fold=1)
    assert "FAILED, BLOCKED & ZERO-YIELD RETRIEVAL ATTEMPTS" in o_prompt
    assert "https://paywall.org/roman2016" in o_prompt

    b.graph.task_state_organized = {
        "version": 3, "fold_upto_step": 1, "task_state_markdown": "<task_state>1. **CAPS**\n- Ready inputs: [B3]\n- Needed inputs: None\n- Pending outputs: Write</task_state>",
        "subtask_clusters": [{"title": "CAPS", "belief_ids": [active_sub[0]["id"]]}],
        "pruned_belief_ids": [sid_off],
    }
    snap = b.graph.snapshot(extra=b.extra_snapshot_fields())
    rendered = render_merged_prefix_belief_graph(snap, fold_upto_step=1)
    assert "CAPS predicts per-segment encoder presets" in rendered  # Useful primary_doc kept!
    assert "COBIRAS combines instant encoding" in rendered  # Useful uncited unfetched snippet kept!
    assert "31.4%" in rendered  # URL-matched snippet carrying unique metric 31.4% preserved losslessly!
    assert "Search preview of CAPS paper" not in rendered  # URL-superseded snippet with no unique tokens removed!
    assert "Shang dynasty oracle bones trivia" not in rendered  # Organizer-pruned off-topic node removed!


def test_deterministic_lossless_pruned_beliefs_verifier() -> None:
    """Verify reason-typed `<pruned_beliefs>` accepts genuine stubs/exclusions/clones and deterministically vetoes ANY loss of numbers, acronyms, quotes, entities, independent sources, computed nodes, or premises."""
    from bcg.construct.unified.task_organizer import sanitize_and_parse_direct_task_state

    nodes = {
        1: {"id": 1, "role": "tool", "belief": "HEVC uses CTU blocks (16, 32, or 64 samples) and aims for 50% bitrate reduction over AVC.", "stance": "confirmed", "entities": ["HEVC", "AVC"], "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://s1.org/hevc", "step": 1}]},
        2: {"id": 2, "role": "tool", "belief": "HEVC aims for 50% bitrate reduction compared with AVC.", "stance": "possible", "entities": ["HEVC", "AVC"], "evidences_meta": [{"kind": "search_snippet", "url": "https://snip.org/hevc", "step": 1}]},
        3: {"id": 3, "role": "tool", "belief": "HEVC supports 33 intra-prediction directions and SAO filtering.", "stance": "confirmed", "entities": ["HEVC"], "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://s1.org/hevc", "step": 1}]},
        4: {"id": 4, "role": "tool", "belief": "H.264/AVC uses CABAC entropy coding.", "stance": "possible", "entities": ["AVC"], "evidences_meta": [{"kind": "search_snippet", "url": "https://snip.org/avc", "step": 1}]},
        5: {"id": 5, "role": "tool", "belief": "HEVC aims for 50% bitrate reduction over AVC.", "stance": "confirmed", "entities": ["HEVC", "AVC"], "evidences_meta": [{"kind": "cached_source", "source_id": "S2", "url": "https://s2.org/indep", "step": 1}]},
        6: {"id": 6, "role": "tool", "belief": "Jakubec et al. (2020), “Is adherence associated with reduced adiposity?”, examined 24-hour movement guidelines among youth.", "stance": "confirmed", "entities": ["Jakubec"], "evidences_meta": [{"kind": "cached_source", "source_id": "S3", "url": "https://s3.org/rev", "step": 1}]},
        7: {"id": 7, "role": "tool", "belief": "Czech youth meeting ST+sleep had lower excess adiposity (OR = 0.27, 95% CI 0.10-0.74).", "stance": "confirmed", "entities": ["Czech"], "evidences_meta": [{"kind": "cached_source", "source_id": "S3", "url": "https://s3.org/rev", "step": 1}]},
        8: {"id": 8, "role": "tool", "belief": "In Add Health adult outcomes, adolescent ST adherence predicted lower adult waist circumference (IRR = 0.84).", "stance": "confirmed", "entities": ["Add Health"], "evidences_meta": [{"kind": "cached_source", "source_id": "S7", "url": "https://s7.org/add", "step": 1}]},
        9: {"id": 9, "role": "tool", "belief": "GreenABR reduces streaming energy by 57%.", "stance": "confirmed", "entities": ["GreenABR"], "evidences_meta": [{"kind": "local_computation", "step": 1}]},
        10: {"id": 10, "role": "assistant", "belief": "吉藏以“不见智与不智，无常无断”阐明中道佛性。", "stance": "almost_certain", "entities": ["吉藏"], "evidences_meta": [{"kind": "assistant_reasoning", "step": 1}]},
        11: {"id": 11, "role": "assistant", "belief": "吉藏主张中道佛性，破除有无二边。", "stance": "almost_certain", "entities": ["吉藏"], "evidences_meta": [{"kind": "assistant_reasoning", "step": 1}]},
        12: {"id": 12, "role": "tool", "belief": "Premise snippet for downstream synthesis.", "stance": "possible", "entities": [], "evidences_meta": [{"kind": "search_snippet", "url": "https://snip.org/p", "step": 1}]},
        13: {"id": 13, "role": "assistant", "belief": "Downstream kept deduction built on B12.", "stance": "probable", "entities": [], "evidences_meta": [{"kind": "assistant_reasoning", "step": 1}]},
    }
    rels = [{"id": 1, "from_id": 13, "to_id": 12, "type": "depends_on"}]
    raw_llm = """<task_state>
1. **Codec Evolution**
- Ready inputs: [B1]
- Needed inputs: None
- Pending outputs: Synthesize
</task_state>
<pruned_beliefs>
superseded: [B2] -> [B1]
superseded: [B3] -> [B1]
superseded: [B4] -> [B1]
superseded: [B5] -> [B1]
stub: [B6]
stub: [B7]
excluded: [B8] (adult outcome cohort outside school-aged child/adolescent scope)
excluded: [B9] (wrongly attempted on computed node)
superseded: [B10] -> [B11]
superseded: [B12] -> [B1]
</pruned_beliefs>"""

    _md, _clusters, pruned = sanitize_and_parse_direct_task_state(
        raw_llm,
        allowed_belief_ids=set(nodes.keys()),
        allowed_sids={"S1", "S2", "S3", "S7"},
        substantive_nodes=nodes,
        relations=rels,
        max_step=2,
    )
    # ONLY genuine redundant/stub/excluded nodes (B2, B6, B8) pass; EVERY lossy prune (B3: 33/SAO, B4: CABAC, B5: independent S2, B7: OR=0.27, B9: computed, B10: unique quote, B12: depends_on premise of B13) is deterministically VETOED!
    assert pruned == [2, 6, 8]

    # Also verify graceful recovery if output hits max_output_tokens before closing `</pruned_beliefs>`
    truncated_tail_llm = raw_llm.split("</pruned_beliefs>")[0] + "\nsuperseded: [B4] ->"
    md_t, _cl_t, pruned_t = sanitize_and_parse_direct_task_state(
        truncated_tail_llm,
        allowed_belief_ids=set(nodes.keys()),
        allowed_sids={"S1", "S2", "S3", "S7"},
        substantive_nodes=nodes,
        relations=rels,
        max_step=2,
    )
    assert "<pruned_beliefs>" not in md_t
    assert pruned_t == [2, 6, 8]


@pytest.mark.asyncio
async def test_incremental_95pct_safety_valve_and_plumbing_invariants(tmp_path: Path) -> None:
    """Verify all 6 plumbing & 95% earliest-first 1-step safety-valve invariants:
    1. Hitting >95% with ready inputs folds ONLY the earliest unfolded step(s) 1 by 1 until <=92% (keeping later raw steps verbatim, 0 Fold Judge/Organizer calls).
    2. `render_prefix_task_state` deterministically bridges incrementally folded steps (`Steps 3..4`) and causally bounds `inspect_steps <= fold_upto_step`.
    3. Normal `web_search` steps (which create no same-step `S#`) are NEVER misclassified into `FAILED, BLOCKED & ZERO-YIELD RETRIEVAL ATTEMPTS`.
    4. `org_covered_fold` vs `prev_fold` alignment preserves safety-valve steps in `NEWLY FOLDED AGENT REASONING & PLAN TRACE` if Organizer runs later.
    5. `window._message_cost` counts native `encrypted_content` + `function_call` blocks and `WindowRequest` does not prematurely trim wire tool outputs while foldable raw steps exist.
    """
    import copy

    from bcg.construct.unified.task_organizer import build_tsg_organizer_direct_user_prompt
    from workflows.stateful_react_agent.bcg.prefix_graph import render_prefix_task_state
    from workflows.stateful_react_agent.bcg.window import WindowLimits, _message_cost

    # Invariant 5: _message_cost counts native Responses API encrypted_content + function_call blocks
    plain_asst = {"role": "assistant", "content": [{"type": "text", "text": "short"}]}
    rich_asst = {
        "role": "assistant",
        "content": [
            {"type": "reasoning", "encrypted_content": "X" * 6000, "summary": []},
            {"type": "function_call", "call_id": "c1", "name": "read_source", "arguments": "{\"source_id\": \"S1\", \"start_line\": 1}"},
        ],
    }
    assert _message_cost(rich_asst) >= _message_cost(plain_asst) + 950

    # Invariant 3 & 4: Normal web_search NOT marked failed, and org_covered_fold bridges safety-valve steps
    fake_builder = SimpleNamespace(
        original_question="测试吉藏中道佛性",
        source_registry={
            "S1": {
                "source_id": "S1",
                "url": "https://zh.wikisource.org/s1",
                "title": "大乘玄论",
                "total_lines": 300,
                "created_step": 2,
                "inspect_calls": 4,
                "inspect_steps": [2, 3, 5, 6],
                "preview_truncated": True,
            }
        },
        failed_attempts=[],
        step_summaries={
            1: {"step": 1, "step_intent": "Search 1", "tools": {"web_search": 2}, "belief_ids": [1], "created_sources": [], "failures": []},
            2: {"step": 2, "step_intent": "Fetch S1", "tools": {"web_fetch": 1}, "belief_ids": [2], "created_sources": ["S1"], "failures": []},
            3: {"step": 3, "step_intent": "核对《法华玄论》三身常住原文", "tools": {"read_source": 1}, "belief_ids": [3], "created_sources": [], "failures": []},
            4: {"step": 4, "step_intent": "核对《涅槃经游意》常与恒释义", "tools": {"read_source": 1}, "belief_ids": [4], "created_sources": [], "failures": []},
            5: {"step": 5, "step_intent": "Search 5", "tools": {"web_search": 3}, "belief_ids": [5], "created_sources": [], "failures": []},
        },
        options=SimpleNamespace(task_state_organizer={"context_limit_tokens": 57344}),
        graph=SimpleNamespace(
            beliefs={
                i: {"id": i, "role": "tool", "belief": f"命题{i}", "stance": "confirmed", "created_step": i, "step": i, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": i}]}
                for i in range(1, 6)
            } | {
                100 + i: {"id": 100 + i, "extraction_method": "rule_tool_call", "tool_name": "web_search", "tool_arguments": {"q": f"normal query {i}"}, "is_failed": False, "step": 1, "created_step": 1}
                for i in range(6)
            },
            relations=[],
        ),
    )
    prev_org_at_2 = {
        "version": 3,
        "fold_upto_step": 2,
        "task_state_markdown": "<task_state>\n1. **佛性**\n- **已就绪输入**：[B1], [B2]\n- **还需要的输入**：补充原典\n- **还没完成的输出**：成文\n\n## 3. Step 2 交接重点\n继续查阅原典。\n</task_state>",
    }
    # Suppose safety valve slid client fold from 2 -> 4 (`prev_fold=4`), and Organizer later runs at `new_fold=5`:
    op, _ = build_tsg_organizer_direct_user_prompt(fake_builder, prev_org_at_2, prev_fold=4, new_fold=5)
    assert "FAILED, BLOCKED & ZERO-YIELD RETRIEVAL ATTEMPTS" not in op  # Normal web_search NOT mislabeled failed!
    assert "NEWLY FOLDED AGENT REASONING & PLAN TRACE (Steps 3..5)" in op  # Safety-valve Steps 3..4 NOT skipped!
    assert "核对《法华玄论》三身常住原文" in op and "核对《涅槃经游意》常与恒释义" in op

    # Invariant 2: render_prefix_task_state deterministic bridge & causally bounded inspect_steps
    snap_inc = {
        "nodes": list(fake_builder.graph.beliefs.values()),
        "relations": [],
        "cached_sources_registry": fake_builder.source_registry,
        "failed_attempts_log": [],
        "step_summaries": {str(k): v for k, v in fake_builder.step_summaries.items()},
        "task_state": {"organized": prev_org_at_2},
    }
    ts_at_4 = render_prefix_task_state(snap_inc, fold_upto_step=4)
    assert ts_at_4 is not None
    assert "### 增量折叠步骤摘要（Steps 3..4，运行时记录）" in ts_at_4
    assert "- Step 3: 核对《法华玄论》三身常住原文" in ts_at_4
    assert "- Step 4: 核对《涅槃经游意》常与恒释义" in ts_at_4
    assert "inspected 2x" in ts_at_4  # Only steps [2, 3] <= 4 counted, NOT steps [5, 6]!

    # Invariant 1: End-to-end 95% earliest-first 1-step incremental safety valve on BCGMemory
    class PassiveBackend:
        def __init__(self, snap: dict[str, Any]) -> None:
            self.snap = snap
            self.push_calls = 0

        async def push(self, problem_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            self.push_calls += 1
            for t in turns:
                if t.get("role") == "tool" and t.get("step_num"):
                    sn = int(t["step_num"])
                    self.snap["ingested_steps"] = max(int(self.snap.get("ingested_steps") or 0), sn)
                    self.snap["step_summaries"][str(sn)] = {
                        "step": sn,
                        "step_intent": f"摘录第{sn}步古籍原文",
                        "tools": {"read_source": 1},
                        "belief_ids": [sn],
                    }
                    self.snap["nodes"].append({
                        "id": sn,
                        "node_type": "belief",
                        "role": "tool",
                        "belief": f"第{sn}步简短命题。",
                        "stance": "confirmed",
                        "step": sn,
                        "created_step": sn,
                        "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": sn}],
                        "evidence_ids": [],
                    })
            return copy.deepcopy(self.snap)

        async def get(self, problem_id: str) -> dict[str, Any] | None:
            return copy.deepcopy(self.snap)

        async def select(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

        async def close(self) -> None:
            return None

    limit_tok = 10_000
    ready_snap = {
        "engine": "belief_v2",
        "ingested_steps": 2,
        "nodes": [
            {"id": 1, "node_type": "belief", "role": "tool", "belief": "命题一。", "stance": "confirmed", "step": 1, "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
            {"id": 2, "node_type": "belief", "role": "tool", "belief": "命题二。", "stance": "confirmed", "step": 2, "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 2}]},
        ],
        "relations": [],
        "cached_sources_registry": {"S1": {"source_id": "S1", "url": "https://zh.wikisource.org/s1", "title": "原典", "total_lines": 200, "created_step": 1, "inspect_steps": [1, 2], "preview_truncated": False}},
        "failed_attempts_log": [],
        "step_summaries": {"1": {"step": 1, "step_intent": "步1"}, "2": {"step": 2, "step_intent": "步2"}},
        "task_state": {
            "version": 3,
            "organized": {
                "version": 3,
                "fold_upto_step": 2,
                "inputs_all_ready": True,
                "task_state_markdown": "<task_state>\n1. **正见**\n- **已就绪输入**：[B1], [B2]\n- **还需要的输入**：无（外部输入已齐）。\n- **还没完成的输出**：撰写报告\n\n## 3. Step 2 交接重点\n开始成文。\n</task_state>",
                "subtask_clusters": [{"title": "正见", "belief_ids": [1, 2]}],
                "pruned_belief_ids": [],
                "memory_action": {"decision": "advance_fold", "fold_upto_step": 2, "reason": "initial"},
            },
        },
    }
    backend = PassiveBackend(ready_snap)
    settings = BCGSettings(
        url="http://127.0.0.1:19999",
        retrieval="compaction",
        compaction_turns="all",
        recent_turns=2,
        task_state_enabled=True,
        compaction_route="prefix_graph",
        input_limit_tokens=limit_tok,
        task_contract_placement="user",
    )
    mem = BCGMemory(settings, tmp_path / "inc_valve", "task_inc", backend=backend, render_style="v1")
    mem.problem_id = "p_inc"
    mem.acknowledged = [{"role": "system", "content": "init"}, {"role": "user", "content": "q"}]
    mem.snapshot = copy.deepcopy(ready_snap)
    mem._ingested_steps = 2
    mem._prefix_folded_upto_step = 2
    from workflows.stateful_react_agent.bcg.prefix_graph import render_merged_prefix_belief_graph
    mem._frozen_prefix_graph_msg = {"role": "developer", "content": render_merged_prefix_belief_graph(mem.snapshot, fold_upto_step=2)}
    mem._frozen_prefix_task_state_msg = {"role": "developer", "content": render_prefix_task_state(mem.snapshot, fold_upto_step=2)}

    # Build history with Steps 1..2 folded and Steps 3, 4, 5, 6 raw (~1,900 tokens each -> pushes total just over 9,500 = 95% of 10,000!)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You only have access to the tools provided.\n# General Objective\nWork step by step."},
        {"role": "user", "content": "请结合原典详细论述吉藏中道佛性思想。"},
    ]
    for s in range(1, 7):
        cid = f"c_{s}"
        msgs.append({
            "role": "assistant",
            "content": [{"type": "function_call", "call_id": cid, "name": "read_source", "arguments": "{\"source_id\": \"S1\"}"}],
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_source", "arguments": "{\"source_id\": \"S1\"}"}}],
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": f"STEP_{s}_VERBATIM_CLASSICAL_QUOTE: " + ("原典引文内容" * 440),
        })

    wire_msgs, win = await mem.prepare_window(
        msgs,
        tail=[],
        tools=[{"type": "function", "function": {"name": "read_source", "parameters": {"type": "object"}}}],
        limits=WindowLimits(context=12000, max_input=limit_tok, default_output=2000),
        max_tokens=2000,
    )
    # Must fold ONLY earliest unfolded Step 3 (or Steps 3..4) to drop below 92%, NEVER wiping out Steps 5 and 6!
    assert 3 <= mem._prefix_folded_upto_step <= 4
    wire_blob = "\n".join(str(m.get("content") or "") for m in wire_msgs)
    assert "STEP_3_VERBATIM_CLASSICAL_QUOTE" not in wire_blob  # Earliest unfolded Step 3 folded!
    assert "STEP_5_VERBATIM_CLASSICAL_QUOTE" in wire_blob  # Recent Step 5 raw classical quote 100% preserved!
    assert "STEP_6_VERBATIM_CLASSICAL_QUOTE" in wire_blob  # Recent Step 6 raw classical quote 100% preserved!
    assert "[... trimmed on wire" not in wire_blob  # Zero wire tool mutilation!
    assert f"### 增量折叠步骤摘要（Steps 3..{mem._prefix_folded_upto_step}，运行时记录）" in wire_blob
    assert "摘录第3步古籍原文" in wire_blob
    assert win is not None and win.tokens <= limit_tok


@pytest.mark.asyncio
async def test_audit_counterexamples_end_to_end_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression & integration suite covering P0-01..P0-14, P1-01..P1-11, and P2-02..P2-05 counterexamples."""
    import copy

    from bcg.construct.unified.graph_builder import (
        BeliefGraphBuilder,
        classify_node_evidence_form,
        detect_tool_failure,
        extract_lossless_acronyms,
        extract_lossless_numeric_tokens,
        is_meta_empty_non_belief,
        normalize_doc_url,
        recall_historical_candidates,
        resolve_provenance_deterministic,
    )
    from bcg.construct.unified.task_organizer import (
        are_all_subtask_external_inputs_ready,
        sanitize_and_parse_direct_task_state,
        verify_and_extract_pruned_beliefs,
    )
    from benchmarks.public.reports.sources import SourceStore
    from frontier_agent.core.loop_types import ToolResult
    from workflows.stateful_react_agent._runtime import ReactToolResultPostProcessor
    from workflows.stateful_react_agent.bcg.messages import _parse_history
    from workflows.stateful_react_agent.bcg.prefix_graph import (
        build_step_wire_turns,
        recover_merged_belief,
        render_merged_prefix_belief_graph,
        render_prefix_task_state,
    )
    from workflows.stateful_react_agent.bcg.runtime import BCGMemory, BCGSettings
    from workflows.stateful_react_agent.bcg.window import WindowLimits

    # 1. P0-01: Main-loop ReactToolResultPostProcessor + SourceStore ~18,300-char sentinel & pagination cursor
    store = SourceStore(tmp_path / "sources")
    long_lines = [f"第{i}条 法规一般性条款内容：" + ("甲乙丙丁戊己庚辛" * 8) for i in range(1, 320)]
    long_lines[210] = "第211条 唯一适用范围例外：个体工商户豁免适用本条例核心罚则 SENTINEL_AT_18K。"
    src = store.add("https://gov.example.org/statute", "\n".join(long_lines), title="行政条例全文")
    raw_page = store.read(src.source_id, start_line=1, end_line=300)
    assert len(raw_page) > 18_000
    assert "SENTINEL_AT_18K" in raw_page
    assert 'Continue: read_source(source_id="S1"' in raw_page

    pp = ReactToolResultPostProcessor()
    processed_read = pp.process(ToolResult(tool_call_id="call_rs1", name="read_source", args={}, result=raw_page, is_error=False, duration_ms=1.0))
    assert processed_read == raw_page  # Zero 6000-char truncation!
    assert "SENTINEL_AT_18K" in processed_read
    assert 'Continue: read_source(source_id="S1"' in processed_read

    raw_find = store.find(src.source_id, "法规一般性条款", max_matches=20)
    processed_find = pp.process(ToolResult(tool_call_id="call_fs1", name="find_in_source", args={}, result=raw_find, is_error=False, duration_ms=1.0))
    assert processed_find == raw_find

    hist_p01 = [
        {"role": "user", "content": "分析行政条例适用范围例外"},
        {
            "role": "assistant",
            "content": [{"type": "function_call", "call_id": "call_rs1", "name": "read_source", "arguments": "{\"source_id\":\"S1\"}"}],
            "tool_calls": [{"id": "call_rs1", "type": "function", "function": {"name": "read_source", "arguments": "{\"source_id\":\"S1\"}"}}],
        },
        {"role": "tool", "tool_call_id": "call_rs1", "content": processed_read},
    ]
    steps_p01, _, _, _, _ = _parse_history(hist_p01)
    wire_turns_p01 = build_step_wire_turns(1, steps_p01[0], None)
    assert "SENTINEL_AT_18K" in wire_turns_p01[1]["tool_results_list"][0]["content"]

    # 2. P0-09, P0-10, P2-02: Fine-grained numeric/sign/unit, CJK-adjacent ASCII acronym, entity, quote & stub guards
    assert "-5" in extract_lossless_numeric_tokens("变化为-5%")
    assert "-5" not in extract_lossless_numeric_tokens("变化为+5%")
    assert "5mg" in extract_lossless_numeric_tokens("每日剂量5 mg")
    assert "5g" in extract_lossless_numeric_tokens("每日剂量5 g")
    assert "13" in extract_lossless_numeric_tokens("thirteen cases were confirmed")
    assert "100" in extract_lossless_numeric_tokens("根据第一百条规定执行")
    assert "CABAC" in extract_lossless_acronyms("标准采用CABAC编码显著降低码率")
    assert "NOVELALGOX9" in extract_lossless_acronyms("提出NovelAlgoX9架构")  # General lexical rule, not hardcoded list!
    assert normalize_doc_url("https://example.org:8443/doc?reference=alpha&ref=nav") != normalize_doc_url(
        "https://example.org:8443/doc?reference=beta&ref=nav"
    )
    assert not is_meta_empty_non_belief("该报告未提供可用证据，但另一项独立试验确认风险降低30%。")

    sub_nodes = {
        1: {"id": 1, "role": "tool", "belief": "变化为-5%。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        2: {"id": 2, "role": "tool", "belief": "变化为+5%。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        3: {"id": 3, "role": "tool", "belief": "每日剂量5 mg。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        4: {"id": 4, "role": "tool", "belief": "每日剂量5 g。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        5: {"id": 5, "role": "tool", "belief": "采用CABAC编码。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        6: {"id": 6, "role": "tool", "belief": "采用普通编码。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        7: {"id": 7, "role": "tool", "belief": "Alice Smith reported significant gains.", "entities": ["Alice Smith"], "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        8: {"id": 8, "role": "tool", "belief": "Bob Smith reported significant gains.", "entities": ["Bob Smith"], "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        9: {"id": 9, "role": "assistant", "belief": "该结果不可能超过37%。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "assistant_reasoning", "step": 1}]},
        10: {"id": 10, "role": "assistant", "belief": "该结果在统计上不合理。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "assistant_reasoning", "step": 1}]},
        11: {"id": 11, "role": "tool", "belief": "未提供分母，但干预组死亡风险显著降低。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        12: {"id": 12, "role": "tool", "belief": "该研究考察长期风险，死亡率为12%。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        13: {"id": 13, "role": "tool", "belief": "原典载“非有非无名中道佛性第一义谛之根本妙旨不可偏执”。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        14: {"id": 14, "role": "tool", "belief": "原典讨论了中道佛性思想。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
    }
    adv_prune_txt = "\n".join([
        "superseded: [B1] -> [B2]",
        "superseded: [B3] -> [B4]",
        "superseded: [B5] -> [B6]",
        "superseded: [B7] -> [B8]",
        "superseded: [B9] -> [B10]",
        "superseded: [B13] -> [B14]",
        "stub: [B11, B12]",
        "excluded: [B1] (重复内容)",
    ])
    accepted = verify_and_extract_pruned_beliefs(
        adv_prune_txt,
        allowed_belief_ids=set(sub_nodes.keys()),
        protected_ids=set(),
        substantive_nodes=sub_nodes,
        relations=[],
        source_registry={"S1": {"source_id": "S1", "url": "https://a.org/1"}},
        max_step=2,
    )
    assert accepted == set()  # Every single lossy counterexample deterministically vetoed!

    # 3. P1-01: True uncapped same-source recall across 60 nodes (> Top-64 and > max_candidates=36)
    class DummyEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, float(i % 5) * 0.01] for i in range(len(texts))]

    hist_110 = [
        {
            "id": i,
            "belief": f"S3 proposition #{i}",
            "evidences_meta": [{"kind": "search_snippet", "url": "https://x.org"}, {"kind": "cached_source", "source_id": "S3", "url": "https://s3.org/doc"}],
        }
        for i in range(1, 61)
    ] + [
        {
            "id": 60 + j,
            "belief": f"Other doc proposition #{j}",
            "evidences_meta": [{"kind": "cached_source", "source_id": f"S{100 + j}", "url": f"https://other{j}.org/doc"}],
        }
        for j in range(1, 51)
    ]
    new_s3 = [{"id": 200, "belief": "New S3 page reading", "evidences_meta": [{"kind": "cached_source", "source_id": "S3", "url": "https://s3.org/doc"}]}]
    recalled = recall_historical_candidates(new_s3, hist_110, DummyEmbedder(), None, max_candidates=36, max_per_doc=4)
    recalled_s3_ids = {n["id"] for n in recalled if n["id"] <= 60}
    assert recalled_s3_ids == set(range(1, 61))  # 100% of all 60 same-source nodes recalled!

    # 4. P0-11, P1-08, P1-10: Batch web_fetch provenance, local computation over S1 keeping `computed`, article prose mentioning HTTP 403
    batch_fetch_out = (
        "Source: https://a.org/doc1\nSource ID: S1\nTitle: Alpha Study\n20 lines, 500 characters; cached source.\nAlpha text body.\n\n"
        "Source: https://b.org/doc2\nSource ID: S2\nTitle: Beta Statute\n30 lines, 600 characters; cached source.\nBeta exclusive exemption clause."
    )
    assert detect_tool_failure("web_fetch", "Source: https://a.org/403-guide\nSource ID: S9\nTitle: Understanding HTTP 403 Forbidden\n50 lines, 2000 characters; cached source.\nHTTP 403 Forbidden means...", False) is None
    reg_p11: dict[str, dict[str, Any]] = {}
    b_dummy = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="t_p11")
    b_dummy._update_source_registry_from_tool(1, {"name": "web_fetch", "arguments": {"url": ["https://a.org/doc1", "https://b.org/doc2"]}}, batch_fetch_out)
    assert "S1" in b_dummy.source_registry and "S2" in b_dummy.source_registry
    reg_p11 = b_dummy.source_registry
    prov_s2 = resolve_provenance_deterministic(
        {"name": "web_fetch", "arguments": {"url": ["https://a.org/doc1", "https://b.org/doc2"]}},
        batch_fetch_out,
        None,
        None,
        reg_p11,
        belief_text="Beta Statute establishes the exclusive exemption clause.",
    )
    assert prov_s2["source_id"] == "S2"

    prov_comp = resolve_provenance_deterministic(
        {"name": "run_python_code", "arguments": {"code": 'open("/sources/S1.txt").read(); print(42.5)'}},
        "42.5",
        None,
        "S1",
        reg_p11,
    )
    assert prov_comp["kind"] == "local_computation" and prov_comp["source_id"] == "S1"
    comp_node = {"id": 88, "role": "tool", "belief": "Weighted average is 42.5.", "created_step": 2, "evidences_meta": [{**prov_comp, "step": 2}]}
    assert classify_node_evidence_form(comp_node, max_step=2) == "computed"

    # 5. P0-12: Same-source 3-page merge `bcg_recover` enumerates ALL merged call_ids (`c1`, `c2`, `c3`)
    snap_rec = {
        "engine": "belief_v2",
        "evidence": [
            {"id": 1, "kind": "cached_source", "source_id": "S1", "url": "https://a.org/doc1", "step": 3, "tool_call_id": "c1"},
            {"id": 2, "kind": "cached_source", "source_id": "S1", "url": "https://a.org/doc1", "step": 8, "tool_call_id": "c2"},
            {"id": 3, "kind": "cached_source", "source_id": "S1", "url": "https://a.org/doc1", "step": 13, "tool_call_id": "c3"},
        ],
        "nodes": [{
            "id": 5,
            "role": "tool",
            "belief": "Merged conclusion across 3 pages of S1.",
            "evidence_ids": [1, 2, 3],
            "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://a.org/doc1", "step": 3, "tool_call_id": "c1"}],
        }],
    }
    rec_txt = recover_merged_belief(
        snap_rec,
        {"c1": "PAGE_1_RAW_TEXT", "c2": "PAGE_5_RAW_TEXT", "c3": "PAGE_9_RAW_TEXT"},
        5,
        limit=16_000,
    )
    assert rec_txt is not None
    assert "PAGE_1_RAW_TEXT" in rec_txt and "PAGE_5_RAW_TEXT" in rec_txt and "PAGE_9_RAW_TEXT" in rec_txt

    # 6. P0-06, P0-07, P0-08: Causal `as_of_step` slicing, vacuous `∅ ⊆ ∅` qualitative snippet protection & historical dependency resurrection
    _, _, resurrected_pruned = sanitize_and_parse_direct_task_state(
        "<task_state>\n1. **Sub**\n- Ready inputs: [B7]\n- Needed inputs: Still checking\n- Pending outputs: Table\n</task_state>\n<pruned_beliefs>none</pruned_beliefs>",
        allowed_belief_ids={2, 7},
        allowed_sids={"S1"},
        carried_pruned_ids={1},  # B1 was pruned in an earlier fold
        substantive_nodes={
            1: {"id": 1, "role": "tool", "belief": "Base rate is 15%.", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
            2: {"id": 2, "role": "tool", "belief": "Other fact.", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 2}]},
            7: {"id": 7, "role": "tool", "belief": "Adjusted rate is 18%.", "created_step": 4, "evidences_meta": [{"kind": "local_computation", "is_computed": True, "step": 4}]},
        },
        relations=[{"id": 1, "from_id": 7, "to_id": 1, "type": "depends_on", "created_step": 4}],
        max_step=4,
    )
    assert 1 not in resurrected_pruned  # B1 automatically resurrected because computed B7 depends_on B1!

    snap_causal = {
        "engine": "belief_v2",
        "nodes": [
            {
                "id": 1,
                "role": "tool",
                "belief": "Step 5 merged primary wording.",
                "belief_history": [{"before_step": 5, "belief": "个体经营者享受豁免。", "stance": "possible"}],
                "created_step": 1,
                "evidences_meta": [
                    {"kind": "search_snippet", "url": "https://law.org/r1", "step": 1},
                    {"kind": "cached_source", "source_id": "S5", "url": "https://law.org/r1", "step": 5},
                ],
            },
            {
                "id": 2,
                "role": "tool",
                "belief": "本条例适用于一般企业。",
                "created_step": 2,
                "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://law.org/r1", "step": 2}],
            },
        ],
        "relations": [
            {"id": 9, "from_id": 1, "to_id": 2, "type": "contradicts", "created_step": 2, "resolved": True, "resolved_by": 10, "resolved_step": 5},
        ],
        "cached_sources_registry": {
            "S1": {"source_id": "S1", "url": "https://law.org/r1", "created_step": 2, "inspect_steps": [2], "preview_truncated": False},
            "S5": {"source_id": "S5", "url": "https://law.org/r1", "created_step": 5, "inspect_steps": [5], "preview_truncated": False},
        },
    }
    bg_at_2 = render_merged_prefix_belief_graph(snap_causal, fold_upto_step=2)
    assert "个体经营者享受豁免。" in bg_at_2  # Pre-Step-5 text & qualitative snippet preserved (no vacuous ∅⊆∅ deletion, no S5 leak)!
    assert "Step 5 merged primary wording" not in bg_at_2
    assert "S5" not in bg_at_2
    assert "### Unresolved Conflicts" in bg_at_2  # Conflict resolved at Step 5 is still unresolved at Step 2!

    # 7. P1-04: Structural completeness check on `are_all_subtask_external_inputs_ready`
    assert not are_all_subtask_external_inputs_ready(
        "<task_state>\n1. **任务一**\n- 还需要的输入：无\n\n2. **任务二**\n- 已就绪输入：[B7]\n</task_state>"
    )
    assert not are_all_subtask_external_inputs_ready(
        "<task_state>\n1. **任务一**\n- 还需要的输入：暂无，但仍需补查原始统计表\n</task_state>"
    )
    assert not are_all_subtask_external_inputs_ready(
        "<task_state>\n1. **任务一**\n- 还需要的输入：无"  # Missing closing </task_state>
    )
    assert are_all_subtask_external_inputs_ready(
        "<task_state>\n1. **任务一**\n- 还需要的输入：无（外部输入已齐）\n\n2. **任务二**\n- 还需要的输入：无\n</task_state>"
    )

    # 8. P0-02, P0-05 & P1-03: 2nd-fold `inputs_all_ready` atomic adoption + `cont_tail` continuation 95%->92% valve & `_pre_cont_projection` sync
    class SecondFoldLockBackend:
        def __init__(self) -> None:
            self.snap: dict[str, Any] = {
                "engine": "belief_v2",
                "ingested_steps": 2,
                "nodes": [
                    {"id": s, "node_type": "belief", "role": "tool", "belief": f"命题{s}", "stance": "confirmed", "step": s, "created_step": s, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": s}]}
                    for s in range(1, 3)
                ],
                "relations": [],
                "cached_sources_registry": {"S1": {"source_id": "S1", "url": "https://a.org/1", "created_step": 1, "inspect_steps": [1], "preview_truncated": False}},
                "failed_attempts_log": [],
                "step_summaries": {str(s): {"step": s, "step_intent": f"意图{s}"} for s in range(1, 3)},
                "task_state": {
                    "version": 3,
                    "organized": {
                        "version": 3,
                        "fold_upto_step": 1,
                        "inputs_all_ready": False,
                        "task_state_markdown": "<task_state>\n1. **子任务**\n- 已就绪输入：[B1]\n- 还需要的输入：待查S1后段\n- 还没完成的输出：成文\n</task_state>",
                        "subtask_clusters": [{"title": "子任务", "belief_ids": [1]}],
                        "pruned_belief_ids": [],
                        "memory_action": {"decision": "advance_fold", "fold_upto_step": 1, "reason": "fold1"},
                    },
                },
            }

        async def push(self, problem_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            for t in turns:
                if t.get("role") == "tool" and t.get("step_num"):
                    sn = int(t["step_num"])
                    self.snap["ingested_steps"] = max(int(self.snap["ingested_steps"]), sn)
                    self.snap["step_summaries"][str(sn)] = {"step": sn, "step_intent": f"意图{sn}"}
                    self.snap["nodes"].append({
                        "id": sn, "node_type": "belief", "role": "tool", "belief": f"命题{sn}", "stance": "confirmed",
                        "step": sn, "created_step": sn, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": sn}],
                    })
                    ctx = t.get("context_state") or {}
                    if not ctx.get("suppress_organizer") and sn == 3:
                        # 2nd fold flips `inputs_all_ready` to True at fold_upto_step=3!
                        self.snap["task_state"]["organized"] = {
                            "version": 3,
                            "fold_upto_step": 3,
                            "inputs_all_ready": True,
                            "task_state_markdown": "<task_state>\n1. **子任务**\n- 已就绪输入：[B1, B2, B3]\n- 还需要的输入：无（外部输入已齐）\n- 还没完成的输出：成文\n</task_state>",
                            "subtask_clusters": [{"title": "子任务", "belief_ids": [1, 2, 3]}],
                            "pruned_belief_ids": [],
                            "memory_action": {"decision": "advance_fold", "fold_upto_step": 3, "reason": "fold2_lock"},
                        }
            return copy.deepcopy(self.snap)

        async def get(self, problem_id: str) -> dict[str, Any] | None:
            return copy.deepcopy(self.snap)

        async def select(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

        async def close(self) -> None:
            return None

    b2 = SecondFoldLockBackend()
    lim2 = 10_000
    mem2 = BCGMemory(
        BCGSettings(
            url="http://127.0.0.1:19999",
            retrieval="compaction",
            compaction_turns="all",
            recent_turns=2,
            task_state_enabled=True,
            compaction_route="prefix_graph",
            input_limit_tokens=lim2,
            task_contract_placement="user",
        ),
        tmp_path / "p05_cont",
        "task_p05",
        backend=b2,
        render_style="v1",
    )
    mem2.problem_id = "p_05"
    mem2.acknowledged = [{"role": "system", "content": "init"}, {"role": "user", "content": "q"}]
    mem2.snapshot = copy.deepcopy(b2.snap)
    mem2._ingested_steps = 2
    mem2._prefix_folded_upto_step = 1
    mem2._frozen_prefix_graph_msg = {"role": "developer", "content": render_merged_prefix_belief_graph(mem2.snapshot, fold_upto_step=1)}
    mem2._frozen_prefix_task_state_msg = {"role": "developer", "content": render_prefix_task_state(mem2.snapshot, fold_upto_step=1)}

    msgs2: list[dict[str, Any]] = [
        {"role": "system", "content": "You only have access to the tools provided.\n# General Objective\nWork step by step."},
        {"role": "user", "content": "测试第二次折叠触发写阶段锁与跨轮续写安全阀。"},
    ]
    for s in range(1, 5):
        cid = f"k_{s}"
        msgs2.append({
            "role": "assistant",
            "content": [{"type": "function_call", "call_id": cid, "name": "read_source", "arguments": "{\"source_id\": \"S1\"}"}],
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_source", "arguments": "{\"source_id\": \"S1\"}"}}],
        })
        # ~1,900 tokens per step -> 3 unfolded steps ~ 8,300 / 10,000 (83% -> proactive zone 78%..95%)
        msgs2.append({"role": "tool", "tool_call_id": cid, "content": f"RAW_STEP_{s}_BODY: " + ("证据原文段落" * 330)})

    _wire2, _ = await mem2.prepare_window(
        msgs2,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12000, max_input=lim2, default_output=2000),
        max_tokens=2000,
    )
    # P0-05: 2nd fold that flipped `inputs_all_ready=True` MUST be atomically adopted (`k == 3`, NOT stuck at `1`)!
    assert mem2._prefix_folded_upto_step == 3

    # Add Step 5 + a long report draft + real truncation continuation nudge (`cont_tail`) pushing request into ~96% (>95%, <100%)
    msgs2.append({
        "role": "assistant",
        "content": [{"type": "function_call", "call_id": "k_5", "name": "read_source", "arguments": "{\"source_id\": \"S1\"}"}],
        "tool_calls": [{"id": "k_5", "type": "function", "function": {"name": "read_source", "arguments": "{\"source_id\": \"S1\"}"}}],
    })
    msgs2.append({"role": "tool", "tool_call_id": "k_5", "content": "LATEST_STEP_5_QUOTE: " + ("最新引文保留" * 330)})
    msgs2.append({"role": "assistant", "content": "# 报告前半部分\n" + ("长篇分析正文内容" * 560)})
    msgs2.append({
        "role": "user",
        "bcg_origin": "runtime_nudge",
        "content": (
            "[system reminder] Your previous reply hit the output token limit and was cut off mid-sentence. "
            "Continue directly from where you stopped. Be brief and reach a tool call or a complete answer this time."
        ),
    })
    wire_cont, win_cont = await mem2.prepare_window(
        msgs2,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12000, max_input=lim2, default_output=2000),
        max_tokens=2000,
    )
    # P0-02 & P1-03: Continuation turn MUST trigger 95%->92% valve to fold Step 4 (`k=3 -> 4`) while preserving Step 5 raw quote untouched!
    assert mem2._prefix_folded_upto_step == 4
    cont_blob = "\n".join(str(m.get("content") or "") for m in wire_cont)
    assert "RAW_STEP_4_BODY" not in cont_blob
    assert "LATEST_STEP_5_QUOTE" in cont_blob
    assert "[... trimmed on wire" not in cont_blob
    assert win_cont is not None and win_cont.tokens <= int(lim2 * 0.92)

    # 9. P0-04, P0-13, P0-14: `suppress_organizer` prevents Judge/Organizer wakeup; broken JSON triggers rollback; lossy/chain merge guard
    import bcg.construct.unified.graph_builder as bv2_mod

    builder_tx = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="t_tx")
    builder_tx.ingest_turn("user", "分析2022与2023年风险变化。")
    builder_tx.set_client_context_state({"suppress_organizer": True, "current_tokens": 56_000, "input_limit_tokens": 57_344, "headroom_steps": 0.5})
    assert builder_tx.maybe_organize_task_state() is False  # Zero Judge/Organizer wakeup when suppressed!

    # P0-13: If extractor throws after malformed JSON retries, `ingest_turn` rolls back `_step_counter` to 0
    def _broken_json(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("JSON parse failure (truncated)")

    monkeypatch.setattr(bv2_mod, "call_responses_json", _broken_json)
    builder_tx.ingest_turn(
        "assistant",
        "",
        turn_meta={"step_num": 1, "calls_list": [{"call_id": "cx1", "name": "web_search", "arguments": {"q": "risk"}}]},
    )
    with pytest.raises(RuntimeError):
        builder_tx.ingest_turn(
            "tool",
            "",
            turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "cx1", "name": "web_search", "content": "[1] **Study**\nURL: https://x.org/1\nRisk dropped.", "is_error": False}]},
        )
    assert builder_tx._step_counter == 0  # Transaction cleanly rolled back; step 1 NOT committed as zero-yield!

    # P0-14: Lossy `equivalents` merge dropping 12% is vetoed (both nodes survive), while valid transitive chain B12->B11->B3 preserves B13 depends_on B3
    def _mock_link_json(client: Any, model: str, msgs: Any, **kwargs: Any) -> dict[str, Any]:
        lbl = str(kwargs.get("usage_label") or "")
        if "extract" in lbl:
            return {
                "step_intent": "提取风险数据",
                "assistant_beliefs": [],
                "evidence_beliefs": [
                    {"call_index": 1, "belief": "2022年风险下降12%，仅限成年人。", "stance": "confirmed"},
                    {"call_index": 1, "belief": "2023年风险下降21%，包括未成年人。", "stance": "confirmed"},
                    {"call_index": 1, "belief": "基线样本为500人。", "stance": "confirmed"},
                    {"call_index": 1, "belief": "基线队列共500人。", "stance": "confirmed"},
                    {"call_index": 1, "belief": "总样本量为500人。", "stance": "confirmed"},
                    {"call_index": 1, "belief": "分组检验依赖基线样本500人。", "stance": "confirmed"},
                ],
            }
        # Action node took id=1 -> evidence nodes get ids 2, 3, 4, 5, 6, 7
        return {
            "equivalents": [
                {"new_id": 3, "target_id": 2, "merged_belief": "2023年风险下降21%，包括未成年人。"},  # Lossy (drops 2022 & 12%) -> MUST BE VETOED!
                {"new_id": 6, "target_id": 5, "merged_belief": "基线队列样本量为500人。"},
                {"new_id": 5, "target_id": 4, "merged_belief": "基线总样本量为500人。"},
            ],
            "relations": [
                {"from": 7, "to": 6, "type": "depends_on", "note": "uses sample size"},
            ],
            "resolved_conflicts": [],
        }

    monkeypatch.setattr(bv2_mod, "call_responses_json", _mock_link_json)
    builder_tx.ingest_turn(
        "assistant",
        "",
        turn_meta={"step_num": 1, "calls_list": [{"call_id": "cx1", "name": "read_source", "arguments": {"source_id": "S1"}}]},
    )
    builder_tx.ingest_turn(
        "tool",
        "",
        turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "cx1", "name": "read_source", "content": "Source: https://x.org/1\nSource ID: S1\n10 lines, 200 characters\nData", "is_error": False}]},
    )
    assert 2 in builder_tx.graph.beliefs and 3 in builder_tx.graph.beliefs  # Lossy merge vetoed: both 12% and 21% survive!
    assert 4 in builder_tx.graph.beliefs and 5 not in builder_tx.graph.beliefs and 6 not in builder_tx.graph.beliefs
    assert any(r["from_id"] == 7 and r["to_id"] == 4 and r["type"] == "depends_on" for r in builder_tx.graph.relations)

    # 10. Cold-eye re-audit regression checks (CJK batch provenance, computed+primary merge, Section 2 numbered items,
    #     real-world negative legal findings, space-separated HR 1.04, digit-leading 7a vs 7b, S100 protein, Judge fail-safe hold)
    from bcg.construct.unified.graph_builder import merge_evidence_metas
    from bcg.construct.unified.task_organizer import run_organizer_if_due

    # Spaced range "2020 - 2024" must NOT emit negative "-2024"; digit-leading "7a" vs "7b" must be distinguished
    assert "-2024" not in extract_lossless_numeric_tokens("2020 - 2024 period")
    assert "7A" in extract_lossless_acronyms("§ 7a Abs. 2 exemption") and "7B" in extract_lossless_acronyms("§ 7b Abs. 2 rule")
    assert "5MG" not in extract_lossless_acronyms("daily dose 5mg")  # Pure <number><unit> excluded from acronym set

    # Merging `local_computation` (reading S1) into `cached_source` (S1) MUST retain `computed` classification!
    merged_evs = merge_evidence_metas(
        [{"kind": "cached_source", "source_id": "S1", "url": "https://ex.org/s1", "step": 2}],
        [{"kind": "local_computation", "is_computed": True, "source_id": "S1", "url": "https://ex.org/s1", "step": 5}],
    )
    assert classify_node_evidence_form({"role": "tool", "evidences_meta": merged_evs}, max_step=3) == "primary_doc"
    assert classify_node_evidence_form({"role": "tool", "evidences_meta": merged_evs}, max_step=5) == "computed"

    # Chinese batch web_fetch with empty Title on S1 and paraphrased Chinese clause on S2 + `*` in search title
    cn_batch_fetch = (
        "Source: https://cn.org/a\nSource ID: S1\nTitle:   \n120 lines, 5000 characters; cached source.\n一般企业税率与常规申报流程。\n\n"
        "Source: https://cn.org/b\nSource ID: S2\nTitle: 跨境豁免细则\n80 lines, 3200 characters; cached source.\n个体工商户在边境贸易区享有专项免税待遇。"
    )
    b_cn = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="t_cn")
    b_cn._update_source_registry_from_tool(1, {"name": "web_fetch", "arguments": {}}, cn_batch_fetch)
    assert b_cn.source_registry["S1"]["total_lines"] == 120  # Blank Title did NOT swallow `120 lines`!
    prov_cn_s2 = resolve_provenance_deterministic(
        {"name": "web_fetch", "arguments": {}},
        cn_batch_fetch,
        None,
        None,
        b_cn.source_registry,
        belief_text="边境贸易区内的个体工商户适用专项免税政策。",
    )
    assert prov_cn_s2["source_id"] == "S2"

    star_search = "[1] **A* Pathfinding & *in vivo* Trial**\nURL: https://sci.org/astar\nSnippet text."
    prov_star = resolve_provenance_deterministic({"name": "web_search", "arguments": {}}, star_search, 1, None, {})
    assert prov_star["url"] == "https://sci.org/astar"

    # Substantive negative legal rules, space-separated HR 1.04, UN resolution facts & modal analytical thoughts MUST NOT be pruned!
    reaudit_nodes = {
        1: {"id": 1, "role": "tool", "belief": "1998年旧法案未提供跨境豁免条款。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        2: {"id": 2, "role": "tool", "belief": "联合疗法未能获得显著获益（HR 1.04）。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        3: {"id": 3, "role": "tool", "belief": "第1514号决议属于联合国大会通过的决议。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        4: {"id": 4, "role": "assistant", "belief": "高码率切换可能导致重缓冲激增45%，仍需满足CABAC约束。", "stance": "almost_certain", "created_step": 1, "evidences_meta": [{"kind": "assistant_reasoning", "step": 1}]},
        5: {"id": 5, "role": "assistant", "belief": "高码率切换存在一定风险。", "stance": "almost_certain", "created_step": 1, "evidences_meta": [{"kind": "assistant_reasoning", "step": 1}]},
    }
    assert verify_and_extract_pruned_beliefs(
        "stub: [B1, B2, B3]\nsuperseded: [B4] -> [B5]",
        allowed_belief_ids=set(reaudit_nodes.keys()),
        protected_ids=set(),
        substantive_nodes=reaudit_nodes,
        relations=[],
        source_registry={"S1": {"source_id": "S1", "url": "https://cn.org/a"}},
        max_step=2,
    ) == set()

    # Section 2 numbered bold items + past-resolved parenthetical + S100 protein / AWS S3 preservation
    ts_sec2_numbered = (
        "<task_state>\n"
        "### 1. **S100蛋白与AWS S3存储架构对比**\n"
        "- 已就绪输入：[B1], primary_doc: S1, S99\n"
        "- 还需要的输入：无（此前待查差异已调和）\n"
        "- 还没完成的输出：对比表\n\n"
        "## 2. 已排除的假设与约束\n"
        "1. **早期单阈值假设**：已被[B2]证伪。\n"
        "2. **不可访问外部源**：某付费库403。\n"
        "</task_state>"
    )
    clean_sec2_md, _, _ = sanitize_and_parse_direct_task_state(
        ts_sec2_numbered,
        allowed_belief_ids={1, 2},
        allowed_sids={"S1"},
    )
    assert "S100蛋白" in clean_sec2_md and "AWS S3" in clean_sec2_md  # Domain S100 / AWS S3 untouched!
    assert are_all_subtask_external_inputs_ready(clean_sec2_md) is True  # Section 2 numbered items do NOT block write lock!

    # Fold Judge transient failure degrades safely to `hold` (`return False`) and restores `_last_judged_step`
    from types import SimpleNamespace

    import bcg.construct.unified.task_organizer as tsg2_mod

    builder_tx.options = SimpleNamespace(task_state_organizer={"enabled": True, "memory_control": True, "context_limit_tokens": 57344})
    builder_tx._step_counter = 5
    builder_tx._last_judged_step = 0
    builder_tx.set_client_context_state({"folded_upto_step": 0, "current_tokens": 50_000, "input_limit_tokens": 57_344, "headroom_steps": 1.2})
    monkeypatch.setattr(tsg2_mod, "call_responses_json", _broken_json)
    assert run_organizer_if_due(builder_tx) is False
    assert builder_tx._last_judged_step == 0  # Restored cleanly so next turn can retry Judge!


@pytest.mark.asyncio
async def test_round2_audit_and_real_builder_causal_pipeline(tmp_path: Any, monkeypatch: Any) -> None:
    """Comprehensive Round 2 external review regression suite covering:
    - Real `BeliefGraphBuilder` -> `merge_evidence_metas` -> `snapshot()` -> `k=2` causal slice (`P0-R05`);
    - `k=0` first-turn `GraphError` fallback without `KeyError` & degraded oldest-first wire trim (`P0-R01`, `P0-R03`);
    - Unified `tools + tail` 95%->92% hysteresis & Judge jump-fold blocking (`P0-R02`);
    - Async provider `context_length_exceeded` 1-step incremental fold retry (`P0-R04`);
    - Unadopted background `S6` vs foreground committed `S2` version isolation (`P0-R06`);
    - Cold-start continuation native V2 sync (`P0-R07`) & mid-step `continuations` + 6-tool report stitching (`P0-R15`);
    - Symmetric sign+unit (`+5% <-> -5%`, `5% <-> -5%`), qualitative negation/exemption URL filter, `[B1]–[B70]` range parity,
      cross-script quote/entity (`《甲法》`), exception-preserving merge/supersession, multi-sentence stub/meta-empty & disguised
      `excluded: (与B2内容重复)` guards (`P0-R08..P0-R13`, `P2-R01`);
    - Malformed-structure valid JSON (`{}`, `call_index: 99`) retry + step transaction rollback (`P0-R14`);
    - Linker 42K same-doc preservation, waterfill strict budget, `### 2. **任务乙**` write-lock safety, batch search numeric
      disambiguation, `?ref=` URL preservation, `S1` vs `S2` failure scoping, `Error:` read_source non-inspection, cumulative
      2+1 edge budget, calibration across `_reset()`, session scope isolation, contiguous step ACK, 20K `ReportPython` parity,
      pruned-node post-merge resurrection, signed Judge ladder & O(|V|+|E|) 1000-node BFS closure (`P1-R01..P1-R14`, `P2-R03..P2-R04`).
    """
    import copy
    import time
    from types import SimpleNamespace

    import bcg.construct.unified.graph_builder as bv2_mod
    from bcg.construct.unified.graph_builder import (
        BeliefGraphBuilder,
        clean_research_question,
        extract_belief_id_refs,
        extract_lossless_acronyms,
        extract_lossless_numeric_tokens,
        fit_step_tool_outputs_to_window,
        is_meta_empty_non_belief,
        normalize_doc_url,
        resolve_provenance_deterministic,
        sanitize_phantom_belief_and_source_refs,
    )
    from bcg.construct.unified.task_organizer import (
        are_all_subtask_external_inputs_ready,
        build_fold_judge_user_prompt,
        build_tsg_organizer_direct_user_prompt,
        verify_and_extract_pruned_beliefs,
    )
    from frontier_agent.core.llm import LLMResponse
    from workflows.stateful_react_agent._runtime import ReactToolResultPostProcessor
    from workflows.stateful_react_agent.bcg.client import GraphError
    from workflows.stateful_react_agent.bcg.llm import BCGClient
    from workflows.stateful_react_agent.bcg.messages import Step
    from workflows.stateful_react_agent.bcg.prefix_graph import (
        build_step_wire_turns,
        render_merged_prefix_belief_graph,
        render_prefix_task_state,
    )
    from workflows.stateful_react_agent.bcg.runtime import (
        BCGMemory,
        BCGSettings,
        stitch_orphaned_truncation_chunks,
    )
    from workflows.stateful_react_agent.bcg.window import WindowLimits

    # ------------------------------------------------------------------
    # A. P0-R08, P0-R10, P1-R08, P1-R13, P2-R01: Deterministic extractors
    # ------------------------------------------------------------------
    assert normalize_doc_url("https://example.org/doc?ref=statute-A&utm_source=x") != normalize_doc_url(
        "https://example.org/doc?ref=statute-B"
    )
    # Symmetric sign+unit tokens: +5%, -5%, and unsigned 5% are pairwise non-subsets!
    nums_pos = extract_lossless_numeric_tokens("变化为+5%。")
    nums_neg = extract_lossless_numeric_tokens("变化为−5%。")
    nums_uns = extract_lossless_numeric_tokens("变化为5%。")
    assert not (nums_pos <= nums_neg) and not (nums_neg <= nums_pos)
    assert not (nums_uns <= nums_neg) and not (nums_neg <= nums_uns)
    # English "two and three" must extract {"2", "3"}, NEVER summing to "5"!
    en_pair = extract_lossless_numeric_tokens("Sections two and three apply, plus one hundred and twenty cases.")
    assert "5" not in en_pair and "120" in en_pair
    # Technical identifiers: `5G` and `vitamin B12` preserved; `[B12]` pointer skipped
    assert "5G" in extract_lossless_acronyms("支持5G专网传输，功率5g样品除外。")
    assert "5G" not in extract_lossless_acronyms("每日剂量5g样品。")
    assert "B12" in extract_lossless_acronyms("Serum vitamin B12 deficiency.")
    assert "B12" not in extract_lossless_acronyms("依据[B12]结论。")
    # Phantom ID sanitizer preserves `study arm S3`, `S999`, `S100`, `AWS S3` while stripping `[B999]` inside `[B1, B999]` and `/sources/S99.txt`
    cleaned_refs = sanitize_phantom_belief_and_source_refs(
        "Ready: [B1, B999], primary_doc: S1, /sources/S99.txt; compare study arm S3 and S999 receptor.",
        valid_belief_ids={1, 2},
        allowed_sids={"S1"},
    )
    assert "[B1]" in cleaned_refs and "B999" not in cleaned_refs
    assert "/sources/S99.txt" not in cleaned_refs
    assert "study arm S3" in cleaned_refs and "S999 receptor" in cleaned_refs
    # Shared range citation parser handles `[B1]–[B70]` > 64 span
    valid_70 = set(range(1, 75))
    assert 68 in extract_belief_id_refs("参见 [B1]–[B70] 证据。", valid_70)

    # P1-R13: User question quoting `RESEARCH FILESYSTEM:` mid-prompt is NOT truncated; `run_python_code` passes 18K chars untruncated
    q_with_mid_marker = (
        "请分析该制度。\n用户在笔记中曾写：\nRESEARCH FILESYSTEM: 勿引用二手博客。\n请务必遵守上述禁引条件。"
        "\n\nReport benchmark contract:\n- Deliver a thorough report."
    )
    cleaned_q = clean_research_question(q_with_mid_marker)
    assert "勿引用二手博客" in cleaned_q and "请务必遵守上述禁引条件" in cleaned_q
    assert "Deliver a thorough report" not in cleaned_q

    from workflows.stateful_react_agent.bcg.runtime import ToolResult

    proc_py = ReactToolResultPostProcessor()
    py_table = "row_data = 12345\n" * 1050 + "FINAL_DECISIVE_TOTAL = 987654.32\n"
    assert len(py_table) > 17_000
    tr_py = ToolResult(name="run_python_code", tool_call_id="py1", args={}, result=py_table, is_error=False, duration_ms=1.0)
    assert "FINAL_DECISIVE_TOTAL = 987654.32" in proc_py.process(tr_py)

    # P1-R02: `fit_step_tool_outputs_to_window` obeys tight remaining budget even with 8 tool outputs
    from agent_core.tokens import estimate_text_tokens

    tight_outs = fit_step_tool_outputs_to_window(
        [("中文统计结果数据条目" * 160) for _ in range(8)],
        wire_overhead_tokens=56_000,
        context_limit_tokens=57_344,
        reserve_output_tokens=8_192,
    )
    assert sum(estimate_text_tokens(x) for x in tight_outs) <= (57_344 - 56_000)

    # ------------------------------------------------------------------
    # B. P0-R05 Real `BeliefGraphBuilder` -> `merge_evidence_metas` -> `k=2` Causal Slicing + P1-R06 + P1-R07 + P1-R12 + P0-R14
    # ------------------------------------------------------------------
    real_step_calls: dict[str, int] = {"extract": 0}

    def _real_pipeline_llm(client: Any, model: str, msgs: Any, **kwargs: Any) -> dict[str, Any]:
        lbl = str(kwargs.get("usage_label") or "")
        if "s1.extract" in lbl:
            real_step_calls["extract"] += 1
            return {
                "step_intent": "检索个体经营者豁免规定",
                "assistant_beliefs": [],
                "evidence_beliefs": [
                    {
                        "call_index": 1,
                        "source_rank": 1,
                        "belief": "个体经营者享受豁免。",
                        "stance": "possible",
                        "entities": ["个体经营者"],
                    }
                ],
            }
        if "s2.extract" in lbl:
            return {
                "step_intent": "检索一般适用范围并核查S1无果",
                "assistant_beliefs": [],
                "evidence_beliefs": [
                    {
                        "call_index": 1,
                        "source_rank": 1,
                        "belief": "所有市场主体均不享受豁免。",
                        "stance": "possible",
                        "entities": ["市场主体"],
                    }
                ],
            }
        if "s2.link" in lbl:
            # Step 1 had 2 tool calls (IDs 1,2) -> Step 1 belief is B3; Step 2 had 3 tool calls (IDs 4,5,6) -> Step 2 belief is B7
            return {
                "equivalents": [],
                "relations": [{"from": 7, "to": 3, "type": "contradicts", "note": "豁免适用冲突"}],
                "resolved_conflicts": [],
            }
        if "s3.extract" in lbl:
            return {
                "step_intent": "抓取正式条例S5并调和统计范围差异",
                "assistant_beliefs": [
                    {
                        "belief": "两处差异源于边境试验区专项条款与一般辖区口径不同。",
                        "stance": "confirmed",
                        "entities": ["边境试验区"],
                    }
                ],
                "evidence_beliefs": [
                    {
                        "call_index": 1,
                        "cited_source_id": "S5",
                        "belief": "个体经营者在边境试验区享受专项豁免。",
                        "stance": "confirmed",
                        "entities": ["个体经营者", "边境试验区"],
                    }
                ],
            }
        if "s3.link" in lbl:
            # Step 3 had 2 tool calls (IDs 8,9) -> assistant belief is B10, evidence belief is B11.
            # Merge B11 (`S5`) into B3 (Step 1 snippet), upgrading URL -> S5 in `merge_evidence_metas`!
            # And resolve conflict between B7 and B3 using Step 3 assistant reconciliation node B10, plus test cumulative 2+1 edge cap!
            conf_rids = [int(line.split('"relation_id": ')[1].split(",")[0]) for line in msgs[-1]["content"].splitlines() if '"relation_id": ' in line]
            return {
                "equivalents": [
                    {"new_id": 11, "target_id": 3, "merged_belief": "个体经营者在边境试验区享受专项豁免。"}
                ],
                "relations": [
                    {"from": 10, "to": 3, "type": "depends_on", "note": "dep1"},
                    {"from": 10, "to": 7, "type": "depends_on", "note": "dep2"},
                    {"from": 10, "to": 3, "type": "supplements", "note": "sup_overflow_must_drop"},
                ],
                "resolved_conflicts": (
                    [{"relation_id": conf_rids[0], "resolved_by": 10, "resolution": "边境试验区专项豁免与一般辖区不同"}]
                    if conf_rids
                    else []
                ),
            }
        return {"equivalents": [], "relations": [], "resolved_conflicts": []}

    monkeypatch.setattr(bv2_mod, "call_responses_json", _real_pipeline_llm)
    real_b = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="t_real_causal")
    real_b.ingest_turn("user", "分析个体经营者豁免规则。")
    real_b.ingest_turn("user", "补充约束：排除2010年以前废止文本。")
    assert "排除2010年以前废止文本" in real_b.original_question

    # P1-R12: Non-contiguous step_num=3 before step 1 MUST raise ValueError!
    real_b.ingest_turn("assistant", "", turn_meta={"step_num": 3, "calls_list": [{"call_id": "bad", "name": "web_search", "arguments": {"q": "x"}}]})
    with pytest.raises(ValueError, match="Non-contiguous"):
        real_b.ingest_turn("tool", "", turn_meta={"step_num": 3, "tool_results_list": [{"tool_call_id": "bad", "name": "web_search", "content": "x", "is_error": False}]})
    assert real_b._step_counter == 0

    # Step 1: `web_search` snippet on `https://law.org/r1` + cached `S1` preview (unread)
    real_b.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [
        {"call_id": "s1c1", "name": "web_search", "arguments": {"q": "豁免"}},
        {"call_id": "s1c2", "name": "web_fetch", "arguments": {"url": "https://other.org/s1"}},
    ]})
    real_b.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [
        {"tool_call_id": "s1c1", "name": "web_search", "content": "[1] **条例摘要**\n个体经营者享受豁免。\nURL: https://law.org/r1", "is_error": False},
        {"tool_call_id": "s1c2", "name": "web_fetch", "content": "Source: https://other.org/s1\nSource ID: S1\nTitle: 其他文档\n100 lines, 9000 characters\n[Preview truncated, not the cached source.]\n正文预览", "is_error": False},
    ]})

    # Step 2: conflicting snippet + `find_in_source(S1, "exemption")` zero-match + `read_source(S1, start_line=99999)` returning `"Error: ..."` (`P1-R06`)
    real_b.ingest_turn("assistant", "", turn_meta={"step_num": 2, "calls_list": [
        {"call_id": "s2c1", "name": "web_search", "arguments": {"q": "市场主体"}},
        {"call_id": "s2c2", "name": "find_in_source", "arguments": {"source_id": "S1", "query": "exemption"}},
        {"call_id": "s2c3", "name": "read_source", "arguments": {"source_id": "S1", "start_line": 99999}},
    ]})
    real_b.ingest_turn("tool", "", turn_meta={"step_num": 2, "tool_results_list": [
        {"tool_call_id": "s2c1", "name": "web_search", "content": "[1] **总则**\n所有市场主体均不享受豁免。\nURL: https://law.org/r2", "is_error": False},
        {"tool_call_id": "s2c2", "name": "find_in_source", "content": "0 matching lines in S1.", "is_error": False},
        {"tool_call_id": "s2c3", "name": "read_source", "content": "Error: start_line 99999 exceeds total lines (100).", "is_error": False},
    ]})
    assert real_b.source_registry["S1"]["inspect_calls"] == 0  # `Error:` read_source did NOT mark S1 inspected (`P1-R06B`)!

    # Step 3: batch `web_fetch` where `https://law.org/r1` succeeds as `S5` (merging into B3!) + `https://paywall.org/p` fails 403 + `find_in_source(S5, "exemption")` succeeds without clearing `S1:exemption` failure!
    real_b.ingest_turn("assistant", "", turn_meta={"step_num": 3, "calls_list": [
        {"call_id": "s3c1", "name": "web_fetch", "arguments": {"url": ["https://law.org/r1", "https://paywall.org/p"]}},
        {"call_id": "s3c2", "name": "find_in_source", "arguments": {"source_id": "S5", "query": "exemption"}},
    ]})
    real_b.ingest_turn("tool", "", turn_meta={"step_num": 3, "tool_results_list": [
        {
            "tool_call_id": "s3c1",
            "name": "web_fetch",
            "content": (
                "Source: https://law.org/r1\nSource ID: S5\nTitle: 边境豁免正式条例\n20 lines, 600 characters\n个体经营者在边境试验区享受专项豁免。\n\n"
                "URL: https://paywall.org/p\nHTTP 403 Forbidden"
            ),
            "is_error": False,
        },
        {"tool_call_id": "s3c2", "name": "find_in_source", "content": "Source: https://law.org/r1\nSource ID: S5\n1 matching lines:\nL3: exemption", "is_error": False},
    ]})

    # Verify P1-R06A & P1-R06C: `S1:exemption` failure was NOT cleared by `S5:exemption` success, and batch 403 on `https://paywall.org/p` WAS recorded!
    s1_fail = [fa for fa in real_b.failed_attempts if fa.get("target") == "S1:exemption"]
    assert len(s1_fail) == 1 and not s1_fail[0].get("succeeded_step")
    assert any(fa.get("target") == "https://paywall.org/p" and fa.get("outcome") == "http_403" for fa in real_b.failed_attempts)

    # Verify P0-R05 on REAL Builder snapshot: Step 3 upgraded B3's `evidences_meta` to `S5` (`step=3`) and set `source_id="S5"`!
    full_snap = real_b.graph.snapshot(extra=real_b.extra_snapshot_fields())
    graph_k2 = render_merged_prefix_belief_graph(full_snap, fold_upto_step=2)
    org_prompt_k2, _ = build_tsg_organizer_direct_user_prompt(real_b, None, prev_fold=0, new_fold=2)
    assert "(snippet) 个体经营者享受豁免。 (snippet: https://law.org/r1)" in graph_k2
    assert "S5" not in graph_k2 and "边境试验区" not in graph_k2
    assert "### Unresolved Conflicts" in graph_k2  # Reconciled at Step 3, so STILL unresolved at k=2!
    assert "S5" not in org_prompt_k2 and "边境试验区" not in org_prompt_k2
    assert "form=search_snippet" in org_prompt_k2

    graph_k3 = render_merged_prefix_belief_graph(full_snap, fold_upto_step=3)
    assert "边境试验区享受专项豁免" in graph_k3 and "(S5)" in graph_k3
    assert "### Unresolved Conflicts" not in graph_k3  # Reconciled at Step 3!

    # Verify P1-R07: Cumulative semantic outgoing edges on node 10 never exceed 2 non-conflict (3rd `supplements` dropped!)
    sem_out_10 = [
        r for r in real_b.graph.relations
        if r.get("from_id") == 10
        and real_b.graph.beliefs.get(r["to_id"], {}).get("extraction_method") != "rule_tool_call"
        and r.get("type") != "contradicts"
    ]
    assert len(sem_out_10) == 2

    # ------------------------------------------------------------------
    # C. P0-R09, P0-R11, P0-R12, P0-R13, P0-R14, P1-R04, P1-R05, P1-R14, P2-R03, P2-R04
    # ------------------------------------------------------------------
    # P1-R04: `### 2. **任务乙**` MUST NOT be mistaken for Section 2!
    md_two_subtasks = (
        "<task_state>\n"
        "### 1. **任务甲**\n"
        "- 已就绪输入：[B1]\n"
        "- 还需要的输入：无\n"
        "- 还没完成的输出：分析甲\n\n"
        "### 2. **任务乙**\n"
        "- 已就绪输入：[B2]\n"
        "- 还需要的输入：查阅原件\n"
        "- 还没完成的输出：分析乙\n"
        "</task_state>"
    )
    assert are_all_subtask_external_inputs_ready(md_two_subtasks) is False

    # P0-R13A: Multi-sentence belief with world fact after diagnostic sentence MUST NOT be dropped as meta-empty!
    assert is_meta_empty_non_belief("该摘要未提供可用证据。法院裁定合同无效。") is False

    # P0-R08, P0-R11, P0-R12, P0-R13B, P0-R13C: Deterministic lossless verifier
    r2_nodes = {
        1: {"id": 1, "role": "tool", "belief": "该摘要未提供分母。研究证实风险显著降低。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        2: {"id": 2, "role": "tool", "belief": "独立试验确认降低37%。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        3: {"id": 3, "role": "tool", "belief": "变化为+5%。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        4: {"id": 4, "role": "tool", "belief": "变化为−5%。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        5: {"id": 5, "role": "tool", "belief": "该规则适用《甲法》。", "entities": ["甲法"], "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        6: {"id": 6, "role": "tool", "belief": "The ordinary rule applies.", "entities": [], "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        7: {"id": 7, "role": "tool", "belief": "未成年人不得独立签约，监护人书面同意的除外。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        8: {"id": 8, "role": "tool", "belief": "未成年人不得独立签约。", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
    }
    pruned_r2 = verify_and_extract_pruned_beliefs(
        "\n".join([
            "stub: [B1]",
            "excluded: [B2] (与B8内容重复)",
            "superseded: [B3] -> [B4]",
            "superseded: [B5] -> [B6]",
            "superseded: [B7] -> [B8]",
        ]),
        allowed_belief_ids=set(r2_nodes.keys()),
        protected_ids=set(),
        substantive_nodes=r2_nodes,
        relations=[],
        source_registry={"S1": {"source_id": "S1", "url": "https://law.org/s1"}},
        max_step=2,
    )
    assert pruned_r2 == set()  # Every single destructive prune proposal vetoed!

    # P0-R09 & P0-R10 & P1-R14: Layer-1 URL negation/exemption protection + `[B1]–[B3]` Section 2 protection + post-prune merge resurrection
    neg_snap = {
        "nodes": [
            {"id": 1, "role": "tool", "belief": "个体经营者不适用本条例。", "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": "https://law.org/u1", "step": 1}]},
            {"id": 2, "role": "tool", "belief": "个体经营者适用本条例。", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://law.org/u1", "step": 2}]},
            {"id": 3, "role": "tool", "belief": "Children under 12 are exempt.", "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": "https://law.org/u2", "step": 1}]},
            {"id": 4, "role": "tool", "belief": "Children under 12 are eligible.", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S2", "url": "https://law.org/u2", "step": 2}]},
            {"id": 5, "role": "tool", "belief": "早期冗余预览，Step 4补充关键豁免例外。", "created_step": 1, "last_updated_step": 4, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://law.org/u1", "step": 4}]},
            {"id": 6, "role": "tool", "belief": "个体经营者适用本条例。", "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": "https://law.org/u1", "step": 1}]},
            {"id": 7, "role": "tool", "belief": "辅助条款七。", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://law.org/u1", "step": 2}]},
        ],
        "relations": [],
        "cached_sources_registry": {
            "S1": {"source_id": "S1", "url": "https://law.org/u1", "created_step": 2, "inspect_calls": 1, "inspect_steps": [2], "preview_truncated": False},
            "S2": {"source_id": "S2", "url": "https://law.org/u2", "created_step": 2, "inspect_calls": 1, "inspect_steps": [2], "preview_truncated": False},
        },
        "task_state": {
            "organized": {
                "version": 3,
                "fold_upto_step": 2,
                "task_state_markdown": "<task_state>\n### 1. **适用主体**\n- 已就绪输入：[B2]\n- 还需要的输入：无\n- 还没完成的输出：对比\n\n### 2. 已排除假设\n依据 [B5]–[B7] 排除旧解释。\n</task_state>",
                "subtask_clusters": [{"title": "适用主体", "belief_ids": [2, 4]}],
                "pruned_belief_ids": [5],
            }
        },
    }
    neg_rendered = render_merged_prefix_belief_graph(neg_snap, fold_upto_step=4)
    assert "[B1]" in neg_rendered  # Negation "不适用" NOT swallowed by "适用"!
    assert "[B3]" in neg_rendered  # "exempt" NOT swallowed by "eligible"!
    assert "[B6]" in neg_rendered  # Protected by `[B5]–[B7]` range in Section 2 (`P0-R10`)!
    assert "[B5]" in neg_rendered  # Resurrected because `last_updated_step=4 > ts_org_fold=2` (`P1-R14`)!

    # P1-R05: Batch `web_search` numeric disambiguation (`5%` vs `9%`)
    multi_q_search = (
        "Query 1\n[1] **Exemption schedule**\nFirms exempt at five percent.\nURL: https://a.example/5pct\n\n"
        "Query 2\n[1] **Tax rate**\nTax rate is 9%.\nURL: https://b.example/9pct\n"
    )
    prov_5 = resolve_provenance_deterministic(
        {"name": "web_search", "arguments": {"q": ["q1", "q2"]}},
        multi_q_search,
        1,
        None,
        {},
        belief_text="Tax rate is 5%.",
    )
    assert prov_5["url"] == "https://a.example/5pct"

    # P0-R14: Valid JSON with invalid schema (`{}` or `call_index: 99`) retries & rolls back step transaction!
    class BadSchemaClient:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **kwargs: Any) -> Any:
            self.calls += 1
            bad_txt = "{}" if self.calls == 1 else json.dumps({
                "step_intent": "核实",
                "assistant_beliefs": [],
                "evidence_beliefs": [{"call_index": 99, "belief": "关键例外12%。"}],
            })
            return SimpleNamespace(
                id="r_bad", status="completed", model="gpt-5.4",
                output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=bad_txt)])],
                output_text=bad_txt,
                usage=SimpleNamespace(input_tokens=100, output_tokens=40, total_tokens=140, output_tokens_details=SimpleNamespace(reasoning_tokens=0)),
                incomplete_details=None,
            )

    monkeypatch.undo()
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    b_bad = BeliefGraphBuilder(client=SimpleNamespace(responses=BadSchemaClient()), model="gpt-5.4", item_id="t_bad_schema")
    b_bad.ingest_turn("user", "测试异常JSON结构回滚。")
    b_bad.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [{"call_id": "c1", "name": "web_search", "arguments": {"q": "x"}}]})
    with pytest.raises(RuntimeError):
        b_bad.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "c1", "name": "web_search", "content": "[1] **T**\nURL: https://a.org\nx", "is_error": False}]})
    assert b_bad._step_counter == 0 and len(b_bad.graph.beliefs) == 0

    # P2-R03 & P2-R04: Signed negative net release + simultaneous `SEARCH_TRANSITION | ACTIVE_CONFLICT`, and 1,000-node O(|V|+|E|) BFS
    real_b._client_context_state = {
        "folded_upto_step": 0,
        "current_tokens": 20_000,
        "input_limit_tokens": 57_344,
        "total_completed_steps": 3,
        "upcoming_completed_steps": 4,
        "step_tokens_by_step": {"1": 100, "2": 100, "3": 2000},
    }
    # Add an unresolved conflict between Step 1 (node 3) and tail Step 3 so Step 1 has both SEARCH_TRANSITION and ACTIVE_CONFLICT
    real_b.step_summaries[1]["created_sources"] = []
    real_b.step_summaries[1]["tools"] = {"web_search": 1}
    real_b.step_summaries[1]["belief_ids"] = [3, 7]
    real_b.graph.add_relations([{"from_id": 10, "to_id": 3, "type": "contradicts", "note": "tail conflict", "created_step": 3}])
    j_prompt, _ = build_fold_judge_user_prompt(real_b, None, limit_tokens=57_344)
    assert "frees ~-0.1K" in j_prompt  # Signed negative net token relief preserved!
    assert "SEARCH_TRANSITION | ACTIVE_CONFLICT" in j_prompt  # Non-exclusive heat tags!

    chain_nodes = {
        i: {"id": i, "role": "tool", "belief": f"研究仅考察背景条目{i}。", "stance": "possible", "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": f"https://x.org/{i}", "step": 1}]}
        for i in range(1, 1001)
    }
    chain_nodes[1000]["belief"] = "核心计算结论为42.5%。"
    chain_nodes[1000]["evidences_meta"] = [{"kind": "local_computation", "is_computed": True, "step": 1}]
    chain_rels = [{"from_id": i + 1, "to_id": i, "type": "depends_on", "created_step": 1} for i in range(1, 1000)]
    t0 = time.perf_counter()
    res_chain = verify_and_extract_pruned_beliefs(
        "stub: [B1–B999]",
        allowed_belief_ids=set(chain_nodes.keys()),
        protected_ids={1000},
        substantive_nodes=chain_nodes,
        relations=chain_rels,
        max_step=1,
    )
    assert res_chain == set() and (time.perf_counter() - t0) < 0.25

    # ------------------------------------------------------------------
    # D. P0-R01, P0-R02, P0-R03, P0-R04, P0-R06, P0-R07, P0-R15, P1-R09, P1-R11 Runtime & Window Tests
    # ------------------------------------------------------------------
    # P1-R11: Same directory + different session `scope` MUST NOT load foreign task checkpoint!
    def _mk_pg_cfg(in_lim: int) -> BCGSettings:
        return BCGSettings(
            url="http://127.0.0.1:19999",
            retrieval="compaction",
            compaction_turns="all",
            recent_turns=2,
            task_state_enabled=True,
            compaction_route="prefix_graph",
            input_limit_tokens=in_lim,
            task_contract_placement="user",
        )

    cfg_pg = _mk_pg_cfg(4000)

    class FailingBackend:
        async def push(self, problem_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            raise GraphError("simulated_first_turn_timeout")

        async def get(self, problem_id: str) -> dict[str, Any] | None:
            raise GraphError("simulated_get_timeout")

        async def close(self, problem_id: str) -> dict[str, Any]:
            return {}

    shared_dir = tmp_path / "shared_bcg"
    mem_a = BCGMemory(cfg_pg, shared_dir, "session_task_A", backend=FailingBackend(), render_style="v1")
    mem_a._prefix_folded_upto_step = 5
    mem_a._ingested_steps = 6
    mem_a.acknowledged = [{"role": "system", "content": "s"}, {"role": "user", "content": "Task A"}]
    mem_a.problem_id = "pid_A"
    mem_a._save()
    mem_b = BCGMemory(cfg_pg, shared_dir, "session_task_B", backend=FailingBackend(), render_style="v1")
    assert mem_b._prefix_folded_upto_step == 0 and mem_b.problem_id == ""  # Foreign session checkpoint rejected!

    # P1-R09: Provider token calibration survives `_reset()`!
    mem_b._last_estimated_tokens = 3_000
    mem_b.record_prompt_tokens(3_450)
    assert mem_b._token_calibration_offset == 450
    mem_b._reset()
    assert mem_b._token_calibration_offset == 450 and mem_b._last_prompt_tokens == 3_450

    # P0-R01 & P0-R03: `k=0` first-turn `GraphError` when over budget does NOT `KeyError`, and trims OLDEST tool output first (preserving latest Step 2 quote)!
    mem_b._last_prompt_tokens = 0
    mem_b._token_calibration_offset = 0
    msgs_err = [
        {"role": "system", "content": "You are a research agent."},
        {"role": "user", "content": "研究问题"},
        {"role": "assistant", "content": "Step 1", "tool_calls": [{"id": "e1", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "e1", "content": "OLD_STEP1_HEAD " + ("旧步骤长原文内容" * 600)},
        {"role": "assistant", "content": "Step 2", "tool_calls": [{"id": "e2", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "e2", "content": "LATEST_STEP2_CRITICAL_CLAUSE " + ("最新原典核心条款" * 750)},
    ]
    wire_err, win_err = await mem_b.prepare_window(
        msgs_err,
        tail=[],
        tools=[],
        limits=WindowLimits(context=11000, max_input=9500, default_output=1000),
        max_tokens=1000,
    )
    assert win_err is not None
    err_tool_msgs = [m["content"] for m in wire_err if m.get("role") == "tool"]
    assert "[... trimmed on wire" in err_tool_msgs[0]  # Oldest Step 1 trimmed first under degraded graph lag!
    assert "LATEST_STEP2_CRITICAL_CLAUSE" in err_tool_msgs[1] and "[... trimmed on wire" not in err_tool_msgs[1]

    # P0-R02, P0-R04, P0-R06, P0-R07: Stateful mock V2 backend testing jump-fold prevention with `tools`,
    # unadopted `S6` vs committed `S2` isolation, cold-start continuation V2 sync, and async provider overflow 1-step fold retry!
    class StatefulV2Backend:
        def __init__(self, *, propose_jump_to: int = 0) -> None:
            self.ingested = 0
            self.pushes: list[list[dict[str, Any]]] = []
            self.propose_jump_to = propose_jump_to
            self.organized: dict[str, Any] = {}

        async def push(self, problem_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            self.pushes.append(turns)
            for t in turns:
                if t.get("role") == "tool" and t.get("step_num"):
                    self.ingested = max(self.ingested, int(t["step_num"]))
            last_cs = turns[-1].get("context_state") if turns and isinstance(turns[-1].get("context_state"), dict) else {}
            if self.ingested >= 2 and self.propose_jump_to > 0 and not last_cs.get("suppress_organizer"):
                self.organized = {
                    "version": 3,
                    "fold_upto_step": self.propose_jump_to,
                    "inputs_all_ready": True,
                    "task_state_markdown": "<task_state>\n### 1. **T**\n- 已就绪输入：[B1]\n- 还需要的输入：无\n- 还没完成的输出：报告\n</task_state>",
                    "subtask_clusters": [{"title": "T", "belief_ids": [1]}],
                    "memory_action": {"decision": "advance_fold", "fold_upto_step": self.propose_jump_to, "reason": "jump"},
                }
            nodes = [
                {
                    "id": s,
                    "role": "tool",
                    "belief": f"步骤{s}核心命题。",
                    "created_step": s,
                    "evidences_meta": [{"kind": "cached_source", "source_id": f"S{s}", "url": f"https://ex.org/{s}", "step": s}],
                }
                for s in range(1, self.ingested + 1)
            ]
            return {
                "problem_id": problem_id,
                "engine": "belief_v2",
                "n_turns_ingested": sum(len(p) for p in self.pushes),
                "ingested_steps": self.ingested,
                "nodes": nodes,
                "relations": [],
                "step_summaries": {str(s): {"step": s, "step_intent": f"完成第{s}步核查"} for s in range(1, self.ingested + 1)},
                "cached_sources_registry": {
                    f"S{s}": {"source_id": f"S{s}", "url": f"https://ex.org/{s}", "created_step": s, "inspect_calls": 1, "inspect_steps": [s], "preview_truncated": False}
                    for s in range(1, self.ingested + 1)
                },
                "task_state": {"organized": copy.deepcopy(self.organized)} if self.organized else {},
            }

        async def get(self, problem_id: str) -> dict[str, Any] | None:
            return await self.push(problem_id, [])

        async def close(self, problem_id: str) -> dict[str, Any]:
            return {}

    def _mk_5steps() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [
            {"role": "system", "content": "System prompt."},
            {"role": "user", "content": "综合分析五步证据。"},
        ]
        for s in range(1, 6):
            out.append({
                "role": "assistant",
                "content": [
                    {"type": "reasoning", "encrypted_content": f"ENC_S{s}_" + ("x" * 120), "summary": [{"type": "summary_text", "text": f"think {s}"}]},
                    {"type": "function_call", "call_id": f"k{s}", "name": "read_source", "arguments": "{}"},
                ],
                "tool_calls": [{"id": f"k{s}", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}],
            })
            out.append({"role": "tool", "tool_call_id": f"k{s}", "content": f"RAW_MARKER_S{s} " + ("长段证据原文" * 260)})
        return out

    # P0-R02A: Messages alone < 95%, but `tools` schema pushes total > 95% -> Judge jump-fold to k=4 MUST BE SUPPRESSED & only Step 1 folded!
    msgs_5 = _mk_5steps()
    big_tools = [{"type": "function", "function": {"name": "heavy_tool", "description": " schema_field " * 550}}]
    probe_b = StatefulV2Backend(propose_jump_to=0)
    cfg_r2 = _mk_pg_cfg(9200)
    mem_probe = BCGMemory(cfg_r2, tmp_path / "probe", "s_probe", backend=probe_b, render_style="v1")
    _, win_probe = await mem_probe.prepare_window(
        copy.deepcopy(msgs_5), tail=[], tools=big_tools,
        limits=WindowLimits(context=20000, max_input=20000, default_output=1000), max_tokens=1000,
    )
    assert win_probe is not None
    tight_lim = int(win_probe.tokens / 0.965)  # Total WITH tools is ~96.5% (>95%), while without big_tools it is <85%!

    jump_b = StatefulV2Backend(propose_jump_to=4)
    cfg_tight = _mk_pg_cfg(tight_lim)
    mem_jump = BCGMemory(cfg_tight, tmp_path / "jump", "s_jump", backend=jump_b, render_style="v1")
    await mem_jump.prepare_window(
        copy.deepcopy(msgs_5), tail=[], tools=big_tools,
        limits=WindowLimits(context=tight_lim + 2000, max_input=tight_lim, default_output=1000), max_tokens=1000,
    )
    # Judge jump-fold to 4 was suppressed (`jump_b.organized == {}`, `tsg_advanced is False`); safety valve folded strictly from earliest Step 1 without jumping to 4!
    assert jump_b.organized == {}
    assert mem_jump._prefix_decision_meta.get("tsg_advanced") is False
    assert 1 <= mem_jump._prefix_folded_upto_step < 4

    # P0-R06: Committed `S2` (containing user prohibition constraint) MUST survive when background snapshot already holds unadopted `S6` (`k=6`) and safety valve slides `k=2 -> 3`!
    iso_b = StatefulV2Backend()
    mem_iso = BCGMemory(cfg_tight, tmp_path / "iso", "s_iso", backend=iso_b, render_style="v1")
    await mem_iso._sync_graph_steps(msgs_5, up_to_completed_step=4, suppress_organizer=True)
    committed_s2 = {
        "version": 3,
        "fold_upto_step": 2,
        "inputs_all_ready": False,
        "task_state_markdown": "<task_state>\n### 1. **核心核查**\n- 已就绪输入：[B1, B2]\n- 还需要的输入：补查S4\n- 还没完成的输出：对比表\n\n### 2. 已排除假设与硬性约束\n硬性禁引条件：严禁引用失效草案X99。\n</task_state>",
        "subtask_clusters": [{"title": "核心核查", "belief_ids": [1, 2]}],
    }
    mem_iso._committed_ts_org = copy.deepcopy(committed_s2)
    mem_iso._prefix_folded_upto_step = 2
    # Simulate background worker writing unadopted future `S6` (`fold_upto_step=6, inputs_all_ready=True`) into `snapshot`!
    mem_iso.snapshot["task_state"] = {
        "organized": {
            "version": 3,
            "fold_upto_step": 6,
            "inputs_all_ready": True,
            "task_state_markdown": "<task_state>\n### 1. **未来未提交版本**\n- 还需要的输入：无\n</task_state>",
        }
    }
    ts_at_3 = render_prefix_task_state(mem_iso.snapshot, fold_upto_step=3, committed_ts_org=mem_iso._committed_ts_org)
    assert ts_at_3 is not None
    assert "严禁引用失效草案X99" in ts_at_3  # Committed S2 constraint preserved!
    assert "Step 3: 完成第3步核查" in ts_at_3  # Step 3 incremental bridge appended!
    assert "未来未提交版本" not in ts_at_3
    assert not mem_iso._committed_inputs_ready(expected_user_count=1)  # Unadopted S6 is not telemetry for S2.

    # P0-R04: Provider `context_length_exceeded` triggers async 1-step prefix fold (`k=2 -> 3`) with ZERO wire tool trims!
    class OverflowOnceLLM:
        model = "gpt-5.4"

        def __init__(self) -> None:
            self.attempts = 0
            self.seen_msgs: list[list[dict[str, Any]]] = []

        async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.attempts += 1
            self.seen_msgs.append(copy.deepcopy(messages))
            if self.attempts == 1:
                exc = Exception("InvalidRequestError: context_length_exceeded: prompt is too long")
                exc.status_code = 400  # type: ignore[attr-defined]
                exc.code = "context_length_exceeded"  # type: ignore[attr-defined]
                raise exc
            return LLMResponse(content="Recovered cleanly after 1-step prefix fold!")

        async def stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            yield  # pragma: no cover

    mem_iso._frozen_prefix_graph_msg = {"role": "developer", "content": render_merged_prefix_belief_graph(mem_iso.snapshot, fold_upto_step=2, committed_ts_org=mem_iso._committed_ts_org)}
    mem_iso._frozen_prefix_task_state_msg = {"role": "developer", "content": render_prefix_task_state(mem_iso.snapshot, fold_upto_step=2, committed_ts_org=mem_iso._committed_ts_org) or ""}
    ov_llm = OverflowOnceLLM()
    bcg_cli = BCGClient(ov_llm, mem_iso, limits=WindowLimits(context=40_000, max_input=30_000, default_output=2_000))
    resp_ov = await bcg_cli.chat(copy.deepcopy(msgs_5), tools=[], max_tokens=2_000)
    assert "Recovered cleanly" in (resp_ov.content or "")
    assert ov_llm.attempts == 2
    assert mem_iso._prefix_folded_upto_step == 3  # Folded strictly 1 step (k=2 -> 3)!
    retry_blob = "\n".join(str(m.get("content") or "") for m in ov_llm.seen_msgs[1])
    assert "RAW_MARKER_S3" not in retry_blob and "RAW_MARKER_S4" in retry_blob and "RAW_MARKER_S5" in retry_blob
    assert mem_iso.last_event["compaction_window"].get("wire_tool_trims", 0) == 0
    assert mem_iso.last_event["memory_decision"]["fold_upto_step"] == 3  # Audit event consistent (`P2-R05`)!

    # P0-R07: Cold-start continuation uses V2 `_sync_graph_steps` capped at `t-1` (`4`, NOT `5`) preserving native `encrypted_content`!
    cold_b = StatefulV2Backend()
    mem_cold = BCGMemory(cfg_r2, tmp_path / "cold_cont", "s_cold", backend=cold_b, render_style="v1")
    msgs_cold_cont = [
        *copy.deepcopy(msgs_5),
        {"role": "assistant", "content": "# 阶段性报告前半部分\n未完待续正文", "finish_reason": "length"},
        {
            "role": "user",
            "bcg_origin": "runtime_nudge",
            "content": "[system reminder] Your previous reply hit the output token limit and was cut off mid-sentence. Continue directly from where you stopped.",
        },
    ]
    await mem_cold.prepare_window(
        msgs_cold_cont, tail=[], tools=[],
        limits=WindowLimits(context=40_000, max_input=30_000, default_output=2_000), max_tokens=2_000,
    )
    assert mem_cold._ingested_steps == 4  # Strictly capped at t-1 = 4 (Step 5 lacks Step 6 lookahead)!
    pushed_asst_turns = [t for batch in cold_b.pushes for t in batch if t.get("role") == "assistant"]
    assert any("native_blocks" in t for t in pushed_asst_turns)  # Native V2 wire protocol used, NOT legacy XML `_ingest`!

    # P0-R15: Mid-step `continuations` native blocks preserved + report stitching across 5 (>4) intervening tool turns & <800 char prefix!
    step_with_cont = Step(
        start=2,
        assistant={"role": "assistant", "content": [{"type": "reasoning", "encrypted_content": "ENC_PART_A", "summary": []}, {"type": "text", "text": "前半段草稿"}]},
        calls={"fc_cont": {"id": "fc_cont", "name": "read_source", "arguments": {"source_id": "S1"}}},
        results=[{"role": "tool", "tool_call_id": "fc_cont", "content": "S1 verified text"}],
        continuations=[{
            "role": "assistant",
            "content": [
                {"type": "reasoning", "encrypted_content": "ENC_PART_B", "summary": []},
                {"type": "function_call", "call_id": "fc_cont", "name": "read_source", "arguments": "{\"source_id\": \"S1\"}"},
            ],
        }],
    )
    v2_wire = build_step_wire_turns(1, step_with_cont, None)
    nb_types_and_encs = [(b.get("type"), b.get("encrypted_content"), b.get("call_id")) for b in v2_wire[0]["native_blocks"]]
    assert ("reasoning", "ENC_PART_A", None) in nb_types_and_encs
    assert ("reasoning", "ENC_PART_B", None) in nb_types_and_encs
    assert ("function_call", None, "fc_cont") in nb_types_and_encs

    stitch_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "撰写完整报告"},
        {"role": "assistant", "content": "## 第一章 制度溯源\n" + ("核心论证段落。" * 25), "finish_reason": "length"},
        {"role": "user", "bcg_origin": "runtime_nudge", "content": "[system reminder] Continue."},
    ]
    for ti in range(1, 6):  # 5 intervening tool turns (previously failed >4 cap!)
        stitch_msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"st{ti}", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]})
        stitch_msgs.append({"role": "tool", "tool_call_id": f"st{ti}", "content": "verified"})
    tail_part = "\n## 第二章 实证对比\n最终结论完整闭环。"
    stitch_msgs.append({"role": "assistant", "content": tail_part, "finish_reason": "stop"})
    stitched = stitch_orphaned_truncation_chunks(stitch_msgs, tail_part)
    assert "## 第一章 制度溯源" in stitched and "## 第二章 实证对比" in stitched








@pytest.mark.asyncio
async def test_round3_adversarial_counterexamples(tmp_path: Path) -> None:
    """Verify all Round 3 cross-module fixes:
    1. P0-R3-01: `on_before_llm` prewarm + per-call `tail` + `tools` never prematurely jump-folds before `BCGClient._project`,
       and background `_sync_graph_steps` includes `_known_wire_tools_tokens` + `PREFIX_GRAPH_CONTEXT_GUIDE` when deciding `suppress_organizer`.
    2. P0-R3-02: Server `task_state_organized_history` preserves `S_3` when unadopted `S_7` exists, Judge `"hold"` clears stale
       `memory_action`, and safety-valve slides / checkpoint `_save`+`_load` at `{}` never promote unadopted `S_7`.
    3. P0-R3-03: Transient `GraphError` at `k=0, ingested=6` folds `1..6` via safety valve instead of `_reset()`, and `>=2`
       `retry_prefix_overflow` step-folds still allow `window.retry_overflow` wire trim via independent `wire_trim_retries`.
    4. P0-R3-04: Non-tautological entity/quote checks, qualitative supersession guard, Chinese/English unit-scale multipliers
       (`8.7万亿元` vs `8.7亿元`, `0.25` vs `0.25%`, `50元` vs `50万元`, `8.7 trillion` vs `8.7 million`), statutory sub-clauses `(a)` vs `(b)`,
       and expanded negations (`no difference`, `without`, `无差异`, `并非`).
    5. P1-R3-05: Unbolded `### 2. 子任务二` blocks write lock while standalone `**Section 2: Ruled-Out Assumptions**` allows lock.
    6. P1-R3-06: Redirected batch `web_fetch`, `[exit code 1]` Python failure, quota-exhausted failure recovery guard, and Step `s+1`
       continuation lookahead native blocks.
    """
    import copy

    from bcg.construct.unified.graph_builder import (
        BeliefGraphBuilder,
        detect_tool_failure,
        extract_lossless_acronyms,
        extract_lossless_numeric_tokens,
        is_lossless_proposition_cover,
        resolve_provenance_deterministic,
        sanitize_phantom_belief_and_source_refs,
    )
    from bcg.construct.unified.task_organizer import (
        are_all_subtask_external_inputs_ready,
        verify_and_extract_pruned_beliefs,
    )
    from workflows.stateful_react_agent.bcg.llm import BCGClient
    from workflows.stateful_react_agent.bcg.messages import Step
    from workflows.stateful_react_agent.bcg.prefix_graph import (
        build_step_wire_turns,
        render_merged_prefix_belief_graph,
    )
    from workflows.stateful_react_agent.bcg.runtime import (
        BCGMemory,
        BCGObserver,
        BCGSettings,
        GraphError,
    )
    from workflows.stateful_react_agent.bcg.window import WindowLimits

    # 1. P0-R3-04: Numeric scale multipliers, unit disjointness, statutory subclauses, negations, and non-tautological entity check
    assert not (extract_lossless_numeric_tokens("规模为8.7万亿元。") <= extract_lossless_numeric_tokens("规模为8.7亿元。"))
    assert not (extract_lossless_numeric_tokens("样本为5万例。") <= extract_lossless_numeric_tokens("样本为5例。"))
    assert not (extract_lossless_numeric_tokens("GDP reached 8.7 trillion.") <= extract_lossless_numeric_tokens("GDP reached 8.7 million."))
    assert not (extract_lossless_numeric_tokens("系数为0.25。") <= extract_lossless_numeric_tokens("费率为0.25%。"))
    assert not (extract_lossless_numeric_tokens("费率为0.25%。") <= extract_lossless_numeric_tokens("系数为0.25。"))
    assert not (extract_lossless_numeric_tokens("罚款50元。") <= extract_lossless_numeric_tokens("罚款50万元。"))
    assert not (extract_lossless_acronyms("Pursuant to Art. 4(1)(a), exempt.") <= extract_lossless_acronyms("Pursuant to Art. 4(1)(b), exempt."))
    assert not is_lossless_proposition_cover(
        "Alice Smith exempted the rule under 《甲法》.",
        ["Alice Smith", "甲法"],
        "The rule applies.",
        ["Alice Smith", "甲法"],
    )
    assert not is_lossless_proposition_cover("Treatment showed no difference in mortality.", None, "Treatment showed difference in mortality.")
    assert not is_lossless_proposition_cover("两组死亡率无差异。", None, "两组死亡率有显著差异。")
    assert not is_lossless_proposition_cover("该条款并非强制性规定。", None, "该条款属于强制性规定。")

    # Layer-2 qualitative supersession guard: unrelated clause on same S1 or tentative hypothesis cannot be wiped
    q_nodes = {
        1: {"id": 1, "role": "tool", "belief": "未成年人不得独立签约，监护人书面同意的除外。", "stance": "confirmed", "entities": ["未成年人"], "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        2: {"id": 2, "role": "tool", "belief": "法人变更登记应当在三十日内申请。", "stance": "confirmed", "entities": ["法人"], "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 2}]},
        3: {"id": 3, "role": "assistant", "belief": "吉藏在《二谛义》中可能采用约教二谛框架解释该分歧。", "stance": "possible", "entities": ["吉藏", "二谛义"], "evidences_meta": []},
        4: {"id": 4, "role": "assistant", "belief": "时间线已完成初步梳理。", "stance": "probable", "entities": [], "evidences_meta": []},
    }
    pruned_q = verify_and_extract_pruned_beliefs(
        "superseded: [B1] -> [B2]\nsuperseded: [B3] -> [B4]",
        allowed_belief_ids={1, 2, 3, 4},
        protected_ids=set(),
        substantive_nodes=q_nodes,
        relations=[],
    )
    assert 1 not in pruned_q and 3 not in pruned_q

    cleaned_md = sanitize_phantom_belief_and_source_refs(
        "依据 [B1]–B999 与 primary_doc: S1, S99 及 (S1, S99) 得出结论。",
        {1, 2},
        {"S1"},
    )
    assert "B999" not in cleaned_md and "S99" not in cleaned_md and "S1" in cleaned_md

    # 2. P1-R3-05: Unbolded `### 2. 子任务二` vs standalone `**Section 2: Ruled-Out Assumptions**`
    ts_unbolded_sub2 = (
        "<task_state>\n"
        "### 1. 子任务一\n- 还需要的输入：无\n- 已就绪输入：[B1]\n- 还没完成的输出：成文\n\n"
        "### 2. 子任务二\n- 还需要的输入：需补查2024年统计表\n- 已就绪输入：[B2]\n- 还没完成的输出：核对\n"
        "</task_state>"
    )
    assert are_all_subtask_external_inputs_ready(ts_unbolded_sub2) is False

    ts_bold_sec2 = (
        "<task_state>\n"
        "1. **子任务一**\n- Ready inputs: [B1]\n- Needed inputs: None\n- Pending outputs: Draft\n\n"
        "**Section 2: Ruled-Out Assumptions**\n"
        "- Needed inputs: This explanatory note in Section 2 is not a subtask.\n"
        "</task_state>"
    )
    assert are_all_subtask_external_inputs_ready(ts_bold_sec2) is True

    # 3. P1-R3-06: Redirected batch web_fetch, Python nonzero exit code, quota exhaustion, and Step s+1 continuation lookahead
    batch_redirect_out = (
        "Source: https://publisher.example.org/final-paper\n"
        "Source ID: S1\n"
        "Lines: 120\n"
        "Section 1 discusses URL: https://cited-inside-body.example.org/ref in body text.\n\n"
        "URL: https://paywall.example.com/locked\n"
        "HTTP 403 Forbidden"
    )
    prov_redir = resolve_provenance_deterministic(
        {"name": "web_fetch", "arguments": {"url": ["https://doi.org/10.1000/xyz", "https://paywall.example.com/locked"]}},
        batch_redirect_out,
        None,
        None,
        {},
        belief_text="Section 1 discusses findings in body text.",
    )
    assert prov_redir["source_id"] == "S1"

    py_err = detect_tool_failure(
        "run_python_code",
        "intermediate stdout\n--- STDERR ---\nZeroDivisionError: division by zero\n[exit code 1]",
        is_error=False,
    )
    assert py_err == "execution_error"
    quota_err = detect_tool_failure(
        "web_fetch",
        "Fetch budget exhausted (200/200 used). Do NOT call web_fetch again.",
        is_error=False,
    )
    assert quota_err == "budget_exhausted"

    # Real BeliefGraphBuilder verification of redirected batch web_fetch + Python exit code 1 + quota exhaustion!
    import bcg.construct.unified.graph_builder as bv2_mod

    orig_call_json = bv2_mod.call_responses_json

    def _stub_v2_llm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        msgs_arg = args[2] if len(args) >= 3 else kwargs.get("messages", [])
        sys_p = str((msgs_arg[0].get("content") if msgs_arg and isinstance(msgs_arg[0], dict) else "") or kwargs.get("system_prompt") or "")
        if "evidence_beliefs" in sys_p or "extract" in sys_p.lower():
            return {"step_intent": "batch check", "assistant_beliefs": [], "evidence_beliefs": []}
        return {"equivalents": [], "relations": [], "resolved_conflict_ids": []}

    bv2_mod.call_responses_json = _stub_v2_llm
    try:
        b_r3 = BeliefGraphBuilder(
            client=None,
            model="dummy",
            item_id="r3_b",
            options=SimpleNamespace(task_state_enabled=False),
        )
        b_r3.ingest_turn("user", "test question")
        s1_turns = build_step_wire_turns(
            1,
            Step(
                start=2,
                assistant={"role": "assistant", "content": "fetch"},
                calls={
                    "bf1": {"id": "bf1", "name": "web_fetch", "arguments": {"url": ["https://doi.org/10.1000/xyz", "https://paywall.example.com/locked"]}},
                    "py1": {"id": "py1", "name": "run_python_code", "arguments": {"code": "open('/sources/S1.txt'); 1/0"}},
                },
                results=[
                    {"role": "tool", "tool_call_id": "bf1", "content": batch_redirect_out},
                    {"role": "tool", "tool_call_id": "py1", "content": "--- STDERR ---\nZeroDivisionError: division by zero\n[exit code 1]"},
                ],
            ),
            None,
        )
        for t in s1_turns:
            b_r3.ingest_turn(t["role"], t["content"], turn_meta=t)
        # Redirected `doi.org` succeeded as `S1`, only `paywall.example.com/locked` & `py1` recorded in `failed_attempts`, and `S1` was NOT marked inspected by failed `py1`!
        fail_targets = [fa["target"] for fa in b_r3.failed_attempts]
        assert any("paywall.example.com/locked" in ft for ft in fail_targets)
        assert not any("doi.org" in ft for ft in fail_targets)
        assert b_r3.source_registry["S1"]["inspect_calls"] == 0

        # Step 2: quota-exhausted web_fetch on paywall URL must NOT stamp `succeeded_step` on Step 1's 403 failure!
        s2_turns = build_step_wire_turns(
            2,
            Step(
                start=4,
                assistant={"role": "assistant", "content": "retry paywall"},
                calls={"bf2": {"id": "bf2", "name": "web_fetch", "arguments": {"url": "https://paywall.example.com/locked"}}},
                results=[{"role": "tool", "tool_call_id": "bf2", "content": "Fetch budget exhausted (200/200 used)."}],
            ),
            None,
        )
        for t in s2_turns:
            b_r3.ingest_turn(t["role"], t["content"], turn_meta=t)
        paywall_fa = next(fa for fa in b_r3.failed_attempts if "paywall.example.com/locked" in fa["target"])
        assert not paywall_fa.get("succeeded_step")
    finally:
        bv2_mod.call_responses_json = orig_call_json

    next_step_with_cont = Step(
        start=4,
        assistant={"role": "assistant", "content": [{"type": "reasoning", "encrypted_content": "LA_ENC_1", "summary": []}]},
        calls={"c_la": {"id": "c_la", "name": "read_source", "arguments": {}}},
        results=[],
        continuations=[{"role": "assistant", "content": [{"type": "reasoning", "encrypted_content": "LA_ENC_2", "summary": []}]}],
    )
    cur_step_simple = Step(
        start=2,
        assistant={"role": "assistant", "content": "step 1"},
        calls={"c1": {"id": "c1", "name": "web_search", "arguments": {"q": "x"}}},
        results=[{"role": "tool", "tool_call_id": "c1", "content": "[1] **T**\nURL: https://a.org\nsnippet"}],
    )
    la_wire = build_step_wire_turns(1, cur_step_simple, next_step_with_cont)
    la_encs = [b.get("encrypted_content") for b in la_wire[-1].get("lookahead_blocks", [])]
    assert "LA_ENC_1" in la_encs and "LA_ENC_2" in la_encs

    # 4. P0-R3-02 + P0-R3-01 + P0-R3-03: Unadopted S_7 isolation, transient GraphError at k=0 with ingested=4, and independent wire_trim_retries
    snap_hist = {
        "engine": "belief_v2",
        "ingested_steps": 7,
        "beliefs": [
            {"id": s, "role": "tool", "belief": f"步骤{s}核心事实记录。", "stance": "confirmed", "step": s, "created_step": s, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": s}]}
            for s in range(1, 8)
        ],
        "relations": [],
        "step_summaries": {str(s): {"step": s, "step_intent": f"完成第{s}步核查", "tools": {"read_source": 1}, "belief_ids": [s]} for s in range(1, 8)},
        "cached_sources_registry": {"S1": {"source_id": "S1", "url": "https://a.org/s1", "title": "S1", "total_lines": 100, "created_step": 1, "inspect_steps": [1, 2, 3, 4]}},
        "failed_attempts_log": [],
        "task_state": {
            "version": 3,
            "organized": {
                "version": 3,
                "fold_upto_step": 7,
                "inputs_all_ready": True,
                "task_state_markdown": "<task_state>\n1. **未来未采纳S7**\n- **已就绪输入**：[B1]\n- **还需要的输入**：无\n- **还没完成的输出**：成文\n</task_state>",
                "pruned_belief_ids": [2],
                "memory_action": {"decision": "advance_fold", "prev_fold_upto_step": 3, "fold_upto_step": 7, "reason": "jump"},
            },
            "organized_history": {
                "3": {
                    "version": 3,
                    "fold_upto_step": 3,
                    "inputs_all_ready": False,
                    "task_state_markdown": "<task_state>\n1. **已提交S3约束**\n- **已就绪输入**：[B1], [B2]\n- **还需要的输入**：补查第四步档案\n- **还没完成的输出**：撰写分析\n</task_state>",
                    "pruned_belief_ids": [],
                    "memory_action": {"decision": "advance_fold", "prev_fold_upto_step": 0, "fold_upto_step": 3, "reason": "init"},
                }
            },
        },
    }

    class FlakyGetBackend:
        def __init__(self, snap: dict[str, Any], fail_get: bool = True) -> None:
            self.snap = snap
            self.fail_get = fail_get

        async def push(self, problem_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            if self.fail_get:
                raise GraphError("transient_push_timeout")
            return copy.deepcopy(self.snap)

        async def get(self, problem_id: str) -> dict[str, Any] | None:
            if self.fail_get:
                raise TimeoutError("transient_get_timeout")
            return copy.deepcopy(self.snap)

        async def select(self, *args: Any) -> dict[str, Any]:
            return {}

    lim_r3 = 8_000
    settings_r3 = BCGSettings(
        url="http://127.0.0.1:19999",
        retrieval="compaction",
        compaction_turns="all",
        recent_turns=2,
        task_state_enabled=True,
        compaction_route="prefix_graph",
        input_limit_tokens=lim_r3,
        task_contract_placement="user",
    )
    flaky_be = FlakyGetBackend(snap_hist, fail_get=True)
    mem_k0 = BCGMemory(settings_r3, tmp_path / "r3_k0", "s_k0", backend=flaky_be, render_style="v1")
    mem_k0.problem_id = "pid_k0"
    mem_k0.snapshot = copy.deepcopy(snap_hist)
    mem_k0._ingested_steps = 6
    mem_k0._prefix_folded_upto_step = 0
    mem_k0.verify_remote = True

    msgs_r3: list[dict[str, Any]] = [
        {"role": "system", "content": "System instructions."},
        {"role": "user", "content": "调查档案。"},
    ]
    for s in range(1, 8):
        cid = f"r3_{s}"
        msgs_r3.append({
            "role": "assistant",
            "content": [{"type": "function_call", "call_id": cid, "name": "read_source", "arguments": "{}"}],
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_source", "arguments": "{}"}}],
        })
        msgs_r3.append({"role": "tool", "tool_call_id": cid, "content": f"R3_STEP_{s}_RAW " + ("档案正文段落" * 240)})

    # P0-R3-03A: Transient GET timeout at `k=0, ingested=6` preserves local snapshot & folds earliest steps instead of resetting!
    _w_msgs_k0, _win_k0 = await mem_k0.prepare_window(
        msgs_r3,
        tail=[],
        tools=[{"type": "function", "function": {"name": "read_source", "description": "x" * 1200}}],
        limits=WindowLimits(context=10000, max_input=lim_r3, default_output=2000),
        max_tokens=2000,
    )
    assert mem_k0._prefix_folded_upto_step >= 1
    assert mem_k0._committed_ts_org == {}  # Never auto-promoted unadopted S_7!
    # Checkpoint save + load at `k > 0` with `_committed_ts_org == {}` must NOT auto-promote `S_7`!
    mem_k0._save()
    mem_k0_reloaded = BCGMemory(settings_r3, tmp_path / "r3_k0", "s_k0", backend=flaky_be, render_style="v1")
    assert mem_k0_reloaded._committed_ts_org == {}
    assert not mem_k0_reloaded._committed_inputs_ready(expected_user_count=1)

    # P0-R3-02 + P0-R3-01: When S_3 is committed and S_7 (`prev_fold_upto_step: 3 -> 7`) is unadopted,
    # `on_before_llm` prewarm + `tail` pushing >95% refuses jump-fold to 7, slides 3 -> 4, AND subsequent <95% turn refuses stale `prev_fold_upto_step: 3`!
    ok_be = FlakyGetBackend(snap_hist, fail_get=False)
    mem_s3 = BCGMemory(settings_r3, tmp_path / "r3_s3", "s_s3", backend=ok_be, render_style="v1")
    mem_s3.problem_id = "pid_s3"
    mem_s3.acknowledged = [{"role": "system", "content": "init"}, {"role": "user", "content": "调查档案。"}]
    mem_s3.snapshot = copy.deepcopy(snap_hist)
    mem_s3._ingested_steps = 7
    mem_s3._prefix_folded_upto_step = 3
    mem_s3._committed_ts_org = copy.deepcopy(snap_hist["task_state"]["organized_history"]["3"])
    mem_s3._frozen_prefix_graph_msg = {
        "role": "developer",
        "content": render_merged_prefix_belief_graph(mem_s3.snapshot, fold_upto_step=3, committed_ts_org=mem_s3._committed_ts_org),
    }

    class DummyProvider:
        model = "dummy"

        async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
            return "ok"

    client_s3 = BCGClient(DummyProvider(), mem_s3, limits=WindowLimits(context=10000, max_input=lim_r3, default_output=2000))
    obs_s3 = BCGObserver(mem_s3)
    big_tools = [{"type": "function", "function": {"name": "read_source", "description": "T" * 3200}}]
    big_tail = {"role": "user", "transient": True, "content": "RETRY_ADDENDUM " * 180}
    # Prewarm without tail must NOT prematurely jump-fold `3 -> 7`!
    await obs_s3.on_before_llm(SimpleNamespace(messages=msgs_r3, metadata={}))
    assert mem_s3._prefix_folded_upto_step == 3
    await client_s3.chat([*msgs_r3, big_tail], tools=big_tools, max_tokens=2000)
    assert 4 <= mem_s3._prefix_folded_upto_step < 7
    assert mem_s3._committed_ts_org.get("fold_upto_step") == 3
    assert not mem_s3._committed_inputs_ready(expected_user_count=1)
    # Subsequent low-token turn must NOT adopt stale `S_7` whose `prev_fold_upto_step` was `3 != current k`!
    prev_after_slide = mem_s3._prefix_folded_upto_step
    await client_s3.chat(msgs_r3, tools=[], max_tokens=2000)
    assert mem_s3._prefix_folded_upto_step == prev_after_slide


@pytest.mark.asyncio
async def test_codex_round3_all_28_counterexamples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Directly verify all 28 P0/P1 counterexamples from Codex Round 3 review (`P0-01..P0-13`, `P1-01..P1-15`)."""
    import concurrent.futures
    import copy
    import threading

    import bcg.construct.unified.graph_builder as bv2_mod
    from bcg.construct.unified.graph_builder import (
        BeliefGraphBuilder,
        detect_tool_failure,
        entity_present_in_text,
        extract_belief_id_refs,
        extract_lossless_numeric_tokens,
        has_unmatched_polarity_or_exception,
        is_lossless_proposition_cover,
        is_meta_empty_non_belief,
        normalize_doc_url,
        sanitize_phantom_belief_and_source_refs,
        waterfill_tool_outputs,
    )
    from bcg.construct.unified.online import SessionManager, GraphBuildSettings
    from bcg.construct.unified.task_organizer import (
        are_all_subtask_external_inputs_ready,
        run_organizer_if_due,
        verify_and_extract_pruned_beliefs,
    )
    from frontier_agent.core.loop_types import Intervention
    from workflows.stateful_react_agent.bcg.client import GraphError
    from workflows.stateful_react_agent.bcg.llm import BCGClient
    from workflows.stateful_react_agent.bcg.messages import Step
    from workflows.stateful_react_agent.bcg.prefix_graph import (
        build_step_wire_turns,
        render_merged_prefix_belief_graph,
    )
    from workflows.stateful_react_agent.bcg.runtime import (
        BCGMemory,
        BCGObserver,
        BCGSettings,
        stitch_orphaned_truncation_chunks,
    )
    from workflows.stateful_react_agent.bcg.window import WindowLimits

    # 1. P0-09 + P0-10 + P0-11 + P0-12: Numeric leading signs, parallel English numbers, range regex, polarity/restriction swaps, boundary entity, newline/date stubs
    p_pos = extract_lossless_numeric_tokens("+5% growth")
    p_neg = extract_lossless_numeric_tokens("−5% growth")
    p_uns = extract_lossless_numeric_tokens("5% growth")
    assert "+5" in p_pos and "-5" in p_neg
    assert not (p_pos <= p_neg) and not (p_neg <= p_pos) and not (p_pos <= p_uns)

    en_23 = extract_lossless_numeric_tokens("Plan covers two and three facilities.")
    en_24 = extract_lossless_numeric_tokens("Plan covers two and four facilities.")
    assert {"2", "3"} <= en_23 and {"2", "4"} <= en_24 and not (en_23 <= en_24)

    raw_neg_yr = "变化 [B1] -5% 和 [B2] - 2024年。"
    assert extract_belief_id_refs(raw_neg_yr, {1, 2, 3, 4, 5}) == [1, 2]
    assert sanitize_phantom_belief_and_source_refs(raw_neg_yr, {1, 2, 3, 4, 5}, {"S1"}) == raw_neg_yr

    assert has_unmatched_polarity_or_exception("本条例不适用于个人，适用于企业。", "本条例适用于个人，不适用于企业。")
    assert has_unmatched_polarity_or_exception("适用范围仅限甲组。", "适用范围仅限乙组。")
    assert has_unmatched_polarity_or_exception("Parts are eligible except for minors.", "Parts are eligible except for adults.")
    assert not entity_present_in_text("York", "Yorkshire reported growth.")
    assert entity_present_in_text("York", "York reported growth.")
    assert not is_lossless_proposition_cover("York reported growth.", ["York"], "Yorkshire reported growth.")

    assert not is_meta_empty_non_belief("该摘要未提供可用证据\n法规规定应公开。")
    stub_date_nodes = {
        1: {"id": 1, "role": "tool", "belief": "该摘要未提供细节。生效日期为2024年3月。", "stance": "confirmed", "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
        2: {"id": 2, "role": "tool", "belief": "关键增长率为45%。", "stance": "confirmed", "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]},
    }
    pruned_p12 = verify_and_extract_pruned_beliefs(
        "stub: [B1]\nexcluded: [B2] (already included elsewhere)",
        allowed_belief_ids={1, 2},
        protected_ids=set(),
        substantive_nodes=stub_date_nodes,
        relations=[],
    )
    assert pruned_p12 == set()

    # 2. P1-08 + P1-09 + P1-10 + P1-11 + P1-12 + P1-13: Waterfill floor, plain-string lookahead, write-lock missing ledger & multiline caveat, URL ;params & mixed-evidence URL filter
    wf_tight = waterfill_tool_outputs(["a" * 2000] * 8, total_budget=128)
    assert sum(len(x) for x in wf_tight) <= 128

    plain_la_step = Step(
        start=4,
        assistant={"role": "assistant", "content": "继续核对原始统计表"},
        calls={"c_plain": {"id": "c_plain", "name": "read_source", "arguments": {"source_id": "S1"}}},
        results=[],
    )
    base_step1 = Step(
        start=2,
        assistant={"role": "assistant", "content": "检索"},
        calls={"c0": {"id": "c0", "name": "web_search", "arguments": {"q": "x"}}},
        results=[{"role": "tool", "tool_call_id": "c0", "content": "[1] **T**\nURL: https://a.org\ns"}],
    )
    wire_la_plain = build_step_wire_turns(1, base_step1, plain_la_step)
    assert any(b.get("type") == "function_call" and b.get("call_id") == "c_plain" for b in (wire_la_plain[1].get("lookahead_blocks") or []))

    assert are_all_subtask_external_inputs_ready(
        "<task_state>\n1. **任务甲**\n- Needed inputs: None\n- Pending outputs: Draft\n\n2. **任务乙**\n- 暂待核查\n</task_state>"
    ) is False
    assert are_all_subtask_external_inputs_ready(
        "<task_state>\n1. **任务甲**\n- Needed inputs: None\n  - Still need the original record.\n- Pending outputs: Draft\n</task_state>"
    ) is False

    assert normalize_doc_url("https://a.org/c;v=4") != normalize_doc_url("https://a.org/c;v=2")
    assert detect_tool_failure("web_search", "No results found for: ecology") == "empty_result"
    assert detect_tool_failure("read_source", "[tool call skipped] exceeded the per-turn tool-call cap") == "tool_skipped"
    assert detect_tool_failure(
        "find_in_source",
        "Source: https://a.org/s1\nSource ID: S1\nSearch mode: all; 3 matching lines; offset=5; newly returned characters=0.\nNo matching text in this page of cached-source matches.",
    ) == "empty_result"
    assert detect_tool_failure(
        "web_search",
        "[1] **Hit**\nURL: https://a.org/hit\nSnippet\n\nNo results found for: second_query",
    ) is None

    mixed_ev_snap = {
        "engine": "belief_v2",
        "ingested_steps": 2,
        "beliefs": [
            {"id": 1, "role": "tool", "belief": "企业利润增加25%。", "stance": "possible", "step": 1, "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": "https://b.example.org/p", "step": 1}]},
            {"id": 2, "role": "tool", "belief": "企业利润增加25%且适用A条款。", "stance": "confirmed", "step": 2, "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://a.example.org/doc", "step": 2}, {"kind": "search_snippet", "url": "https://b.example.org/p", "step": 1}]},
            {"id": 3, "role": "tool", "belief": "证券交易按季度申报。", "stance": "confirmed", "step": 2, "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S2", "url": "https://b.example.org/p", "step": 2}]},
        ],
        "relations": [],
        "cached_sources_registry": {
            "S1": {"source_id": "S1", "url": "https://a.example.org/doc", "created_step": 2, "inspect_steps": [2]},
            "S2": {"source_id": "S2", "url": "https://b.example.org/p", "created_step": 2, "inspect_steps": [2]},
        },
        "task_state": {},
    }
    rendered_mixed = render_merged_prefix_belief_graph(mixed_ev_snap, fold_upto_step=2)
    assert "[B1]" in rendered_mixed  # Mixed snippet URL B on B2 must NOT pretend S2 covered B1 (`P1-13B`)!

    # 3. P0-01 + P1-06 + P0-13: Concurrent SessionManager GET during paused extraction + rollback & mixed invalid JSON schema rollback
    entered_extract = threading.Event()
    release_extract = threading.Event()

    def _pausing_then_failing_llm(client: Any, model: str, msgs: Any, **kwargs: Any) -> dict[str, Any]:
        entered_extract.set()
        release_extract.wait(timeout=5.0)
        raise RuntimeError("simulated_extract_crash")

    monkeypatch.setattr(bv2_mod, "call_responses_json", _pausing_then_failing_llm)
    opts_tx = GraphBuildSettings()
    opts_tx.engine = "belief_v2"
    opts_tx.task_state_enabled = False
    mgr_tx = SessionManager(output_root=tmp_path / "tx_graphs", options=opts_tx, client=None, model="dummy", embedder=None)
    mgr_tx.push_many([{"problem_id": "pid_tx", "role": "user", "content": "并发事务测试"}])
    step1_pair = [
        {**t, "problem_id": "pid_tx"}
        for t in build_step_wire_turns(1, base_step1, None)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_post = pool.submit(mgr_tx.push_many, step1_pair)
        assert entered_extract.wait(timeout=3.0)
        fut_get = pool.submit(mgr_tx.get_graph, "pid_tx")
        # GET must block behind `sess.exclusive()`, NEVER observing uncommitted `ingested_steps=1`!
        assert not fut_get.done()
        release_extract.set()
        with pytest.raises(RuntimeError, match="simulated_extract_crash"):
            fut_post.result(timeout=3.0)
        snap_after_rb = fut_get.result(timeout=3.0)
    assert snap_after_rb is not None and snap_after_rb.get("ingested_steps") == 0 and snap_after_rb.get("n_turns_ingested") == 1

    # P0-13: Mixed valid + invalid `call_index=99` or `call_index=True` triggers schema error -> rollback!
    bad_payloads = iter([
        {"step_intent": "x", "assistant_beliefs": [], "evidence_beliefs": [{"call_index": 1, "belief": "有效"}, {"call_index": 99, "belief": "越界"}]},
        {"step_intent": "x", "assistant_beliefs": [], "evidence_beliefs": [{"call_index": True, "belief": "布尔索引"}]},
        {"step_intent": None, "assistant_beliefs": ["wrong"], "evidence_beliefs": []},
    ])

    def _bad_schema_llm(client: Any, model: str, msgs: Any, **kwargs: Any) -> dict[str, Any]:
        val_fn = kwargs.get("json_validator")
        obj = next(bad_payloads)
        if callable(val_fn):
            val_fn(obj)
        return obj

    monkeypatch.setattr(bv2_mod, "call_responses_json", _bad_schema_llm)
    b_p13 = BeliefGraphBuilder(client=None, model="dummy", item_id="p13")
    b_p13.ingest_turn("user", "schema test")
    for _ in range(3):
        for t in build_step_wire_turns(1, base_step1, None)[:1]:
            b_p13.ingest_turn(t["role"], t["content"], turn_meta=t)
        with pytest.raises(ValueError):
            t_tool = build_step_wire_turns(1, base_step1, None)[1]
            b_p13.ingest_turn(t_tool["role"], t_tool["content"], turn_meta=t_tool)
        assert b_p13._step_counter == 0

    # P1-11: Organizer returning `<pruned_beliefs>none</pruned_beliefs>` without valid `<task_state>` subtasks must NOT commit fold!
    import bcg.construct.unified.task_organizer as tsg2_mod

    monkeypatch.setattr(tsg2_mod, "call_responses_json", lambda *a, **kw: {"decision": "fold", "fold_upto_step": 2, "reason": "ok"})
    monkeypatch.setattr(tsg2_mod, "call_responses_text", lambda *a, **kw: "<pruned_beliefs>none</pruned_beliefs>")
    b_p11 = BeliefGraphBuilder(
        client=None,
        model="dummy",
        item_id="p11",
        options=SimpleNamespace(task_state_enabled=True, task_state_organizer={"enabled": True, "wakeup_mode": "periodic", "min_turns": 3, "interval_turns": 3}),
    )
    b_p11.original_question = "test"
    b_p11._step_counter = 4
    b_p11.graph.add_belief({"id": 1, "node_type": "belief", "role": "tool", "belief": "Fact", "stance": "confirmed", "step": 1, "created_step": 1, "evidences_meta": []})
    assert run_organizer_if_due(b_p11) is False
    assert not b_p11.graph.task_state_organized

    # 4. P0-02 + P0-03 + P0-04 + P0-05 + P0-06 + P0-07 + P0-08 + P1-02 + P1-03 + P1-04 + P1-05 + P1-14
    # P0-08: Real AgentCore normalizer format (NO `finish_reason` on assistant message!) stitched via continuation nudge!
    real_loop_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "撰写完整报告"},
        {"role": "assistant", "content": [{"type": "text", "text": "## 第一部分 核心制度\n" + ("详实制度分析内容。" * 20)}]},
        {"role": "user", "content": "[system reminder] Your previous reply hit the output token limit and was cut off mid-sentence. Continue seamlessly."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "rc1", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "rc1", "content": "verified clause"},
        {"role": "assistant", "content": "\n## 第二部分 最终结论\n完整收束。"},
    ]
    stitched_real = stitch_orphaned_truncation_chunks(real_loop_msgs, "\n## 第二部分 最终结论\n完整收束。")
    assert "## 第一部分 核心制度" in stitched_real and "## 第二部分 最终结论" in stitched_real

    # P0-02: `k=0`, `_committed_ts_org={}`, background has `S3` (`fold_upto_step=3, inputs_all_ready=True`), safety valve slides `0 -> 3`: NEVER promotes `S3`!
    snap_s3_unadopted = {
        "engine": "belief_v2",
        "ingested_steps": 4,
        "beliefs": [{"id": i, "role": "tool", "belief": f"事实{i}", "stance": "confirmed", "step": i, "created_step": i, "evidences_meta": []} for i in range(1, 5)],
        "relations": [],
        "step_summaries": {str(i): {"step": i, "step_intent": f"意图{i}", "tools": {"read_source": 1}, "belief_ids": [i]} for i in range(1, 5)},
        "cached_sources_registry": {},
        "failed_attempts_log": [],
        "task_state": {
            "version": 3,
            "organized": {
                "version": 3,
                "fold_upto_step": 3,
                "inputs_all_ready": True,
                "task_state_markdown": "<task_state>\n1. **UNACCEPTED_S3**\n- Needed inputs: None\n- Ready inputs: [B1]\n- Pending outputs: X\n</task_state>",
                "pruned_belief_ids": [],
                "memory_action": {"decision": "advance_fold", "prev_fold_upto_step": 0, "fold_upto_step": 3, "reason": "bg"},
            },
        },
    }

    class StaticSnapBackend:
        def __init__(self, s: dict[str, Any]) -> None:
            self.s = s
            self.pushes: list[Any] = []

        async def push(self, pid: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            self.pushes.append(turns)
            return copy.deepcopy(self.s)

        async def get(self, pid: str) -> dict[str, Any]:
            return copy.deepcopy(self.s)

        async def select(self, *a: Any) -> dict[str, Any]:
            return {}

    lim_p02 = 5_000
    set_p02 = BCGSettings(
        url="http://127.0.0.1:19999",
        retrieval="compaction",
        compaction_turns="all",
        recent_turns=2,
        task_state_enabled=True,
        compaction_route="prefix_graph",
        input_limit_tokens=lim_p02,
        task_contract_placement="user",
    )
    mem_p02 = BCGMemory(set_p02, tmp_path / "p02", "s_p02", backend=StaticSnapBackend(snap_s3_unadopted), render_style="v1")
    mem_p02.problem_id = "pid_p02"
    mem_p02.acknowledged = [{"role": "system", "content": "init"}, {"role": "user", "content": "调查甲公司。"}]
    mem_p02.snapshot = copy.deepcopy(snap_s3_unadopted)
    mem_p02._ingested_steps = 4
    msgs_p02: list[dict[str, Any]] = [{"role": "system", "content": "Sys"}, {"role": "user", "content": "调查甲公司。"}]
    for s in range(1, 5):
        cid = f"p02_{s}"
        msgs_p02.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]})
        msgs_p02.append({"role": "tool", "tool_call_id": cid, "content": f"RAW_S{s} " + ("长文段落" * 550)})
    w_p02, _ = await mem_p02.prepare_window(
        msgs_p02,
        tail=[],
        tools=[],
        limits=WindowLimits(context=7000, max_input=lim_p02, default_output=2000),
        max_tokens=2000,
    )
    assert mem_p02._prefix_folded_upto_step == 3
    assert mem_p02._committed_ts_org == {}
    assert "UNACCEPTED_S3" not in "\n".join(str(m.get("content") or "") for m in w_p02)

    # P0-03: Appending a second real human user question `Q2` NEVER resets `problem_id` or `folded_upto_step` across prewarm + prepare + sync!
    pid_before_q2 = mem_p02.problem_id
    msgs_with_q2 = [*msgs_p02, {"role": "user", "content": "补充对比乙公司，并统一使用美元。"}]
    await mem_p02.prewarm_prefix_graph(msgs_with_q2)
    await mem_p02.prepare_window(
        msgs_with_q2,
        tail=[],
        tools=[],
        limits=WindowLimits(context=20000, max_input=18000, default_output=2000),
        max_tokens=2000,
    )
    assert mem_p02.problem_id == pid_before_q2 and mem_p02._prefix_folded_upto_step == 3

    # P0-04: Cold-start continuation on `Q_new` (`total_steps == 1`) in same directory MUST reset `OLD` graph & preserve `Q_new` Step 1!
    mem_p02._save()
    mem_resumed_new = BCGMemory(set_p02, tmp_path / "p02", "s_p02", backend=StaticSnapBackend({"engine": "belief_v2", "ingested_steps": 0}), render_style="v1")
    msgs_qnew_cont: list[dict[str, Any]] = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "全新任务：分析丙机构预算。"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "qn1", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "qn1", "content": "QNEW_STEP1_VERBATIM_EVIDENCE"},
        {"role": "assistant", "content": "截断报告首段" * 40},
        {"role": "user", "bcg_origin": "runtime_nudge", "content": "[system reminder] Your previous response hit the token limit. Continue."},
    ]
    await mem_resumed_new.prewarm_prefix_graph(msgs_qnew_cont)
    proj_qnew, _ = await mem_resumed_new.prepare_window(
        msgs_qnew_cont,
        tail=[],
        tools=[],
        limits=WindowLimits(context=20000, max_input=18000, default_output=2000),
        max_tokens=2000,
    )
    qnew_blob = "\n".join(str(m.get("content") or "") for m in proj_qnew)
    assert "QNEW_STEP1_VERBATIM_EVIDENCE" in qnew_blob
    assert "事实1" not in qnew_blob and mem_resumed_new._prefix_folded_upto_step == 0

    # P0-05: Exact `limits.counter` (>95%) blocks Judge jump-fold `k=4`, AND `tools=None` on next turn clears previous tool overhead!
    mem_p05 = BCGMemory(
        BCGSettings(url="http://127.0.0.1:19999", retrieval="compaction", compaction_turns="all", recent_turns=2, task_state_enabled=True, compaction_route="prefix_graph", input_limit_tokens=10_000, task_contract_placement="user"),
        tmp_path / "p05",
        "s_p05",
        backend=StaticSnapBackend(snap_s3_unadopted),
        render_style="v1",
    )
    mem_p05.problem_id = "pid_p05"
    mem_p05.acknowledged = [{"role": "system", "content": "init"}, {"role": "user", "content": "调查甲公司。"}]
    mem_p05.snapshot = copy.deepcopy(snap_s3_unadopted)
    mem_p05._ingested_steps = 4
    def _exact_counter(m_list: list[dict[str, Any]], t_list: list[dict[str, Any]] | None) -> int:
        tool_c = 1_000 if t_list else 0
        raw_tools = sum(1 for m in m_list if m.get("role") == "tool")
        return 4_600 + raw_tools * 1_000 + tool_c

    await mem_p05.prepare_window(
        msgs_p02,
        tail=[],
        tools=[{"type": "function", "function": {"name": "read_source"}}],
        limits=WindowLimits(context=12000, max_input=10000, default_output=2000, counter=_exact_counter),
        max_tokens=2000,
    )
    assert mem_p05._prefix_folded_upto_step == 1  # Blocked jump-fold `0 -> 3`; folded strictly 1 step (`0 -> 1`, 8600 <= 9200)!
    assert mem_p05._committed_ts_org == {}
    # Next turn adds Step 5 (`raw_tools=4` at `k=1` -> `4600 + 4000 + 0 = 8600 <= 9500` with `tools=None`, whereas stale `1000` tools would be `9600 > 9500`)!
    msgs_p05_t2 = [
        *msgs_p02,
        {"role": "assistant", "content": "", "tool_calls": [{"id": "p05_5", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "p05_5", "content": "RAW_S5"},
    ]
    client_p05 = BCGClient(
        SimpleNamespace(model="dummy", chat=lambda *a, **kw: asyncio.sleep(0, result="ok")),
        mem_p05,
        limits=WindowLimits(context=12000, max_input=10000, default_output=2000, counter=_exact_counter),
    )
    await client_p05.chat(msgs_p05_t2, tools=None, max_tokens=2000)
    assert mem_p05._prefix_folded_upto_step == 1

    # P0-06: 5 consecutive provider `context_length_exceeded` rejections with `t=9, ingested=8` succeed after 5 step-folds!
    snap_9 = {
        "engine": "belief_v2",
        "ingested_steps": 8,
        "beliefs": [{"id": i, "role": "tool", "belief": f"节点{i}", "stance": "confirmed", "step": i, "created_step": i, "evidences_meta": []} for i in range(1, 9)],
        "relations": [],
        "step_summaries": {str(i): {"step": i, "step_intent": f"步{i}", "tools": {"read_source": 1}, "belief_ids": [i]} for i in range(1, 9)},
        "cached_sources_registry": {},
        "failed_attempts_log": [],
        "task_state": {},
    }
    mem_p06 = BCGMemory(
        BCGSettings(url="http://127.0.0.1:19999", retrieval="compaction", compaction_turns="all", recent_turns=2, task_state_enabled=True, compaction_route="prefix_graph", input_limit_tokens=50_000, task_contract_placement="user"),
        tmp_path / "p06",
        "s_p06",
        backend=StaticSnapBackend(snap_9),
        render_style="v1",
    )
    mem_p06.problem_id = "pid_p06"
    mem_p06.acknowledged = [{"role": "system", "content": "init"}, {"role": "user", "content": "九步调查"}]
    mem_p06.snapshot = copy.deepcopy(snap_9)
    mem_p06._ingested_steps = 8
    msgs_9: list[dict[str, Any]] = [{"role": "system", "content": "Sys"}, {"role": "user", "content": "九步调查"}]
    for s in range(1, 10):
        cid = f"s9_{s}"
        msgs_9.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]})
        msgs_9.append({"role": "tool", "tool_call_id": cid, "content": f"S9_RAW_{s}"})

    class RejectFiveTimesProvider:
        model = "dummy"

        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
            self.calls += 1
            if self.calls <= 5:
                raise ValueError("context_length_exceeded: maximum context length exceeded")
            return "recovered_after_5_folds"

    prov_5 = RejectFiveTimesProvider()
    client_p06 = BCGClient(prov_5, mem_p06, limits=WindowLimits(context=60000, max_input=50000, default_output=8000))
    assert await client_p06.chat(msgs_9, tools=[], max_tokens=4000) == "recovered_after_5_folds"
    assert mem_p06._prefix_folded_upto_step == 5 and prov_5.calls == 6

    # P0-07: Native Responses `list`-content continuation draft (`reasoning` + `text`) trims `text` middle & preserves `encrypted_content`!
    mem_p07 = BCGMemory(set_p02, tmp_path / "p07", "s_p07", backend=StaticSnapBackend({"engine": "belief_v2", "ingested_steps": 0}), render_style="v1")
    native_cont_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "写长报告"},
        {
            "role": "assistant",
            "content": [
                {"type": "reasoning", "encrypted_content": "KEEP_NATIVE_ENC_123", "summary": []},
                {"type": "text", "text": "长报告草稿正文段落" * 2400},
            ],
        },
        {"role": "user", "bcg_origin": "runtime_nudge", "content": "[system reminder] Your previous response hit the token limit. Continue."},
    ]
    w_msgs_p07, win_p07 = await mem_p07.prepare_window(
        native_cont_msgs,
        tail=[],
        tools=[],
        limits=WindowLimits(context=8000, max_input=6000, default_output=2000),
        max_tokens=2000,
    )
    assert win_p07 is not None and win_p07.tokens <= 6000 and not win_p07.audit().get("protected_over_budget")
    asst_p07 = next(m for m in w_msgs_p07 if m.get("role") == "assistant")
    assert isinstance(asst_p07["content"], list)
    assert any(b.get("encrypted_content") == "KEEP_NATIVE_ENC_123" for b in asst_p07["content"])

    # P1-02 + P1-03 + P1-04 + P1-05 + P1-14: UnsupportedHistory fallback, slow rollback observer zero-race, concurrent _persist, strict ACK, and degraded last_event sync
    dup_cid_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "异常历史测试"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "DUP_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "DUP_1", "content": "res1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "DUP_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "DUP_1", "content": "res2"},
    ]
    await mem_p07.prewarm_prefix_graph(dup_cid_msgs)
    fb_msgs_dup, fb_win_dup = await mem_p07.prepare_window(
        dup_cid_msgs,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12000, max_input=10000, default_output=2000),
        max_tokens=2000,
    )
    assert fb_win_dup is not None and len(fb_msgs_dup) >= 5

    # P1-03: Slow 30ms rollback observer returning `pop_last_message=True` NEVER leaks into background V2 ingest!
    rec_be = StaticSnapBackend({"engine": "belief_v2", "ingested_steps": 1})
    mem_p103 = BCGMemory(set_p02, tmp_path / "p103", "s_p103", backend=rec_be, render_style="v1")
    obs_p103 = BCGObserver(mem_p103)
    live_msgs_p103: list[dict[str, Any]] = [
        {"role": "user", "content": "回滚竞态测试"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "ok1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "ok1", "content": "ok_res"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "dup_rb", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
    ]
    await obs_p103.on_llm_response(SimpleNamespace(messages=live_msgs_p103, tool_calls=[{"id": "dup_rb"}], metadata={}, usage=None, finish_reason="tool_calls"))
    await asyncio.sleep(0.03)  # Simulate 30ms slow sibling rollback observer (> old 10ms timer!)
    interv_rb = Intervention(pop_last_message=True)
    if interv_rb.pop_last_message:
        live_msgs_p103.pop()
    await obs_p103.on_before_llm(SimpleNamespace(messages=live_msgs_p103, metadata={}))
    assert len(rec_be.pushes) == 0  # Rolled-back Step 2 lookahead was NEVER pushed!

    # P1-04: Concurrent `raw_results` mutation while `_persist()` runs in thread pool never raises `RuntimeError`!
    for i in range(80):
        mem_p103.raw_results[f"init_{i}"] = "x" * 200

    async def _mutator() -> None:
        for j in range(200):
            mem_p103.raw_results[f"live_{j}"] = "y" * 200
            await asyncio.sleep(0)

    await asyncio.gather(mem_p103._persist(), _mutator())
    assert (tmp_path / "p103" / "state.json").exists()

    # P1-05: Missing or malformed `ingested_steps` ACK raises `GraphError` without advancing `_ingested_steps`!
    mem_bad_ack = BCGMemory(set_p02, tmp_path / "bad_ack", "s_ack", backend=StaticSnapBackend({"problem_id": "x"}), render_style="v1")
    with pytest.raises(GraphError, match="v2_step_ack_mismatch"):
        await mem_bad_ack._sync_graph_steps(msgs_p02, up_to_completed_step=1)
    assert mem_bad_ack._ingested_steps == 0

    # P1-14: Degraded wire trim when graph server lags syncs `last_event["compaction_window"]["wire_tool_trims"]` and `degraded_graph_lag_trim`!
    class FailingPushBackend:
        async def push(self, *a: Any) -> dict[str, Any]:
            raise GraphError("down")

        async def get(self, *a: Any) -> dict[str, Any]:
            raise GraphError("down")

        async def select(self, *a: Any) -> dict[str, Any]:
            return {}

    mem_deg = BCGMemory(set_p02, tmp_path / "deg", "s_deg", backend=FailingPushBackend(), render_style="v1")
    _, win_deg = await mem_deg.prepare_window(
        msgs_p02,
        tail=[],
        tools=[],
        limits=WindowLimits(context=6000, max_input=4500, default_output=1500),
        max_tokens=1500,
    )
    assert win_deg is not None
    await mem_deg.finish_window(win_deg)
    assert mem_deg.last_event.get("degraded_graph_lag_trim") is True
    assert (mem_deg.last_event.get("compaction_window") or {}).get("wire_tool_trims", 0) >= 1


@pytest.mark.asyncio
async def test_codex_round4_all_counterexamples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end regression suite verifying 100% of Codex Round 4's 29 implementation counterexamples
    (`R4-P0-01..13`, `R4-P1-01..14`, `4.1`, `4.2`).
    """
    import copy
    import json
    from types import SimpleNamespace

    import bcg.construct.unified.graph_builder as bv2_mod
    from bcg.construct._shared.session import StreamingTrajectorySession
    from bcg.construct.unified.graph_builder import (
        BeliefGraphBuilder,
        call_responses_text,
        detect_tool_failure,
        extract_belief_id_refs,
        extract_lossless_numeric_tokens,
        has_unmatched_polarity_or_exception,
        is_lossless_proposition_cover,
        is_meta_empty_non_belief,
        normalize_doc_url,
    )
    from bcg.construct.unified.task_organizer import (
        are_all_subtask_external_inputs_ready,
        build_fold_judge_user_prompt,
        build_tsg_organizer_direct_user_prompt,
        sanitize_and_parse_direct_task_state,
        verify_and_extract_pruned_beliefs,
    )
    from frontier_agent.core.loop_types import AgentLoopResult
    from workflows.stateful_react_agent._runtime import force_final_answer
    from workflows.stateful_react_agent.bcg.llm import BCGClient
    from workflows.stateful_react_agent.bcg.prefix_graph import (
        recover_merged_belief,
        render_merged_prefix_belief_graph,
    )
    from workflows.stateful_react_agent.bcg.runtime import (
        BCGMemory,
        BCGSettings,
        stitch_orphaned_truncation_chunks,
    )
    from workflows.stateful_react_agent.bcg.window import (
        WindowLimits,
        _trim_wire_continuation_drafts,
    )

    class StaticV2Backend:
        def __init__(self, snap: dict[str, Any], *, exact_static: bool = False) -> None:
            self.snap = snap
            self.exact_static = exact_static
            self.steps_by_pid: dict[str, int] = {}
            self.pushes: list[tuple[str, list[dict[str, Any]]]] = []

        async def push(self, pid: str, batch: list[dict[str, Any]]) -> dict[str, Any]:
            self.pushes.append((pid, copy.deepcopy(batch)))
            out = copy.deepcopy(self.snap)
            if not self.exact_static and out.get("engine") == "belief_v2":
                cur_s = self.steps_by_pid.get(pid, 0) + sum(1 for t in batch if t.get("role") == "tool")
                self.steps_by_pid[pid] = cur_s
                out["ingested_steps"] = cur_s
            return out

        async def get(self, pid: str) -> dict[str, Any] | None:
            out = copy.deepcopy(self.snap)
            if not self.exact_static and pid in self.steps_by_pid and out.get("engine") == "belief_v2":
                out["ingested_steps"] = self.steps_by_pid[pid]
            return out

        async def select(self, *a: Any) -> dict[str, Any]:
            return {}

        async def close(self) -> None:
            return None

    base_settings = BCGSettings(
        url="http://127.0.0.1:19999",
        retrieval="compaction",
        compaction_turns="all",
        recent_turns=4,
        task_state_enabled=True,
        compaction_route="prefix_graph",
        input_limit_tokens=10_000,
        task_contract_placement="user",
    )

    # 1. R4-P0-01: Default `force_final_answer` rescue entry with real `BCGClient` runs without `NameError`!
    class RescueInnerLLM:
        model = "gpt-5.4"

        def __init__(self) -> None:
            self.seen_msgs: list[list[dict[str, Any]]] = []

        async def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kw: Any) -> Any:
            self.seen_msgs.append(copy.deepcopy(messages))
            return SimpleNamespace(
                content="Rescued complete report citing <belief_graph> and [B1].",
                tool_calls=[],
                finish_reason="stop",
                usage={"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340},
                response_metadata={},
            )

    mem_rescue = BCGMemory(
        base_settings,
        tmp_path / "r4_p001",
        "s_p001",
        backend=StaticV2Backend({
            "engine": "belief_v2",
            "ingested_steps": 1,
            "nodes": [{"id": 1, "role": "tool", "belief": "Core statutory rate is 14.5%.", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}],
            "relations": [],
        }),
        render_style="v1",
    )
    mem_rescue._prefix_folded_upto_step = 1
    mem_rescue._frozen_prefix_graph_msg = {"role": "developer", "content": "<belief_graph>\n- [B1] (evidence) Core statutory rate is 14.5%.\n</belief_graph>"}
    mem_rescue._frozen_prefix_task_state_msg = {"role": "developer", "content": "<task_state>\n1. **Rate** - Ready inputs: [B1]\n</task_state>"}
    inner_rescue = RescueInnerLLM()
    bcg_llm_rescue = BCGClient(
        inner_rescue,
        mem_rescue,
        limits=WindowLimits(context=20_000, max_input=10_000, default_output=2_000),
    )
    loop_res = AgentLoopResult(
        final_content="",
        stopped_by="max_turns",
        turns_used=10,
        messages=[
            {"role": "user", "content": "Determine statutory rate."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "rate=14.5%"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "confirmed"},
        ],
        metadata={},
    )
    rescued = await force_final_answer(loop_res, bcg_llm_rescue, timeout=5.0, task_description="Determine statutory rate.")
    assert "Rescued complete report" in rescued.final_content
    assert inner_rescue.seen_msgs and any("<belief_graph>" in str(m.get("content") or "") for m in inner_rescue.seen_msgs[0])

    # 2. R4-P0-02: `UnsupportedHistory` (reused tool_call_id) under high pressure (9,700 / 10,000) AND provider rejection never re-throws `UnsupportedHistory`!
    dup_id_msgs = [
        {"role": "user", "content": "Dup call ID test"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "DUP_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "DUP_1", "content": "A" * 4000},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "DUP_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "DUP_1", "content": "B" * 4000},
    ]
    mem_dup_hp = BCGMemory(base_settings, tmp_path / "r4_p002", "s_p002", backend=StaticV2Backend({"engine": "belief_v2", "ingested_steps": 0}), render_style="v1")
    _hp_msgs, hp_win = await mem_dup_hp.prepare_window(
        dup_id_msgs,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=lambda ms, ts: 9_700),
        max_tokens=2_000,
    )
    assert hp_win is not None and hp_win.details.get("unsupported_history") is True

    class RejectOnceInner:
        model = "gpt-5.4"

        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kw: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("InvalidRequestError: maximum context length exceeded")
            return SimpleNamespace(content="ok after trim", tool_calls=[], finish_reason="stop", usage={})

    rej_inner = RejectOnceInner()
    bcg_dup_client = BCGClient(
        rej_inner,
        mem_dup_hp,
        limits=WindowLimits(
            context=12_000,
            max_input=10_000,
            default_output=2_000,
            counter=lambda ms, ts: 9_000 if sum(len(str(m.get("content") or "")) for m in ms) > 6_000 else 6_000,
        ),
    )
    dup_resp = await bcg_dup_client.chat(dup_id_msgs)
    assert dup_resp.content == "ok after trim" and rej_inner.calls == 2

    # 3. R4-P0-03 (A, B, C): Inside-loop hard pre-send gate, 92% hysteresis on provider rejection, and <1000 physical budget guard!
    # 3A: Folding k=1 makes request LARGER (10,500 > 10,000) -> second request MUST BE BLOCKED before `inner.chat`!
    snap_huge = {
        "engine": "belief_v2",
        "ingested_steps": 1,
        "nodes": [{"id": 1, "role": "tool", "belief": "X" * 9000, "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}],
        "relations": [],
    }
    msgs_2st = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "s1", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "s1", "content": "short1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "s2", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "s2", "content": "short2"},
    ]
    sent_toks_a: list[int] = []

    class Provider3A:
        model = "gpt-5.4"

        async def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kw: Any) -> Any:
            has_bg = any(m.get("role") == "developer" and "<belief_graph>" in str(m.get("content") or "") for m in messages)
            tok = 10_500 if has_bg else 9_000
            sent_toks_a.append(tok)
            raise RuntimeError("context_length_exceeded")

    mem_3a = BCGMemory(base_settings, tmp_path / "r4_3a", "s_3a", backend=StaticV2Backend(snap_huge), render_style="v1")
    mem_3a.snapshot = copy.deepcopy(snap_huge)
    mem_3a._ingested_steps = 1
    client_3a = BCGClient(
        Provider3A(),
        mem_3a,
        limits=WindowLimits(
            context=12_000,
            max_input=10_000,
            default_output=2_000,
            counter=lambda ms, ts: 10_500 if any(m.get("role") == "developer" and "<belief_graph>" in str(m.get("content") or "") for m in ms) else 9_000,
        ),
    )
    with pytest.raises(ValueError, match="prefix_graph_irreducible_context_overflow"):
        await client_3a.chat(msgs_2st)
    assert sent_toks_a == [9_000]  # 10,500 was NEVER sent to provider!

    # 3B: Provider rejects at k=0 (9,450); k=1 gives 9,400 (>92%), k=2 gives 9,100 (<=92%) -> MUST fold straight to k=2 (9,100)!
    snap_3b = {
        "engine": "belief_v2",
        "ingested_steps": 2,
        "nodes": [{"id": i, "role": "tool", "belief": f"fact {i}", "created_step": i, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": i}]} for i in (1, 2)],
        "relations": [],
    }
    msgs_3st = [
        {"role": "user", "content": "Q"},
        *[
            m
            for idx_s in (1, 2, 3)
            for m in (
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{idx_s}", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"c{idx_s}", "content": f"res{idx_s}"},
            )
        ],
    ]
    sent_toks_b: list[int] = []

    def _cnt_3b(ms: list[dict[str, Any]], ts: Any) -> int:
        raw_tools = sum(1 for m in ms if m.get("role") == "tool")
        return {3: 9_450, 2: 9_400, 1: 9_100}.get(raw_tools, 9_100)

    class Provider3B:
        model = "gpt-5.4"

        async def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kw: Any) -> Any:
            tok = _cnt_3b(messages, tools)
            sent_toks_b.append(tok)
            if len(sent_toks_b) == 1:
                raise RuntimeError("context_length_exceeded")
            return SimpleNamespace(content="ok_9100", tool_calls=[], finish_reason="stop", usage={})

    mem_3b = BCGMemory(base_settings, tmp_path / "r4_3b", "s_3b", backend=StaticV2Backend(snap_3b), render_style="v1")
    mem_3b.snapshot = copy.deepcopy(snap_3b)
    mem_3b._ingested_steps = 2
    client_3b = BCGClient(Provider3B(), mem_3b, limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=_cnt_3b))
    resp_3b = await client_3b.chat(msgs_3st)
    assert resp_3b.content == "ok_9100"
    assert sent_toks_b == [9_450, 9_100] and mem_3b._prefix_folded_upto_step == 2

    # 3C: Physical remaining input budget < 1,000 (500 vs 980 tokens, and 0 vs 980 tokens) MUST NOT inflate limit to 1,000 or send!
    sent_3c = 0

    class Provider3C:
        model = "gpt-5.4"

        async def chat(self, *a: Any, **kw: Any) -> Any:
            nonlocal sent_3c
            sent_3c += 1
            return SimpleNamespace(content="bad", tool_calls=[], finish_reason="stop", usage={})

    mem_3c = BCGMemory(base_settings, tmp_path / "r4_3c", "s_3c", backend=StaticV2Backend({"engine": "belief_v2", "ingested_steps": 0}), render_style="v1")
    for max_out_3c in (1_500, 2_000):  # context=2000 -> input_limit = 500 and 0 respectively!
        client_3c = BCGClient(
            Provider3C(),
            mem_3c,
            limits=WindowLimits(context=2_000, max_input=2_000, default_output=max_out_3c, counter=lambda ms, ts: 980),
        )
        with pytest.raises(ValueError, match="prefix_graph_irreducible_context_overflow"):
            await client_3c.chat([{"role": "user", "content": "x" * 200}], max_tokens=max_out_3c)
    assert sent_3c == 0

    # 4. R4-P0-04: Same call IDs (`call_a`, `call_b`) with different result/arguments OR altered Step-3 lookahead MUST reset & purge stale `raw_results`!
    be_fork = StaticV2Backend({"engine": "belief_v2", "ingested_steps": 1, "nodes": [], "relations": []})
    mem_fork = BCGMemory(base_settings, tmp_path / "r4_p004", "s_p004", backend=be_fork, render_style="v1")
    traj_old = [
        {"role": "user", "content": "Compare revenue"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "read_source", "arguments": "{\"source_id\":\"S1\"}"}}]},
        {"role": "tool", "tool_call_id": "call_a", "content": "甲公司收入100亿元"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_b", "type": "function", "function": {"name": "read_source", "arguments": "{\"source_id\":\"S2\"}"}}]},
        {"role": "tool", "tool_call_id": "call_b", "content": "核实甲公司"},
    ]
    mem_fork.raw_results["call_a"] = "甲公司收入100亿元"
    await mem_fork._sync_graph_steps(traj_old, up_to_completed_step=1)
    old_pid_fork = mem_fork.problem_id
    mem_fork._prefix_folded_upto_step = 1
    mem_fork._frozen_prefix_graph_msg = {"role": "developer", "content": "<belief_graph>甲公司收入100亿元</belief_graph>"}
    traj_new = [
        {"role": "user", "content": "Compare revenue"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "read_source", "arguments": "{\"source_id\":\"S1\"}"}}]},
        {"role": "tool", "tool_call_id": "call_a", "content": "乙公司收入200亿元"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_b", "type": "function", "function": {"name": "read_source", "arguments": "{\"source_id\":\"S2\"}"}}]},
        {"role": "tool", "tool_call_id": "call_b", "content": "核实乙公司"},
    ]
    proj_fork = await mem_fork.prepare(traj_new)
    assert mem_fork.problem_id != old_pid_fork and mem_fork._prefix_folded_upto_step == 0
    assert mem_fork.raw_results["call_a"] == "乙公司收入200亿元"
    assert not any("100亿元" in str(m.get("content") or "") for m in proj_fork)

    # 5. R4-P0-05: In-flight background ACK from old session NEVER pollutes newly reset session!
    push_started_ev = asyncio.Event()
    allow_finish_ev = asyncio.Event()

    class GatedOldBackend:
        async def push(self, pid: str, batch: list[dict[str, Any]]) -> dict[str, Any]:
            if any(t.get("role") == "tool" for t in batch):
                push_started_ev.set()
                await allow_finish_ev.wait()
                return {"problem_id": pid, "engine": "belief_v2", "ingested_steps": 1, "nodes": [{"id": 1, "belief": "OLD_POLLUTION"}], "relations": []}
            return {"problem_id": pid, "engine": "belief_v2", "ingested_steps": 0, "nodes": [], "relations": []}

        async def get(self, pid: str) -> dict[str, Any] | None:
            return None

        async def select(self, *a: Any) -> dict[str, Any]:
            return {}

        async def close(self) -> None:
            return None

    mem_race = BCGMemory(base_settings, tmp_path / "r4_p005", "s_p005", backend=GatedOldBackend(), render_style="v1")
    mem_race.launch_background_ingest(traj_old)
    await asyncio.wait_for(push_started_ev.wait(), timeout=2.0)
    # Foreground receives a brand-new task question while old `backend.push` is still in flight!
    await mem_race.prewarm_prefix_graph([{"role": "user", "content": "Brand new unrelated research question"}])
    new_pid_after_reset = mem_race.problem_id
    allow_finish_ev.set()
    await mem_race._wait_background_ingest()
    assert mem_race.problem_id == new_pid_after_reset
    assert mem_race._ingested_steps == 0
    assert mem_race.snapshot == {}
    assert mem_race._step_call_sigs == []

    # 6. R4-P0-06: `A [length] -> nudge -> tool -> B [length] -> nudge -> C [stop]` where `final_content == B + C` NEVER duplicates `B`!
    msgs_abbc = [
        {"role": "user", "content": "Write three-part report"},
        {"role": "assistant", "content": "Part A intro.\n", "finish_reason": "length"},
        {"role": "user", "content": "Your previous response was cut off due to length limit. Continue directly from where you stopped.", "bcg_origin": "runtime_nudge"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_mid", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "tc_mid", "content": "verified table"},
        {"role": "assistant", "content": "Part B middle section.\n", "finish_reason": "length"},
        {"role": "user", "content": "Your previous response was cut off due to length limit. Continue directly from where you stopped.", "bcg_origin": "runtime_nudge"},
        {"role": "assistant", "content": "Part C conclusion.", "finish_reason": "stop"},
    ]
    stitched_abc = stitch_orphaned_truncation_chunks(msgs_abbc, "Part B middle section.\nPart C conclusion.")
    assert stitched_abc == "Part A intro.\nPart B middle section.\nPart C conclusion."
    assert stitched_abc.count("Part B middle section.") == 1

    # 7. R4-P0-07: Multi-text native continuation draft `[text, reasoning, text]` preserves relative block ordering after trim!
    interleaved_msgs: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "A" * 4000},
                {"type": "reasoning", "encrypted_content": "ENC_MID"},
                {"type": "text", "text": "B" * 4000},
            ],
        },
        {"role": "user", "content": "Continue directly from where you stopped.", "bcg_origin": "runtime_nudge"},
    ]
    trimmed_il, n_il = _trim_wire_continuation_drafts(
        interleaved_msgs,
        excess_tokens=1_500,
    )
    assert n_il >= 1
    out_blocks = trimmed_il[0]["content"]
    assert [b["type"] for b in out_blocks] == ["text", "reasoning", "text"]
    assert "B" not in out_blocks[0]["text"] and "A" not in out_blocks[2]["text"]

    # 8. R4-P0-08 & Section 4.1: `80%` budget (`8_000 / 10_000`) genuinely fires `[bcg_context_state_sync]` ping,
    # rejects restarted server's `ingested_steps=0` ACK while preserving `PRESERVED_STEP1_FACT`, and cleanly rebuilds on next sync!
    snap_3steps_ok = {
        "engine": "belief_v2",
        "ingested_steps": 3,
        "nodes": [{"id": 1, "role": "tool", "belief": "PRESERVED_STEP1_FACT", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}],
        "relations": [],
    }
    restarted_be = StaticV2Backend({"engine": "belief_v2", "ingested_steps": 0, "nodes": [], "relations": []}, exact_static=True)
    mem_ping = BCGMemory(
        base_settings,
        tmp_path / "r4_p008",
        "s_p008",
        backend=restarted_be,
        render_style="v1",
    )
    msgs_4st = [
        {"role": "user", "content": "Q"},
        *[
            m
            for idx_s in (1, 2, 3, 4)
            for m in (
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"p{idx_s}", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"p{idx_s}", "content": "R" * 1500},
            )
        ],
    ]
    mem_ping.problem_id = "pid_restarted"
    mem_ping._question_digest = "dummy"
    mem_ping._validate_trajectory(msgs_4st)
    mem_ping.problem_id = "pid_restarted"
    mem_ping.acknowledged = [{"role": "system", "content": "p"}, {"role": "user", "content": "Q"}]
    mem_ping.snapshot = copy.deepcopy(snap_3steps_ok)
    mem_ping._ingested_steps = 3
    mem_ping._ingested_user_count = 1
    _, win_ping = await mem_ping.prepare_window(
        msgs_4st,
        tail=[],
        tools=[],
        limits=WindowLimits(
            context=12_000,
            max_input=10_000,
            default_output=2_000,
            counter=lambda ms, ts: 8_000,
        ),
        max_tokens=2_000,
    )
    assert win_ping is not None
    assert any(any(t.get("content") == "[bcg_context_state_sync]" for t in b) for _p, b in restarted_be.pushes)
    assert mem_ping.verify_remote is True
    assert any(n.get("belief") == "PRESERVED_STEP1_FACT" for n in (mem_ping.snapshot.get("nodes") or ()))

    # 9. R4-P0-09 & R4-P1-10: Extractor rejects `source_rank=True`, `entities="Bravo"`, and `{}`; Linker blocks cross-batch `B8` reference!
    for bad_eb in (
        {"call_index": 1, "belief": "Bravo", "source_rank": True, "entities": ["Bravo"]},
        {"call_index": 1, "belief": "Bravo", "source_rank": 1, "entities": "Bravo"},
        {},
    ):
        monkeypatch.setattr(
            bv2_mod,
            "call_responses_json",
            lambda *a, _eb=bad_eb, **kw: {"step_intent": "x", "assistant_beliefs": [], "evidence_beliefs": [_eb]},
        )
        b_bad = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="bad_item")
        b_bad.ingest_turn("user", "Q")
        b_bad.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [{"call_id": "c1", "name": "web_search", "arguments": {"q": "x"}}]})
        with pytest.raises(ValueError):
            b_bad.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "c1", "name": "web_search", "content": "[1] **Alpha**\nURL: https://a.org/\n\n[2] **Bravo**\nURL: https://b.org/", "is_error": False}]})
        assert b_bad._step_counter == 0

    # 10. R4-P0-10, R4-P0-11, R4-P0-12, R4-P1-08, R4-P1-09, R4-P1-14: Lossless numeric, polarity, stub/date, citation range, excluded, URL valueless query!
    assert "-5%" in extract_lossless_numeric_tokens("Profit change in 2024 -5%")
    assert "+5%" in extract_lossless_numeric_tokens("Profit change in 2024 +5%")
    assert not is_lossless_proposition_cover("Profit change in 2024 -5%", [], "Profit change in 2024 +5%")
    assert {"1", "2"} <= extract_lossless_numeric_tokens("Total one and two documents")
    assert {"0", "2"} <= extract_lossless_numeric_tokens("Total zero and two documents")
    assert not is_lossless_proposition_cover("Revenue rose 5 percent", [], "Revenue rose 5")
    assert not is_lossless_proposition_cover("Revenue rose 5", [], "Revenue rose 5 percent")

    assert has_unmatched_polarity_or_exception(
        "The product is not approved in Canada. The product is approved in France.",
        "The product is approved in Canada. The product is not approved in France.",
    )
    assert not is_lossless_proposition_cover(
        "The product is not approved in Canada.\nThe product is approved in France.",
        [],
        "The product is approved in Canada.\nThe product is not approved in France.",
        check_lexical_overlap=True,
    )
    assert has_unmatched_polarity_or_exception("A is not eligible, B is eligible", "A is eligible, B is not eligible")
    assert has_unmatched_polarity_or_exception("本条例不适用于甲组。", "本条例不适用于乙组。")
    assert is_meta_empty_non_belief("该摘要未提供可用证据，条例自2024年3月生效。") is False
    assert is_meta_empty_non_belief("该摘要未提供可用证据，法院裁定合同无效。") is False
    assert extract_belief_id_refs("如[B1]–B3所示", {1, 2, 3}) == [1, 2, 3]
    assert normalize_doc_url("https://example.org/report?draft") != normalize_doc_url("https://example.org/report?final")

    nodes_excl = {
        1: {"id": 1, "role": "tool", "belief": "Annual budget grew 14%.", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://example.org/report?draft", "step": 1}]},
        2: {"id": 2, "role": "tool", "belief": "Annual budget grew 14%.", "stance": "confirmed", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S2", "url": "https://example.org/report?final", "step": 2}]},
    }
    assert verify_and_extract_pruned_beliefs(
        "excluded: [B1] (same information as above)\nexcluded: [B1] (repetition of earlier finding)\nsuperseded: [B1] -> [B2]",
        allowed_belief_ids={1, 2},
        protected_ids=set(),
        substantive_nodes=nodes_excl,
    ) == set()

    # 11. R4-P0-13: `sanitize_and_parse_direct_task_state` -> `are_all_subtask_external_inputs_ready` preserves 2-space caveat indentation AND rejects empty-value ledger!
    raw_caveat_ts = "<task_state>\n1. **任务甲**\n- Needed inputs: None\n  - Still need the original record.\n- Pending outputs: Draft\n</task_state>"
    clean_caveat_ts, caveat_clusters, _ = sanitize_and_parse_direct_task_state(
        raw_caveat_ts,
        allowed_belief_ids={1},
        allowed_sids={"S1"},
    )
    assert len(caveat_clusters) == 1
    assert are_all_subtask_external_inputs_ready(clean_caveat_ts) is False
    empty_val_ts, empty_val_clusters, _ = sanitize_and_parse_direct_task_state(
        "<task_state>\n1. **Foo**\n- Ready inputs:\n</task_state>",
        allowed_belief_ids={1},
        allowed_sids={"S1"},
    )
    assert empty_val_clusters == [] and are_all_subtask_external_inputs_ready(empty_val_ts) is False

    # 12. R4-P1-01 & R4-P1-05: Legacy checkpoint `_load()` without `committed_ts_org` does NOT promote unadopted `S3`; cancelled `_persist()` never lets v1 overwrite v2!
    ckpt_dir = tmp_path / "r4_p101"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "state.json").write_text(json.dumps({
        "version": 1,
        "scope": "s_p101",
        "problem_id": "pid_legacy",
        "acknowledged": [{"role": "system", "content": "p"}, {"role": "user", "content": "Q"}],
        "prefix_folded_upto_step": 3,
        "frozen_prefix_task_state_msg": {"role": "developer", "content": "<task_state>\n## Folded Trajectory Execution State (Steps 1..3)\n</task_state>"},
        "snapshot": {
            "engine": "belief_v2",
            "ingested_steps": 3,
            "task_state": {"organized": {"fold_upto_step": 3, "inputs_all_ready": True, "task_state_markdown": "<task_state>\n1. **T**\n- Needed inputs: None\n</task_state>"}},
        },
    }), encoding="utf-8")
    mem_leg = BCGMemory(base_settings, ckpt_dir, "s_p101", backend=StaticV2Backend({"engine": "belief_v2", "ingested_steps": 3}), render_style="v1")
    assert not mem_leg._committed_inputs_ready(expected_user_count=1)

    # R4-P1-05: Older sequence payload passed to `_write_checkpoint_payload` after newer sequence never overwrites `state.json`
    mem_leg.raw_results["v"] = "NEW_V2"
    mem_leg._save()
    stale_payload = mem_leg._build_checkpoint_payload()
    stale_payload["raw_results"] = {"v": "OLD_V1"}
    mem_leg._write_checkpoint_payload(stale_payload, seq=mem_leg._last_written_persist_seq - 1)
    assert json.loads((ckpt_dir / "state.json").read_text(encoding="utf-8"))["raw_results"]["v"] == "NEW_V2"

    # 13. R4-P1-02, R4-P1-03, R4-P1-04: Substring follow-up user constraint reaches builder & server; `_sync_graph_steps` includes `wire_tail`; async prewarm passes `suppress_organizer=True`!
    b_subq = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="subq")
    b_subq.ingest_turn("user", "比较甲乙公司，分别列出收入")
    b_subq.ingest_turn("user", "分别列出收入")
    assert "[User Follow-up Constraint]:\n分别列出收入" in b_subq.original_question

    be_u2 = StaticV2Backend({"engine": "belief_v2", "ingested_steps": 2, "nodes": [], "relations": []})
    mem_u2 = BCGMemory(base_settings, tmp_path / "r4_p102", "s_p102", backend=be_u2, render_style="v1")
    await mem_u2._sync_graph_steps(msgs_3st, up_to_completed_step=2)
    be_u2.pushes.clear()
    msgs_with_q2 = [*msgs_3st, {"role": "user", "content": "分别列出收入"}]
    await mem_u2.prepare_window(
        msgs_with_q2,
        tail=[{"role": "user", "content": "transient_tail", "transient": True}],
        tools=[],
        limits=WindowLimits(
            context=12_000,
            max_input=10_000,
            default_output=2_000,
            counter=lambda ms, ts: 8_300 if any(m.get("content") == "transient_tail" for m in ms) else 3_000,
        ),
        max_tokens=2_000,
    )
    assert any(any(t.get("role") == "user" and t.get("content") == "分别列出收入" for t in batch) for _pid, batch in be_u2.pushes)

    be_tail_tok = StaticV2Backend({"engine": "belief_v2", "ingested_steps": 1, "nodes": [], "relations": []})
    mem_tail_tok = BCGMemory(base_settings, tmp_path / "r4_p103", "s_p103", backend=be_tail_tok, render_style="v1")
    await mem_tail_tok._sync_graph_steps(
        msgs_2st,
        up_to_completed_step=1,
        effective_input_limit=10_000,
        wire_tail=[{"role": "user", "content": "TAIL_MARKER", "transient": True}],
        token_counter=lambda ms, ts: 8_000 if any(m.get("content") == "TAIL_MARKER" for m in ms) else 3_000,
    )
    tool_pushes_103 = [t for _p, b in be_tail_tok.pushes for t in b if t.get("role") == "tool"]
    assert tool_pushes_103 and tool_pushes_103[-1]["context_state"]["current_tokens"] == 8_000

    be_prew = StaticV2Backend({"engine": "belief_v2", "ingested_steps": 1, "nodes": [], "relations": []})
    mem_prew = BCGMemory(base_settings, tmp_path / "r4_p104", "s_p104", backend=be_prew, render_style="v1")
    mem_prew._has_bcg_client = True
    await mem_prew.prewarm_prefix_graph(msgs_2st)
    await mem_prew._wait_background_ingest()
    prew_tool_turns = [t for _p, b in be_prew.pushes for t in b if t.get("role") == "tool"]
    assert prew_tool_turns and prew_tool_turns[-1]["context_state"].get("suppress_organizer") is True

    # 14. R4-P1-06: `StreamingTrajectorySession.push_many` rolls back intermediate `belief_graph.jsonl` on batch tool failure!
    class FailingMidBuilder:
        accepts_turn_meta = True

        def __init__(self, **kw: Any) -> None:
            self.graph = SimpleNamespace(snapshot=lambda extra=None: {"engine": "belief_v2", "ingested_steps": 0, **(extra or {})})
            self.calls = 0

        def ingest_turn(self, role: str, content: str, **kw: Any) -> None:
            self.calls += 1
            if role == "tool":
                raise RuntimeError("boom on tool")

        def maybe_organize_task_state(self) -> bool:
            return False

        def extra_snapshot_fields(self) -> dict[str, Any]:
            return {"engine": "belief_v2", "ingested_steps": 0}

    sess_tx = StreamingTrajectorySession(
        problem_id="tx_r4",
        client=None,
        model="gpt-5.4",
        output_root=tmp_path / "r4_sess",
        builder_cls=FailingMidBuilder,
    )
    sess_tx.push_many([{"role": "user", "content": "Q"}])
    snap_lines_before = sess_tx._graph_jsonl_path.read_text(encoding="utf-8").splitlines()
    with pytest.raises(RuntimeError, match="boom on tool"):
        sess_tx.push_many([
            {"role": "assistant", "content": "a"},
            {"role": "tool", "content": "t"},
        ])
    snap_lines_after = sess_tx._graph_jsonl_path.read_text(encoding="utf-8").splitlines()
    assert snap_lines_after == snap_lines_before

    # 15. R4-P1-07, R4-P1-10, R4-P1-11, R4-P1-12, R4-P1-13 & Section 4.2/4.3:
    seen_rids_across_batches: set[int] = set()
    seen_max_out_tokens: list[int] = []
    seen_cap_inputs: list[Any] = []
    actual_linker_calls: list[set[int]] = []

    def _mock_uf_linker(client: Any, model: str, msgs: Any, **kw: Any) -> dict[str, Any]:
        u_txt = str(msgs[-1]["content"])
        if "## ACTIVE_CONFLICTS\n" in u_txt:
            ac_part = u_txt.split("## ACTIVE_CONFLICTS\n", 1)[1].split("\n\nIdentify", 1)[0]
            for c_obj in json.loads(ac_part):
                seen_rids_across_batches.add(int(c_obj["relation_id"]))
        h_part = json.loads(u_txt.split("## HISTORICAL_BELIEFS\n", 1)[1].split("\n\n## NEW_BELIEFS", 1)[0])
        h_ids = {int(x["id"]) for x in h_part}
        actual_linker_calls.append(h_ids)
        # Deliberately try to inject a cross-batch edge to a node NOT in `h_ids` (`R4-P1-10`)!
        missing_id = next((cand for cand in range(1, 9) if cand not in h_ids), None)
        rels_Attempt = [{"from": 9, "to": missing_id, "type": "depends_on", "note": "cross_batch_illegal"}] if missing_id else []
        return {"equivalents": [], "relations": rels_Attempt, "resolved_conflicts": []}

    monkeypatch.setattr(bv2_mod, "call_responses_json", _mock_uf_linker)
    b_uf = BeliefGraphBuilder(
        client=None,
        model="gpt-5.4",
        item_id="uf_test",
        options=SimpleNamespace(task_state_organizer={"total_context_tokens": 24_000}),
    )
    hist_uf: list[dict[str, Any]] = []
    for i in range(1, 9):
        nd = {
            "id": i,
            "role": "tool",
            "belief": f"Historical finding {i} " + ("detail " * 2600),
            "stance": "confirmed",
            "created_step": 1,
            "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}],
        }
        b_uf.graph.add_belief(nd)
        hist_uf.append(nd)
    b_uf.graph.add_relations([
        {"from_id": 2, "to_id": 1, "type": "contradicts", "note": "c1", "created_step": 1},
        {"from_id": 4, "to_id": 3, "type": "contradicts", "note": "c2", "created_step": 1},
        {"from_id": 6, "to_id": 5, "type": "contradicts", "note": "c3", "created_step": 1},
        {"from_id": 8, "to_id": 7, "type": "contradicts", "note": "c4", "created_step": 1},
        {"from_id": 7, "to_id": 2, "type": "contradicts", "note": "c5_bridge", "created_step": 1},
    ])
    new_n9 = {"id": 9, "role": "tool", "belief": "New S1 reconciliation", "stance": "confirmed", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 2}]}
    b_uf.graph.add_belief(new_n9)
    b_uf._link_and_merge_step(2, [new_n9], hist_uf)
    all_5_rids = {int(r["id"]) for r in b_uf.graph.relations if r.get("type") == "contradicts"}
    assert len(actual_linker_calls) >= 2  # Genuinely split across >=2 Linker batches (`4.2`)!
    assert seen_rids_across_batches == all_5_rids  # R5 (`B7 -> B2`) WAS shown!
    assert not any(r.get("from_id") == 9 for r in b_uf.graph.relations)  # Cross-batch `B9 -> missing_id` was BLOCKED!

    # R4-P1-11A/C & Section 4.3: `call_responses_text` verifies `est_in + max_output_tokens <= total_context_tokens=1024` AND blocks unshrinkable native reasoning!
    from agent_core.tokens import estimate_text_tokens as _est_tok_test

    class CapCheckClient:
        class responses:
            @staticmethod
            def create(**kwargs: Any) -> Any:
                seen_max_out_tokens.append(int(kwargs["max_output_tokens"]))
                seen_cap_inputs.append(kwargs.get("input"))
                return SimpleNamespace(
                    id="r_cap",
                    status="completed",
                    model="gpt-5.4",
                    output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="ok")])],
                    usage=SimpleNamespace(input_tokens=100, output_tokens=5, total_tokens=105, output_tokens_details=None),
                )

    res_cap = call_responses_text(
        CapCheckClient(),
        "gpt-5.4",
        [{"role": "user", "content": "中" * 8000}],
        max_output_tokens=4096,
        total_context_tokens=1_024,
    )
    assert res_cap == "ok" and seen_max_out_tokens
    sent_in_tok = _est_tok_test(json.dumps(seen_cap_inputs[-1], ensure_ascii=False))
    assert sent_in_tok + seen_max_out_tokens[-1] <= 1_024
    j_txt, _ = build_fold_judge_user_prompt(b_uf, None, limit_tokens=2_500)
    o_txt, _ = build_tsg_organizer_direct_user_prompt(b_uf, None, prev_fold=0, new_fold=1)
    assert len(j_txt) < 12_000 and len(o_txt) > 0

    # R4-P1-12: Tool-free native lookahead is sent to Extractor; R4-P1-13: batch `web_search(q=["A","B"])` clears `"A"` & `find_in_source` default `match_mode="any"`!
    captured_extract_wires: list[list[dict[str, Any]]] = []

    def _capture_extract(client: Any, model: str, msgs: Any, **kw: Any) -> dict[str, Any]:
        if "extract" in str(kw.get("usage_label") or ""):
            captured_extract_wires.append(copy.deepcopy(msgs))
            return {"step_intent": "ok", "assistant_beliefs": [], "evidence_beliefs": []}
        return {"equivalents": [], "relations": [], "resolved_conflicts": []}

    monkeypatch.setattr(bv2_mod, "call_responses_json", _capture_extract)
    b_la = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="la_13")
    b_la.ingest_turn("user", "Q")
    b_la.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [
        {"call_id": "s_fail", "name": "web_search", "arguments": {"q": "QueryA"}},
        {"call_id": "f_any", "name": "find_in_source", "arguments": {"source_id": "S1", "query": "exempt"}},
    ]})
    b_la.ingest_turn("tool", "", turn_meta={
        "step_num": 1,
        "tool_results_list": [
            {"tool_call_id": "s_fail", "name": "web_search", "content": "No results found for: QueryA", "is_error": False},
            {"tool_call_id": "f_any", "name": "find_in_source", "content": "0 matching lines", "is_error": False},
        ],
        "lookahead_blocks": [{"type": "reasoning", "encrypted_content": "ENC_NO_FC"}, {"type": "text", "text": "Tool-free synthesis lookahead"}],
    })
    assert captured_extract_wires and any(
        m.get("role") == "assistant" and any(b.get("text") == "Tool-free synthesis lookahead" for b in (m.get("content") or ()) if isinstance(b, dict))
        for m in captured_extract_wires[-1]
    )
    b_la.ingest_turn("assistant", "", turn_meta={"step_num": 2, "calls_list": [
        {"call_id": "s_ok_batch", "name": "web_search", "arguments": {"q": ["QueryA", "QueryB"]}},
        {"call_id": "f_any_ok", "name": "find_in_source", "arguments": {"source_id": "S1", "query": "exempt", "match_mode": "any"}},
    ]})
    b_la.ingest_turn("tool", "", turn_meta={
        "step_num": 2,
        "tool_results_list": [
            {"tool_call_id": "s_ok_batch", "name": "web_search", "content": "[1] **HitA**\nURL: https://a.org/\n\n[1] **HitB**\nURL: https://b.org/", "is_error": False},
            {"tool_call_id": "f_any_ok", "name": "find_in_source", "content": "Source: https://s1.org/\nSource ID: S1\n1 match: exempt", "is_error": False},
        ],
    })
    assert all(fa.get("succeeded_step") == 2 for fa in b_la.failed_attempts)
    assert detect_tool_failure("web_search", "[BLOCKED] This source is unavailable for this task.\n\n[1] **Alpha**\nURL: https://a.org/") is None

    # 16. Section 4.1 (`B1(York) -> B2 -> B3(London)` cross-layer resurrection) & Section 4.2 (`bcg_recover` cold-start from `acknowledged`)!
    snap_41 = {
        "engine": "belief_v2",
        "ingested_steps": 1,
        "cached_sources_registry": {"S1": {"source_id": "S1", "url": "https://uk.org/sales", "created_step": 1, "inspect_steps": [1], "preview_truncated": False}},
        "nodes": [
            {"id": 1, "role": "tool", "belief": "York reports strong growth", "entities": ["York"], "stance": "possible", "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": "https://other.org/york", "step": 1}]},
            {"id": 2, "role": "tool", "belief": "York reports strong growth in overseas sales", "entities": [], "stance": "possible", "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": "https://uk.org/sales", "step": 1}]},
            {"id": 3, "role": "tool", "belief": "London reports strong growth in overseas sales", "entities": [], "stance": "confirmed", "created_step": 1, "source_id": "S1", "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://uk.org/sales", "step": 1}]},
        ],
        "relations": [],
        "task_state": {
            "organized": {
                "version": 3,
                "fold_upto_step": 1,
                "task_state_markdown": "<task_state>\n1. **Sales**\n- Ready inputs: [B3]\n- Needed inputs: None\n- Pending outputs: Summary\n</task_state>",
                "subtask_clusters": [{"title": "Sales", "belief_ids": [3]}],
                "pruned_belief_ids": [1],
                "superseded_map": {"1": 2},
            }
        },
    }
    rendered_41 = render_merged_prefix_belief_graph(snap_41, fold_upto_step=1, committed_ts_org=snap_41["task_state"]["organized"])
    assert "[B1]" in rendered_41 and "York reports strong growth" in rendered_41

    ack_cold = [
        {"role": "tool", "content": '<tool_result>{"tool_call_id": "cold_cid_1", "name": "web_search", "content": "COLD_START_VERBATIM_EVIDENCE_7788", "is_error": false}</tool_result>'}
    ]
    snap_42 = {
        "engine": "belief_v2",
        "evidence": [{"id": 1, "step": 1, "tool_call_id": "cold_cid_1", "kind": "search_snippet", "url": "https://c.org/"}],
        "nodes": [{"id": 5, "role": "tool", "belief": "Cold start fact", "created_step": 1, "evidence_ids": [1], "evidences_meta": [{"step": 1, "tool_call_id": "cold_cid_1", "kind": "search_snippet", "url": "https://c.org/"}]}],
    }
    rec_cold = recover_merged_belief(snap_42, {}, 5, acknowledged=ack_cold)
    assert rec_cold is not None and "COLD_START_VERBATIM_EVIDENCE_7788" in rec_cold


@pytest.mark.asyncio
async def test_codex_round5_all_32_counterexamples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Comprehensive end-to-end verification of all 32 Codex Round 5 counterexamples (`R5-P0-01`..`R5-P0-19` & `R5-P1-01`..`R5-P1-13`)."""
    import asyncio
    import copy
    import os
    from types import SimpleNamespace

    import bcg.construct.unified.graph_builder as bv2_mod
    from bcg.construct._shared.session import StreamingTrajectorySession
    from bcg.construct.unified.graph_builder import (
        BeliefGraphBuilder,
        call_responses_text,
        extract_lossless_numeric_tokens,
        normalize_doc_url,
    )
    from bcg.construct.unified.task_organizer import (
        are_all_subtask_external_inputs_ready,
        sanitize_and_parse_direct_task_state,
        should_wake_organizer,
        verify_and_extract_pruned_beliefs,
    )
    from frontier_agent.core.llm import LLMResponse
    from frontier_agent.core.loop_types import AgentLoopResult
    from workflows.stateful_react_agent._runtime import (
        force_final_answer,
        has_strict_malformed_tool_protocol,
    )
    from workflows.stateful_react_agent.bcg.llm import BCGClient
    from workflows.stateful_react_agent.bcg.messages import _parse_history
    from workflows.stateful_react_agent.bcg.prefix_graph import (
        render_deterministic_cache_and_deadends_section,
        render_merged_prefix_belief_graph,
    )
    from workflows.stateful_react_agent.bcg.runtime import (
        _LEGACY_REACT_BASE,
        BCGMemory,
        BCGSettings,
        stitch_orphaned_truncation_chunks,
    )
    from workflows.stateful_react_agent.bcg.window import (
        WindowLimits,
        _trim_wire_continuation_drafts,
    )

    base_settings = BCGSettings(
        url="http://unused",
        retrieval="compaction",
        compaction_route="prefix_graph",
        input_limit_tokens=10_000,
    )

    class SimpleBackend:
        def __init__(self) -> None:
            self.pushes: list[tuple[str, list[dict[str, Any]]]] = []
            self.steps_by_pid: dict[str, int] = {}
            self.custom_get: Any = None

        async def push(self, pid: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            self.pushes.append((pid, copy.deepcopy(turns)))
            add_s = sum(1 for t in turns if t.get("role") == "tool")
            self.steps_by_pid[pid] = self.steps_by_pid.get(pid, 0) + add_s
            return {"engine": "belief_v2", "ingested_steps": self.steps_by_pid[pid], "nodes": [], "relations": []}

        async def get(self, pid: str) -> dict[str, Any] | None:
            if callable(self.custom_get):
                return await self.custom_get(pid)
            return {"engine": "belief_v2", "ingested_steps": self.steps_by_pid.get(pid, 0), "nodes": [], "relations": []}

        async def close(self) -> None:
            return None

    class CaptureInnerLLM:
        model = "gpt-5.4"

        def __init__(self) -> None:
            self.calls: list[list[dict[str, Any]]] = []
            self.fail_first_overflow = False

        async def chat(self, messages: list[dict[str, Any]], **kw: Any) -> LLMResponse:
            self.calls.append(copy.deepcopy(messages))
            if self.fail_first_overflow:
                self.fail_first_overflow = False
                raise RuntimeError("Error code: 400 - context_length_exceeded: maximum context length")
            return LLMResponse(content="Rescued synthesis answer.")

    # ── R5-P0-01 & R5-P0-02: Healthy rescue never duplicates history; malformed rescue preserves frozen prefix & session! ──
    inner_01 = CaptureInnerLLM()
    mem_01 = BCGMemory(base_settings, tmp_path / "r5_01", "s_01", backend=SimpleBackend(), render_style="v1")
    mem_01._prefix_folded_upto_step = 1
    mem_01._frozen_prefix_graph_msg = {"role": "developer", "content": "<belief_graph>\n- [B1] UNIQUE_7788\n</belief_graph>"}
    mem_01.raw_results = {"a": "resa", "b": "resb"}
    cli_01 = BCGClient(inner_01, mem_01, limits=WindowLimits(context=20_000, max_input=15_000, default_output=2_000))

    healthy_5 = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "resa"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "b", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": "resb"},
    ]
    mem_01._validate_trajectory(healthy_5)
    mem_01._prefix_folded_upto_step = 1
    mem_01._frozen_prefix_graph_msg = {"role": "developer", "content": "<belief_graph>\n- [B1] UNIQUE_7788\n</belief_graph>"}
    mem_01.raw_results = {"a": "resa", "b": "resb"}
    res_healthy = await force_final_answer(
        AgentLoopResult(messages=copy.deepcopy(healthy_5), final_content="", stopped_by="max_turns", turns_used=2),
        cli_01,
        timeout=5.0,
        task_description="Q",
    )
    assert len(res_healthy.messages) == 7  # 5 original + 1 nudge + 1 final assistant (NEVER 12!)
    _parse_history(res_healthy.messages)  # Must NOT raise `UnsupportedHistory: reused_tool_call_id`!

    # Malformed protocol rescue (`missing tool result` AND truncated `arguments="{"`)
    assert has_strict_malformed_tool_protocol([
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "web_search", "arguments": "{"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "resa"},
    ]) is True
    malformed_msgs = [
        *healthy_5,
        {"role": "assistant", "content": "", "tool_calls": [{"id": "orphan_c", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
    ]
    inner_01.calls.clear()
    await force_final_answer(
        AgentLoopResult(messages=malformed_msgs, final_content="", stopped_by="max_turns", turns_used=3),
        cli_01,
        timeout=5.0,
        task_description="Q",
    )
    assert inner_01.calls and any("UNIQUE_7788" in str(m.get("content") or "") for m in inner_01.calls[-1])
    assert mem_01._prefix_folded_upto_step == 1
    assert mem_01.raw_results == {"a": "resa", "b": "resb"}

    # ── R5-P0-03 & R5-P1-07: Native Responses reasoning blocks + short `"## Data"` prefix stitching! ──
    native_stitch_msgs = [
        {"role": "user", "content": "Write report"},
        {
            "role": "assistant",
            "finish_reason": "length",
            "content": [
                {"type": "reasoning", "encrypted_content": "ENC_A"},
                {"type": "text", "text": "## Data\n"},
            ],
        },
        {"role": "user", "content": "Continue directly from where you stopped.", "bcg_origin": "runtime_nudge"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_s", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "tc_s", "content": "verified"},
        {"role": "assistant", "finish_reason": "stop", "content": "Part B middle section.\nPart C conclusion.\n## Data sources"},
    ]
    stitched_out = stitch_orphaned_truncation_chunks(
        native_stitch_msgs,
        "Part B middle section.\nPart C conclusion.\n## Data sources",
    )
    assert stitched_out.startswith("## Data\nPart B middle section.")

    # ── R5-P0-04A & R5-P0-04B: Uncaught `UnsupportedHistory` on malformed `arguments="{"` before nudge & multimodal user fallback! ──
    inner_04 = CaptureInnerLLM()
    mem_04 = BCGMemory(base_settings, tmp_path / "r5_04", "s_04", backend=SimpleBackend(), render_style="v1")
    cli_04 = BCGClient(inner_04, mem_04, limits=WindowLimits(context=20_000, max_input=15_000, default_output=2_000))
    bad_cont_msgs = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "draft", "tool_calls": [{"id": "bad1", "type": "function", "function": {"name": "web_search", "arguments": "{"}}]},
        {"role": "user", "content": "[system reminder] hit the token limit", "bcg_origin": "runtime_nudge"},
    ]
    await mem_04.prewarm_prefix_graph(bad_cont_msgs)
    resp_04a = await cli_04.chat(bad_cont_msgs)
    assert resp_04a.content == "Rescued synthesis answer."

    multimodal_legacy_msgs = [
        {"role": "system", "content": _LEGACY_REACT_BASE + "\n\nyou MUST formulate your `web_search` query in English.\n\nTASK_ENV_CONTRACT_XYZ"},
        {"role": "user", "content": [{"type": "text", "text": "Analyze chart"}, {"type": "image_url", "image_url": {"url": "https://img.org/1.png"}}]},
    ]
    resp_04b = await cli_04.chat(multimodal_legacy_msgs)
    assert resp_04b.content == "Rescued synthesis answer."

    # ── R5-P0-05: Cross-session race when `_persist()` yields after `GET` while foreground switches to Problem B! ──
    be_05 = SimpleBackend()
    be_05.steps_by_pid["pid_old_A"] = 1
    mem_05 = BCGMemory(base_settings, tmp_path / "r5_05", "s_05", backend=be_05, render_style="v1")
    msgs_A = [
        {"role": "user", "content": "Question A"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a1", "content": "r1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a2", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a2", "content": "r2"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a3", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a3", "content": "r3"},
    ]
    mem_05._validate_trajectory(msgs_A)
    mem_05.problem_id = "pid_old_A"
    mem_05._ingested_steps = 1
    mem_05._step_call_sigs = [["a1"]]
    mem_05.verify_remote = True

    persist_entered = asyncio.Event()
    allow_persist_resume = asyncio.Event()
    orig_persist_05 = mem_05._persist
    intercepted_once = False

    async def _gated_persist() -> None:
        nonlocal intercepted_once
        if not intercepted_once and not mem_05.verify_remote:
            intercepted_once = True
            persist_entered.set()
            await allow_persist_resume.wait()
        await orig_persist_05()

    mem_05._persist = _gated_persist  # type: ignore[method-assign]
    bg_sync_task = asyncio.create_task(mem_05._sync_graph_steps(msgs_A, up_to_completed_step=2))
    await persist_entered.wait()
    # Foreground switches to Question B while old `_sync_graph_steps` is suspended inside `await self._persist()`!
    mem_05._validate_trajectory([{"role": "user", "content": "Question B"}])
    new_pid_B = mem_05.problem_id
    assert new_pid_B != "pid_old_A"
    allow_persist_resume.set()
    await bg_sync_task
    assert not any(pid == new_pid_B for pid, _ in be_05.pushes)

    # ── R5-P0-06: Server restart (`ingested_steps=0` on GET after failed ping) performs full clean rebuild with initial `user Q`! ──
    be_06 = SimpleBackend()
    mem_06 = BCGMemory(base_settings, tmp_path / "r5_06", "s_06", backend=be_06, render_style="v1")
    msgs_4_06 = [
        {"role": "user", "content": "Question 06"},
        *[
            m
            for i6 in (1, 2, 3, 4)
            for m in (
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"c6_{i6}", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"c6_{i6}", "content": f"res_{i6}"},
            )
        ],
    ]
    await mem_06._sync_graph_steps(msgs_4_06, up_to_completed_step=3)
    old_pid_06 = mem_06.problem_id
    assert mem_06._ingested_steps == 3
    # Simulate server restart wiping `steps_by_pid`!
    be_06.steps_by_pid.clear()
    be_06.pushes.clear()
    await mem_06.prepare_window(
        msgs_4_06,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=lambda ms, ts: 8_000),
        max_tokens=2_000,
    )
    assert mem_06.verify_remote is True
    mem_06.calls = mem_06.retry_at  # Advance past retry cooldown
    be_06.pushes.clear()
    await mem_06.prepare_window(
        msgs_4_06,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=lambda ms, ts: 8_000),
        max_tokens=2_000,
    )
    assert mem_06.problem_id != old_pid_06
    assert be_06.pushes and any(t.get("role") == "user" and t.get("content") == "Question 06" for t in be_06.pushes[0][1])
    assert mem_06._ingested_steps == 3

    # ── R5-P0-07: Lost ACK with changed arguments NEVER adopts old remote graph; GET preserves active lookahead digest! ──
    be_07 = SimpleBackend()
    be_07.steps_by_pid["pid_lost_ack"] = 1

    async def _old_remote_get(pid: str) -> dict[str, Any]:
        if pid == "pid_lost_ack":
            return {"engine": "belief_v2", "ingested_steps": 1, "nodes": [{"id": 1, "role": "tool", "belief": "OLD_SERVER_FACT", "created_step": 1}], "relations": []}
        return {"engine": "belief_v2", "ingested_steps": be_07.steps_by_pid.get(pid, 0), "nodes": [], "relations": []}

    be_07.custom_get = _old_remote_get
    mem_07 = BCGMemory(base_settings, tmp_path / "r5_07", "s_07", backend=be_07, render_style="v1")
    msgs_07_new = [
        {"role": "user", "content": "Q07"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "same_id", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"new"}'}}]},
        {"role": "tool", "tool_call_id": "same_id", "content": "new_res"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "s2_id", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"s2"}'}}]},
        {"role": "tool", "tool_call_id": "s2_id", "content": "s2_res"},
    ]
    mem_07._validate_trajectory(msgs_07_new)
    mem_07.problem_id = "pid_lost_ack"
    mem_07._ingested_steps = 0
    mem_07.tainted = True
    await mem_07._sync_graph_steps(msgs_07_new, up_to_completed_step=1)
    assert mem_07.problem_id != "pid_lost_ack"
    assert not any(n.get("belief") == "OLD_SERVER_FACT" for n in (mem_07.snapshot.get("nodes") or ()))

    # Active lookahead digest preserved across `verify_remote` GET (`R5-P0-07` part 2)
    be_07b = SimpleBackend()
    mem_07b = BCGMemory(base_settings, tmp_path / "r5_07b", "s_07b", backend=be_07b, render_style="v1")
    msgs_active_la = [
        {"role": "user", "content": "Q07b"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"one"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "r1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"two_orig"}'}}]},
    ]
    await mem_07b._sync_graph_steps(msgs_active_la)
    assert mem_07b._step_digests and mem_07b._step_digests[0]["lookahead"] != ""
    mem_07b.verify_remote = True
    await mem_07b._sync_graph_steps(msgs_active_la)
    assert mem_07b._step_digests[0]["lookahead"] != ""
    pid_before_mut = mem_07b.problem_id
    msgs_active_mut = copy.deepcopy(msgs_active_la)
    msgs_active_mut[-1]["tool_calls"][0]["function"]["arguments"] = '{"q":"two_mutated"}'
    mem_07b._validate_trajectory(msgs_active_mut)
    assert mem_07b.problem_id != pid_before_mut

    # ── R5-P0-08: Unacknowledged Step 2 tool output modified (`resb -> NEW`) NEVER sends stale `resb`! ──
    be_08 = SimpleBackend()
    mem_08 = BCGMemory(base_settings, tmp_path / "r5_08", "s_08", backend=be_08, render_style="v1")
    msgs_08_first = [
        {"role": "user", "content": "Q08"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "resa"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "b", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": "resb"},
    ]
    await mem_08._sync_graph_steps(msgs_08_first)
    assert mem_08._ingested_steps == 1 and mem_08.raw_results["b"] == "resb"
    be_08.pushes.clear()
    msgs_08_resumed = [
        *msgs_08_first[:4],
        {"role": "tool", "tool_call_id": "b", "content": "NEW_STEP2_EVIDENCE"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "resc"},
    ]
    await mem_08._sync_graph_steps(msgs_08_resumed)
    sent_tool_b = [
        r_item["content"]
        for _p, batch in be_08.pushes
        for t in batch
        if t.get("role") == "tool"
        for r_item in (t.get("tool_results_list") or ())
        if r_item.get("tool_call_id") == "b"
    ]
    assert sent_tool_b == ["NEW_STEP2_EVIDENCE"]

    # ── R5-P0-09 & R5-P1-03: Follow-up user constraint replacement/deletion & stale `inputs_all_ready` proposal rejection + standalone user suppression! ──
    be_09 = SimpleBackend()
    mem_09 = BCGMemory(base_settings, tmp_path / "r5_09", "s_09", backend=be_09, render_style="v1")
    msgs_09_china = [
        *msgs_08_first,
        {"role": "user", "content": "Focus on China"},
    ]
    await mem_09._sync_graph_steps(msgs_09_china, up_to_completed_step=1)
    pid_china = mem_09.problem_id
    # verified: standalone user push carried `suppress_organizer=True` (`R5-P1-03`)
    extra_user_pushes = [t for _p, b in be_09.pushes for t in b if t.get("role") == "user" and t.get("content") == "Focus on China"]
    assert extra_user_pushes and extra_user_pushes[-1].get("context_state", {}).get("suppress_organizer") is True
    # Replace `"Focus on China"` -> `"Focus on Japan"` -> must reset session!
    msgs_09_japan = [*msgs_08_first, {"role": "user", "content": "Focus on Japan"}]
    await mem_09._sync_graph_steps(msgs_09_japan, up_to_completed_step=1)
    assert mem_09.problem_id != pid_china
    assert any(t.get("role") == "user" and t.get("content") == "Focus on Japan" for t in mem_09.acknowledged)

    # Stale `ts_org` (`user_turns_count=1, inputs_all_ready=True`) MUST NOT fold or lock after 2nd user turn arrives!
    mem_09.snapshot = {
        "engine": "belief_v2",
        "ingested_steps": 1,
        "nodes": [],
        "relations": [],
        "task_state": {
            "organized": {
                "version": 3,
                "fold_upto_step": 1,
                "user_turns_count": 1,
                "inputs_all_ready": True,
                "task_state_markdown": "<task_state>\n1. **T**\n- Needed inputs: None\n</task_state>",
                "memory_action": {"decision": "advance_fold", "prev_fold_upto_step": 0, "fold_upto_step": 1},
            }
        },
    }
    await mem_09.prepare_window(
        msgs_09_japan,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=lambda ms, ts: 2_000),
        max_tokens=2_000,
    )
    assert mem_09._prefix_folded_upto_step == 0
    assert not mem_09._committed_inputs_ready(expected_user_count=2)

    # Builder standalone user turn resets `_step_had_context_state` even when Organizer is ENABLED & substantive nodes exist (`R5-P1-03`, `5.4`)!
    opts_p103 = SimpleNamespace(
        task_state_enabled=True,
        task_state_organizer={
            "enabled": True,
            "wakeup_mode": "budget_zone",
            "proactive_recheck_turns": 2,
            "agent_max_output_tokens": 2_000,
        },
    )
    b_p103 = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="p103", options=opts_p103)
    for nid_103 in (1, 2, 3):
        b_p103.graph.add_belief({
            "id": nid_103,
            "role": "tool",
            "belief": f"Substantive finding {nid_103}.",
            "stance": "confirmed",
            "created_step": nid_103,
            "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": nid_103}],
        })
    b_p103._step_counter = 3
    # Control check: with active pressure telemetry (`suppress_organizer=False`), `should_wake_organizer` IS `True` AND `_step_had_context_state` IS `True`!
    b_p103.ingest_turn(
        "system",
        "[bcg_context_state_sync]",
        turn_meta={"context_state": {"current_tokens": 9_300, "input_limit_tokens": 10_000, "remaining_tokens": 700, "headroom_steps": 0.5}},
    )
    assert b_p103._step_had_context_state is True
    assert should_wake_organizer(b_p103)[0] is True
    # Now send suppressed telemetry + consume `_suppress_organizer`, then push standalone user turn without `context_state`:
    b_p103.ingest_turn(
        "system",
        "[bcg_context_state_sync]",
        turn_meta={"context_state": {"current_tokens": 9_300, "input_limit_tokens": 10_000, "remaining_tokens": 700, "headroom_steps": 0.5, "suppress_organizer": True}},
    )
    assert b_p103.maybe_organize_task_state() is False
    b_p103.ingest_turn("user", "New standalone constraint without context_state")
    assert b_p103._step_had_context_state is False
    # Prove `maybe_organize_task_state()` is strictly blocked by `_step_had_context_state is False` even though `should_wake_organizer` would be `True`!
    assert should_wake_organizer(b_p103)[0] is True
    assert b_p103.maybe_organize_task_state() is False

    # ── R5-P0-10 (`5.3`): Unified `window.effective_tokens` hard gate where `raw_tokens < limit < raw_tokens + calibration_offset`! ──
    inner_10 = CaptureInnerLLM()
    mem_10 = BCGMemory(base_settings, tmp_path / "r5_10", "s_10", backend=SimpleBackend(), render_style="v1")
    controlled_9k_msg = [{"role": "user", "content": "alpha " * 8_800}]  # ~8,810 raw tokens < 10,000, + 1,500 cal > 10,000!
    cli_10 = BCGClient(inner_10, mem_10, limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000))
    # Control: WITHOUT calibration offset, request fits under 10,000 and is sent!
    resp_10_ok = await cli_10.chat(controlled_9k_msg)
    assert resp_10_ok.content == "Rescued synthesis answer." and len(inner_10.calls) == 1
    # Target: WITH `calibration_offset = 1_500`, `effective_tokens > 10_000` is blocked with 0 additional calls!
    inner_10.calls.clear()
    mem_10._last_prompt_tokens = 10_310
    mem_10._token_calibration_offset = 1_500
    with pytest.raises(ValueError, match="prefix_graph_irreducible_context_overflow"):
        await cli_10.chat(controlled_9k_msg)
    assert len(inner_10.calls) == 0

    # Dynamic estimate -> exact switch during outer safety valve (`R5-P0-10` Counterexample 3): stops at `k=1`, NOT `k=3`!
    be_10c = SimpleBackend()
    mem_10c = BCGMemory(base_settings, tmp_path / "r5_10c", "s_10c", backend=be_10c, render_style="v1")
    mem_10c._last_prompt_tokens = 9_000
    mem_10c._token_calibration_offset = 900
    msgs_4_native1 = [
        {"role": "user", "content": "Q10c"},
        {"role": "assistant", "content": [{"type": "reasoning", "encrypted_content": "E" * 24_000}, {"type": "function_call", "call_id": "n1", "name": "web_search", "arguments": "{}"}]},
        {"role": "tool", "tool_call_id": "n1", "content": "X" * 16_000},
        *[
            m
            for idx_n in (2, 3, 4)
            for m in (
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"n{idx_n}", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"n{idx_n}", "content": "Y" * 3_000},
            )
        ],
    ]
    await mem_10c._sync_graph_steps(msgs_4_native1, up_to_completed_step=3)

    def _dyn_counter(ms: list[dict[str, Any]], ts: Any) -> int | None:
        if any(isinstance(m.get("content"), list) for m in ms):
            return None  # Forces `estimate` while Step 1 is unfolded
        return 9_000  # Once Step 1 folds (`k=1`), exact counter returns 9,000 <= 9,200!

    await mem_10c.prepare_window(
        msgs_4_native1,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=_dyn_counter),
        max_tokens=2_000,
    )
    assert mem_10c._prefix_folded_upto_step == 1

    # ── R5-P0-11: Unshrinkable native `encrypted_content` raises `ValueError` with 0 provider calls! ──
    resp_calls_11 = 0

    class ZeroCallResponsesClient:
        class responses:
            @staticmethod
            def create(**kwargs: Any) -> Any:
                nonlocal resp_calls_11
                resp_calls_11 += 1
                raise AssertionError("Should never be called when input exceeds total_context_tokens")

    with pytest.raises(ValueError, match="belief_v2_context_window_exceeded"):
        call_responses_text(
            ZeroCallResponsesClient(),
            "gpt-5.4",
            [{"role": "assistant", "content": [{"type": "reasoning", "encrypted_content": "A" * 12_000, "summary": []}]}],
            max_output_tokens=1_024,
            total_context_tokens=1_024,
        )
    assert resp_calls_11 == 0

    # ── R5-P0-12 & R5-P0-13: Reject null JSON arrays, null `merged_belief`, and `is_error=True` `S1` evidence! ──
    for bad_top in ({"evidence_beliefs": None}, {"step_intent": None, "assistant_beliefs": [], "evidence_beliefs": []}):
        monkeypatch.setattr(bv2_mod, "call_responses_json", lambda *a, _bt=bad_top, **kw: _bt)
        b_12 = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="b12")
        b_12.ingest_turn("user", "Q")
        b_12.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [{"call_id": "c1", "name": "web_search", "arguments": {"q": "x"}}]})
        with pytest.raises(ValueError):
            b_12.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "c1", "name": "web_search", "content": "[1] **A**\nURL: https://a.org/", "is_error": False}]})
        assert b_12._step_counter == 0

    # Linker rejects `merged_belief: None` (`R5-P0-12` part 2)
    def _bad_null_merge_llm(client: Any, model: str, msgs: Any, **kw: Any) -> dict[str, Any]:
        val_fn = kw.get("json_validator")
        bad_obj = {"equivalents": [{"new_id": 2, "target_id": 1, "merged_belief": None}], "relations": [], "resolved_conflicts": []}
        if callable(val_fn):
            val_fn(bad_obj)
        return bad_obj

    monkeypatch.setattr(bv2_mod, "call_responses_json", _bad_null_merge_llm)
    b_12m = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="b12m")
    n_b1 = {"id": 1, "role": "tool", "belief": "Operations resumed.", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}
    n_b2 = {"id": 2, "role": "tool", "belief": "Operations resumed after inspection.", "stance": "confirmed", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 2}]}
    b_12m.graph.add_belief(n_b1)
    b_12m.graph.add_belief(n_b2)
    with pytest.raises(ValueError, match="merged_belief"):
        b_12m._link_and_merge_step(2, [n_b2], [n_b1])

    # `is_error=True` tool output with `Source ID: S1` NEVER registers `S1` or creates `evidence_beliefs` (`R5-P0-13`)
    monkeypatch.setattr(
        bv2_mod,
        "call_responses_json",
        lambda *a, **kw: {"step_intent": "err", "assistant_beliefs": [], "evidence_beliefs": [{"call_index": 1, "belief": "Bogus fact from errored S1."}]},
    )
    b_13 = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="b13")
    b_13.ingest_turn("user", "Q")
    b_13.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [{"call_id": "a", "name": "read_source", "arguments": {"source_id": "S1"}}]})
    b_13.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "a", "name": "read_source", "content": "Source: https://x.org/\nSource ID: S1\nError: bad source", "is_error": True}]})
    assert "S1" not in b_13.source_registry
    assert [n for n in b_13.graph.active() if n.get("extraction_method") != "rule_tool_call"] == []
    assert any(fa.get("outcome") == "tool_error" for fa in b_13.failed_attempts)

    # ── R5-P0-14, R5-P0-15, R5-P0-16, R5-P0-17, R5-P0-18: Lossless numeric/units, exemptions, Layer-2 stub/excluded, transitive `S1->S2` supersession, write-lock! ──
    assert {"100", "200"} <= extract_lossless_numeric_tokens("one hundred and two hundred")
    assert "10200" not in extract_lossless_numeric_tokens("one hundred and two hundred")
    for src_p, tgt_p in (
        ("Rate was .5%", "Rate was 5%"),
        ("Output was 50％", "Output was 50"),
        ("Revenue fell − 5%", "Revenue fell + 5%"),
        ("Income was 5美元", "Income was 5"),
        ("Cost was $500", "Cost was €500"),
        ("Temperature was 5 °C", "Temperature was 5 °F"),
        ("Output is 0.5mg", "Output is 0.5Mg"),
        ("A is exempt. B is liable.", "A is liable. B is exempt."),
        ("本条例除甲组外适用。", "本条例除乙组外适用。"),
        ("All groups except A may apply.", "All groups except B may apply."),
        ("A is not eligible\nB is eligible", "A is eligible\nB is not eligible"),
    ):
        pair_nodes = {
            1: {"id": 1, "role": "tool", "belief": src_p, "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://s1.org/", "step": 1}]},
            2: {"id": 2, "role": "tool", "belief": tgt_p, "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://s1.org/", "step": 1}]},
        }
        assert verify_and_extract_pruned_beliefs(
            "superseded: [B1] -> [B2]",
            allowed_belief_ids={1, 2},
            protected_ids=set(),
            substantive_nodes=pair_nodes,
        ) == set(), f"Failed to veto {src_p!r} -> {tgt_p!r}"

    for stub_fact in (
        "该摘要未提供可用证据，法院裁定合同无效。",
        "The excerpt does not provide dates, the measure was prohibited.",
    ):
        assert verify_and_extract_pruned_beliefs(
            "stub: [B1]",
            allowed_belief_ids={1},
            protected_ids=set(),
            substantive_nodes={1: {"id": 1, "role": "tool", "belief": stub_fact, "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}},
        ) == set()

    for bad_excl in ("(same result)", "(identical information)", "(repeats earlier finding)", "(......)"):
        assert verify_and_extract_pruned_beliefs(
            f"excluded: [B1] {bad_excl}",
            allowed_belief_ids={1},
            protected_ids=set(),
            substantive_nodes={1: {"id": 1, "role": "tool", "belief": "Independent trial confirmed 37% reduction.", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}},
        ) == set()

    # R5-P0-17: Two-round transitive `B1(S1) -> B2(S1,S2)` then `B2(S1,S2) -> B3(S2)` resurrects `B1`!
    nodes_17 = {
        1: {"id": 1, "role": "tool", "belief": "Annual revenue rose 14%.", "stance": "confirmed", "created_step": 1, "source_id": "S1", "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://s1.org/", "step": 1}]},
        2: {"id": 2, "role": "tool", "belief": "Annual revenue rose 14%.", "stance": "confirmed", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://s1.org/", "step": 1}, {"kind": "cached_source", "source_id": "S2", "url": "https://s2.org/", "step": 2}]},
        3: {"id": 3, "role": "tool", "belief": "Annual revenue rose 14%.", "stance": "confirmed", "created_step": 3, "source_id": "S2", "evidences_meta": [{"kind": "cached_source", "source_id": "S2", "url": "https://s2.org/", "step": 3}]},
    }
    reg_17 = {"S1": {"source_id": "S1", "url": "https://s1.org/", "created_step": 1}, "S2": {"source_id": "S2", "url": "https://s2.org/", "created_step": 2}}
    meta_r1: dict[str, Any] = {}
    _, _, pruned_r1 = sanitize_and_parse_direct_task_state(
        "<task_state>\n1. **Rev**\n- Ready inputs: [B2]\n- Needed inputs: None\n- Pending outputs: Write\n</task_state>\n<pruned_beliefs>\nsuperseded: [B1] -> [B2]\n</pruned_beliefs>",
        allowed_belief_ids={1, 2},
        allowed_sids={"S1", "S2"},
        substantive_nodes={1: nodes_17[1], 2: nodes_17[2]},
        source_registry=reg_17,
        max_step=2,
        out_meta=meta_r1,
    )
    assert pruned_r1 == [1]
    meta_r2: dict[str, Any] = {}
    md_r2, clusters_r2, pruned_r2 = sanitize_and_parse_direct_task_state(
        "<task_state>\n1. **Rev**\n- Ready inputs: [B3]\n- Needed inputs: None\n- Pending outputs: Write\n</task_state>\n<pruned_beliefs>\nsuperseded: [B2] -> [B3]\n</pruned_beliefs>",
        allowed_belief_ids={2, 3},
        allowed_sids={"S1", "S2"},
        carried_pruned_ids=set(pruned_r1),
        carried_superseded_map=meta_r1["superseded_map"],
        substantive_nodes=nodes_17,
        source_registry=reg_17,
        max_step=3,
        out_meta=meta_r2,
    )
    assert 1 not in pruned_r2  # Resurrected in Layer 2 because `{S1} & {S2} == ∅`!
    snap_17 = {
        "engine": "belief_v2",
        "ingested_steps": 3,
        "cached_sources_registry": reg_17,
        "nodes": list(nodes_17.values()),
        "relations": [],
        "task_state": {"organized": {"version": 3, "fold_upto_step": 3, "task_state_markdown": md_r2, "subtask_clusters": clusters_r2, "pruned_belief_ids": [1, 2], "superseded_map": {"1": 2, "2": 3}}},
    }
    rendered_17 = render_merged_prefix_belief_graph(snap_17, fold_upto_step=3, committed_ts_org=snap_17["task_state"]["organized"])
    assert "[B1]" in rendered_17 and "[B3]" in rendered_17

    # R5-P0-18: Blank line before indented caveat, 1-char CJK title, and bold empty ledger value!
    ts_blank_caveat, _, _ = sanitize_and_parse_direct_task_state(
        "<task_state>\n1. **First**\n- Needed inputs: None\n\n  - Still need the original record.\n</task_state>",
        allowed_belief_ids={1},
        allowed_sids={"S1"},
    )
    assert are_all_subtask_external_inputs_ready(ts_blank_caveat) is False
    ts_1char, cl_1char, _ = sanitize_and_parse_direct_task_state(
        "<task_state>\n1. **First**\n- Needed inputs: None\n\n2. **乙**\n- Pending outputs: Draft\n</task_state>",
        allowed_belief_ids={1},
        allowed_sids={"S1"},
    )
    assert len(cl_1char) == 2 and are_all_subtask_external_inputs_ready(ts_1char) is False
    ts_bold_empty, cl_bold_empty, _ = sanitize_and_parse_direct_task_state(
        "<task_state>\n1. **First**\n- **Ready inputs:**\n</task_state>",
        allowed_belief_ids={1},
        allowed_sids={"S1"},
    )
    assert cl_bold_empty == [] and are_all_subtask_external_inputs_ready(ts_bold_empty) is False

    # ── R5-P0-19: 80 new nodes with 6,000-char URL tail -> >0 Linker calls when `full_hist=[]` & strict batch-visible ID filtering! ──
    linker_19_calls: list[str] = []

    def _mock_19_linker(client: Any, model: str, msgs: Any, **kw: Any) -> dict[str, Any]:
        u_p = str(msgs[-1]["content"])
        linker_19_calls.append(u_p)
        # Verify JSON blocks inside `u_p` were NOT mid-string truncated!
        h_arr = json.loads(u_p.split("## HISTORICAL_BELIEFS\n", 1)[1].split("\n\n## NEW_BELIEFS\n", 1)[0])
        n_arr = json.loads(u_p.split("## NEW_BELIEFS\n", 1)[1].split("\n\n", 1)[0])
        vis = {int(x["id"]) for x in h_arr} | {int(x["id"]) for x in n_arr}
        illegal_pair = [cand for cand in range(2, 82) if cand not in vis]
        rels = [{"from": illegal_pair[0], "to": illegal_pair[1], "type": "depends_on"}] if len(illegal_pair) >= 2 else []
        return {"equivalents": [], "relations": rels, "resolved_conflicts": []}

    monkeypatch.setattr(bv2_mod, "call_responses_json", _mock_19_linker)
    b_19 = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="b19")
    long_u = "https://long.example.org/" + ("x" * 6000)
    new_80 = [
        {"id": idx_19, "role": "tool", "belief": f"Fact {idx_19}", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": long_u, "step": 1}]}
        for idx_19 in range(2, 82)
    ]
    for nn in new_80:
        b_19.graph.add_belief(nn)
    b_19._link_and_merge_step(1, new_80, [])
    assert len(linker_19_calls) >= 1  # Case 1: NEVER 0 batches when `recalled_hist == []`!
    linker_19_calls.clear()
    h1_node = {"id": 1, "role": "tool", "belief": "Hist 1", "stance": "confirmed", "created_step": 0, "evidences_meta": [{"kind": "search_snippet", "url": long_u, "step": 0}]}
    b_19.graph.add_belief(h1_node)
    b_19._link_and_merge_step(1, new_80, [h1_node])
    assert len(linker_19_calls) >= 1
    assert b_19.graph.relations == []  # Case 2: invisible IDs strictly rejected!

    # ── R5-P1-01, R5-P1-02, R5-P1-04, R5-P1-05, R5-P1-06, R5-P1-08..R5-P1-13 ──
    # R5-P1-01: Per-WindowRequest `base_msgs` isolation when `_last_base_messages` is overwritten by another request!
    be_p101 = SimpleBackend()
    mem_p101 = BCGMemory(base_settings, tmp_path / "r5_p101", "s_p101", backend=be_p101, render_style="v1")
    msgs_req_A = [
        {"role": "user", "content": "QUESTION_A_UNIQUE"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "qa1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "qa1", "content": "ra1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "qa2", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "qa2", "content": "ra2"},
    ]
    await mem_p101._sync_graph_steps(msgs_req_A, up_to_completed_step=1)
    _, win_A = await mem_p101.prepare_window(
        msgs_req_A,
        tail=[],
        tools=[],
        limits=WindowLimits(context=20_000, max_input=15_000, default_output=2_000),
        max_tokens=2_000,
    )
    assert win_A is not None
    mem_p101._last_base_messages = [{"role": "user", "content": "OTHER_QUESTION_B"}]
    ok_ret = await mem_p101.retry_prefix_overflow(win_A, RuntimeError("context_length_exceeded"))
    assert ok_ret is True
    assert any("QUESTION_A_UNIQUE" in str(m.get("content") or "") for m in win_A.messages)
    assert not any("OTHER_QUESTION_B" in str(m.get("content") or "") for m in win_A.messages)

    # R5-P1-02: Legacy checkpoint sharing 90-char prefix MUST NOT promote unadopted `inputs_all_ready=True`!
    dir_p102 = tmp_path / "r5_p102"
    dir_p102.mkdir(parents=True)
    shared_90 = "1. **Subtask**\n- Ready inputs: " + ("X" * 90) + "\n- Needed inputs: "
    (dir_p102 / "state.json").write_text(json.dumps({
        "version": 1,
        "scope": mem_p101.scope,
        "problem_id": "pid_p102",
        "acknowledged": [{"role": "system", "content": "p"}, {"role": "user", "content": "Q"}],
        "prefix_folded_upto_step": 1,
        "frozen_prefix_task_state_msg": {"role": "developer", "content": f"<task_state>\n{shared_90}pending statute\n- Pending outputs: Write\n</task_state>"},
        "snapshot": {
            "engine": "belief_v2",
            "ingested_steps": 1,
            "task_state": {"organized": {"fold_upto_step": 1, "inputs_all_ready": True, "task_state_markdown": f"<task_state>\n{shared_90}None\n- Pending outputs: Write\n</task_state>"}},
        },
    }), encoding="utf-8")
    mem_p102 = BCGMemory(base_settings, dir_p102, "s_p101", backend=SimpleBackend(), render_style="v1")
    assert not mem_p102._committed_inputs_ready(expected_user_count=1)

    # R5-P1-04: Queued Job B survives when Job A's `expected_tail` was popped!
    be_p104 = SimpleBackend()
    mem_p104 = BCGMemory(base_settings, tmp_path / "r5_p104", "s_p104", backend=be_p104, render_style="v1")
    live_msgs_A: list[dict[str, Any]] = [{"role": "user", "content": "Q104"}, {"role": "assistant", "content": "rolled_back"}]
    popped_tail = live_msgs_A[-1]
    mem_p104.launch_background_ingest(live_msgs_A, expected_tail=popped_tail, suppress_organizer=True)
    live_msgs_A.pop()  # Rollback Job A's tail
    # Immediately replace queue with Job B containing completed Step 1 + active Step 2
    mem_p104.launch_background_ingest(msgs_active_la, suppress_organizer=True)
    await mem_p104._wait_background_ingest()
    assert mem_p104._ingested_steps == 1 and len(be_p104.pushes) >= 2

    # R5-P1-05 (`5.1`): Cold-start `prepare_window` with REAL `_TRUNCATION_REMINDER_PREFIX` `cont_tail` enters `continuation_frozen` & reports `8200`!
    from workflows.stateful_react_agent.bcg.messages import (
        _TRUNCATION_REMINDER_PREFIX,
        split_truncation_continuation_tail,
    )

    be_p105 = SimpleBackend()
    mem_p105 = BCGMemory(base_settings, tmp_path / "r5_p105", "s_p105", backend=be_p105, render_style="v1")
    real_trunc_nudge_105 = f"{_TRUNCATION_REMINDER_PREFIX} Continue seamlessly."
    msgs_cont_cold = [
        *msgs_req_A,
        {"role": "assistant", "content": "Partial report draft..."},
        {"role": "user", "content": real_trunc_nudge_105, "bcg_origin": "runtime_nudge"},
    ]
    assert len(split_truncation_continuation_tail(msgs_cont_cold)[1]) == 2
    _, win_105 = await mem_p105.prepare_window(
        msgs_cont_cold,
        tail=[],
        tools=[],
        limits=WindowLimits(
            context=12_000,
            max_input=10_000,
            default_output=2_000,
            counter=lambda ms, ts: 8_200 if any("Partial report draft" in str(m.get("content") or "") for m in ms) else 2_100,
        ),
        max_tokens=2_000,
    )
    assert win_105 is not None and win_105.details.get("continuation_frozen") is True
    tool_105 = [t for _p, b in be_p105.pushes for t in b if t.get("role") == "tool"]
    assert tool_105 and tool_105[-1]["context_state"]["current_tokens"] == 8_200

    # R5-P1-06: 30 short 200-char native `text` blocks (both contiguous & interleaved with `reasoning`) NEVER inflate length!
    from workflows.stateful_react_agent.bcg.window import _message_cost

    short_30_msgs = [
        {"role": "assistant", "content": [{"type": "text", "text": "A" * 200} for _ in range(30)]},
        {"role": "user", "content": "Continue directly from where you stopped.", "bcg_origin": "runtime_nudge"},
    ]
    tr_106, _cnt_106 = _trim_wire_continuation_drafts(short_30_msgs, excess_tokens=5_000, aggressive=True)
    after_total_chars = sum(len(b["text"]) for b in tr_106[0]["content"])
    assert after_total_chars < 6_000 and _message_cost(tr_106[0]) < _message_cost(short_30_msgs[0])

    interleaved_short_msgs = [
        {
            "role": "assistant",
            "content": [
                blk
                for _ in range(20)
                for blk in ({"type": "text", "text": "A" * 200}, {"type": "reasoning", "encrypted_content": "E"})
            ],
        },
        {"role": "user", "content": "Continue directly from where you stopped.", "bcg_origin": "runtime_nudge"},
    ]
    tr_106b, cnt_106b = _trim_wire_continuation_drafts(interleaved_short_msgs, excess_tokens=5_000, aggressive=True)
    after_il_chars = sum(len(b["text"]) for b in tr_106b[0]["content"] if b.get("type") == "text")
    assert cnt_106b == 0 and after_il_chars == 4_000 and _message_cost(tr_106b[0]) <= _message_cost(interleaved_short_msgs[0])

    # R5-P1-08: `BCG_SLIM_SNAPSHOTS=1` restores original `belief_graph.jsonl` bytes if `_graph_latest_path` write fails!
    monkeypatch.setenv("BCG_SLIM_SNAPSHOTS", "1")

    class GrowingSlimBuilder:
        accepts_turn_meta = True

        def __init__(self, **kw: Any) -> None:
            self.pad = "X" * 10_000
            self.graph = SimpleNamespace(snapshot=lambda extra=None: {"engine": "belief_v2", "pad": self.pad, **(extra or {})})

        def ingest_turn(self, role: str, content: str, **kw: Any) -> None:
            if content == "grow":
                self.pad = "Y" * 15_000

        def maybe_organize_task_state(self) -> bool:
            return False

        def extra_snapshot_fields(self) -> dict[str, Any]:
            return {"engine": "belief_v2", "ingested_steps": 0}

    sess_slim = StreamingTrajectorySession(
        problem_id="slim_r5",
        client=None,
        model="gpt-5.4",
        output_root=tmp_path / "r5_slim",
        builder_cls=GrowingSlimBuilder,
    )
    sess_slim.push_many([{"role": "user", "content": "init"}])
    orig_slim_bytes = sess_slim._graph_jsonl_path.read_bytes()
    real_os_replace = os.replace
    failed_once_slim = False

    def _fail_latest_replace(src: Any, dst: Any) -> None:
        nonlocal failed_once_slim
        if not failed_once_slim and Path(dst) == sess_slim._graph_latest_path:
            failed_once_slim = True
            raise OSError("disk full on latest.json")
        real_os_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_latest_replace)
    with pytest.raises(OSError, match="disk full"):
        sess_slim.push_many([{"role": "user", "content": "grow"}])
    monkeypatch.setattr(os, "replace", real_os_replace)
    assert sess_slim._graph_jsonl_path.read_bytes() == orig_slim_bytes
    json.loads(sess_slim._graph_jsonl_path.read_text(encoding="utf-8").strip())
    monkeypatch.delenv("BCG_SLIM_SNAPSHOTS", raising=False)

    # R5-P1-09, R5-P1-10, R5-P1-11, R5-P1-12: Batch `web_search` all-fail & leading-Error, `read_source` range canonicalization, URL valueless params, `total_lines_step`!
    assert normalize_doc_url("https://x.org/a?draft&xdraft=1") != normalize_doc_url("https://x.org/a?draft=&xdraft=1")
    assert normalize_doc_url("https://x.org/a?draft&draft=") != normalize_doc_url("https://x.org/a?draft=&draft=")

    monkeypatch.setattr(
        bv2_mod,
        "call_responses_json",
        lambda *a, **kw: {"step_intent": "t", "assistant_beliefs": [], "evidence_beliefs": []} if "extract" in str(kw.get("usage_label") or "") else {"equivalents": [], "relations": [], "resolved_conflicts": []},
    )
    b_p109 = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="p109")
    b_p109.ingest_turn("user", "Q")
    # Step 1: all-failed batch `web_search(q=["qa", "qb"])` + failed `read_source(S1, start_line=2, line_count=1)` + `S1` created without lines
    b_p109.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [
        {"call_id": "f_init", "name": "web_fetch", "arguments": {"url": "https://x.com/doc"}},
        {"call_id": "ws_all_fail", "name": "web_search", "arguments": {"q": ["qa", "qb"]}},
        {"call_id": "rs_fail", "name": "read_source", "arguments": {"source_id": "S1", "start_line": 2, "line_count": 1}},
    ]})
    b_p109.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [
        {"tool_call_id": "f_init", "name": "web_fetch", "content": "Source: https://x.com/doc\nSource ID: S1\nTitle: Alpha\ndetails", "is_error": False},
        {"tool_call_id": "ws_all_fail", "name": "web_search", "content": "No results found for: qa\n\nNo results found for: qb", "is_error": False},
        {"tool_call_id": "rs_fail", "name": "read_source", "content": "Error: transient read failure", "is_error": True},
    ]})
    assert {fa["target"] for fa in b_p109.failed_attempts} == {"qa", "qb", "S1:lines:2-2"}
    # Step 2: leading-Error mixed batch (`qb` errors, `qa` succeeds!) + `read_source(S1, start_line=2, end_line=2)` succeeds with `55 lines`!
    b_p109.ingest_turn("assistant", "", turn_meta={"step_num": 2, "calls_list": [
        {"call_id": "ws_mix", "name": "web_search", "arguments": {"q": ["qb", "qa"]}},
        {"call_id": "rs_ok", "name": "read_source", "arguments": {"source_id": "S1", "start_line": 2, "end_line": 2}},
    ]})
    b_p109.ingest_turn("tool", "", turn_meta={"step_num": 2, "tool_results_list": [
        {"tool_call_id": "ws_mix", "name": "web_search", "content": "Error: unavailable\n\n[1] **HitQA**\nURL: https://a.org/", "is_error": False},
        {"tool_call_id": "rs_ok", "name": "read_source", "content": "Source: https://x.com/doc\nSource ID: S1\nTitle: Alpha\n55 lines, 480 characters\nline 2 text", "is_error": False},
    ]})
    qa_entries = [fa for fa in b_p109.failed_attempts if fa["target"] == "qa"]
    rs_entries = [fa for fa in b_p109.failed_attempts if fa["target"] == "S1:lines:2-2"]
    assert qa_entries and all(fa.get("succeeded_step") == 2 for fa in qa_entries)
    assert rs_entries and all(fa.get("succeeded_step") == 2 for fa in rs_entries)
    snap_p112 = b_p109.graph.snapshot(extra=b_p109.extra_snapshot_fields())
    ledger_k1 = render_deterministic_cache_and_deadends_section(snap_p112, fold_upto_step=1)
    ledger_k2 = render_deterministic_cache_and_deadends_section(snap_p112, fold_upto_step=2)
    assert "55 lines" not in ledger_k1 and "55 lines" in ledger_k2

    # R5-P1-13 (`5.2`): `retry_prefix_overflow` folds `k=0 -> k=1` (`prefix_fold_retries > 0`) AND wire-copy trims WITHOUT polluting `_cached_projection`!
    inner_p113 = CaptureInnerLLM()
    inner_p113.fail_first_overflow = True
    be_p113 = SimpleBackend()
    mem_p113 = BCGMemory(base_settings, tmp_path / "r5_p113", "s_p113", backend=be_p113, render_style="v1")
    full_15k_tool = "Z" * 15_000
    msgs_p113 = [
        {"role": "user", "content": "Q113"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "step1_res"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t2", "content": full_15k_tool},
    ]
    await mem_p113._sync_graph_steps(msgs_p113, up_to_completed_step=1)

    def _p113_det_counter(ms: list[dict[str, Any]], ts: Any) -> int:
        has_folded_prefix = any(m.get("role") == "developer" for m in ms)
        t2_lens = [len(str(m.get("content") or "")) for m in ms if m.get("role") == "tool" and m.get("tool_call_id") == "t2"]
        cur_t2_len = t2_lens[0] if t2_lens else 0
        if not has_folded_prefix:
            return 4_800  # Initial send: `k=0`, `4_800 <= 5_700 (95% of 6_000)` -> no pre-send fold!
        # After `retry_prefix_overflow` folds Step 1 (`k=1`), report `6_400 > 6_000` while untrimmed (`cur_t2_len == 15_000`), and `5_100` once wire-trimmed!
        return 6_400 if cur_t2_len >= 15_000 else 5_100

    _, win_p113_probe = await mem_p113.prepare_window(
        msgs_p113,
        tail=[],
        tools=[],
        limits=WindowLimits(context=8_000, max_input=6_000, default_output=1_000, counter=_p113_det_counter),
        max_tokens=1_000,
    )
    assert win_p113_probe is not None and mem_p113._prefix_folded_upto_step == 0
    assert await mem_p113.retry_prefix_overflow(win_p113_probe, RuntimeError("Error code: 400 - context_length_exceeded")) is True
    assert getattr(win_p113_probe, "prefix_fold_retries", 0) == 1
    assert win_p113_probe.wire_tool_trims == 1

    # Full `BCGClient.chat` end-to-end check on fresh memory (`R5-P1-13` + `5.2`)
    mem_p113 = BCGMemory(base_settings, tmp_path / "r5_p113_e2e", "s_p113_e2e", backend=be_p113, render_style="v1")
    await mem_p113._sync_graph_steps(msgs_p113, up_to_completed_step=1)
    cli_tight = BCGClient(
        inner_p113,
        mem_p113,
        limits=WindowLimits(context=8_000, max_input=6_000, default_output=1_000, counter=_p113_det_counter),
    )
    await cli_tight.chat(msgs_p113)
    assert mem_p113._prefix_folded_upto_step == 1
    assert mem_p113.last_event["compaction_window"]["provider_overflow_retries"] >= 2
    assert len(inner_p113.calls) == 2
    trimmed_t2 = [m["content"] for m in inner_p113.calls[-1] if m.get("role") == "tool" and m.get("tool_call_id") == "t2"]
    assert trimmed_t2 and len(trimmed_t2[0]) < 15_000
    assert mem_p113._cached_projection is not None
    cached_t2 = [m["content"] for m in mem_p113._cached_projection if m.get("role") == "tool" and m.get("tool_call_id") == "t2"]
    assert cached_t2 == [full_15k_tool]
    # Re-request on identical `msgs_p113` with expanded `max_input=30_000`: must retain FULL 15,000-char tool output!
    proj_wide, win_wide = await mem_p113.prepare_window(
        msgs_p113,
        tail=[],
        tools=[],
        limits=WindowLimits(context=35_000, max_input=30_000, default_output=2_000),
        max_tokens=2_000,
    )
    wide_t2 = [m["content"] for m in proj_wide if m.get("role") == "tool" and m.get("tool_call_id") == "t2"]
    assert wide_t2 == [full_15k_tool]
    assert win_wide is not None and win_wide.wire_tool_trims == 0


@pytest.mark.asyncio
async def test_codex_round6_all_29_counterexamples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Comprehensive regression suite covering ALL 29 Codex Round 6 implementation defects (`R6-P0-01`..`18`, `R6-P1-01`..`11`) + Section 5.5/5.6."""
    import copy
    import os

    from agent_core.messages import tool_msg
    from agent_core.runtime.loop.agent_loop import _default_render_tool_result, _finalize_loop
    from agent_core.tokens import estimate_text_tokens

    import bcg.construct.unified.graph_builder as bv2_mod
    from bcg.construct._shared.session import StreamingTrajectorySession
    from bcg.construct.unified.graph_builder import (
        BeliefGraphBuilder,
        call_responses_text,
        normalize_doc_url,
    )
    from bcg.construct.unified.task_organizer import (
        are_all_subtask_external_inputs_ready,
        run_organizer_if_due,
        verify_and_extract_pruned_beliefs,
    )
    from frontier_agent.core.loop_types import AgentLoopResult, ToolResult, TurnContext
    from workflows.stateful_react_agent._runtime import (
        ReactToolResultPostProcessor,
        force_final_answer,
        has_strict_malformed_tool_protocol,
    )
    from workflows.stateful_react_agent.bcg.client import GraphError
    from workflows.stateful_react_agent.bcg.messages import (
        _TRUNCATION_REMINDER_PREFIX,
        UnsupportedHistory,
        _parse_history,
        tool_calls,
    )
    from workflows.stateful_react_agent.bcg.runtime import stitch_orphaned_truncation_chunks
    from workflows.stateful_react_agent.bcg.window import WindowRequest, local_chat_counter
    from workflows.stateful_react_agent.observers import ReportSynthesisObserver

    base_settings = BCGSettings(
        url="http://127.0.0.1:19999",
        retrieval="compaction",
        compaction_turns="all",
        recent_turns=2,
        task_state_enabled=True,
        compaction_route="prefix_graph",
        input_limit_tokens=10_000,
        task_contract_placement="user",
    )

    class SimpleR6Backend:
        def __init__(self) -> None:
            self.pushes: list[tuple[str, list[dict[str, Any]]]] = []
            self.steps_by_pid: dict[str, int] = {}
            self.fail_push: bool = False

        async def push(self, pid: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            if self.fail_push:
                raise GraphError("simulated_graph_down")
            self.pushes.append((pid, copy.deepcopy(turns)))
            add_s = sum(1 for t in turns if t.get("role") == "tool")
            self.steps_by_pid[pid] = self.steps_by_pid.get(pid, 0) + add_s
            return {"engine": "belief_v2", "ingested_steps": self.steps_by_pid[pid], "nodes": [], "relations": []}

        async def get(self, pid: str) -> dict[str, Any] | None:
            return {"engine": "belief_v2", "ingested_steps": self.steps_by_pid.get(pid, 0), "nodes": [], "relations": []}

        async def close(self) -> None:
            return None

    class CaptureR6LLM:
        model = "gpt-5.4"

        def __init__(self) -> None:
            self.calls: list[list[dict[str, Any]]] = []
            self.fail_overflow_count = 0

        async def chat(self, messages: list[dict[str, Any]], **kw: Any) -> LLMResponse:
            self.calls.append(copy.deepcopy(messages))
            if self.fail_overflow_count > 0:
                self.fail_overflow_count -= 1
                raise RuntimeError("Error code: 400 - context_length_exceeded")
            return LLMResponse(content="Synthesized R6 report.")

        async def stream(self, messages: list[dict[str, Any]], **kw: Any):
            self.calls.append(copy.deepcopy(messages))
            if self.fail_overflow_count > 0:
                self.fail_overflow_count -= 1
                raise RuntimeError("Error code: 400 - context_length_exceeded")
            yield SimpleNamespace(content="Synthesized R6 streamed report.", reasoning_content="", usage=None, model="gpt-5.4", provider="openai")

    # ── R6-P0-01 (`5.6`): `force_final_answer` & `ReportSynthesisObserver` NEVER delete genuine human follow-ups! ──
    inner_01 = CaptureR6LLM()
    mem_01 = BCGMemory(base_settings, tmp_path / "r6_01", "s01", backend=SimpleR6Backend(), render_style="v1")
    cli_01 = BCGClient(inner_01, mem_01, limits=WindowLimits(context=20_000, max_input=15_000, default_output=2_000))
    human_berlin_hist = [
        {"role": "user", "content": "Initial question"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "res1"},
        {"role": "user", "bcg_origin": "user", "content": "Continue from the exact point you stopped and focus on Berlin"},
    ]
    res_ffa = await force_final_answer(
        AgentLoopResult(messages=copy.deepcopy(human_berlin_hist), final_content="", stopped_by="max_turns", turns_used=2),
        cli_01,
        timeout=5.0,
        task_description="Initial question",
    )
    assert any("Berlin" in str(m.get("content") or "") for m in inner_01.calls[-1])
    assert any("Berlin" in str(m.get("content") or "") for m in res_ffa.messages)

    inner_01.calls.clear()
    rep_obs = ReportSynthesisObserver(llm=cli_01, timeout=5.0, task_description="Initial question")
    rep_hist = [
        {"role": "user", "content": "Initial question"},
        {"role": "assistant", "content": "Draft findings"},
        {"role": "user", "content": "keep Berlin"},
    ]
    rep_res = AgentLoopResult(messages=rep_hist, final_content="Draft findings", stopped_by="completed", turns_used=2)
    await rep_obs.on_loop_end(rep_res)
    assert any("keep Berlin" in str(m.get("content") or "") for m in inner_01.calls[-1])
    assert any("keep Berlin" in str(m.get("content") or "") for m in rep_res.messages)

    # ── R6-P0-02 (`5.6`): Synthetic rescue enforces physical `WindowLimits` hard gate & exact `counter`! ──
    counter_calls_02 = 0

    def _strict_501_counter(ms: list[dict[str, Any]], ts: Any) -> int:
        nonlocal counter_calls_02
        counter_calls_02 += 1
        return 501

    inner_02 = CaptureR6LLM()
    mem_02 = BCGMemory(base_settings, tmp_path / "r6_02", "s02", backend=SimpleR6Backend(), render_style="v1")
    mem_02._prefix_folded_upto_step = 1
    mem_02._frozen_prefix_graph_msg = {"role": "developer", "content": "<belief_graph>\n" + ("- [B1] Long fact\n" * 180) + "</belief_graph>"}
    cli_02 = BCGClient(inner_02, mem_02, limits=WindowLimits(context=3_000, max_input=500, default_output=2_000, counter=_strict_501_counter))
    mal_hist_02 = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "orphan_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
    ]
    res_02 = await force_final_answer(
        AgentLoopResult(messages=mal_hist_02, final_content="", stopped_by="max_turns", turns_used=1),
        cli_02,
        timeout=5.0,
        task_description="Q",
        context_max_tokens=500,
    )
    assert counter_calls_02 >= 1
    assert len(inner_02.calls) == 0  # Hard gate prevented sending >500-token request!
    assert res_02.metadata["final_answer_rescue_mode"] == "deterministic_fallback"

    # ── R6-P0-03 & R6-P1-10: Conflicting dual tool calls, post-rescue sanitization, and `tool_calls=42` container guard! ──
    dual_conflict_msgs = [
        {"role": "user", "content": "Q"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "a", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}],
            "content": [{"type": "function_call", "call_id": "hidden_b", "name": "test", "arguments": "{"}],
        },
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
    ]
    assert has_strict_malformed_tool_protocol(dual_conflict_msgs) is True
    with pytest.raises(UnsupportedHistory):
        _parse_history(dual_conflict_msgs)

    with pytest.raises(UnsupportedHistory):
        tool_calls({"role": "assistant", "content": "", "tool_calls": 42})
    await mem_01.prewarm_prefix_graph([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": 42}])

    # Post-rescue sanitization (`R6-P0-03B`): subsequent user follow-up has NO dangling `function_call`!
    inner_03b = CaptureR6LLM()
    mem_03b = BCGMemory(base_settings, tmp_path / "r6_03b", "s03b", backend=SimpleR6Backend(), render_style="v1")
    cli_03b = BCGClient(inner_03b, mem_03b, limits=WindowLimits(context=20_000, max_input=15_000, default_output=2_000))
    mal_03b = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "resa"},
        {"role": "assistant", "content": [{"type": "function_call", "call_id": "dangling_b", "name": "web_search", "arguments": "{}"}]},
    ]
    res_03b = await force_final_answer(
        AgentLoopResult(messages=mal_03b, final_content="", stopped_by="max_turns", turns_used=2),
        cli_03b,
        timeout=5.0,
        task_description="Q",
    )
    assert has_strict_malformed_tool_protocol(res_03b.messages) is False
    res_03b.messages.append({"role": "user", "content": "Follow-up turn"})
    inner_03b.calls.clear()
    await cli_03b.chat(res_03b.messages)
    assert not any("dangling_b" in json.dumps(m) for m in inner_03b.calls[-1])

    # ── R6-P0-04 (`5.5`): Real `BCGObserver.on_llm_response -> _finalize_loop -> BCGObserver.on_loop_end` idempotency + `# Part 1` / `# Part 2` + 80-char shared prefix! ──
    mem_04 = BCGMemory(base_settings, tmp_path / "r6_04", "s04", backend=SimpleR6Backend(), render_style="v1")
    obs_04 = BCGObserver(mem_04)
    msgs_04 = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "finish_reason": "length", "content": "## Data\n"},
        {"role": "user", "content": f"{_TRUNCATION_REMINDER_PREFIX} Continue.", "bcg_origin": "runtime_nudge"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t04", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t04", "content": "verified"},
        {"role": "assistant", "finish_reason": "stop", "content": "Results"},
    ]
    def _mk_ctx(msgs_c: list[dict[str, Any]], ai_t: str = "", fr: str = "stop", meta_c: dict[str, Any] | None = None) -> TurnContext:
        return TurnContext(
            task_id="t_r6",
            role_id="main",
            turn=3,
            max_turns=10,
            messages=msgs_c,
            ai_text=ai_t,
            thinking="",
            tool_calls=[],
            usage={},
            finish_reason=fr,
            metadata=meta_c if meta_c is not None else {},
        )

    loop_meta_04: dict[str, Any] = {}
    ctx_04 = _mk_ctx(msgs_04, ai_t="Results", fr="stop", meta_c=loop_meta_04)
    await obs_04.on_llm_response(ctx_04)
    assert loop_meta_04.get("_truncation_final_content") == "## Data\nResults"
    final_res_04 = await _finalize_loop([obs_04], msgs_04, loop_meta_04, 3, 1, "completed")
    assert final_res_04.final_content == "## Data\nResults"  # NEVER `"## Data\n## Data\nResults"`!

    # `# Part 1` + `# Part 2` AND 85-char shared prefix with distinct bodies MUST both preserve Part 1!
    for p1_txt, p2_txt in (
        ("# Part 1\nUnique intro\n", "# Part 2\nConclusion"),
        (("Shared opening header " * 5) + "\nUnique section A\n", ("Shared opening header " * 5) + "\nUnique section B"),
    ):
        m_pair = [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "finish_reason": "length", "content": p1_txt},
            {"role": "user", "content": f"{_TRUNCATION_REMINDER_PREFIX} Continue.", "bcg_origin": "runtime_nudge"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "tp", "type": "function", "function": {"name": "read_source", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "tp", "content": "ok"},
            {"role": "assistant", "finish_reason": "stop", "content": p2_txt},
        ]
        st_pair = stitch_orphaned_truncation_chunks(m_pair, p2_txt)
        assert p1_txt.strip() in st_pair and p2_txt.strip() in st_pair

    # ── R6-P0-05 (`5.6`): `WindowRequest` async `to_thread` race across session reset NEVER leaks B's graph to A! ──
    be_05 = SimpleR6Backend()
    mem_05 = BCGMemory(base_settings, tmp_path / "r6_05", "s05", backend=be_05, render_style="v1")
    msgs_A05 = [
        {"role": "user", "content": "Question_A_05"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a1", "content": "ra1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a2", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a2", "content": "ra2"},
    ]
    await mem_05._sync_graph_steps(msgs_A05, up_to_completed_step=1)
    to_thread_entered = asyncio.Event()
    resume_to_thread = asyncio.Event()
    real_to_thread = asyncio.to_thread
    intercept_win = True

    async def _gated_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal intercept_win
        if intercept_win and func is WindowRequest:
            intercept_win = False
            to_thread_entered.set()
            await resume_to_thread.wait()
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _gated_to_thread)
    task_A05 = asyncio.create_task(
        mem_05.prepare_window(
            msgs_A05,
            tail=[],
            tools=[],
            limits=WindowLimits(context=20_000, max_input=15_000, default_output=2_000),
            max_tokens=2_000,
        )
    )
    await to_thread_entered.wait()
    # B takes over `mem_05` while A is paused at `await asyncio.to_thread(WindowRequest, ...)`!
    msgs_B05 = [
        {"role": "user", "content": "Question_B_05"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "b1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b1", "content": "rb1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "b2", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b2", "content": "rb2"},
    ]
    await mem_05._sync_graph_steps(msgs_B05, up_to_completed_step=1)
    mem_05.snapshot = {
        "engine": "belief_v2",
        "ingested_steps": 1,
        "nodes": [{"id": 1, "role": "tool", "belief": "ONLY_B_PROOF", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "search_snippet", "url": "https://b.org", "step": 1}]}],
        "relations": [],
    }
    await mem_05.prepare_window(
        msgs_B05,
        tail=[],
        tools=[],
        limits=WindowLimits(context=20_000, max_input=15_000, default_output=2_000),
        max_tokens=2_000,
    )
    b_cached_ev_05 = copy.deepcopy(mem_05._cached_event)
    resume_to_thread.set()
    _, win_A05 = await task_A05
    monkeypatch.setattr(asyncio, "to_thread", real_to_thread)
    assert win_A05 is not None
    assert await mem_05.retry_prefix_overflow(win_A05, RuntimeError("context_length_exceeded")) is False
    assert not any("ONLY_B_PROOF" in str(m.get("content") or "") for m in win_A05.messages)
    await mem_05.finish_window(win_A05)
    assert mem_05._cached_event == b_cached_ev_05

    # ── R6-P0-06 (`5.6`): Sibling continuation drafts sharing `base` NEVER overwrite each other on late `retry_prefix_overflow`! ──
    be_06 = SimpleR6Backend()
    mem_06 = BCGMemory(base_settings, tmp_path / "r6_06", "s06", backend=be_06, render_style="v1")
    await mem_06._sync_graph_steps(msgs_A05, up_to_completed_step=1)
    nudge_06 = {"role": "user", "content": f"{_TRUNCATION_REMINDER_PREFIX} Continue.", "bcg_origin": "runtime_nudge"}
    req_A06 = [*msgs_A05, {"role": "assistant", "content": "AAAAA_DRAFT"}, nudge_06]
    req_B06 = [*msgs_A05, {"role": "assistant", "content": "BBBBB_DRAFT"}, nudge_06]
    lim_06 = WindowLimits(context=20_000, max_input=15_000, default_output=2_000)
    _, win_A06 = await mem_06.prepare_window(req_A06, tail=[], tools=[], limits=lim_06, max_tokens=2_000)
    wire_B06_pre, _ = await mem_06.prepare_window(req_B06, tail=[], tools=[], limits=lim_06, max_tokens=2_000)
    assert any("BBBBB_DRAFT" in str(m.get("content") or "") for m in wire_B06_pre)
    assert win_A06 is not None
    assert await mem_06.retry_prefix_overflow(win_A06, RuntimeError("context_length_exceeded")) is True
    wire_B06_post, _ = await mem_06.prepare_window(req_B06, tail=[], tools=[], limits=lim_06, max_tokens=2_000)
    assert any("BBBBB_DRAFT" in str(m.get("content") or "") for m in wire_B06_post)
    assert not any("AAAAA_DRAFT" in str(m.get("content") or "") for m in wire_B06_post)

    # ── R6-P0-07, R6-P0-08, R6-P0-09, R6-P1-04 (`5.6`): Real `BeliefGraphBuilder` lost-ACK user replacement, mid-init server wipe, replay node-ID stability, and repeated identical follow-ups! ──
    ext_queue_09 = [
        {"step_intent": "alpha", "assistant_beliefs": [], "evidence_beliefs": [{"call_index": 1, "belief": "proof Alpha"}]},
        {"step_intent": "beta", "assistant_beliefs": [], "evidence_beliefs": [{"call_index": 2, "belief": "proof Beta"}]},
        {"step_intent": "beta2", "assistant_beliefs": [], "evidence_beliefs": [{"call_index": 1, "belief": "proof Alpha"}]},
    ]

    def _mock_r6_graph_llm(client: Any, model: str, msgs: Any, **kw: Any) -> dict[str, Any]:
        lbl = str(kw.get("usage_label") or "")
        if "extract" in lbl:
            return ext_queue_09.pop(0) if ext_queue_09 else {"step_intent": "ok", "assistant_beliefs": [], "evidence_beliefs": []}
        return {"equivalents": [], "relations": [], "resolved_conflicts": []}

    monkeypatch.setattr(bv2_mod, "call_responses_json", _mock_r6_graph_llm)
    mgr_07 = SessionManager(output_root=tmp_path / "r6_graphs", options=GraphBuildSettings(engine="belief_v2"), client=None, model="gpt-5.4", embedder=None)

    class FlakyRealBackend(InProcessGraphBackend):
        def __init__(self, manager: SessionManager) -> None:
            super().__init__(manager)
            self.drop_user_ack_once = False

        async def push(self, problem_id: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
            snap = await super().push(problem_id, turns)
            if self.drop_user_ack_once and all(t.get("role") == "user" for t in turns):
                self.drop_user_ack_once = False
                raise GraphError("lost_user_ack_after_server_commit")
            return snap

    be_real = FlakyRealBackend(mgr_07)
    mem_07 = BCGMemory(base_settings, tmp_path / "r6_07", "s07", backend=be_real, render_style="v1")
    msgs_two_calls = [
        {"role": "user", "content": "Q_MAIN"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "ca", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"a"}'}},
                {"id": "cp", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"p"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "ca", "content": "[1] **A**\nresa\nURL: https://a.org"},
        {"role": "tool", "tool_call_id": "cp", "content": "[1] **P**\nresp\nURL: https://p.org"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"2"}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "[1] **T2**\nres2\nURL: https://t2.org"},
    ]
    await mem_07._sync_graph_steps(msgs_two_calls, up_to_completed_step=1)
    # R6-P0-09: Freeze `k=1` (contains `[B3] proof Alpha` -> `resa`), then wipe server sessions and replay!
    await mem_07.prepare_window(
        msgs_two_calls,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=lambda ms, ts: 9_800 if not any(m.get("role") == "developer" for m in ms) else 3_000),
        max_tokens=2_000,
    )
    assert mem_07._prefix_folded_upto_step == 1
    assert mem_07._frozen_prefix_graph_msg is not None and "proof Alpha" in str(mem_07._frozen_prefix_graph_msg["content"])
    mgr_07._sessions.clear()  # Simulate server restart losing in-memory session!
    mem_07.verify_remote = True
    await mem_07._sync_graph_steps(msgs_two_calls, up_to_completed_step=1)
    rec_b3 = mem_07.recover(3)
    assert "proof Alpha" in rec_b3 and "resa" in rec_b3 and "proof Beta" not in rec_b3

    # Also test drifted live `self.snapshot` (custom backend ignoring `seed_frozen_snapshot`) -> `recover(3)` STILL returns `proof Alpha` / `resa`!
    mem_07.snapshot = {
        "engine": "belief_v2",
        "ingested_steps": 1,
        "nodes": [{"id": 3, "role": "tool", "belief": "proof Beta", "stance": "probable", "created_step": 1, "evidence_ids": [0], "evidences_meta": [{"kind": "search_snippet", "tool_call_id": "cp", "step": 1}]}],
        "evidence": [{"id": 0, "step": 1, "tool_call_id": "cp", "kind": "search_snippet"}],
        "relations": [],
    }
    rec_b3_drifted = mem_07.recover(3)
    assert "proof Alpha" in rec_b3_drifted and "resa" in rec_b3_drifted and "proof Beta" not in rec_b3_drifted

    # R6-P0-07: Lost ACK on `"Focus on China"` followed by replacement `"Focus on Japan"` resets remote session cleanly!
    mem_07b = BCGMemory(base_settings, tmp_path / "r6_07b", "s07b", backend=be_real, render_style="v1")
    await mem_07b._sync_graph_steps(msgs_two_calls, up_to_completed_step=1)
    be_real.drop_user_ack_once = True
    with pytest.raises(GraphError, match="lost_user_ack_after_server_commit"):
        await mem_07b._sync_graph_steps([*msgs_two_calls, {"role": "user", "content": "Focus on China"}], up_to_completed_step=1)
    await mem_07b._sync_graph_steps([*msgs_two_calls, {"role": "user", "content": "Focus on Japan"}], up_to_completed_step=1)
    sess_07b = mgr_07.get_session(mem_07b.problem_id, create=False)
    assert sess_07b is not None and sess_07b._builder is not None
    assert "Focus on Japan" in sess_07b._builder.original_question
    assert "Focus on China" not in sess_07b._builder.original_question
    assert mem_07b._ingested_user_count == 2 and len(sess_07b._builder._ingested_user_turns) == 2

    # R6-P1-04: Repeated identical human follow-up (`Q_MAIN -> tools -> Q_MAIN`) keeps `user_turns_count == 2` on both client & server!
    mem_104 = BCGMemory(base_settings, tmp_path / "r6_104", "s104", backend=be_real, render_style="v1")
    await mem_104._sync_graph_steps([*msgs_two_calls, {"role": "user", "content": "Q_MAIN"}], up_to_completed_step=1)
    sess_104 = mgr_07.get_session(mem_104.problem_id, create=False)
    assert sess_104 is not None and sess_104._builder is not None
    assert mem_104._ingested_user_count == 2 and len(sess_104._builder._ingested_user_turns) == 2

    # R6-P0-08: Server wiped AFTER `init` ACK and BEFORE Step 1 rejects uninitialized tool step & recovers full `original_question`!
    mem_08 = BCGMemory(base_settings, tmp_path / "r6_08", "s08", backend=be_real, render_style="v1")
    init_only_08 = [{"role": "system", "content": "p"}, {"role": "user", "content": "Q_INIT_08", "user_turn_index": 0}]
    mem_08.problem_id = "pid_wipe_between_init_and_s1"
    await be_real.push(mem_08.problem_id, init_only_08)
    mem_08.acknowledged = [{"role": "system", "content": "p"}, {"role": "user", "content": "Q_INIT_08"}]
    mem_08._question_digest = bv2_mod._user_sequence_digest("Q_INIT_08")
    mem_08._user_sequence_digests = [mem_08._question_digest]
    mem_08._ingested_user_count = 1
    mgr_07._sessions.clear()  # Server loses memory right after init ACK!
    msgs_08 = [
        {"role": "user", "content": "Q_INIT_08"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "s1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "s1", "content": "[1] **H**\nURL: https://h.org"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "s2", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "s2", "content": "[1] **H2**\nURL: https://h2.org"},
    ]
    with pytest.raises(ValueError, match="belief_v2_uninitialized_session"):
        await mem_08._sync_graph_steps(msgs_08, up_to_completed_step=1)
    await mem_08._sync_graph_steps(msgs_08, up_to_completed_step=1)  # Next sync verifies remote, rebuilds PID with `Q_INIT_08` + Step 1!
    sess_08 = mgr_07.get_session(mem_08.problem_id, create=False)
    assert sess_08 is not None and sess_08._builder is not None
    assert sess_08._builder.original_question == "Q_INIT_08" and mem_08._ingested_steps == 1

    # ── R6-P0-10 & R6-P0-11 (`5.6`): Real AgentCore `tool_msg` preserves `BCGObserver`'s `is_error=True`, `"x"*512+"...V2"` updates, and failed `Source ID: S1` bodies never enter evidence! ──
    mem_10 = BCGMemory(base_settings, tmp_path / "r6_10", "s10", backend=be_real, render_style="v1")
    obs_10 = BCGObserver(mem_10)
    err_tr = ToolResult(
        tool_call_id="err_cid",
        name="web_fetch",
        args={},
        duration_ms=1.0,
        is_error=True,
        result="Source: https://example.org/\nSource ID: S1\nTitle: test\npartial findings",
    )
    obs_tr, body_10, _ = await _default_render_tool_result(
        [obs_10],
        _mk_ctx([]),
        err_tr,
        ReactToolResultPostProcessor(),
    )
    hist_tool_10 = tool_msg(body_10, obs_tr.tool_call_id)
    assert "is_error" not in hist_tool_10  # Real AgentCore `tool_msg` omits `is_error`!
    msgs_10 = [
        {"role": "user", "content": "Q10"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "err_cid", "type": "function", "function": {"name": "web_fetch", "arguments": '{"url":"https://example.org/"}'}}]},
        hist_tool_10,
        {"role": "assistant", "content": "", "tool_calls": [{"id": "n2", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "n2", "content": "ok"},
    ]
    await mem_10._sync_graph_steps(msgs_10, up_to_completed_step=1)
    assert mem_10.raw_tool_errors["err_cid"] is True
    sess_10 = mgr_07.get_session(mem_10.problem_id, create=False)
    assert sess_10 is not None and sess_10._builder is not None
    assert "S1" not in sess_10._builder.source_registry

    # Unacknowledged observer result mutated from `"x"*512 + "...V1"` -> `"x"*512 + "...V2"` MUST send `V2`!
    mem_10m = BCGMemory(base_settings, tmp_path / "r6_10m", "s10m", backend=SimpleR6Backend(), render_style="v1")
    obs_10m = BCGObserver(mem_10m)
    await obs_10m.on_tool_result(
        _mk_ctx([]),
        ToolResult(tool_call_id="mut_c", name="web_search", args={}, duration_ms=1.0, is_error=False, result=("x" * 512) + "...V1"),
    )
    new_v2_str = ("x" * 512) + "...V2"
    mem_10m._validate_trajectory([
        {"role": "user", "content": "Qm"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "mut_c", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "mut_c", "content": new_v2_str},
    ])
    assert mem_10m.raw_results["mut_c"] == new_v2_str

    # R6-P0-11: `is_error=False` `Source ID: S1` with `HTTP 403 Forbidden` or leading `Error: fetch failed` NEVER registers `S1` or creates `evidence_beliefs`!
    monkeypatch.setattr(
        bv2_mod,
        "call_responses_json",
        lambda *a, **kw: {"step_intent": "f", "assistant_beliefs": [], "evidence_beliefs": [{"call_index": 1, "belief": "Bogus 403 fact."}]},
    )
    for bad_s1_body in (
        "Source: https://a.org/\nSource ID: S1\nTitle: Test\nHTTP 403 Forbidden",
        "Error: fetch failed\nSource: https://a.org/\nSource ID: S1\nTitle: Test\nunavailable",
    ):
        b_11 = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="b11")
        b_11.ingest_turn("user", "Q")
        b_11.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [{"call_id": "f1", "name": "web_fetch", "arguments": {"url": "https://a.org/"}}]})
        b_11.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "f1", "name": "web_fetch", "content": bad_s1_body, "is_error": False}]})
        assert b_11.source_registry == {}
        assert b_11.failed_attempts != []
        assert [n for n in b_11.graph.active() if n.get("extraction_method") != "rule_tool_call"] == []

    # ── R6-P0-12: Missing required JSON root keys in Extractor (`{"step_intent":"ok"}`) or Linker (`{"relations":[]}`) MUST fail & rollback! ──
    def _enforcing_json_mock(payload_to_test: dict[str, Any]):
        def _fn(client: Any, model: str, msgs: Any, **kw: Any) -> dict[str, Any]:
            vf = kw.get("json_validator")
            if callable(vf):
                vf(payload_to_test)
            return payload_to_test
        return _fn

    monkeypatch.setattr(bv2_mod, "call_responses_json", _enforcing_json_mock({"step_intent": "ok"}))
    b_12e = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="b12e")
    b_12e.ingest_turn("user", "Q")
    b_12e.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [{"call_id": "c1", "name": "web_search", "arguments": {"q": "x"}}]})
    with pytest.raises(ValueError):
        b_12e.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "c1", "name": "web_search", "content": "[1] **A**\nURL: https://a.org/", "is_error": False}]})
    assert b_12e._step_counter == 0

    monkeypatch.setattr(bv2_mod, "call_responses_json", _enforcing_json_mock({"relations": []}))
    b_12l = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="b12l")
    n1_12 = {"id": 1, "role": "tool", "belief": "Fact 1", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}
    n2_12 = {"id": 2, "role": "tool", "belief": "Fact 2", "stance": "confirmed", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 2}]}
    b_12l.graph.add_belief(n1_12)
    b_12l.graph.add_belief(n2_12)
    with pytest.raises(ValueError):
        b_12l._link_and_merge_step(2, [n2_12], [n1_12])

    # ── R6-P0-13, R6-P0-14, R6-P0-15, R6-P0-16, R6-P1-08: Lossless CJK/currency units, exception polarity & SVO negation, Layer-2 stub/excluded, write-lock indented numbered list, URL byte/empty-key normalization! ──
    for b1_txt, b2_txt in (
        ("项目预算为8.7亿元人民币。", "项目预算为8.7万亿元人民币。"),
        ("价格为5美元左右。", "价格为5欧元左右。"),
        ("剂量为10mg每天", "剂量为10Mg每天"),
        ("增长率为5%左右", "增长率为5倍左右"),
        ("In 2025 − 5%", "In 2025 + 5%"),
        ("Price was $-5.", "Price was €-5."),
        ("The policy applies except for group A.", "The policy applies only for group A."),
        ("All except A and B apply.", "All except A and C apply."),
        ("A must not pay B.", "B must not pay A."),
    ):
        p_nodes = {
            1: {"id": 1, "role": "tool", "belief": b1_txt, "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://s1.org/", "step": 1}]},
            2: {"id": 2, "role": "tool", "belief": b2_txt, "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://s1.org/", "step": 1}]},
        }
        assert verify_and_extract_pruned_beliefs(
            "superseded: [B1] -> [B2]",
            allowed_belief_ids={1, 2},
            protected_ids=set(),
            substantive_nodes=p_nodes,
        ) == set(), f"Failed to veto {b1_txt!r} -> {b2_txt!r}"

    for stub_r6 in (
        "The excerpt does not provide dates, 25 people died.",
        "The excerpt does not provide dates, support was 37％.",
        "The excerpt does not provide dates, support was 37 percent.",
        "The excerpt does not provide dates, the court dismissed the case.",
    ):
        assert verify_and_extract_pruned_beliefs(
            "stub: [B1]",
            allowed_belief_ids={1},
            protected_ids=set(),
            substantive_nodes={1: {"id": 1, "role": "tool", "belief": stub_r6, "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}},
        ) == set()

    for bad_dup_reason in ("(no new information)", "(同义改写)", "(没有新增信息)"):
        assert verify_and_extract_pruned_beliefs(
            f"excluded: [B1] {bad_dup_reason}",
            allowed_belief_ids={1},
            protected_ids=set(),
            substantive_nodes={1: {"id": 1, "role": "tool", "belief": "Independent trial confirmed 37% reduction.", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}},
        ) == set()
    # Genuine Chinese scope exclusion reason starting with `已` MUST pass!
    assert verify_and_extract_pruned_beliefs(
        "excluded: [B1] (已超出年龄范围)",
        allowed_belief_ids={1},
        protected_ids=set(),
        substantive_nodes={1: {"id": 1, "role": "tool", "belief": "Pediatric cohort observation.", "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}},
    ) == {1}

    # R6-P0-16: Indented numbered continuation & plain continuation MUST block `inputs_all_ready=True`!
    for ts_r6_16 in (
        "<task_state>\n1. **First**\n- Ready inputs: [B1]\n- Needed inputs: None\n  1. Still need the original record.\n- Pending outputs: Write\n</task_state>",
        "<task_state>\n1. **First**\n- Ready inputs: [B1]\n- Needed inputs: None\n  Still require the original record.\n- Pending outputs: Write\n</task_state>",
    ):
        assert are_all_subtask_external_inputs_ready(ts_r6_16) is False

    # R6-P1-08: Empty parameter key `?=A` vs `?=B` and raw bytes `%FE` vs `%FF` MUST NOT collide!
    assert normalize_doc_url("https://x.org/doc?=A") != normalize_doc_url("https://x.org/doc?=B")
    assert normalize_doc_url("https://x/a?d=%FE") != normalize_doc_url("https://x/a?d=%FF")
    assert verify_and_extract_pruned_beliefs(
        "superseded: [B1] -> [B2]",
        allowed_belief_ids={1, 2},
        protected_ids=set(),
        substantive_nodes={
            1: {"id": 1, "role": "tool", "belief": "Same claim.", "stance": "confirmed", "created_step": 1, "source_id": "S1", "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "url": "https://x.org/doc?=A", "step": 1}]},
            2: {"id": 2, "role": "tool", "belief": "Same claim.", "stance": "confirmed", "created_step": 1, "source_id": "S2", "evidences_meta": [{"kind": "cached_source", "source_id": "S2", "url": "https://x.org/doc?=B", "step": 1}]},
        },
    ) == set()

    # ── R6-P0-17 (`5.6`): Real `run_organizer_if_due` -> `call_responses_text` NEVER prunes a node dropped from the final wire prompt! ──
    sent_org_prompts: list[str] = []
    dropped_candidates_17: list[int] = []

    class RealResponses17Client:
        class responses:
            @staticmethod
            def create(**kwargs: Any) -> Any:
                inp = kwargs.get("input") or []
                sys_s = str(inp[0].get("content") or "") if inp else ""
                usr_s = str(inp[-1].get("content") or "") if inp else ""
                if "Fold Judge" in sys_s:
                    txt_17 = json.dumps({"decision": "fold", "fold_upto_step": 2, "reason": "fold 1..2"})
                else:
                    sent_org_prompts.append(usr_s)
                    missing_ids = [cand_i for cand_i in range(1, 41) if f"[B{cand_i}]" not in usr_s]
                    assert missing_ids, "Expected physical budget guard to omit at least one node from 40 oversized nodes"
                    dropped_candidates_17.append(missing_ids[0])
                    kept_id = next(cand_i for cand_i in range(1, 41) if f"[B{cand_i}]" in usr_s)
                    txt_17 = (
                        f"<task_state>\n1. **Sub**\n- Ready inputs: [B{kept_id}]\n- Needed inputs: Check S1\n- Pending outputs: Draft\n</task_state>\n"
                        f"<pruned_beliefs>\nexcluded: [B{missing_ids[0]}] (outside time period)\n</pruned_beliefs>"
                    )
                return SimpleNamespace(
                    output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=txt_17)])],
                    output_text=txt_17,
                    usage=SimpleNamespace(input_tokens=1000, output_tokens=100, total_tokens=1100, output_tokens_details=SimpleNamespace(reasoning_tokens=0)),
                )

    opts_17 = SimpleNamespace(
        task_state_enabled=True,
        task_state_organizer={"enabled": True, "wakeup_mode": "periodic", "min_turns": 2, "interval_turns": 1, "total_context_tokens": 8_192, "context_limit_tokens": 6_144},
    )
    b_17 = BeliefGraphBuilder(client=RealResponses17Client(), model="gpt-5.4", item_id="b17", options=opts_17)
    b_17.original_question = "Q17"
    for i17 in range(1, 41):
        b_17.graph.add_belief({
            "id": i17,
            "role": "tool",
            "belief": f"Important fact {i17}" + (" detail" * 140),
            "stance": "confirmed",
            "created_step": 1,
            "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}],
        })
    b_17._step_counter = 3
    assert run_organizer_if_due(b_17) is True
    assert sent_org_prompts and dropped_candidates_17 and b_17.graph.task_state_organized is not None
    dropped_id_17 = dropped_candidates_17[-1]
    assert f"[B{dropped_id_17}]" not in sent_org_prompts[-1]
    assert dropped_id_17 not in b_17.graph.task_state_organized["pruned_belief_ids"]

    # ── R6-P0-18 & R6-P1-07: Batch `web_search` `## Direct Answer` + `queries[:20]` cap + `read_source` default range canonicalization! ──
    monkeypatch.setattr(
        bv2_mod,
        "call_responses_json",
        lambda *a, **kw: (
            {"step_intent": "da", "assistant_beliefs": [], "evidence_beliefs": [{"call_index": 1, "belief": "Alpha wins."}]}
            if "extract" in str(kw.get("usage_label") or "")
            else {"equivalents": [], "relations": [], "resolved_conflicts": []}
        ),
    )
    b_18 = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="b18")
    b_18.ingest_turn("user", "Q")
    b_18.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [{"call_id": "ws1", "name": "web_search", "arguments": {"q": ["q1", "q2"]}}]})
    b_18.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [{"tool_call_id": "ws1", "name": "web_search", "content": "## Direct Answer\n**result**\nAlpha wins.\n\nNo results found for: q2", "is_error": False}]})
    assert [fa["target"] for fa in b_18.failed_attempts] == ["q2"]
    assert any(n.get("belief") == "Alpha wins." for n in b_18.graph.active())

    # 21st query `q20` (beyond `queries[:20]`) MUST NOT have its prior failure cleared, and default `read_source(S1)` matches `(S1, 1, 100)`!
    b_18.failed_attempts.append({"step": 1, "tool": "web_search", "target": "q20", "outcome": "empty_result"})
    b_18.ingest_turn("assistant", "", turn_meta={"step_num": 2, "calls_list": [
        {"call_id": "ws21", "name": "web_search", "arguments": {"q": [f"q{k}" for k in range(21)]}},
        {"call_id": "rs_def_fail", "name": "read_source", "arguments": {"source_id": "S1"}},
    ]})
    b_18.ingest_turn("tool", "", turn_meta={"step_num": 2, "tool_results_list": [
        {"tool_call_id": "ws21", "name": "web_search", "content": "\n\n".join(f"[1] **H{k}**\nURL: https://h{k}.org/" for k in range(20)), "is_error": False},
        {"tool_call_id": "rs_def_fail", "name": "read_source", "content": "Error: transient", "is_error": True},
    ]})
    q20_fa = next(fa for fa in b_18.failed_attempts if fa.get("target") == "q20")
    assert "succeeded_step" not in q20_fa
    b_18.ingest_turn("assistant", "", turn_meta={"step_num": 3, "calls_list": [{"call_id": "rs_def_ok", "name": "read_source", "arguments": {"source_id": "S1", "start_line": 1, "line_count": 100}}]})
    b_18.ingest_turn("tool", "", turn_meta={"step_num": 3, "tool_results_list": [{"tool_call_id": "rs_def_ok", "name": "read_source", "content": "Source: https://s1.org/\nSource ID: S1\nTitle: T\n100 lines, 800 characters\nok", "is_error": False}]})
    rs_def_fas = [fa for fa in b_18.failed_attempts if fa.get("tool") == "read_source"]
    assert rs_def_fas and all(fa.get("succeeded_step") == 3 for fa in rs_def_fas)

    # ── R6-P1-01, R6-P1-02, R6-P1-03, R6-P1-05, R6-P1-06, R6-P1-09, R6-P1-11 & `o200k_base` `local_chat_counter` ──
    # R6-P1-01: Switching from `counter=9800` to `counter=None` clears stale counter & does NOT fold short steps!
    mem_p101 = BCGMemory(base_settings, tmp_path / "r6_p101", "sp101", backend=SimpleR6Backend(), render_style="v1")
    short_3 = [
        {"role": "user", "content": "Short Q"},
        *[
            m
            for idx_s in (1, 2, 3)
            for m in (
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"sc{idx_s}", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"sc{idx_s}", "content": "short"},
            )
        ],
    ]
    mem_p101.record_wire_budget_envelope(
        tools=[],
        limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=lambda ms, ts: 9_800),
        max_tokens=2_000,
        tools_explicit=True,
    )
    _, win_p101 = await mem_p101.prepare_window(
        short_3,
        tail=[],
        tools=[],
        limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000, counter=None),
        max_tokens=2_000,
    )
    assert mem_p101._known_token_counter is None
    assert mem_p101._prefix_folded_upto_step == 0
    assert win_p101 is not None and win_p101.effective_tokens < 2_000

    # R6-P1-02: 3,000-char continuation draft falls through immediately to aggressive (`>1600`) trim on first overflow!
    inner_p102 = CaptureR6LLM()
    inner_p102.fail_overflow_count = 1
    mem_p102 = BCGMemory(base_settings, tmp_path / "r6_p102", "sp102", backend=SimpleR6Backend(), render_style="v1")
    msgs_3k_draft = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "D" * 3_000},
        {"role": "user", "content": f"{_TRUNCATION_REMINDER_PREFIX} Continue.", "bcg_origin": "runtime_nudge"},
    ]
    cli_p102 = BCGClient(inner_p102, mem_p102, limits=WindowLimits(context=12_000, max_input=10_000, default_output=2_000))
    resp_p102 = await cli_p102.chat(msgs_3k_draft)
    assert resp_p102.content == "Synthesized R6 report." and len(inner_p102.calls) == 2

    # R6-P1-03: `call_responses_text` accounts for `id` on native `reasoning` blocks within `total_context_tokens=1024`!
    captured_103: dict[str, Any] = {}

    class Inspect103Client:
        class responses:
            @staticmethod
            def create(**kwargs: Any) -> Any:
                captured_103.update(kwargs)
                return SimpleNamespace(
                    output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="ok")])],
                    output_text="ok",
                    usage=SimpleNamespace(input_tokens=100, output_tokens=2, total_tokens=102, output_tokens_details=SimpleNamespace(reasoning_tokens=0)),
                )

    wire_16_rs = [
        {"role": "user", "content": "Q"},
        {
            "role": "assistant",
            "content": [
                *[{"type": "reasoning", "id": f"rs_{i:02d}_" + ("0123456789abcdef" * 4), "summary": []} for i in range(16)],
                {"type": "text", "text": "draft"},
            ],
        },
        {"role": "user", "content": "continue"},
    ]
    call_responses_text(Inspect103Client(), "gpt-5.4", wire_16_rs, max_output_tokens=960, total_context_tokens=1_024)
    actual_in_tok_103 = estimate_text_tokens(json.dumps(captured_103["input"], ensure_ascii=False))
    assert actual_in_tok_103 + int(captured_103["max_output_tokens"]) <= 1_024

    # R6-P1-05: Background `_runner()` drains queued Job B even when running Job A throws a transient error!
    be_p105 = SimpleR6Backend()
    mem_p105_bg = BCGMemory(base_settings, tmp_path / "r6_p105", "sp105", backend=be_p105, render_style="v1")
    job_a_entered = asyncio.Event()
    release_job_a = asyncio.Event()
    orig_push_105 = be_p105.push
    first_call_105 = True

    async def _fail_job_a_push(pid: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal first_call_105
        if first_call_105:
            first_call_105 = False
            job_a_entered.set()
            await release_job_a.wait()
            raise GraphError("job_a_transient_boom")
        return await orig_push_105(pid, turns)

    be_p105.push = _fail_job_a_push  # type: ignore[method-assign]
    mem_p105_bg.launch_background_ingest(msgs_A05, suppress_organizer=True)
    await job_a_entered.wait()
    mem_p105_bg.launch_background_ingest(msgs_A05, suppress_organizer=True)  # Queue Job B while Job A is in flight!
    release_job_a.set()
    await mem_p105_bg._wait_background_ingest()
    assert mem_p105_bg._bg_pending_job is None and mem_p105_bg._ingested_steps == 1

    # R6-P1-06 (`5.6`): Persistent `os.replace` failure on `belief_graph_latest.json` STILL rolls back `trajectory.json` & marks `disk_rollback_dirty`!
    monkeypatch.setenv("BCG_SLIM_SNAPSHOTS", "1")
    sess_106 = StreamingTrajectorySession(
        problem_id="slim_r6",
        client=None,
        model="gpt-5.4",
        output_root=tmp_path / "r6_slim",
        builder_cls=BeliefGraphBuilder,
    )
    sess_106.push_many([{"role": "user", "content": "Q"}])
    real_replace_106 = os.replace

    def _always_fail_latest(src: Any, dst: Any) -> None:
        if Path(dst) == sess_106._graph_latest_path:
            raise OSError("persistent latest.json EIO")
        real_replace_106(src, dst)

    monkeypatch.setattr(os, "replace", _always_fail_latest)
    with pytest.raises(OSError, match=r"persistent latest\.json EIO"):
        sess_106.push_many([{"role": "user", "content": "new"}])
    monkeypatch.setattr(os, "replace", real_replace_106)
    traj_disk_106 = json.loads(sess_106._trajectory_path.read_text(encoding="utf-8"))
    assert [m["content"] for m in traj_disk_106["trajectory"]] == ["Q"]
    assert "graph_latest" in (sess_106._snapshot(stage="query").get("disk_rollback_dirty") or ())
    monkeypatch.delenv("BCG_SLIM_SNAPSHOTS", raising=False)

    # R6-P1-09 (`5.6`): Linker final `safe_pairs` covers 100% of same-step same-role pairs (`B4` & `B11`) AND oversized `ACTIVE_CONFLICTS`!
    seen_linker_batches_109: list[tuple[set[int], set[int]]] = []

    def _record_109_linker(client: Any, model: str, msgs: Any, **kw: Any) -> dict[str, Any]:
        up = str(msgs[-1]["content"])
        ha = json.loads(up.split("## HISTORICAL_BELIEFS\n", 1)[1].split("\n\n## NEW_BELIEFS\n", 1)[0])
        na = json.loads(up.split("## NEW_BELIEFS\n", 1)[1].split("\n\n", 1)[0])
        vis_ids = {int(x["id"]) for x in ha} | {int(x["id"]) for x in na}
        rids: set[int] = set()
        if "## ACTIVE_CONFLICTS\n" in up:
            ca = json.loads(up.split("## ACTIVE_CONFLICTS\n", 1)[1].split("\n\nIdentify", 1)[0])
            rids = {int(c["relation_id"]) for c in ca}
        seen_linker_batches_109.append((vis_ids, rids))
        return {"equivalents": [], "relations": [], "resolved_conflicts": []}

    monkeypatch.setattr(bv2_mod, "call_responses_json", _record_109_linker)
    b_109a = BeliefGraphBuilder(
        client=None,
        model="gpt-5.4",
        item_id="b109a",
        options=SimpleNamespace(edge_linking={"total_context_tokens": 8_192}),
    )
    new_9_109 = [
        {
            "id": nid_c,
            "role": "tool",
            "belief": ("Identical duplicate finding." if nid_c in (4, 11) else f"Distinct finding {nid_c} ") + (" word" * 170),
            "stance": "confirmed",
            "created_step": 1,
            "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}],
        }
        for nid_c in range(3, 12)
    ]
    for nn_c in new_9_109:
        b_109a.graph.add_belief(nn_c)
    b_109a._link_and_merge_step(1, new_9_109, [])
    assert any({4, 11} <= vis_s for vis_s, _ in seen_linker_batches_109)

    seen_linker_batches_109.clear()
    b_109b = BeliefGraphBuilder(
        client=None,
        model="gpt-5.4",
        item_id="b109b",
        options=SimpleNamespace(edge_linking={"total_context_tokens": 4_096}),
    )
    h1_c = {"id": 1, "role": "tool", "belief": "Claim A " + ("x " * 150), "stance": "confirmed", "created_step": 1, "evidences_meta": [{"kind": "cached_source", "source_id": "S1", "step": 1}]}
    h2_c = {"id": 2, "role": "tool", "belief": "Claim B " + ("y " * 150), "stance": "confirmed", "created_step": 2, "evidences_meta": [{"kind": "cached_source", "source_id": "S2", "step": 2}]}
    n3_c = {"id": 3, "role": "assistant", "belief": "Reconciliation analysis", "stance": "probable", "created_step": 3, "evidences_meta": []}
    for nc in (h1_c, h2_c, n3_c):
        b_109b.graph.add_belief(nc)
    b_109b.graph.add_relations([{"id": 7, "from_id": 2, "to_id": 1, "type": "contradicts", "note": "info " * 1_400, "created_step": 2}])
    b_109b._link_and_merge_step(3, [n3_c], [h1_c])
    assert any(7 in rid_s for _, rid_s in seen_linker_batches_109)

    # R6-P1-11: Repeated identical `prepare()` calls after `GraphError` advance cooldown & recover once backend is healthy!
    be_p111 = SimpleR6Backend()
    be_p111.fail_push = True
    mem_p111 = BCGMemory(base_settings, tmp_path / "r6_p111", "sp111", backend=be_p111, render_style="v1")
    msgs_4_111 = [
        {"role": "user", "content": "Q111"},
        *[
            m
            for i_111 in (1, 2, 3, 4, 5)
            for m in (
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"k{i_111}", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"k{i_111}", "content": "r"},
            )
        ],
    ]
    await mem_p111.prepare(msgs_4_111)  # call=1 -> fails, sets `retry_at = 4`
    assert mem_p111.last_event.get("fallback")
    be_p111.fail_push = False  # Server recovers!
    await mem_p111.prepare(msgs_4_111)  # call=2 (cooldown)
    await mem_p111.prepare(msgs_4_111)  # call=3 (cooldown)
    await mem_p111.prepare(msgs_4_111)  # call=4 -> exits cooldown & syncs!
    assert mem_p111.last_event.get("fallback") is None and mem_p111._ingested_steps == 4

    # `local_chat_counter` `o200k_base` CJK accuracy check (`gpt-6-luna` / `gpt-5.4` Responses):
    o200k_cnt = local_chat_counter({"model": "gpt-6-luna", "protocol": "responses"})
    assert callable(o200k_cnt)
    cjk_sample = [{"role": "developer", "content": "中国隋代三论宗高僧吉藏关于佛性与中道空观的核心义理分析。" * 400}]
    tok_o200k = o200k_cnt(cjk_sample, [])
    assert tok_o200k is not None and tok_o200k < estimate_text_tokens(cjk_sample[0]["content"])


def _round7_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BCGMemory:
    from bcg.construct.unified import graph_builder

    def offline(*args, **kwargs):
        if "extract" in kwargs["usage_label"]:
            return {"step_intent": "test", "assistant_beliefs": [], "evidence_beliefs": []}
        return {"equivalents": [], "relations": [], "resolved_conflicts": []}

    monkeypatch.setattr(graph_builder, "call_responses_json", offline)
    mgr = SessionManager(output_root=tmp_path / "graphs", options=GraphBuildSettings(engine="belief_v2"),
                         client=None, model="gpt-5.4", embedder=None)
    settings = BCGSettings(url="http://localhost", retrieval="compaction", compaction_route="prefix_graph",
                           compaction_turns="all", recent_turns=2, input_limit_tokens=10000)
    return BCGMemory(settings, tmp_path / "mem", "round7", backend=InProcessGraphBackend(mgr), render_style="v1")


def _round7_history():
    return [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "function": {"name": "web_search", "arguments": '{"q":"a"}'}}
        ]},
        {"role": "tool", "tool_call_id": "c", "content": "[1] **A**\nURL: https://a.org/"},
        {"role": "assistant", "content": "Second step"},
    ]


async def test_round7_followup_overflow_retry(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    history = [*_round7_history(), {"role": "user", "content": "also compare B"}]
    await memory._sync_graph_steps(history)
    _, window = await memory.prepare_window(history, [], [], WindowLimits(max_input=10000), None)
    assert await memory.retry_prefix_overflow(window, RuntimeError("context_length_exceeded"))
    assert memory._prefix_folded_upto_step == 1
    assert any(m.get("content") == "also compare B" for m in window.messages)


async def test_round7_fork_during_interrupted_replay(tmp_path, monkeypatch):
    from workflows.stateful_react_agent.bcg.client import GraphError

    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    await memory._sync_graph_steps(history)
    _, window = await memory.prepare_window(history, [], [], WindowLimits(max_input=10000), None)
    assert await memory.retry_prefix_overflow(window, RuntimeError("context_length_exceeded"))
    memory.backend.manager._sessions.clear()
    memory.verify_remote = True

    async def fail_reinit(*args):
        raise GraphError("lost init")

    monkeypatch.setattr(memory.backend, "push", fail_reinit)
    with pytest.raises(GraphError):
        await memory._sync_graph_steps(history)
    assert memory._prefix_folded_upto_step == 1
    # Check the persisted identity too, even though remote cursors were reset.
    restarted = _round7_memory(tmp_path, monkeypatch)
    assert restarted._prefix_folded_upto_step == 1
    history[2]["content"] = "Different result for the same call ID"
    restarted._validate_trajectory(history)
    assert restarted._prefix_folded_upto_step == 0
    assert restarted.raw_results["c"] == history[2]["content"]


def test_round7_causal_replay_after_future_merge(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    snippet = dict(id=0, step=1, kind="search_snippet", url="https://x.org/", tool_call_id="c1")
    primary = dict(id=1, step=2, kind="cached_source", url=snippet["url"], source_id="S2", tool_call_id="c2")
    old = {"belief": "old", "stance": "possible", "entities": ["A"]}
    node = dict(id=1, role="tool", belief="future", stance="confirmed", entities=["A", "B"],
                created_step=1, last_updated_step=2, source_id="S2", source_url=snippet["url"],
                belief_history=[dict(old, before_step=2)], merged_from=[3], evidence_ids=[0, 1],
                evidences_meta=[dict(primary, first_step=1)])
    memory.snapshot = {"engine": "belief_v2", "nodes": [node], "evidence": [snippet, primary],
                       "merges": [{"step": 2, "absorbed_id": 3, "canonical_id": 1}]}
    for k in (1, 2):
        memory._update_frozen_recovery_snapshot(k)
        seed = memory._frozen_recovery_snapshot
        builder = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="replay")
        builder.ingest_turn("system", "", turn_meta={"seed_frozen_snapshot": seed})
        builder.ingest_turn("user", "Q")
        for step in range(1, k + 1):
            cid = f"c{step}"
            call = {"call_id": cid, "name": "web_fetch", "arguments": {}}
            builder.ingest_turn("assistant", "", turn_meta={"step_num": step, "calls_list": [call]})
            builder.ingest_turn("tool", "", turn_meta={"step_num": step, "tool_results_list": [{"tool_call_id": cid, "content": "ok"}]})
            n = builder.graph.beliefs[1]
            if step == 1:
                assert n["entities"] == ["A"] and not n.get("source_id")
                assert n["last_updated_step"] == 1 and not n.get("belief_history") and not n["merged_from"]
                assert [e["kind"] for e in n["evidences_meta"]] == ["search_snippet"]
            else:
                assert n["entities"] == ["A", "B"] and n["source_id"] == "S2"
                assert builder.graph.allocate_id() == 4
        if k == 1:
            assert "S2" not in json.dumps(seed)
            assert builder.graph.allocate_relation_id() == 1
    assert node["merged_from"] == [3] and node["entities"] == ["A", "B"]


def test_round7_human_provenance():
    from workflows.stateful_react_agent.bcg.messages import (
        _TRUNCATION_REMINDER_PREFIX,
        _parse_history,
        split_truncation_continuation_tail,
    )

    followup = {"role": "user", "content": _TRUNCATION_REMINDER_PREFIX, "bcg_origin": "human"}
    msgs = [{"role": "user", "bcg_origin": "user", "content": "Q"}, {"role": "assistant", "content": "A"}, followup]
    assert not split_truncation_continuation_tail(msgs)[1]
    assert _parse_history(msgs)[2] == [(0, "Q"), (2, followup["content"])]


@pytest.mark.parametrize("invalid", [{"id": 1, "name": "f"}, {"id": "1", "name": ["f"]}, {"id": "1", "name": "f", "arguments": '{"x": NaN}'}])
def test_round7_invalid_tool_protocol(invalid):
    from workflows.stateful_react_agent._runtime import (
        has_strict_malformed_tool_protocol,
        sanitize_malformed_tool_protocol_in_place,
    )
    from workflows.stateful_react_agent.bcg.messages import UnsupportedHistory, _parse_history

    msgs = [{"role": "assistant", "tool_calls": [invalid], "content": "keep"},
            {"role": "tool", "tool_call_id": "1", "content": "output"}]
    assert has_strict_malformed_tool_protocol(msgs)
    with pytest.raises(UnsupportedHistory):
        _parse_history(msgs)
    sanitize_malformed_tool_protocol_in_place(msgs)
    assert msgs == [{"role": "assistant", "content": "keep"}]


def test_round7_o200k_offline(tmp_path, monkeypatch):
    import tiktoken

    from workflows.stateful_react_agent.bcg.window import _local_o200k_encoding

    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tiktoken, "get_encoding", lambda *_: pytest.fail("cold loader can initiate a download"))
    assert _local_o200k_encoding.__wrapped__() is None


@pytest.mark.parametrize("bpe", [True, False])
def test_round7_native_wire_ids(bpe):
    from workflows.stateful_react_agent.bcg.prefix_graph import _estimate_msgs_tokens
    from workflows.stateful_react_agent.bcg.window import WindowRequest, local_chat_counter

    cnt = local_chat_counter({"model": "gpt-5.4"}) if bpe else None
    msgs = [{"role": "assistant", "content": [{"type": "reasoning", "id": "r_1" * 1000, "summary": []}]},
            {"role": "tool", "tool_call_id": "t_2" * 1000, "content": "ok"}]
    window = WindowRequest((msgs, {}), limit=None, reserved=0, tools=[], tail=[],
                           counter=cnt, calibration_offset=42)
    assert window.effective_tokens == window.tokens + 42
    if bpe:
        assert window.count_method == "o200k_estimate"
    else:
        assert window.tokens == _estimate_msgs_tokens(msgs)
    assert window.tokens > 4000


@pytest.mark.parametrize("fail_attr", ["_graph_jsonl_path", "_graph_latest_path"])
def test_round7_disk_preflight_preserves_committed_files(tmp_path, monkeypatch, fail_attr):
    from bcg.construct._shared.session import StreamingTrajectorySession

    monkeypatch.setenv("BCG_SLIM_SNAPSHOTS", "1")
    sess = StreamingTrajectorySession(problem_id="guard", client=None, model="gpt-5.4",
                                      output_root=tmp_path, builder_cls=BeliefGraphBuilder)
    sess.push_many([{"role": "user", "content": "Q"}])
    originals = {p: p.read_bytes() for p in (
        sess._stream_log_path, sess._graph_jsonl_path, sess._graph_latest_path, sess._trajectory_path
    )}
    read_bytes = Path.read_bytes

    def fail_preflight(path):
        if path == getattr(sess, fail_attr):
            raise OSError("read failure before any write")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", fail_preflight)
    with pytest.raises(OSError, match="before any write"):
        sess.push_many([{"role": "user", "content": "Q2"}])
    assert not sess._in_batch_push
    for p, data in originals.items():
        assert p.exists() and read_bytes(p) == data


def _round7_tool_builder(monkeypatch, name, arguments, output, *, claims=(), failed=(), is_error=False):
    from bcg.construct.unified import graph_builder

    def offline(*args, **kwargs):
        if "extract" in kwargs["usage_label"]:
            return {"step_intent": "retrieve", "assistant_beliefs": [],
                    "evidence_beliefs": [{"call_index": 1, **sid} if isinstance(sid, dict) else
                                         {"call_index": 1, "belief": f"Result for {sid}", "cited_source_id": sid}
                                         for sid in claims]}
        return {"equivalents": [], "relations": [], "resolved_conflicts": []}

    monkeypatch.setattr(graph_builder, "call_responses_json", offline)
    b = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="test")
    b.failed_attempts.extend({"step": 0, "tool": name, "target": target, "outcome": "empty_result"} for target in failed)
    b.ingest_turn("user", "Q")
    call = {"call_id": "c", "name": name, "arguments": arguments}
    b.ingest_turn("assistant", "", turn_meta={"step_num": 1, "calls_list": [call]})
    result = {"tool_call_id": "c", "name": name, "content": output, "is_error": is_error}
    b.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [result]})
    return b


@pytest.mark.parametrize("reason", ["HTTP 403 Forbidden" + " x" * 800, "HTTP 503 Unavailable", "Error: failed"],
                         ids=["long-403", "503", "error"])
def test_round7_failed_header_is_not_evidence(monkeypatch, reason):
    bad = f"Source: https://a.org/\nSource ID: S1\nTitle: A\n{reason}"
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": "https://a.org/"}, bad, claims=["S1"])
    assert b.failed_attempts and not b.source_registry
    assert not b.step_summaries[1]["belief_ids"]


@pytest.mark.parametrize("first", ["[BLOCKED] unavailable for this task", "Source: https://a.org/\nSource ID: S1\nHTTP 403 Forbidden"])
def test_round7_mixed_fetch_verified_siblings(monkeypatch, first):
    urls = ["https://a.org/", "https://b.org/"]
    out = first + "\n\nSource: https://b.org/\nSource ID: S2\nTitle: B\nValid document"
    claims = ["S1", "S2"] if "S1" in first else ["S2"]
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out, claims=claims, failed=urls)
    assert set(b.source_registry) == {"S2"}
    assert not b.failed_attempts[0].get("succeeded_step") and b.failed_attempts[1]["succeeded_step"] == 1
    assert [f["target"] for f in b.failed_attempts if f["step"] == 1] == [urls[0]]
    assert [n["belief"] for n in b.graph.active() if n["role"] == "tool"] == ["Result for S2"]


def test_round7_failed_batch_cannot_clear_prior_failure(monkeypatch):
    urls = ["https://a.org/", "https://b.org/"]
    out = "\n\n".join(f"Source: {url}\nSource ID: S{i}\nBody" for i, url in enumerate(urls, 1))
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out, failed=urls, is_error=True)
    assert not any(f.get("succeeded_step") for f in b.failed_attempts)


def test_round7_search_sections_and_sibling_failure(monkeypatch):
    out = ("## Direct Answer\n**Title**\nA\n\n---\n\n## Knowledge Graph: A\nType: T\n\n---\n\n"
           "## Search Results\n[1] **A**\nresult\nURL: https://a.org/\n\nNo results found.")
    b = _round7_tool_builder(monkeypatch, "web_search", {"q": ["a", "b"]}, out, failed=["a"])
    assert b.failed_attempts[0].get("succeeded_step") == 1
    assert [f["target"] for f in b.failed_attempts if f["step"] == 1] == ["b"]


@pytest.mark.parametrize(("src", "dst"), [
    ("$5 million", "$5 billion"), ("€5", "€5 million"), ("$-5 million", "$5 million"),
    ("1e-3", "1e+3"), ("5 million dollars", "5 million euros"),
])
def test_round7_compound_units(src, dst):
    from bcg.construct.unified.graph_builder import is_lossless_proposition_cover

    assert not is_lossless_proposition_cover(src, [], dst)
    assert is_lossless_proposition_cover(src, [], src)


def test_round7_organizer_whitelist_requires_full_row():
    from bcg.construct.unified.task_organizer import build_tsg_organizer_direct_user_prompt

    opts = SimpleNamespace(task_state_organizer={"enabled": True, "context_limit_tokens": 4000, "total_context_tokens": 8192})
    b = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="test", options=opts)
    b.original_question = "Please check [B1] " + "question " * 6000
    b.graph.add_belief({"id": 1, "role": "tool", "created_step": 1, "belief": "First words " + "detail " * 6000})
    prompt, meta = build_tsg_organizer_direct_user_prompt(b, None, prev_fold=0, new_fold=1)
    assert "[B1]" in prompt and "First words" not in prompt
    assert not meta["allowed_belief_ids"]


def test_round7_write_lock_incomplete_inputs():
    from bcg.construct.unified.task_organizer import are_all_subtask_external_inputs_ready

    md = "<task_state>\n1. **A**\n- Needed inputs: {}\n- Pending outputs: Write\n</task_state>"
    assert not are_all_subtask_external_inputs_ready(md.format("None of the requested records are available"))
    assert are_all_subtask_external_inputs_ready(md.format("None (all available)"))


def test_round7_invalid_fold_not_recorded_as_hold(monkeypatch):
    from bcg.construct.unified import task_organizer

    opts = SimpleNamespace(task_state_enabled=True, task_state_organizer={"enabled": True, "wakeup_mode": "periodic"})
    b = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="test", options=opts)
    b.graph.add_belief({"id": 1, "role": "tool", "created_step": 1, "belief": "Real finding"})
    b._step_counter = 5
    monkeypatch.setattr(task_organizer, "call_responses_json", lambda *a, **kw: {"decision": "fold", "fold_upto_step": True})
    assert not task_organizer.run_organizer_if_due(b)
    assert b._last_judged_step == 0 and not b.graph.task_state_organized


async def test_round7_late_finish_does_not_rewind_projection_event(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    await memory._sync_graph_steps(history)
    limits = WindowLimits(max_input=10000, counter=lambda *_: 1000)
    _, earlier = await memory.prepare_window(history, [], [], limits, None)
    _, newer = await memory.prepare_window(history, [], [], limits, None)
    assert await memory.retry_prefix_overflow(newer, RuntimeError("context_length_exceeded"))
    await memory.finish_window(newer)
    await memory.finish_window(earlier)
    assert memory._cached_event["compacted_step_nums"] == [1]
    assert memory.last_event["compacted_step_nums"] == [1]


async def test_round7_sibling_overflow_uses_committed_fold(tmp_path, monkeypatch):
    from workflows.stateful_react_agent.bcg.messages import _TRUNCATION_REMINDER_PREFIX

    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    await memory._sync_graph_steps(history)
    windows = []
    for content in ("first draft", "second draft"):
        msgs = [*history, {"role": "assistant", "content": content},
                {"role": "user", "content": _TRUNCATION_REMINDER_PREFIX, "bcg_origin": "runtime_nudge"}]
        _, w = await memory.prepare_window(msgs, [], [], WindowLimits(max_input=10000), None)
        windows.append(w)
    for window in windows:
        assert await memory.retry_prefix_overflow(window, RuntimeError("context_length_exceeded"))
        assert window.details["compacted_step_nums"] == [1]
    assert windows[1].messages[-2]["content"] == "second draft"
    assert "first draft" not in str(windows[1].messages)
    assert not await memory.retry_prefix_overflow(windows[1], RuntimeError("context_length_exceeded"))


async def test_round7_replay_retains_only_committed_organizer(tmp_path, monkeypatch):
    from bcg.construct.unified.task_organizer import _resolve_causal_prev_org

    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    await memory._sync_graph_steps(history)
    _, w = await memory.prepare_window(history, [], [], WindowLimits(max_input=10000), None)
    assert await memory.retry_prefix_overflow(w, RuntimeError("context_length_exceeded"))
    memory._committed_ts_org = {
        "fold_upto_step": 1, "task_state_markdown": "<task_state>\nPrior accepted work\n</task_state>",
        "pruned_belief_ids": [4], "superseded_map": {"4": 2}, "user_turns_count": 1,
    }
    memory.snapshot["task_state"] = {"organized": {"fold_upto_step": 2, "task_state_markdown": "uncommitted"}}
    memory._update_frozen_recovery_snapshot(1)
    memory.backend.manager._sessions.clear()
    memory.verify_remote = True
    await memory._sync_graph_steps(history)
    sess = memory.backend.manager.get_session(memory.problem_id, create=False)
    b = sess._builder
    prev = _resolve_causal_prev_org(b, b.graph.task_state_organized, 1)
    assert prev == {**memory._committed_ts_org, "memory_action": {
        "decision": "hold", "prev_fold_upto_step": 1, "fold_upto_step": 1, "compacted_step_ids": [1],
    }}
    assert 2 not in b.graph.task_state_organized_history


async def test_round7_explicit_tool_success_after_observer_error(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    await BCGObserver(memory).on_tool_result(SimpleNamespace(messages=history), SimpleNamespace(
        tool_call_id="c", name="web_search", is_error=True, result=history[2]["content"]))
    await memory._sync_graph_steps(history)
    old_pid = memory.problem_id
    assert memory.raw_tool_errors["c"]
    history[2]["is_error"] = False
    await memory._sync_graph_steps(history)
    assert memory.problem_id != old_pid
    assert not memory.raw_tool_errors["c"]


def test_round7_protocol_cleanup_preserves_user_indices():
    from workflows.stateful_react_agent._runtime import (
        has_strict_malformed_tool_protocol,
        sanitize_malformed_tool_protocol_in_place,
    )

    human = {0, 2}
    history = [
        {"role": "user", "content": "Q"},
        {"role": "tool", "tool_call_id": "orphan", "content": "stray"},
        {"role": "user", "content": "follow-up", "tool_calls": 42},
    ]
    assert has_strict_malformed_tool_protocol(history)
    sanitize_malformed_tool_protocol_in_place(history, human_indices=human)
    assert human == {0, 1}
    assert history[1]["content"] == "follow-up"
    assert not has_strict_malformed_tool_protocol(history)


def test_round7_protocol_rejects_bool_int_disagreement():
    from workflows.stateful_react_agent._runtime import has_strict_malformed_tool_protocol
    from workflows.stateful_react_agent.bcg.messages import UnsupportedHistory, _parse_history

    history = [
        {"role": "assistant", "content": [{"type": "function_call", "name": "f", "call_id": "c", "arguments": '{"x":1}'}],
         "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": '{"x":true}'}}]},
        {"role": "tool", "tool_call_id": "c", "content": "ok"},
    ]
    assert has_strict_malformed_tool_protocol(history)
    with pytest.raises(UnsupportedHistory):
        _parse_history(history)


@pytest.mark.parametrize("block_type", ["function_call", "tool_use"])
def test_round7_native_only_intervening_call(block_type):
    from workflows.stateful_react_agent.bcg.runtime import stitch_orphaned_truncation_chunks
    from workflows.stateful_react_agent.bcg.window import _trim_wire_continuation_drafts

    call = {"type": block_type, "call_id": "c", "name": "read_source", "arguments": "{}"}
    interaction = {"role": "assistant", "content": [{"type": "text", "text": "verify " * 1000}, call]}
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "## Data\n", "finish_reason": "length"},
            interaction, {"role": "tool", "tool_call_id": "c", "content": "ok"},
            {"role": "assistant", "content": "Results"}]
    assert stitch_orphaned_truncation_chunks(msgs, "Results") == "## Data\nResults"
    assert _trim_wire_continuation_drafts([interaction], excess_tokens=1000, aggressive=True)[1] == 0


def test_round7_section_numbers_are_not_title_rewrites():
    from workflows.stateful_react_agent.bcg.runtime import stitch_orphaned_truncation_chunks

    head = "# Part 1\nInitial data\n"
    tail = "# Part 10\nLast data"
    msgs = [{"role": "assistant", "content": head, "finish_reason": "length"},
            *_round7_history()[1:3], {"role": "assistant", "content": tail}]
    assert stitch_orphaned_truncation_chunks(msgs, tail) == head + tail


async def test_round7_native_tool_result_block_boundaries(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    history[2]["content"] = [{"type": "text", "text": "[1] **A**"}, {"type": "text", "text": "URL: https://a.org/"}]
    await memory._sync_graph_steps(history)
    assert memory.raw_results["c"] == "[1] **A**\nURL: https://a.org/"


@pytest.mark.parametrize(("tool_name", "arg", "target", "out"), [
    ("web_search", "q", "a", "## Direct Answer\n**A**\nresult"),
    ("web_fetch", "url", "https://a.org/", "Source: https://a.org/\nSource ID: S1\nresult"),
])
def test_round7_singleton_batch_matches_scalar(monkeypatch, tool_name, arg, target, out):
    b = _round7_tool_builder(monkeypatch, tool_name, {arg: [target]}, out, failed=[target])
    assert b.failed_attempts[0].get("succeeded_step") == 1


def test_round7_observer_mixed_origin_preserves_question(tmp_path, monkeypatch):
    from workflows.stateful_react_agent.bcg.messages import _parse_history

    obs = BCGObserver(_round7_memory(tmp_path, monkeypatch))
    history = _round7_history()
    obs._sync_origins(history, {})
    history.append({"role": "user", "content": "second", "bcg_origin": "human"})
    obs._sync_origins(history, {})
    history.append({"role": "user", "content": "third"})
    obs._sync_origins(history, {"_bcg_human_steers": ["third"]})
    assert [q for _, q in _parse_history(history)[2]] == ["Q", "second", "third"]


def test_round7_bad_step_number_is_transactional(monkeypatch):
    b = _round7_tool_builder(monkeypatch, "web_search", {"q": "a"}, "## Direct Answer\n**A**\nresult")
    call = {"call_id": "c2", "name": "web_search", "arguments": {"q": "b"}}
    b.ingest_turn("assistant", "", turn_meta={"step_num": 2, "calls_list": [call]})
    prior_turn = b._turn_counter
    result = {"tool_call_id": "c2", "name": "web_search", "content": "No results found."}
    with pytest.raises(ValueError):
        b.ingest_turn("tool", "", turn_meta={"step_num": 3, "tool_results_list": [result]})
    assert b._turn_counter == prior_turn
    b.ingest_turn("tool", "", turn_meta={"step_num": 2, "tool_results_list": [result]})
    assert b._step_counter == 2


async def test_round7_tagged_nudge_request_identity(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    await memory._sync_graph_steps(history)
    memory._human_user_indices = {0}
    history.append({"role": "user", "content": "loop control"})
    _, w = await memory.prepare_window(history, [], [], WindowLimits(max_input=10000, counter=lambda *_: 1234), None)
    assert w._bcg_full_key == memory._cached_key
    await memory.finish_window(w)
    assert memory.last_event["compaction_window"]["estimated_input_tokens"] == 1234


@pytest.mark.parametrize("name", ["read_source", "find_in_source"])
def test_round7_failed_cached_read_header(monkeypatch, name):
    out = "Source: https://a.org/\nSource ID: S1\nTitle: D\nError: unavailable"
    b = _round7_tool_builder(monkeypatch, name, {"source_id": "S1"}, out, claims=["S1"])
    assert b.failed_attempts and not b.step_summaries[1]["belief_ids"]


@pytest.mark.parametrize("block", [{"type": "reasoning", "summary": 42}, {"type": []}])
async def test_round7_malformed_native_container_falls_back(tmp_path, monkeypatch, block):
    memory = _round7_memory(tmp_path, monkeypatch)
    messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": [block]}]
    wire, w = await memory.prepare_window(messages, [], None, WindowLimits(max_input=10000), None)
    assert w.details["unsupported_history"]
    assert wire[-1] == messages[-1]


async def test_round7_lost_init_ack_empty_remote_users(tmp_path, monkeypatch):
    from workflows.stateful_react_agent.bcg.client import GraphError

    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    push = memory.backend.push

    async def lose_init(pid, turns):
        await push(pid, turns[:1])  # Only the preamble exists remotely.
        raise GraphError("lost init")

    monkeypatch.setattr(memory.backend, "push", lose_init)
    with pytest.raises(GraphError):
        await memory._sync_graph_steps(history)
    old_pid = memory.problem_id
    monkeypatch.setattr(memory.backend, "push", push)
    await memory._sync_graph_steps(history)
    assert memory.problem_id != old_pid
    assert memory._ingested_steps == 1 and memory.snapshot["user_turns_count"] == 1


@pytest.mark.parametrize("field,value", [
    ("role", []), ("role", {"name": "user"}), ("bcg_origin", []), ("bcg_origin", {"user": True}),
    ("finish_reason", ["length"]), ("finish_reason", {"type": "length"}),
])
async def test_round8_malformed_message_metadata(tmp_path, monkeypatch, field, value):
    from workflows.stateful_react_agent._runtime import _is_replaceable_trailing_nudge
    from workflows.stateful_react_agent.bcg.messages import (
        _TRUNCATION_REMINDER_PREFIX,
        UnsupportedHistory,
        _parse_history,
        is_truncation_continuation_nudge,
    )

    memory = _round7_memory(tmp_path, monkeypatch)
    observer = BCGObserver(memory)
    bad = {"role": "user", "content": "Q", field: value}
    with pytest.raises(UnsupportedHistory):
        _parse_history([bad])
    observer._sync_origins([bad], {})
    observer._sync_origins([bad, dict(bad)], {})
    _, w = await memory.prepare_window([bad], [], None, WindowLimits(max_input=10000), None)
    assert w.details["unsupported_history"]
    if field == "bcg_origin":
        reminder = {**bad, "content": _TRUNCATION_REMINDER_PREFIX}
        assert not is_truncation_continuation_nudge(reminder)
        assert not _is_replaceable_trailing_nudge(reminder)


async def test_round8_observer_invalid_finish_and_tool_id(tmp_path, monkeypatch):
    from workflows.stateful_react_agent.bcg.runtime import stitch_orphaned_truncation_chunks

    memory = _round7_memory(tmp_path, monkeypatch)
    obs = BCGObserver(memory)
    messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "abc", "finish_reason": "length"},
                {"role": "user", "content": "next", "bcg_origin": []}, {"role": "assistant", "content": "end"}]
    assert stitch_orphaned_truncation_chunks(messages, "end") == "end"
    ctx = SimpleNamespace(messages=messages, metadata={}, tool_calls=[], blocked_tool_calls=[], ai_text="end", finish_reason=[])
    await obs.on_llm_response(ctx)
    await obs.on_tool_result(ctx, SimpleNamespace(tool_call_id=["bad"], result="ignored"))
    assert not memory.raw_results


def _round8_draft(history, text):
    from workflows.stateful_react_agent.bcg.messages import _TRUNCATION_REMINDER_PREFIX

    return [*history, {"role": "assistant", "content": text},
            {"role": "user", "content": _TRUNCATION_REMINDER_PREFIX, "bcg_origin": "runtime_nudge"}]


async def test_round8_reconnect_sibling_retry(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    base = _round7_history()
    await memory._sync_graph_steps(base)
    limits = WindowLimits(max_input=10000)
    windows = [(await memory.prepare_window(_round8_draft(base, draft), [], [], limits, None))[1]
               for draft in ("draft A", "draft B", "stale step", "stale epoch")]
    epoch, pid = memory._session_epoch, memory.problem_id
    memory.backend.manager._sessions.clear()
    memory.verify_remote = True
    memory._ingested_steps = 0
    error = RuntimeError("context_length_exceeded")
    assert await memory.retry_prefix_overflow(windows[0], error)
    assert memory._session_epoch == epoch and memory.problem_id != pid
    assert await memory.retry_prefix_overflow(windows[1], error)
    assert windows[1]._bcg_problem_id == memory.problem_id == windows[1].details["problem_id"]
    assert windows[1].details["compacted_step_nums"] == [1]
    assert windows[1].messages[-2]["content"] == "draft B" and "draft A" not in str(windows[1].messages)
    # A stale bound request must not reset the live session even when the initial question is identical.
    windows[2]._bcg_base_messages[2]["content"] = "different tool result"
    assert not await memory.retry_prefix_overflow(windows[2], error)
    assert memory._session_epoch == epoch and memory._prefix_folded_upto_step == 1
    memory._reset()
    assert not await memory.retry_prefix_overflow(windows[3], error)


@pytest.mark.parametrize("more_steps", [False, True])
@pytest.mark.parametrize("first_prepared", ["A", "B"])
async def test_round8_concurrent_outer_window_catchup(tmp_path, monkeypatch, more_steps, first_prepared):
    from workflows.stateful_react_agent.bcg.window import WindowRequest

    memory = _round7_memory(tmp_path, monkeypatch)
    base = _round7_history()
    if more_steps:
        base.append({"role": "assistant", "content": "Third step"})
    await memory._sync_graph_steps(base)
    entered = {name: asyncio.Event() for name in ("A", "B")}
    resume = {name: asyncio.Event() for name in ("A", "B")}
    original = asyncio.to_thread

    async def gate(func, *args, **kwargs):
        if func is WindowRequest:
            name = kwargs["tail"][0]["content"][-1]
            if not entered[name].is_set():
                entered[name].set()
                await resume[name].wait()
        return await original(func, *args, **kwargs)

    def count(msgs, tools):
        # Full request exceeds even the hard limit. The first committed fold is sufficient.
        return 10600 if any(m.get("role") == "tool" for m in msgs) else 9000

    monkeypatch.setattr(asyncio, "to_thread", gate)
    limits = WindowLimits(max_input=10000, counter=count)

    async def prepare(name):
        return await memory.prepare_window(_round8_draft(base, f"draft {name}"),
                                           [{"role": "user", "content": f"tail {name}"}], [], limits, None)

    tasks = {}
    for name in (first_prepared, "A" if first_prepared == "B" else "B"):
        tasks[name] = asyncio.create_task(prepare(name))
        await asyncio.wait_for(entered[name].wait(), 5)
    try:
        resume["A"].set()
        first, w1 = await tasks["A"]
        assert w1.details["compacted_step_nums"] == [1]
    finally:
        resume["B"].set()
    second, w2 = await tasks["B"]
    assert w2.details["compacted_step_nums"] == [1] and memory._prefix_folded_upto_step == 1
    assert w2.effective_tokens == 9000 and not w2.wire_tool_trims
    assert second[:-3] == first[:-3] and second[-3]["content"] == "draft B" and second[-1]["content"] == "tail B"
    assert w2.details["retained_indices"][-2:] == [len(base), len(base) + 1]
    latest = w1 if first_prepared == "B" else w2
    await memory.finish_window(w2)
    await memory.finish_window(w1)
    assert memory._cached_event["_bcg_event_seq"] == latest.base_event["_bcg_event_seq"]
    assert memory._cached_key == latest._bcg_full_key


@pytest.mark.parametrize("failed", [
    "Source: https://a.org/\nSource ID: S1\nHTTP 403 Forbidden",
    "[BLOCKED] access denied",
    "URL: https://a.org/\nHTTP 403 Forbidden",
    "Fetch unavailable (HTTP 403).",
    "Error: fetch failed",
])
@pytest.mark.parametrize("count", [2, 3])
def test_round8_fetch_original_ranks(monkeypatch, failed, count):
    from bcg.construct.unified.graph_builder import resolve_provenance_deterministic

    urls = ["https://a.org/", "https://b.org/", "https://c.org/"][:count]
    parts = [failed, "Source: https://b.org/\nSource ID: S2\nBeta content",
             "Source: https://c.org/\nSource ID: S3\nGamma content"]
    out = "\n\n".join(parts[:count])
    call = {"name": "web_fetch", "arguments": {"url": urls}}
    claims = [{"source_rank": 1, "belief": "Beta content despite rejected rank"},
              {"source_rank": 2, "belief": "Second result"}, {"source_rank": 4, "belief": "Bad index"},
              {"belief": "Unattributed assertion"}, {"belief": "Explicit source", "cited_source_id": "S2"}]
    b = _round7_tool_builder(monkeypatch, "web_fetch", call["arguments"], out, claims=claims, failed=urls)
    assert {n["belief"]: n["source_id"] for n in b.graph.active() if n["role"] == "tool"} == {
        "Second result": "S2", "Explicit source": "S2"}
    assert not b.failed_attempts[0].get("succeeded_step") and b.failed_attempts[1]["succeeded_step"] == 1
    for rank, expected in enumerate([None, "S2", "S3"][:count], start=1):
        p = resolve_provenance_deterministic(call, out, rank, None, b.source_registry, belief_text="Beta content")
        assert p["source_id"] == expected


@pytest.mark.parametrize("err", ["Error: failed\n", "HTTP 503 Unavailable\n", "[BLOCKED] denied\n"])
def test_round8_fetch_later_header_preamble(monkeypatch, err):
    urls = ["https://a.org/", "https://b.org/", "https://c.org/"]
    out = ("Source: https://a.org/\nSource ID: S1\nFirst body\n\n" + err +
           "Source: https://b.org/\nSource ID: S2\nSecond body\n\n"
           "Source: https://c.org/\nSource ID: S3\nThird body")
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out, failed=urls,
                            claims=["S1", "S2", {"belief": "Bad", "source_rank": 2},
                                    {"belief": "Last", "source_rank": 3}])
    assert set(b.source_registry) == {"S1", "S3"}
    assert [(n["belief"], n["source_id"]) for n in b.graph.active() if n["role"] == "tool"] == [
        ("Result for S1", "S1"), ("Last", "S3")]
    assert [f["target"] for f in b.failed_attempts if f["step"] == 1] == [urls[1]]


@pytest.mark.parametrize("content", [
    123, {"type": "text", "text": "bad container"},
    [{"type": "text", "text": "ok"}, {"type": []}],
    [{"type": "reasoning", "summary": 42}, {"type": "text", "text": "ok"}],
    [{"type": "reasoning", "summary": [42]}, {"type": "text", "text": "ok"}],
    [{"type": "text", "text": "ok"}, {"type": "text", "text": 42}],
])
def test_round8_protocol_cleanup_bad_content(content):
    from workflows.stateful_react_agent._runtime import (
        has_strict_malformed_tool_protocol,
        sanitize_malformed_tool_protocol_in_place,
    )
    from workflows.stateful_react_agent.bcg.messages import _parse_history

    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "tool_calls": 42, "content": content},
            {"role": "user", "content": "next"}]
    human = {0, 2}
    assert has_strict_malformed_tool_protocol(msgs)
    sanitize_malformed_tool_protocol_in_place(msgs, human_indices=human)
    assert not has_strict_malformed_tool_protocol(msgs)
    _, active, users, _, _ = _parse_history(msgs)
    assert active is None and human == {i for i, _ in users} and [q for _, q in users] == ["Q", "next"]
    if isinstance(content, list):
        assert msgs[1]["content"] == [{"type": "text", "text": "ok"}]
    else:
        assert len(msgs) == 2 or isinstance(msgs[1]["content"], str)


def test_round8_protocol_cleanup_matched_calls_and_other_turns():
    from workflows.stateful_react_agent._runtime import (
        has_strict_malformed_tool_protocol,
        sanitize_malformed_tool_protocol_in_place,
    )
    from workflows.stateful_react_agent.bcg.messages import _parse_history

    history = _round7_history()
    reasoning = {"type": "reasoning", "summary": [], "encrypted_content": "ciphertext"}
    history[1]["content"] = [reasoning, {"type": []}]
    history[2]["content"] = [{"type": "text", "text": "proof"}, {"type": "text", "text": []}]
    history += [{"role": [], "content": "invalid"}, {"role": "user", "content": "next", "bcg_origin": []},
                {"role": "assistant", "content": 123, "tool_calls": 42}]
    sanitize_malformed_tool_protocol_in_place(history)
    steps, active, users, _, _ = _parse_history(history)
    assert not has_strict_malformed_tool_protocol(history) and not active
    assert steps[0].assistant["content"] == [reasoning]
    assert steps[0].results[0]["content"] == [{"type": "text", "text": "proof"}]
    assert users[-1][1] == "next"


def test_round8_seed_restores_readiness_without_suppressing_periodic_judge(monkeypatch):
    from bcg.construct.unified import graph_builder, task_organizer

    opts = SimpleNamespace(task_state_enabled=True, task_state_organizer={"enabled": True, "wakeup_mode": "periodic"})
    b = BeliefGraphBuilder(client=None, model="gpt-5.4", item_id="seed", options=opts)
    org = {"fold_upto_step": 2, "user_turns_count": 1, "inputs_all_ready": True,
           "task_state_markdown": "<task_state>\n1. **A**\n- Needed inputs: None\n- Pending outputs: Write\n</task_state>",
           "memory_action": {"decision": "advance_fold", "fold_upto_step": 2}}
    seed = {"engine": "belief_v2", "folded_upto_step": 2, "committed_org": org,
            "nodes": [{"id": 1, "role": "assistant", "created_step": 1, "belief": "A finding"}]}
    b.ingest_turn("system", "", turn_meta={"seed_frozen_snapshot": seed})
    b.ingest_turn("user", "Q")

    def offline(*args, **kwargs):
        if "extract" in kwargs["usage_label"]:
            return {"step_intent": "read", "assistant_beliefs": [], "evidence_beliefs": []}
        return {"equivalents": [], "relations": [], "resolved_conflicts": []}

    monkeypatch.setattr(graph_builder, "call_responses_json", offline)
    for step in range(1, 6):
        call = {"call_id": f"c{step}", "name": "web_search", "arguments": {"q": "a"}}
        result = {"tool_call_id": call["call_id"], "content": "No results found."}
        b.ingest_turn("assistant", "", turn_meta={"step_num": step, "calls_list": [call]})
        b.ingest_turn("tool", "", turn_meta={"step_num": step, "tool_results_list": [result]})
        if step < 2:
            assert not b.graph.task_state_organized
    current = b.graph.task_state_organized
    assert current and current["memory_action"]["decision"] == "hold"
    assert current["memory_action"]["fold_upto_step"] == 2
    assert org["memory_action"]["decision"] == "advance_fold"
    assert b.graph.task_state_organized_history[2] is not current
    assert task_organizer._compute_fold_bounds(b, current, 10000)[0] == 2
    assert current["inputs_all_ready"] is True
    assert task_organizer.should_wake_organizer(b) == (True, "initial_periodic")
    monkeypatch.setattr(task_organizer, "call_responses_json", lambda *a, **kw: {"decision": "hold"})
    assert task_organizer.run_organizer_if_due(b)
    assert b.graph.task_state_organized["last_judge"]["step"] == 5
    b.ingest_turn("user", "new requirement")
    assert task_organizer.should_wake_organizer(b) == (False, "cooldown")


async def test_round8_retry_invalidates_older_continuation_base(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    base = _round7_history()
    await memory._sync_graph_steps(base)
    limits = WindowLimits(max_input=10000)
    _, a = await memory.prepare_window(_round8_draft(base, "A"), [], [], limits, None)
    other_base = [*base, {"role": "developer", "content": "request metadata"}]
    _, b = await memory.prepare_window(_round8_draft(other_base, "B"), [], [], limits, None)
    assert b.details["compacted_step_nums"] == []
    assert await memory.retry_prefix_overflow(a, RuntimeError("context_length_exceeded"))
    wire, c = await memory.prepare_window(_round8_draft(other_base, "C"), [], [], limits, None)
    assert memory._prefix_folded_upto_step == 1 and c.details["compacted_step_nums"] == [1]
    assert wire[-2]["content"] == "C" and not any(m.get("role") == "tool" for m in wire)


@pytest.mark.parametrize("block", [
    {"type": "reasoning", "summary": 42},
    {"type": "reasoning", "summary": [{"type": [], "text": "bad"}]},
    {"type": "function_call", "call_id": "c", "name": "different", "arguments": "{}"},
])
async def test_round8_serialized_blocks_protocol(tmp_path, monkeypatch, block):
    from workflows.stateful_react_agent._runtime import (
        has_strict_malformed_tool_protocol,
        sanitize_malformed_tool_protocol_in_place,
    )
    from workflows.stateful_react_agent.bcg.messages import UnsupportedHistory, _parse_history

    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    history[1]["thinking_blocks"] = [block]
    with pytest.raises(UnsupportedHistory):
        _parse_history(history)
    _, w = await memory.prepare_window(history, [], None, WindowLimits(max_input=10000), None)
    assert w.details["unsupported_history"]
    assert has_strict_malformed_tool_protocol(history)
    sanitize_malformed_tool_protocol_in_place(history)
    assert not has_strict_malformed_tool_protocol(history)
    assert block not in [blk for msg in history for blk in msg.get("thinking_blocks", [])]
    assert _parse_history(history)[1] is None


@pytest.mark.parametrize("error", ["Error: unavailable\nextra line\n", "HTTP 503 Unavailable\nretry failed\n"])
def test_round8_fetch_multiline_preamble(monkeypatch, error):
    urls = ["https://a.org/", "https://b.org/"]
    out = (error + "Source: https://a.org/\nSource ID: S1\nRejected\n\n"
           "Source: https://b.org/\nSource ID: S2\nSecond body")
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out, failed=urls,
                            claims=["S1", {"belief": "Last", "source_rank": 2}])
    assert set(b.source_registry) == {"S2"}
    assert [(n["belief"], n["source_id"]) for n in b.graph.active() if n["role"] == "tool"] == [("Last", "S2")]


def test_round8_fetch_ambiguous_source_title(monkeypatch):
    urls = ["https://a.org/", "https://b.org/"]
    out = ("Source: https://a.org/\nSource ID: S1\nTitle: Document Alpha\nHTTP 403 Forbidden\n\n"
           "Source: https://b.org/\nSource ID: S2\nTitle: Document Beta\nValid body")
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out,
                            claims=[{"belief": "Document Alpha"}, {"belief": "Document Beta"}])
    assert [(n["belief"], n["source_id"]) for n in b.graph.active() if n["role"] == "tool"] == [
        ("Document Beta", "S2")]


def test_round8_fetch_error_body_with_blank_line_counts_once(monkeypatch):
    urls = ["https://a.org/", "https://b.org/"]
    out = ("Source: https://a.org/\nSource ID: S1\nTitle: Doc\n\nHTTP 403 Forbidden\n\n"
           "Source: https://b.org/\nSource ID: S2\nTitle: Other\nValid document")
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out, failed=urls,
                            claims=[{"belief": "Second item", "source_rank": 2}])
    assert [(n["belief"], n["source_id"]) for n in b.graph.active() if n["role"] == "tool"] == [
        ("Second item", "S2")]
    assert not b.failed_attempts[0].get("succeeded_step") and b.failed_attempts[1]["succeeded_step"] == 1


@pytest.mark.parametrize("tool", ["read_source", "find_in_source"])
def test_round8_nonbatch_error_with_echoed_header(monkeypatch, tool):
    out = "Error: unavailable\n\nSource: https://a.org/\nSource ID: S1\nUnavailable"
    b = _round7_tool_builder(monkeypatch, tool, {"source_id": "S1"}, out, claims=["S1"])
    assert b.failed_attempts and not b.source_registry and not b.step_summaries[1]["belief_ids"]


async def test_round8_cache_identity_after_verified_reconnect(tmp_path, monkeypatch):
    memory = _round7_memory(tmp_path, monkeypatch)
    history = _round7_history()
    await memory._sync_graph_steps(history)
    draft = _round8_draft(history, "text")
    limits = WindowLimits(max_input=10000)
    _, original = await memory.prepare_window(draft, [], [], limits, None)
    memory.backend.manager._sessions.clear()
    memory.verify_remote = True
    await memory._sync_graph_steps(history)
    assert original._bcg_problem_id != memory.problem_id
    _, fresh = await memory.prepare_window(draft, [], [], limits, None)
    assert fresh._bcg_problem_id == fresh.details["problem_id"] == memory.problem_id
    await memory.finish_window(fresh)
    assert memory.last_event["problem_id"] == memory.problem_id


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("origin", [{}, {"bcg_origin": None}])
def test_round9_steer_origin_contract(tmp_path, monkeypatch, explicit, origin):
    from workflows.stateful_react_agent.bcg.messages import _parse_history

    memory = _round7_memory(tmp_path, monkeypatch)
    observer = BCGObserver(memory)
    history = _round7_history()
    if explicit:
        history[0]["bcg_origin"] = "user"
    observer._sync_origins(history, {})
    steer = {"role": "user", "content": "human steer line", **origin}
    before = dict(steer)
    history.extend([{"role": "user", "content": "observer format nudge"}, steer])
    meta = {"_bcg_human_steers": [steer["content"]]}
    observer._sync_origins(history, meta)
    observer._sync_origins(history, meta)
    assert steer == ({**before, "bcg_origin": "human"} if explicit else before)
    assert history[-2]["bcg_origin"] == "runtime_nudge"
    assert meta["_bcg_human_steers"] == []
    assert memory._human_user_indices == {0, len(history) - 1}
    assert [q for _, q in _parse_history(history)[2]] == ["Q", "human steer line"]


_ROUND9_URL = "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status"
_ROUND9_FACT = "503 Service Unavailable indicates the server is not ready to handle the request."


def _round9_article(paragraph):
    return (f"Source: {_ROUND9_URL}\nSource ID: S1\nTitle: HTTP response status codes\n\n"
            "200 OK indicates that the request has succeeded.\n\n"
            f"{paragraph}\n\n{_ROUND9_FACT}")


@pytest.mark.parametrize("paragraph", [
    "404 Not Found indicates that the server cannot find the requested resource.",
    "HTTP 503 can indicate temporary overload.",
    "Error: the diagnostic message is shown to the caller when a request fails.",
])
@pytest.mark.parametrize("shape", ["scalar", "singleton", "batch"])
def test_round9_status_paragraph_preserves_article(monkeypatch, paragraph, shape):
    from bcg.construct.unified.graph_builder import (
        _source_output_items,
        resolve_provenance_deterministic,
    )

    article = _round9_article(paragraph)
    parsed = _source_output_items("web_fetch", article)
    assert len(parsed) == 1 and parsed[0][0].group("sid") == "S1"
    assert parsed[0][1].endswith(paragraph + "\n\n" + _ROUND9_FACT)
    urls = [_ROUND9_URL]
    out = article
    claims = [{"belief": _ROUND9_FACT, "source_rank": 1}]
    expected = {_ROUND9_FACT: "S1"}
    if shape == "batch":
        urls.append("https://b.org/")
        out += "\n\nSource: https://b.org/\nSource ID: S2\nOther document\n\nError: example\n\nEnd of the second article."
        claims.append({"belief": "End of the second article.", "source_rank": 2})
        expected["End of the second article."] = "S2"
    args = {"url": urls[0] if shape == "scalar" else urls}
    b = _round7_tool_builder(monkeypatch, "web_fetch", args, out, claims=claims, failed=urls)
    assert {n["belief"]: n["source_id"] for n in b.graph.active() if n["role"] == "tool"} == expected
    assert set(b.source_registry) == set(expected.values())
    assert all(f.get("succeeded_step") == 1 for f in b.failed_attempts)
    prov = resolve_provenance_deterministic({"name": "web_fetch", "arguments": args}, out, None, None,
                                            b.source_registry, belief_text=_ROUND9_FACT)
    assert prov["source_id"] == "S1" and not prov.get("rejected_source")


@pytest.mark.parametrize("diagnostic", [
    "[BLOCKED] This source is unavailable for this task. Use another source.",
    "Fetch unavailable (HTTP 503).",
    "Fetch budget exhausted. Use the evidence already collected.",
    "Error: fetch failed",
    "URL: https://b.org/\nHTTP 404 Not Found",
])
def test_round9_article_next_to_real_failure(monkeypatch, diagnostic):
    urls = [_ROUND9_URL, "https://b.org/", "https://c.org/"]
    article = _round9_article("Error: this paragraph describes how clients handle an unavailable service.")
    out = "\n\n".join([article, diagnostic, "Source: https://c.org/\nSource ID: S3\nLast document"])
    claims = [{"belief": _ROUND9_FACT, "source_rank": 1}, {"belief": "Wrong source", "source_rank": 2},
              {"belief": "Last document", "source_rank": 3}]
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out, claims=claims, failed=urls)
    assert [(n["belief"], n["source_id"]) for n in b.graph.active() if n["role"] == "tool"] == [
        (_ROUND9_FACT, "S1"), ("Last document", "S3")]
    assert [f.get("succeeded_step") for f in b.failed_attempts[:3]] == [1, None, 1]
    assert all(f["target"] == urls[1] for f in b.failed_attempts[3:])


@pytest.mark.parametrize("paragraph", ["Error: example", "[BLOCKED] example", "Fetch unavailable (HTTP 503).",
                                       "URL: https://example.org/\nHTTP 403 Forbidden"])
@pytest.mark.parametrize("batch", [False, True])
def test_round9_known_count_preserves_diagnostic_examples(monkeypatch, paragraph, batch):
    from bcg.construct.unified.graph_builder import _source_output_items

    # Even a verbatim diagnostic at the end of a page cannot add a result when all slots have headers.
    out = _round9_article("Overview") + "\n\n" + paragraph
    urls = [_ROUND9_URL]
    if batch:
        urls.append("https://b.org/")
        out += "\n\nSource: https://b.org/\nSource ID: S2\nSecond document"
    items = _source_output_items("web_fetch", out, expected_count=len(urls))
    assert len(items) == len(urls) and items[0][1].rstrip().endswith(paragraph)
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls if batch else urls[0]}, out,
                            claims=[{"source_rank": 1, "belief": "The document includes an example."}])
    assert [n["source_id"] for n in b.graph.active() if n["role"] == "tool"] == ["S1"]
    assert not b.failed_attempts


@pytest.mark.parametrize("example", [
    "Fetch unavailable (HTTP 503).",
    "[BLOCKED] This source is unavailable for this task. Use another source.",
    "Source: https://quoted.org/\nSource ID: S99\nTitle: Example header\nQuoted content",
])
@pytest.mark.parametrize("truncated", [False, True])
def test_round9_fetch_real_preview_boundaries(tmp_path, monkeypatch, example, truncated):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    urls = [_ROUND9_URL, "https://b.org/", "https://c.org/"]
    visible = f"Overview\n\n{_ROUND9_FACT}\n\n{example}"
    first = store.add(urls[0], visible + ("omitted text" if truncated else ""))
    second = store.add(urls[1], "Second document")
    out = "\n\n".join([store.preview(first, len(visible)), store.preview(second, 20000), "Fetch unavailable (HTTP 503)."])
    claims = [{"belief": "Second document", "source_rank": 2}, {"belief": "Rejected", "source_rank": 3}]
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out, claims=claims, failed=urls)
    assert set(b.source_registry) == {"S1", "S2"}
    assert [f.get("succeeded_step") for f in b.failed_attempts[:3]] == [1, 1, None]
    assert [(n["belief"], n["source_id"]) for n in b.graph.active() if n["role"] == "tool"] == [
        ("Second document", "S2")]


def test_round9_fetch_actual_execution_count(tmp_path, monkeypatch):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    urls = [f"https://docs.example/{i}" for i in range(21)]
    pages = [store.add(url, f"Document {i}.\n\nError: sample message") for i, url in enumerate(urls[:20], 1)]
    out = "\n\n".join(store.preview(page, 20000) for page in pages)
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out,
                            claims=[{"belief": "Last retrieved", "source_rank": 20},
                                    {"belief": "Never retrieved", "source_rank": 21}])
    assert [n["source_id"] for n in b.graph.active() if n["role"] == "tool"] == ["S20"]
    assert len(b.source_registry) == 20 and not b.failed_attempts


def test_round9_truncated_length_does_not_absorb_next_page(tmp_path, monkeypatch):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    urls = ["https://a.org/", "https://b.org/"]
    second = store.add(urls[1], "Second document")
    other = store.preview(second, 20000)
    visible = "First paragraph\n\nError: example"
    sample = store.add(urls[0], visible + "...")
    preview_text = store.preview(sample, len(visible))[len(sample.header()) + 1:]
    # The declared cache size happens to land at the end of the next page.
    first = store.add(urls[0], visible.ljust(len(preview_text) + 2 + len(other), "a"))
    out = store.preview(first, len(visible)) + "\n\n" + other
    b = _round7_tool_builder(monkeypatch, "web_fetch", {"url": urls}, out,
                            claims=[{"source_rank": 2, "belief": "Second document"}])
    assert [n["source_id"] for n in b.graph.active() if n["role"] == "tool"] == [second.source_id]


def _round10_window(messages, limit, counter, **kwargs):
    from workflows.stateful_react_agent.bcg.window import WindowRequest

    details = {"compaction_route": "prefix_graph", "has_unfolded_raw_steps": False}
    return WindowRequest((messages, details),
                         limit=limit, reserved=8192, tools=kwargs.pop("tools", None), tail=[],
                         counter=counter, **kwargs)


@pytest.mark.asyncio
async def test_round10_o200k_last_step_reaches_client(tmp_path, monkeypatch):
    from workflows.stateful_react_agent.bcg.window import local_chat_counter

    counter = local_chat_counter({"model": "gpt-6-luna"})
    assert counter is not None
    prefix = [{"role": "user", "content": "考據"},
              {"role": "developer", "content": "<belief_graph>\n[B1] 文\n</belief_graph>"},
              {"role": "developer", "content": "<task_state>考據</task_state>"}]
    prefix[1]["content"] = prefix[1]["content"].replace("[B1]", "[B1]" + " 文" * (33_135 - counter(prefix, None)))
    assert counter(prefix, None) == 33_135
    text = "天下者天下之天下也。" * 1642
    assert len(text) == 16_420
    calls = [{"id": str(i), "type": "function", "function": {"name": "web_fetch", "arguments": "{}"}}
             for i in range(4)]
    assistant = {"role": "assistant", "tool_calls": calls,
                 "content": [{"type": "reasoning", "encrypted_content": "x" * 60_000}]}
    messages = [*prefix, assistant, *[
        {"role": "tool", "tool_call_id": str(i), "content": result}
        for i, result in enumerate(["甲" * 900, "乙" * 900, text, text])]]
    assert 68_000 <= counter(messages, None) < 69_000
    limit = 57_344
    window = _round10_window(messages, limit, counter, allow_wire_tool_trim=True)
    assert window.count_method == "o200k_estimate"
    assert window.effective_tokens == counter(window.messages, None) <= limit
    assert window.wire_tool_trims == 2 and not window.audit()["protected_over_budget"]
    assert window.messages[:-2] == messages[:-2]
    for original, sent in zip(messages[-2:], window.messages[-2:], strict=True):
        assert original["content"] == text
        assert sent["content"].count("trimmed on wire") == 1
        assert sent["content"].startswith(text[:100]) and sent["content"].endswith(text[-100:])

    # Exercise the real pre-send hard gate with the exact window built above.
    memory = _round7_memory(tmp_path, monkeypatch)

    async def prepare(*args):
        return window.messages, window

    async def send(projected, **kwargs):
        assert projected == window.messages
        return "sent"

    monkeypatch.setattr(memory, "prepare_window", prepare)
    client = BCGClient(SimpleNamespace(model="gpt-6-luna", chat=send), memory,
                       limits=WindowLimits(max_input=limit, counter=counter))
    assert await client.chat(messages) == "sent"


@pytest.mark.parametrize("kind", ["tool", "draft", "native"])
def test_round10_template_recounts_uneven_text(kind, monkeypatch):
    from agent_core.messages import text_of

    from workflows.stateful_react_agent.bcg import window as win

    tools = [{"type": "function", "function": {"name": "read"}}]
    # The middle is much cheaper than the two ends. A proportional first cut under-saves.
    text = "甲" * 3500 + "x" * 7000 + "乙" * 3500
    reasoning = {"type": "reasoning", "encrypted_content": "preserve"}
    content = [reasoning, {"type": "text", "text": text}] if kind == "native" else text
    messages = [{"role": "user", "content": "Q"},
                {"role": "tool" if kind == "tool" else "assistant", "content": content}]

    def template(ms, schemas):
        assert ms[0] == messages[0] and schemas == tools
        body = text_of(ms[1]["content"])
        return 200 + body.count("甲") + body.count("乙") + body.count("x") // 10

    def unexpected_estimate(*args):
        pytest.fail("wire trimming must use the active template")

    monkeypatch.setattr(win, "_message_cost", unexpected_estimate)
    monkeypatch.setattr(win, "estimate_text_tokens", unexpected_estimate)
    window = _round10_window(messages, 7400, template, tools=tools, calibration_offset=1000)
    assert window.effective_tokens == template(window.messages, tools) <= 7400
    assert messages[-1]["content"] == ([reasoning, {"type": "text", "text": text}] if kind == "native" else text)
    assert text_of(window.messages[-1]["content"]).count("on wire") == 1
    if kind == "native":
        assert window.messages[-1]["content"][0] == reasoning


@pytest.mark.parametrize("retry", [False, True])
def test_round10_tools_then_draft_fit_in_one_request(retry):
    messages = [{"role": "tool", "content": "T" * 2400},
                {"role": "assistant", "content": "D" * 5500}]

    def counter(ms, tools):
        return sum(len(m["content"]) for m in ms)

    window = _round10_window(messages, 3100, counter, allow_wire_tool_trim=not retry)
    if retry:
        assert window.messages == messages
        assert window.retry_overflow(ValueError("context_length_exceeded"))
        assert window.wire_trim_retries == window.retries == 1
    assert window.effective_tokens == counter(window.messages, None) <= 3100
    assert "trimmed on wire" in window.messages[0]["content"]
    assert window.messages[1]["content"].count("draft section omitted") == 1


@pytest.mark.parametrize("retry", [False, True])
def test_round10_parallel_tool_floors_and_no_progress(retry):
    messages = [{"role": "tool", "tool_call_id": str(i), "content": "head" + "甲" * 1592 + "tail"}
                for i in range(12)]
    def counter(ms, _):
        return sum(len(m["content"]) for m in ms)

    window = _round10_window(messages, 8000, counter, allow_wire_tool_trim=not retry)
    if retry:
        assert window.retry_overflow(ValueError("context_length_exceeded"))
    assert window.effective_tokens == counter(window.messages, None) <= 8000
    assert all(len(m["content"]) == 1600 for m in messages)
    for msg in window.messages:
        body = msg["content"]
        assert body.startswith("head") and body.endswith("tail") and len(body) >= 400
        assert body.count("trimmed on wire") <= 1

    # A template insensitive to the proposed cuts must terminate without reporting fake savings.
    unchanged = [{"role": "tool", "content": "甲" * 6000}]
    stuck = _round10_window(unchanged, 8000, lambda ms, _: 9000)
    assert stuck.messages == unchanged and stuck.wire_tool_trims == 0
    assert stuck.audit()["protected_over_budget"]
    assert not stuck.retry_overflow(ValueError("context_length_exceeded"))
    assert stuck.retries == 0


def test_round10_rounded_template_needs_joint_tool_and_draft_cut():
    messages = [{"role": "tool", "content": "A" * 4000}, {"role": "assistant", "content": "B" * 5000}]

    def rounded(ms, _):
        return 9000 if sum(len(m["content"]) for m in ms) > 4500 else 6000

    window = _round10_window(messages, 8000, rounded)
    assert window.effective_tokens == rounded(window.messages, None) == 6000
    assert all("on wire" in m["content"] for m in window.messages)
    assert all("on wire" not in m["content"] for m in messages)


@pytest.mark.parametrize("bpe", [True, False])
def test_round10_native_draft_retry_with_calibration(bpe):
    from workflows.stateful_react_agent.bcg.window import local_chat_counter

    counter = local_chat_counter({"model": "gpt-6-luna"}) if bpe else lambda ms, ts: None
    assert counter is not None
    text = "天下者天下之天下也。" * 1642
    reasoning = {"type": "reasoning", "encrypted_content": "keep", "id": "rs_123"}
    draft = [{"type": "text", "text": text}, reasoning, {"type": "text", "text": text}]
    messages = [{"role": "assistant", "content": draft}]
    window = _round10_window(messages, 5000, counter, calibration_offset=500, allow_wire_tool_trim=False)
    assert window.effective_tokens > window.limit
    assert window.retry_overflow(ValueError("context_length_exceeded"))
    assert window.count_method == ("o200k_estimate" if bpe else "estimate")
    assert window.effective_tokens == window.tokens + 500 <= window.limit
    if bpe:
        assert window.tokens == counter(window.messages, None)
    blocks = window.messages[0]["content"]
    assert blocks[1] == reasoning
    assert draft[0]["text"] == draft[2]["text"] == text
    assert all(blocks[i]["text"].count("draft section omitted") == 1 for i in (0, 2))


@pytest.mark.parametrize("kind, size", [("tool", 1650), ("draft", 900), ("native", 900)])
def test_round10_cjk_near_floor_marker_is_cheaper_than_removed_text(kind, size):
    from workflows.stateful_react_agent.bcg.window import local_chat_counter

    counter = local_chat_counter({"model": "gpt-6-luna"})
    assert counter is not None
    text = "甲" * size
    messages = [{"role": "tool" if kind == "tool" else "assistant",
                 "content": [{"type": "text", "text": text}] if kind == "native" else text}]
    limit = counter(messages, None) - 10
    window = _round10_window(messages, limit, counter)
    assert window.effective_tokens == counter(window.messages, None) <= limit
    assert window.wire_tool_trims == 1


def _round11_history(count):
    msgs = [{"role": "user", "content": "Compare the eligible archive entries."}]
    for step in range(1, count + 1):
        cid = f"fetch{step}"
        msgs.extend([
            {"role": "assistant", "content": f"Inspect entry {step}", "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": "web_search", "arguments": '{"q":"archive"}'}}
            ]},
            {"role": "tool", "tool_call_id": cid, "content": f"RAW_{step} " + "篇" * 3000},
        ])
    return msgs


def _round11_session(tmp_path, monkeypatch, **overrides):
    from bcg.config.schema import TaskStateOrganizerSettings
    from bcg.construct.unified import graph_builder, task_organizer

    events = SimpleNamespace(pings=[], judges=[], prompts=[], contexts=[], malformed=False)

    def extract(*args, usage_label, **kwargs):
        if "extract" not in usage_label:
            return {"equivalents": [], "relations": [], "resolved_conflicts": []}
        step = int(usage_label.split(".")[0][1:])
        fact = f"ENTRY_{step} " + ("與本次考證無關的後世注疏。" * 80 if step == 1 else "Archive inventory.")
        return {"step_intent": f"TRACE_{step}.", "assistant_beliefs": [{"belief": fact}], "evidence_beliefs": []}

    def judge(client, model, msgs, **kw):
        events.judges.append(msgs[-1]["content"])
        return {"decision": "hold", "reason": "Keep raw evidence."}

    def organize(client, model, msgs, **kw):
        events.prompts.append(msgs[-1]["content"])
        if events.malformed:
            return "<task_state>truncated"
        return ("<task_state>\n1. **Archives**\n- Ready inputs: [B4]\n- Needed inputs: More documents\n"
                "- Pending outputs: Draft\n</task_state>\n"
                "<pruned_beliefs>\nexcluded: [B2] (outside time period)\n</pruned_beliefs>")

    monkeypatch.setattr(graph_builder, "call_responses_json", extract)
    monkeypatch.setattr(task_organizer, "call_responses_json", judge)
    monkeypatch.setattr(task_organizer, "call_responses_text", organize)
    opts = GraphBuildSettings(engine="belief_v2")
    cfg = TaskStateOrganizerSettings(enabled=True, memory_control=True, **overrides)
    opts.apply_belief_graph_config({"task_state": {"enabled": True, "organizer": cfg.model_dump()}})
    mgr = SessionManager(output_root=tmp_path / "graphs", options=opts, client=None, model="offline", embedder=None)

    class Backend(InProcessGraphBackend):
        async def push(self, problem_id, turns):
            for turn in turns:
                ctx = turn.get("context_state") or {}
                if ctx:
                    events.contexts.append(ctx)
                if ctx.get("catchup_only"):
                    assert turn["role"] == "system" and turn["content"] == "[bcg_context_state_sync]"
                    events.pings.append(ctx)
            return await super().push(problem_id, turns)

    settings = BCGSettings(retrieval="compaction", compaction_route="prefix_graph", task_state_enabled=True,
                           compaction_turns="all", recent_turns=2, input_limit_tokens=10000)
    return BCGMemory(settings, tmp_path / "state", "round11", backend=Backend(mgr), render_style="v1"), events


def _round11_counter(msgs, tools):
    return 9800 if sum(m["role"] == "tool" for m in msgs) > 1 else 8000


async def test_round11_safety_valve_twelve_steps(tmp_path, monkeypatch):
    mem, events = _round11_session(tmp_path, monkeypatch)
    limits = WindowLimits(max_input=10000, counter=_round11_counter)
    for k in range(1, 13):
        projected, w = await mem.prepare_window(_round11_history(k + 1), [], [], limits, None)
        assert mem._prefix_folded_upto_step == k
        assert [m["tool_call_id"] for m in projected if m["role"] == "tool"] == [f"fetch{k + 1}"]
        assert not w.wire_tool_trims and w.effective_tokens == 8000
        assert not events.judges
        assert len(events.pings) == len(events.prompts) == k // 6
        assert mem._committed_org_fold == 6 * (k // 6)
        assert ("ENTRY_1 " in mem._frozen_prefix_graph_msg["content"]) == (k < 6)
        if k in (6, 12):
            org = mem._committed_ts_org
            assert org["pruned_belief_ids"] == [2]
            assert org["memory_action"]["decision"] == "catchup_organize"
            assert org["memory_action"]["prev_fold_upto_step"] == k - 6
            assert org["memory_action"]["fold_upto_step"] == k
            assert w.details["committed_org_fold"] == k
            assert events.pings[-1]["catchup_fold_upto_step"] == events.pings[-1]["folded_upto_step"] == k
            assert all(f"TRACE_{i}." in events.prompts[-1] for i in range(k - 5, k + 1))
    assert "PREVIOUS FOLDED TASK STATE (Steps 1..6)" in events.prompts[1]
    assert "TRACE_6." not in events.prompts[1]
    b = mem.backend.manager.get_session(mem.problem_id, create=False)._builder
    assert b._last_judged_step == 0 and not b._catchup_only and b._catchup_target_fold == 0
    restored = BCGMemory(mem.settings, mem.directory, "round11", backend=mem.backend, render_style="v1")
    assert restored._committed_org_fold == 12
    assert restored._frozen_prefix_graph_msg == mem._frozen_prefix_graph_msg
    assert restored._frozen_recovery_snapshot["folded_upto_step"] == 12


async def test_round11_ready_catchup_keeps_exact_prefix_telemetry(tmp_path, monkeypatch):
    from workflows.stateful_react_agent.bcg.window import local_chat_counter

    mem, events = _round11_session(tmp_path, monkeypatch)
    history = _round11_history(9)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    b = mem.backend.manager.get_session(mem.problem_id, create=False)._builder
    baseline = {"fold_upto_step": 2, "inputs_all_ready": True, "user_turns_count": 1,
                "task_state_markdown": "<task_state>\n1. **Base**\n- Needed inputs: None\n</task_state>"}
    b.graph.task_state_organized_history[2] = baseline
    mem._committed_ts_org = baseline
    mem._freeze_prefix(2)
    counter = local_chat_counter({"model": "gpt-6-luna"})
    assert counter is not None
    frozen_prices = []

    def count(msgs, tools):
        if msgs and all(m["role"] == "developer" for m in msgs):
            frozen_prices.append(counter(msgs, tools))
            return frozen_prices[-1]
        return 19500 if sum(m["role"] == "tool" for m in msgs) > 1 else 1000

    projected, _ = await mem.prepare_window(history, [], [], WindowLimits(max_input=20000, counter=count), None)
    assert len(events.prompts) == len(events.pings) == 1 and not events.judges
    price = events.pings[0]["frozen_prefix_tokens"]
    assert events.pings[0]["committed_inputs_ready"] and price in frozen_prices
    assert 0 < price < 20000 * 0.70
    assert mem._committed_org_fold == mem._prefix_folded_upto_step == 8
    assert mem._committed_ts_org["trigger"] == "safety_valve_debt_catchup"
    assert mem._measure_frozen_prefix_tokens(counter) < price
    assert "ENTRY_1 " not in str(projected)
    assert "TRACE_2." not in events.prompts[0] and "TRACE_3." in events.prompts[0]
    assert b._last_judged_step == 0


@pytest.mark.parametrize("path", ["outer", "retry"])
@pytest.mark.parametrize("initial_k", [5, 6])
async def test_round11_reprice_before_last_tool_trim(tmp_path, monkeypatch, path, initial_k):
    mem, events = _round11_session(tmp_path, monkeypatch)
    history = _round11_history(7)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    mem._freeze_prefix(initial_k)
    msgs = _round8_draft(history, "continuation")
    tail = [{"role": "user", "content": "retry guidance", "transient": True}]

    def counter(ms, tools):
        return 10020 if any(m["role"] == "developer" and "ENTRY_1 " in m["content"] for m in ms) else 8500

    if path == "outer":
        _, w = await mem.prepare_window(msgs, tail, [], WindowLimits(max_input=10000, counter=counter), None)
    else:
        # Store an over-budget projection just as a provider retry encounters it.
        mem.retry_at = mem.calls + 2
        _, w = await mem.prepare_window(msgs, tail, [], WindowLimits(max_input=20000, counter=counter), None)
        mem.retry_at = 0
        w.limit = 10000
        assert w.effective_tokens > w.limit and not events.pings
        assert await mem.retry_prefix_overflow(w, ValueError("context_length_exceeded"))
    assert w.effective_tokens == 8500 and w.wire_tool_trims == 0
    assert mem._committed_org_fold == mem._prefix_folded_upto_step == 6
    assert len(events.pings) == 1 and not events.judges
    assert w.messages[-1] == tail[0] and w.messages[-3]["content"] == "continuation"
    assert next(m for m in w.messages if m["role"] == "tool") == history[-1]
    assert "ENTRY_1 " not in str(mem._pre_cont_projection)
    assert "ENTRY_1 " not in str(mem._cached_projection)


async def test_round11_hold_refreshes_only_folded_steps(tmp_path, monkeypatch):
    mem, events = _round11_session(tmp_path, monkeypatch)
    history = _round11_history(9)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    mem._freeze_prefix(6)
    # Normal pressure wakeup has foldable raw steps. The Judge says hold.
    projected, window = await mem.prepare_window(history, [], [], WindowLimits(
        max_input=10000, counter=lambda ms, tools: 9000), None)
    assert len(events.judges) == len(events.prompts) == 1 and not events.pings
    assert "TRACE_6." in events.prompts[0] and "TRACE_7." not in events.prompts[0]
    assert "ENTRY_7 " not in events.prompts[0] and "ENTRY_8 " not in events.prompts[0]
    assert mem._committed_org_fold == mem._prefix_folded_upto_step == 6
    assert mem._committed_ts_org["memory_action"]["reason"] == "Keep raw evidence."
    assert mem._committed_ts_org["memory_action"]["prev_fold_upto_step"] == 0
    assert window.details["committed_org_fold"] == 6
    assert [m["tool_call_id"] for m in projected if m["role"] == "tool"] == ["fetch7", "fetch8", "fetch9"]
    assert mem.backend.manager.get_session(mem.problem_id, create=False)._builder._last_judged_step == 8


@pytest.mark.parametrize("failure", ["stale", "parse", "network"])
async def test_round11_unsuccessful_refresh_once_per_target(tmp_path, monkeypatch, failure):
    from workflows.stateful_react_agent.bcg.client import GraphError

    mem, events = _round11_session(tmp_path, monkeypatch)
    history = _round11_history(8)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    mem._freeze_prefix(6)
    events.malformed = failure == "parse"
    pushes = []
    push = mem.backend.push

    async def backend(pid, turns):
        ctx = turns[0]["context_state"]
        if ctx.get("catchup_only"):
            pushes.append(ctx["catchup_fold_upto_step"])
            if failure == "network":
                raise GraphError("unavailable")
            if failure == "stale":
                return mem.snapshot
        return await push(pid, turns)

    monkeypatch.setattr(mem.backend, "push", backend)
    mem.snapshot["task_state"]["organized"] = {
        "fold_upto_step": 7, "user_turns_count": 1, "task_state_markdown": "STALE",
        "memory_action": {"decision": "advance_fold", "prev_fold_upto_step": 3, "fold_upto_step": 7},
    }
    for k in [6, 6, 7, 7]:
        mem._freeze_prefix(k)
        await mem.prepare(history, token_counter=lambda ms, ts: 1000, effective_input_limit=50000)
        assert mem._prefix_folded_upto_step == k and not mem._committed_ts_org
        assert "STALE" not in str(mem._frozen_prefix_task_state_msg)
    assert pushes == [6, 7]
    assert not events.judges and len(events.prompts) == (2 if failure == "parse" else 0)
    restored = BCGMemory(mem.settings, mem.directory, "round11", backend=mem.backend, render_style="v1")
    assert restored._last_catchup_attempt_key == (mem.problem_id, 7, 1, False)


async def test_round11_invalid_versions_and_epoch_change(tmp_path, monkeypatch):
    mem, _events = _round11_session(tmp_path, monkeypatch)
    history = _round11_history(7)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    mem._freeze_prefix(6)
    action = {"decision": "catchup_organize", "prev_fold_upto_step": 0, "fold_upto_step": 6}
    org = {"memory_action": action, "task_state_markdown": "Updated", "fold_upto_step": 6, "user_turns_count": 1}
    for invalid in [
        {"user_turns_count": 2}, {"task_state_markdown": "  "}, {"fold_upto_step": 5},
        {"memory_action": {**action, "prev_fold_upto_step": False}},
        {"memory_action": {**action, "prev_fold_upto_step": 2}},
        {"memory_action": {**action, "fold_upto_step": 7}, "fold_upto_step": 7},
        {"memory_action": {**action, "decision": "advance_fold"}},
    ]:
        assert not mem._accept_catchup({**org, **invalid}, user_count=1)
    assert not mem._committed_ts_org

    async def reset_during_push(pid, turns):
        assert mem._bg_ingest_lock.locked()
        snap = {**mem.snapshot, "task_state": {"organized": org}}
        mem._reset()
        return snap

    monkeypatch.setattr(mem.backend, "push", reset_during_push)
    assert not await mem._maybe_catchup_organize_folded_prefix(
        [(0, history[0]["content"])], eff_limit=10000, expected_epoch=mem._session_epoch, token_counter=None)
    assert not mem.snapshot and not mem._committed_ts_org and not mem._last_catchup_attempt_key


async def test_round11_config_causal_cap_and_transaction(tmp_path, monkeypatch):
    from bcg.construct.unified.task_organizer import should_wake_organizer

    mem, events = _round11_session(tmp_path, monkeypatch, catchup_debt_steps=3, write_lock_catchup_prefix_ratio=0.5)
    history = _round11_history(6)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    assert mem.snapshot["catchup_policy"] == {"catchup_debt_steps": 3, "write_lock_catchup_prefix_ratio": 0.5}
    b = mem.backend.manager.get_session(mem.problem_id, create=False)._builder
    cs = dict(folded_upto_step=4, committed_org_fold=0, catchup_only=True, catchup_fold_upto_step=3,
              suppress_organizer=True, committed_inputs_ready=True, input_limit_tokens=10000)
    for price in (0, 5000, 5001):
        b.set_client_context_state({**cs, "frozen_prefix_tokens": price})
        assert should_wake_organizer(b) == (True, "safety_valve_debt_catchup")
    tx = b._capture_tx_state()
    b.set_client_context_state({})
    assert not b._catchup_only and b._catchup_target_fold == 0
    b._restore_tx_state(tx)
    assert b.maybe_organize_task_state()
    assert b.graph.task_state_organized["fold_upto_step"] == 3
    assert not b._suppress_organizer and not b._catchup_only and not b._catchup_target_fold
    assert "TRACE_3." in events.prompts[0] and "TRACE_4." not in events.prompts[0]
    b.set_client_context_state({**cs, "committed_inputs_ready": False, "committed_org_fold": 1})
    assert should_wake_organizer(b) == (False, "below_catchup_debt")
    assert not b.maybe_organize_task_state() and not b._catchup_only
    assert not events.judges


async def test_round11_hold_survives_failed_refresh(tmp_path, monkeypatch):
    mem, events = _round11_session(tmp_path, monkeypatch)
    history = _round11_history(9)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    mem._freeze_prefix(6)
    b = mem.backend.manager.get_session(mem.problem_id, create=False)._builder
    b.graph.task_state_organized = {
        "user_turns_count": 1, "fold_upto_step": 8, "task_state_markdown": "unaccepted proposal",
        "memory_action": {"decision": "advance_fold", "prev_fold_upto_step": 6, "fold_upto_step": 8},
    }
    events.malformed = True
    await mem.prepare(history, token_counter=lambda ms, ts: 9000, effective_input_limit=10000)
    assert len(events.judges) == len(events.prompts) == 1 and not events.pings
    assert mem._prefix_folded_upto_step == 6 and not mem._committed_ts_org
    assert b.graph.task_state_organized["memory_action"]["decision"] == "hold"


async def test_round11_no_raw_steps_no_duplicate_normal_sync(tmp_path, monkeypatch):
    mem, events = _round11_session(tmp_path, monkeypatch)
    history = _round11_history(7)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    mem._freeze_prefix(6)
    events.malformed = True
    for _ in range(2):
        await mem.prepare_window(history, [], [], WindowLimits(max_input=10000, counter=lambda ms, ts: 9000), None)
    assert not events.judges
    assert len(events.prompts) == len(events.pings) == 1
    assert mem._prefix_folded_upto_step == 6 and not mem._committed_ts_org


@pytest.mark.parametrize("reason", ["below_proactive_zone", "proactive_cooldown", "cooldown", "before_min_turns"])
def test_round11_debt_overrides_only_idle_judge(reason):
    from bcg.construct.unified.task_organizer import should_wake_organizer

    periodic = reason in ("cooldown", "before_min_turns")
    config = {"enabled": True, "memory_control": True, "wakeup_mode": "periodic" if periodic else "budget_zone",
              "min_turns": 12 if reason == "before_min_turns" else 4}
    cs = {"folded_upto_step": 6, "committed_org_fold": 1, "input_limit_tokens": 50000,
          "current_tokens": 37000 if reason == "proactive_cooldown" else 10000}
    b = SimpleNamespace(options=SimpleNamespace(task_state_organizer=config), _client_context_state=cs,
                        _step_counter=10, _force_organize=False, _last_judged_step=9,
                        graph=SimpleNamespace(task_state_organized=None, beliefs={1: {"created_step": 1}}))
    idle_tokens = cs["current_tokens"]
    for ready in (False, True):
        cs.update(committed_inputs_ready=ready, committed_org_fold=1, current_tokens=idle_tokens)
        assert should_wake_organizer(b) == (False, reason)
        cs["committed_org_fold"] = 0
        assert should_wake_organizer(b) == (True, "safety_valve_debt_catchup")
        cs["current_tokens"] = 49000
        for price in (0, 35000, 35001):
            cs["frozen_prefix_tokens"] = price
            assert should_wake_organizer(b) == (True, "pressure_wakeup")
    cs.update(input_limit_tokens=0, frozen_prefix_tokens=60000)
    assert should_wake_organizer(b) == (True, "safety_valve_debt_catchup")


async def test_round11_new_constraint_syncs_before_refresh(tmp_path, monkeypatch):
    mem, events = _round11_session(tmp_path, monkeypatch, catchup_debt_steps=3)
    history = _round11_history(6)
    await mem._sync_graph_steps(history, suppress_organizer=True)
    mem._committed_ts_org = {"fold_upto_step": 2, "inputs_all_ready": True, "user_turns_count": 1,
                             "task_state_markdown": "Earlier state"}
    mem._freeze_prefix(5)
    assert mem._committed_inputs_ready(expected_user_count=1)
    history.append({"role": "user", "content": "Also compare the first edition."})
    await mem.prepare(history, token_counter=lambda ms, tools: 2000)
    assert len(events.pings) == 1 and not events.pings[0]["committed_inputs_ready"]
    assert "Also compare the first edition." in events.prompts[0]
    assert mem._committed_ts_org["user_turns_count"] == 2 and mem._committed_org_fold == 5
    assert not events.judges


_ROUND12_STEP35 = """<task_state>
## 1. 子任务进度与输入/输出台账

1. **人物背景**
   - **已就绪输入：** [B200]、[B201]（primary_doc：S5 inspected）。
   - **还需要的输入：** 无（外部输入已齐）。
   - **还没完成的输出：** 综合吉藏生卒、师承。

2. **破斥旧说**
   - **已就绪输入：** [B19]、[B103]（primary_doc：S2 inspected）。
   - **还需要的输入：** 无（外部输入已齐）。
   - **还没完成的输出：** 梳理旧说并逐项解释反驳理由。

## 2. 已排除的假设与约束
- ...

## 3. Step 35 交接重点
- ...
</task_state>"""


def test_round12_step35_section_heading_is_not_a_subtask():
    from bcg.construct.unified import task_organizer

    cleaned, clusters, _ = task_organizer.sanitize_and_parse_direct_task_state(
        _ROUND12_STEP35, allowed_belief_ids={19, 103, 200, 201}, allowed_sids={"S2", "S5"},
    )
    assert cleaned == _ROUND12_STEP35
    assert clusters == [
        {"title": "人物背景", "belief_ids": [200, 201]},
        {"title": "破斥旧说", "belief_ids": [19, 103]},
    ]
    assert task_organizer.are_all_subtask_external_inputs_ready(cleaned)


@pytest.mark.parametrize(("heading", "first"), [
    ("## 1. Sub-task Progress & I/O Ledger", "1. **A**"),
    ("### 1. **Sub-task Progress & I/O Ledger**", "1. **A**"),
    ("### 1. Sub-task Progress and Input/Output Ledger", "1. **A**"),
    ("## Section 1: Sub-task Progress & I/O Ledger", "1. **A**"),
    ("**1. 子任务进度与输入输出台账**", "1. **A**"),
    ("## 1. Avancement des travaux", "1. **A**"),
    ("## 1. 作業の概要", "### 1. A"),
    ("## 1. Resumen", "**1. A**"),
])
def test_round12_ledger_numbering_restarts(heading, first):
    from bcg.construct.unified import task_organizer

    md = (f"{heading}\n\n{first}\n- Needed inputs: None (external inputs ready)\n"
          "2. **B**\n- Needed inputs: None\n## 2. Ruled-out assumptions\n- Needed inputs: More records")
    assert task_organizer.are_all_subtask_external_inputs_ready(md)
    _, clusters, _ = task_organizer.sanitize_and_parse_direct_task_state(md, allowed_belief_ids=set(), allowed_sids=set())
    assert [c["title"] for c in clusters] == ["A", "B"]


@pytest.mark.parametrize("title", [
    "Section 1", "Sub-task Progress", "I/O Ledger", "Input/Output Ledger",
    "子任务进度与输入/输出台账", "子任务进展", "输入/输出台账", "输入输出台账",
])
def test_round12_section_heading_with_intro_and_continuous_numbering(title):
    from bcg.construct.unified.task_organizer import are_all_subtask_external_inputs_ready

    md = f"## 1. {title}\nOverview of current work.\n\n2. **Task B**\n- Needed inputs: None"
    assert are_all_subtask_external_inputs_ready(md)


@pytest.mark.parametrize("md", [
    "1. **Task A**\n\n2. **Task B**\n- Needed inputs: None",
    "### 1. Task A\n\n### 2. Task B\n- Needed inputs: None",
    "## 1. 子任务进度与输入/输出台账",
    "## 1. 子任务进度与输入/输出台账\n\n1. **人物背景**\n- 还需要的输入：无\n\n2. **破斥旧说**",
    "## 1. 子任务进度与输入/输出台账\n1. **甲**\n- 还需要的输入：无\n2. **乙**\n- 已就绪输入：[B1]",
    "## 1. 子任务进度与输入/输出台账\n1. **甲**\n\n2. **乙**\n- 还需要的输入：无",
    "## 1. Overview\nProse only\n1. **A**\n- Needed inputs: None",
    "## 1. Sub-task Progress\n- **Ready inputs:**\n1. **A**\n- Needed inputs: None",
    "## 1. I/O Ledger\n- Ready inputs: [B1]\n1. **A**\n- Needed inputs: None",
    "## 1. Sub-task Progress\n1. **A**\n- Needed inputs: None\n\n  - Original still required",
    "1. **Audit the I/O Ledger**\n2. **B**\n- Needed inputs: None",
    "## 1. Overview\n1. **A**\n- Needed inputs: None\n2. **B**\n## 2. 已排除的假设与约束\n- Needed inputs: None",
])
def test_round12_missing_or_incomplete_subtask_is_not_ready(md):
    from bcg.construct.unified.task_organizer import are_all_subtask_external_inputs_ready

    assert not are_all_subtask_external_inputs_ready(md)


async def test_round12_organizer_reports_readiness_and_respects_judge_hold(tmp_path, monkeypatch):
    from bcg.construct.unified import task_organizer

    mem, events = _round11_session(tmp_path, monkeypatch)

    def judge(client, model, msgs, **kwargs):
        events.judges.append(msgs[-1]["content"])
        if len(events.judges) == 1:
            return {"decision": "fold", "fold_upto_step": 2, "reason": "Inputs collected."}
        return {"decision": "hold", "reason": "Keep researching."}

    def organize(client, model, msgs, **kwargs):
        events.prompts.append(msgs[-1]["content"])
        # Bind the two ledger entries to the offline graph's actual belief IDs.
        return _ROUND12_STEP35.replace("[B200]、[B201]", "[B2]").replace("[B19]、[B103]", "[B4]")

    monkeypatch.setattr(task_organizer, "call_responses_json", judge)
    monkeypatch.setattr(task_organizer, "call_responses_text", organize)
    limits = WindowLimits(max_input=10000, counter=lambda ms, tools: 9400 if any(m["role"] == "tool" for m in ms) else 500)
    await mem.prepare_window(_round11_history(4), [], [], limits, None)
    builder = mem.backend.manager.get_session(mem.problem_id, create=False)._builder
    org = builder.graph.task_state_organized
    assert org["inputs_all_ready"] is True
    assert [c["title"] for c in org["subtask_clusters"]] == ["人物背景", "破斥旧说"]
    assert mem._committed_ts_org["inputs_all_ready"] is True
    assert not mem._is_client_committed_write_locked()
    frozen = mem._frozen_prefix_task_state_msg["content"]
    assert "## 1. 子任务进度与输入/输出台账" in frozen
    assert len(events.judges) == len(events.prompts) == 1

    for n in (5, 6):
        history = _round11_history(n)
        projected, window = await mem.prepare_window(history, [], [], limits, None)
        await mem._wait_background_ingest()
        assert window.effective_tokens == 9400
        assert mem._ingested_steps == n - 1
        assert mem._prefix_folded_upto_step == mem._committed_org_fold == 2
        assert mem._frozen_prefix_task_state_msg["content"] == frozen
        assert [m for m in projected if m["role"] == "tool"] == history[6::2]
        assert builder.graph.task_state_organized["last_judge"]["step"] == n - 1
        assert builder.graph.task_state_organized["last_judge"]["decision"] == "hold"
        assert len(events.judges) == n - 3 and len(events.prompts) == 1


def _round14_record(builder):
    node = next(n for n in builder.graph.active() if n["role"] == "tool")
    ev = builder.graph.evidence[node["evidence_ids"][0]]
    assert ev["quote"] == node["evidences_meta"][0]["quote"]
    return node, ev


@pytest.mark.parametrize("name", ["read_source", "find_in_source", "web_fetch"])
def test_round14_source_coordinates(tmp_path, monkeypatch, name):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    anchor = "不生亦不滅，不常亦不斷。"
    lines = ["序文"] * 12
    line, col = {"read_source": (8, 2621), "find_in_source": (11, 538), "web_fetch": (9, 420)}[name]
    lines[line - 1] = "甲" * col + anchor + "乙" * 900
    source = store.add("https://example.org/text", "\r\n".join(lines))
    args = {"source_id": "S1"}
    if name == "read_source":
        args.update(start_line=8, start_column=2615)
        raw = store.read(**args)
        assert "L8@2615: " in raw
    elif name == "find_in_source":
        args.update(query=anchor)
        raw = store.find(**args)
        assert "L11 column 538" in raw
    else:
        args = {"url": source.url}
        raw = store.preview(source, 5000)
    b = _round7_tool_builder(monkeypatch, name, args, raw, claims=[
        {"belief": "中道的原文措辞", "quote": anchor, "cited_source_id": "S1"},
    ])
    node, ev = _round14_record(b)
    assert ev["quote"] == raw[ev["char_start"]:ev["char_end"]] == anchor
    assert ev["match_kind"] == "exact"
    assert (ev["line_start"], ev["line_end"], ev["col_start"]) == (line, line, col)
    assert ev["locator"] == f"L{line}@{col}"
    from workflows.stateful_react_agent.bcg.prefix_graph import recover_merged_belief

    recovered = recover_merged_belief(b.graph.snapshot(), {"c": raw}, node["id"], limit=400)
    assert f"S1 L{line}@{col}" in recovered and f'Matched quote: "{anchor}"' in recovered
    assert f'read_source(source_id="S1", start_line={line}, start_column={col})' in recovered


@pytest.mark.parametrize("quote", [None, "TOTALLY INVENTED", "Alpha   Beta", "Alpha\nL4: Beta"])
def test_round14_multiline_verbatim_fallback(monkeypatch, quote):
    raw = "Source: https://example.org\nSource ID: S1\nL3: intro Alpha\nL4: Beta here\n[End of cached source.]"
    b = _round7_tool_builder(monkeypatch, "read_source", {"source_id": "S1"}, raw, claims=[
        {"belief": "The phrase is 「Alpha Beta」.", "quote": quote},
    ])
    _, ev = _round14_record(b)
    assert ev["quote"] == "Alpha Beta"
    assert raw[ev["char_start"]:ev["char_end"]] == "Alpha\nL4: Beta"
    assert (ev["locator"], ev["col_start"], ev["line_end"]) == ("L3-L4", 6, 4)


def test_round14_quote_is_optional_but_never_invented(monkeypatch):
    raw = "Source: https://example.org\nSource ID: S1\nL2: 一二三四五六七"
    for fields in ({}, {"quote": None}, {"quote": "totally unrelated words"}):
        b = _round7_tool_builder(monkeypatch, "read_source", {"source_id": "S1"}, raw,
                                 claims=[{"belief": "A different claim", **fields}])
        _, ev = _round14_record(b)
        assert ev["match_kind"] == "not_found" and ev["quote"] == ""
        assert ev["char_start"] is ev["char_end"] is None
    for bad in (1, [], {}, False):
        with pytest.raises(ValueError, match="quote"):
            _round7_tool_builder(monkeypatch, "read_source", {"source_id": "S1"}, raw,
                                 claims=[{"belief": "A claim", "quote": bad}])


@pytest.mark.parametrize("tool_name", ["web_fetch", "web_search"])
def test_round14_batch_subresult_isolated_in_raw_offsets_and_recovery(tmp_path, monkeypatch, tool_name):
    from benchmarks.public.reports.sources import SourceStore
    from workflows.stateful_react_agent.bcg.prefix_graph import recover_merged_belief

    urls = ["https://example.org/other", "https://example.org/target"]
    phrase = "The final count was 1204"
    if tool_name == "web_fetch":
        store = SourceStore(tmp_path)
        first = store.preview(store.add(urls[0], f"SIBLING {phrase}"), 20000)
        second = store.preview(store.add(urls[1], "正文\n" + "字" * 250 + phrase), 20000)
        args = {"url": urls}
        claim = {"cited_source_id": "S2"}
    else:
        first = f"[1] **Other**\nSIBLING {phrase}\nURL: {urls[0]}"
        second = f"[2] **Census**\n{phrase}\nURL: {urls[1]}"
        args = {"q": ["counts", "other"]}
        claim = {"source_rank": 2}
    raw = first + "\n\n" + second + "\n\n" + first
    if tool_name == "web_fetch":
        args = {"url": [*urls, urls[0]]}
    b = _round7_tool_builder(monkeypatch, tool_name, args, raw, claims=[
        {"belief": "The census counted 1204 people", "quote": "The final count was 1205", **claim},
    ])
    node, ev = _round14_record(b)
    assert ev["match_kind"] == "fuzzy"
    assert ev["char_start"] == len(first) + 2 + second.index(phrase)
    assert ev["quote"] == raw[ev["char_start"]:ev["char_end"]] and "1205" not in ev["quote"]
    if tool_name == "web_fetch":
        assert ev["locator"] == "L2@250"
    for offset in (0, 1):
        text = recover_merged_belief(b.graph.snapshot(), {"c": raw}, node["id"], offset=offset)
        assert "SIBLING" not in text and urls[0] not in text
        assert phrase in text and urls[1] in text


def test_round14_centered_recovery_merged_pages_and_pagination(tmp_path):
    import re

    from benchmarks.public.reports.sources import SourceStore
    from workflows.stateful_react_agent.bcg.prefix_graph import recover_merged_belief

    store = SourceStore(tmp_path)
    text = ["經" * 900 for _ in range(25)]
    text[0] = "經" * 500 + "初卷原文" + "經" * 396
    text[18] = "經" * 282 + "末卷原文" + "經" * 614
    source = store.add("https://example.org/book", "\n".join(text))
    raw = source.header() + "\n" + source.text
    page = store.read("S1", 19, 20)
    assert len(raw) > 20000 and source.text.index("末卷原文") == 16500
    base = {"source_id": "S1", "kind": "cached_source", "step": 1, "tool_call_id": "c", "url": source.url}
    pos = raw.index("末卷原文")
    snap = {
        "evidence": [
            {**base, "id": 1, "quote": "初卷原文"},
            {**base, "id": 2, "char_start": pos, "char_end": pos + 4},
            {**base, "id": 3, "step": 2, "tool_call_id": "d", "quote": "末卷原文"},
        ],
        "nodes": [
            {"id": 10, "role": "tool", "belief": "early", "evidence_ids": [1]},
            {"id": 15, "role": "tool", "belief": "late", "evidence_ids": [2]},
            {"id": 16, "role": "tool", "belief": "merged", "evidence_ids": [1, 2, 2, 3]},
        ],
    }
    results = {"c": raw, "d": page}
    early = recover_merged_belief(snap, results, 10)
    late = recover_merged_belief(snap, results, 15)
    assert "初卷原文" in early and "末卷原文" not in early
    assert "末卷原文" in late and "初卷原文" not in late
    merged = recover_merged_belief(snap, results, 16, limit=1500)
    slices = re.findall(r"chars (\d+):(\d+)/(\d+)", merged)
    assert len(slices) == 3
    for (a, b, size), output, phrase in zip(slices, [raw, raw, page], ["初卷原文", "末卷原文", "末卷原文"], strict=True):
        assert int(size) == len(output) and int(b) - int(a) == 500
        assert phrase in output[int(a):int(b)] and output[int(a):int(b)] in merged
    offset = int(re.search(r"next: bcg_recover\(belief_id=15, offset=(\d+)", late)[1])
    end = int(re.search(r"chars \d+:(\d+)/", late)[1])
    expected = raw[end:]
    while expected:
        chunk = recover_merged_belief(snap, results, 15, offset=offset, limit=500)
        assert chunk.split("\n\n", 1)[1].startswith(expected[:500])
        expected = expected[500:]
        offset += 500
        assert (f"offset={offset})" in chunk) == bool(expected)


def _round14_push(builder, step, *tools):
    calls = []
    results = []
    for i, (name, args, raw) in enumerate(tools, 1):
        cid = f"s{step}_{i}"
        calls.append({"call_id": cid, "name": name, "arguments": args})
        results.append({"tool_call_id": cid, "name": name, "content": raw})
    builder.ingest_turn("assistant", "", turn_meta={"step_num": step, "calls_list": calls})
    builder.ingest_turn("tool", "", turn_meta={"step_num": step, "tool_results_list": results})


@pytest.fixture
def round14_extractor(monkeypatch):
    from bcg.construct.unified import graph_builder

    wires = []

    def offline(client, model, messages, **kwargs):
        if "extract" not in kwargs["usage_label"]:
            return {"equivalents": [], "relations": [], "resolved_conflicts": []}
        wires.append([m["content"] for m in messages if m["role"] == "tool"])
        # Even a noncompliant extractor cannot materialize a duplicate evidence claim.
        return {"step_intent": "Verify", "assistant_beliefs": [{"belief": "Reasoning remains available"}],
                "evidence_beliefs": [{"call_index": i, "belief": "Recorded fact", "quote": "unique passage"}
                                     for i in range(1, len(wires[-1]) + 1)]}

    monkeypatch.setattr(graph_builder, "call_responses_json", offline)
    return wires


def _round14_builder(seed=None):
    b = BeliefGraphBuilder(client=None, model="offline", item_id="offline")
    if seed:
        b.ingest_turn("system", "", turn_meta={"seed_frozen_snapshot": seed})
    b.ingest_turn("user", "Q")
    return b


def test_round14_preview_coverage_and_duplicate_call_isolation(tmp_path, round14_extractor):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    first = store.add("https://example.org/1", "short\n" + "甲" * 99)
    second = store.add("https://example.org/2", "unique passage\nsecond line")
    batch = store.preview(first, 12) + "\n\n" + store.preview(second, 100)
    b = _round14_builder()
    _round14_push(b, 1, ("web_fetch", {"url": [first.url, second.url]}, batch))
    assert b.ingested_source_spans == b.fine_ingested_source_spans == {}
    find_args = {"source_id": "S2", "query": ["unique", "second"], "match_mode": "any"}
    _round14_push(b, 2, ("find_in_source", find_args, store.find(**find_args)))
    assert "newly returned characters=0" in round14_extractor[1][0]
    assert b.ingested_source_spans == b.fine_ingested_source_spans == {}
    assert all("source_spans" not in s and "fine_source_spans" not in s for s in b.step_summaries.values())
    _round14_push(
        b, 3,
        ("read_source", {"source_id": "S2"}, store.read("S2")),
        ("read_source", {"source_id": "S1"}, store.read("S1")),
        ("find_in_source", find_args, store.find(**find_args)),
        ("bash", {"command": "cat /sources/S2.txt"}, "unique passage"),
        ("run_python_code", {"code": "print('unique passage')"}, "unique passage"),
    )
    sent = round14_extractor[2]
    assert all("DUPLICATE_ALREADY_EXTRACTED_SPAN" not in msg for msg in sent)
    assert "unique passage" in sent[0] and "甲" * 99 in sent[1]
    assert b.ingested_source_spans == b.fine_ingested_source_spans == {
        "S1": [(1, 0, 5), (2, 0, 99)], "S2": [(1, 0, 14), (2, 0, 11)],
    }
    assert b.step_summaries[3]["reused_sources"] == ["S1", "S2"]
    assert b.source_registry["S2"]["inspect_steps"] == [2, 3]  # one entry per step, even with parallel tools
    assert b.step_summaries[3]["step_intent"] == "Verify"
    nodes = [n for n in b.graph.active() if n.get("created_step") == 3]
    assert len([n for n in nodes if n.get("extraction_method") == "rule_tool_call"]) == 5
    assert any(n["belief"] == "Reasoning remains available" for n in nodes)
    assert [n["source"]["tool_call_id"] for n in nodes if n["role"] == "tool"] == [f"s3_{i}" for i in range(1, 6)]

    _round14_push(b, 4, ("read_source", {"source_id": "S2"}, store.read("S2")),
                  ("find_in_source", find_args, store.find(**find_args)))
    repeat, find = round14_extractor[3]
    assert "DUPLICATE_ALREADY_EXTRACTED_SPAN" in repeat and "call_index=1" in repeat
    assert "unique passage" not in repeat and "unique passage" in find
    assert "source_spans" not in b.step_summaries[4] and "fine_source_spans" not in b.step_summaries[4]
    assert [n["source"]["tool_call_id"] for n in b.graph.active()
            if n["role"] == "tool" and n.get("created_step") == 4] == ["s4_2"]


def test_round14_only_visible_head_and_tail_commit(tmp_path, monkeypatch, round14_extractor):
    from bcg.construct.unified import graph_builder
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    source = store.add("https://example.org/doc", "甲" * 2000 + "unique passage" + "乙" * 1500)
    b = _round14_builder()
    raw = store.read("S1")
    step = ("read_source", {"source_id": "S1"}, raw)
    with monkeypatch.context() as patch:
        patch.setattr(graph_builder, "fit_step_tool_outputs_to_window",
                      lambda texts, **kw: graph_builder.waterfill_tool_outputs(texts, total_budget=900))
        _round14_push(b, 1, step)
    shown = round14_extractor[0][0]
    assert "unique passage" not in shown
    assert b.ingested_source_spans["S1"] == [
        (1, 0, shown.count("甲")), (1, len(source.text) - shown.count("乙"), len(source.text)),
    ]
    # Access records alone cannot certify that the unseen middle was extracted.
    _round14_push(b, 2, ("read_source", {"source_id": "S1"}, store.read("S1")))
    assert "unique passage" in round14_extractor[1][0]
    assert b.ingested_source_spans["S1"] == [(1, 0, len(source.text))]
    _round14_push(b, 3, step)
    assert "DUPLICATE_ALREADY_EXTRACTED_SPAN" in round14_extractor[2][0]
    assert not any(e.get("step") == 3 and e.get("kind") == "cached_source" for e in b.graph.evidence.values())


def test_round14_failed_extraction_does_not_claim_spans(tmp_path, monkeypatch, round14_extractor):
    from bcg.construct.unified import graph_builder
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    store.add("https://example.org/doc", "unique passage")
    b = _round14_builder()
    with monkeypatch.context() as patch:
        patch.setattr(graph_builder, "call_responses_json", lambda *a, **kw: {})
        with pytest.raises(ValueError, match="Extractor JSON"):
            _round14_push(b, 1, ("read_source", {"source_id": "S1"}, store.read("S1")))
    assert b.ingested_source_spans == b.fine_ingested_source_spans == {}
    assert not b.step_summaries and not b.source_registry
    # The failed tool turn rolled back to its pending assistant call.
    raw = store.read("S1")
    assert "0 newly returned characters" in raw
    b.ingest_turn("tool", "", turn_meta={"step_num": 1, "tool_results_list": [
        {"tool_call_id": "s1_1", "content": raw, "name": "read_source"},
    ]})
    assert "unique passage" in round14_extractor[0][0]
    assert b.ingested_source_spans == b.fine_ingested_source_spans == {"S1": [(1, 0, 14)]}


async def test_round14_checkpoint_and_causal_seed_coverage(tmp_path, round14_extractor):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path / "sources")
    store.add("https://example.org/doc", "unique passage\nsecond passage\nthird passage")
    pages = [("read_source", {"source_id": "S1"}, store.read("S1", i, i)) for i in range(1, 4)]
    b = _round14_builder()
    for i, page in enumerate(pages, 1):
        _round14_push(b, i, page)
    settings = BCGSettings(retrieval="compaction", compaction_route="prefix_graph", task_state_enabled=True)
    mem = BCGMemory(settings, tmp_path / "state", "round14", backend=object(), render_style="v1")
    mem.snapshot = b.graph.snapshot(extra=b.extra_snapshot_fields())
    mem._ingested_steps = 3
    mem._freeze_prefix(2)
    await mem._persist()
    loaded = BCGMemory(settings, tmp_path / "state", "round14", backend=object(), render_style="v1")
    seed = loaded._frozen_recovery_snapshot
    assert seed["ingested_source_spans"] == {"S1": [[1, 0, 14], [2, 0, 14]]}
    assert seed["fine_ingested_source_spans"] == seed["ingested_source_spans"]
    assert loaded.snapshot["ingested_source_spans"]["S1"][-1] == [3, 0, 13]
    assert loaded.snapshot["fine_ingested_source_spans"] == loaded.snapshot["ingested_source_spans"]
    replay = _round14_builder(seed)
    _round14_push(replay, 1, pages[0])
    assert replay.ingested_source_spans == replay.fine_ingested_source_spans == {"S1": [(1, 0, 14)]}
    _round14_push(replay, 2, pages[1])
    assert replay.ingested_source_spans == replay.fine_ingested_source_spans == {"S1": [(1, 0, 14), (2, 0, 14)]}
    assert len(round14_extractor) == 3
    _round14_push(replay, 3, pages[1], pages[2])
    assert "DUPLICATE_ALREADY_EXTRACTED_SPAN" in round14_extractor[-1][0]
    assert "third passage" in round14_extractor[-1][1]


@pytest.mark.parametrize("include_table", [True, False])
def test_round14_causal_coordinates_survive_snippet_upgrade(include_table):
    from bcg.construct.unified.graph_builder import merge_evidence_metas
    from workflows.stateful_react_agent.bcg.prefix_graph import render_merged_prefix_belief_graph

    url = "https://example.org/book"
    records = [{"id": 1, "kind": "search_snippet", "url": url, "step": 1}]
    for i, loc in enumerate(("L9@420", "L9@420", "L18", "L25"), 2):
        records.append({"id": i, "step": i, "kind": "cached_source", "source_id": "S1", "url": url,
                        "locator": loc, "quote": f"line {i}"})
    merged = merge_evidence_metas([], records)
    assert len(merged) == 1 and merged[0]["locators"] == ["L9@420", "L18"]
    assert merged[0]["quote"] == "line 2"
    node = {"id": 1, "created_step": 1, "role": "tool", "belief": "A verified historical event.",
            "evidence_ids": [1, 2, 3, 4, 5], "evidences_meta": merged}
    snap = {"nodes": [node], "evidence": records if include_table else [],
            "cached_sources_registry": {"S1": {"created_step": 2}}}
    assert "S1" not in render_merged_prefix_belief_graph(snap, fold_upto_step=1)
    before = render_merged_prefix_belief_graph(snap, fold_upto_step=3)
    assert "(S1 L9@420)" in before and "L18" not in before
    after = render_merged_prefix_belief_graph(snap, fold_upto_step=5)
    assert "(S1 L9@420, L18)" in after and "L25" not in after
    snap["cached_sources_registry"] = {}
    assert f"(S1 L9@420, L18 {url})" in render_merged_prefix_belief_graph(snap, fold_upto_step=5)


def test_round14_repeat_search_rank_same_url_isolation(monkeypatch):
    from workflows.stateful_react_agent.bcg.prefix_graph import recover_merged_belief

    url = "https://example.org/data"
    first = f"[1] **Sibling only**\nOther district counted 3121 people.\nURL: {url}"
    phrase = "Riverdale had 12475 people"
    second = f"[1] **Census**\n{phrase}\nURL: {url}"
    raw = f"## Query: first\n{first}\n\n## Query: second\n{second}\n\n## Query: third\nNo results found for: OTHER"
    builder = _round7_tool_builder(monkeypatch, "web_search", {"q": ["first", "second", "third"]}, raw,
                                  claims=[{"belief": phrase, "source_rank": 1, "quote": phrase}])
    node, ev = _round14_record(builder)
    assert ev["rank"] == 1 and ev["char_start"] == raw.index(phrase)
    recovered = recover_merged_belief(builder.graph.snapshot(), {"c": raw}, node["id"])
    assert phrase in recovered and "Sibling only" not in recovered and "OTHER" not in recovered


def test_round14_find_excerpt_origin_and_independent_hits(tmp_path):
    from bcg.construct.unified.graph_builder import locate_belief_anchor
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    store.add("https://example.org/doc", "012345 beta margin\nunseen\nalpha beta")
    raw = store.find("S1", ["alpha", "beta"], match_mode="any")
    assert raw.index("L3 column 0") < raw.index("L1 column 7")
    ev = {"tool_name": "find_in_source", "source_id": "S1"}
    hit = locate_belief_anchor(raw, 0, ev, "beta margin", "", [])
    assert hit["locator"] == "L1" and hit["col_start"] == 7
    disjoint = locate_belief_anchor(raw, 0, ev, "alpha beta 012345 beta", "", [])
    assert disjoint["match_kind"] == "not_found" and not disjoint["quote"]


def test_round14_last_physical_clamp_and_anchor_cap(tmp_path, monkeypatch, round14_extractor):
    from bcg.construct.unified import graph_builder
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    source = store.add("https://example.org/doc", "古" * 11_000)
    raw = store.read("S1")
    step = ("read_source", {"source_id": "S1"}, raw)
    original = graph_builder.call_responses_json

    def final_clamp(client, model, messages, **kwargs):
        if "extract" in kwargs["usage_label"]:
            msg = next(m for m in messages if m["role"] == "tool")
            content = msg["content"]
            left = content.index("古") + 50
            right = content.rindex("古") + 1 - 70
            kwargs["sent_tool_contents"][msg["tool_call_id"]] = content[:left] + "\n[...trunc...]\n" + content[right:]
        return original(client, model, messages, **kwargs)

    builder = _round14_builder()
    with monkeypatch.context() as patch:
        patch.setattr(graph_builder, "call_responses_json", final_clamp)
        _round14_push(builder, 1, step)
    # Even a broad request counts as fine when the extractor sees only 120 body characters.
    visible = {"S1": [(1, 0, 50), (1, 10_930, 11_000)]}
    assert builder.ingested_source_spans == builder.fine_ingested_source_spans == visible
    _round14_push(builder, 2, step)
    assert source.text in round14_extractor[1][0]
    assert builder.ingested_source_spans == {"S1": [(1, 0, 11_000)]}
    assert builder.fine_ingested_source_spans == visible
    ev = {"tool_name": "read_source", "source_id": "S1"}
    anchor = graph_builder.locate_belief_anchor(raw, 0, ev, source.text, "", [])
    assert anchor["quote"] == raw[anchor["char_start"]:anchor["char_end"]] == source.text[:240]


def test_round14_one_tag_per_source_across_kinds():
    from workflows.stateful_react_agent.bcg.prefix_graph import _provenance_suffix

    evs = [{"kind": kind, "step": step, "locator": f"L{step}", "source_id": "S1", "url": url}
           for step, (kind, url) in enumerate([
               ("cached_source", "https://example.org/"),
               ("cached_source", ""),
               ("local_computation", "https://example.org/"),
           ], 1)]
    node = {"evidences_meta": evs}
    assert _provenance_suffix(node, 1, dedup_cached_sids={"S1"}) == " (S1 L1)"
    assert _provenance_suffix(node, 3) == " (S1 L1, L2 https://example.org/)"


def test_round15_read_coverage_requires_tool_belief_per_call(tmp_path, monkeypatch, round14_extractor):
    from bcg.construct.unified import graph_builder
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    store.add("https://example.org/doc", "first passage\nunique passage")
    first, second = [
        ("read_source", {"source_id": "S1", "start_line": n, "end_line": n}, store.read("S1", n, n))
        for n in (1, 2)
    ]
    builder = _round14_builder()
    original = graph_builder.call_responses_json

    def omit_first(*args, **kwargs):
        result = original(*args, **kwargs)
        if "extract" in kwargs["usage_label"]:
            result["evidence_beliefs"].pop(0)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(graph_builder, "call_responses_json", omit_first)
        _round14_push(builder, 1, first)
        assert builder.ingested_source_spans == builder.fine_ingested_source_spans == {}
        assert "source_spans" not in builder.step_summaries[1] and "fine_source_spans" not in builder.step_summaries[1]
        _round14_push(builder, 2, first, second)
        assert "first passage" in round14_extractor[1][0]
        assert builder.ingested_source_spans == builder.fine_ingested_source_spans == {"S1": [(2, 0, 14)]}
    _round14_push(builder, 3, first, second)
    assert "first passage" in round14_extractor[2][0]
    assert "DUPLICATE_ALREADY_EXTRACTED_SPAN" in round14_extractor[2][1]


def test_round15_broad_repeat_and_first_focused_read(tmp_path, round14_extractor):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    store.add("https://example.org/review", "序" * 5000 + "\n" + "表" * 10_001)

    def read(line=1, col=0):
        args = {"source_id": "S1", "start_line": line, "start_column": col}
        return "read_source", args, store.read(**args)

    builder = _round14_builder()
    marker = "DUPLICATE_ALREADY_EXTRACTED_SPAN"
    _round14_push(builder, 1, read())
    assert builder.ingested_source_spans == {"S1": [(1, 0, 5000), (2, 0, 10_001)]}
    assert not builder.fine_ingested_source_spans and "fine_source_spans" not in builder.step_summaries[1]
    _round14_push(builder, 2, read(), read(2))
    assert all(marker in msg for msg in round14_extractor[1])  # 15,001 and 10,001 body chars
    _round14_push(builder, 3, read(2, 1))
    assert "表" * 10_000 in round14_extractor[2][0]  # exactly 10,000, excluding headers and metadata
    assert builder.fine_ingested_source_spans == builder.step_summaries[3]["fine_source_spans"] == {
        "S1": [(2, 1, 10_001)],
    }
    _round14_push(builder, 4, read(2, 1), read(2, 9990), read(1, 5000))
    assert all(marker in msg for msg in round14_extractor[3])
    _round14_push(builder, 5, ("read_source", {"source_id": "S1", "end_line": 1}, store.read("S1", 1, 1)))
    assert "序" * 5000 in round14_extractor[4][0]


def test_round15_parallel_fine_reads_survive_equivalence_merge(tmp_path, monkeypatch, round14_extractor):
    from bcg.construct.unified import graph_builder
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    store.add("https://example.org/doc", "\n".join(["unique passage" + "x" * 6000] * 2))
    pages = [("read_source", {"source_id": "S1", "start_line": n, "end_line": n}, store.read("S1", n, n))
             for n in (1, 2)]
    builder = _round14_builder()
    original = graph_builder.call_responses_json

    def merge(*args, **kwargs):
        result = original(*args, **kwargs)
        if "link" in kwargs["usage_label"]:
            older, newer = [n for n in builder.graph.active() if n["role"] == "tool"]
            result["equivalents"] = [{"new_id": newer["id"], "target_id": older["id"], "merged_belief": older["belief"]}]
        return result

    with monkeypatch.context() as patch:
        patch.setattr(graph_builder, "call_responses_json", merge)
        _round14_push(builder, 1, *pages)
    assert len([n for n in builder.graph.active() if n["role"] == "tool"]) == 1
    assert builder.fine_ingested_source_spans == {"S1": [(1, 0, 6014), (2, 0, 6014)]}
    _round14_push(builder, 2, *pages, ("read_source", {"source_id": "S1"}, store.read("S1")))
    assert all("DUPLICATE_ALREADY_EXTRACTED_SPAN" in msg for msg in round14_extractor[1])


def test_round15_source_id_normalization_and_missing_fine_map():
    from bcg.construct.unified.graph_builder import _duplicate_source_read

    spans = {"S1": [(8, 12, 16)]}
    call = {"name": "read_source", "arguments": {"source_id": "  s1 "}}
    raw = "Source: https://example.org/doc\nSource ID: S1\nL8@12: text"
    assert _duplicate_source_read(call, raw, spans) is None
    assert _duplicate_source_read(call, raw, spans, spans) == "S1"
    assert _duplicate_source_read(call, "L8@12: text", spans, spans) == "S1"
    assert _duplicate_source_read(call, raw.replace("S1", "S2"), spans, spans) is None
    assert _duplicate_source_read(call, raw.replace("text", ""), spans, spans) is None


async def test_round15_rollback_and_frozen_fine_coverage(tmp_path, monkeypatch, round14_extractor):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path / "sources")
    store.add("https://example.org/doc", "unique passage\n" + "x" * 11_000 + "\nthird passage")

    def read(start, end, column=0):
        args = {"source_id": "S1", "start_line": start, "end_line": end, "start_column": column}
        return "read_source", args, store.read(**args)

    broad, focused, later = read(1, 2), read(1, 1), read(2, 3, 10_990)
    builder = _round14_builder()
    _round14_push(builder, 1, broad)
    _round14_push(builder, 2, focused)
    before = builder.extra_snapshot_fields()
    process = builder._process_completed_step

    def fail_after_commit(**kwargs):
        process(**kwargs)
        assert builder.ingested_source_spans != before["ingested_source_spans"]
        assert builder.fine_ingested_source_spans != before["fine_ingested_source_spans"]
        raise RuntimeError("rollback after span update")

    with monkeypatch.context() as patch:
        patch.setattr(builder, "_process_completed_step", fail_after_commit)
        with pytest.raises(RuntimeError, match="rollback after span update"):
            _round14_push(builder, 3, later)
    assert builder.extra_snapshot_fields() == before
    builder.ingest_turn("tool", "", turn_meta={"step_num": 3, "tool_results_list": [
        {"tool_call_id": "s3_1", "name": "read_source", "content": later[2]},
    ]})
    assert "third passage" in round14_extractor[-1][0]
    snapshot = builder.graph.snapshot(extra=builder.extra_snapshot_fields())
    final = builder.finalize()
    for key in ("ingested_source_spans", "fine_ingested_source_spans"):
        assert final[key] == snapshot[key] != before[key]

    settings = BCGSettings(retrieval="compaction", compaction_route="prefix_graph", task_state_enabled=True)
    directory = tmp_path / "state"
    mem = BCGMemory(settings, directory, "round15", backend=object(), render_style="v1")
    mem.snapshot = snapshot
    mem._ingested_steps = 3
    mem._freeze_prefix(2)
    await mem._persist()
    mem._record_snapshot()
    logged = json.loads((directory / "graph_snapshots.jsonl").read_text())["snapshot"]
    loaded = BCGMemory(settings, directory, "round15", backend=object(), render_style="v1")
    seed = loaded._frozen_recovery_snapshot
    for key in ("ingested_source_spans", "fine_ingested_source_spans"):
        assert logged[key] == loaded.snapshot[key] == json.loads(json.dumps(snapshot[key]))
        assert seed[key] == json.loads(json.dumps(before[key]))

    replay = _round14_builder(seed)
    _round14_push(replay, 1, broad)
    assert replay.ingested_source_spans == before["ingested_source_spans"]
    assert replay.fine_ingested_source_spans == {}
    _round14_push(replay, 2, focused)
    assert replay.fine_ingested_source_spans == {"S1": [(1, 0, 14)]}
    _round14_push(replay, 3, focused, read(2, 2, 10_990), later)
    repeated, zoom, continuation = round14_extractor[-1]
    assert "DUPLICATE_ALREADY_EXTRACTED_SPAN" in repeated
    assert "x" * 10 in zoom and "third passage" in continuation


@pytest.mark.parametrize("path", ["budget_zone", "safety_valve"])
async def test_round16_ready_at_four_keeps_organizing_through_step_twelve(tmp_path, monkeypatch, path):
    from bcg.construct.unified import task_organizer

    mem, events = _round11_session(tmp_path, monkeypatch, wakeup_mode="budget_zone", catchup_debt_steps=6)

    def judge(client, model, msgs, **kwargs):
        events.judges.append(msgs[-1]["content"])
        step = int(kwargs["usage_label"].split(".")[0][1:])
        return {"decision": "fold", "fold_upto_step": 4 if step == 4 else step - 1, "reason": "Archive batch complete."}

    def organize(client, model, msgs, **kwargs):
        events.prompts.append(msgs[-1]["content"])
        return ("<task_state>\n1. **Archives**\n- Ready inputs: Archive inventory: [B4]\n"
                "- Needed inputs: None\n- Pending outputs: Write report\n</task_state>")

    monkeypatch.setattr(task_organizer, "call_responses_json", judge)
    monkeypatch.setattr(task_organizer, "call_responses_text", organize)
    initial = WindowLimits(max_input=10_000, counter=lambda ms, _: 9400 if any(m["role"] == "tool" for m in ms) else 500)
    await mem.prepare_window(_round11_history(5), [], [], initial, None)
    assert mem._prefix_folded_upto_step == mem._committed_org_fold == 4
    assert mem._committed_ts_org["inputs_all_ready"] is True
    assert not mem._is_client_committed_write_locked(expected_user_count=1)

    def count(msgs, tools):
        raw = sum(m["role"] == "tool" for m in msgs)
        if not raw:
            return 500
        if path == "safety_valve":
            return 9800 if raw > 1 else 8000
        return 37_000  # 13k remaining, inside the proactive zone but above one output budget.

    limits = WindowLimits(max_input=50_000 if path == "budget_zone" else 10_000, counter=count)
    for step in range(5, 13):
        history = _round11_history(step + 1)  # final step supplies lookahead and stays raw
        if path == "budget_zone" and step == 6:
            await mem.prewarm_prefix_graph(history)
            assert mem._ingested_steps == step and len(events.judges) == 1
            assert events.contexts[-1]["suppress_organizer"]
        projected, window = await mem.prepare_window(history, [], [], limits, None)
        assert mem._ingested_steps == step
        assert mem._committed_ts_org["inputs_all_ready"] is True
        assert events.contexts[-1]["committed_inputs_ready"] is True
        assert window.details["committed_org_fold"] == mem._committed_org_fold
        if path == "budget_zone":
            assert not events.pings and not events.contexts[-1].get("suppress_organizer")
            # With the existing two-step cooldown the Judge rechecks at steps 6, 8, 10 and 12.
            assert len(events.judges) == len(events.prompts) == 1 + (step - 4) // 2
            expected = max(4, step - step % 2 - 1)
            assert mem._prefix_folded_upto_step == mem._committed_org_fold == expected
            if step >= 6:
                assert mem._committed_ts_org["trigger"] == "proactive_recheck"
        else:
            assert mem._prefix_folded_upto_step == step
            assert mem._committed_org_fold == (4 if step < 10 else 10)
            assert len(events.judges) == 1
            assert len(events.pings) == len(events.prompts) - 1 == int(step >= 10)
            assert [m["tool_call_id"] for m in projected if m["role"] == "tool"] == [f"fetch{step + 1}"]

    if path == "safety_valve":
        ping = events.pings[0]
        assert ping["committed_org_fold"] == 4 and ping["catchup_fold_upto_step"] == 10
        assert ping["frozen_prefix_tokens"] == 500 < 0.70 * ping["input_limit_tokens"]
        assert mem._committed_ts_org["trigger"] == "safety_valve_debt_catchup"
        assert mem._committed_ts_org["memory_action"]["decision"] == "catchup_organize"
        assert all(f"TRACE_{n}." in events.prompts[-1] for n in range(5, 11))
        assert "TRACE_4." not in events.prompts[-1] and "TRACE_11." not in events.prompts[-1]


@pytest.mark.parametrize("ready", [False, True])
async def test_round16_exact_95_percent_pauses_judge_without_forcing_safety_fold(tmp_path, monkeypatch, ready):
    mem, events = _round11_session(tmp_path, monkeypatch)
    await mem._sync_graph_steps(_round11_history(5), suppress_organizer=True)
    mem._committed_ts_org = {"fold_upto_step": 4, "inputs_all_ready": ready, "user_turns_count": 1}
    mem._freeze_prefix(4)
    limits = WindowLimits(max_input=10_000, counter=lambda ms, tools: 9500 if any(m["role"] == "tool" for m in ms) else 500)
    _, window = await mem.prepare_window(_round11_history(6), [], [], limits, None)
    assert window.effective_tokens == 9500 and mem._ingested_steps == 5
    assert events.contexts[-1]["committed_inputs_ready"] is ready
    assert events.contexts[-1]["suppress_organizer"] and not events.judges and not events.prompts
    assert mem._prefix_folded_upto_step == mem._committed_org_fold == 4


@pytest.mark.parametrize("ready, labels", [
    ("Ready inputs", ("Trial enrollment", "Control group", "Unverified lead")),
    ("已就绪输入", ("试验入组人数", "对照组结果", "待核实线索")),
])
def test_round16_ready_directory_clusters_and_global_protection(ready, labels):
    from bcg.construct.unified.task_organizer import sanitize_and_parse_direct_task_state

    groups = [
        {"title": "A", "belief_ids": [13, 20, 21, 22, 50, 51, 52]},
        {"title": "B", "belief_ids": [64, 76, 88]},
    ]
    all_ids = {13, 20, 21, 22, 50, 51, 52, 64, 76, 88, 99}
    nodes = {n: {"id": n, "role": "tool", "belief": f"Finding {n}", "created_step": 1} for n in all_ids}
    # Attempt to prune every ID individually, including the interior of each range.
    prune = "\n".join(f"excluded: [B{n}] (outside time period)" for n in sorted(all_ids))
    for labeled in (False, True):
        a, b, c = (f"{label}: " if labeled else "" for label in labels)
        md = (
            "<task_state>\n1. **A**\n"
            f"- **{ready}:** {a}[B13], [B20]–[B22] (S1 inspected); {b}[B50]–[B52] (S3 inspected)\n"
            "2. **B**\n"
            f"- **{ready}:** {c}[B64] (search_snippet only); [B76] contradicts [B88]\n"
            "</task_state>"
        )
        clean, clusters, pruned = sanitize_and_parse_direct_task_state(
            f"{md}\n<pruned_beliefs>\n{prune}\n</pruned_beliefs>",
            allowed_belief_ids=all_ids, allowed_sids={"S1", "S3"}, substantive_nodes=nodes,
            carried_pruned_ids={21, 51},
        )
        assert clean == md
        assert clusters == groups
        assert pruned == [99]  # Only the uncited control is removable.





def test_single_prefix_implementation_rejects_retired_routes():
    assert GraphBuildSettings().engine == "belief_v2"
    for mode in ("bcg", "bcg_compaction"):
        assert BCGSettings.from_react_agent({"context_mode": mode}).compaction_route == "prefix_graph"
    with pytest.raises(ValueError, match="Unsupported BCG engine"):
        GraphBuildSettings(engine="legacy")
    for route in ("legacy", "semantic_targeted", "watermark", "graph_workspace", "subgraph_retrieval", "delta_stream"):
        with pytest.raises(ValueError, match="prefix_graph"):
            BCGSettings.from_react_agent({"bcg": {"compaction_route": route}})


def test_batch_uses_prefix_builder_and_preserves_native_turns(tmp_path):
    from bcg.construct._shared.loaders import iter_items
    from bcg.construct.unified.pipeline import run_item

    [item] = iter_items(
        {
            "item_id": "batch",
            "trajectory": [
                {"role": "user", "content": "Question", "user_turn_index": 0},
                {"role": "assistant", "content": "", "calls_list": [
                    {"call_id": "c1", "name": "web_search", "arguments": {"query": "Alpha"}},
                ]},
                {"role": "tool", "content": "", "step_num": 1, "tool_results_list": [
                    {"tool_call_id": "c1", "name": "web_search", "content": "[1] **Alpha**\nURL: https://a.org/"},
                ]},
            ],
        }, keep_order=True,
    )
    result = run_item(
        item, extra_meta={"label": "offline"},
        model="gpt-6-luna", client=FakeGraphOpenAI(), out_dir=tmp_path, options=GraphBuildSettings(),
    )
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["engine"] == result["engine"] == "belief_v2"
    assert saved["user_turns_count"] == saved["ingested_steps"] == 1
    assert saved["meta"]["label"] == "offline"
    assert saved["step_summaries"]["1"]
