"""Exercise FrontierAgent benchmark compaction at the provider-message boundary."""
import asyncio
import copy
import json
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
from agent_core.runtime.loop import context_budget
from agent_core.runtime.loop.compact import estimate_tokens

from benchmarks.public.runner.run_reports import collect_usage
from frontier_agent.core.llm import LLMResponse
from frontier_agent.core.runtime import registry
from frontier_agent.core.runtime.loop.model_profile import ModelProfile
from frontier_agent.core.runtime.resources.manager import ResourceManager
from frontier_agent.core.tool import tool
from workflows.stateful_react_agent.nodes import main_agent
from workflows.stateful_react_agent.profile import load_react_profile

UPSTREAM = "2251856f88a4fbbfe0dcaa6a3a54e8dc1d2bcdc7"
WINDOWS = {"below_threshold": 131072, "old_tools": 6800, "old_dialogue": 8500}
QUESTION = "Compare the sources and write a final report."
SUMMARY = "Source 1 supports the first finding; check the remaining sources."


def replay(node, scenario, root, mp, mode="benchmark_default"):
    # The same deterministic tokenizer for both kernel runs. No downloads,
    # changing tokenizers mid-replay, external tools or paid model calls.
    mp.setattr(context_budget, "_get_tokenizer", lambda: None)
    mp.delenv("AGENT_COMPACTION_TRIGGER_RATIO", raising=False)
    mp.setenv("SANDBOX_BACKEND", "native")
    for name in ("inputs", "outputs", "workspace"):
        mount = (root if mode == "benchmark_default" else root.parent / "paired-sandbox") / name
        mount.mkdir(parents=True, exist_ok=True)
        mp.setenv(f"FRONTIER_AGENT_{name.upper()}_DIR", str(mount))
    events = []
    bodies = {}
    steps = 17

    @tool
    async def lookup(source: str) -> str:
        """Retrieve one uniquely numbered source."""
        body = f"https://example.org/{source}\n" + (
            f"Observation from source {source}. " * (3 if scenario == "old_dialogue" else 65)
        )
        bodies[source] = body
        return body

    class Provider:
        model = "fixture-model"
        turn = 0

        async def chat(self, messages, **kwargs):
            tools = kwargs.get("tools") or []
            usage = {"prompt_tokens": estimate_tokens(messages), "completion_tokens": 12}
            events.append(("agent" if tools else "summary", copy.deepcopy(messages), copy.deepcopy(tools), usage))
            if not tools:
                if mode == "quest":
                    assert [m["role"] for m in messages] == ["system", "user"]
                    state = {"version": "dr_state", "search_queries": [], "visited_sources": [],
                             "information_state": {"trusted": [], "untrusted": [], "uncertain": []}}
                    return LLMResponse(content=json.dumps(state), usage=usage)
                assert len(messages) == 1 and messages[0]["role"] == "user"
                return LLMResponse(content=SUMMARY, usage=usage)
            self.turn += 1
            if self.turn == steps:
                return LLMResponse(content="Final report.", usage=usage)
            keys = [f"{self.turn}-{i}" for i in range(2 if self.turn == 3 else 1)]
            reasoning = f"Reasoning about source {self.turn}."
            claim = f"Finding {self.turn} supports inference {self.turn + 1}. "
            return LLMResponse(
                content=claim * (60 if scenario == "old_dialogue" else 1),
                reasoning_content=reasoning,
                tool_calls=[{"id": f"call-{key}", "type": "function", "function": {
                    "name": "lookup", "arguments": json.dumps({"source": key}),
                }} for key in keys],
                usage=usage,
            )

    llm = Provider()
    window = WINDOWS[scenario] if mode == "benchmark_default" else 65536
    profile = {"agent": {"context_mode": mode,
                         "max_len": window, "max_input_tokens": int(window * .94),
                         "thinking_in_history": True, "main_max_turns": 50}}
    if mode == "benchmark_default":
        profile["agent"]["context_compaction"] = "tiered"
    elif mode == "quest":
        profile["agent"]["quest_threshold_tokens"] = 3200
    model = ModelProfile(model_id=llm.model, provider="openai", thinking_format="reasoning_content")
    mp.setattr(node, "_resolve_llm_and_profile", lambda *a, **kw: (llm, profile, model))
    mp.setattr(node, "_tools_for_stateful_react", lambda *a: [lookup])
    saved = registry.snapshot()
    try:
        registry.clear()
        registry.register(ResourceManager, ResourceManager(llm, {"lookup": lookup}))
        result = asyncio.run(node.react_agent_node({
            "original_question": QUESTION, "language": "en", "metadata": {"_trial_dir": str(root / "trial")},
        }, SimpleNamespace(task_id="benchmark-parity")))
    finally:
        registry.restore(saved)
    assert result["final_answer"] == "Final report."
    assert llm.turn == steps and not (root / "trial/agent/bcg").exists()
    return events, bodies


def test_quest_paired_context_ablation(tmp_path, monkeypatch):
    default, _ = replay(main_agent, "old_dialogue", tmp_path / "default", monkeypatch, mode="default")
    quest, _ = replay(main_agent, "old_dialogue", tmp_path / "quest", monkeypatch, mode="quest")
    research = [x for x in quest if x[0] == "agent"]
    auxiliary = [x for x in quest if x[0] == "summary"]
    assert len(default) == len(research) == 17 and auxiliary
    assert default[0][1:3] == research[0][1:3]  # exact system, question, and tool schemas
    assert all(x[2] == default[0][2] for x in research)
    assert any(len(x[1]) == 2 and "RESEARCH STATE SUMMARY" in x[1][1]["content"] for x in research[1:])
    assert all("RESEARCH STATE SUMMARY" not in str(x[1]) for x in default)
    assert all(not x[2] and "tool_call_id" in x[1][1]["content"] for x in auxiliary)
    totals = collect_usage(tmp_path / "quest/trial", mode="quest")
    assert totals["quest_condenser_calls"] == totals["quest_state_updates"] == len(auxiliary)
    assert totals["agent_model_calls"] == len(research) and totals["graph"]["total_tokens"] == 0
    assert totals["combined"]["total_tokens"] == sum(x[3]["prompt_tokens"] + x[3]["completion_tokens"] for x in quest)


@pytest.mark.parametrize("scenario", WINDOWS)
def test_benchmark_default_provider_history_and_usage(tmp_path, monkeypatch, scenario):
    events, originals = replay(main_agent, scenario, tmp_path, monkeypatch)
    requests = [messages for kind, messages, _, _ in events if kind == "agent"]
    summaries = [usage for kind, _, _, usage in events if kind == "summary"]
    assert all(m[:2] == requests[0] for m in requests)
    assert requests[0][1] == {"role": "user", "content": QUESTION}
    assert any(m.get("reasoning_content") for m in requests[-1])
    assert any(m.get("tool_call_id") == "call-3-1" for m in requests[3])
    changed = {m["tool_call_id"] for messages in requests for m in messages if m["role"] == "tool"
               and m["content"] != originals[m["tool_call_id"].removeprefix("call-")]}
    if scenario == "old_dialogue":
        assert summaries and any(SUMMARY in m["content"] for m in requests[-1] if m["role"] == "user")
    else:
        assert not summaries
        assert bool(changed) == (scenario == "old_tools")
        assert len([m for m in requests[-1] if m["role"] == "tool"]) == len(originals)
        # Native tier 1 leaves the most recent five results unshortened.
        assert not changed.intersection(f"call-{n}-0" for n in range(12, 17))
    totals = collect_usage(tmp_path / "trial", mode="benchmark_default")
    assert totals["agent_model_calls"] == len(requests)
    assert totals["compaction_summary_calls"] == len(summaries)
    assert totals["compaction_summary_usage"]["input_tokens"] == sum(u["prompt_tokens"] for u in summaries)
    assert totals["agent"]["input_tokens"] == sum(e[-1]["prompt_tokens"] for e in events)
    assert totals["agent"]["output_tokens"] == 12 * len(events)
    assert totals["combined"] == totals["agent"] and totals["graph"]["total_tokens"] == 0


@pytest.mark.parametrize("scenario", WINDOWS)
def test_pinned_upstream_benchmark_replay(tmp_path, monkeypatch, scenario):
    """Optional golden oracle: set FRONTIERAGENT_GIT_DIR to a local upstream archive."""
    archive = os.environ.get("FRONTIERAGENT_GIT_DIR")
    if not archive:
        pytest.skip("Set FRONTIERAGENT_GIT_DIR for exact archived-upstream comparison")
    path = "workflows/stateful_react_agent/nodes/main_agent.py"
    source = subprocess.check_output(["git", "--git-dir", archive, "show", f"{UPSTREAM}:{path}"])
    upstream = ModuleType("upstream_react_for_parity")
    upstream.__file__ = str(main_agent.__file__)
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    exec(compile(source, f"{UPSTREAM}:{path}", "exec"), upstream.__dict__)
    expected, _ = replay(upstream, scenario, tmp_path, monkeypatch)
    actual, _ = replay(main_agent, scenario, tmp_path, monkeypatch)
    # Includes all roles, reasoning, parallel call IDs/arguments/results,
    # tool schemas and every auxiliary summary prompt, not only final answers.
    assert actual == expected


def test_named_profile_and_explicit_model_window(monkeypatch):
    monkeypatch.setenv("OPENAI_CONTEXT_WINDOW", "262144")
    monkeypatch.setenv("COMPACTION_SPILL", "false")
    stock = load_react_profile("benchmark_default")["agent"]
    assert stock["context_mode"] == "benchmark_default" and stock["context_compaction"] == "tiered"
    assert "bcg" not in stock and stock["thinking_in_history"] is True
    assert int(stock["max_len"]) == 262144 and stock["tier1_keep_tool_result"] == stock["keep_recent_turns"] == 5
    assert "context_mode" not in load_react_profile("benchmark")["agent"]
    local = load_react_profile("inline", inline={"agent": {"context_mode": "benchmark_default", "max_len": 65536}})
    assert local["agent"]["max_len"] == 65536
