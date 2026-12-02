"""Compare the provider's requests, not just the configured retention count."""
from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest
from agent_core.runtime.loop.compact import KeepLastNToolResultsCompactor

from frontier_agent.core.llm import LLMResponse
from frontier_agent.core.runtime import registry
from frontier_agent.core.runtime.loop.model_profile import ModelProfile
from frontier_agent.core.runtime.resources.manager import ResourceManager
from frontier_agent.core.tool import tool
from workflows.stateful_react_agent.nodes import main_agent
from workflows.stateful_react_agent.profile import load_react_profile, resolve_context_mode


def replay(node, mode, root, monkeypatch):
    """Drive a production ReAct node with reproducible parallel calls and no network."""
    batches = [(1, 2), (3, 4, 5), (6, 7), (8,), (9, 10)]

    @tool
    async def lookup(number: int) -> str:
        """Read the numbered fixture source."""
        if number == 2:
            return "OK"
        return f"https://example.org/{number}\n" + (f"Evidence {number}. " * 100)

    class Provider:
        model = "test-model"

        def __init__(self):
            self.requests = []

        async def chat(self, messages, **kwargs):
            n = len(self.requests)
            self.requests.append(copy.deepcopy(messages))
            assert [t["function"]["name"] for t in kwargs.get("tools") or ()] == ["lookup"]
            if n == len(batches):
                return LLMResponse(content="Final report.")
            return LLMResponse(
                content=f"Checking batch {n}.", reasoning_content=f"Reasoning for batch {n}.",
                tool_calls=[{"id": f"c{i}", "type": "function", "function": {
                    "name": "lookup", "arguments": json.dumps({"number": i})
                }} for i in batches[n]],
            )

    for name in ("inputs", "outputs", "workspace"):
        (root / name).mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(f"FRONTIER_AGENT_{name.upper()}_DIR", str(root / name))
    monkeypatch.setenv("SANDBOX_BACKEND", "native")
    profile = {"agent": {"context_mode": mode, "main_max_turns": 20, "thinking_in_history": True}}
    provider = Provider()
    model = ModelProfile(model_id=provider.model, provider="openai", thinking_format="reasoning_content")
    monkeypatch.setattr(node, "_resolve_llm_and_profile", lambda *a, **kw: (provider, profile, model))
    monkeypatch.setattr(node, "_tools_for_stateful_react", lambda *a: [lookup])
    saved = registry.snapshot()
    try:
        registry.clear()
        registry.register(ResourceManager, ResourceManager(provider, {"lookup": lookup}))
        result = asyncio.run(node.react_agent_node({
            "original_question": "Compare the ten sources.", "language": "en",
            "metadata": {"_trial_dir": str(root / mode)},
        }, SimpleNamespace(task_id="simple-parity")))
    finally:
        registry.restore(saved)
    assert result["final_answer"] == "Final report."
    assert len(provider.requests) == len(batches) + 1
    assert not (root / mode / "agent/bcg").exists()
    return provider.requests


def test_provider_requests_match_native_frontier_simple(tmp_path, monkeypatch):
    full = replay(main_agent, "default", tmp_path, monkeypatch)
    simple = replay(main_agent, "simple_default", tmp_path, monkeypatch)
    # Same inputs, including parallel tool IDs, arguments, and native reasoning.
    # Use AgentCore's public component directly as the independent oracle.
    native = KeepLastNToolResultsCompactor(keep_tool_result=5)
    assert simple == [native.compact(request, keep_recent=15) for request in full]
    assert simple[:3] == full[:3]  # 0, 2 and exactly 5 tool results
    assert [m for m in simple[-1] if m["role"] != "tool"] == [
        m for m in full[-1] if m["role"] != "tool"
    ]
    assert any(m.get("reasoning_content") for m in simple[-1])
    old = {m["tool_call_id"]: m for m in full[-1] if m["role"] == "tool"}
    actual = {m["tool_call_id"]: m for m in simple[-1] if m["role"] == "tool"}
    assert list(actual) == list(old) == [f"c{i}" for i in range(1, 11)]
    # Native no-spill retention does not make an already-short result longer.
    assert [key for key in old if actual[key] != old[key]] == ["c1", "c3", "c4", "c5"]
    assert "https://example.org/1" in actual["c1"]["content"]


@pytest.mark.parametrize(("name", "mode"), [
    ("simple_default", "simple_default"), ("simple", "bcg"), ("default", "bcg"),
])
def test_named_profile_does_not_repurpose_existing_aliases(name, mode):
    agent = load_react_profile(name)["agent"]
    assert resolve_context_mode(agent) == mode
    if mode == "simple_default":
        assert "bcg" not in agent
