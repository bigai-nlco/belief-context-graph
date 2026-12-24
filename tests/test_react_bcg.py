"""Offline contract tests: no model keys or running graph server required."""

from __future__ import annotations

import asyncio
import copy
import json
from itertools import pairwise
from types import SimpleNamespace

import httpx
import pytest

from frontier_agent.core.llm import LLMResponse
from frontier_agent.core.tool import tool
from workflows.stateful_react_agent.bcg.client import GraphError, HttpGraphBackend
from workflows.stateful_react_agent.bcg.messages import UnsupportedHistory, _parse_history, partition_prefix
from workflows.stateful_react_agent.bcg.prefix_graph import build_step_wire_turns
from workflows.stateful_react_agent.bcg.runtime import (
    BCGSettings,
)


def step(number, parallel=1, *, native=False):
    calls = [
        {
            "id": f"call-{number}-{i}",
            "function": {
                "name": "web_search",
                "arguments": json.dumps({"query": f"query {number}/{i}"}),
            },
            "type": "function",
        }
        for i in range(parallel)
    ]
    assistant = {"role": "assistant", "content": f"reason {number}", "tool_calls": calls}
    if native:
        assistant["content"] = [
            {
                "type": "reasoning",
                "id": f"r{number}",
                "encrypted_content": "CIPHERTEXT",
                "summary": [{"type": "summary_text", "text": "Visible summary"}],
            },
            {"type": "thinking", "thinking": "Visible thinking", "signature": "SIGNATURE"},
            {"type": "redacted_thinking", "data": "REDACTED"},
            {"type": "text", "text": f"reason {number}"},
        ]
    return [
        assistant,
        *[
            {"role": "tool", "tool_call_id": call["id"], "content": f"result {number}/{i}"}
            for i, call in enumerate(calls)
        ],
    ]


def history(count=3):
    return [
        {"role": "system", "content": "original instructions"},
        {"role": "user", "content": "Find the answer"},
        *(message for n in range(count) for message in step(n)),
    ]


class FakeGraph:
    def __init__(self):
        self.turns = {}
        self.pushes = []
        self.selections = []
        self.fail_after_commit = False
        self.empty_selection = False
        self.closed = False

    def snapshot(self, pid):
        turns = self.turns[pid]
        nodes = [
            {
                "id": index + 10,
                "belief": turn["content"],
                "confidence": 0.8,
                "source": {"turn_id": index},
            }
            for index, turn in enumerate(turns)
            if turn["role"] != "system"
        ]
        relations = [
            {
                "id": index,
                "from_id": left["id"],
                "to_id": right["id"],
                "type": "depends_on",
                "note": "recorded link",
            }
            for index, (left, right) in enumerate(pairwise(nodes[1:]))
        ]
        return {
            "problem_id": pid,
            "n_turns_ingested": len(turns),
            "engine": "belief_v2",
            "ingested_steps": max((t.get("step_num", 0) for t in turns if t["role"] == "tool"), default=0),
            "nodes": nodes,
            "relations": relations,
            "token_usage": {"total_tokens": len(turns) * 10},
        }

    async def push(self, pid, turns):
        self.pushes.append((pid, copy.deepcopy(turns)))
        self.turns.setdefault(pid, []).extend(copy.deepcopy(turns))
        if self.fail_after_commit:
            self.fail_after_commit = False
            raise GraphError("lost_ack")
        return self.snapshot(pid)

    async def get(self, pid):
        return self.snapshot(pid) if pid in self.turns else None

    async def select(self, pid, query, question, budget):
        self.selections.append((pid, query, question, budget))
        snapshot = self.snapshot(pid)
        return {
            "problem_id": pid,
            "node_ids": [] if self.empty_selection else [n["id"] for n in snapshot["nodes"][1:]],
            "relation_ids": []
            if self.empty_selection
            else [e["id"] for e in snapshot["relations"]],
        }

    async def close(self):
        self.closed = True


def test_prefix_steps_are_atomic_and_all_user_inputs_are_pinned():
    messages = history(0) + step(0, parallel=3)
    messages += [{"role": "user", "content": "Additional requirement"}]
    messages += step(1) + step(2, parallel=2)
    original = copy.deepcopy(messages)
    plan = partition_prefix(messages, 1)
    assert plan.evicted_steps == 1
    assert [m["content"] for m in plan.retained if m["role"] == "user"] == [
        "Find the answer",
        "Additional requirement",
    ]
    steps = _parse_history(messages)[0]
    turns = build_step_wire_turns(1, steps[0], steps[1])
    assert [t["role"] for t in turns] == ["assistant", "tool"]
    assert turns[1]["content"].count("<tool_result>") == 3
    assert turns[0]["content"].count("<tool_call>") == 3
    for n in (1, 2):
        assert next(m for m in plan.retained if m.get("tool_call_id") == f"call-{n}-0")
    assert messages == original
    assert "Additional requirement" in plan.question


def test_pending_parallel_step_is_never_folded():
    messages = history(0) + step(0, parallel=2)[:-1]
    plan = partition_prefix(messages, 1)
    assert plan.retained == messages
    assert plan.evicted_steps == 0
    assert plan.total_steps == 0 and plan.question == "Find the answer"


def test_provider_reasoning_remains_verbatim_but_only_readable_text_enters_graph():
    messages = history(0) + step(0, native=True) + step(1, native=True)
    plan = partition_prefix(messages, 1)
    assert plan.retained[-2:] == messages[-2:]
    assert plan.retained[-2] is messages[-2]
    wire = build_step_wire_turns(1, _parse_history(messages)[0][0], None)
    text = wire[0]["content"]
    assert "CIPHERTEXT" in json.dumps(wire[0]["native_blocks"])
    assert "Visible summary" in text and "Visible thinking" in text
    assert not any(secret in text for secret in ("CIPHERTEXT", "SIGNATURE", "REDACTED"))


def test_visible_reasoning_text_takes_priority_over_summary():
    messages = history(0) + step(0, native=True)
    messages[2]["content"][0]["content"] = [{"type": "reasoning_text", "text": "Full reasoning"}]
    text = build_step_wire_turns(1, _parse_history(messages)[0][0], None)[0]["content"]
    assert "Full reasoning" in text and "Visible summary" not in text


@pytest.mark.parametrize(
    "bad",
    [
        [{"role": "tool", "tool_call_id": "missing", "content": "orphan"}],
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "image"}}]}],
        step(0) + step(0),
        [*step(0, parallel=2)[:-1], {"role": "user", "content": "interrupt"}],
        [{"role": "assistant", "tool_calls": [{"id": "a", "name": "tool", "args": "not json"}]}],
    ],
)
def test_unsupported_history_is_not_silently_truncated(bad):
    with pytest.raises(UnsupportedHistory):
        partition_prefix(history(0) + bad, 0)


def test_http_contract_and_sanitized_errors():
    async def run():
        requests = []

        def handle(request):
            requests.append(request)
            assert request.headers["Authorization"] == "Bearer test-only"
            if request.url.path == "/turns":
                payload = json.loads(request.content)
                assert payload == [
                    {
                        "role": "user",
                        "content": "question",
                        "problem_id": "p",
                        "is_message_end": True,
                        "is_trajectory_end": False,
                    }
                ]
                return httpx.Response(200, json={"pushed": 1, "latest": {"p": {"problem_id": "p"}}})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            backend = HttpGraphBackend("http://graph.test", 3, "test-only", client=client)
            assert await backend.push("p", [{"role": "user", "content": "question"}]) == {
                "problem_id": "p"
            }
            assert await backend.get("p") is None
            await backend.close()
        assert len(requests) == 2
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(500, text="PRIVATE RESPONSE BODY"),
            )
        ) as client:
            backend = HttpGraphBackend("http://graph.test", 3, client=client)
            with pytest.raises(GraphError, match=r"^graph_request_failed$"):
                await backend.push("p", [])

    asyncio.run(run())


@pytest.mark.parametrize(
    "config",
    [
        {"recent_turns": -1},
        {"compaction_route": "unavailable"},
        {"timeout": 0},
        {"timeout": float("nan")},
        {"url": "ftp://example.com"},
        {"url": "http://user:password@example.com"},
    ],
)
def test_bad_settings_are_rejected(config):
    with pytest.raises(ValueError):
        BCGSettings.from_agent({"bcg": config})


@pytest.mark.parametrize("mode", [None, "bcg", "bcg_compaction", "bcg_compaction_all", "default", "simple_default", "benchmark_default"])
@pytest.mark.parametrize("report_tools", [False, True])
def test_production_react_node_selects_context_mode(tmp_path, monkeypatch, mode, report_tools):
    all_steps = mode == "bcg_compaction_all"
    if all_steps:
        mode = "bcg_compaction"
    # A stale retrieval env must not override prefix projection.
    monkeypatch.setenv("BCG_RETRIEVAL", "focused")
    from contextlib import nullcontext

    from benchmarks.public.reports import drb2
    from benchmarks.public.reports.models import BenchmarkTask
    from benchmarks.public.reports.runtime import ReportPolicy, report_policy
    from frontier_agent.core.runtime import registry
    from frontier_agent.core.runtime.resources.manager import ResourceManager
    from workflows.stateful_react_agent.bcg import runtime
    from workflows.stateful_react_agent.nodes import main_agent

    policy = ReportPolicy(BenchmarkTask(drb2.NAME, "smoke", "Find the answer"),
                          tmp_path / "workspace", tmp_path / "tools.jsonl") if report_tools else None
    if policy is not None:
        policy.sources.add("https://example.org/report", "\n".join(f"Recorded fact {n}." for n in range(1, 5)))

    @tool
    async def lookup(query: str) -> str:
        """Read deterministic source text, with no network or filesystem side effects."""
        return f"Recorded source: {query}"

    class Provider:
        model = "offline-model"

        def __init__(self):
            self.inputs = []

        async def chat(self, messages, **kwargs):
            self.inputs.append(copy.deepcopy(messages))
            n = len(self.inputs)
            names = [t["function"]["name"] for t in kwargs.get("tools") or []]
            assert ("bcg_recover" in names) == (mode not in ("default", "simple_default", "benchmark_default"))
            if report_tools:
                assert set(names) - {"bcg_recover"} == {
                    "web_search", "web_fetch", "read_source", "find_in_source", "run_python_code",
                }
            if n <= 4:
                return LLMResponse(
                    content=f"Checking evidence {n}",
                    tool_calls=[
                        {
                            "id": f"c{n}",
                            "type": "function",
                            "function": {
                                "name": "read_source" if report_tools else "lookup",
                                "arguments": json.dumps({"source_id": "S1", "start_line": n, "end_line": n} if report_tools else {"query": f"fact {n}"}),
                            },
                        }
                    ],
                )
            return LLMResponse(content="The answer is supported by the collected evidence.")

    for name in ("workspace", "outputs", "inputs"):
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        monkeypatch.setenv(f"FRONTIER_AGENT_{name.upper()}_DIR", str(directory))
    monkeypatch.setenv("SANDBOX_BACKEND", "native")
    provider = Provider()

    graph = FakeGraph()
    profile = {
        "agent": {
            "main_max_turns": 20,
            "reasoning_only_timeout_s": 0,
            "reasoning_only_max_tokens": 0,
            "logical_call_timeout_s": 0,
            "salvage_infra_errors": False,
        }
    }
    if mode is not None:
        profile["agent"]["context_mode"] = mode
    if mode == "benchmark_default":
        profile["agent"]["max_len"] = 65536
    if mode == "bcg_compaction":
        profile["agent"]["bcg"] = {"compaction_turns": "all" if all_steps else 3}
    if all_steps:
        from workflows.stateful_react_agent.bcg import window

        profile["agent"].update(max_len=1500, max_input_tokens=1400)
        profile["llm"] = {"max_tokens": 200}
        monkeypatch.setattr(window, "local_chat_counter", lambda _: lambda msgs, tools:
                            1000 + 100 * sum(str(m.get("content")).startswith("<belief_graph>") for m in msgs))
    if mode in ("default", "simple_default", "benchmark_default"):
        profile["agent"]["bcg"] = {"url": "not-a-graph-url"}
        def no_memory(*args, **kwargs):
            raise AssertionError("Default must not construct BCGMemory")
        monkeypatch.setattr(main_agent, "BCGMemory", no_memory)
    monkeypatch.setattr(
        main_agent, "_resolve_llm_and_profile", lambda *a, **kw: (provider, profile, None)
    )
    monkeypatch.setattr(main_agent, "_tools_for_stateful_react", lambda *a: [lookup])
    monkeypatch.setattr(runtime, "HttpGraphBackend", lambda *a: graph)
    saved = registry.snapshot()
    try:
        registry.clear()
        registry.register(ResourceManager, ResourceManager(provider, {"lookup": lookup}))
        with report_policy(policy) if policy is not None else nullcontext():
            result = asyncio.run(
                main_agent.react_agent_node(
                    {
                        "original_question": "Find the answer",
                        "language": "en",
                        "metadata": {"_trial_dir": str(tmp_path / "trial")},
                    },
                    SimpleNamespace(task_id="production-bcg-smoke"),
                )
            )
    finally:
        registry.restore(saved)
    assert result["answer_status"] == "complete"
    assert result["tool_calls_count"] == 4
    assert len(result["session_messages"]) == 11
    assert len(provider.inputs) == 5
    assert result["context_mode"] == (mode or "bcg")
    # Report tools must not add an execution-state block or stagnation reminder
    # to either context mode's model request.
    assert "<research_execution_state>" not in str(provider.inputs)
    assert "consecutive tool-result rounds" not in str(provider.inputs)
    assert "<research_execution_state>" not in str(result["session_messages"])
    assert "<research_execution_state>" not in str(graph.pushes)
    assert not (tmp_path / "research_context.jsonl").exists()
    if report_tools:
        assert "READ-ONLY approved source text" in str(provider.inputs[0][:2])
        assert "pip install" not in provider.inputs[0][0]["content"]
        assert {e["tool"] for e in policy.trace} == {"read_source"}
    if mode in ("default", "simple_default", "benchmark_default"):
        assert [len(request) for request in provider.inputs] == [2, 4, 6, 8, 10]
        for request in provider.inputs:
            assert request[0]["role"] == "system"
            assert request[0] == provider.inputs[0][0]
            assert request[1] == {"role": "user", "content": "Find the answer"}
            assert "<belief_graph>" not in str(request)
            assert "<context_blocks_guide>" not in str(request)
        for number in range(1, 5):
            assert any(m.get("tool_call_id") == f"c{number}" for m in provider.inputs[-1])
        assert not (tmp_path / "trial/agent/bcg").exists()
        assert not graph.pushes and not graph.selections and not graph.closed
        assert result["bcg"] == {} and result["bcg_graph_usage_online"] == {}
        return
    # With four steps and no organizer decision, all raw tool pairs remain visible.
    assert result["bcg"]["fallback"] is None
    assert result["bcg"]["retrieval_strategy"] == "compaction"
    assert result["bcg"]["evicted_steps"] == 0
    assert all(any(msg.get("tool_call_id") == f"c{i}" for msg in provider.inputs[-1]) for i in range(1, 5))
    assert not graph.selections
    checkpoint = json.loads((tmp_path / "trial/agent/bcg/state.json").read_text())
    assert checkpoint["snapshot"]["ingested_steps"] == 3
    assert graph.closed


@pytest.mark.parametrize("mode", ["hybrid", "", None, [], True])
def test_invalid_context_modes_fail_explicitly(mode):
    from workflows.stateful_react_agent.profile import resolve_context_mode
    with pytest.raises(ValueError, match="context_mode"):
        resolve_context_mode({"context_mode": mode})
