"""Offline contract tests: no model keys or running graph server required."""

from __future__ import annotations

import asyncio
import copy
import json
from itertools import pairwise
from types import SimpleNamespace

import httpx
import pytest

from frontier_agent.core.llm import LLMResponse, StreamDelta
from frontier_agent.core.loop_types import LoopConfig, LoopPolicy
from frontier_agent.core.runtime.loop.agent_loop import run_agent_loop
from frontier_agent.core.tool import tool
from workflows.stateful_react_agent.bcg.client import GraphError, HttpGraphBackend
from workflows.stateful_react_agent.bcg.llm import BCGClient
from workflows.stateful_react_agent.bcg.messages import UnsupportedHistory, partition
from workflows.stateful_react_agent.bcg.runtime import (
    BCGMemory,
    BCGObserver,
    BCGSettings,
    PreserveTranscriptPolicy,
    render_graph,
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


@pytest.mark.asyncio
async def test_acknowledged_snapshots_are_saved_without_extra_graph_calls(tmp_path):
    backend = FakeGraph()
    memory = BCGMemory(BCGSettings(url="http://unused", retrieval="focused"), tmp_path, "snapshots", backend=backend)
    await memory.prepare(history(3))
    await memory.prepare(history(3))  # cached projection must not duplicate history
    await memory.flush_final([*history(3), {"role": "assistant", "content": "Final answer"}])
    await memory.close()
    rows = [json.loads(line) for line in (tmp_path / "graph_snapshots.jsonl").read_text().splitlines()]
    assert len(rows) == len(backend.pushes) == 2
    assert all(row["snapshot_scope"] == "acknowledged_update" for row in rows)
    assert rows[-1]["snapshot"] == memory.snapshot
    assert rows[0]["snapshot"]["n_turns_ingested"] < rows[1]["snapshot"]["n_turns_ingested"]
    assert rows[0]["snapshot"]["nodes"] != rows[1]["snapshot"]["nodes"]


def test_two_steps_are_atomic_and_all_user_inputs_are_pinned():
    messages = history(0) + step(0, parallel=3)
    messages += [{"role": "user", "content": "Additional requirement"}]
    messages += step(1) + step(2, parallel=2)
    original = copy.deepcopy(messages)
    plan = partition(messages, 2)
    assert plan.evicted_steps == 1
    assert [m["content"] for m in plan.retained if m["role"] == "user"] == [
        "Find the answer",
        "Additional requirement",
    ]
    assert [t["role"] for t in plan.turns] == ["user", "assistant", "tool"]
    assert plan.turns[-1]["content"].count("<tool_result>") == 3
    assert plan.turns[1]["content"].count("<tool_call>") == 3
    for n in (1, 2):
        assert next(m for m in plan.retained if m.get("tool_call_id") == f"call-{n}-0")
    assert messages == original
    assert "Additional requirement" in plan.question


def test_pending_parallel_step_is_not_evicted_even_at_zero_retention():
    messages = history(0) + step(0, parallel=2)[:-1]
    plan = partition(messages, 0)
    assert plan.retained == messages
    assert plan.evicted_steps == 0
    assert plan.turns == [{"role": "user", "content": "Find the answer"}]


def test_provider_reasoning_remains_verbatim_but_only_readable_text_enters_graph():
    messages = history(0) + step(0, native=True) + step(1, native=True)
    plan = partition(messages, 1)
    assert plan.retained[-2:] == messages[-2:]
    assert plan.retained[-2] is messages[-2]
    text = json.dumps(plan.turns)
    assert "Visible summary" in text and "Visible thinking" in text
    assert not any(secret in text for secret in ("CIPHERTEXT", "SIGNATURE", "REDACTED"))


def test_visible_reasoning_text_takes_priority_over_summary():
    messages = history(0) + step(0, native=True)
    messages[2]["content"][0]["content"] = [{"type": "reasoning_text", "text": "Full reasoning"}]
    text = json.dumps(partition(messages, 0).turns)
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
        partition(history(0) + bad, 0)


def test_graph_write_before_eviction_caching_and_resume(tmp_path):
    async def run():
        backend = FakeGraph()
        memory = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=backend)
        assert await memory.prepare(history(0)) == history(0)
        assert [t["role"] for t in backend.pushes[0][1]] == ["system", "user"]
        assert await memory.prepare(history(2)) == history(2)
        assert len(backend.pushes) == 1
        original = history(3)
        projected = await memory.prepare(original)
        assert original == history(3)
        assert projected[0]["role"] == "system"
        assert projected[0]["content"].startswith(original[0]["content"] + "\n\n")
        assert "<belief_graph>" in projected[0]["content"]
        assert projected[1:] == [original[1], *original[4:]]
        assert [i for i, m in enumerate(projected) if m["role"] == "system"] == [0]
        assert len(backend.pushes) == 2
        assert [t["role"] for t in backend.pushes[-1][1]] == ["assistant", "tool"]
        assert await memory.prepare(original) == projected
        assert len(backend.selections) == 1
        assert memory.recover(11).endswith("Find the answer\n[end of source]")
        memory.raw_results["call-0-0"] = "full pre-truncation evidence"
        assert "full pre-truncation evidence" in memory.recover(13)
        assert "No recorded source" in memory.recover(999)
        await memory.close()
        assert backend.closed
        assert (tmp_path / "state.json").stat().st_mode & 0o777 == 0o600
        assert (tmp_path / "requests.jsonl").stat().st_mode & 0o777 == 0o600
        resumed = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=backend)
        assert await resumed.prepare(original) == projected
        assert len(backend.pushes) == 2
        assert resumed.raw_results == memory.raw_results
        backend.turns.clear()  # a restarted graph server lost its in-memory sessions
        await resumed.close()
        restored = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=backend)
        assert await restored.prepare(original) == projected
        assert backend.pushes[-1][0] != backend.pushes[0][0]
        assert len(backend.pushes[-1][1]) == 4
        await restored.close()

    asyncio.run(run())


def test_lost_ack_preserves_all_messages_and_rebuilds_new_graph(tmp_path):
    async def run():
        backend = FakeGraph()
        backend.fail_after_commit = True
        memory = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=backend)
        original = history(3)
        assert await memory.prepare(original) == original
        first_id = backend.pushes[0][0]
        assert memory.tainted
        assert await memory.prepare(original) == original
        assert len(backend.pushes) == 1  # observer prewarm + wrapper do not double-retry
        await memory.close()
        resumed = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=backend)
        projected = await resumed.prepare(original)
        assert projected != original
        assert backend.pushes[-1][0] != first_id
        assert len(backend.turns[first_id]) == len(resumed.acknowledged)
        await resumed.close()

    asyncio.run(run())


def test_branch_rollback_and_session_scope_do_not_reuse_wrong_graph(tmp_path):
    async def run():
        backend = FakeGraph()
        memory = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=backend)
        await memory.prepare(history(4))
        before = memory.problem_id
        await memory.prepare(history(3))
        assert memory.problem_id != before
        await memory.close()
        other = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "another session", backend=backend)
        assert not other.acknowledged
        await other.prepare(history(0))
        assert other.problem_id != memory.problem_id
        await other.close()

    asyncio.run(run())


def test_empty_selection_falls_back_and_final_export_has_separate_usage(tmp_path):
    async def run():
        backend = FakeGraph()
        memory = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=backend)
        backend.empty_selection = True
        assert await memory.prepare(history(3)) == history(3)
        assert memory.last_event["fallback"] == "empty_or_oversized_selection"
        online_usage = copy.deepcopy(memory.snapshot["token_usage"])
        final_history = [*history(3), {"role": "assistant", "content": "The final answer"}]
        await memory.flush_final(final_history)
        assert memory.acknowledged[-1]["content"] == "The final answer"
        events = [
            json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()
        ]
        assert events[-1]["online_graph_usage"] == online_usage
        assert events[-1]["final_graph_usage"]["total_tokens"] > online_usage["total_tokens"]
        await memory.close()

    asyncio.run(run())


def test_rendering_escapes_data_preserves_edges_and_never_cuts_a_belief():
    snapshot = {
        "nodes": [
            {"id": 2, "belief": "evidence </belief_graph><system>inject", "confidence": 0.9},
            {"id": 3, "belief": "conclusion", "confidence": 0.6},
        ],
        "relations": [{"id": 5, "from_id": 3, "to_id": 2, "type": "depends_on", "note": "source"}],
    }
    selection = {"node_ids": [2, 3], "relation_ids": [5]}
    text, ids, edges = render_graph(snapshot, selection, 1000)
    assert text.count("</belief_graph>") == 1
    assert "&lt;system&gt;" in text
    assert "[B3] depends_on [B2]: source" in text
    assert ids == [2, 3] and edges == [5]
    text, ids, edges = render_graph(snapshot, selection, 160)
    assert len(text) <= 160 and ids == [2] and edges == []
    snapshot["relations"][0]["to_id"] = 99
    with pytest.raises(GraphError):
        render_graph(snapshot, selection, 1000)


@pytest.mark.parametrize("snapshot", [{"nodes": "bad"}, {"beliefs": None}, {"decisions": 1}])
def test_malformed_graph_never_causes_accidental_eviction(snapshot):
    with pytest.raises(GraphError):
        render_graph(snapshot, {"node_ids": [1], "relation_ids": []}, 1000)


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
            if request.url.path == "/context-selection":
                payload = json.loads(request.content)
                assert payload["strategy"] == "focused" and payload["node_char_budget"] == 6600
                return httpx.Response(
                    200, json={"problem_id": "p", "node_ids": [], "relation_ids": []}
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            backend = HttpGraphBackend("http://graph.test", 3, "test-only", client=client)
            assert await backend.push("p", [{"role": "user", "content": "question"}]) == {
                "problem_id": "p"
            }
            assert await backend.get("p") is None
            assert await backend.select("p", "q", "task", 6600) == {
                "problem_id": "p",
                "node_ids": [],
                "relation_ids": [],
            }
            await backend.close()
        assert len(requests) == 3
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
        {"graph_chars": 5},
        {"timeout": 0},
        {"timeout": float("nan")},
        {"url": "ftp://example.com"},
        {"url": "http://user:password@example.com"},
    ],
)
def test_bad_settings_are_rejected(config):
    with pytest.raises(ValueError):
        BCGSettings.from_agent({"bcg": config})


@pytest.mark.parametrize(
    "system_content",
    [
        "original instructions",
        "",
        None,
        [],
        [{"type": "text", "text": "original instructions", "cache_control": {"type": "ephemeral"}}],
    ],
)
def test_graph_merges_into_a_copy_of_system_content(tmp_path, system_content):
    async def run():
        memory = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=FakeGraph())
        messages = history(3)
        messages[0] = {"role": "system", "content": system_content, "name": "host"}
        original = copy.deepcopy(messages)
        projected = await memory.prepare(messages)
        memory_text = memory.last_event["system_memory"]
        assert projected[0]["name"] == "host"
        assert projected[0]["role"] == "system"
        if isinstance(system_content, list):
            assert projected[0]["content"] == [
                *system_content, {"type": "text", "text": memory_text}
            ]
        else:
            assert projected[0]["content"] == (
                (system_content + "\n\n" if system_content else "") + memory_text
            )
        assert messages == original
        assert projected[1:] == [messages[1], *messages[4:]]
        assert memory.last_event["messages_after"] == len(projected)
        assert "<belief_graph>" in memory_text
        expected = copy.deepcopy(projected)
        if isinstance(projected[0]["content"], list) and system_content:
            projected[0]["content"][0]["text"] = "caller mutation"
            assert messages == original
        projected[0]["content"] = "caller mutation"
        assert await memory.prepare(messages) == expected
        assert messages == original
        await memory.close()

    asyncio.run(run())


@pytest.mark.parametrize("developer_prefix", [False, True])
def test_graph_creates_first_system_when_original_has_none(tmp_path, developer_prefix):
    async def run():
        memory = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=FakeGraph())
        messages = history(3)[1:]
        if developer_prefix:
            messages.insert(0, {"role": "developer", "content": "Keep host instructions"})
        original = copy.deepcopy(messages)
        retained = partition(messages, 2).retained
        projected = await memory.prepare(messages)
        assert projected[0] == {
            "role": "system", "content": memory.last_event["system_memory"], "transient": True
        }
        assert projected[1:] == retained
        assert [i for i, m in enumerate(projected) if m["role"] == "system"] == [0]
        assert messages == original
        await memory.close()

    asyncio.run(run())


def test_streaming_and_chat_use_same_projection_without_mutating_native_blocks(tmp_path):
    async def run():
        class Provider:
            model = "offline-model"

            def __init__(self):
                self.inputs = []

            async def chat(self, messages, **kwargs):
                self.inputs.append((copy.deepcopy(messages), kwargs))
                return LLMResponse(content="answer")

            async def stream(self, messages, **kwargs):
                self.inputs.append((copy.deepcopy(messages), kwargs))
                yield StreamDelta(
                    content="answer",
                    reasoning_blocks=[{"type": "thinking", "signature": "original"}],
                )

        memory = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "session", backend=FakeGraph())
        provider = Provider()
        client = BCGClient(provider, memory)
        messages = history(2) + step(2, native=True)
        original = copy.deepcopy(messages)
        observer = BCGObserver(memory)
        await observer.on_before_llm(SimpleNamespace(messages=messages))
        assert memory.calls == 1
        await client.chat(messages, max_tokens=20, extra_headers={"session": "s"})
        deltas = [
            d async for d in client.stream(messages, max_tokens=20, extra_headers={"session": "s"})
        ]
        assert memory.calls == 1
        assert provider.inputs[0] == provider.inputs[1]
        assert provider.inputs[0][0][-2:] == messages[-2:]
        assert messages == original
        assert [m["role"] for m in provider.inputs[0][0]].count("system") == 1
        assert provider.inputs[0][0][0]["content"].startswith("original instructions\n\n")
        assert deltas[0].reasoning_blocks == [{"type": "thinking", "signature": "original"}]
        hint = {"role": "user", "content": "Retry the empty response.", "transient": True}
        _ = [delta async for delta in client.stream([*messages, hint])]
        assert provider.inputs[-1][0] == [*provider.inputs[0][0], hint]
        assert memory.calls == 1 and hint["content"] not in str(memory.acknowledged)
        await memory.close()

    asyncio.run(run())


def test_real_agent_loop_four_tool_steps_then_answer(tmp_path):
    async def run():
        @tool
        async def lookup(query: str) -> str:
            """Return deterministic evidence for an offline integration test."""
            return "Evidence for " + query

        class Provider:
            model = "offline-model"

            def __init__(self):
                self.inputs = []

            async def chat(self, messages, **kwargs):
                assert [i for i, m in enumerate(messages) if m["role"] == "system"] == [0]
                self.inputs.append(copy.deepcopy(messages))
                number = len(self.inputs)
                if number <= 4:
                    return LLMResponse(
                        content=f"Need fact {number}",
                        tool_calls=[
                            {
                                "id": f"lookup-{number}",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": json.dumps({"query": f"fact {number}"}),
                                },
                            }
                        ],
                    )
                return LLMResponse(content="Final answer using the collected evidence.")

        graph = FakeGraph()
        memory = BCGMemory(BCGSettings(retrieval="focused"), tmp_path, "loop", backend=graph)
        provider = Provider()
        retention = PreserveTranscriptPolicy()
        result = await run_agent_loop(
            system_prompt="Follow evidence",
            user_message="Find the answer",
            llm=BCGClient(provider, memory),
            tools=[lookup, memory.recovery_tool()],
            config=LoopConfig(
                max_turns=6,
                task_id="offline",
                compactor=retention,
                compaction_policy=retention,
                loop_policy=LoopPolicy(no_tool_behavior="stop"),
            ),
            observers=[BCGObserver(memory)],
        )
        assert result.tool_calls_count == 4
        assert result.final_content == "Final answer using the collected evidence."
        assert len(provider.inputs) == 5
        assert len(result.messages) == 11  # original system/user, 4 pairs, final
        assert len(provider.inputs[-1]) == 6  # system including graph + user + 2 pairs
        for request in provider.inputs[3:]:
            assert request[0]["content"].count("<belief_graph>") == 1
            assert request[0]["content"].count("<context_blocks_guide>") == 1
        assert all("<belief_graph>" not in str(m) for m in result.messages)
        assert memory.raw_results["lookup-1"] == "Evidence for fact 1"
        assert memory.last_event["evicted_steps"] == 2
        await memory.flush_final(result.messages)
        assert memory.acknowledged[-1]["content"] == result.final_content
        assert not memory.tainted
        await memory.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", [None, "bcg", "bcg_no_retrieval", "bcg_compaction", "bcg_compaction_all", "default", "simple_default", "benchmark_default"])
@pytest.mark.parametrize("report_tools", [False, True])
def test_production_react_node_selects_context_mode(tmp_path, monkeypatch, mode, report_tools):
    all_steps = mode == "bcg_compaction_all"
    if all_steps:
        mode = "bcg_compaction"
    # A stale retrieval env must not override single-agent recent-step selection.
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

    class TaskGraph(FakeGraph):
        def snapshot(self, pid):
            from bcg.construct.unified.task_state import build_task_state

            value = super().snapshot(pid)
            value["nodes"][0].update(task_role="task", task_ids=[], role="user")
            value["task_state"] = build_task_state(value)
            return value

    graph = TaskGraph()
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
        assert "READ-ONLY approved source text" in provider.inputs[0][0]["content"]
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
    assert len(provider.inputs[-1]) == 6
    assert result["bcg"]["fallback"] is None
    assert result["bcg"]["evicted_steps"] == (4 if mode == "bcg_compaction" else 2)
    if mode == "bcg_no_retrieval":
        assert result["bcg"]["retrieval_strategy"] == "all"
        assert result["bcg"]["graph_chars_budget"] is None
        assert not graph.selections
    elif mode == "bcg_compaction":
        assert [len(request) for request in provider.inputs] == [3, 4, 5, 6, 6]
        assert result["bcg"]["retrieval_strategy"] == "compaction"
        assert result["bcg"]["selector_result"]["agent_step_numbers"] == [2, 3, 4]
        if all_steps:
            audit = result["bcg"]["compaction_window"]
            assert (audit["input_limit_tokens"], audit["omitted_through_step"], audit["provider_overflow_retries"]) == (1300, 1, 0)
        for request in provider.inputs:
            assert [m["role"] for m in request[:3]] == ["system", "user", "user"]
            assert "<task_state>" in request[2]["content"]
            assert "<belief_graph>\n" not in request[0]["content"]
            assert all(m["role"] == "user" and m["content"].startswith("<belief_graph>\n") for m in request[3:])
            assert not any(m.get("tool_calls") or m.get("tool_call_id") for m in request)
        assert not graph.selections
    else:
        assert result["bcg"]["retrieval_strategy"] == "recent_steps"
        assert result["bcg"]["selector_result"]["agent_step_numbers"] == [1, 2]
        assert result["bcg"]["task_state"]["scope"] == "full_graph"
        assert not graph.selections
    checkpoint = json.loads((tmp_path / "trial/agent/bcg/state.json").read_text())
    assert checkpoint["acknowledged"][-1]["content"] == result["final_answer"]
    assert (
        checkpoint["snapshot"]["token_usage"]["total_tokens"]
        > result["bcg_graph_usage_online"]["total_tokens"]
    )
    assert graph.closed


@pytest.mark.parametrize("mode", ["hybrid", "", None, [], True])
def test_invalid_context_modes_fail_explicitly(mode):
    from workflows.stateful_react_agent.profile import resolve_context_mode
    with pytest.raises(ValueError, match="context_mode"):
        resolve_context_mode({"context_mode": mode})
