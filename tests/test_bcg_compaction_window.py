"""Oldest-first request-only eviction: real graph projection, no model/network calls."""
import copy
import json
from types import SimpleNamespace

import pytest

from tests.test_bcg_compaction import settings
from tests.test_bcg_recent_steps import TaskGraph
from tests.test_react_bcg import history, step
from workflows.stateful_react_agent.bcg import window as win
from workflows.stateful_react_agent.bcg.llm import BCGClient
from workflows.stateful_react_agent.bcg.runtime import BCGMemory, BCGObserver


class Provider:
    model = "fixture"

    def __init__(self, check=lambda messages: None, *, partial=False):
        self.sent = []
        self.check = check
        self.partial = partial

    async def chat(self, messages, **kwargs):
        self.sent.append(copy.deepcopy(messages))
        self.check(messages)
        return "answer"

    async def stream(self, messages, **kwargs):
        self.sent.append(copy.deepcopy(messages))
        if self.partial:
            yield "first delta"
        self.check(messages)
        yield "answer"


def nblocks(messages):
    return sum(str(m.get("content", "")).startswith("<belief_graph>") for m in messages)


def memory(path, backend, count="all", **kwargs):
    return BCGMemory(settings(compaction_turns=count, **kwargs), path, "scope", backend=backend, render_style="v1")


def test_local_counter_only_for_matching_deployment_and_uses_wire_template(tmp_path, monkeypatch):
    monkeypatch.setattr(win.Path, "home", lambda: tmp_path)
    route = {"model": "Qwen3.5-9B", "base_url": "http://127.0.0.1:8001/v1",
             "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    assert win.local_chat_counter(route) is None
    path = tmp_path / "PLM/Qwen3.5-9B"
    path.mkdir(parents=True)
    (path / "tokenizer.json").touch()
    assert win.local_chat_counter({**route, "base_url": "https://llm.example/v1"}) is None
    assert win.local_chat_counter({**route, "model": "other"}) is None
    count = win.local_chat_counter(route)
    messages = [{"role": "user", "content": "task"}]
    tools = [{"type": "function", "function": {"name": "search"}}]
    def template(sent, **kwargs):
        assert sent == messages
        assert kwargs == dict(tools=tools, tokenize=True, return_dict=False,
                              add_generation_prompt=True, enable_thinking=False)
        return [1, 2, 3]
    monkeypatch.setattr(win, "_tokenizer", lambda p: SimpleNamespace(apply_chat_template=template))
    assert count(messages, tools) == 3
    # An unavailable local tokenizer falls back to estimates, without a network call.
    monkeypatch.setattr(win, "_tokenizer", lambda p: None)
    assert count(messages, tools) is None


@pytest.mark.asyncio
async def test_exact_counter_overrides_estimate_at_equality_and_when_over(tmp_path):
    mem = memory(tmp_path, TaskGraph(), compaction_task_state_filter=True)
    model, raw = Provider(), history(8)
    # A deterministic stand-in counts framing, schemas and graph turns differently
    # from the generic estimator. This also exercises the optional TSG filter.
    def count(messages, tools):
        return 500 + 100 * nblocks(messages) + 10 * len(tools or [])
    first = BCGClient(model, mem, limits=win.WindowLimits(max_input=10000, counter=count))
    await first.chat(raw)
    original = [b["agent_step"] for b in mem.last_event["compacted_messages"]]
    assert len(original) > 2
    cap = count(model.sent[0], None) - 100
    limited = BCGClient(model, mem, limits=win.WindowLimits(max_input=cap, counter=count))
    await limited.chat(raw)
    audit = mem.last_event["compaction_window"]
    assert audit["token_counter"] == "local_chat_template" and audit["estimated_input_tokens"] == cap
    assert [b["agent_step"] for b in mem.last_event["compacted_messages"]] == original[1:]
    await limited.chat(raw)
    assert model.sent[-1] == model.sent[-2]  # The exact fit does not evict again.


@pytest.mark.asyncio
async def test_budget_keeps_longest_suffix_and_internal_edges_no_reingestion(tmp_path, monkeypatch):
    # Freeze the estimator so eligibility at the exact input boundary is reproducible.
    monkeypatch.setattr(win, "estimate_message_tokens", lambda m: len(m["content"]) + 4)
    monkeypatch.setattr(win, "estimate_text_tokens", len)
    backend = TaskGraph()
    mem = memory(tmp_path, backend)
    second_user = {"role": "user", "content": "Verify this separately, too."}
    raw = [*history(4), second_user, *step(4, parallel=3)]
    tail = {"role": "user", "content": "Final turn nudge", "transient": True}
    tools = [{"type": "function", "function": {"name": "test_tool", "description": "x" * 211}}]
    before = copy.deepcopy(raw)
    await BCGObserver(mem).on_before_llm(SimpleNamespace(messages=raw))
    assert not (tmp_path / "requests.jsonl").exists()  # prewarming is not a wire request
    real_snapshot = copy.deepcopy(mem.snapshot)
    plan = mem.project(raw, 0)
    last_two, expected = mem._compact_after(raw, plan, 3)
    exact = 3 + len(json.dumps(tools)) + sum(win._message_cost(m) for m in [*last_two, tail])
    provider = Provider()
    client = BCGClient(provider, mem, limits=win.WindowLimits(context=exact + 200, max_input=exact + 99, default_output=80))
    assert await client.chat([*raw, tail], tools=tools, max_tokens=200) == "answer"
    assert provider.sent == [[*last_two, tail]]
    assert raw == before and second_user in last_two and last_two[1] == raw[1]
    assert last_two[-1] == expected["task_state_message"] and mem.snapshot == real_snapshot
    event, = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert event["compaction_window"] == {
        "input_limit_tokens": exact, "estimated_input_tokens": exact, "reserved_output_tokens": 200, "token_counter": "estimate",
        "omitted_through_step": 3, "provider_overflow_retries": 0, "protected_over_budget": False,
    }
    assert [b["agent_step"] for b in event["compacted_messages"]] == [4, 5]
    assert len(event["compacted_messages"][-1]["graph_turn_ids"]) == 2  # all three parallel results as one layer
    ids = set(event["selected_node_ids"])
    edges = {e["id"] for e in real_snapshot["relations"] if e["from_id"] in ids and e["to_id"] in ids}
    assert set(event["selected_relation_ids"]) == edges and edges
    assert len(backend.pushes) == 1 and event["graph_turns_written"] > 0
    # A larger budget later, including a process resume, must not resurrect old steps.
    resumed = memory(tmp_path, backend)
    assert resumed.compaction_omit_through == 3
    await BCGClient(provider, resumed).chat([*raw, *step(5)])
    assert [b["agent_step"] for b in resumed.last_event["compacted_messages"]] == [4, 5, 6]
    assert len(backend.pushes) == 2 and len(backend.pushes[1][1]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_server_overflow_retries_without_new_graph_or_agent_turn(stream, tmp_path):
    backend = TaskGraph()
    mem = memory(tmp_path, backend)
    def reject(messages):
        if nblocks(messages) > 3:
            raise ValueError("This model's maximum context length is 65536 tokens.")
    model = Provider(reject)
    client = BCGClient(model, mem)
    raw = history(6)
    if stream:
        assert [d async for d in client.stream(raw)] == ["answer"]
    else:
        assert await client.chat(raw) == "answer"
    assert list(map(nblocks, model.sent)) == [6, 5, 3]
    assert [b["agent_step"] for b in mem.last_event["compacted_messages"]] == [4, 5, 6]
    assert mem.last_event["compaction_window"]["provider_overflow_retries"] == 2
    assert all(m[:2] == model.sent[0][:2] and m[-1] == mem.last_event["task_state_message"] for m in model.sent)
    assert len(backend.pushes) == mem.calls == 1
    assert len((tmp_path / "requests.jsonl").read_text().splitlines()) == 1


@pytest.mark.asyncio
async def test_protected_inputs_get_one_attempt_even_when_estimate_too_large(tmp_path):
    mem = memory(tmp_path, TaskGraph())
    def reject(_):
        raise ValueError("context_length_exceeded")
    model = Provider(reject)
    client = BCGClient(model, mem, limits=win.WindowLimits(context=40, default_output=20))
    raw = history(2)
    with pytest.raises(ValueError, match="context_length_exceeded"):
        await client.chat(raw)
    sent, = model.sent
    assert nblocks(sent) == 0 and sent[1] == raw[1] and "<task_state>" in sent[2]["content"]
    assert mem.last_event["compaction_window"]["protected_over_budget"]
    assert not mem.last_event["selected_relation_ids"] and mem.last_event["task_state"]["scope"] == "full_graph"


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "message", "partial"), [
    (5, "maximum context length", False), ("all", "rate limited", False),
    ("all", "maximum context length", True),
])
async def test_other_modes_unrelated_errors_and_partial_stream_never_retry(tmp_path, count, message, partial):
    mem = memory(tmp_path, TaskGraph(), count)
    def fail(_):
        raise ValueError(message)
    model = Provider(fail, partial=partial)
    client = BCGClient(model, mem, limits=win.WindowLimits(max_input=1) if count == 5 else win.WindowLimits())
    emitted = []
    with pytest.raises(ValueError, match=message):
        async for delta in client.stream(history(7)):
            emitted.append(delta)
    assert len(model.sent) == 1 and nblocks(model.sent[0]) == (5 if count == 5 else 7)
    assert emitted == (["first delta"] if partial else [])
    assert mem.compaction_omit_through == 0
