import json
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from bcg.construct._shared.llm import TokenUsageTracker, bind_usage_tracker, unbind_usage_tracker
from bcg.construct.unified import llm as unified
from bcg.core.billing import response_cost
from benchmarks.public.reports.drb2_judge import JudgeConfig, OpenAIChatClient
from benchmarks.public.runner.run_reports import collect_usage
from frontier_agent.core.loop_types import LoopConfig, TurnContext
from workflows.stateful_react_agent.billing import ChargedTrajectory, MainTurnCharge
from workflows.stateful_react_agent.benchmark_summary import SummaryUsageRecorder


@pytest.mark.parametrize("header,body,expected", [
    ("0", .1, 0.), ("0.125", .1, .125), ("nan", .1, .1), ("", "?", None),
    ("inf", True, None), ("-1", {"value": 1}, None), (None, .02, .02),
])
def test_charge_precedence(header, body, expected):
    assert response_cost({"x-litellm-response-cost": header,
                          "x-litellm-response-cost-reasoning": "1"}, {"cost": body}) == expected


def chat_response(request):
    assert request.url.path.endswith("/chat/completions")
    return httpx.Response(200, headers={"x-litellm-response-cost": "0.000003",
                                       "x-litellm-response-cost-output": "0.000002"}, json={
        "id": "mock", "object": "chat.completion", "model": "mock", "created": 1,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14, "cost": 999},
    })


@pytest.mark.parametrize("backend", [unified])
def test_graph_records_header_once(backend):
    tracker = TokenUsageTracker()
    token = bind_usage_tracker(tracker)
    try:
        with OpenAI(api_key="dummy", base_url="https://offline.invalid", http_client=httpx.Client(
                transport=httpx.MockTransport(chat_response))) as client:
            assert backend.call_model(client, "mock", "x", retries=1) == "OK"
        c = tracker.summary()["cost"]
        assert c["reported_calls"] == 1 and c["total"] == .000003 and c["complete"]
    finally:
        unbind_usage_tracker(token)


@pytest.mark.asyncio
async def test_judge_uses_same_recorded_total():
    async with AsyncOpenAI(api_key="dummy", base_url="https://offline.invalid", http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(chat_response))) as sdk:
        client = OpenAIChatClient.__new__(OpenAIChatClient)
        client.config, client._client = JudgeConfig(), sdk
        text, usage = await client.complete("test")
        assert text == "OK" and usage["cost"] == .000003 and usage["totalTokenCount"] == 14


@pytest.mark.asyncio
async def test_turn_cost_survives_trace_and_auxiliary_is_independent(tmp_path):
    class Fake:
        async def chat(self, charge):
            return SimpleNamespace(usage={} if charge is None else {"cost": charge})

    inner = Fake()
    client = MainTurnCharge(inner)
    folder = tmp_path / "agent/trajectories"
    trace = ChargedTrajectory(folder, charge=client, filename="react_agent", formats=["jsonl"])
    await trace.on_loop_start(LoopConfig(task_id="2", role_id="research", max_turns=2))
    for turn, cost in enumerate((.000009, None), 1):
        await client.chat(cost)
        ctx = TurnContext(turn, 2, "2", "research", "OK", "", [], [], {"prompt_tokens":1}, {})
        if turn == 1:
            await SummaryUsageRecorder(inner, folder).chat(.000002)
        await trace.on_llm_response(ctx)
        assert "cost" not in ctx.usage
    rows = [json.loads(line) for line in (folder/"react_agent.jsonl").read_text().splitlines()]
    assert [r["usage"].get("cost") for r in rows if r["t"] == "llm"] == [.000009, None]
    assert collect_usage(tmp_path)["agent_cost"] == {
        "currency": "USD", "reported_usd": pytest.approx(.000011), "reported_calls": 2, "unpriced_calls": 1}
