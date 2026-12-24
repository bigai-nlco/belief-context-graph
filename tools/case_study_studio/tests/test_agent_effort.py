"""Check the serialized Agent request, without calling LiteLLM or vLLM."""

import json
from pathlib import Path

import agent_core.providers.openai_responses as openai_responses
import httpx
import pytest
import yaml
from openai import AsyncOpenAI

from benchmarks.public.reports.clm.bridge import Bridge
from frontier_agent.infra import openai_client
from tools.case_study_studio.agent_effort import AGENT_EFFORTS
from workflows.stateful_react_agent.profile import (
    build_react_model_profile,
    create_react_llm,
)

PROFILES = Path(__file__).resolve().parents[1] / "profiles"


@pytest.mark.asyncio
@pytest.mark.parametrize(("preset", "value"), [
    (preset, choice) for preset, policy in AGENT_EFFORTS.items() for choice in policy.choices
])
async def test_react_wire_and_clm_payload(
    preset: str, value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = yaml.safe_load((PROFILES / f"{preset}.yaml").read_text())
    llm, policy = profile["llm"], AGENT_EFFORTS[preset]
    assert policy.read(llm) == policy.default  # dropdown defaults agree with the shipped YAML
    policy.apply(llm, value)
    llm.update(api_key="fixture-only", base_url="http://agent.invalid/v1")
    requests = []

    async def handle(req: httpx.Request) -> httpx.Response:
        requests.append((req.url.path, json.loads(req.content)))
        if not policy.template_switch:
            return httpx.Response(200, headers={"x-litellm-response-cost":"0.000009",
                                                "x-litellm-response-cost-reasoning":"0.0000045"}, json={
                "id": "resp_fixture",
                "object": "response",
                "status": "completed",
                "model": llm["model"],
                "output": [{
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                }],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            })
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 1, "model": llm["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        })

    messages = [{"role": "user", "content": "Task"}]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(openai_client, "AsyncOpenAI", lambda **kw: AsyncOpenAI(**kw, http_client=http))
        monkeypatch.setattr(openai_responses, "AsyncOpenAI", lambda **kw: AsyncOpenAI(**kw, http_client=http))
        model_profile = build_react_model_profile(profile)
        response = await create_react_llm(profile).chat(messages)

    assert len(requests) == 1
    path, react_payload = requests[0]
    clm_payload = Bridge(None, llm, tmp_path, tmp_path).payload({"model": llm["model"], "messages": messages})

    if not policy.template_switch:
        expected_model = {"gpt6-luna": "gpt-6-luna", "gpt6-sol": "gpt-6-sol"}[preset]
        assert model_profile.protocol == "responses"
        assert model_profile.thinking_format == "content_block"
        assert response.content == [{"type": "text", "text": "ok"}]
        assert response.usage["cost"] == 0.000009
        assert path == "/v1/responses"
        assert react_payload["model"] == expected_model
        assert react_payload["input"] == messages
        assert react_payload["reasoning"] == {"effort": value, "summary": "auto"}
        assert react_payload["include"] == ["reasoning.encrypted_content"]
        assert react_payload["store"] is False
        assert "chat_template_kwargs" not in react_payload
        assert clm_payload["model"] == expected_model and clm_payload["input"] == messages
        assert clm_payload["reasoning"] == react_payload["reasoning"]
        assert clm_payload["include"] == react_payload["include"]
        assert clm_payload["store"] is False and "previous_response_id" not in clm_payload
    else:
        assert model_profile.protocol == "chat_completions"
        assert response.content == "ok"
        assert path == "/v1/chat/completions"
        for payload in (react_payload, clm_payload):
            assert payload["model"] == llm["model"] and payload["messages"] == messages
            assert payload["chat_template_kwargs"] == {"enable_thinking": value == "on"}
            assert payload["top_k"] == 20 and "reasoning_effort" not in payload
