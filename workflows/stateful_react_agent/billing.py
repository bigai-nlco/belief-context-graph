"""Preserve gateway charges across AgentCore's Responses and trace adapters."""
from __future__ import annotations

from dataclasses import replace

from agent_core.providers.openai_responses import _parse_responses_output

from bcg.core.billing import response_cost
from frontier_agent.components.observers.trajectory import TrajectoryFileObserver


class ChargedResponsesClient:
    """Use the pinned provider's request builder and response parser unchanged."""

    def __init__(self, native):
        self.native = native

    def __getattr__(self, name):
        return getattr(self.native, name)

    async def chat(self, messages, *, tools=None, temperature=None, max_tokens=None,
                   extra_headers=None, timeout=None):
        kwargs = self.native._build_kwargs(messages, tools=tools, temperature=temperature,
                                           max_tokens=max_tokens, extra_headers=extra_headers, timeout=timeout)
        raw = await self.native._client.responses.with_raw_response.create(**kwargs)
        parsed = raw.parse()
        result = _parse_responses_output(parsed)
        cost = response_cost(raw.headers, parsed.usage)
        if cost is not None:
            result.usage["cost"] = cost
        return result


class MainTurnCharge:
    """One instance per research loop; auxiliary calls use the unwrapped LLM."""

    def __init__(self, inner):
        self.inner = inner
        self.cost = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    async def chat(self, *args, **kwargs):
        self.cost = None
        result = await self.inner.chat(*args, **kwargs)
        self.cost = response_cost(None, result.usage)
        return result

    def stream(self, *args, **kwargs):
        # The GPT research loop uses non-streaming Responses. Never use an
        # opening SSE header (or a preceding non-streaming call's charge).
        self.cost = None
        return self.inner.stream(*args, **kwargs)


class ChargedTrajectory(TrajectoryFileObserver):
    def __init__(self, *args, charge: MainTurnCharge, **kwargs):
        super().__init__(*args, **kwargs)
        self.charge = charge

    async def on_llm_response(self, ctx):
        cost, self.charge.cost = self.charge.cost, None
        if cost is not None:
            # AgentCore normalizes ctx.usage to token counters. Restore the
            # charge only in this observer's persisted JSON and JSONL.
            ctx = replace(ctx, usage={**(ctx.usage or {}), "cost": cost})
        return await super().on_llm_response(ctx)
