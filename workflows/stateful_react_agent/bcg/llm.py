"""Apply BCG only at the model boundary, for chat AND streaming clients."""

from __future__ import annotations

from collections.abc import AsyncIterator
from inspect import isawaitable
from typing import Any

from frontier_agent.core.llm import LLMClient, LLMResponse, StreamDelta
from frontier_agent.core.messages import Message

from .runtime import BCGMemory
from .window import WindowLimits, WindowRequest


class BCGClient:
    def __init__(self, inner: LLMClient, memory: BCGMemory, *, limits: WindowLimits | None = None) -> None:
        self.inner = inner
        self.memory = memory
        self.model = inner.model
        self.limits = limits or WindowLimits()

    async def _project(
        self, messages: list[Message], tools: list[dict[str, Any]] | None, max_tokens: int | None,
    ) -> tuple[list[Message], WindowRequest | None]:
        # A request-only user addendum (e.g. retry guidance) is appended by the
        # loop after its durable history. Pass it through without pinning or
        # graphing it as human input; reuse the projection of the real transcript.
        has_tail = messages and messages[-1].get("transient") and messages[-1].get("role") == "user"
        durable, tail = (messages[:-1], messages[-1:]) if has_tail else (messages, [])
        if self.memory.uses_compaction_window:
            return await self.memory.prepare_window(durable, tail, tools, self.limits, max_tokens)
        return [*(await self.memory.prepare(durable)), *tail], None

    def _filter_tools(self, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools or self.memory.settings.expose_recover_tool:
            return tools
        filtered = [
            t
            for t in tools
            if not (
                isinstance(t, dict)
                and (
                    t.get("name") == "bcg_recover"
                    or (isinstance(t.get("function"), dict) and t["function"].get("name") == "bcg_recover")
                )
            )
        ]
        return filtered

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        eff_tools = self._filter_tools(tools)
        projected, window = await self._project(messages, eff_tools, max_tokens)
        try:
            while True:
                try:
                    return await self.inner.chat(projected, tools=eff_tools, temperature=temperature,
                                                 max_tokens=max_tokens, extra_headers=extra_headers, timeout=timeout)
                except Exception as exc:
                    if window is None or not window.retry_overflow(exc):
                        raise
                    projected = window.messages
        finally:
            if window is not None:
                await self.memory.finish_window(window)

    async def stream(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[StreamDelta]:
        eff_tools = self._filter_tools(tools)
        projected, window = await self._project(messages, eff_tools, max_tokens)
        audited = False
        try:
            while True:
                emitted = False
                try:
                    stream = self.inner.stream(projected, tools=eff_tools, temperature=temperature,
                                               max_tokens=max_tokens, extra_headers=extra_headers, timeout=timeout)
                    try:
                        async for delta in stream:
                            emitted = True
                            if window is not None and not audited:
                                # As soon as the provider accepts this projection, make
                                # it visible to live trajectory viewers and checkpoint it.
                                await self.memory.finish_window(window)
                                audited = True
                            yield delta
                    finally:
                        close = getattr(stream, "aclose", None)
                        if callable(close):
                            pending = close()
                            if isawaitable(pending):
                                await pending
                    return
                except Exception as exc:
                    if emitted or window is None or not window.retry_overflow(exc):
                        raise
                    projected = window.messages
        finally:
            if window is not None and not audited:
                await self.memory.finish_window(window)
