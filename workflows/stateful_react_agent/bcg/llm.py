"""Apply BCG only at the model boundary, for chat AND streaming clients."""

from __future__ import annotations

from collections.abc import AsyncIterator
from inspect import isawaitable
from typing import Any

from frontier_agent.core.llm import LLMClient, LLMResponse, StreamDelta
from frontier_agent.core.messages import Message

from .messages import is_truncation_continuation_nudge, split_truncation_continuation_tail
from .runtime import BCGMemory
from .window import WindowLimits, WindowRequest

_TERMINAL_SUBMISSION_TOOLS = frozenset({"submit_report", "submit_result", "submit_answer", "finish"})


def _tool_name(tool_def: dict[str, Any]) -> str:
    name = tool_def.get("name")
    if isinstance(name, str) and name:
        return name
    fn = tool_def.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    return ""


def _is_plain_text_truncation_continuation(
    messages: list[Message],
    tools: list[dict[str, Any]] | None,
) -> bool:
    """True when resuming a truncated tool-free final reply that must stitch as plain text.

    In ``agent_core``'s loop, any tool call emitted on a truncation-continuation turn
    executes ``truncated_text_parts.clear()`` and orphans the already-emitted leading
    chunks. When no terminal submission tool is required, disable tool schemas for the
    in-flight continuation call so the reply resumes and stitches deterministically.
    """
    if not messages:
        return False
    has_tail = bool(messages[-1].get("transient") and messages[-1].get("role") == "user")
    durable = messages[:-1] if has_tail else messages
    _, cont_tail, _ = split_truncation_continuation_tail(durable)
    if not cont_tail or not is_truncation_continuation_nudge(cont_tail[-1]):
        return False
    if tools and any(
        isinstance(t, dict) and _tool_name(t) in _TERMINAL_SUBMISSION_TOOLS
        for t in tools
    ):
        return False
    return True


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

    def _filter_tools(
        self,
        tools: list[dict[str, Any]] | None,
        messages: list[Message] | None = None,
    ) -> list[dict[str, Any]] | None:
        if messages is not None and _is_plain_text_truncation_continuation(messages, tools):
            return None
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
        eff_tools = self._filter_tools(tools, messages)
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
        eff_tools = self._filter_tools(tools, messages)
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
