"""Apply BCG only at the model boundary, for chat AND streaming clients."""

from __future__ import annotations

from collections.abc import AsyncIterator
from inspect import isawaitable
from typing import Any

from agent_core.runtime.llm_request_overrides import (
    ThinkingRetryOverride,
    current_thinking_retry_override,
    thinking_retry_override,
)
from agent_core.runtime.loop._runaway import (
    _RUNAWAY_CONTEXT_RESERVE_TOKENS,
    _RUNAWAY_EXPAND_FACTOR,
    _RUNAWAY_EXPANDED_GUIDANCE,
    _RUNAWAY_EXPANDED_OUTPUT_RESERVE,
    _RUNAWAY_REDUCED_GUIDANCE,
)
from agent_core.tokens import estimate_message_tokens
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


def _is_skipped_first_runaway_expansion(
    messages: list[Message],
    max_tokens: int | None,
    limits: WindowLimits,
) -> bool:
    """True when ``agent_core`` skipped Phase-1 1.5x runaway expansion only because raw durable messages > context."""
    if not messages or limits.context <= 0 or limits.default_output <= 0:
        return False
    if max_tokens is None or not (0 < max_tokens < limits.default_output):
        return False
    last = messages[-1]
    if not (
        isinstance(last, dict)
        and last.get("transient")
        and last.get("role") == "user"
        and last.get("content") == _RUNAWAY_REDUCED_GUIDANCE
    ):
        return False
    override = current_thinking_retry_override()
    return override is not None and override.mode == "reduced"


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

    async def _prepare_request(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None,
    ) -> tuple[
        list[Message],
        WindowRequest | None,
        list[dict[str, Any]] | None,
        int | None,
        ThinkingRetryOverride | None,
    ]:
        eff_tools = self._filter_tools(tools, messages)
        if _is_skipped_first_runaway_expansion(messages, max_tokens, self.limits):
            projected, window = await self._project(messages, eff_tools, self.limits.default_output)
            compacted_tokens = (
                window.tokens
                if window is not None
                else sum(estimate_message_tokens(m) for m in projected)
            )
            available = max(
                self.limits.context - compacted_tokens - _RUNAWAY_CONTEXT_RESERVE_TOKENS,
                0,
            )
            expanded_cap = min(
                int(self.limits.default_output * _RUNAWAY_EXPAND_FACTOR),
                available,
            )
            if expanded_cap > self.limits.default_output and projected:
                upgraded = list(projected)
                upgraded[-1] = {**upgraded[-1], "content": _RUNAWAY_EXPANDED_GUIDANCE}
                if window is not None:
                    window.messages = upgraded
                thinking_budget = max(
                    int(expanded_cap * (1.0 - _RUNAWAY_EXPANDED_OUTPUT_RESERVE)),
                    1,
                )
                return (
                    upgraded,
                    window,
                    eff_tools,
                    expanded_cap,
                    ThinkingRetryOverride(
                        mode="expanded",
                        thinking_budget=thinking_budget,
                        reasoning_effort="high",
                    ),
                )
            return projected, window, eff_tools, max_tokens, None

        projected, window = await self._project(messages, eff_tools, max_tokens)
        return projected, window, eff_tools, max_tokens, None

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
        projected, window, eff_tools, eff_max_tokens, retry_override = await self._prepare_request(
            messages, tools, max_tokens,
        )
        try:
            while True:
                try:
                    with thinking_retry_override(retry_override):
                        return await self.inner.chat(
                            projected,
                            tools=eff_tools,
                            temperature=temperature,
                            max_tokens=eff_max_tokens,
                            extra_headers=extra_headers,
                            timeout=timeout,
                        )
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
        projected, window, eff_tools, eff_max_tokens, retry_override = await self._prepare_request(
            messages, tools, max_tokens,
        )
        audited = False
        try:
            while True:
                emitted = False
                try:
                    with thinking_retry_override(retry_override):
                        stream = self.inner.stream(
                            projected,
                            tools=eff_tools,
                            temperature=temperature,
                            max_tokens=eff_max_tokens,
                            extra_headers=extra_headers,
                            timeout=timeout,
                        )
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
