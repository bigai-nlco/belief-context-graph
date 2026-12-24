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
        self.memory._has_bcg_client = True
        if hasattr(self.memory, "record_wire_budget_envelope"):
            self.memory.record_wire_budget_envelope(
                tools=None,
                limits=self.limits,
                max_tokens=None,
                tools_explicit=False,
            )

    async def _project(
        self, messages: list[Message], tools: list[dict[str, Any]] | None, max_tokens: int | None,
    ) -> tuple[list[Message], WindowRequest | None]:
        # Synthetic malformed-protocol finalization recovery (`R5-P0-02`, `R6-P0-02`):
        # keep stateless (`_bcg_stateless_synthetic=True`, never mutating or resetting `BCGMemory`),
        # while STILL building a real `WindowRequest` governed by `self.limits` (`counter`, `calibration_offset`, hard gate)!
        if any(isinstance(m, dict) and m.get("bcg_synthetic_recovery") for m in messages):
            clean_synthetic = [
                {k: v for k, v in m.items() if k != "bcg_synthetic_recovery"} if isinstance(m, dict) else m
                for m in messages
            ]
            eff_limits = getattr(self, "limits", None) or WindowLimits()
            reserve = eff_limits.default_output if max_tokens is None else max_tokens
            w_limit = eff_limits.input_limit(reserve)
            raw_cal = (
                max(0, getattr(self.memory, "_token_calibration_offset", 0))
                if (getattr(self.memory, "_last_prompt_tokens", 0) > 0)
                else 0
            )
            syn_details = {
                "context_mode": "bcg_compaction",
                "compaction_route": "prefix_graph",
                "compacted_messages": [],
                "has_unfolded_raw_steps": False,
                "synthetic_recovery": True,
            }
            syn_win = WindowRequest(
                (clean_synthetic, syn_details),
                limit=w_limit,
                reserved=reserve,
                tools=tools,
                tail=[],
                counter=eff_limits.counter,
                allow_wire_tool_trim=False,
                calibration_offset=raw_cal,
            )
            # Deterministically trim synthetic recovery user body if over `w_limit` (re-measuring with `counter` + `calibration_offset` each step)
            trim_steps = 0
            while (
                w_limit is not None
                and w_limit > 0
                and syn_win.effective_tokens > w_limit
                and trim_steps < 12
                and clean_synthetic
                and isinstance(clean_synthetic[-1], dict)
                and isinstance(clean_synthetic[-1].get("content"), str)
                and len(clean_synthetic[-1]["content"]) > 64
            ):
                trim_steps += 1
                cur_txt = clean_synthetic[-1]["content"]
                ratio = max(0.20, min(0.75, (w_limit / max(1, syn_win.effective_tokens)) * 0.80))
                keep_n = max(48, min(len(cur_txt) - 16, int(len(cur_txt) * ratio)))
                if keep_n >= len(cur_txt):
                    break
                h_n = max(24, int(keep_n * 0.65))
                t_n = max(12, keep_n - h_n - 12)
                shrunk_txt = (cur_txt[:h_n] + "\n...\n" + cur_txt[-t_n:])[:keep_n]
                clean_synthetic = [*clean_synthetic[:-1], {**clean_synthetic[-1], "content": shrunk_txt}]
                syn_win._apply((clean_synthetic, syn_details))
            syn_win._bcg_stateless_synthetic = True  # type: ignore[attr-defined]
            return syn_win.messages, syn_win
        # A request-only user addendum (e.g. retry guidance) is appended by the
        # loop after its durable history. Pass it through without pinning or
        # graphing it as human input; reuse the projection of the real transcript.
        has_tail = messages and messages[-1].get("transient") and messages[-1].get("role") == "user"
        durable, tail = (messages[:-1], messages[-1:]) if has_tail else (messages, [])
        if hasattr(self.memory, "record_wire_budget_envelope"):
            self.memory.record_wire_budget_envelope(
                tools=tools,
                limits=getattr(self, "limits", None),
                max_tokens=max_tokens,
                tools_explicit=True,
            )
        if self.memory.uses_compaction_window:
            return await self.memory.prepare_window(durable, tail, tools, getattr(self, "limits", None) or WindowLimits(), max_tokens)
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
                if (
                    window is not None
                    and window.limit is not None
                    and (window.limit <= 0 or window.effective_tokens > window.limit)
                ):
                    raise ValueError(
                        f"prefix_graph_irreducible_context_overflow: estimated {window.effective_tokens} > limit {window.limit}"
                    )
                try:
                    return await self.inner.chat(projected, tools=eff_tools, temperature=temperature,
                                                 max_tokens=max_tokens, extra_headers=extra_headers, timeout=timeout)
                except Exception as exc:
                    if window is None:
                        raise
                    recovered = (
                        await self.memory.retry_prefix_overflow(window, exc)
                        if (not getattr(window, "_bcg_stateless_synthetic", False))
                        else False
                    )
                    if not recovered and not window.retry_overflow(exc):
                        raise
                    projected = window.messages
        finally:
            if window is not None and not getattr(window, "_bcg_stateless_synthetic", False):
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
                if (
                    window is not None
                    and window.limit is not None
                    and (window.limit <= 0 or window.effective_tokens > window.limit)
                ):
                    raise ValueError(
                        f"prefix_graph_irreducible_context_overflow: estimated {window.effective_tokens} > limit {window.limit}"
                    )
                emitted = False
                try:
                    stream = self.inner.stream(projected, tools=eff_tools, temperature=temperature,
                                               max_tokens=max_tokens, extra_headers=extra_headers, timeout=timeout)
                    try:
                        async for delta in stream:
                            emitted = True
                            if window is not None and not audited and not getattr(window, "_bcg_stateless_synthetic", False):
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
                    if emitted or window is None:
                        raise
                    recovered = (
                        await self.memory.retry_prefix_overflow(window, exc)
                        if (not getattr(window, "_bcg_stateless_synthetic", False))
                        else False
                    )
                    if not recovered and not window.retry_overflow(exc):
                        raise
                    projected = window.messages
        finally:
            if window is not None and not audited and not getattr(window, "_bcg_stateless_synthetic", False):
                await self.memory.finish_window(window)
