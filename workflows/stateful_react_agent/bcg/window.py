"""Fit acknowledged compaction steps at the wire boundary, never the durable transcript."""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from agent_core.runtime.retriable import get_status_code, is_context_length_error
from agent_core.tokens import estimate_message_tokens, estimate_text_tokens

from frontier_agent.core.messages import Message

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

Projection = tuple[list[Message], dict[str, Any]]
TokenCounter = Callable[[list[Message], list[dict[str, Any]] | None], int | None]
logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _tokenizer(path: Path) -> PreTrainedTokenizerBase | None:
    # Load only the tokenizer, never model weights, custom code or network files.
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    except (ImportError, OSError, ValueError):
        return None


def _local_count(
    messages: list[Message], tools: list[dict[str, Any]] | None, *, path: Path, template_kwargs: dict,
) -> int | None:
    # A tokenizer alone cannot price image/audio patches. Keep the multimodal
    # estimator and server-overflow fallback for those requests.
    if any(isinstance(m.get("content"), list) and any(
        isinstance(b, dict) and b.get("type") not in {"text", "input_text", "output_text"}
        for b in m["content"]) for m in messages):
        return None
    try:
        tok = _tokenizer(path)
        if tok is None:
            return None
        ids = tok.apply_chat_template(messages, tools=tools or None, tokenize=True, return_dict=False,
                                      add_generation_prompt=True, **template_kwargs)
        return len(ids)
    except Exception as exc:
        # Optional preflight only: a missing tokenizer backend or a template
        # rejecting this input must not itself fail a previously valid task.
        logger.debug("Local compaction counter unavailable (%s); estimating the input", type(exc).__name__)
        return None


def local_chat_counter(llm: dict[str, Any]) -> TokenCounter | None:
    """Match the Studio's known local vLLM deployment; do not assume a remote tokenizer."""
    route = urlsplit(str(llm.get("base_url") or ""))
    if route.hostname not in {"localhost", "127.0.0.1", "::1"} or route.port != 8001:
        return None
    if str(llm.get("model") or "").rsplit("/", 1)[-1].lower() != "qwen3.5-9b":
        return None
    path = Path.home() / "PLM/Qwen3.5-9B"
    if not (path / "tokenizer.json").is_file():
        return None
    return partial(_local_count, path=path,
                   template_kwargs=(llm.get("extra_body") or {}).get("chat_template_kwargs") or {})


@dataclass(frozen=True)
class WindowLimits:
    context: int = 0
    max_input: int = 0
    default_output: int = 0
    counter: TokenCounter | None = None

    def input_limit(self, reserved: int) -> int | None:
        caps = [self.max_input] if self.max_input > 0 else []
        if self.context > 0:
            caps.append(max(0, self.context - reserved))
        return min(caps) if caps else None


def _message_cost(message: Message) -> int:
    # The estimator includes wire framing, native tool calls and images, but not
    # reasoning_content on an unfinished raw interaction that must stay pinned.
    reasoning = message.get("reasoning_content")
    return estimate_message_tokens(message) + (estimate_text_tokens(reasoning) if reasoning else 0)


def _trim_wire_tool_messages(
    messages: list[Message], *, excess_tokens: int,
) -> tuple[list[Message], int]:
    """Trim only wire copies of oversized raw tool outputs when protected tail alone exceeds budget."""
    candidates: list[tuple[int, int, str]] = []
    for idx, msg in enumerate(messages):
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if isinstance(content, str) and len(content) > 2000:
            candidates.append((len(content), idx, content))
    if not candidates or excess_tokens <= 0:
        return messages, 0
    # ~3.2 chars per token conservative margin; trim largest tool outputs first.
    chars_to_cut = int(excess_tokens * 3.5) + 512
    updated = list(messages)
    trimmed = 0
    candidates.sort(reverse=True)
    for length, idx, text in candidates:
        if chars_to_cut <= 0:
            break
        reducible = max(0, length - 1600)
        if reducible <= 0:
            continue
        cut = min(reducible, chars_to_cut)
        keep = max(1600, length - cut)
        head = int(keep * 0.65)
        tail = keep - head
        marker = "\n[... trimmed on wire to fit context window; full source remains cached ...]\n"
        updated[idx] = {**updated[idx], "content": text[:head].rstrip() + marker + text[-tail:].lstrip()}
        chars_to_cut -= cut
        trimmed += 1
    return updated, trimmed


class WindowRequest:
    """One logical model request. Every candidate is a contiguous suffix of graph steps."""

    def __init__(
        self, initial: Projection, render_after: Callable[[int], Projection],
        *, floor: int, limit: int | None, reserved: int, tools: list[dict] | None,
        tail: list[Message], counter: TokenCounter | None = None,
    ) -> None:
        self.render_after, self.floor, self.limit = render_after, floor, limit
        self.base_event = initial[1]
        self.tail, self.reserved = tail, reserved
        self.tools, self.counter = tools, counter
        self.fixed_cost: int | None = None
        self.retries = 0
        self.wire_tool_trims = 0
        self._apply(initial, floor)
        if limit is not None and self.tokens > limit:
            # Find the longest suffix that fits. Re-render candidates so cross-step
            # edges never refer to removed endpoints. No Graph or LLM calls here.
            steps = self.steps
            lo, hi = 0, len(steps) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                self._apply(render_after(steps[mid]), steps[mid])
                if self.tokens <= limit:
                    hi = mid - 1
                else:
                    lo = mid + 1
            if steps:
                floor = steps[min(lo, len(steps) - 1)]
                if self.floor != floor:
                    self._apply(render_after(floor), floor)
            if limit >= 1000 and self.tokens > limit and not self.steps:
                trimmed_msgs, n_trimmed = _trim_wire_tool_messages(
                    self.messages, excess_tokens=self.tokens - limit,
                )
                if n_trimmed:
                    self.wire_tool_trims = n_trimmed
                    self.messages = trimmed_msgs
                    exact = self.counter(self.messages, self.tools) if self.counter else None
                    if exact is not None:
                        self.tokens, self.count_method = exact, "local_chat_template"
                    else:
                        tool_overhead = (
                            estimate_text_tokens(json.dumps(self.tools, ensure_ascii=False))
                            if self.tools else 0
                        )
                        self.tokens = 3 + tool_overhead + sum(map(_message_cost, self.messages))

    @property
    def steps(self) -> list[int]:
        out: list[int] = []
        for b in self.details["compacted_messages"]:
            span_steps = b.get("agent_steps")
            if isinstance(span_steps, list) and span_steps:
                out.extend(s for s in span_steps if type(s) is int)
            elif type(b.get("agent_step")) is int:
                out.append(b["agent_step"])
        return out

    def _apply(self, result: Projection, floor: int) -> None:
        messages, self.details = result
        self.floor = floor
        self.messages = [*messages, *self.tail]
        exact = self.counter(self.messages, self.tools) if self.counter else None
        if exact is not None:
            self.tokens, self.count_method = exact, "local_chat_template"
            return
        self.count_method = "estimate"
        if self.fixed_cost is None:
            self.fixed_cost = 3 + sum(map(_message_cost, self.tail))  # assistant reply framing
            if self.tools:
                self.fixed_cost += estimate_text_tokens(json.dumps(self.tools, ensure_ascii=False))
        self.tokens = self.fixed_cost + sum(map(_message_cost, messages))

    def retry_overflow(self, exc: Exception) -> bool:
        # Only a *rejected input*, never a timeout/auth/rate-limit error or an
        # already started model output. Some vLLM versions use only an English message.
        code = get_status_code(exc)
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else {}
        reason = error.get("code") if isinstance(error, dict) else None
        length_codes = ("context_length_exceeded", "context_window_exceeded", "input_too_long", "prompt_too_long")
        if code not in (None, 400, 413, 422) or not (
            is_context_length_error(exc) or reason in length_codes or getattr(exc, "code", None) in length_codes
            or any(msg in str(exc).lower() for msg in ("prompt is too long", "input is too long"))
        ):
            return False
        steps = self.steps
        if not steps:
            return False  # Do not remove protected inputs or retry an identical request.
        # Model-server tokenization can differ from the local estimate. Start with
        # just one step, then increase relief on repeated rejections (bounded).
        floor = steps[min(1 << self.retries, len(steps)) - 1]
        self.retries += 1
        self._apply(self.render_after(floor), floor)
        return True

    def audit(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "input_limit_tokens": self.limit, "reserved_output_tokens": self.reserved,
            "token_counter": self.count_method,
            "estimated_input_tokens": self.tokens, "omitted_through_step": self.floor,
            "provider_overflow_retries": self.retries,
            "protected_over_budget": not self.steps and self.limit is not None and self.tokens > self.limit,
        }
        if self.wire_tool_trims:
            out["wire_tool_trims"] = self.wire_tool_trims
        return out
