"""Project whole ReAct steps without rewriting retained provider messages.

The durable transcript and the model's context are intentionally different:
only the latter loses old steps. Signed/encrypted reasoning remains untouched
in retained messages; only exposed reasoning text is sent to graph construction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from frontier_agent.core.messages import Message


class UnsupportedHistory(ValueError):
    """The input cannot safely be represented as complete text-only steps."""


def text_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise UnsupportedHistory("unsupported_content")
    parts = []
    for block in value:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str) or block.get("type") not in {
            "text",
            "input_text",
            "output_text",
            "refusal",
        }:
            raise UnsupportedHistory("multimodal_or_unknown_content")
        text = block.get("text", block.get("refusal"))
        if not isinstance(text, str):
            raise UnsupportedHistory("invalid_text_block")
        parts.append(text)
    return "\n".join(parts)


def _reasoning(block: dict[str, Any]) -> str:
    content = block.get("content") or []
    exposed = (
        [
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "reasoning_text"
            and isinstance(part.get("text"), str)
        ]
        if isinstance(content, list)
        else []
    )
    if exposed:
        return "\n".join(exposed)
    summary = block.get("summary") or []
    return (
        "\n".join(
            part["text"]
            for part in summary
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        if isinstance(summary, list)
        else ""
    )


def assistant_text(message: Message) -> str:
    """Readable content only. Never send signatures/ciphertext to the graph."""
    content = message.get("content")
    if message.get("reasoning_content") is not None and not isinstance(message["reasoning_content"], str):
        raise UnsupportedHistory("invalid_reasoning_content")
    thinking = message.get("reasoning_content") or ""
    parts: list[str] = []
    if thinking:
        parts.append(f"<thinking>\n{thinking}\n</thinking>")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                raise UnsupportedHistory("invalid_assistant_block")
            kind = block.get("type")
            if not isinstance(kind, str):
                raise UnsupportedHistory("invalid_assistant_block_type")
            if kind == "reasoning":
                for key in ("summary", "content"):
                    entries = block.get(key)
                    if entries is not None and (not isinstance(entries, list) or any(
                        not isinstance(part, dict) or not isinstance(part.get("text"), str)
                        or not isinstance(part.get("type", ""), str)
                        for part in entries
                    )):
                        raise UnsupportedHistory(f"invalid_reasoning_{key}")
                if any(block.get(key) is not None and not isinstance(block[key], str) for key in ("id", "encrypted_content")):
                    raise UnsupportedHistory("invalid_reasoning_metadata")
            if kind == "thinking" and not isinstance(block.get("thinking", ""), str):
                raise UnsupportedHistory("invalid_thinking_block")
            if kind in {"thinking", "reasoning"}:
                exposed = block.get("thinking", "") if kind == "thinking" else _reasoning(block)
                if exposed and exposed != thinking:
                    parts.append(f"<thinking>\n{exposed}\n</thinking>")
            elif kind in {"redacted_thinking", "function_call", "tool_use"}:
                continue
            else:
                parts.append(text_content([block]))
    else:
        text = text_content(content)
        # Qwen-style replay uses <think>; BCG expects <thinking>.
        text = re.sub(r"<think>(.*?)</think>", r"<thinking>\1</thinking>", text, flags=re.S)
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def xml_json(tag: str, value: dict[str, Any]) -> str:
    text = json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    return f"<{tag}>\n{text}\n</{tag}>"


def _native_call_blocks(message: Message) -> list[dict[str, Any]]:
    """Use the same native container as graph serialization, including saved trajectories."""
    blocks = message.get("content")
    if not isinstance(blocks, list) or not blocks:
        blocks = message.get("thinking_blocks")
        if blocks is not None:
            if not isinstance(blocks, list):
                raise UnsupportedHistory("invalid_thinking_blocks")
            assistant_text({"content": blocks})
    return [
        block for block in blocks or ()
        if isinstance(block, dict) and block.get("type") in ("tool_use", "function_call")
    ]


def _has_any_tool_call_attempt(message: Message) -> bool:
    """Check whether an assistant message attempted any tool/function call, raising `UnsupportedHistory` on non-list `tool_calls` (`R5-P0-04A`, `R6-P1-10`)."""
    if not isinstance(message, dict):
        raise UnsupportedHistory("invalid_message_container")
    raw_tc = message.get("tool_calls")
    if raw_tc is not None and not isinstance(raw_tc, list):
        raise UnsupportedHistory("invalid_tool_calls_container")
    if raw_tc:
        return True
    return bool(_native_call_blocks(message))


def _parse_call_seq(seq: list[Any]) -> dict[str, dict[str, Any]]:
    calls: dict[str, dict[str, Any]] = {}
    for call in seq:
        if not isinstance(call, dict) or not isinstance(call.get("type", ""), str):
            raise UnsupportedHistory("invalid_tool_call")
        call_id = call.get("call_id") or call.get("id")
        raw_fn = call.get("function")
        if raw_fn is not None and not isinstance(raw_fn, dict):
            raise UnsupportedHistory("invalid_tool_function")
        function = raw_fn if isinstance(raw_fn, dict) else call
        name = function.get("name")
        arguments = function.get("arguments", function.get("args", function.get("input", {})))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (ValueError, RecursionError) as exc:
                raise UnsupportedHistory("invalid_tool_arguments") from exc
        if not isinstance(call_id, str) or not call_id.strip() or call_id in calls:
            raise UnsupportedHistory("missing_or_duplicate_call_id")
        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
            raise UnsupportedHistory("invalid_tool_arguments")
        try:
            json.dumps(arguments, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError, RecursionError) as exc:
            raise UnsupportedHistory("invalid_tool_arguments") from exc
        calls[call_id] = {"id": call_id, "name": name, "arguments": arguments}
    return calls


def tool_calls(message: Message) -> dict[str, dict[str, Any]]:
    if not isinstance(message, dict):
        raise UnsupportedHistory("invalid_message_container")
    raw_top = message.get("tool_calls")
    if raw_top is not None and not isinstance(raw_top, list):
        raise UnsupportedHistory("invalid_tool_calls_container")
    top_seq = raw_top if isinstance(raw_top, list) and raw_top else []
    native_seq = _native_call_blocks(message)
    top_calls = _parse_call_seq(top_seq) if top_seq else {}
    native_calls = _parse_call_seq(native_seq) if native_seq else {}
    if top_seq and native_seq and json.dumps(top_calls, sort_keys=True) != json.dumps(native_calls, sort_keys=True):
        raise UnsupportedHistory("conflicting_dual_tool_calls")
    return top_calls if top_seq else native_calls


_TRUNCATION_REMINDER_PREFIX = (
    "[system reminder] Your previous reply hit the output token limit and was cut off mid-sentence."
)
_BCG_AUDIT_NUDGE_PREFIX = "<bcg_finalization_audit>"


_TRUNCATION_REMINDER_RE = re.compile(
    r"^\[system reminder\][^\n]{0,200}(?:output token limit|hit the token limit|cut off|continue seamlessly)",
    re.I,
)


def valid_message_metadata(message: Message) -> bool:
    """Validate provider fields before interpreting a control message or a turn."""
    return (
        isinstance(message, dict)
        and isinstance(message.get("role"), str)
        and all(message.get(key) is None or isinstance(message[key], str) for key in ("bcg_origin", "finish_reason"))
    )


def is_truncation_continuation_nudge(message: Message) -> bool:
    """True when ``message`` is the loop's mid-turn output-length continuation reminder."""
    if not valid_message_metadata(message) or message.get("role") != "user":
        return False
    if message.get("bcg_origin") in ("user", "human"):
        return False
    try:
        txt = text_content(message.get("content")).lstrip()
    except UnsupportedHistory:
        return False
    if txt.startswith(_TRUNCATION_REMINDER_PREFIX):
        return True
    if message.get("bcg_origin") == "runtime_nudge" and _TRUNCATION_REMINDER_RE.match(txt):
        return True
    return False


def is_bcg_finalization_audit_nudge(message: Message) -> bool:
    """True when ``message`` is BCGObserver's one-shot pre-finalization epistemic audit."""
    if not valid_message_metadata(message) or message.get("role") != "user":
        return False
    if message.get("bcg_origin") in ("user", "human"):
        return False
    try:
        txt = text_content(message.get("content")).lstrip()
    except UnsupportedHistory:
        return False
    return txt.startswith(_BCG_AUDIT_NUDGE_PREFIX)


def split_truncation_continuation_tail(
    messages: list[Message],
) -> tuple[list[Message], list[Message], list[int]]:
    """Split an active in-flight truncation-continuation or epistemic-audit suffix off ``messages``.

    While the loop is mid-continuation or reviewing a pre-finalization draft
    (``messages`` ends with ``(tool-free assistant reply, continuation/audit nudge)``),
    graph ingestion stays frozen at ``messages[:cut]`` so ``<task_state>`` sits
    cleanly before the draft/continuation pair without polluting the graph.
    """
    cut = len(messages)
    while cut >= 2:
        m_nudge = messages[cut - 1]
        m_asst = messages[cut - 2]
        if (
            (is_truncation_continuation_nudge(m_nudge) or is_bcg_finalization_audit_nudge(m_nudge))
            and valid_message_metadata(m_asst)
            and m_asst.get("role") == "assistant"
            and not _has_any_tool_call_attempt(m_asst)
        ):
            m_nudge.setdefault("bcg_origin", "runtime_nudge")
            cut -= 2
        else:
            break
    if 0 < cut < len(messages):
        return messages[:cut], messages[cut:], list(range(cut, len(messages)))
    return messages, [], []


@dataclass
class Step:
    start: int
    assistant: Message
    calls: dict[str, dict[str, Any]]
    indices: list[int] = field(default_factory=list)
    results: list[Message] = field(default_factory=list)
    continuations: list[Message] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return set(self.calls) == {result.get("tool_call_id") for result in self.results}


@dataclass
class Projection:
    """Indices and raw messages retained at a confirmed prefix boundary."""

    retained: list[Message]
    retained_indices: list[int]
    question: str
    evicted_steps: int
    total_steps: int


def has_explicit_user_provenance(messages: list[Message]) -> bool:
    """True when the loop stamped genuine human inputs with ``bcg_origin='user'``."""
    return any(isinstance(m, dict) and m.get("bcg_origin") == "user" for m in messages)


def is_human_user_message(message: Message, *, explicit_provenance: bool = False) -> bool:
    """Distinguish genuine human turns from runtime/observer control nudges and reports."""
    if not valid_message_metadata(message) or message.get("role") != "user":
        return False
    origin = message.get("bcg_origin")
    if origin in ("agent_report", "runtime_nudge") or message.get("transient"):
        return False
    if is_truncation_continuation_nudge(message) or is_bcg_finalization_audit_nudge(message):
        return False
    return origin in ("user", "human") if explicit_provenance else True


def _parse_history(
    messages: list[Message],
) -> tuple[list[Step], Step | None, list[tuple[int, str]], list[tuple[int, str]], list[int]]:
    """Validate and segment raw messages into complete Agent steps and user/report/nudge markers."""
    if not isinstance(messages, list):
        raise UnsupportedHistory("invalid_messages_container")
    explicit_prov = has_explicit_user_provenance(messages)
    steps: list[Step] = []
    active: Step | None = None
    users: list[tuple[int, str]] = []
    reports: list[tuple[int, str]] = []
    nudges: list[int] = []
    seen_calls: set[str] = set()
    pending_cont_nudge_idx: int | None = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise UnsupportedHistory("invalid_message_container")
        if not valid_message_metadata(message):
            raise UnsupportedHistory("invalid_message_metadata")
        role = message.get("role")
        if role in {"system", "developer"}:
            continue
        if role == "tool":
            pending_cont_nudge_idx = None
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or active is None or call_id not in active.calls:
                raise UnsupportedHistory("orphan_tool_result")
            if any(item.get("tool_call_id") == call_id for item in active.results):
                raise UnsupportedHistory("duplicate_tool_result")
            text_content(message.get("content"))
            active.results.append(message)
            active.indices.append(index)
            continue
        if role not in {"user", "assistant"}:
            raise UnsupportedHistory("unsupported_role")
        if active is not None:
            if not active.complete:
                raise UnsupportedHistory("unfinished_step_before_new_input")
            steps.append(active)
            active = None
        if role == "user":
            # Host metadata separates human inputs, subagent reports, and transient
            # loop/observer control nudges without inspecting user-supplied text.
            text = text_content(message.get("content"))
            if message.get("bcg_origin") == "agent_report":
                pending_cont_nudge_idx = None
                reports.append((index, text))
            elif is_human_user_message(message, explicit_provenance=explicit_prov):
                pending_cont_nudge_idx = None
                users.append((index, text))
            else:
                if (
                    is_truncation_continuation_nudge(message)
                    and steps
                    and not steps[-1].calls
                ):
                    pending_cont_nudge_idx = index
                    nudges.append(index)
                elif (
                    is_bcg_finalization_audit_nudge(message)
                    and steps
                    and not steps[-1].calls
                ):
                    # Superseded pre-audit draft when the agent subsequently resumed tool calls:
                    # keep out of graph ingestion so the graph receives only confirmed inputs.
                    pending_cont_nudge_idx = None
                    draft_step = steps.pop()
                    nudges.extend(draft_step.indices)
                    nudges.append(index)
                else:
                    pending_cont_nudge_idx = None
                    nudges.append(index)
        else:
            assistant_text(message)  # validate without touching provider blocks
            calls = tool_calls(message)
            if seen_calls.intersection(calls):
                raise UnsupportedHistory("reused_tool_call_id")
            seen_calls.update(calls)
            if pending_cont_nudge_idx is not None and steps and not steps[-1].calls:
                if nudges and nudges[-1] == pending_cont_nudge_idx:
                    nudges.pop()
                prev_step = steps.pop()
                prev_step.continuations.append(message)
                prev_step.calls = calls
                prev_step.indices.extend([pending_cont_nudge_idx, index])
                active = prev_step
                pending_cont_nudge_idx = None
            else:
                pending_cont_nudge_idx = None
                active = Step(index, message, calls, [index])
    if active is not None and active.complete:
        steps.append(active)
        active = None
    return steps, active, users, reports, nudges


def partition_prefix(messages: list[Message], folded_upto_step: int) -> Projection:
    """Keep human requests and the open tail. A parallel tool batch is one step."""
    steps, active, users, reports, nudges = _parse_history(messages)
    evicted = steps[:max(0, folded_upto_step)]
    # Reports and control nudges stay visible until the prefix passes them.
    removed = {index for step in evicted for index in step.indices}
    first_step = min(
        (step.start for step in steps + ([active] if active else [])), default=len(messages)
    )
    evict_frontier = max(
        [index for index, _ in users if index < first_step]
        + [index for step in evicted for index in step.indices],
        default=-1,
    )
    removed.update(index for index, _ in reports if index <= evict_frontier)
    removed.update(index for index in nudges if index <= evict_frontier)
    retained_indices = [index for index in range(len(messages)) if index not in removed]

    return Projection(
        retained=[messages[index] for index in retained_indices],
        retained_indices=retained_indices,
        question="\n\n".join(text for _, text in users),
        evicted_steps=len(evicted),
        total_steps=len(steps),
    )
