"""Project whole ReAct steps without rewriting retained provider messages.

The durable transcript and the model's context are intentionally different:
only the latter loses old steps. Signed/encrypted reasoning remains untouched
in retained messages; only exposed reasoning text is sent to graph construction.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection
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
        if not isinstance(block, dict) or block.get("type") not in {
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
    thinking = message.get("reasoning_content") or ""
    parts: list[str] = []
    if thinking:
        parts.append(f"<thinking>\n{thinking}\n</thinking>")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                raise UnsupportedHistory("invalid_assistant_block")
            kind = block.get("type")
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


def tool_calls(message: Message) -> dict[str, dict[str, Any]]:
    calls: dict[str, dict[str, Any]] = {}
    raw_calls = message.get("tool_calls") or []
    content = message.get("content")
    # Native block lists sometimes carry calls without the duplicate top-level
    # tool_calls field. Read them without changing the original message.
    if not raw_calls and isinstance(content, list):
        raw_calls = [
            block
            for block in content
            if isinstance(block, dict) and block.get("type") in {"tool_use", "function_call"}
        ]
    for call in raw_calls:
        if not isinstance(call, dict):
            raise UnsupportedHistory("invalid_tool_call")
        call_id = call.get("call_id") or call.get("id")
        function = call.get("function") or call
        if not isinstance(function, dict):
            raise UnsupportedHistory("invalid_tool_function")
        name = function.get("name")
        arguments = function.get("arguments", function.get("args", function.get("input", {})))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError as exc:
                raise UnsupportedHistory("invalid_tool_arguments") from exc
        if not isinstance(call_id, str) or not call_id or call_id in calls:
            raise UnsupportedHistory("missing_or_duplicate_call_id")
        if not isinstance(name, str) or not name or not isinstance(arguments, dict):
            raise UnsupportedHistory("invalid_tool_arguments")
        calls[call_id] = {"id": call_id, "name": name, "arguments": arguments}
    return calls


_THINKING_TAG_RE = re.compile(r"<thinking>\s*(.*?)\s*</thinking>", flags=re.S)
_TRUNCATION_REMINDER_PREFIX = (
    "[system reminder] Your previous reply hit the output token limit and was cut off mid-sentence."
)
_BCG_AUDIT_NUDGE_PREFIX = "<bcg_finalization_audit>"


def _stitched_assistant_text(segments: list[Message]) -> str:
    """Stitch a truncation-continued assistant reply into one coherent graph turn."""
    if len(segments) == 1:
        return assistant_text(segments[0])
    thinking_parts: list[str] = []
    body_parts: list[str] = []
    for seg in segments:
        rendered = assistant_text(seg)
        for m in _THINKING_TAG_RE.finditer(rendered):
            inner = m.group(1).strip()
            if inner:
                thinking_parts.append(inner)
        visible = _THINKING_TAG_RE.sub("", rendered).strip("\n")
        if visible:
            body_parts.append(visible)
    out: list[str] = []
    if thinking_parts:
        out.append("<thinking>\n" + "\n\n".join(thinking_parts) + "\n</thinking>")
    stitched_body = "".join(body_parts).strip()
    if stitched_body:
        out.append(stitched_body)
    return "\n\n".join(out)


def is_truncation_continuation_nudge(message: Message) -> bool:
    """True when ``message`` is the loop's mid-turn output-length continuation reminder."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    if message.get("bcg_origin") == "user":
        return False
    try:
        txt = text_content(message.get("content")).lstrip()
    except UnsupportedHistory:
        return False
    return txt.startswith(_TRUNCATION_REMINDER_PREFIX)


def is_bcg_finalization_audit_nudge(message: Message) -> bool:
    """True when ``message`` is BCGObserver's one-shot pre-finalization epistemic audit."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    if message.get("bcg_origin") == "user":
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
            and isinstance(m_asst, dict)
            and m_asst.get("role") == "assistant"
            and not tool_calls(m_asst)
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

    def graph_turns(self) -> list[dict[str, str]]:
        parts = [_stitched_assistant_text([self.assistant, *self.continuations])]
        parts.extend(xml_json("tool_call", call) for call in self.calls.values())
        turns = [{"role": "assistant", "content": "\n\n".join(p for p in parts if p)}]
        if self.results:
            results = [
                xml_json(
                    "tool_result",
                    {
                        "tool_call_id": message.get("tool_call_id", ""),
                        "name": self.calls[message.get("tool_call_id", "")]["name"],
                        "content": text_content(message.get("content")),
                        "is_error": bool(message.get("is_error", False)),
                    },
                )
                for message in self.results
            ]
            # A parallel batch is ONE tool graph turn, paired by call id.
            turns.append({"role": "tool", "content": "\n\n".join(results)})
        return turns


@dataclass
class Projection:
    retained: list[Message]
    retained_indices: list[int]
    turns: list[dict[str, str]]
    question: str
    query: str
    evicted_steps: int
    # Indices in `turns`, before runtime prepends its graph system marker.
    # Keep empty-extraction and parallel-tool steps in the window as well.
    evicted_step_turn_indices: list[list[int]] = field(default_factory=list)
    # Original Assistant positions, for replacing a complete step in-place.
    evicted_step_message_indices: list[int] = field(default_factory=list)
    # 1-based Agent step numbers actually selected for compaction (supports non-contiguous selection).
    evicted_step_nums: list[int] = field(default_factory=list)
    # Turn indices in `turns` for ALL completed steps (1..N) when full shadow ingestion is used.
    all_step_turn_indices: list[list[int]] = field(default_factory=list)
    # Total completed Agent steps present in `messages`.
    total_steps: int = 0


def has_explicit_user_provenance(messages: list[Message]) -> bool:
    """True when the loop stamped genuine human inputs with ``bcg_origin='user'``."""
    return any(m.get("bcg_origin") == "user" for m in messages)


def is_human_user_message(message: Message, *, explicit_provenance: bool = False) -> bool:
    """Distinguish genuine human turns from runtime/observer control nudges and reports."""
    if message.get("role") != "user":
        return False
    origin = message.get("bcg_origin")
    if origin in {"agent_report", "runtime_nudge"} or message.get("transient"):
        return False
    if is_truncation_continuation_nudge(message) or is_bcg_finalization_audit_nudge(message):
        return False
    return origin == "user" if explicit_provenance else True


def _parse_history(
    messages: list[Message],
) -> tuple[list[Step], Step | None, list[tuple[int, str]], list[tuple[int, str]], list[int]]:
    """Validate and segment raw messages into complete Agent steps and user/report/nudge markers."""
    explicit_prov = has_explicit_user_provenance(messages)
    steps: list[Step] = []
    active: Step | None = None
    users: list[tuple[int, str]] = []
    reports: list[tuple[int, str]] = []
    nudges: list[int] = []
    seen_calls: set[str] = set()
    pending_cont_nudge_idx: int | None = None
    for index, message in enumerate(messages):
        role = message.get("role")
        if role in {"system", "developer"}:
            continue
        if role == "tool":
            pending_cont_nudge_idx = None
            call_id = message.get("tool_call_id")
            if active is None or call_id not in active.calls:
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
                    # keep out of graph ingestion so plan.turns stays strictly prefix-monotonic.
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


def partition(messages: list[Message], recent_turns: int, *, include_trailing_users: bool = False) -> Projection:
    """Pin human inputs; runtime nudges and host-tagged reports age out with steps."""
    steps, active, users, reports, nudges = _parse_history(messages)
    evicted = [] if recent_turns < 0 else steps[:-recent_turns] if recent_turns else steps[:]
    removed = {index for step in evicted for index in step.indices}
    first_step = min(
        (step.start for step in steps + ([active] if active else [])), default=len(messages)
    )
    frontier = max(
        [index for index, _ in users if index < first_step]
        + [index for step in evicted for index in step.indices],
        default=-1,
    )
    # Reports and runtime control nudges after the frontier remain visible for
    # the immediate next model call, then age out once a step completes after
    # them. Runtime nudges never enter graph construction.
    removed.update(index for index, _ in reports if index <= frontier)
    removed.update(index for index in nudges if index <= frontier)
    retained_indices = [index for index in range(len(messages)) if index not in removed]
    events = [
        # Compaction ingests new human follow-ups immediately while still
        # pinning them verbatim. Other modes keep their existing write timing.
        (index, [{"role": "user", "content": text}]) for index, text in users
        if index <= frontier or include_trailing_users
    ]
    events.extend((step.start, step.graph_turns()) for step in evicted)
    events.extend(
        (index, [{"role": "tool", "content": text}])
        for index, text in reports if index <= frontier
    )
    turns = []
    evicted_starts = {step.start for step in evicted}
    step_turn_indices = []
    for index, group in sorted(events):
        if index in evicted_starts:
            step_turn_indices.append(list(range(len(turns), len(turns) + len(group))))
        turns.extend(group)
    question = "\n\n".join(text for _, text in users)
    query_parts = [users[-1][1]] if users else []
    query_parts.extend(text for index, text in reports if index > frontier)
    for step in steps[len(evicted) :]:
        query_parts.extend(turn["content"] for turn in step.graph_turns())
    if active:
        query_parts.extend(turn["content"] for turn in active.graph_turns())
    return Projection(
        [messages[index] for index in retained_indices],
        retained_indices,
        turns,
        question,
        "\n\n".join(query_parts)[-8_000:] or question[-8_000:],
        len(evicted),
        step_turn_indices,
        [step.start for step in evicted],
        list(range(1, len(evicted) + 1)),
        step_turn_indices,
        len(steps),
    )


def partition_targeted(
    messages: list[Message],
    compacted_step_nums: Collection[int],
    *,
    include_trailing_users: bool = True,
) -> Projection:
    """Select an arbitrary (possibly non-contiguous) subset of completed steps for in-place compaction.

    Unlike prefix-only ``partition``, ``turns`` always contains ALL completed steps in
    chronological order so shadow online graph ingestion remains strictly prefix-monotonic.
    """
    steps, active, users, reports, nudges = _parse_history(messages)
    compacted_set = {
        s for s in compacted_step_nums if type(s) is int and 1 <= s <= len(steps)
    }
    evicted_pairs = [
        (idx + 1, step) for idx, step in enumerate(steps) if (idx + 1) in compacted_set
    ]
    evicted = [step for _, step in evicted_pairs]
    evicted_step_nums = [snum for snum, _ in evicted_pairs]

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

    all_frontier = max(
        [index for index, _ in users if index < first_step]
        + [index for step in steps for index in step.indices],
        default=-1,
    )
    events = [
        (index, [{"role": "user", "content": text}])
        for index, text in users
        if index <= all_frontier or include_trailing_users
    ]
    events.extend((step.start, step.graph_turns()) for step in steps)
    events.extend(
        (index, [{"role": "tool", "content": text}])
        for index, text in reports if index <= all_frontier
    )

    turns: list[dict[str, str]] = []
    start_to_step_num = {step.start: idx + 1 for idx, step in enumerate(steps)}
    all_step_turn_indices: list[list[int]] = [[] for _ in steps]
    for index, group in sorted(events):
        snum = start_to_step_num.get(index)
        if snum is not None:
            all_step_turn_indices[snum - 1] = list(range(len(turns), len(turns) + len(group)))
        turns.extend(group)

    evicted_step_turn_indices = [all_step_turn_indices[snum - 1] for snum in evicted_step_nums]
    question = "\n\n".join(text for _, text in users)
    query_parts = [users[-1][1]] if users else []
    query_parts.extend(text for index, text in reports if index > evict_frontier)
    for idx, step in enumerate(steps):
        if (idx + 1) not in compacted_set:
            query_parts.extend(turn["content"] for turn in step.graph_turns())
    if active:
        query_parts.extend(turn["content"] for turn in active.graph_turns())
    return Projection(
        [messages[index] for index in retained_indices],
        retained_indices,
        turns,
        question,
        "\n\n".join(query_parts)[-8_000:] or question[-8_000:],
        len(evicted),
        evicted_step_turn_indices,
        [step.start for step in evicted],
        evicted_step_nums,
        all_step_turn_indices,
        len(steps),
    )
