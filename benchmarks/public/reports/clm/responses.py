"""Stateless Responses transport for CLM's editable Chat-shaped history."""
from __future__ import annotations

from dataclasses import dataclass


REPLAY_POLICY = "retained_turns_until_edit_v1"


def _call_key(calls):
    return tuple((c["id"], c["function"]["name"], c["function"]["arguments"]) for c in calls)


@dataclass
class _Reply:
    calls: tuple
    content: str
    summary: str
    items: list[dict]

    def matches(self, calls, content, summary):
        return (self.calls, self.content, self.summary) == (calls, content, summary)


class ResponsesTransport:
    def __init__(self):
        # Maps *current harness message positions*, not text or saved wire logs,
        # to native items. Even two identical visible replies may have different ciphertext.
        self._retained: dict[int, _Reply] = {}
        self._append_at: int | None = None
        self._pending: _Reply | None = None

    def accepted_edit(self):
        # parse_back rebuilt the entire editable region as role/text. Only the
        # pending edit command is appended by the harness *after* this rewrite.
        self._retained.clear()
        self._append_at = None  # locate the edit command by its unique call ID
        if self._pending is not None and not self._pending.calls:
            self._pending = None

    def payload(self, chat: dict) -> dict:
        messages = chat["messages"]
        items = []
        retained = {}
        pending = set()
        for i, m in enumerate(messages):
            role, body = m["role"], m.get("content") or ""
            if role == "tool":
                if m.get("tool_call_id") not in pending:
                    raise ValueError("CLM tool result has no matching call")
                pending.remove(m["tool_call_id"])
                items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": body})
                continue
            if pending:
                raise ValueError("Missing CLM tool result")
            calls = m.get("tool_calls") or []
            pending.update(c["id"] for c in calls)
            summary = m.get("reasoning_content") or ""
            if role == "assistant":
                call_key = _call_key(calls)
                reply = self._retained.get(i)
                if i == self._append_at or (self._append_at is None and calls):
                    if self._pending and self._pending.matches(call_key, body, summary):
                        reply = self._pending
                if reply and reply.matches(call_key, body, summary):
                    retained[i] = reply
                    items.extend(reply.items)
                    continue
            # CLM edits are authoritative. Once a turn becomes a note, its old
            # call IDs and ciphertext must never be reconstructed from a log.
            if role == "assistant" and summary:
                body = "\n".join(part for part in (summary, body) if part)
            if body or role != "assistant":
                items.append({"role": role, "content": body})
            for c in calls:
                items.append({"type": "function_call", "call_id": c["id"],
                              "name": c["function"]["name"], "arguments": c["function"]["arguments"]})
        if pending:
            raise ValueError("Missing CLM tool result")

        # Commit only after validating the history. A rollback removes the
        # discarded suffix here; retries of the same input retain the same items.
        self._retained = retained
        self._pending = None
        self._append_at = len(messages)
        request = {"model": chat["model"], "input": items, "store": False,
                   "reasoning": {"summary": "auto"}, "include": ["reasoning.encrypted_content"],
                   "max_output_tokens": chat.get("max_completion_tokens") or chat["max_tokens"]}
        if chat.get("reasoning_effort") is not None:
            request["reasoning"]["effort"] = chat["reasoning_effort"]
        for k in ("temperature", "top_p"):
            if k in chat:
                request[k] = chat[k]
        if chat.get("tools"):
            request["tools"] = [{"type": "function", **t["function"]} for t in chat["tools"]]
            request["parallel_tool_calls"] = False  # The CLM harness executes one Bash command per turn.
        return request

    def for_harness(self, response: dict) -> dict:
        """Return an ordinary Chat completion; only the readable summary reaches CLM."""
        if response.get("status") not in {"completed", "incomplete"}:
            raise ValueError("Unsuccessful Responses result")
        texts, summaries, calls, replay = [], [], [], []
        for item in response["output"]:
            kind = item["type"]
            if kind == "reasoning":
                parts = item.get("summary") or []
                summaries.extend(s["text"] for s in parts if s.get("type") == "summary_text" and s.get("text"))
                if item.get("encrypted_content"):
                    replay.append({k: v for k, v in item.items() if k in
                                   {"type", "id", "summary", "encrypted_content", "content", "status"} and v is not None})
                else:
                    # A bare item ID is not a valid substitute in store=False mode.
                    plain = "\n".join(s["text"] for s in parts if s.get("text"))
                    if plain:
                        replay.append({"role": "assistant", "content": plain})
            elif kind == "message":
                body = "\n".join(b.get("text") or b.get("refusal") or "" for b in item["content"])
                if body:
                    texts.append(body)
                    replay.append({k: v for k, v in item.items()
                                   if k in {"type", "role", "id", "content", "phase", "status"} and v is not None})
            elif kind == "function_call" and item.get("status") != "incomplete":
                fn = {k: item[k] for k in ("name", "arguments")}
                calls.append({"type": "function", "id": item["call_id"], "function": fn})
                replay.append({k: item[k] for k in ("type", "call_id", "name", "arguments", "id", "status")
                               if item.get(k) is not None})
        content, summary = "\n".join(texts), "\n".join(summaries)
        msg = {"role": "assistant", "content": content or None}
        if summary:
            msg["reasoning_content"] = summary
        if calls:
            msg["tool_calls"] = calls
        self._pending = _Reply(_call_key(calls), content, summary, replay) if replay else None
        reason = "tool_calls" if calls else ("length" if response["status"] == "incomplete" else "stop")
        usage = response.get("usage") or {}
        return {"id": response["id"], "object": "chat.completion", "created": response.get("created_at", 0),
                "model": response["model"], "choices": [{"index": 0, "message": msg, "finish_reason": reason}],
                "usage": {dst: usage[src] for src, dst in (
                    ("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                    ("total_tokens", "total_tokens"), ("input_tokens_details", "prompt_tokens_details"),
                    ("output_tokens_details", "completion_tokens_details")) if usage.get(src) is not None}}
