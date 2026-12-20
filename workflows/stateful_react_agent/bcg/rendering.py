"""Shared graph rendering and the exact character budget used by selectors."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Collection
from html import escape
from typing import Any

from .client import GraphError

RENDER_STYLES = ("v0", "split", "split_confidence", "v1")
SPLIT_STYLES = frozenset({"split", "split_confidence"})

GRAPH_OVERHEAD = len("<belief_graph>\n## Beliefs\n\n## Relations\n</belief_graph>")

SPLIT_ACTIONS_HEADER = "## Completed actions - already done, do not repeat"
# Worst case: the actions section is present. Selectors budget against this,
# so a strict split render can never exceed what they computed. With no action
# node the block is shorter by len(SPLIT_ACTIONS_HEADER) + 2.
SPLIT_GRAPH_OVERHEAD = len(
    "<belief_graph>\n" + SPLIT_ACTIONS_HEADER + "\n\n## Findings\n\n## Relations\n</belief_graph>"
)


def graph_overhead(style: str = "v0") -> int:
    # V1 adds step/thought/findings headings, inline edges and confidence.
    # PCST's final strict render remains the authoritative budget check.
    if style == "v1":
        return SPLIT_GRAPH_OVERHEAD + 64
    return SPLIT_GRAPH_OVERHEAD if style in SPLIT_STYLES else GRAPH_OVERHEAD


def node_line(node: dict[str, Any]) -> str:
    content = node.get("belief") or node.get("decision")
    if not isinstance(content, str) or not content:
        raise GraphError("selected_node_has_no_text")
    confidence = node.get("confidence")
    suffix = (
        f" (confidence {confidence})"
        if isinstance(confidence, (float, int))
        and not isinstance(confidence, bool)
        and math.isfinite(confidence)
        else ""
    )
    return f"- [B{node['id']}] {escape(content, quote=False)}{suffix}"


# Node classification is a presentation decision made here, not on the graph
# server. Only nodes that record ISSUING a call are actions. A node describing
# what a tool returned is a finding: it carries evidence the model must read.
_CALL_RE = re.compile(
    r"(is using (?P<tool1>\w+) to (search|fetch|call|query|look)"
    r"|is calling the (?P<tool2>\w+) tool"
    r"|tool call to (?P<tool3>\w+))",
    re.I,
)
# Which tool a result node came from, used only to label a dead end.
_TOOL_NAME_RE = re.compile(r"\bthe (?P<tool>\w+) tool\b", re.I)
# The query inside an action node: ... to search for \"foo bar\".
_QUERY_RE = re.compile(
    r'(?:search(?:ing)? for|query|fetch(?:ing)?)\s*[:\s]\s*\\?"(.+?)\\?"\s*\.?\s*$',
    re.I,
)
# A result that carried no usable content; recorded as a dead end.
_BLOCKED_RE = re.compile(
    r"\[BLOCKED\]|source is unavailable|blocked for this task|unavailable for this task",
    re.I,
)


def classify_node(node: dict[str, Any]) -> dict[str, Any]:
    """Return how the split style presents one node (action/blocked/finding)."""
    content = node.get("belief") or node.get("decision")
    if not isinstance(content, str) or not content:
        raise GraphError("selected_node_has_no_text")
    call = _CALL_RE.search(content)
    blocked = bool(_BLOCKED_RE.search(content))
    tool = node.get("tool_name")
    if not tool and call:
        tool = next((call.group(g) for g in ("tool1", "tool2", "tool3") if call.group(g)), None)
    if not tool and blocked:
        named = _TOOL_NAME_RE.search(content)
        tool = named.group("tool") if named else None
    query = None
    if call:
        found = _QUERY_RE.search(content)
        if found:
            query = found.group(1)
    source = node.get("source")
    turn_id = source.get("turn_id") if isinstance(source, dict) else None
    return {
        "is_action": bool(call) or blocked,
        "blocked": blocked,
        "tool": str(tool) if tool else None,
        "query": query,
        "turn_id": turn_id if type(turn_id) is int else None,
    }


def action_line(node: dict[str, Any], info: dict[str, Any] | None = None) -> str:
    """Compact action line: template prose and confidence are dropped."""
    info = info or classify_node(node)
    tool = escape(info["tool"] or "tool", quote=False)
    if info["query"]:
        query = escape(info["query"], quote=False)
        line = f'- [B{node["id"]}] {tool} "{query}"'
        if info["blocked"]:
            line += " (blocked source)"
        return line
    if info["blocked"]:
        return f"- [B{node['id']}] {tool} returned a blocked source"
    content = node.get("belief") or node.get("decision")
    if not isinstance(content, str) or not content:
        raise GraphError("selected_node_has_no_text")
    return f"- [B{node['id']}] {escape(content, quote=False)}"


# split_confidence: the number is replaced by a three-tier label. The tier is
# read from the final propagated confidence only (source/stance prior, plus
# independent evidence and relation factors), so it stays consistent with
# whatever prior table the construction server uses. Ordered strongest first.
CONFIDENCE_LABELS = ("high confidence", "medium confidence", "low confidence")
# Inclusive lower bounds. With the default priors: scholarly/official sources
# stated as confirmed land in high; single general-web sources and the agent's
# own inferences in medium; possible/doubtful claims and failed results in low.
HIGH_CONFIDENCE_THRESHOLD = 0.70
LOW_CONFIDENCE_THRESHOLD = 0.50


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def confidence_thresholds() -> tuple[float, float]:
    """(high, low) bounds; BCG_CONFIDENCE_HIGH / BCG_CONFIDENCE_LOW override."""
    def read(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be a number in [0, 1]") from exc
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be a number in [0, 1]")
        return value

    high = read("BCG_CONFIDENCE_HIGH", HIGH_CONFIDENCE_THRESHOLD)
    low = read("BCG_CONFIDENCE_LOW", LOW_CONFIDENCE_THRESHOLD)
    if low > high:
        raise ValueError("BCG_CONFIDENCE_LOW must not exceed BCG_CONFIDENCE_HIGH")
    return high, low


def confidence_label(node: dict[str, Any]) -> str | None:
    """high/medium/low confidence for an entire node, or None without a number."""
    confidence = _number(node.get("confidence"))
    if confidence is None:
        return None
    high, low = confidence_thresholds()
    if confidence >= high:
        return "high confidence"
    if confidence >= low:
        return "medium confidence"
    return "low confidence"


def finding_line(node: dict[str, Any], style: str = "v0") -> str:
    """A Findings / Beliefs line. Only split_confidence changes the suffix."""
    if style != "split_confidence":
        return node_line(node)
    content = node.get("belief") or node.get("decision")
    if not isinstance(content, str) or not content:
        raise GraphError("selected_node_has_no_text")
    label = confidence_label(node)
    suffix = f" ({label})" if label else ""
    return f"- [B{node['id']}] {escape(content, quote=False)}{suffix}"


def styled_node_line(node: dict[str, Any], style: str = "v0") -> str:
    """The exact line a node occupies in the rendered block of this style."""
    if style == "v1":
        return v1_node_line(node, [], action=_v1_action(node))
    if style in SPLIT_STYLES and classify_node(node)["is_action"]:
        return action_line(node)
    return finding_line(node, style)


_MECHANICAL_SAME_SOURCE_RE = re.compile(r"^\[(?:same_source|reuses_source|reuses_url)[:\]]", re.I)
_SC_URL_TAG_RE = re.compile(r"\[(S\d{1,3})\s+(https?://[^\]]+)\]")
_RULE_WRAPPER_PREFIX_RE = re.compile(
    r"^The\s+\w+\s+tool\s+returned(?:\s+\d+\s+result\(s\)\.?\s*(?:The bounded graph summary contains:)?|\s*:)\s*",
    re.I,
)
_RULE_RESULT_MAX_CHARS = 320
_VERBATIM_RULE_RESULT_MAX_CHARS = 3200
_VERBATIM_RULE_TOOLS = frozenset({"run_python_code", "bash"})
_RECOVERY_AUDIT_TOOLS = frozenset({"bcg_recover", "recover_result"})


def _compact_v1_action_body(node: dict[str, Any], info: dict[str, Any]) -> str | None:
    """Format tool-call actions concisely from structured arguments when available."""
    tool = escape(str(node.get("tool_name") or info["tool"] or "tool"), quote=False)
    args = node.get("tool_arguments") if isinstance(node.get("tool_arguments"), dict) else {}
    query = (
        node.get("query")
        or info["query"]
        or args.get("q")
        or args.get("query")
        or args.get("search_query")
    )
    if isinstance(query, list):
        query = ", ".join(str(x) for x in query[:5])
    if tool == "web_fetch" and isinstance(args.get("url"), str) and args["url"].strip():
        return f'web_fetch "{escape(args["url"].strip(), quote=False)}"'
    if tool == "read_source" and isinstance(args.get("source_id"), str) and args["source_id"].strip():
        sid = escape(args["source_id"].strip(), quote=False)
        sl, el = args.get("start_line"), args.get("end_line")
        if sl is not None and el is not None:
            rng = f" L{sl}-{el}"
        elif sl is not None:
            rng = f" L{sl}+"
        else:
            rng = ""
        return f"read_source {sid}{rng}"
    if tool == "find_in_source" and isinstance(args.get("source_id"), str) and args["source_id"].strip():
        sid = escape(args["source_id"].strip(), quote=False)
        q_str = " ".join(str(query or "").split()).strip()
        if len(q_str) > 100:
            q_str = q_str[:97].rstrip() + "..."
        return f'find_in_source {sid} "{escape(q_str, quote=False)}"' if q_str else f"find_in_source {sid}"
    if tool in {"bcg_recover", "recover_result"}:
        bid = args.get("belief_id")
        off = args.get("offset")
        if bid is not None:
            off_part = f" offset={int(off)}" if isinstance(off, int) and off > 0 else ""
            return f"{tool} B{escape(str(bid), quote=False)}{off_part}"
    if tool in {"run_python_code", "bash"}:
        code = str(args.get("code") or args.get("command") or "").strip()
        if code:
            snippet = " ".join(code.splitlines()[:2]).strip()
            if len(snippet) > 100:
                snippet = snippet[:97].rstrip() + "..."
            return f'{tool} "{escape(snippet, quote=False)}"'
    if isinstance(query, str) and query.strip():
        q_str = " ".join(query.split()).strip()
        if len(q_str) > 120:
            q_str = q_str[:117].rstrip() + "..."
        return f'{tool} "{escape(q_str, quote=False)}"'
    return None


def _clean_rule_result_body(node: dict[str, Any], raw_body: str) -> str:
    """Strip noisy rule-fallback tool-wrapper boilerplate and cap un-distilled dumps.

    Verbatim computation tools (``run_python_code``, ``bash``) retain their multiline
    tabular layout up to 3,200 chars, whereas transient recovery replays (``bcg_recover``)
    collapse to a 1-line audit record once the step is compacted.
    """
    cleaned = _RULE_WRAPPER_PREFIX_RE.sub("", raw_body).strip() or raw_body
    if node.get("extraction_method") != "rule_tool_result":
        return cleaned
    tool_low = str(node.get("tool_name") or "").strip().lower()
    if tool_low in _RECOVERY_AUDIT_TOOLS:
        from bcg.construct._shared.tool_results import summarize_recovery_audit_line

        return summarize_recovery_audit_line(cleaned)
    if tool_low in _VERBATIM_RULE_TOOLS:
        lines = [ln.rstrip() for ln in cleaned.splitlines()]
        verbatim = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if len(verbatim) <= _VERBATIM_RULE_RESULT_MAX_CHARS:
            return verbatim
        head_b = int(_VERBATIM_RULE_RESULT_MAX_CHARS * 0.72)
        tail_b = max(200, _VERBATIM_RULE_RESULT_MAX_CHARS - head_b - 9)
        return verbatim[:head_b].rstrip() + "\n...\n" + verbatim[-tail_b:].lstrip()
    compact = " ".join(cleaned.split()).strip()
    if len(compact) <= _RULE_RESULT_MAX_CHARS:
        return compact
    return compact[: _RULE_RESULT_MAX_CHARS - 3].rstrip() + "..."


_SEARCH_REDIRECT_URL_RE = re.compile(
    r"^https?://(?:www\.)?(?:google\.[a-z.]+/(?:goto|url)\b|bing\.com/ck/\b|duckduckgo\.com/l/\b|r\.search\.yahoo\.com/)",
    re.I,
)


def _format_v1_node_body(
    node: dict[str, Any],
    content: str,
    *,
    action: bool,
    compact_actions: bool,
    append_missing_source_cache: bool,
    compact_source_tags: bool,
    clean_rule_results: bool,
    seen_source_urls: set[str] | None,
    append_search_source_urls: bool = False,
) -> str:
    """Format the textual body of a v1 node (compact action or clean finding)."""
    if action:
        info = classify_node(node)
        if compact_actions:
            compact_body = _compact_v1_action_body(node, info)
            if compact_body:
                return compact_body
        tool = escape(str(node.get("tool_name") or info["tool"] or "tool"), quote=False)
        query = node.get("query") or info["query"]
        if not query and isinstance(node.get("tool_arguments"), dict):
            args = node["tool_arguments"]
            query = args.get("query") or args.get("search_query")
        if isinstance(query, str) and query:
            return f'{tool} "{escape(query, quote=False)}"'
        return escape(content, quote=False)

    raw_body = _clean_rule_result_body(node, content) if clean_rule_results else content
    if compact_source_tags:
        raw_body = _SC_URL_TAG_RE.sub(r"[\1]", raw_body)
    elif seen_source_urls is not None:
        def _dedup_sc(match: re.Match[str]) -> str:
            sid_m, url_m = match.group(1), match.group(2).strip()
            if url_m in seen_source_urls:
                return f"[{sid_m}]"
            seen_source_urls.add(url_m)
            return match.group(0)
        raw_body = _SC_URL_TAG_RE.sub(_dedup_sc, raw_body)
    body = escape(raw_body, quote=False)
    if not append_missing_source_cache:
        return body

    sc = node.get("source_cache")
    if not isinstance(sc, dict):
        if append_search_source_urls and node.get("role") == "tool":
            raw_u = str(node.get("source_url") or "").strip()
            if (
                raw_u.startswith(("http://", "https://"))
                and len(raw_u) <= 180
                and not _SEARCH_REDIRECT_URL_RE.match(raw_u)
                and raw_u not in raw_body
            ):
                if seen_source_urls is None or raw_u not in seen_source_urls:
                    if seen_source_urls is not None:
                        seen_source_urls.add(raw_u)
                    return f"{body} [URL: {escape(raw_u, quote=False)}]"
        return body
    sid = str(sc.get("source_id") or "").strip()
    if not sid or f"[{sid}" in body or f"({sid}" in body:
        return body
    if compact_source_tags:
        sid_tag = sid
    else:
        url = str(sc.get("url") or "").strip()
        if seen_source_urls is not None and url:
            if url in seen_source_urls:
                sid_tag = sid
            else:
                seen_source_urls.add(url)
                sid_tag = f"{sid} {url}"
        else:
            sid_tag = f"{sid} {url}".strip()
    return f"{body} [{escape(sid_tag, quote=False)}]"


def _format_v1_edge_metadata(
    edges: list[dict[str, Any]],
    *,
    max_edge_note_chars: int | None,
    note_edge_types: Collection[str] | None,
    edge_target_labels: dict[int, str] | None,
) -> list[str]:
    """Format inline outgoing v1 edge entries with optional target tags and note caps."""
    out: list[str] = []
    for edge in edges:
        target_label = edge_target_labels.get(edge["to_id"]) if edge_target_labels else None
        target_suffix = f" ({escape(target_label, quote=False)})" if target_label else ""
        relation = f'[B{edge["from_id"]}] {edge["type"]} [B{edge["to_id"]}]{target_suffix}'
        include_note = note_edge_types is None or edge.get("type") in note_edge_types
        raw_note = edge.get("note") if include_note else None
        if isinstance(raw_note, str) and raw_note:
            note_txt = " ".join(raw_note.split()).strip() if max_edge_note_chars is not None else raw_note
            if max_edge_note_chars is not None and len(note_txt) > max_edge_note_chars:
                note_txt = note_txt[: max(20, max_edge_note_chars - 3)].rstrip() + "..."
            if note_txt:
                relation += ": " + escape(note_txt, quote=False)
        out.append(relation)
    return out


def v1_node_line(
    node: dict[str, Any],
    edges: list[dict[str, Any]],
    *,
    action: bool = False,
    include_confidence: bool = True,
    compact_actions: bool = False,
    max_edge_note_chars: int | None = None,
    note_edge_types: Collection[str] | None = None,
    append_missing_source_cache: bool = False,
    compact_source_tags: bool = False,
    clean_rule_results: bool = False,
    edge_target_labels: dict[int, str] | None = None,
    seen_source_urls: set[str] | None = None,
    append_search_source_urls: bool = False,
) -> str:
    """A v1 node with optional confidence and outgoing relations in its header.

    Multiline result content stays *within one node*. Metadata appears before
    the result body so a confidence tier cannot look attached to its last hit.
    """
    content = node.get("belief") or node.get("decision")
    if not isinstance(content, str) or not content:
        raise GraphError("selected_node_has_no_text")
    body = _format_v1_node_body(
        node,
        content,
        action=action,
        compact_actions=compact_actions,
        append_missing_source_cache=append_missing_source_cache,
        compact_source_tags=compact_source_tags,
        clean_rule_results=clean_rule_results,
        seen_source_urls=seen_source_urls,
        append_search_source_urls=append_search_source_urls,
    )
    label = confidence_label(node) if include_confidence else None
    metadata = ([label] if label else []) + _format_v1_edge_metadata(
        edges,
        max_edge_note_chars=max_edge_note_chars,
        note_edge_types=note_edge_types,
        edge_target_labels=edge_target_labels,
    )
    suffix = f' ({"; ".join(metadata)})' if metadata else ""
    # Metadata on the opening line, not on the last search result line.
    opening, sep, remainder = body.partition("\n")
    return f'[B{node["id"]}] {opening}{suffix}' + (sep + remainder if sep else "")


def _v1_blocked_result(node: dict[str, Any]) -> bool:
    """Suppress redundant result nodes, never the issuing action itself."""
    if node.get("role") != "tool" and node.get("extraction_method") not in {
        "rule_tool_result", "compact_llm_tool_result"
    }:
        return False
    content = node.get("belief") or node.get("decision") or ""
    return bool(_BLOCKED_RE.search(content)) or bool(re.search(
        r"\bblocked source\b", content, re.I
    ))


def _v1_action(node: dict[str, Any]) -> bool:
    return (node.get("extraction_method") == "rule_tool_call"
            or (node.get("role") == "assistant" and
                (bool(node.get("query")) or classify_node(node)["is_action"])))


def _v1_turn(node: dict[str, Any]) -> int | None:
    source = node.get("source")
    turn = source.get("turn_id") if isinstance(source, dict) else None
    return turn if type(turn) is int else None


def render_v1_block(
    nodes: dict[int, dict[str, Any]],
    kept: list[int],
    edges: list[dict[str, Any]],
    *,
    allow_external_edges: bool = False,
    absolute_step: int | None = None,
    include_confidence: bool = True,
    compact_actions: bool = False,
    drop_mechanical_edges: bool = False,
    max_edge_note_chars: int | None = None,
    note_edge_types: Collection[str] | None = None,
    append_missing_source_cache: bool = False,
    dedup_step_urls: bool = False,
    compact_source_tags: bool = False,
    clean_rule_results: bool = False,
    markdown_layout: bool = False,
    omit_empty_actions: bool = False,
    edge_target_labels: dict[int, str] | None = None,
    append_search_source_urls: bool = False,
) -> tuple[str, list[int]]:
    """Chronological step -> assistant thought -> calls -> paired tool findings.

    Match result to call by explicit tool_call_id first, then depends_on edge,
    then tool name/turn proximity. A missing call still preserves the finding.
    """
    visible = [i for i in kept if not _v1_blocked_result(nodes[i])]
    visible_set = set(visible)
    raw_selected_edges = [
        e for e in edges
        if e["from_id"] in visible_set and (allow_external_edges or e["to_id"] in visible_set)
    ]
    pairing_outgoing: dict[int, list[dict[str, Any]]] = {i: [] for i in visible}
    for edge in raw_selected_edges:
        pairing_outgoing[edge["from_id"]].append(edge)
    for values in pairing_outgoing.values():
        values.sort(key=lambda e: e["id"])

    if drop_mechanical_edges:
        selected_edges = [
            e for e in raw_selected_edges
            if not (
                e.get("type") == "depends_on"
                and (nodes.get(e["to_id"]) or {}).get("extraction_method") == "rule_tool_call"
            )
            and not _MECHANICAL_SAME_SOURCE_RE.match(str(e.get("note") or "").strip())
        ]
    else:
        selected_edges = raw_selected_edges

    outgoing: dict[int, list[dict[str, Any]]] = {i: [] for i in visible}
    for edge in selected_edges:
        outgoing[edge["from_id"]].append(edge)
    for values in outgoing.values():
        if drop_mechanical_edges:
            values.sort(key=lambda e: (0 if e.get("type") == "contradicts" else 1, e["id"]))
        else:
            values.sort(key=lambda e: e["id"])

    action_ids = [i for i in visible if _v1_action(nodes[i])]
    result_ids = [i for i in visible if nodes[i].get("role") == "tool" and i not in action_ids]
    thought_ids = [i for i in visible if i not in action_ids and i not in result_ids
                   and nodes[i].get("role") == "assistant"]
    context_ids = [i for i in visible if i not in action_ids and i not in result_ids
                   and i not in thought_ids]
    def sortkey(i: int) -> tuple[int, int]:
        t = _v1_turn(nodes[i])
        return (t if t is not None else 10**9, i)
    action_ids.sort(key=sortkey)
    thought_ids.sort(key=sortkey)
    context_ids.sort(key=sortkey)
    result_ids.sort(key=sortkey)

    # Use assistant turn IDs as the step boundary. When thought extraction is
    # empty, code-owned tool-call nodes still establish the assistant turn.
    assistant_turns = sorted({_v1_turn(nodes[i]) for i in action_ids + thought_ids
                              if _v1_turn(nodes[i]) is not None and nodes[i].get("role") != "user"})
    if not assistant_turns:
        assistant_turns = sorted({_v1_turn(nodes[i]) for i in visible
                                  if _v1_turn(nodes[i]) is not None})
    if not assistant_turns:
        assistant_turns = [0]

    def step_for(i: int) -> int:
        turn = _v1_turn(nodes[i])
        if turn is None:
            return len(assistant_turns) - 1
        prior = [index for index, start in enumerate(assistant_turns) if start <= turn]
        return prior[-1] if prior else 0

    def _match_action(rid: int, out_edges: list[dict[str, Any]], *, fallback_first: bool) -> int | None:
        result = nodes[rid]
        candidates = [aid for aid in action_ids if step_for(aid) == step_for(rid)]
        if not candidates:
            return None
        tcid = result.get("tool_call_id")
        if tcid:
            match = next((aid for aid in candidates if nodes[aid].get("tool_call_id") == tcid), None)
            if match is not None:
                return match
        match = next(
            (e["to_id"] for e in out_edges if e["type"] == "depends_on" and e["to_id"] in candidates),
            None,
        )
        if match is not None:
            return match
        tname = result.get("tool_name")
        same_tool = [aid for aid in candidates if tname and nodes[aid].get("tool_name") == tname]
        if same_tool:
            return same_tool[0]
        return candidates[0] if fallback_first else None

    paired: dict[int, list[int]] = {i: [] for i in action_ids}
    orphan_results: list[int] = []
    for rid in result_ids:
        match = _match_action(rid, pairing_outgoing[rid], fallback_first=True)
        if match is None:
            orphan_results.append(rid)
        else:
            paired[match].append(rid)

    blocked_actions: set[int] = set()
    for rid in kept:
        if not _v1_blocked_result(nodes[rid]):
            continue
        rid_edges = [e for e in edges if e["from_id"] == rid]
        match = _match_action(rid, rid_edges, fallback_first=False)
        if match is not None:
            blocked_actions.add(match)

    def _fmt_node(nid: int, *, action: bool = False, seen_urls: set[str] | None = None) -> str:
        return v1_node_line(
            nodes[nid],
            outgoing[nid],
            action=action,
            include_confidence=include_confidence,
            compact_actions=compact_actions,
            max_edge_note_chars=max_edge_note_chars,
            note_edge_types=note_edge_types,
            append_missing_source_cache=append_missing_source_cache,
            compact_source_tags=compact_source_tags,
            clean_rule_results=clean_rule_results,
            edge_target_labels=edge_target_labels,
            seen_source_urls=seen_urls,
            append_search_source_urls=append_search_source_urls,
        )

    def _action_source_suffix(action_id: int) -> str:
        args = nodes[action_id].get("tool_arguments")
        action_sid = str(args.get("source_id") or "").strip() if isinstance(args, dict) else ""
        sids: list[str] = []
        for rid in paired[action_id]:
            sc = nodes[rid].get("source_cache")
            sid = str(sc.get("source_id") or "").strip() if isinstance(sc, dict) else ""
            if sid and sid != action_sid and sid not in sids:
                sids.append(sid)
        if not sids:
            return ""
        return " → " + " ".join(f"[{escape(sid, quote=False)}]" for sid in sids)

    lines = ["<belief_graph>"]
    rendered_ids: set[int] = set()
    any_step_rendered = False
    for index in range(len(assistant_turns)):
        members = [i for i in visible if step_for(i) == index]
        if not members:
            continue
        step_contexts = [i for i in context_ids if i in members]
        step_thoughts = [i for i in thought_ids if i in members]
        step_actions = [
            i for i in action_ids
            if i in members and (not omit_empty_actions or bool(paired[i]))
        ]
        step_orphans = [rid for rid in orphan_results if rid in members]
        if markdown_layout and not (step_contexts or step_thoughts or step_actions or step_orphans):
            continue

        any_step_rendered = True
        step_seen_urls: set[str] | None = (
            set() if ((dedup_step_urls and not compact_source_tags) or append_search_source_urls) else None
        )
        if step_seen_urls is not None:
            for aid in step_actions:
                args = nodes[aid].get("tool_arguments")
                if isinstance(args, dict) and isinstance(args.get("url"), str) and args["url"].strip():
                    step_seen_urls.add(args["url"].strip())

        step_label = f"Step {absolute_step}" if absolute_step is not None else f"Step t-{len(assistant_turns) - index}"
        if markdown_layout:
            lines.append(f"## {step_label}")
            if step_contexts:
                lines.append("### Context")
                for i in step_contexts:
                    rendered_ids.add(i)
                    lines.append("- " + _fmt_node(i, seen_urls=step_seen_urls).replace("\n", "\n  "))
            if step_thoughts:
                lines.append("### Thought")
                for i in step_thoughts:
                    rendered_ids.add(i)
                    lines.append("- " + _fmt_node(i, seen_urls=step_seen_urls).replace("\n", "\n  "))
            if step_actions or step_orphans:
                lines.append("### Actions & Findings")
                for i in step_actions:
                    rendered_ids.add(i)
                    line = _fmt_node(i, action=True)
                    src_tag = _action_source_suffix(i)
                    if src_tag:
                        first, sep, rest = line.partition(" (")
                        line = first + src_tag + (" (" + rest if sep else "")
                    lines.append("- " + line.replace("\n", "\n  "))
                    for rid in paired[i]:
                        rendered_ids.add(rid)
                        lines.append("  - " + _fmt_node(rid, seen_urls=step_seen_urls).replace("\n", "\n    "))
                for rid in step_orphans:
                    rendered_ids.add(rid)
                    lines.append("- " + _fmt_node(rid, seen_urls=step_seen_urls).replace("\n", "\n  "))
            continue

        lines.append(step_label)
        if step_contexts:
            lines.append("  Context:")
            for i in step_contexts:
                rendered_ids.add(i)
                lines.append("    " + _fmt_node(i, seen_urls=step_seen_urls).replace("\n", "\n    "))
        if step_thoughts or not compact_actions:
            lines.append("  Thought:")
            for i in step_thoughts:
                rendered_ids.add(i)
                lines.append("    " + _fmt_node(i, seen_urls=step_seen_urls).replace("\n", "\n    "))
        for i in step_actions:
            rendered_ids.add(i)
            line = _fmt_node(i, action=True)
            if i in blocked_actions:
                first, sep, rest = line.partition(" (")
                line = first + " → BLOCKED" + (" (" + rest if sep else "")
            lines.append("  - " + line.replace("\n", "\n    "))
            if paired[i]:
                lines.append("    Findings:")
                for rid in paired[i]:
                    rendered_ids.add(rid)
                    lines.append("      " + _fmt_node(rid, seen_urls=step_seen_urls).replace("\n", "\n      "))
        if step_orphans:
            lines.append("  Findings:")
            for rid in step_orphans:
                rendered_ids.add(rid)
                lines.append("    " + _fmt_node(rid, seen_urls=step_seen_urls).replace("\n", "\n    "))
        lines.append("")
    if not any_step_rendered:
        return "", []
    lines.append("</belief_graph>")
    kept_edge_ids = [
        e["id"] for e in selected_edges
        if (not markdown_layout and not omit_empty_actions) or e["from_id"] in rendered_ids
    ]
    return "\n".join(lines), kept_edge_ids


def relation_line(edge: dict[str, Any]) -> str:
    line = f"- [B{edge['from_id']}] {edge['type']} [B{edge['to_id']}]"
    if isinstance(edge.get("note"), str) and edge["note"]:
        line += ": " + escape(edge["note"], quote=False)
    return line


def _nodes(snapshot: dict[str, Any]) -> dict[int, dict[str, Any]]:
    nodes = snapshot.get("nodes")
    if nodes is None:
        beliefs, decisions = snapshot.get("beliefs", []), snapshot.get("decisions", [])
        if not isinstance(beliefs, list) or not isinstance(decisions, list):
            raise GraphError("invalid_graph_nodes")
        nodes = beliefs + decisions
    if not isinstance(nodes, list):
        raise GraphError("invalid_graph_nodes")
    return {
        node["id"]: node for node in nodes if isinstance(node, dict) and type(node.get("id")) is int
    }


def full_graph_selection(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Include the entire acknowledged snapshot, without ranking or filtering."""
    relations = snapshot.get("relations", [])
    if not isinstance(relations, list) or any(
        not isinstance(edge, dict) or type(edge.get("id")) is not int for edge in relations
    ):
        raise GraphError("invalid_graph_relations")
    return {
        "strategy": "all",
        "problem_id": snapshot.get("problem_id"),
        "node_ids": sorted(_nodes(snapshot)),
        "relation_ids": sorted(edge["id"] for edge in relations),
    }


def _finding_order(ids: list[int], selection: dict[str, Any]) -> list[int]:
    """Most relevant first: PCST prizes when present, else the selector's order."""
    order = list(dict.fromkeys(ids))
    prizes = selection.get("selected_prizes")
    if isinstance(prizes, dict) and prizes:
        def prize(node_id: int) -> float:
            value = prizes.get(str(node_id), prizes.get(node_id, 0.0))
            return float(value) if isinstance(value, (int, float)) else 0.0

        order.sort(key=lambda i: (-prize(i), i))
    return order


def checked_graph_selection(
    snapshot: dict[str, Any], selection: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Check endpoints across the whole selection, even when rendered in separate messages."""
    ids, relation_ids = selection.get("node_ids"), selection.get("relation_ids")
    if (
        not isinstance(ids, list)
        or not isinstance(relation_ids, list)
        or not all(type(i) is int for i in ids + relation_ids)
    ):
        raise GraphError("invalid_selection_ids")
    nodes = _nodes(snapshot)
    selected_nodes = set(ids)
    if not selected_nodes <= nodes.keys():
        raise GraphError("selected_node_missing")
    relations = snapshot.get("relations", [])
    if not isinstance(relations, list):
        raise GraphError("invalid_graph_relations")
    edges = {r["id"]: r for r in relations if isinstance(r, dict) and type(r.get("id")) is int}
    if not set(relation_ids) <= edges.keys():
        raise GraphError("selected_relation_missing")
    for relation_id in relation_ids:
        edge = edges[relation_id]
        if (
            edge.get("from_id") not in selected_nodes
            or edge.get("to_id") not in selected_nodes
            or edge.get("type") not in {"depends_on", "supplements", "contradicts"}
        ):
            raise GraphError("invalid_selected_relation")
    return nodes, edges


def render_graph(
    snapshot: dict[str, Any],
    selection: dict[str, Any],
    budget: int | None,
    *,
    strict: bool = False,
    style: str = "v0",
) -> tuple[str, list[int], list[int]]:
    """Render real nodes/edges; None disables the cap for full-graph injection."""
    if style not in RENDER_STYLES:
        raise GraphError("invalid_render_style")
    nodes, edges = checked_graph_selection(snapshot, selection)
    ids, relation_ids = selection["node_ids"], selection["relation_ids"]
    node_lines: dict[int, str] = {}
    for node_id in dict.fromkeys(ids):
        node_lines[node_id] = node_line(nodes[node_id])

    def relations_for(kept: list[int]) -> list[int]:
        keeping = set(kept)
        return [
            rid
            for rid in dict.fromkeys(relation_ids)
            if edges[rid]["from_id"] in keeping and edges[rid]["to_id"] in keeping
        ]

    def block_v0(kept: list[int]) -> tuple[str, list[int]]:
        """Baseline layout; byte-identical to the pre-split renderer."""
        chosen = relations_for(kept)
        lines = [
            "<belief_graph>",
            "## Beliefs",
            *(node_lines[i] for i in sorted(kept)),
            "",
            "## Relations",
        ]
        for rid in chosen:
            lines.append(relation_line(edges[rid]))
        return "\n".join([*lines, "</belief_graph>"]), chosen

    if style == "v1":
        def block_v1(kept: list[int]) -> tuple[str, list[int]]:
            chosen = relations_for(kept)
            return render_v1_block(nodes, kept, [edges[rid] for rid in chosen])
        block = block_v1
        kept = list(_finding_order(list(node_lines), selection))
    elif style == "v0":
        block = block_v0
        # Selector already budgets node text. Include confidence/relations/
        # escaping in the final hard cap as well. Remove whole nodes.
        kept = list(node_lines)
    else:
        info = {i: classify_node(nodes[i]) for i in node_lines}
        finding_lines = {
            i: finding_line(nodes[i], style) for i in node_lines if not info[i]["is_action"]
        }
        action_lines = {i: action_line(nodes[i], info[i]) for i in node_lines if info[i]["is_action"]}
        order = _finding_order(list(node_lines), selection)

        def block_split(kept: list[int]) -> tuple[str, list[int]]:
            """Completed actions (chronological), findings (relevance), relations."""
            chosen = relations_for(kept)
            keeping = set(kept)
            actions = sorted(
                (i for i in kept if i in action_lines),
                key=lambda i: (
                    info[i]["turn_id"] if info[i]["turn_id"] is not None else 10**9, i,
                ),
            )
            findings = [i for i in order if i in keeping and i not in action_lines]
            lines = ["<belief_graph>"]
            if actions:
                lines += [SPLIT_ACTIONS_HEADER, *(action_lines[i] for i in actions), ""]
            lines += ["## Findings", *(finding_lines[i] for i in findings), "", "## Relations"]
            lines += [relation_line(edges[rid]) for rid in chosen]
            return "\n".join([*lines, "</belief_graph>"]), chosen

        block = block_split
        # Trimming drops the least relevant node, whatever the display order.
        kept = list(order)
    if budget is None:
        text, chosen = block(kept)
        return text, sorted(i for i in kept if style != "v1" or not _v1_blocked_result(nodes[i])), chosen
    while kept:
        text, chosen = block(kept)
        if len(text) <= budget:
            return text, sorted(i for i in kept if style != "v1" or not _v1_blocked_result(nodes[i])), chosen
        if strict:
            raise GraphError("selection_exceeds_render_budget")
        kept.pop()
    raise GraphError("empty_or_oversized_selection")
