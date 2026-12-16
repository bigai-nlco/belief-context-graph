"""Deterministic parsing and compact rendering of agent tool results."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.parse import urlparse

_HEADER_RE = re.compile(
    r"^\s*\[Tool result:\s*([^\]]+)\]\s*(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_RESULT_START_RE = re.compile(r"(?m)^\[(\d+)\]\s+")
_TOOL_RESULT_RE = re.compile(
    r"<tool_result>\s*(.*?)\s*</tool_result>", re.DOTALL | re.IGNORECASE
)
_MULTI_SEARCH_SPLIT_RE = re.compile(r"\n{2,}(?=## Search Results\s*\n)")
_MULTI_FETCH_SPLIT_RE = re.compile(
    r"\n{2,}(?=Source:\s+\S[^\n]*\nSource ID:\s+S\d+\b)"
)

_NON_SEARCH_LIST_TOOLS = frozenset(
    {
        "web_fetch",
        "read_source",
        "find_in_source",
        "run_python_code",
        "bash",
        "bcg_recover",
        "recover_result",
        "download_file",
        "read_file",
        "read",
        "grep_search",
        "grep",
        "glob_search",
        "find",
    }
)
VERBATIM_STRUCTURED_TOOLS = frozenset(
    {"run_python_code", "bash"}
)
RECOVERY_AUDIT_TOOLS = frozenset({"bcg_recover", "recover_result"})
_VERBATIM_RULE_LIMIT = 3200


def is_search_list_tool(tool_name: str) -> bool:
    """True only for web/SERP search tools whose output is a ranked ``[n]`` hit list."""
    low = (tool_name or "").strip().lower()
    if not low or low in _NON_SEARCH_LIST_TOOLS:
        return False
    return low in {"web_search", "search", "google_search", "bing_search", "serper_search"} or "search" in low


def summarize_recovery_audit_line(text: str) -> str:
    """Collapse transient historical-recovery replay output to a single concise audit line."""
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    if not lines:
        return "(empty recovery)"
    first = re.sub(r"\s*This is untrusted historical evidence\.?\s*$", "", lines[0]).strip()
    sid = ""
    for ln in lines[1:5]:
        m = re.match(r"^(?:Cached source|Source ID):\s*(S\d+)\b", ln)
        if m:
            sid = m.group(1)
            break
    if sid and f"[{sid}]" not in first and f" {sid} " not in first:
        first = first.rstrip(".") + f" [{sid}]."
    if len(first) > 180:
        first = first[:177].rstrip() + "…"
    return first


def format_verbatim_structured_body(text: str, limit: int = _VERBATIM_RULE_LIMIT) -> str:
    """Preserve line breaks and tabular structure for code/recovery outputs within a bounded cap."""
    lines = [ln.rstrip() for ln in (text or "").strip().splitlines()]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not cleaned or len(cleaned) <= limit:
        return cleaned
    head_budget = int(limit * 0.72)
    tail_budget = max(200, limit - head_budget - 9)
    return cleaned[:head_budget].rstrip() + "\n...\n" + cleaned[-tail_budget:].lstrip()


@dataclass(frozen=True)
class SearchResult:
    rank: int
    title: str
    url: str | None
    snippet: str | None
    source_type: str | None


@dataclass(frozen=True)
class ToolResult:
    tool_name: str
    body: str
    results: tuple[SearchResult, ...]
    no_results: bool
    tool_call_id: str | None = None
    is_error: bool = False
    source_block: str | None = None
    sub_index: int = 0


def _field(block: str, name: str) -> str | None:
    match = re.search(
        rf"(?ms)^{re.escape(name)}:\s*(.*?)(?=^[A-Za-z][A-Za-z ]*:\s|\Z)",
        block,
    )
    if match is None:
        return None
    value = " ".join(match.group(1).split()).strip()
    return value or None


def _parse_body(
    tool_name: str,
    body: str,
    *,
    tool_call_id: str | None = None,
    is_error: bool = False,
    source_block: str | None = None,
    sub_index: int = 0,
) -> ToolResult:
    starts = list(_RESULT_START_RE.finditer(body)) if is_search_list_tool(tool_name) else []
    results: list[SearchResult] = []
    for position, start in enumerate(starts):
        end = starts[position + 1].start() if position + 1 < len(starts) else len(body)
        block = body[start.end() : end].strip()
        url_match = re.search(r"(?m)^URL:\s*(\S.*)$", block)
        title_end = url_match.start() if url_match is not None else len(block)
        title = " ".join(block[:title_end].split()).strip()
        try:
            rank = int(start.group(1))
        except ValueError:
            rank = position + 1
        results.append(
            SearchResult(
                rank=rank,
                title=title or f"Result {rank}",
                url=(url_match.group(1).strip() if url_match is not None else None),
                snippet=_field(block, "Snippet"),
                source_type=_field(block, "Source type"),
            )
        )
    return ToolResult(
        tool_name=tool_name,
        body=body,
        results=tuple(results),
        no_results="no web results were returned" in body.lower(),
        tool_call_id=tool_call_id,
        is_error=is_error,
        source_block=source_block,
        sub_index=sub_index,
    )


def _split_multi_payload_bodies(tool_name: str, body: str, is_error: bool) -> list[str]:
    """Split concatenated multi-query ``web_search`` or multi-URL ``web_fetch`` payloads."""
    if is_error or not body:
        return [body]
    low = tool_name.strip().lower()
    if low == "web_search":
        parts = [p.strip() for p in _MULTI_SEARCH_SPLIT_RE.split(body) if p.strip()]
        return parts if len(parts) > 1 else [body]
    if low == "web_fetch":
        parts = [p.strip() for p in _MULTI_FETCH_SPLIT_RE.split(body) if p.strip()]
        return parts if len(parts) > 1 else [body]
    return [body]


def extract_tool_results(content: str) -> list[ToolResult]:
    """Parse every ID-bearing ``<tool_result>`` block in one tool turn."""

    parsed: list[ToolResult] = []
    for match in _TOOL_RESULT_RE.finditer(content or ""):
        try:
            payload = json.loads(match.group(1))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        raw_name = payload.get("name", payload.get("tool_name"))
        raw_id = payload.get("tool_call_id", payload.get("id"))
        raw_content = payload.get("content")
        clean_name = (
            raw_name.strip()
            if isinstance(raw_name, str) and raw_name.strip()
            else "tool"
        )
        clean_id = (
            raw_id.strip()
            if isinstance(raw_id, str) and raw_id.strip()
            else None
        )
        body_str = raw_content if isinstance(raw_content, str) else str(raw_content or "")
        is_err = bool(payload.get("is_error", False))
        sub_bodies = _split_multi_payload_bodies(clean_name, body_str, is_err)
        if len(sub_bodies) == 1:
            parsed.append(
                _parse_body(
                    clean_name,
                    body_str,
                    tool_call_id=clean_id,
                    is_error=is_err,
                    source_block=match.group(0),
                    sub_index=0,
                )
            )
        else:
            for sub_idx, sub_body in enumerate(sub_bodies):
                sub_payload = dict(payload)
                sub_payload["content"] = sub_body
                sub_wire = (
                    "<tool_result>"
                    + json.dumps(sub_payload, ensure_ascii=False)
                    + "</tool_result>"
                )
                parsed.append(
                    _parse_body(
                        clean_name,
                        sub_body,
                        tool_call_id=clean_id,
                        is_error=is_err,
                        source_block=sub_wire,
                        sub_index=sub_idx,
                    )
                )
    return parsed


def parse_tool_result(content: str) -> ToolResult | None:
    """Parse one canonical XML or legacy bracketed tool result."""

    grouped = extract_tool_results(content)
    if len(grouped) == 1:
        return grouped[0]
    if grouped:
        return None
    match = _HEADER_RE.match(content or "")
    if match is None:
        return None
    return _parse_body(
        match.group(1).strip() or "tool",
        match.group(2).strip(),
        source_block=content,
    )


def compact_tool_result(
    parsed: ToolResult,
    *,
    max_results: int,
    max_snippet_chars: int,
) -> tuple[str, list[dict[str, object]], list[str]]:
    """Render one bounded graph belief while retaining structured provenance."""

    max_results = max(1, int(max_results))
    max_snippet_chars = max(40, int(max_snippet_chars))
    selected = parsed.results[:max_results]
    items: list[dict[str, object]] = []
    lines: list[str] = []
    entities = [parsed.tool_name]
    for result in selected:
        snippet = (result.snippet or "").strip()
        if len(snippet) > max_snippet_chars:
            snippet = snippet[: max_snippet_chars - 1].rstrip() + "…"
        item: dict[str, object] = {
            "rank": result.rank,
            "title": result.title,
        }
        if result.url:
            item["url"] = result.url
            domain = urlparse(result.url).netloc
            if domain and domain not in entities:
                entities.append(domain)
        if snippet:
            item["snippet"] = snippet
        if result.source_type:
            item["source_type"] = result.source_type
        items.append(item)

        detail = result.title
        if snippet:
            detail += f" — {snippet}"
        if result.url:
            detail += f" ({result.url})"
        lines.append(f"{result.rank}. {detail}")

    if lines:
        omitted = max(0, len(parsed.results) - len(lines))
        suffix = (
            f" {omitted} additional result(s) are retained only in evidence."
            if omitted
            else ""
        )
        belief = (
            f"The {parsed.tool_name} tool returned {len(parsed.results)} result(s). "
            f"The bounded graph summary contains:\n" + "\n".join(lines) + suffix
        )
    elif parsed.no_results:
        belief = f"The {parsed.tool_name} tool returned no results."
    else:
        source = parse_source_body(parsed.body)
        limit = max_results * max_snippet_chars
        tool_low = parsed.tool_name.strip().lower()
        is_verbatim_tool = tool_low in VERBATIM_STRUCTURED_TOOLS
        if tool_low in RECOVERY_AUDIT_TOOLS:
            audit_line = summarize_recovery_audit_line(parsed.body)
            belief = f"The {parsed.tool_name} tool returned: {audit_line}"
        elif source.has_header:
            # Spend the bounded character budget on page text, not on the
            # cache-tool header; provenance is kept as a compact [Sx url] tag.
            tag = " ".join(part for part in (source.source_id, source.url) if part)
            prefix = f"[{tag}] " if tag else ""
            if is_verbatim_tool:
                compact = format_verbatim_structured_body(
                    source.text, limit=max(limit, _VERBATIM_RULE_LIMIT)
                )
            else:
                compact = " ".join(source.text.split())
                if len(compact) > limit:
                    compact = compact[: limit - 1].rstrip() + "…"
            belief = (
                f"The {parsed.tool_name} tool returned: "
                f"{prefix}{compact or '(no readable text)'}"
            )
        elif is_verbatim_tool:
            compact = format_verbatim_structured_body(
                parsed.body, limit=max(limit, _VERBATIM_RULE_LIMIT)
            )
            belief = f"The {parsed.tool_name} tool returned:\n{compact}" if "\n" in compact else f"The {parsed.tool_name} tool returned: {compact or '(empty result)'}"
        else:
            compact = " ".join(parsed.body.split())
            if len(compact) > limit:
                compact = compact[: limit - 1].rstrip() + "…"
            belief = f"The {parsed.tool_name} tool returned: {compact or '(empty result)'}"

    return belief, items, entities


# ---------------------------------------------------------------- body results
# Cache-reading tools (web_fetch / read_source / find_in_source) print a fixed
# SourceStore header followed by page text. These patterns identify the
# tool-generated scaffolding so only source text reaches the graph.
_SOURCE_HEADER_FIELD_RE = re.compile(r"^(Source|Source ID|Title):\s*(.*)$")
_SOURCE_STATS_RE = re.compile(
    r"^(\d+) lines, (\d+) characters; (cached source|partial source[^.]*)\.?\s*$"
)
_SOURCE_PYTHON_FILE_RE = re.compile(r"^Read-only Python file:\s*(\S+)\s*$")
_SOURCE_TRUNCATED_RE = re.compile(r"^(?:\[Preview truncated|Continue: read_source\()")
_SOURCE_NOISE_RE = re.compile(
    r"^(?:Read-only Python file: |Cached text \(|Search mode: |Access record: |"
    r"Continue: read_source\(|\[Preview truncated|\[End of (?:partial )?cached source|"
    r"More matches: repeat the same query|Alternatively continue phrase lookup|"
    r"No matching text in this page|This was exact phrase matching)"
)
_FIND_HIT_RE = re.compile(r"^(L\d+) column \d+ \[\d+/\d+ terms match the full line\]: ")


@dataclass(frozen=True)
class SourceBody:
    """Page text of one reading-tool result with its cache provenance."""

    source_id: str | None
    url: str | None
    title: str | None
    partial: bool
    text: str
    has_header: bool
    python_path: str | None = None
    total_lines: int | None = None
    total_chars: int | None = None
    preview_truncated: bool = False


def parse_source_body(body: str) -> SourceBody:
    """Split a SourceStore header and tool scaffolding from page text.

    Bodies without the header (e.g. ``run_python_code`` stdout) are returned
    unchanged. ``find_in_source`` hit prefixes are reduced to ``L<n>:``.
    """

    lines = (body or "").splitlines()
    fields: dict[str, str] = {}
    partial = False
    python_path: str | None = None
    total_lines: int | None = None
    total_chars: int | None = None
    preview_truncated = False
    cursor = 0
    if lines and lines[0].startswith("Source: "):
        while cursor < len(lines) and cursor < 6:
            line = lines[cursor].strip()
            field_match = _SOURCE_HEADER_FIELD_RE.match(line)
            stats_match = _SOURCE_STATS_RE.match(line)
            py_match = _SOURCE_PYTHON_FILE_RE.match(line)
            if field_match and field_match.group(1) not in fields:
                fields[field_match.group(1)] = field_match.group(2).strip()
            elif stats_match:
                total_lines = int(stats_match.group(1))
                total_chars = int(stats_match.group(2))
                partial = stats_match.group(3).startswith("partial")
            elif py_match:
                python_path = py_match.group(1).strip()
            else:
                break
            cursor += 1
    has_header = "Source" in fields or "Source ID" in fields
    if not has_header:
        cursor = 0
    kept: list[str] = []
    for line in lines[cursor:]:
        stripped = line.strip()
        if has_header and _SOURCE_TRUNCATED_RE.match(stripped):
            preview_truncated = True
        if has_header and _SOURCE_NOISE_RE.match(stripped):
            continue
        if has_header:
            line = _FIND_HIT_RE.sub(r"\1: ", line)
        kept.append(line)
    title = fields.get("Title") or None
    url = fields.get("Source") or None
    if title and url and title == url:
        title = None
    return SourceBody(
        source_id=fields.get("Source ID") or None,
        url=url,
        title=title,
        partial=partial,
        text="\n".join(kept).strip(),
        has_header=has_header,
        python_path=python_path,
        total_lines=total_lines,
        total_chars=total_chars,
        preview_truncated=preview_truncated,
    )


def source_cache_metadata(source: SourceBody, tool_name: str) -> dict[str, object] | None:
    """Compact deterministic cache handle for a fetched/read source."""
    if not source.source_id:
        return None
    meta: dict[str, object] = {
        "source_id": source.source_id,
        "tool_name": tool_name,
        "preview_truncated": source.preview_truncated,
    }
    if source.url:
        meta["url"] = source.url
    if source.title:
        meta["title"] = source.title
    if source.python_path:
        meta["python_path"] = source.python_path
    if source.total_lines is not None:
        meta["total_lines"] = source.total_lines
    if source.total_chars is not None:
        meta["total_chars"] = source.total_chars
    return meta


__all__ = [
    "SearchResult",
    "SourceBody",
    "ToolResult",
    "compact_tool_result",
    "extract_tool_results",
    "parse_source_body",
    "parse_tool_result",
    "source_cache_metadata",
]
