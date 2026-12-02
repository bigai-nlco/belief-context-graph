#!/usr/bin/env python3
"""BCG experiment report — what the graph did, and whether the model used it.

PURPOSE
-------
Every change in the BCG iteration plan (rendering format, context guide, trim
policy, selection query, injection position) is supposed to move one of four
behaviours:

    A  the model expands beliefs with bcg_recover instead of guessing
    B  the model notices low confidence and reacts to it
    C  the model stops repeating searches whose results were evicted
    D  the model's answer does not get worse while A/B/C improve

None of those are visible in the benchmark's own summary.json, which reports
report length and citation counts only. This script reads the BCG audit log
(``requests.jsonl``), the graph snapshot (``state.json``), the agent trajectory
and ``agent.log``, and reports the four behaviours plus the health signals that
decide whether a run is comparable at all.

USAGE
-----
    python scripts/bcg_report.py RUN_DIR                    # full report
    python scripts/bcg_report.py RUN_DIR --tasks 23         # one task only
    python scripts/bcg_report.py RUN_DIR --brief            # skip the prose
    python scripts/bcg_report.py VARIANT --baseline BASE    # A/B comparison
    python scripts/bcg_report.py RUN_DIR --json out.json    # archive
    python scripts/bcg_report.py RUN_DIR --dump-memory 7    # injected block
    python scripts/bcg_report.py RUN_DIR --dump-queries     # search history
    python scripts/bcg_report.py RUN_DIR --tasks 23 --dump-io 7  # input/output for agent step 7

Layout is auto-detected, so both pipelines work:
    stateful-react-agent   trials/<id>/agent/bcg/        trajectory react_agent.*
    agent_team             .../trajectories/bcg_team/g_*  trajectory main_agent.*
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# Text helpers
# ─────────────────────────────────────────────────────────────────────────────

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LATIN_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]*")
BELIEF_REF = re.compile(r"\[B(\d+)\]")
TEAM_REF = re.compile(r"\[(g_[0-9a-f]{6,}):B(\d+)\]")
URL = re.compile(r"https?://[^\s<>()\[\]\"']+")
DONE_LINE = re.compile(
    r"\[ReAct\]\s+done\s+turns=(\d+)\s+tool_calls=(\d+)(?:\s+stopped_by=(\S+))?"
)
TURN_BANNER = re.compile(r"\[ReAct\]\s+Turn\s+(\d+)\s*/\s*(\d+)")
HTTP_ERR = re.compile(r"\b(400|401|403|404|408|409|429|500|502|503|504)\b")
NO_SOURCE = "No recorded source"

# Classify action vs tool-result nodes using the same provenance as the v1
# renderer. Legacy text heuristics remain for archived split/v0 graphs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from workflows.stateful_react_agent.bcg.rendering import (
        CONFIDENCE_LABELS,
        SPLIT_ACTIONS_HEADER,
        confidence_label,
    )
    from workflows.stateful_react_agent.bcg.rendering import (
        classify_node as _runtime_classify,
    )
except Exception:  # any import problem means "use the copy"
    _runtime_classify = None
    confidence_label = None
    CONFIDENCE_LABELS = ()
    SPLIT_ACTIONS_HEADER = "## Completed actions - already done, do not repeat"
# Built-in labels also work when the agent repository is not importable.
# In v1 these are node metadata on the FIRST line (before multiline results).
KNOWN_CONFIDENCE_LABELS = tuple(dict.fromkeys((*CONFIDENCE_LABELS,
    "high confidence", "medium confidence", "low confidence",
    "confirmed by several sources", "from the user", "one source, stated directly")))
_LABEL_SUFFIX = re.compile(r"\((" + "|".join(re.escape(x) for x in KNOWN_CONFIDENCE_LABELS) + r")\)\s*$", re.I)
_CALL_RE = re.compile(
    r"(is using (?P<tool1>\w+) to (search|fetch|call|query|look)"
    r"|is calling the (?P<tool2>\w+) tool"
    r"|tool call to (?P<tool3>\w+))",
    re.I,
)
_BLOCKED_RE = re.compile(
    r"\[BLOCKED\]|source is unavailable|blocked for this task|unavailable for this task",
    re.I,
)
# The query string inside an action node, e.g. ... to search for "foo bar".
# Must match runtime's _QUERY_RE: greedy and anchored at the end, or a query
# containing escaped quotes (very common) is captured only up to its first one
# and never matches the query the model actually sent.
QUERY_IN_NODE = re.compile(
    r'(?:search(?:ing)? for|query|fetch(?:ing)?)\s*[:\s]\s*\\?"(.+?)\\?"\s*\.?\s*$',
    re.I,
)


def action_query(node: dict[str, Any]) -> str | None:
    """Recover the query the renderer showed (v1 structured or legacy text)."""
    for value in (node.get("query"),
                  (node.get("tool_arguments") or {}).get("query")
                  if isinstance(node.get("tool_arguments"), dict) else None,
                  (node.get("tool_arguments") or {}).get("search_query")
                  if isinstance(node.get("tool_arguments"), dict) else None):
        if isinstance(value, str) and value:
            return normalize_query(value.replace('\\"', '"'))
    matched = QUERY_IN_NODE.search(node_text(node))
    return normalize_query(matched.group(1).replace('\\"', '"')) if matched else None


# Reference-list entries in a report: "1. Author (year)." or "- Author (year)."
REFERENCE_ENTRY = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+\S", re.M)
REFERENCES_HEADING = re.compile(
    r"^#{1,6}\s*(references|bibliography|sources|works cited|参考文献|参考资料|引用)\b",
    re.I | re.M,
)
DOI = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")

# Reasoning that reacts to reliability rather than just restating a fact.
CONFIDENCE_CUES = re.compile(
    r"(置信度|可信度|信度|不太?可靠|不够可靠|存疑|有疑问|不确定|证据不足|待验证"
    r"|需要(进一步|更多)?(验证|证据|检索|查证|佐证)|交叉验证|相互矛盾|矛盾|冲突"
    r"|confidence|unreliable|low[- ]confidence|uncertain|needs? (more )?(evidence|verification)"
    r"|verify|corroborat|cross-check|contradict|conflicting)",
    re.I,
)
# A stronger cue: explicit intent to act because of unreliability.
ACTION_CUES = re.compile(
    r"(需要(继续|进一步|再)(检索|搜索|查|验证)|再(搜|查|找)一(下|次)|换个来源|另找"
    r"|should (search|verify|check|look) (again|further|for more)"
    r"|let me (verify|double[- ]check|confirm)|need (more|another) source)",
    re.I,
)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def read_jsonl(path: Path) -> list[Any]:
    rows: list[Any] = []
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return rows


def word_count(text: str) -> int:
    """CJK characters count individually; Latin runs count as one word each.

    The benchmark's own ``report_words`` splits on whitespace, which badly
    undercounts Chinese reports. Both numbers are kept so you can see the gap.
    """
    return len(CJK.findall(text)) + len(LATIN_WORD.findall(CJK.sub(" ", text)))


def pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


def stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "min": None, "p50": None, "p95": None, "max": None, "mean": None}
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "n": len(ordered),
        "min": round(ordered[0], 1),
        "p50": round(statistics.median(ordered), 1),
        "p95": round(ordered[idx], 1),
        "max": round(ordered[-1], 1),
        "mean": round(statistics.fmean(ordered), 1),
    }


def fmt_stats(s: dict[str, Any] | None, unit: str = "") -> str:
    if not s or not s.get("n"):
        return "no samples"
    return (
        f"n={s['n']}  min={s['min']}{unit}  p50={s['p50']}{unit}  "
        f"p95={s['p95']}{unit}  max={s['max']}{unit}"
    )


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


_STOPWORDS = frozenset(
    ["a", "an", "the", "of", "for", "and", "or", "to", "in", "on", "at", "is", "are", "was", "were", "be", "been", "how", "many", "what", "which", "when", "where", "who", "study", "research", "paper", "article"]
)
NEAR_DUPLICATE_THRESHOLD = 0.6


def query_tokens(query: str) -> frozenset[str]:
    """Content words only, so a rewording cannot hide a repeated search."""
    return frozenset(re.findall(r"[\w\u4e00-\u9fff]+", query.lower())) - _STOPWORDS


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def fallback_confidence_label(node: dict[str, Any]) -> str | None:
    """Use numeric tiers when running this report outside the agent repository."""
    value = node.get("confidence")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if value >= 0.70:
        return "high confidence"
    if value >= 0.50:
        return "medium confidence"
    return "low confidence"


def normalize_query(text: str) -> str:
    """Lowercase, collapse whitespace, drop surrounding quotes.

    Two searches that differ only in spacing or quoting are the same search as
    far as wasted effort is concerned.
    """
    value = str(text).strip()
    if len(value) >= 2 and value[0] in ('"', "'") and value[-1] == value[0]:
        value = value[1:-1]
    return re.sub(r"\s+", " ", value.lower())


def walk(node: Any) -> Iterator[dict[str, Any]]:
    """Yield every dict nested anywhere inside a JSON structure."""
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            yield item
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def dig(node: Any, dotted: str) -> Any:
    for key in dotted.split("."):
        node = (node or {}).get(key) if isinstance(node, dict) else None
    return node


# ─────────────────────────────────────────────────────────────────────────────
# Trajectory parsing (tolerant of several message schemas)
# ─────────────────────────────────────────────────────────────────────────────

def extract_tool_calls(obj: Any) -> list[dict[str, Any]]:
    """Find tool calls whatever shape the trajectory writer used.

    Handles OpenAI ``{"function": {"name", "arguments"}}``, flattened
    ``{"name", "arguments"}`` and native ``{"type": "tool_use", "input"}``.
    A wrapper and its own ``function`` payload both look like a call, so the
    inner one is skipped or every call is counted twice.
    """
    items = list(walk(obj))
    nested = {id(i["function"]) for i in items if isinstance(i.get("function"), dict)}
    found: list[dict[str, Any]] = []
    for item in items:
        if id(item) in nested:
            continue
        func = item.get("function") if isinstance(item.get("function"), dict) else item
        name = func.get("name") if isinstance(func, dict) else None
        if not isinstance(name, str) or not name:
            continue
        raw = None
        for key in ("arguments", "args", "input", "parameters"):
            if key in func:
                raw = func[key]
                break
        if raw is None:
            continue
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raw = {"__raw__": raw}
        if not isinstance(raw, dict):
            continue
        found.append(
            {
                "id": item.get("id") or item.get("call_id") or item.get("tool_call_id") or "",
                "name": name,
                "arguments": raw,
            }
        )
    return found


def assistant_blocks(rows: list[Any]) -> list[str]:
    """Visible assistant prose plus exposed reasoning, one string per block."""
    out: list[str] = []
    for item in walk(rows):
        # JSON envelope messages carry role=assistant; the JSONL event stream
        # written by benchmark runs carries t=llm with content/thinking instead.
        if item.get("role") != "assistant" and item.get("t") != "llm":
            continue
        for key in ("content", "reasoning_content", "reasoning", "thinking"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                out.append(value)
            elif isinstance(value, list):
                for block in value:
                    if isinstance(block, dict):
                        for sub in ("text", "thinking", "reasoning_text"):
                            if isinstance(block.get(sub), str) and block[sub].strip():
                                out.append(block[sub])
    return out


def tool_results(rows: list[Any]) -> dict[str, str]:
    """Map tool_call_id -> result text, for checking whether a call succeeded."""
    out: dict[str, str] = {}
    for item in walk(rows):
        if item.get("t") == "result":
            # Event-stream result: no role, text under "result".
            cid = item.get("tool_call_id") or ""
            if cid and isinstance(item.get("result"), str):
                out[cid] = item["result"]
            continue
        if item.get("role") != "tool":
            continue
        cid = item.get("tool_call_id") or item.get("id") or ""
        content = item.get("content")
        if isinstance(content, list):
            content = " ".join(
                b.get("text", "") for b in content if isinstance(b, dict)
            )
        if cid and isinstance(content, str):
            out[cid] = content
    return out


# Files under a trial that are not the agent trajectory. graph_snapshots.jsonl
# (one full graph per update), tools.jsonl (the benchmark's tool trace) and the
# agent's own sandbox would otherwise be parsed as model turns.
_NOT_TRAJECTORY = {"requests.jsonl", "graph_snapshots.jsonl", "tools.jsonl"}
_NOT_TRAJECTORY_DIRS = {"bcg", "bcg_team", "sandbox"}


def _is_trajectory_file(trial: Path, path: Path) -> bool:
    parts = path.relative_to(trial).parts[:-1]
    return path.name not in _NOT_TRAJECTORY and not (
        set(parts) & _NOT_TRAJECTORY_DIRS or any(p.startswith("g_") for p in parts)
    )


def load_trajectory(trial: Path) -> list[Any]:
    rows: list[Any] = []
    for path in sorted(trial.rglob("*.jsonl")):
        if not _is_trajectory_file(trial, path):
            continue
        rows.extend(read_jsonl(path))
    if rows:
        return rows
    for path in sorted(trial.rglob("*.json")):
        if path.name in {"result.json", "state.json", "index.json", "run.json"}:
            continue
        if not _is_trajectory_file(trial, path):
            continue
        value = read_json(path)
        if value is not None:
            rows.append(value)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Graph snapshot analysis
# ─────────────────────────────────────────────────────────────────────────────

def snapshot_nodes(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = snapshot.get("nodes")
    if nodes is None:
        nodes = (snapshot.get("beliefs") or []) + (snapshot.get("decisions") or [])
    return [n for n in nodes if isinstance(n, dict)] if isinstance(nodes, list) else []


def node_text(node: dict[str, Any]) -> str:
    for key in ("belief", "text", "content", "statement", "claim"):
        value = node.get(key)
        if isinstance(value, str):
            return value
    return ""


def classify_node(node: dict[str, Any]) -> str:
    """Action/tool-result/fact for diagnostics; v1 uses node provenance."""
    method = node.get("extraction_method")
    if method == "rule_tool_call":
        return "action"
    if method in {"rule_tool_result", "compact_llm_tool_result"} or node.get("role") == "tool":
        return "blocked" if _BLOCKED_RE.search(node_text(node)) or re.search(
            r"\bblocked source\b", node_text(node), re.I) else "fact"
    if node.get("role") == "assistant" and action_query(node):
        return "action"
    if _runtime_classify is not None:
        try:
            info = _runtime_classify(node)
        except Exception:
            return "fact"
        if info["blocked"]:
            return "blocked"
        return "action" if info["is_action"] else "fact"
    text = node_text(node)
    if _BLOCKED_RE.search(text):
        return "blocked"
    return "action" if _CALL_RE.search(text) else "fact"


def is_listed_action(kind: str | None) -> bool:
    return kind in {"action", "blocked"}


def analyse_graph(state_files: list[Path]) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    problem_ids: list[str] = []
    for path in state_files:
        state = read_json(path)
        if not isinstance(state, dict) or "snapshot" not in state:
            continue
        snapshot = state.get("snapshot") or {}
        nodes.extend(snapshot_nodes(snapshot))
        rels = snapshot.get("relations")
        if isinstance(rels, list):
            relations.extend(r for r in rels if isinstance(r, dict))
        if state.get("problem_id"):
            problem_ids.append(str(state["problem_id"]))

    confidences = [
        float(n["confidence"])
        for n in nodes
        if isinstance(n.get("confidence"), (int, float)) and not isinstance(n.get("confidence"), bool)
    ]
    value_counts = Counter(round(c, 3) for c in confidences)
    buckets = Counter()
    for conf in confidences:
        if conf < 0.50:
            buckets["low <0.50"] += 1
        elif conf < 0.70:
            buckets["mid 0.50-0.70"] += 1
        else:
            buckets["high >=0.70"] += 1

    kinds = Counter(classify_node(n) for n in nodes)
    # v1 labels every node (including assistant thoughts and tool calls).
    # Keep graph-level statistics independent of the selected render style.
    labels: Counter = Counter()
    for n in nodes:
        label = confidence_label(n) if confidence_label is not None else fallback_confidence_label(n)
        labels[label or "(no label)"] += 1
    with_source = sum(
        1 for n in nodes if isinstance(n.get("source"), dict)
        and isinstance(n["source"].get("turn_id"), int)
    )
    with_tool = sum(1 for n in nodes if n.get("tool_name"))
    rel_types = Counter(str(r.get("type")) for r in relations)

    # Queries the graph has recorded. If the model repeats one of these, the
    # graph told it not to and it did anyway — that is the Phase 1.1 target.
    recorded_queries: dict[str, int] = {}
    for node in nodes:
        query = action_query(node)
        if query and classify_node(node) == "action":
            recorded_queries.setdefault(query, node.get("id"))

    return {
        "nodes_by_id": {n["id"]: n for n in nodes if isinstance(n.get("id"), int)},
        "problem_ids": sorted(set(problem_ids)),
        "graphs": len(state_files),
        "nodes_total": len(nodes),
        "node_kinds": dict(kinds),
        "confidence_labels": dict(labels.most_common()),
        "action_node_pct": pct(kinds.get("action", 0) + kinds.get("blocked", 0), len(nodes)),
        "relations_total": len(relations),
        "relation_types": dict(rel_types),
        "contradicts_edges": rel_types.get("contradicts", 0),
        "confidence_present": len(confidences),
        "confidence_missing": len(nodes) - len(confidences),
        "confidence_buckets": dict(buckets),
        "confidence_distinct_values": len(value_counts),
        "confidence_value_counts": dict(value_counts.most_common(12)),
        "confidence_median": round(statistics.median(confidences), 3) if confidences else None,
        "confidence_stdev": round(statistics.pstdev(confidences), 4) if len(confidences) > 1 else None,
        "source_coverage_pct": pct(with_source, len(nodes)),
        "tool_name_coverage_pct": pct(with_tool, len(nodes)),
        "recorded_queries": recorded_queries,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Per-trial collection
# ─────────────────────────────────────────────────────────────────────────────

def find_trials(run_dir: Path) -> list[Path]:
    trials = sorted(p.parent for p in run_dir.glob("trials/*/result.json"))
    return trials or sorted({p.parent for p in run_dir.rglob("result.json")})


def collect_bcg(trial: Path) -> dict[str, Any]:
    """Everything the BCG audit log knows about this trial."""
    events = [
        e
        for path in sorted(trial.rglob("requests.jsonl"))
        for e in read_jsonl(path)
        if isinstance(e, dict)
    ]
    prepares = [e for e in events if "call" in e]
    flushes = [e for e in events if e.get("event") == "final_graph_flush"]

    fallbacks = Counter(str(e["fallback"]) for e in prepares if e.get("fallback"))
    healthy = [e for e in prepares if not e.get("fallback")]
    injected = [e for e in healthy if e.get("evicted_steps")]

    graph = analyse_graph(sorted(trial.rglob("state.json")))

    # Graph-side token usage is cumulative on each event, so take the last one
    # rather than summing.
    # Prefer llm_totals: "totals" also counts local embedding tokens, which is
    # not Graph-model usage (the benchmark's result.json makes the same choice).
    usage: dict[str, Any] = {}
    for event in reversed(prepares):
        cumulative = event.get("graph_usage_cumulative") or {}
        totals = cumulative.get("llm_totals") or cumulative.get("totals")
        if isinstance(totals, dict) and totals:
            usage = {k: v for k, v in totals.items() if isinstance(v, (int, float))}
            break

    # Parse the exact injected block. In v1 selected_node_ids excludes
    # suppressed blocked result nodes, and all sections are nested under Steps.
    nodes_by_id = graph.get("nodes_by_id") or {}
    shown_by_event = [shown_nodes(event) for event in injected]
    def shown_action_ids(event: dict[str, Any], shown: dict[int, dict[str, Any]]) -> set[int]:
        # v0 did not distinguish actions in its ## Beliefs section. Keep its
        # original provenance-based classification for cross-version reports.
        legacy_v0 = not any(V1_STEP.match(line) for line in
                            (event.get("system_memory") or "").splitlines()) and not (
                            SPLIT_ACTIONS_HEADER in (event.get("system_memory") or ""))
        return {node_id for node_id, info in shown.items()
                if info["section"] == "actions" or (legacy_v0 and
                    node_id in nodes_by_id and
                    is_listed_action(classify_node(nodes_by_id[node_id])))}

    action_ids_by_event = [shown_action_ids(event, shown)
                           for event, shown in zip(injected, shown_by_event, strict=True)]
    actions_shown = [float(len(ids)) for ids in action_ids_by_event]
    rendered_nodes = [float(len(shown)) for shown in shown_by_event]

    # The selector caps search-history nodes on its own. The difference
    # between offered and selected still measures budget/selection trimming.
    trimmed: list[float] = []
    dropped_ids: list[int] = []
    for event in injected:
        offered = (event.get("selector_result") or {}).get("node_ids")
        if not isinstance(offered, list):
            continue
        lost = sorted(set(offered) - set(event.get("selected_node_ids") or []))
        trimmed.append(float(len(lost)))
        dropped_ids.extend(lost)

    # Action text size for v1 is the sum of its tool-call lines, not the entire
    # Step (which also contains Thoughts and Findings). Keep the legacy
    # Completed actions section metric for older styles.
    action_chars: list[float] = []
    for event in injected:
        memory = event.get("system_memory") or ""
        if any(V1_STEP.match(line) for line in memory.splitlines()):
            total = sum(len(line) for line in memory.splitlines()
                        if (match := SHOWN_LINE.match(line)) and match.group("bullet")
                        and line.startswith("  - "))
            action_chars.append(float(total))
            continue
        start = memory.find(SPLIT_ACTIONS_HEADER)
        if start >= 0:
            end = memory.find("\n## Findings", start)
            action_chars.append(float(len(memory[start:end if end >= 0 else None])))

    # Pooled labels that the model ACTUALLY saw, one per node, across styles.
    labels_shown: Counter = Counter()
    for shown in shown_by_event:
        for info in shown.values():
            if info["label"]:
                labels_shown[info["label"]] += 1
            elif info["confidence"] is not None:
                labels_shown[f"confidence {info['confidence']:g}"] += 1

    # Every search query actually shown: prefer code-owned query fields for v1.
    shown_actions: set[str] = set()
    for shown, actions in zip(shown_by_event, action_ids_by_event, strict=True):
        for node_id in actions:
            node = nodes_by_id.get(node_id)
            query = action_query(node) if node else None
            if query:
                shown_actions.add(query)
    variants = Counter(
        str(
            e.get("variant") or e.get("bcg_variant")
            or f"render={e.get('render_style', 'v0')}, retrieval={e.get('retrieval_strategy', '?')}"
        )
        for e in prepares
    )

    return {
        "prepare_calls": len(prepares),
        "fallback_calls": sum(fallbacks.values()),
        "fallback_reasons": dict(fallbacks),
        "fallback_calls_detail": [
            {"call": e.get("call"), "reason": e.get("fallback"), "ms": e.get("duration_ms")}
            for e in prepares
            if e.get("fallback")
        ],
        "injected_calls": len(injected),
        "first_injection_call": injected[0].get("call") if injected else None,
        "evicted_steps_max": max((e.get("evicted_steps", 0) for e in injected), default=0),
        "graph_turns_written": sum(e.get("graph_turns_written", 0) or 0 for e in prepares),
        "selected_nodes": stats([float(len(e.get("selected_node_ids") or [])) for e in injected]),
        "rendered_nodes": stats(rendered_nodes),
        "action_nodes_shown": stats(actions_shown),
        "selected_relations": stats([float(len(e.get("selected_relation_ids") or [])) for e in injected]),
        "graph_chars": stats([float(e.get("graph_chars", 0)) for e in injected]),
        "messages_before": stats([float(e.get("messages_before", 0)) for e in injected]),
        "messages_after": stats([float(e.get("messages_after", 0)) for e in injected]),
        "messages_removed": stats(
            [float(e.get("messages_before", 0) - e.get("messages_after", 0)) for e in injected]
        ),
        "trim_dropped_nodes": stats(trimmed) if trimmed else None,
        "action_chars": stats(action_chars) if action_chars else None,
        "shown_action_queries": shown_actions,
        "labels_shown": dict(labels_shown.most_common()),
        "trim_dropped_node_ids": sorted(set(dropped_ids)),
        "prep_duration_ms": stats(
            [float(e["duration_ms"]) for e in prepares if isinstance(e.get("duration_ms"), (int, float))]
        ),
        "final_flush": [e.get("status") for e in flushes],
        "graph_token_usage": usage,
        "variant_tags": dict(variants),
        "graph": graph,
        "timeline": [
            {
                "call": e.get("call"),
                "fallback": e.get("fallback"),
                "evicted": e.get("evicted_steps", 0),
                "before": e.get("messages_before"),
                "after": e.get("messages_after"),
                "nodes": len(e.get("selected_node_ids") or []),
                "rels": len(e.get("selected_relation_ids") or []),
                "chars": e.get("graph_chars", 0),
                "dropped": (
                    len(set(e["selector_result"]["node_ids"]) - set(e.get("selected_node_ids") or []))
                    if isinstance((e.get("selector_result") or {}).get("node_ids"), list) else None
                ),
                "ms": e.get("duration_ms"),
            }
            for e in prepares
        ],
    }


def collect_trajectory(
    trial: Path, graph: dict[str, Any], bcg_shown: set[str] | None = None
) -> dict[str, Any]:
    rows = load_trajectory(trial)
    calls: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        for call in extract_tool_calls(row):
            key = call["id"] or f"{len(calls)}:{canonical([call['name'], call['arguments']])}"
            if key in seen:
                continue
            seen.add(key)
            calls.append(call)

    results = tool_results(rows)
    by_name = Counter(c["name"] for c in calls)

    # ── duplicates ──────────────────────────────────────────────────────────
    signatures = [canonical([c["name"], c["arguments"]]) for c in calls]
    sig_counts = Counter(signatures)
    duplicate_calls = sum(n - 1 for n in sig_counts.values() if n > 1)
    duplicate_by_name: Counter = Counter()
    for sig, n in sig_counts.items():
        if n > 1:
            duplicate_by_name[json.loads(sig)[0]] += n - 1
    repeated = [
        {"name": json.loads(sig)[0], "args": json.loads(sig)[1], "times": n}
        for sig, n in sig_counts.most_common()
        if n > 1
    ]

    # Search queries specifically: the clearest form of wasted work.
    queries: list[str] = []
    for call in calls:
        if call["name"] not in {"web_search", "search"}:
            continue
        for key in ("q", "query", "question", "search_query"):
            if isinstance(call["arguments"].get(key), str):
                queries.append(normalize_query(call["arguments"][key]))
                break
    qcounts = Counter(queries)
    repeated_queries = {q: n for q, n in qcounts.items() if n > 1}
    # Exact repeats turn out to be rare; rephrasing the same search is not.
    # Compare content words between every pair of distinct queries.
    unique = list(qcounts)
    token_sets = {q: query_tokens(q) for q in unique}
    near_pairs = [
        {"a": unique[i], "b": unique[j], "overlap": round(score, 2)}
        for i in range(len(unique))
        for j in range(i + 1, len(unique))
        if (score := jaccard(token_sets[unique[i]], token_sets[unique[j]]))
        >= NEAR_DUPLICATE_THRESHOLD
    ]
    near_pairs.sort(key=lambda item: item["overlap"], reverse=True)
    # A repeat the graph could have prevented: the query is recorded in the
    # graph as a completed action, and the model ran it again anyway.
    shown = bcg_shown or set()
    shown_tokens = [query_tokens(q) for q in shown]
    # Match on content words: the graph stores a query with escaped quotes and
    # the trajectory does not, and a rephrasing is still the same search.
    covered = sum(
        1
        for q in set(queries)
        if any(jaccard(query_tokens(q), s) >= 0.70 for s in shown_tokens)
    )
    recorded = graph.get("recorded_queries") or {}
    preventable = {
        q: {"times": n, "recorded_as": f"B{recorded[q]}"}
        for q, n in repeated_queries.items()
        if q in recorded
    }

    # ── bcg_recover ─────────────────────────────────────────────────────────
    recover_calls = [c for c in calls if c["name"] == "bcg_recover"]
    recover_miss = sum(
        1 for c in recover_calls if NO_SOURCE in results.get(c["id"], "")
    )
    if not recover_miss:
        recover_miss = sum(
            1
            for item in walk(rows)
            if item.get("t") == "result" and item.get("name") == "bcg_recover"
            and NO_SOURCE in str(item.get("result") or "")
        )
    # Fall back to a text scan when ids did not line up.
    if not recover_miss:
        blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        recover_miss = min(len(recover_calls), blob.count(NO_SOURCE))
    recover_ids = [c["arguments"].get("belief_id") for c in recover_calls]
    recover_bad_type = sum(1 for v in recover_ids if not isinstance(v, int))

    # ── belief references in reasoning ──────────────────────────────────────
    blocks = assistant_blocks(rows)
    joined = "\n".join(blocks)
    refs = BELIEF_REF.findall(joined)

    cue_blocks = [b for b in blocks if CONFIDENCE_CUES.search(b)]
    cue_and_ref = [b for b in cue_blocks if BELIEF_REF.search(b)]
    cue_and_action = [b for b in cue_blocks if ACTION_CUES.search(b)]
    strong = [b for b in cue_and_ref if ACTION_CUES.search(b)]

    return {
        "tool_calls_total": len(calls),
        "tool_calls_by_name": dict(by_name.most_common()),
        "search_calls": by_name.get("web_search", 0) + by_name.get("search", 0),
        "fetch_calls": by_name.get("web_fetch", 0) + by_name.get("fetch", 0),
        "distinct_queries": len(qcounts),
        "queries_listed_in_block": covered,
        "query_coverage_pct": pct(covered, len(qcounts)),
        "repeated_queries": repeated_queries,
        "repeated_query_calls": sum(n - 1 for n in qcounts.values() if n > 1),
        "preventable_repeats": preventable,
        "duplicate_tool_calls": duplicate_calls,
        "duplicate_by_name": dict(duplicate_by_name.most_common()),
        "near_duplicate_pairs": len(near_pairs),
        "near_duplicate_queries": near_pairs[:10],
        "duplicate_search_calls": duplicate_by_name.get("web_search", 0)
        + duplicate_by_name.get("search", 0)
        + duplicate_by_name.get("web_fetch", 0),
        "repeated_signatures": repeated[:8],
        "bcg_recover_calls": len(recover_calls),
        "bcg_recover_misses": recover_miss,
        "bcg_recover_bad_arg_type": recover_bad_type,
        "bcg_recover_belief_ids": recover_ids,
        "bcg_team_read_calls": by_name.get("bcg_team_read", 0),
        "assistant_blocks": len(blocks),
        "belief_refs_total": len(refs),
        "belief_refs_distinct": len(set(refs)),
        "belief_refs_ids": sorted(set(int(r) for r in refs)),
        "confidence_cue_blocks": len(cue_blocks),
        "cue_with_belief_ref": len(cue_and_ref),
        "cue_with_action_intent": len(cue_and_action),
        "strong_confidence_reactions": len(strong),
        "samples_strong": [b[:400] for b in strong[:3]],
        "samples_cue": [b[:300] for b in cue_blocks[:2]],
        "queries_in_order": queries,
    }


def collect_log(trial: Path, trajectory: list[Any] | None = None) -> dict[str, Any]:
    logs = list(trial.rglob("agent.log")) or list(trial.rglob("*.log"))
    turns = tool_calls = None
    stopped = None
    turns_source = "none"
    errors: Counter = Counter()
    nudges = 0
    for path in logs:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in DONE_LINE.finditer(text):
            turns, tool_calls = int(match.group(1)), int(match.group(2))
            stopped = match.group(3) or stopped
            turns_source = "agent.log"
        for line in text.splitlines():
            if "LLM error" in line or "llm_error" in line or "exhausted" in line:
                code = HTTP_ERR.search(line)
                errors[code.group(1) if code else "other"] += 1
            if "nudge" in line.lower():
                nudges += 1
    if turns is None:
        # The loop prints "=== [ReAct] Turn n/m" for every turn even when the
        # summary line is missing (crash, timeout, or a different stop path).
        banners = [
            int(m.group(1))
            for path in logs
            for m in TURN_BANNER.finditer(
                path.read_text(encoding="utf-8", errors="replace")
            )
        ]
        if banners:
            turns = max(banners)
            turns_source = "Turn banners in agent.log"
    rows = trajectory if trajectory is not None else load_trajectory(trial)
    event_types = Counter(
        str(row.get("t")) for row in rows if isinstance(row, dict) and "t" in row
    )
    if turns is None:
        counted = sum(1 for item in walk(rows) if item.get("role") == "assistant")
        if not counted:
            # Trajectories written as an event stream carry no role field; count
            # whichever event type looks like one model response per turn.
            for key in ("llm", "assistant", "turn", "response", "message"):
                if event_types.get(key):
                    counted = event_types[key]
                    turns_source = f"trajectory events t={key}"
                    break
        else:
            turns_source = "assistant blocks (approximate)"
        turns = counted or None
        if turns is None:
            turns_source = "none"
    return {
        "turns": turns,
        "turns_source": turns_source,
        "tool_calls_logged": tool_calls,
        "stopped_by_log": stopped,
        "llm_error_lines": dict(errors),
        "nudge_lines": nudges,
        "trajectory_event_types": dict(event_types.most_common(12)),
    }


def collect_report(trial: Path, result: dict[str, Any]) -> dict[str, Any]:
    paths = list(trial.glob("report.md")) or list(trial.rglob("report*.md"))
    text = ""
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            break
        except OSError:
            continue
    metrics = result.get("diagnostic_metrics") or result.get("metrics") or {}
    urls = URL.findall(text)
    # The benchmark counts URLs. An academic reference list carries none, so
    # urls_cited reads 0 for a report that is in fact well sourced. Count the
    # entries under the references heading as well.
    heading = REFERENCES_HEADING.search(text)
    tail = text[heading.end():] if heading else ""
    entries = len(REFERENCE_ENTRY.findall(tail))
    return {
        "path": str(paths[0]) if paths else None,
        "chars": len(text),
        "words_counted": word_count(text),
        "words_reported": metrics.get("report_words"),
        "headings": metrics.get("report_headings", text.count("\n#")),
        "urls_in_text": len(urls),
        "urls_distinct": len(set(urls)),
        "urls_cited": metrics.get("urls_cited"),
        "domains_cited": metrics.get("domains_cited"),
        "has_references_section": metrics.get("has_references_section"),
        "references_heading": bool(heading),
        "reference_entries": entries,
        "doi_mentions": len(set(DOI.findall(text))),
        "blocked_citation_hits": metrics.get("blocked_citation_hits"),
    }


def find_tokens(result: dict[str, Any]) -> dict[str, Any]:
    """Agent and Graph usage, kept apart.

    Benchmark result.json stores ``usage.agent`` / ``usage.graph`` /
    ``usage.combined``. Picking "the largest input count" would select
    ``combined`` and report Graph tokens as Agent tokens.
    """
    usage = result.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("agent"), dict):
        return {"agent": usage["agent"], "graph_declared": usage.get("graph")}
    candidates = [
        item
        for item in walk(result)
        if {"input_tokens", "output_tokens"} <= item.keys()
        and isinstance(item.get("input_tokens"), (int, float))
    ]
    agent = max(candidates, key=lambda d: d.get("input_tokens") or 0, default={})
    tokens = result.get("total_tokens") or result.get("tokens") or {}
    declared = tokens.get("agent")
    if isinstance(declared, dict) and isinstance(declared.get("input_tokens"), (int, float)):
        agent = declared
    return {"agent": agent, "graph_declared": tokens.get("graph")}


def collect_trial(trial: Path) -> dict[str, Any]:
    result = read_json(trial / "result.json") or {}
    bcg = collect_bcg(trial)
    rows = load_trajectory(trial)
    traj = collect_trajectory(trial, bcg["graph"], bcg.pop("shown_action_queries", None))
    prepares = [
        e for path in sorted(trial.rglob("requests.jsonl")) if "bcg_team" not in path.parts
        for e in read_jsonl(path) if isinstance(e, dict) and "call" in e
    ]
    try:
        attribution = attribute_repeats(trial, rows, prepares)
    except Exception as exc:  # never let the attribution take the whole report down
        print(f"warning: repeat attribution failed for {trial.name}: {exc!r}", file=sys.stderr)
        attribution = {
            "steps": 0, "graph_steps_aligned": 0, "steps_mapped_to_requests": 0, "repeats": [],
            "repeat_categories": {}, "repeat_exact": 0, "repeat_near": 0, "unexpected_repeats": 0,
            "unexpected_causes": {}, "reasoning_steps_with_graph": 0, "reasoning_uses_support": 0,
            "reasoning_support_to_action": 0, "reasoning_cites_beliefs": 0,
            "reasoning_uses_support_pct": 0.0, "reasoning_support_to_action_pct": 0.0,
            "error": repr(exc),
        }
    return {
        "task": trial.name,
        "path": str(trial),
        "status": result.get("status"),
        "stopped_by": result.get("stopped_by"),
        "answer_status": result.get("answer_status"),
        "answer_source": result.get("answer_source"),
        "duration_s": result.get("duration_seconds") or result.get("duration"),
        "tokens": find_tokens(result),
        "log": collect_log(trial, rows),
        "report": collect_report(trial, result),
        "trajectory": traj,
        "bcg": bcg,
        "attribution": attribution,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Repeat attribution: why was a call repeated, given what the model saw?
# ─────────────────────────────────────────────────────────────────────────────
#
# Data chain (all from files a run already writes):
#   state.json acknowledged[i]   graph turn i. [0] preamble, [1] user, then one
#                                assistant turn per step (thinking + <tool_call>
#                                JSON with ids) and one tool turn per step.
#   node.source.turn_id          the graph turn a node was extracted from.
#   requests.jsonl prepare event the request that produced a step: which steps
#                                were evicted, and the exact injected block.
# For a repeat at step s of a call first made at step e we ask: was step e still
# verbatim, and if not, which of its nodes were in the block, with what support.

TOOL_CALL_BLOCK = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
TOOL_RESULT_BLOCK = re.compile(r"<tool_result>\s*(\{.*?\})\s*</tool_result>", re.S)
THINKING_BLOCK = re.compile(r"<thinking>\s*(.*?)\s*</thinking>", re.S)
# Both old "- [B12] ..." and indented v1 "    [B12] ...".
# Do not mistake numbered search hits within one result node for new nodes.
SHOWN_LINE = re.compile(r"^(?P<indent>\s*)(?P<bullet>- )?\[B(?P<id>\d+)\] (?P<body>.*)$")
CONFIDENCE_VALUE = re.compile(r"^confidence (\d*\.?\d+)$", re.I)
V1_STEP = re.compile(r"^Step (?:t-)?\d+\s*$")
V1_HEADER = re.compile(r"^\s*(Thought|Findings|Context):\s*$")
# Metadata follows the opening line: (low confidence; depends_on [B27]: ...).
# Inspect only the first item, since relation notes can themselves contain ().
NODE_METADATA = re.compile(r"\((high confidence|medium confidence|low confidence|confidence \d*\.?\d+|"
                           r"confirmed by several sources|from the user|one source, stated directly)"
                           r"(?=[;)])", re.I)
REPEAT_TOOLS = {"web_search", "search", "web_fetch", "fetch", "web_search_aligned", "web_fetch_aligned"}
UNEXPECTED_CATEGORIES = {"shown_high", "action_only"}
# Current split_confidence tier, plus the retired provenance labels so that
# archived runs rendered with the old split_confidence are still read correctly.
STRONG_LABELS = {"high confidence", "confirmed by several sources", "from the user",
                 "one source, stated directly"}
HIGH_CONFIDENCE = 0.70  # numeric layouts (v0/split); overridden by --high-confidence

# Reasoning about support/reliability, including the split_confidence words.
SUPPORT_CUES = re.compile(
    CONFIDENCE_CUES.pattern
    + r"|(high|medium|low) confidence|secondhand|single source|one source|stated directly|your own claim|inference"
    r"|speculative|contested|confirmed by|not cross-checked|unverified|reliab"
    r"|二手|单一来源|一个来源|未核实|未经证实|可靠性|推断|推测",
    re.I,
)
# Doubt or a change of plan, i.e. reasoning that leads to a different next action.
STRATEGY_CUES = re.compile(
    ACTION_CUES.pattern
    + r"|different (source|query|angle|approach)|another (source|approach|angle)|instead"
    r"|switch (to|approach)|change (the )?(strategy|approach|query)|independent source"
    r"|换(个|一种|一个)?(思路|策略|来源|关键词|角度)|改用|转而|另一个来源|独立来源|质疑",
    re.I,
)
# The model says it knows it is repeating something.
AWARE_REPEAT = re.compile(
    r"\b(again|already (searched|looked|fetched|done)|previous(ly)? (search|query)|re-?search|re-?run)\b"
    r"|再次|重新(搜索|检索|查)|之前(搜|查|检索)|已经(搜|查|检索)过",
    re.I,
)


def call_target(call: dict[str, Any]) -> str:
    args = call.get("arguments") or {}
    for key in ("query", "q", "search_query", "url", "urls", "question"):
        value = args.get(key)
        if isinstance(value, str):
            return normalize_query(value)
        if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
            return normalize_query(" | ".join(value))
    return canonical(args)


def _json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def graph_steps(acknowledged: list[Any]) -> list[dict[str, Any]]:
    """Steps reconstructed from the acknowledged graph turns, in order."""
    steps: list[dict[str, Any]] = []
    for index, turn in enumerate(acknowledged):
        if not isinstance(turn, dict):
            continue
        role, content = turn.get("role"), str(turn.get("content") or "")
        if role == "assistant":
            calls = [c for c in map(_json_or_none, TOOL_CALL_BLOCK.findall(content)) if isinstance(c, dict)]
            text = TOOL_CALL_BLOCK.sub("", content)
            steps.append({
                "n": len(steps) + 1, "asst_turn": index, "tool_turn": None,
                "calls": [{"id": c.get("id"), "name": c.get("name"), "arguments": c.get("arguments") or {}}
                          for c in calls],
                "results": {},
                "thinking": "\n".join(THINKING_BLOCK.findall(text)),
                "text": THINKING_BLOCK.sub("", text).strip(),
            })
        elif role == "tool" and steps and steps[-1]["tool_turn"] is None:
            steps[-1]["tool_turn"] = index
            for result in map(_json_or_none, TOOL_RESULT_BLOCK.findall(content)):
                if isinstance(result, dict):
                    steps[-1]["results"][result.get("tool_call_id")] = result
    return steps


def trajectory_steps(rows: list[Any]) -> list[dict[str, Any]]:
    """Steps from the JSONL event stream (fallback for steps the graph never got)."""
    out = []
    for row in rows:
        if isinstance(row, dict) and row.get("t") == "llm":
            out.append({
                "calls": [{"id": None, "name": c.get("name"), "arguments": c.get("args") or {}}
                          for c in row.get("tool_calls") or [] if isinstance(c, dict)],
                "thinking": str(row.get("thinking") or ""),
                "text": str(row.get("content") or ""),
            })
    return out


def merge_steps(graph: list[dict[str, Any]], traj: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Graph steps first (they carry turn ids); align trajectory steps by call signature.

    Returns the merged list and how many graph steps matched a trajectory step.
    """
    def sig(step: dict[str, Any]) -> list[str]:
        return [canonical([c["name"], c["arguments"]]) for c in step["calls"]]

    aligned, cursor = 0, 0
    for step in graph:
        for j in range(cursor, min(len(traj), cursor + 4)):
            if sig(traj[j]) == sig(step):
                aligned += 1
                if not step["thinking"]:
                    step["thinking"] = traj[j]["thinking"]
                cursor = j + 1
                break
    merged = list(graph)
    for extra in traj[cursor:] if graph else traj:
        merged.append({**extra, "n": len(merged) + 1, "asst_turn": None, "tool_turn": None, "results": {}})
    return merged, aligned


def map_step_events(steps: list[dict[str, Any]], prepares: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Step number -> the prepare event whose request produced that step."""
    positions, acc = [], 0
    for step in steps:
        positions.append(acc)
        acc += 1 + len(step["calls"])
    by_before: dict[int, dict[str, Any]] = {}
    for event in sorted(prepares, key=lambda e: e.get("call") or 0):
        if isinstance(event.get("messages_before"), int):
            by_before[event["messages_before"]] = event  # last one wins
    offsets = Counter(mb - p for mb in by_before for p in positions if mb - p >= 1)
    mapping: dict[int, dict[str, Any]] = {}
    if offsets:
        offset = offsets.most_common(1)[0][0]
        for step, pos in zip(steps, positions, strict=True):
            if pos + offset in by_before:
                mapping[step["n"]] = by_before[pos + offset]
    return mapping


def shown_nodes(event: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Nodes actually visible in the memory, including v1 inline metadata.

    In v1, confidence belongs to the node, not to one of its numbered search
    hits. BLOCKED result nodes are omitted entirely; action nodes remain.
    """
    out: dict[int, dict[str, Any]] = {}
    section = "findings"
    v1 = False
    for line in (event.get("system_memory") or "").splitlines():
        if V1_STEP.match(line):
            v1, section = True, "thought"
            continue
        heading = V1_HEADER.match(line) if v1 else None
        if heading:
            section = {"Thought": "thought", "Findings": "findings",
                       "Context": "context"}[heading.group(1)]
            continue
        if line.startswith("## "):
            section = "actions" if line.startswith("## Completed actions") else (
                "relations" if line.startswith("## Relations") else "findings")
            continue
        if section == "relations":
            continue
        found = SHOWN_LINE.match(line)
        if not found:
            continue
        # v1 tool calls have a bullet; thought and context are not actions.
        kind = "actions" if v1 and found.group("bullet") else section
        body = found.group("body")
        meta = NODE_METADATA.search(body) if v1 else None
        if meta:
            tail = meta.group(1).lower()
        else:
            legacy = _LABEL_SUFFIX.search(body)
            numeric = re.search(r"\((confidence \d*\.?\d+)\)\s*$", body, re.I)
            tail = legacy.group(1).lower() if legacy else (
                numeric.group(1).lower() if numeric else None)
        value = CONFIDENCE_VALUE.match(tail or "")
        out[int(found.group("id"))] = {
            "section": kind,
            "label": tail if tail and not value else None,
            "confidence": float(value.group(1)) if value else None,
        }
    return out


def is_strong(info: dict[str, Any]) -> bool:
    if info.get("label"):
        return info["label"] in STRONG_LABELS
    return (info.get("confidence") or 0.0) >= HIGH_CONFIDENCE


def load_graph_nodes(trial: Path) -> tuple[dict[int, dict[str, Any]], list[Any]]:
    """Every node ever seen (merged-away ones included) and the acknowledged turns."""
    nodes: dict[int, dict[str, Any]] = {}
    acknowledged: list[Any] = []
    for path in sorted(trial.rglob("graph_snapshots.jsonl")):
        if "bcg_team" in path.parts:
            continue
        for event in read_jsonl(path):
            snap = (event or {}).get("snapshot") or {}
            for node in (snap.get("all_nodes") or []) + snapshot_nodes(snap):
                if isinstance(node, dict) and type(node.get("id")) is int:
                    nodes[node["id"]] = node
    for path in sorted(trial.rglob("state.json")):
        if "bcg_team" in path.parts:
            continue
        state = read_json(path) or {}
        for node in snapshot_nodes(state.get("snapshot") or {}):
            if type(node.get("id")) is int:
                nodes[node["id"]] = node
        if isinstance(state.get("acknowledged"), list) and len(state["acknowledged"]) > len(acknowledged):
            acknowledged = state["acknowledged"]
    return nodes, acknowledged


def attribute_repeats(trial: Path, rows: list[Any], prepares: list[dict[str, Any]]) -> dict[str, Any]:
    nodes, acknowledged = load_graph_nodes(trial)
    steps, aligned = merge_steps(graph_steps(acknowledged), trajectory_steps(rows))
    events = map_step_events(steps, prepares)
    by_turn: dict[int, list[int]] = {}
    for node_id, node in nodes.items():
        turn = (node.get("source") or {}).get("turn_id")
        if isinstance(turn, int):
            by_turn.setdefault(turn, []).append(node_id)

    def reasoning(step: dict[str, Any]) -> str:
        return "\n".join(x for x in (step.get("thinking"), step.get("text")) if x)

    # ── which calls repeat which ────────────────────────────────────────────
    history: list[tuple[int, dict[str, Any], str, frozenset[str]]] = []
    repeats: list[dict[str, Any]] = []
    for step in steps:
        for call in step["calls"]:
            if call["name"] not in REPEAT_TOOLS:
                continue
            target = call_target(call)
            tokens = query_tokens(target)
            earlier, kind = None, None
            for e_step, e_call, e_target, _e_tokens in reversed(history):
                if e_call["name"] == call["name"] and e_target == target:
                    earlier, kind = (e_step, e_call), "exact"
                    break
            if earlier is None and "search" in call["name"]:
                scored = [
                    (jaccard(tokens, e_tokens), e_step, e_call)
                    for e_step, e_call, _e_target, e_tokens in history
                    if e_call["name"] == call["name"] and e_step < step["n"]
                ]
                scored = [x for x in scored if x[0] >= NEAR_DUPLICATE_THRESHOLD]
                if scored:
                    best = max(scored, key=lambda x: (x[0], x[1]))
                    earlier, kind = (best[1], best[2]), "near"
            if earlier is not None:
                repeats.append({"step": step["n"], "call": call, "target": target,
                                "earlier_step": earlier[0], "earlier_call": earlier[1], "kind": kind})
            history.append((step["n"], call, target, tokens))

    # ── what the model saw when it repeated, and how it reasoned ────────────
    out_rows: list[dict[str, Any]] = []
    for item in repeats:
        step = steps[item["step"] - 1]
        early = steps[item["earlier_step"] - 1]
        event = events.get(item["step"])
        thought = reasoning(step)
        early_turns = {t for t in (early["asst_turn"], early["tool_turn"]) if t is not None}
        early_nodes = [i for t in early_turns for i in by_turn.get(t, [])]
        early_actions = [i for i in early_nodes if is_listed_action(classify_node(nodes[i]))]
        if len(early["calls"]) > 1:  # a parallel step: keep the action node for this query
            matching = [
                i for i in early_actions
                if (m := QUERY_IN_NODE.search(node_text(nodes[i])))
                and normalize_query(m.group(1).replace('\\"', '"')) == call_target(item["earlier_call"])
            ]
            early_actions = matching or early_actions
        early_findings = [
            i for i in by_turn.get(early["tool_turn"], []) if classify_node(nodes[i]) == "fact"
        ] if early["tool_turn"] is not None else []
        result = early["results"].get(item["earlier_call"].get("id")) or {}
        failed = bool(result.get("is_error")) or bool(_BLOCKED_RE.search(str(result.get("content") or "")[:400]))
        row: dict[str, Any] = {
            "step": item["step"], "earlier_step": item["earlier_step"], "kind": item["kind"],
            "prepare_call": event.get("call") if event else None,
            "earlier_prepare_call": events.get(item["earlier_step"], {}).get("call"),
            "tool": item["call"]["name"], "target": item["target"][:120],
            "earlier_target": call_target(item["earlier_call"])[:120],
            "graph_nodes_from_earlier": len(early_nodes),
            "earlier_failed": failed,
        }
        if event is None:
            row["category"] = "unmapped"
        elif event.get("fallback") or item["earlier_step"] > (event.get("evicted_steps") or 0):
            row["category"] = "verbatim"
        else:
            seen = shown_nodes(event)
            shown_findings = {i: seen[i] for i in early_findings if i in seen}
            shown_actions = [i for i in early_actions if i in seen]
            strong = [i for i, info in shown_findings.items() if is_strong(info)]
            row.update(
                shown_findings={f"B{i}": info.get("label") or info.get("confidence")
                                for i, info in shown_findings.items()},
                shown_action=[f"B{i}" for i in shown_actions],
            )
            if strong:
                row["category"] = "shown_high"
            elif shown_findings:
                row["category"] = "shown_low"
            elif shown_actions:
                row["category"] = "retry_after_failure" if failed else "action_only"
            else:
                row["category"] = "not_in_graph" if not early_nodes else "not_selected"
            # Diagnosis, meaningful when the graph told it what it needed.
            refs = {int(x) for x in BELIEF_REF.findall(thought)}
            decisions = [i for i in seen if (nodes.get(i) or {}).get("node_type") == "decision"]
            row.update(
                uses_confidence=bool(SUPPORT_CUES.search(thought)),
                changes_strategy=bool(STRATEGY_CUES.search(thought)),
                cites_earlier=bool(refs & (set(shown_findings) | set(shown_actions))),
                aware_of_repeat=bool(AWARE_REPEAT.search(thought)),
                skeleton=bool(shown_actions or decisions),
            )
            if row["category"] in {"shown_high", "action_only"}:
                causes = []
                if not row["uses_confidence"]:
                    causes.append("does_not_read_confidence")
                if not row["skeleton"]:
                    causes.append("no_task_skeleton")
                if not causes and row["changes_strategy"] and row["aware_of_repeat"]:
                    # It read the support level and chose to verify on purpose;
                    # the problem is the near-identical query, not the reading.
                    causes.append("deliberate_verification")
                row["causes"] = causes or ["ignored_visible_evidence"]
        row["expected"] = row["category"] in {"not_in_graph", "not_selected", "shown_low", "retry_after_failure"}
        row["reasoning_excerpt"] = re.sub(r"\s+", " ", thought)[:300]
        out_rows.append(row)

    # ── does the model reason with support levels at all? (whole session) ──
    with_graph = [
        steps[n - 1] for n, e in events.items()
        if not e.get("fallback") and (e.get("evicted_steps") or 0) > 0 and n <= len(steps)
    ]
    texts = [reasoning(s) for s in with_graph]
    uses = [t for t in texts if SUPPORT_CUES.search(t)]
    acts = [t for t in uses if STRATEGY_CUES.search(t)]
    refs = [t for t in texts if BELIEF_REF.search(t)]
    categories = Counter(r["category"] for r in out_rows)
    causes = Counter(c for r in out_rows for c in r.get("causes", []))
    return {
        "steps": len(steps),
        "repeat_step_calls": {n: e.get("call") for n, e in events.items()},
        "graph_steps_aligned": aligned,
        "steps_mapped_to_requests": len(events),
        "repeats": out_rows,
        "repeat_categories": dict(categories),
        "repeat_exact": sum(1 for r in out_rows if r["kind"] == "exact"),
        "repeat_near": sum(1 for r in out_rows if r["kind"] == "near"),
        "unexpected_repeats": sum(1 for r in out_rows if r["category"] in UNEXPECTED_CATEGORIES),
        "unexpected_causes": dict(causes),
        "reasoning_steps_with_graph": len(texts),
        "reasoning_uses_support": len(uses),
        "reasoning_support_to_action": len(acts),
        "reasoning_cites_beliefs": len(refs),
        "reasoning_uses_support_pct": pct(len(uses), len(texts)),
        "reasoning_support_to_action_pct": pct(len(acts), len(texts)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────────

def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def total(path: str) -> float:
        out = 0.0
        for row in rows:
            value = dig(row, path)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out += value
        return out

    n = max(1, len(rows))
    prepares = total("bcg.prepare_calls")
    fallbacks = total("bcg.fallback_calls")
    injected = total("bcg.injected_calls")
    calls = total("trajectory.tool_calls_total")
    recover = total("trajectory.bcg_recover_calls")
    agent_in = total("tokens.agent.input_tokens")
    agent_out = total("tokens.agent.output_tokens")

    fallback_reasons: Counter = Counter()
    conf_buckets: Counter = Counter()
    label_counts: Counter = Counter()
    node_kinds: Counter = Counter()
    rel_types: Counter = Counter()
    for row in rows:
        fallback_reasons.update(row["bcg"]["fallback_reasons"])
        conf_buckets.update(row["bcg"]["graph"]["confidence_buckets"])
        label_counts.update(row["bcg"]["graph"].get("confidence_labels") or {})
        node_kinds.update(row["bcg"]["graph"]["node_kinds"])
        rel_types.update(row["bcg"]["graph"]["relation_types"])

    repeat_categories: Counter = Counter()
    repeat_causes: Counter = Counter()
    for row in rows:
        repeat_categories.update(row["attribution"]["repeat_categories"])
        repeat_causes.update(row["attribution"]["unexpected_causes"])
    reasoning_steps = total("attribution.reasoning_steps_with_graph")

    nodes_total = total("bcg.graph.nodes_total")
    graph_tokens = sum(
        (
            (row["tokens"].get("graph_declared") or {}).get("total_tokens")
            or (row["bcg"]["graph_token_usage"] or {}).get("total_tokens")
            or 0
        )
        for row in rows
    )

    return {
        "tasks": len(rows),
        "task_ids": [r["task"] for r in rows],
        "status_counts": dict(Counter(str(r["status"]) for r in rows)),
        "stopped_by": dict(Counter(str(r["stopped_by"]) for r in rows)),
        "health": {
            "prepare_calls": int(prepares),
            "fallback_calls": int(fallbacks),
            "fallback_rate_pct": pct(fallbacks, prepares),
            "fallback_reasons": dict(fallback_reasons),
            "injected_calls": int(injected),
            "injection_rate_pct": pct(injected, prepares),
            "llm_errors": sum(sum(r["log"]["llm_error_lines"].values()) for r in rows),
        },
        "graph": {
            "nodes_total": int(nodes_total),
            "nodes_per_task": round(nodes_total / n, 1),
            "node_kinds": dict(node_kinds),
            "action_node_pct": pct(node_kinds.get("action", 0), nodes_total),
            "relations_total": int(total("bcg.graph.relations_total")),
            "relation_types": dict(rel_types),
            "contradicts_edges": int(total("bcg.graph.contradicts_edges")),
            "confidence_buckets": dict(conf_buckets),
            "confidence_labels": dict(label_counts.most_common()),
            "confidence_distinct_values": max(
                (r["bcg"]["graph"]["confidence_distinct_values"] for r in rows), default=0
            ),
            "confidence_spread_pct_low": pct(conf_buckets.get("low <0.50", 0), nodes_total),
            "source_coverage_pct": round(
                statistics.fmean([r["bcg"]["graph"]["source_coverage_pct"] for r in rows] or [0]), 1
            ),
            "tool_name_coverage_pct": round(
                statistics.fmean([r["bcg"]["graph"]["tool_name_coverage_pct"] for r in rows] or [0]), 1
            ),
        },
        "core": {
            "A_recover_calls": int(recover),
            "A_recover_per_task": round(recover / n, 1),
            "A_recover_success_pct": pct(recover - total("trajectory.bcg_recover_misses"), recover),
            "A_recover_bad_arg_type": int(total("trajectory.bcg_recover_bad_arg_type")),
            "B_belief_refs": int(total("trajectory.belief_refs_total")),
            "B_belief_refs_distinct": int(total("trajectory.belief_refs_distinct")),
            "B_cue_blocks": int(total("trajectory.confidence_cue_blocks")),
            "B_cue_with_ref": int(total("trajectory.cue_with_belief_ref")),
            "B_strong_reactions": int(total("trajectory.strong_confidence_reactions")),
            "C_duplicate_calls": int(total("trajectory.duplicate_tool_calls")),
            "C_duplicate_search_calls": int(total("trajectory.duplicate_search_calls")),
            "C_duplicate_rate_pct": pct(total("trajectory.duplicate_tool_calls"), calls),
            "C_repeated_query_calls": int(total("trajectory.repeated_query_calls")),
            "C_preventable_repeats": sum(
                len(r["trajectory"]["preventable_repeats"]) for r in rows
            ),
            "C_near_duplicate_pairs": int(total("trajectory.near_duplicate_pairs")),
            "C_repeats_attributed": int(total("attribution.repeat_exact") + total("attribution.repeat_near")),
            "C_repeat_categories": dict(repeat_categories),
            "C_unexpected_repeats": int(total("attribution.unexpected_repeats")),
            "C_unexpected_causes": dict(repeat_causes),
            "B_reasoning_uses_support_pct": pct(total("attribution.reasoning_uses_support"), reasoning_steps),
            "B_reasoning_support_to_action_pct": pct(
                total("attribution.reasoning_support_to_action"), reasoning_steps
            ),
            "C_query_coverage_pct": round(
                statistics.fmean([r["trajectory"]["query_coverage_pct"] for r in rows] or [0]), 1
            ),
        },
        "efficiency": {
            "turns": int(total("log.turns")),
            "turns_per_task": round(total("log.turns") / n, 1),
            "tool_calls": int(calls),
            "search_calls": int(total("trajectory.search_calls")),
            "fetch_calls": int(total("trajectory.fetch_calls")),
            "duration_s": round(total("duration_s"), 1),
            "duration_per_task_s": round(total("duration_s") / n, 1),
            "agent_input_tokens": int(agent_in),
            "agent_output_tokens": int(agent_out),
            "agent_total_tokens": int(agent_in + agent_out),
            "agent_tokens_per_task": round((agent_in + agent_out) / n),
            "graph_total_tokens": int(graph_tokens),
        },
        "output": {
            "words_counted": int(total("report.words_counted")),
            "words_per_task": round(total("report.words_counted") / n),
            "headings": int(total("report.headings")),
            "urls_cited": int(total("report.urls_cited")),
            "domains_cited": int(total("report.domains_cited")),
            "with_references": int(total("report.has_references_section")),
            "reference_entries": int(total("report.reference_entries")),
            "doi_mentions": int(total("report.doi_mentions")),
            "blocked_hits": int(total("report.blocked_citation_hits")),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────────────

RULE = "─" * 78
BAR = "═" * 78


def section(num: str, title: str, why: str, brief: bool) -> list[str]:
    out = ["", BAR, f"§{num}  {title}", BAR]
    if not brief:
        out += ["", *(f"  {line}" for line in why.strip().splitlines()), ""]
    return out


def render(run: dict[str, Any], brief: bool = False, detail: bool = True) -> str:
    agg = run["aggregate"]
    rows = run["tasks"]
    one = rows[0] if len(rows) == 1 else None
    out: list[str] = []

    # ── §0 identity ─────────────────────────────────────────────────────────
    meta = run["meta"]
    out += [
        BAR,
        "BCG EXPERIMENT REPORT",
        BAR,
        f"  run dir     {run['run_dir']}",
        f"  pipeline    {meta.get('pipeline')}        profile  {meta.get('profile')}",
        f"  agent model {meta.get('agent_model')}",
        f"  graph url   {meta.get('graph_url')}   recent_turns={meta.get('recent_turns')}"
        f"  graph_chars={meta.get('graph_chars')}",
        f"  tasks       {agg['tasks']}  ({', '.join(agg['task_ids'])})",
    ]
    tags = one["bcg"]["variant_tags"] if one else {}
    if tags:
        out.append(f"  variant     {tags}")
    else:
        out.append("  variant     (no prepare events)")

    # ── §1 health gate ──────────────────────────────────────────────────────
    h = agg["health"]
    gate_ok = h["fallback_rate_pct"] == 0 and h["injected_calls"] > 0
    out += section(
        "1",
        "HEALTH GATE — is this run comparable at all?",
        """WHAT: how often BCG.prepare() succeeded, and how often it actually put a
graph block into the request.
WHY: on any failure prepare() returns the full message list unchanged, so the
context is not compressed and the model never sees the graph. A run with
fallbacks is measuring the fallback path, not your change. Treat a non-zero
fallback rate as "this run is void" rather than as a small defect.
PASS: fallback_rate = 0% AND injected_calls > 0.""",
        brief,
    )
    out += [
        f"  prepare calls          {h['prepare_calls']}",
        f"  fallbacks              {h['fallback_calls']}  ({h['fallback_rate_pct']}%)",
        f"  injected (graph shown) {h['injected_calls']}  ({h['injection_rate_pct']}%)",
        f"  LLM errors in log      {h['llm_errors']}",
        f"  status                 {agg['status_counts']}",
        f"  stopped_by             {agg['stopped_by']}",
        "",
        f"  >>> GATE {'PASS' if gate_ok else 'FAIL'}",
    ]
    if h["fallback_reasons"]:
        out.append(f"      reasons: {h['fallback_reasons']}")
        out.append("      graph_retry_cooldown entries are knock-on skips after a real")
        out.append("      failure (the runtime skips the next two calls), not independent")
        out.append("      failures. Fix the first-cause reason.")
    if one and one["bcg"]["fallback_calls_detail"]:
        out.append("      failing calls:")
        for item in one["bcg"]["fallback_calls_detail"][:10]:
            out.append(f"        call {item['call']:>3}  {item['reason']:<24} {item['ms']} ms")
        out.append("      <10 ms  = connection refused, the server was already down")
        out.append("      >1000 ms = the request started and then failed (crash or timeout)")
    if one and one["bcg"]["final_flush"]:
        out.append(f"      final flush: {one['bcg']['final_flush']}")

    # ── §2 graph quality ────────────────────────────────────────────────────
    g = agg["graph"]
    out += section(
        "2",
        "GRAPH QUALITY — does the graph carry the signals the experiment needs?",
        """WHAT: what the construction server actually produced.
WHY: three downstream changes depend on properties of the graph, not on the
rendering code. If the property is missing, the corresponding change cannot
work no matter how it is written:
  - confidence spread  -> goal B (react to low confidence) and tiered rendering
  - source coverage    -> goal A (bcg_recover returns something useful)
  - action-node share  -> recorded tool calls that target goal C (v1: within Steps)
Fix these in the construction config (belief_graph.extractor) before changing
any rendering code.""",
        brief,
    )
    out += [
        f"  nodes                  {g['nodes_total']}  ({g['nodes_per_task']} per task)",
        f"  node kinds             {g['node_kinds']}   action share {g['action_node_pct']}%",
        f"  relations              {g['relations_total']}  {g['relation_types']}",
        f"  contradicts edges      {g['contradicts_edges']}",
        "",
        f"  confidence buckets     {g['confidence_buckets']}",
        f"  support labels         {g['confidence_labels'] or '(unavailable: run inside the repo)'}",
        f"  distinct values        {g['confidence_distinct_values']}",
        f"  source coverage        {g['source_coverage_pct']}%",
        f"  tool_name coverage     {g['tool_name_coverage_pct']}%",
    ]
    if one:
        gg = one["bcg"]["graph"]
        out += [
            f"  confidence median      {gg['confidence_median']}   stdev {gg['confidence_stdev']}",
            f"  confidence histogram   {gg['confidence_value_counts']}",
            f"  queries recorded       {len(gg['recorded_queries'])}",
            f"  problem id             {', '.join(gg['problem_ids']) or '(none)'}",
        ]
    out.append("")
    if g["confidence_spread_pct_low"] < 20:
        out += [
            f"  !! only {g['confidence_spread_pct_low']}% of beliefs sit below 0.50.",
            "     Goal B has almost no signal to work with, and a three-tier",
            "     rendering would leave one or two tiers empty. Raise the spread in",
            "     the extractor before investing in confidence-driven rendering.",
        ]
    if one and one["bcg"]["graph"]["confidence_distinct_values"] <= 8:
        out += [
            f"  !! confidence takes only {one['bcg']['graph']['confidence_distinct_values']} distinct values.",
            "     That is a category label per node type, not a reliability estimate.",
            "     Check whether the extractor is assigning fixed values by node kind.",
        ]
    if g["source_coverage_pct"] < 70:
        out += [
            f"  !! source coverage {g['source_coverage_pct']}% — bcg_recover will often",
            "     return nothing, which trains the model to stop calling it.",
            "     Check belief_graph.extractor.require_excerpt.",
        ]
    if g["tool_name_coverage_pct"] < 20 and g["action_node_pct"] < 10:
        out += [
            "  !! few nodes record which tool produced them, and few read as action",
            "     records. An action listing (including v1 Steps) would have little to show.",
        ]
    if g["contradicts_edges"] == 0:
        out += [
            "  ·  no contradicts edges in this run. Contradiction is a stronger",
            "     trigger for re-verification than a low score, so rendering it",
            "     prominently will not help until the graph produces some.",
        ]

    # ── §3 injection timeline ───────────────────────────────────────────────
    out += section(
        "3",
        "INJECTION — how much context was replaced by how much graph",
        """WHAT: per call, how many messages were dropped and what the graph block
cost in characters.
WHY: this is the mechanism the whole system rests on. messages_removed shows
the compression actually achieved; graph_chars against the budget shows whether
the client-side hard cap is binding. trim_dropped_nodes is the number the
selector offered that did not fit — if it is always 0 the budget is not the
constraint and a smarter trim policy would change nothing.""",
        brief,
    )
    if one:
        b = one["bcg"]
        out += [
            f"  first injection at call  {b['first_injection_call']}",
            f"  max evicted steps        {b['evicted_steps_max']}",
            f"  graph turns written      {b['graph_turns_written']}",
            "",
            f"  messages before   {fmt_stats(b['messages_before'])}",
            f"  messages after    {fmt_stats(b['messages_after'])}",
            f"  messages removed  {fmt_stats(b['messages_removed'])}",
            f"  nodes selected    {fmt_stats(b['selected_nodes'])}",
            f"  nodes rendered    {fmt_stats(b['rendered_nodes'])}",
            f"  relations shown   {fmt_stats(b['selected_relations'])}",
            f"  graph chars       {fmt_stats(b['graph_chars'])}  (budget {meta.get('graph_chars', '?')})",
            f"  prepare latency   {fmt_stats(b['prep_duration_ms'], ' ms')}",
        ]
        out.append(f"  actions listed    {fmt_stats(b['action_nodes_shown'])}")
        if b.get("labels_shown"):
            out.append(f"  labels shown      {b['labels_shown']}")
        if b["action_chars"] is not None:
            out.append(f"  action text       {fmt_stats(b['action_chars'], ' chars')}")
        if b["trim_dropped_nodes"] is None:
            out += [
                "  trim dropped      unknown (no selector_result in the audit log)",
            ]
        else:
            out.append(f"  trim dropped      {fmt_stats(b['trim_dropped_nodes'])}")
            if b["trim_dropped_node_ids"]:
                out.append(f"                    dropped ids: {b['trim_dropped_node_ids'][:20]}")
            elif b["trim_dropped_nodes"]["max"] == 0:
                out.append("                    always 0. With *_pcst retrieval this is expected:")
                out.append("                    PCST budgets the rendered block itself, so the")
                out.append("                    renderer never trims. With focused it means the")
                out.append("                    budget never bound.")
        if detail and b["timeline"]:
            out += ["", "  per-call timeline:", "",
                    "   call  fallback                 evict  msgs      nodes rel  chars  drop   ms",
                    "   " + RULE[:72]]
            for t in b["timeline"]:
                fb = (t["fallback"] or "")[:22]
                msgs = f"{t['before']}->{t['after']}" if t["before"] is not None else "-"
                out.append(
                    f"   {t['call']!s:>4}  {fb:<24}{t['evicted']:>5}  {msgs:<9}"
                    f"{t['nodes']:>5}{t['rels']:>4}{t['chars']:>7}"
                    f"{'' if t['dropped'] is None else t['dropped']:>6}{t['ms']:>6}"
                )

    # ── §4 core A ───────────────────────────────────────────────────────────
    c = agg["core"]
    out += section(
        "4",
        "GOAL A — does the model expand beliefs instead of guessing?",
        """WHAT: bcg_recover usage and whether those calls returned anything.
WHY: recover is the only way the model can get back the exact text behind a
belief once the original step has been evicted. Low usage can mean two very
different things, and the success rate tells them apart: if calls succeed but
are rare, the rendering is not advertising recoverability; if calls fail, the
graph lacks source turn ids and the model has learned the tool is useless.
A failed recover is worse than no recover, so success rate is the gate and
call count is the target.""",
        brief,
    )
    out += [
        f"  bcg_recover calls      {c['A_recover_calls']}  ({c['A_recover_per_task']} per task)",
        f"  returned a source      {c['A_recover_success_pct']}%",
        f"  non-integer belief_id  {c['A_recover_bad_arg_type']}",
    ]
    if one:
        out.append(f"  belief ids requested   {one['trajectory']['bcg_recover_belief_ids']}")
    if c["A_recover_bad_arg_type"]:
        out += [
            "  !! the model passed belief_id as a non-integer. Widen the signature to",
            "     (belief_id: int | str) and coerce, or every call fails for a reason",
            "     that has nothing to do with the rendering you are testing.",
        ]
    if c["A_recover_calls"] == 0:
        out += [
            "  ·  zero calls. Baseline for goal A. The rendering currently gives no",
            "     indication of which beliefs can be expanded.",
        ]

    # ── §5 core B ───────────────────────────────────────────────────────────
    out += section(
        "5",
        "GOAL B — does the model read the graph and react to confidence?",
        """WHAT: three nested signals, weakest to strongest.
  belief refs      the model wrote [Bnn] in its reasoning — it is reading the
                   block at all, and can point at a specific node.
  cue blocks       reasoning containing reliability language (uncertain,
                   contradictory, needs verification...). Cheap regex, noisy.
  cue + ref        the reliability language appears next to a belief id.
  strong           cue + belief id + an explicit intent to go get more evidence.
                   This is the behaviour the whole confidence effort is for.
WHY: the strong count is the real metric; the others exist to show where the
chain breaks. Refs at zero means the rendering is not being read; refs high but
strong at zero means it is read but confidence is being ignored.""",
        brief,
    )
    out += [
        f"  assistant blocks       {int(sum(r['trajectory']['assistant_blocks'] for r in rows))}",
        f"  belief refs [Bnn]      {c['B_belief_refs']} total / {c['B_belief_refs_distinct']} distinct",
        f"  reliability cues       {c['B_cue_blocks']} blocks",
        f"  cue + belief ref       {c['B_cue_with_ref']} blocks",
        f"  strong reactions       {c['B_strong_reactions']} blocks   <<< the metric",
    ]
    if one and one["trajectory"]["belief_refs_ids"]:
        out.append(f"  ids referenced         {one['trajectory']['belief_refs_ids']}")
    if one and detail:
        for sample in one["trajectory"]["samples_strong"]:
            out += ["", "  strong sample:", *(f"    | {ln}" for ln in sample.splitlines()[:6])]
        if not one["trajectory"]["samples_strong"]:
            for sample in one["trajectory"]["samples_cue"]:
                out += ["", "  cue-only sample:", *(f"    | {ln}" for ln in sample.splitlines()[:5])]
    if c["B_belief_refs"] == 0:
        out += [
            "",
            "  ·  zero belief references. The model never pointed at a node. Either it",
            "     is not reading the block, or nothing in the rendering invites a",
            "     reference. Asking for [Bnn] citations in the guide would raise this",
            "     number but also contaminate it — keep that as a separate variant.",
        ]

    # ── §6 core C ───────────────────────────────────────────────────────────
    out += section(
        "6",
        "GOAL C — does the model stop repeating work the graph remembers?",
        """WHAT: identical tool calls, repeated search queries, and the subset of
repeats where the graph had already recorded that exact query.
WHY: this is the most concrete cost of evicting history. Once a search result
is gone from the context, nothing stops the model running the same search
again — except the graph telling it the search happened. preventable_repeats
is the sharp metric: the query was in the graph, in front of the model, and it
searched again anyway. That number going to zero is what a completed-actions
section is supposed to achieve.""",
        brief,
    )
    out += [
        f"  tool calls             {agg['efficiency']['tool_calls']}",
        f"  identical repeats      {c['C_duplicate_calls']}  ({c['C_duplicate_rate_pct']}% of calls)",
        f"  of those, search/fetch {c['C_duplicate_search_calls']}   <<< the ones that cost work",
        f"  repeated search calls  {c['C_repeated_query_calls']}",
        f"  preventable repeats    {c['C_preventable_repeats']}   <<< the metric",
        f"  near-duplicate pairs   {c['C_near_duplicate_pairs']}  "
        f"(content-word overlap >= {NEAR_DUPLICATE_THRESHOLD})",
    ]
    if one:
        t = one["trajectory"]
        out.append(f"  duplicates by tool     {t['duplicate_by_name']}")
        out.append(f"  distinct queries       {t['distinct_queries']} of {t['search_calls']} searches")
        out.append(
            f"  queries listed in block {t['queries_listed_in_block']} "
            f"({t['query_coverage_pct']}%)   <<< rendered-action coverage"
        )
        if t["duplicate_by_name"].get("bcg_recover"):
            out += [
                "  ·  repeated bcg_recover calls inflate the identical-repeats count.",
                "     Re-reading a belief is cheap and is goal A working, not goal C",
                "     regressing; compare the search/fetch line across variants.",
            ]
        if t["preventable_repeats"] and detail:
            out += ["", "  repeats the graph had already recorded:"]
            for query, info in list(t["preventable_repeats"].items())[:8]:
                out.append(f"    {info['recorded_as']:<6} x{info['times']}  {query[:60]}")
        if t["near_duplicate_queries"] and detail:
            out += ["", "  searches that asked nearly the same thing:"]
            for pair in t["near_duplicate_queries"][:6]:
                out.append(f"    {pair['overlap']}  {pair['a'][:52]}")
                out.append(f"          {pair['b'][:52]}")
        if t["repeated_signatures"] and detail:
            out += ["", "  most repeated call signatures:"]
            for sig in t["repeated_signatures"][:5]:
                args = canonical(sig["args"])[:70]
                out.append(f"    x{sig['times']}  {sig['name']}  {args}")

    # ── §6b repeat attribution ─────────────────────────────────────────────
    out += section(
        "6b",
        "REPEAT ATTRIBUTION — what did the model see when it repeated a call?",
        """WHAT: every search/fetch that repeats an earlier one (exact, or a search with
content-word overlap >= the near-duplicate threshold), joined to the request
that produced it: was the earlier step still verbatim, and if it had been
evicted, which of its graph nodes were in the injected block and with what
support (the label or number exactly as rendered on that call).
  expected    not_in_graph   the earlier step produced no node at all
              not_selected   it did, but none was in the block
              shown_low      only weaker-than-threshold findings were shown
              retry_after_failure  the earlier call failed or was blocked
  UNEXPECTED  shown_high     a strongly supported finding from it was shown
              action_only    an action was visible, but no finding was shown
  other       verbatim       the earlier result was still in the context
                             verbatim (or a fallback kept all history): not a
                             graph problem
For the unexpected ones, the reasoning of that same step is checked:
  does_not_read_confidence   no support/reliability language at all
  no_task_skeleton           neither the earlier action nor any decision node
                             was in the block, so nothing marked it as done
  deliberate_verification    it talked about support, knew it was repeating and
                             meant to verify: reading worked, the query did not
                             change enough
  ignored_visible_evidence   both were present and it repeated anyway
The session-wide line below is the direct test of "reads confidence": among
steps that had a graph in context, how often the reasoning talks about
support, and how often that talk leads to doubt or a change of plan.""",
        brief,
    )
    cats = c["C_repeat_categories"]
    order = ["not_in_graph", "not_selected", "shown_low", "retry_after_failure",
             "shown_high", "action_only", "verbatim", "unmapped"]
    out += [
        f"  repeats attributed     {c['C_repeats_attributed']}"
        + (f"  (exact {one['attribution']['repeat_exact']} / near {one['attribution']['repeat_near']})" if one else ""),
        "  by category            " + ("  ".join(f"{k}={cats[k]}" for k in order if cats.get(k)) or "none"),
        f"  UNEXPECTED             {c['C_unexpected_repeats']}   <<< the metric",
        f"  causes                 {c['C_unexpected_causes'] or '-'}",
        f"  reasoning w/ graph     uses support language {c['B_reasoning_uses_support_pct']}%"
        f"   -> doubt / change of plan {c['B_reasoning_support_to_action_pct']}%",
    ]
    if one:
        # Step numbers are agent steps; --dump-memory takes BCG prepare call numbers.
        # Keep both so the exact injected context can be inspected without guessing.
        a = one["attribution"]
        step_calls = a.get("repeat_step_calls", {})
        out += ["", "  repeat events by category (repeat step <- original step; step -> prepare CALL):"]
        for category in order:
            matching = [r for r in a["repeats"] if r["category"] == category]
            if not matching:
                continue
            out.append(f"    {category:<20} ({len(matching)} repeats):")
            for r in matching:
                now, earlier = r["step"], r["earlier_step"]
                out.append(
                    f"      step {now} <- step {earlier} [{r['kind']}] "
                    f"memory={step_calls.get(now, '?')} "
                    f"original-memory={step_calls.get(earlier, '?')} "
                    f"{r['tool']} {r['target'][:75]}"
                )
        out += [
            "  Inspect model output/tool calls: --dump-step 11 and --dump-step 14",
            "  Inspect graph before repeat: --dump-memory 14 (use memory=CALL, not step blindly).",
        ]
    if one:
        a = one["attribution"]
        out.append(
            f"  alignment              {a['steps']} steps, {a['graph_steps_aligned']} matched to the "
            f"trajectory, {a['steps_mapped_to_requests']} mapped to a request"
        )
        if a["steps"] and a["steps_mapped_to_requests"] < 0.8 * a["steps"]:
            out.append("  !! many steps could not be matched to a request; categories are partial.")
        if c["B_reasoning_uses_support_pct"] < 10 and a["reasoning_steps_with_graph"] >= 5:
            out += [
                "  !! the reasoning almost never mentions support or reliability while a",
                "     graph is in context: evidence for 'does not read confidence'.",
            ]
        unexpected = [r for r in a["repeats"] if r["category"] in UNEXPECTED_CATEGORIES]
        if unexpected and detail:
            out += ["", "  unexpected repeats (use --dump-repeats for all):"]
            for r in unexpected[:8]:
                out += [
                    f"    step {r['step']:>3} <- step {r['earlier_step']:<3} {r['kind']:<5} {r['category']:<12}"
                    f" {r['tool']} \"{r['target'][:48]}\"",
                    f"       shown findings {r.get('shown_findings') or '{}'}  action {r.get('shown_action') or []}",
                    f"       causes {r.get('causes')}  support-talk={r.get('uses_confidence')}"
                    f"  cites-earlier={r.get('cites_earlier')}  aware={r.get('aware_of_repeat')}",
                    f"       | {r['reasoning_excerpt'][:150]}",
                ]

    # ── §7 efficiency ───────────────────────────────────────────────────────
    e = agg["efficiency"]
    out += section(
        "7",
        "COST — did the gains cost more than they are worth?",
        """WHAT: turns, tool calls, wall time and tokens on both sides.
WHY: goal A pushes recover calls up and goal C pushes searches down, and both
change the turn count. A variant that triples recover usage while adding 30%
more turns and no better answer is a regression. Agent input tokens are the
most sensitive number here: if BCG is working they should stay roughly flat as
the session grows, and if they climb linearly the projection is not compressing
(usually a fallback, see §1).""",
        brief,
    )
    out += [
        f"  turns                  {e['turns']}  ({e['turns_per_task']} per task)"
        + (f"   [{one['log']['turns_source']}]" if one else ""),
        f"  tool calls             {e['tool_calls']}  (search {e['search_calls']} / fetch {e['fetch_calls']})",
        f"  wall time              {e['duration_s']}s  ({e['duration_per_task_s']}s per task)",
        f"  agent tokens           in {e['agent_input_tokens']}  out {e['agent_output_tokens']}"
        f"  total {e['agent_total_tokens']}",
        f"  agent tokens/task      {e['agent_tokens_per_task']}",
        f"  graph tokens           {e['graph_total_tokens'] or 'unavailable'}",
    ]
    if one:
        out.append(f"  tool breakdown         {one['trajectory']['tool_calls_by_name']}")

    # ── §8 output ───────────────────────────────────────────────────────────
    o = agg["output"]
    out += section(
        "8",
        "OUTPUT — did the answer survive?",
        """WHAT: the benchmark's deterministic diagnostics plus a CJK-aware word
count.
WHY: these are not accuracy scores and the official rubric is not implemented
in this runner, so treat them as a regression guard rather than a result. The
useful signal is relative: a variant that improves A/B/C while citations or
length collapse has traded the answer for the metric.""",
        brief,
    )
    out += [
        f"  words (CJK-aware)      {o['words_counted']}  ({o['words_per_task']} per task)",
        f"  headings               {o['headings']}",
        f"  urls cited             {o['urls_cited']}   domains {o['domains_cited']}",
        f"  reference entries      {o['reference_entries']}   DOIs {o['doi_mentions']}",
        f"  references section     {o['with_references']}/{agg['tasks']}",
        f"  blocked-source hits    {o['blocked_hits']}",
    ]
    if o["reference_entries"] and not o["urls_cited"]:
        out += [
            "  ·  urls_cited is 0 but the report has a reference list. The benchmark",
            "     metric counts URLs only, so an academic bibliography scores zero.",
            "     Track reference entries instead when comparing variants.",
        ]
    if one:
        r = one["report"]
        out += [
            f"  words as benchmark counts  {r['words_reported']}  "
            f"(whitespace split; undercounts Chinese)",
            f"  urls in text               {r['urls_in_text']} ({r['urls_distinct']} distinct)",
            f"  answer_status              {one['answer_status'] or '(none)'}"
            f"   source {one['answer_source'] or '(none)'}",
        ]
        if one["stopped_by"] == "no_tool":
            out += [
                "  ·  stopped_by=no_tool. On stateful-react-agent the loop policy is",
                "     no_tool_behavior='stop', so a turn without tool calls IS the",
                "     answer — this is a normal finish. On agent_team the same reason",
                "     means the nudge budget ran out, which is a truncated run.",
            ]

    # ── §9 verdict ──────────────────────────────────────────────────────────
    out += ["", BAR, "§9  WHAT TO DO NEXT", BAR, ""]
    todo: list[str] = []
    if not gate_ok:
        todo.append("Fix the health gate first; nothing below §1 is comparable.")
    if g["confidence_spread_pct_low"] < 20:
        todo.append(
            "Confidence has no spread. Either fix it in the extractor, or drop the "
            "tiered-rendering variant and pursue goals A and C first."
        )
    if g["source_coverage_pct"] >= 70 and c["A_recover_calls"] <= 1:
        todo.append(
            "Recover works but is unused — mark recoverable beliefs in the rendering "
            "(goal A has a clear path here)."
        )
    if c["C_preventable_repeats"] > 0:
        todo.append(
            f"{c['C_preventable_repeats']} searches repeated a query the graph had "
            "recorded — a visible action record (v1: inside Step) targets this."
        )
    if c["C_unexpected_causes"].get("does_not_read_confidence"):
        todo.append(
            f"{c['C_unexpected_causes']['does_not_read_confidence']} unexpected repeats came with no "
            "support language in the reasoning: work on how confidence is presented/explained."
        )
    if c["C_unexpected_causes"].get("no_task_skeleton"):
        todo.append(
            f"{c['C_unexpected_causes']['no_task_skeleton']} unexpected repeats had a finding shown but "
            "nothing marking the search as done: keep the action/decision skeleton in the block."
        )
    if one and ((one["bcg"]["action_nodes_shown"] or {}).get("p50") or 0) <= 2 \
            and one["bcg"]["graph"]["node_kinds"].get("action", 0) > 6:
        todo.append(
            "The graph holds many action nodes but only a couple reach the model. "
            "The selector caps search history (FOCUSED_SEARCH_LIMIT) and keeps it "
            "only as provenance for a retained finding, so the completed-actions "
            "section is starved at the source, not by the renderer."
        )
    if not tags:
        todo.append("No prepare events, so the variant is unknown; check §1.")
    if not todo:
        todo.append("Healthy baseline. Archive it and start the first variant.")
    out += [f"  {i}. {line}" for i, line in enumerate(todo, 1)]
    out.append("")
    return "\n".join(out)


def render_per_task(run: dict[str, Any]) -> str:
    head = (
        f"{'task':<8}{'status':<16}{'turns':>6}{'tools':>6}{'dup':>5}{'prev':>5}"
        f"{'rec':>5}{'refs':>6}{'strong':>7}{'fb':>5}{'inj':>5}{'words':>7}{'refs#':>6}"
    )
    lines = ["", head, "─" * len(head)]
    for row in run["tasks"]:
        t, b = row["trajectory"], row["bcg"]
        lines.append(
            f"{row['task']:<8}{str(row['status'])[:15]:<16}{row['log']['turns'] or 0:>6}"
            f"{t['tool_calls_total']:>6}{t['duplicate_tool_calls']:>5}"
            f"{len(t['preventable_repeats']):>5}{t['bcg_recover_calls']:>5}"
            f"{t['belief_refs_total']:>6}{t['strong_confidence_reactions']:>7}"
            f"{b['fallback_calls']:>5}{b['injected_calls']:>5}"
            f"{row['report']['words_counted']:>7}{row['report']['reference_entries'] or 0:>6}"
        )
    lines += [
        "",
        "  dup=identical repeated calls   prev=repeats the graph had recorded",
        "  rec=bcg_recover calls   refs=[Bnn] mentions   strong=confidence reactions",
        "  fb=fallback prepares    inj=prepares that showed a graph",
    ]
    return "\n".join(lines)


COMPARE = [
    ("health.fallback_rate_pct", "fallback %", "must stay 0"),
    ("core.A_recover_calls", "A recover calls", "higher"),
    ("core.A_recover_success_pct", "A recover success %", "higher"),
    ("core.B_belief_refs", "B belief refs", "higher"),
    ("core.B_strong_reactions", "B strong reactions", "higher"),
    ("core.C_duplicate_calls", "C duplicate calls", "lower"),
    ("core.C_duplicate_search_calls", "C duplicate searches", "lower"),
    ("core.C_preventable_repeats", "C preventable repeats", "lower"),
    ("core.C_near_duplicate_pairs", "C near-duplicate pairs", "lower"),
    ("core.C_query_coverage_pct", "C query coverage %", "higher"),
    ("core.C_unexpected_repeats", "C unexpected repeats", "lower"),
    ("core.B_reasoning_uses_support_pct", "B reasoning uses support %", "higher"),
    ("core.B_reasoning_support_to_action_pct", "B support -> action %", "higher"),
    ("efficiency.turns", "turns", "watch"),
    ("efficiency.tool_calls", "tool calls", "watch"),
    ("efficiency.agent_total_tokens", "agent tokens", "lower"),
    ("efficiency.duration_s", "wall seconds", "watch"),
    ("graph.nodes_total", "graph nodes", "should not move"),
    ("output.words_counted", "report words", "should not drop"),
    ("output.urls_cited", "urls cited", "should not drop"),
    ("output.reference_entries", "reference entries", "should not drop"),
]


def render_compare(base: dict[str, Any], variant: dict[str, Any]) -> str:
    lines = [
        "",
        BAR,
        f"COMPARE   baseline {base['run_dir']}",
        f"          variant  {variant['run_dir']}",
        BAR,
        "",
        f"  {'metric':<24}{'baseline':>11}{'variant':>11}{'change':>12}   want",
        "  " + RULE[:72],
    ]
    for path, label, want in COMPARE:
        a, b = dig(base["aggregate"], path), dig(variant["aggregate"], path)
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            continue
        delta = b - a
        rel = f"{pct(delta, a):+.0f}%" if a else "n/a"
        mark = "=" if delta == 0 else ("+" if delta > 0 else "-")
        lines.append(f"  {label:<24}{a:>11.1f}{b:>11.1f}{mark + f'{delta:+.1f} ' + rel:>12}   {want}")
    lines += [
        "",
        "  'should not move' rows are sanity checks: if the graph node count changed,",
        "  the construction config changed too and this is not a clean A/B.",
        "  One run per variant is not a result — repeat 3x and compare medians.",
        "",
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Entry points
# ─────────────────────────────────────────────────────────────────────────────

def load_run(run_dir: Path, only: set[str] | None = None) -> dict[str, Any]:
    meta = read_json(run_dir / "run.json") or {}
    summary = read_json(run_dir / "summary.json") or {}
    trials = find_trials(run_dir)
    if only:
        trials = [t for t in trials if t.name in only]
    if not trials:
        print(f"warning: no trials under {run_dir}"
              + (f" matching {sorted(only)}" if only else ""), file=sys.stderr)
    rows = [collect_trial(t) for t in trials]
    for row in rows:
        row["bcg"]["graph"].pop("nodes_by_id", None)
    merged = {**summary, **meta}
    return {
        "run_dir": str(run_dir),
        "meta": merged,
        "tasks": rows,
        "aggregate": aggregate(rows),
    }


def dump_memory(run_dir: Path, call: int, only: set[str] | None) -> str:
    out: list[str] = []
    for path in sorted(run_dir.rglob("requests.jsonl")):
        if only and not any(part in only for part in path.parts):
            continue
        for event in read_jsonl(path):
            if not isinstance(event, dict) or event.get("call") != call:
                continue
            out += [
                BAR,
                f"{path}   call={call}",
                f"render style  {event.get('render_style', 'v0')}   retrieval {event.get('retrieval_strategy')}",
                f"nodes offered {(event.get('selector_result') or {}).get('node_ids')}",
                f"nodes shown   {event.get('selected_node_ids')}",
                f"chars         {event.get('graph_chars')}",
                BAR,
                event.get("system_memory") or "(no memory block on this call)",
            ]
    return "\n".join(out) or f"no prepare event with call={call}"


def dump_queries(run_dir: Path, only: set[str] | None) -> str:
    out: list[str] = []
    for trial in find_trials(run_dir):
        if only and trial.name not in only:
            continue
        bcg = collect_bcg(trial)
        traj = collect_trajectory(trial, bcg["graph"], bcg.get("shown_action_queries"))
        out += [BAR, f"task {trial.name}", BAR, "", "  searches in order:"]
        seen: Counter = Counter()
        for i, query in enumerate(traj["queries_in_order"], 1):
            seen[query] += 1
            mark = f"  REPEAT#{seen[query]}" if seen[query] > 1 else ""
            out.append(f"   {i:>3}. {query[:88]}{mark}")
        recorded = bcg["graph"]["recorded_queries"]
        out += ["", f"  queries the graph recorded ({len(recorded)}):"]
        for query, nid in list(recorded.items())[:40]:
            out.append(f"    B{nid:<5} {query[:80]}")
    return "\n".join(out) or "no searches found"


def dump_step(run_dir: Path, step_number: int, only: set[str] | None) -> str:
    """Full model output and formal tool calls for an agent step, not a prepare call."""
    out: list[str] = []
    for trial in find_trials(run_dir):
        if only and trial.name not in only:
            continue
        rows = load_trajectory(trial)
        nodes, acknowledged = load_graph_nodes(trial)
        steps, aligned = merge_steps(graph_steps(acknowledged), trajectory_steps(rows))
        prepares = [
            e for path in sorted(trial.rglob("requests.jsonl"))
            if "bcg_team" not in path.parts
            for e in read_jsonl(path) if isinstance(e, dict) and "call" in e
        ]
        events = map_step_events(steps, prepares)
        if not 1 <= step_number <= len(steps):
            out.append(f"task {trial.name}: step {step_number} not found (1..{len(steps)})")
            continue
        step = steps[step_number - 1]
        event = events.get(step_number)
        out += [BAR, f"task {trial.name} | agent step {step_number} | prepare call "
                f"{event.get('call') if event else 'UNMAPPED'} | graph/trajectory aligned {aligned}/{len(steps)}", BAR,
                "MODEL THINKING (as recorded; may be empty):",
                step.get("thinking") or "(none recorded)",
                "", "MODEL CONTENT (full):", step.get("text") or "(none recorded)",
                "", "FORMAL TOOL CALLS (full arguments):"]
        if not step.get("calls"):
            out.append("(no tool calls)")
        for i, call in enumerate(step.get("calls") or [], 1):
            out.append(f"  {i}. {json.dumps(call, ensure_ascii=False, indent=2)}")
        out += ["", "TOOL RESULTS (when recorded in graph acknowledged turns):"]
        if not step.get("results"):
            out.append("(not recorded or not aligned)")
        else:
            for cid, result in step["results"].items():
                out.append(f"  {cid}: {json.dumps(result, ensure_ascii=False, indent=2)}")
        out += ["", f"To see injected graph: --dump-memory {event.get('call')}"
                if event else "No prepare event mapping available"]
    return "\n".join(out) or "no matching trials"


def _recorded_input_messages(rows: list[Any], step_number: int) -> tuple[Any, str] | None:
    """Find a request payload saved alongside the corresponding model response.

    Different trajectory writers expose different optional request fields. Do
    not treat the model response's ``content`` as an input, or mistake the
    accumulated final conversation for the request at a particular step.
    """
    llm_events = [row for row in rows if isinstance(row, dict) and row.get("t") == "llm"]
    if not 1 <= step_number <= len(llm_events):
        return None
    row = llm_events[step_number - 1]
    for key in ("request_messages", "input_messages", "prompt_messages"):
        if isinstance(row.get(key), list):
            return row[key], f"trajectory llm event: {key}"
    for parent in ("request", "input"):
        value = row.get(parent)
        if isinstance(value, dict) and isinstance(value.get("messages"), list):
            return value["messages"], f"trajectory llm event: {parent}.messages"
    return None


def _recorded_step_results(rows: list[Any], step_number: int) -> list[Any]:
    """Collect result events between this llm response and the next one."""
    current = 0
    collecting = False
    results: list[Any] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("t") == "llm":
            current += 1
            if collecting:
                break
            collecting = current == step_number
            continue
        if collecting and (row.get("t") == "result" or row.get("role") == "tool"):
            results.append(row)
    return results


def dump_io(run_dir: Path, step_number: int, only: set[str] | None) -> str:
    """Inspect one model step, preserving all recorded input and output text.

    The BCG audit records the exact injected memory but not necessarily the
    final provider request after context projection. When that request wasn't
    logged, show the original pre-step graph transcript separately; never
    misrepresent that transcript as the exact messages sent to the LLM.
    """
    out: list[str] = []
    for trial in find_trials(run_dir):
        if only and trial.name not in only:
            continue
        rows = load_trajectory(trial)
        _, acknowledged = load_graph_nodes(trial)
        graph = graph_steps(acknowledged)
        trajectory = trajectory_steps(rows)
        steps, aligned = merge_steps(graph, trajectory)
        if not 1 <= step_number <= len(steps):
            out.append(f"task {trial.name}: step {step_number} not found (1..{len(steps)})")
            continue
        prepares = [
            event for path in sorted(trial.rglob("requests.jsonl"))
            if "bcg_team" not in path.parts
            for event in read_jsonl(path)
            if isinstance(event, dict) and "call" in event
        ]
        events = map_step_events(steps, prepares)
        event = events.get(step_number)
        step = steps[step_number - 1]
        out += [BAR,
                f"task {trial.name} | agent step {step_number} | "
                f"prepare call {event.get('call') if event else 'UNMAPPED'} | "
                f"graph/trajectory aligned {aligned}/{len(steps)}",
                BAR, "", "MODEL INPUT:"]

        captured = _recorded_input_messages(rows, step_number)
        if captured is not None:
            messages, source = captured
            out += [f"Exact request messages recorded in {source}:",
                    json.dumps(messages, ensure_ascii=False, indent=2)]
        else:
            out.append("Exact provider request messages NOT recorded in available files.")
            if step.get("asst_turn") is not None:
                out += ["", "PRE-STEP TRANSCRIPT (original graph-acknowledged turns; "
                        "NOT the projected LLM request):"]
                for index, turn in enumerate(acknowledged[:step["asst_turn"]]):
                    out += [f"  message {index}:", json.dumps(turn, ensure_ascii=False, indent=2)]
            else:
                out.append("No aligned acknowledged history for this step.")

        out += ["", "BCG MEMORY INJECTED (exact audit text, if present):"]
        if event is None:
            out.append("(no reliably mapped BCG prepare event)")
        else:
            out += [f"render_style={event.get('render_style', '?')} "
                    f"evicted_steps={event.get('evicted_steps', '?')}",
                    event.get("system_memory") or "(no injected memory recorded)"]
        out += ["", "MODEL OUTPUT — THINKING (as recorded):",
                step.get("thinking") or "(none recorded)",
                "", "MODEL OUTPUT — CONTENT (full):",
                step.get("text") or "(none recorded)",
                "", "MODEL OUTPUT — TOOL CALLS (full):"]
        if not step.get("calls"):
            out.append("(no tool calls)")
        for index, call in enumerate(step.get("calls") or [], 1):
            out += [f"  {index}:", json.dumps(call, ensure_ascii=False, indent=2)]
        out += ["", "TOOL RESULTS (available recorded content):"]
        if step.get("results"):
            for call_id, result in step["results"].items():
                out += [f"  {call_id}:", json.dumps(result, ensure_ascii=False, indent=2)]
        else:
            recorded_results = _recorded_step_results(rows, step_number)
            if recorded_results:
                out.append("(from trajectory result events)")
                for result in recorded_results:
                    out.append(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                out.append("(none recorded for this step)")
    return "\n".join(out) or "no matching trials"


def dump_repeats(run_dir: Path, only: set[str] | None) -> str:
    out: list[str] = []
    for trial in find_trials(run_dir):
        if only and trial.name not in only:
            continue
        row = collect_trial(trial)
        a = row["attribution"]
        out += [BAR, f"task {trial.name}   repeats {len(a['repeats'])}   {a['repeat_categories']}", BAR]
        for r in a["repeats"]:
            flag = "UNEXPECTED" if r["category"] in UNEXPECTED_CATEGORIES else ""
            out += [
                "",
                f"step {r['step']} <- step {r['earlier_step']}  {r['kind']}  {r['category']}  {flag}",
                f"  now     {r['tool']} \"{r['target']}\"",
                f"  earlier {r['tool']} \"{r['earlier_target']}\""
                + ("  (failed/blocked)" if r["earlier_failed"] else ""),
                f"  graph nodes from earlier step {r['graph_nodes_from_earlier']}"
                f"   shown findings {r.get('shown_findings', '-')}   shown action {r.get('shown_action', '-')}",
            ]
            if "uses_confidence" in r:
                out.append(
                    f"  reasoning: support-talk={r['uses_confidence']} change-of-plan={r['changes_strategy']}"
                    f" cites-earlier={r['cites_earlier']} aware={r['aware_of_repeat']}"
                    f" skeleton={r['skeleton']}  causes={r.get('causes', '-')}"
                )
            out.append(f"  | {r['reasoning_excerpt']}")
    return "\n".join(out) or "no trials"


def main() -> None:
    global HIGH_CONFIDENCE
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--tasks", help="comma-separated task ids, e.g. 23 or 5,23")
    parser.add_argument("--baseline", type=Path, help="compare each run against this one")
    parser.add_argument("--json", type=Path, help="write the structured record here")
    parser.add_argument("--per-task", action="store_true", help="add a one-line-per-task table")
    parser.add_argument("--brief", action="store_true", help="omit the WHAT/WHY prose")
    parser.add_argument("--no-detail", action="store_true", help="omit timelines and samples")
    parser.add_argument("--dump-memory", type=int, metavar="CALL",
                        help="print the injected block for this prepare call")
    parser.add_argument("--dump-queries", action="store_true",
                        help="print every search in order and what the graph recorded")
    parser.add_argument("--dump-step", type=int, metavar="STEP",
                        help="print full model output and formal tool calls for an agent step")
    parser.add_argument("--dump-io", type=int, metavar="STEP",
                        help="show all available model input, BCG memory, output and tool results for an agent step")
    parser.add_argument("--dump-repeats", action="store_true",
                        help="print every repeated call with what the model saw and its reasoning")
    parser.add_argument("--high-confidence", type=float, default=HIGH_CONFIDENCE,
                        help="numeric layouts: confidence at or above this counts as strong "
                        f"(default {HIGH_CONFIDENCE}); split_confidence/v1 use node labels")
    args = parser.parse_args()

    only = {t.strip() for t in args.tasks.split(",")} if args.tasks else None
    HIGH_CONFIDENCE = args.high_confidence

    if args.dump_io is not None:
        for run_dir in args.run_dirs:
            print(dump_io(run_dir, args.dump_io, only))
        return
    if args.dump_step is not None:
        for run_dir in args.run_dirs:
            print(dump_step(run_dir, args.dump_step, only))
        return
    if args.dump_memory is not None:
        for run_dir in args.run_dirs:
            print(dump_memory(run_dir, args.dump_memory, only))
        return
    if args.dump_queries:
        for run_dir in args.run_dirs:
            print(dump_queries(run_dir, only))
        return
    if args.dump_repeats:
        for run_dir in args.run_dirs:
            print(dump_repeats(run_dir, only))
        return

    runs = [load_run(d, only) for d in args.run_dirs]
    baseline = load_run(args.baseline, only) if args.baseline else None

    for run in runs:
        print(render(run, brief=args.brief, detail=not args.no_detail))
        if args.per_task or len(run["tasks"]) > 1:
            print(render_per_task(run))
    if baseline:
        for run in runs:
            print(render_compare(baseline, run))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"runs": runs, "baseline": baseline}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
