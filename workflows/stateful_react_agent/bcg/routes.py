"""Pluggable BCG context architectures sharing one graph, TSG, and token-window foundation.

Five clean routes are supported alongside the existing ``legacy`` compaction view:
  - ``semantic_targeted`` (Route T): BCG/TSG-guided non-contiguous in-place folding of
    settled steps into immutable confidence-free ``v1`` ``<belief_graph>`` blocks, with
    hot/active steps kept verbatim and a live trailing ``role="developer"`` ``<task_state>``.
  - ``watermark`` (Route W): Lazy token-watermark compaction; keeps raw history verbatim
    up to a high watermark, then batch-evicts oldest steps into immutable ``v1`` blocks.
  - ``graph_workspace`` (Route A): True Graph-as-State; periodically consolidates all
    prior steps into a single task/topic-clustered Knowledge Graph workspace (frozen
    between checkpoints for prefix cache reuse), with 1..K recent raw turns after it.
  - ``subgraph_retrieval`` (Route B): Task & entity k-hop subgraph projection during
    exploration, automatically expanding to the full deduplicated evidence graph for
    report synthesis.
  - ``delta_stream`` (Route C): Dual-layer graph; immutable append-only ``v1`` step
    blocks as the prefix, followed by the live evolving global ``<task_state>``.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter, deque
from collections.abc import Collection
from html import escape, unescape
from typing import Any
from urllib.parse import urlsplit

from agent_core.tokens import estimate_message_tokens, estimate_text_tokens

from bcg.construct.unified.task_state import (
    READABLE_VERSIONS,
    _ATTEMPT_FAILURE_RE,
    _PROCESS_META_RE,
    _classify_failed_tool_outcome,
    _clean_display_url,
    _display,
    _text_key,
    _thematic_terms,
    build_task_state,
    is_eligible_finding_node,
    is_meta_graph_chatter,
    render_task_state,
)
from frontier_agent.core.messages import Message

from .client import GraphError
from .messages import Projection, has_explicit_user_provenance, is_human_user_message
from .recent import step_window_selection
from .rendering import (
    _MECHANICAL_SAME_SOURCE_RE,
    _RECOVERY_AUDIT_TOOLS,
    _SC_URL_TAG_RE,
    _VERBATIM_RULE_TOOLS,
    _clean_rule_result_body,
    _compact_v1_action_body,
    _nodes,
    _v1_action,
    _v1_blocked_result,
    classify_node,
    render_v1_block,
)

COMPACTION_ROUTES = (
    "legacy",
    "watermark",
    "semantic_targeted",
    "task_state_only",
    "graph_workspace",
    "subgraph_retrieval",
    "delta_stream",
)
STEP_BLOCK_STYLES = ("v1", "flat")

_URL_RE = re.compile(r"https?://[^\s\])>\"']+")
_FAILED_TOOL_STUB_RE = re.compile(
    r"\[tool call skipped\]|no results found|returned no results|search budget exhausted|"
    r"fetch unavailable|checking your browser before accessing|\bHTTP\s+(?:40[134]|429|5\d\d)\b",
    re.I,
)
_PROCEDURAL_THOUGHT_RE = re.compile(
    r"^(?:(?:"
    r"the\s+(?:assistant|agent)\s+(?:"
    r"sets?\s+a\s+research\s+scope\b|"
    r"needs?\s+to\s+(?:reconcile|clarify|check|verify|search|locate|inspect|review|find|establish|identify|obtain|gather|collect|confirm|harmonize)\b|"
    r"assesses?\s+that\s+the\s+task\s+calls\s+for\b|"
    r"considers?\s+(?:firsthand\s+verification|locating|checking|searching|inspecting)\b|"
    r"is\s+(?:looking\s+into|seeing\s+only)\b|"
    r"may\s+have\s+skipped\b|"
    r"will\s+(?:include|exclude|focus|use|search|check|avoid)\b"
    r")"
    r")|(?:"
    r"sets?\s+a\s+research\s+scope\b|"
    r"needs?\s+to\s+(?:reconcile|clarify|check|verify|search|locate|inspect|review|find)\b|"
    r"assesses?\s+that\s+the\s+task\s+calls\s+for\b|"
    r"considers?\s+(?:firsthand\s+verification|locating|checking|searching|inspecting)\b"
    r"))",
    re.I,
)
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{2,}|[\u4e00-\u9fff]{2,}", re.I)
_STOP = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "not", "but", "about", "into", "their", "they", "which", "when",
    "what", "where", "assistant", "user", "tool", "returned", "search", "web_search",
    "web_fetch", "read_source", "find_in_source", "source", "results", "report",
})


def count_completed_steps(messages: list[Message], project_fn: Any) -> int:
    """Return total completed Agent interactions in ``messages``."""
    return project_fn(messages, 0).evicted_steps


def _tokens_of(messages: list[Message]) -> int:
    total = 3
    for m in messages:
        total += estimate_message_tokens(m)
        reasoning = m.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            total += estimate_text_tokens(reasoning)
    return total


def _clean_text(node: dict[str, Any]) -> str:
    raw = str(node.get("belief") or node.get("decision") or "").strip()
    return escape(" ".join(raw.split()), quote=False)


def _node_tokens(text: str) -> set[str]:
    return {w.lower() for w in _TOKEN_RE.findall(text) if w.lower() not in _STOP}


def _dedup_node_ids(
    ids: list[int],
    nodes: dict[int, dict[str, Any]],
    *,
    overlap_threshold: float = 0.72,
) -> list[int]:
    """Deduplicate fact nodes keeping newer/higher-detail versions in ascending ID order."""
    kept: list[int] = []
    seen_sigs: list[set[str]] = []
    for nid in sorted(set(ids), reverse=True):
        txt = _clean_text(nodes[nid])
        if not txt:
            continue
        sig = _node_tokens(txt)
        if sig and any(
            len(sig & prev) / len(sig) >= overlap_threshold
            and len(sig & prev) / max(1, len(sig | prev)) >= 0.55
            for prev in seen_sigs
        ):
            continue
        if sig:
            seen_sigs.append(sig)
        kept.append(nid)
    return sorted(kept)


def _relations_between(
    snapshot: dict[str, Any],
    node_ids: set[int],
    *,
    allowed_types: set[str] | None = None,
) -> list[dict[str, Any]]:
    types = allowed_types or {"depends_on", "supplements", "contradicts"}
    out = []
    for edge in snapshot.get("relations", ()):
        if (
            isinstance(edge, dict)
            and type(edge.get("id")) is int
            and edge.get("type") in types
            and edge.get("from_id") in node_ids
            and edge.get("to_id") in node_ids
        ):
            out.append(edge)
    out.sort(key=lambda e: e["id"])
    return out


def _external_target_labels(
    step_num: int,
    nodes: dict[int, dict[str, Any]],
    node_steps: dict[int, int] | None,
) -> dict[int, str]:
    """Build immutable cross-step target location tags (`Step K` / `user request`)."""
    labels: dict[int, str] = {}
    for nid, node in nodes.items():
        if node.get("role") == "user":
            labels[nid] = "user request"
        elif node_steps is not None:
            owner_step = node_steps.get(nid)
            if type(owner_step) is int and owner_step > 0 and owner_step != step_num:
                labels[nid] = f"Step {owner_step}"
    return labels


def _is_substantive_fact(node: dict[str, Any]) -> bool:
    """True for factual evidence/conclusions/tasks worth carrying in compact flat graph blocks."""
    if _v1_action(node) or _v1_blocked_result(node):
        return False
    if node.get("extraction_method") == "rule_tool_call":
        return False
    role = node.get("task_role")
    if role in {"conclusion", "decision"}:
        return True
    if role == "evidence":
        return is_eligible_finding_node(node)
    return role in {"task", "progress"}


def _render_immutable_step_delta_flat(
    step_num: int,
    step_node_ids: list[int],
    nodes: dict[int, dict[str, Any]],
    relations: list[dict[str, Any]],
) -> tuple[str, list[int], list[int]]:
    """Render one compact flat v2 factual-delta block for a compacted step (KV-cache safe)."""
    facts = [nid for nid in sorted({nid for nid in step_node_ids if nid in nodes}) if _is_substantive_fact(nodes[nid])]
    if not facts:
        actions = [
            nodes[nid]
            for nid in sorted({nid for nid in step_node_ids if nid in nodes})
            if nodes[nid].get("extraction_method") == "rule_tool_call"
        ]
        if not actions:
            return "", [], []
        tool_counts = Counter(str(a.get("tool_name") or "tool") for a in actions)
        summary = ", ".join(f"{k}×{v}" for k, v in sorted(tool_counts.items()))
        return f"<belief_graph>\nStep {step_num}: ({summary}; no new verified facts)\n</belief_graph>", [], []

    fact_set = set(facts)
    by_from: dict[int, list[dict[str, Any]]] = {}
    used_rids: list[int] = []
    for e in relations:
        if e["from_id"] in fact_set and e["type"] in {"contradicts", "depends_on", "supplements"}:
            if e["to_id"] not in nodes or nodes[e["to_id"]].get("extraction_method") == "rule_tool_call":
                continue
            by_from.setdefault(e["from_id"], []).append(e)
            used_rids.append(e["id"])

    lines = ["<belief_graph>", f"Step {step_num}"]
    for nid in facts:
        n = nodes[nid]
        tag = str(n.get("task_role") or "fact")
        txt = _clean_text(n)
        sc = n.get("source_cache")
        if isinstance(sc, dict):
            sid = str(sc.get("source_id") or "").strip()
            if sid and f"[{sid}" not in txt and f"({sid}" not in txt:
                url = str(sc.get("url") or "").strip()
                sid_tag = f"{sid} {url}".strip()
                txt = f"{txt} [{escape(sid_tag, quote=False)}]"
        rel_notes = []
        for e in by_from.get(nid, ())[:2]:
            reason = str(e.get("reason") or "").strip()
            suffix = f": {escape(reason[:90], quote=False)}" if reason else ""
            rel_notes.append(f"{e['type']} [B{e['to_id']}]{suffix}")
        rel_str = f" ({'; '.join(rel_notes)})" if rel_notes else ""
        lines.append(f"- [B{nid}] ({tag}) {txt}{rel_str}")
    lines.append("</belief_graph>")
    return "\n".join(lines), facts, sorted(set(used_rids))


def _node_source_id(node: dict[str, Any]) -> str:
    sc = node.get("source_cache")
    if isinstance(sc, dict):
        return str(sc.get("source_id") or "").strip()
    return ""


def _render_immutable_step_delta(
    step_num: int,
    step_node_ids: list[int],
    nodes: dict[int, dict[str, Any]],
    relations: list[dict[str, Any]],
    *,
    node_steps: dict[int, int] | None = None,
    step_block_style: str = "v1",
    prior_finding_sigs: list[set[str]] | None = None,
    prior_finding_records: list[tuple[set[str], frozenset[str]]] | None = None,
    prior_source_ids: set[str] | None = None,
) -> tuple[str, list[int], list[int]]:
    """Render one immutable block for a compacted step (``v1`` Markdown B1 or ``flat`` v2)."""
    if step_block_style == "flat":
        return _render_immutable_step_delta_flat(step_num, step_node_ids, nodes, relations)

    contradiction_nids: set[int] = set()
    for edge in relations:
        if edge.get("type") == "contradicts":
            contradiction_nids.add(edge["from_id"])
            contradiction_nids.add(edge["to_id"])

    sorted_nids: list[int] = []
    for nid in sorted({nid for nid in step_node_ids if nid in nodes}):
        n = nodes[nid]
        # Drop purely procedural Thought chatter (plan/progress/meta-process diary) and failed/empty tool stubs.
        if n.get("role") == "assistant" and not _v1_action(n):
            if n.get("task_role") in {"plan", "progress"}:
                continue
            raw_a = str(n.get("belief") or n.get("decision") or "").strip()
            if (
                _PROCESS_META_RE.search(raw_a)
                or is_meta_graph_chatter(raw_a)
                or _PROCEDURAL_THOUGHT_RE.search(raw_a)
            ):
                continue
        if n.get("role") == "tool":
            if _v1_blocked_result(n):
                continue
            raw_b = str(n.get("belief") or n.get("decision") or "")
            if _FAILED_TOOL_STUB_RE.search(raw_b):
                continue
            # Cache-safe number-preserving cross-step duplicate pruning: only skip a repeated
            # finding when it matches an already-frozen earlier finding, introduces zero new
            # numbers, carries no new cached source, and is not involved in any contradiction.
            if (prior_finding_records is not None or prior_finding_sigs is not None) and nid not in contradiction_nids:
                sid = _node_source_id(n)
                is_new_source = bool(sid) and (prior_source_ids is None or sid not in prior_source_ids)
                if not is_new_source:
                    sig = _node_tokens(_clean_text(n))
                    nums = _span_numeric_tokens(raw_b)
                    if prior_finding_records is not None:
                        if len(sig) >= 5 and any(
                            nums <= prev_nums
                            and len(sig & prev_sig) / len(sig) >= 0.80
                            and len(sig & prev_sig) / max(1, len(sig | prev_sig)) >= 0.70
                            for prev_sig, prev_nums in prior_finding_records
                        ):
                            continue
                    elif prior_finding_sigs is not None:
                        if len(sig) >= 5 and any(
                            len(sig & prev) / len(sig) >= 0.80
                            and len(sig & prev) / max(1, len(sig | prev)) >= 0.70
                            for prev in prior_finding_sigs
                        ):
                            continue
        sorted_nids.append(nid)
    if not sorted_nids:
        return "", [], []

    target_labels = _external_target_labels(step_num, nodes, node_steps)
    block_text, kept_rids = render_v1_block(
        nodes,
        sorted_nids,
        relations,
        allow_external_edges=True,
        absolute_step=step_num,
        include_confidence=False,
        compact_actions=True,
        drop_mechanical_edges=True,
        max_edge_note_chars=90,
        note_edge_types=("contradicts", "depends_on"),
        append_missing_source_cache=True,
        compact_source_tags=True,
        clean_rule_results=True,
        markdown_layout=True,
        omit_empty_actions=True,
        edge_target_labels=target_labels,
        append_search_source_urls=True,
    )
    if not block_text:
        return "", [], []
    rendered_nids = [nid for nid in sorted_nids if f"[B{nid}]" in block_text]
    return block_text, rendered_nids, sorted(set(kept_rids))


def _ensure_task_state_text(
    snapshot: dict[str, Any],
    budget: int | None,
    *,
    already_visible_node_ids: Collection[int] = (),
    current_step: int | None = None,
    node_steps: dict[int, int] | None = None,
    compacted_step_ids: Collection[int] | None = None,
) -> tuple[str, list[int], list[int], list[str]]:
    state = snapshot.get("task_state")
    if not isinstance(state, dict) or state.get("version") not in READABLE_VERSIONS:
        snapshot = {**snapshot, "task_state": build_task_state(snapshot)}
    return render_task_state(
        snapshot,
        budget,
        already_visible_node_ids=already_visible_node_ids,
        current_step=current_step,
        node_steps=node_steps,
        compacted_step_ids=compacted_step_ids,
    )


def _assemble_with_prefix_and_tail(
    messages: list[Message],
    plan: Projection,
    replacements: dict[int, Message],
    state_message: Message | None,
    *,
    place_state_after_graph: bool = True,
) -> list[Message]:
    explicit_prov = has_explicit_user_provenance(messages)
    retained = set(plan.retained_indices)
    first_user = next(
        (i for i in plan.retained_indices if is_human_user_message(messages[i], explicit_provenance=explicit_prov)),
        None,
    )
    if first_user is None:
        raise GraphError("compaction_missing_original_user")
    state_after = max(first_user, max(replacements, default=first_user)) if place_state_after_graph else first_user
    result: list[Message] = []
    for index, message in enumerate(messages):
        if index in retained:
            result.append(message)
        elif index in replacements:
            result.append(replacements[index])
        if index == state_after and state_message is not None:
            result.append(state_message)
    return result


def _project_compacted_step_blocks(
    step_nums: list[int],
    plan: Projection,
    grouped: dict[int, list[int]],
    nodes: dict[int, dict[str, Any]],
    all_rels: list[dict[str, Any]],
    *,
    frozen_blocks: dict[int, dict[str, Any]],
    node_steps: dict[int, int],
    omit_through: int,
    step_block_style: str = "v1",
) -> tuple[list[dict[str, Any]], dict[int, Message], list[int], list[int]]:
    """Render and cache immutable step blocks for a sequence of compacted steps."""
    compacted: list[dict[str, Any]] = []
    replacements: dict[int, Message] = {}
    visible_nodes: list[int] = []
    visible_rels: list[int] = []

    prior_finding_records: list[tuple[set[str], frozenset[str]]] = []
    prior_source_ids: set[str] = set()

    def _record_prior(nids: Collection[int]) -> None:
        for nid in nids:
            n = nodes.get(nid)
            if not n or n.get("role") != "tool":
                continue
            sig = _node_tokens(_clean_text(n))
            if len(sig) >= 5:
                nums = _span_numeric_tokens(str(n.get("belief") or n.get("decision") or ""))
                prior_finding_records.append((sig, nums))
            sid = _node_source_id(n)
            if sid:
                prior_source_ids.add(sid)

    for prev_step in sorted(k for k in frozen_blocks if type(k) is int):
        if prev_step <= omit_through:
            continue
        _record_prior(frozen_blocks[prev_step].get("node_ids") or ())

    for idx, step_num in enumerate(step_nums):
        if step_num <= omit_through:
            continue
        cached = frozen_blocks.get(step_num)
        if cached is None:
            step_nids = grouped.get(step_num, [])
            step_nids_set = set(step_nids)
            step_rels = [e for e in all_rels if e["from_id"] in step_nids_set or e["to_id"] in step_nids_set]
            block_text, kept_nids, kept_rids = _render_immutable_step_delta(
                step_num,
                step_nids,
                nodes,
                step_rels,
                node_steps=node_steps,
                step_block_style=step_block_style,
                prior_finding_records=prior_finding_records,
                prior_source_ids=prior_source_ids,
            )
            cached = {"content": block_text, "node_ids": kept_nids, "relation_ids": kept_rids}
            frozen_blocks[step_num] = cached
            _record_prior(kept_nids)
        if not cached["content"]:
            continue
        pos = plan.evicted_step_message_indices[idx]
        replacements[pos] = {"role": "user", "content": cached["content"]}
        compacted.append({
            "agent_step": step_num,
            "original_message_index": pos,
            "graph_turn_ids": [i + 1 for i in plan.evicted_step_turn_indices[idx]],
            "role": "user",
            "content": cached["content"],
            "node_ids": cached["node_ids"],
            "relation_ids": cached["relation_ids"],
        })
        visible_nodes.extend(cached["node_ids"])
        visible_rels.extend(cached["relation_ids"])
    return compacted, replacements, visible_nodes, visible_rels


# =====================================================================
# Route C: Dual-Layer Graph (Immutable Fact Delta Stream + Live TSG)
# =====================================================================

def project_delta_stream(
    messages: list[Message],
    plan: Projection,
    snapshot: dict[str, Any],
    *,
    frozen_blocks: dict[int, dict[str, Any]],
    cached_task_msg: dict[str, Any] | None = None,
    task_state_budget: int | None,
    omit_through: int = 0,
    step_block_style: str = "v1",
) -> tuple[list[Message], dict[str, Any]]:
    """Route C: append-only immutable step fact deltas + periodic <task_state> checkpoints."""
    if plan.evicted_steps == 0:
        return list(plan.retained), {
            "context_mode": "bcg_compaction",
            "compaction_route": "delta_stream",
            "retained_indices": plan.retained_indices,
            "evicted_steps": 0,
            "selected_node_ids": [],
            "selected_relation_ids": [],
            "graph_chars": 0,
            "compacted_messages": [],
            "task_state_message": None,
            "task_state": {"available": True, "injected": False, "scope": "full_graph", "chars": 0},
        }
    nodes = _nodes(snapshot)
    owners = step_window_selection(snapshot, plan, "all")[1] if plan.evicted_steps else {}
    grouped: dict[int, list[int]] = {}
    for nid, step_idx in owners.items():
        if nid in nodes:
            grouped.setdefault(step_idx + 1, []).append(nid)

    all_rels = [
        e for e in snapshot.get("relations", ())
        if isinstance(e, dict) and type(e.get("id")) is int
        and e.get("from_id") in nodes and e.get("to_id") in nodes
    ]

    node_steps = _node_step_owners_from_plan(snapshot, plan)
    for nid, step_idx in owners.items():
        node_steps.setdefault(nid, step_idx + 1)

    compacted, replacements, visible_nodes, visible_rels = _project_compacted_step_blocks(
        list(range(1, plan.evicted_steps + 1)),
        plan,
        grouped,
        nodes,
        all_rels,
        frozen_blocks=frozen_blocks,
        node_steps=node_steps,
        omit_through=omit_through,
        step_block_style=step_block_style,
    )

    cache_key = (plan.evicted_steps, omit_through)
    if (
        cached_task_msg is not None
        and cached_task_msg.get("cache_key") == cache_key
        and cached_task_msg.get("message") is not None
    ):
        task_msg = cached_task_msg["message"]
        task_text = task_msg["content"]
        task_nodes = cached_task_msg.get("nodes", [])
        task_edges = cached_task_msg.get("edges", [])
        task_ids = cached_task_msg.get("task_ids", [])
    else:
        task_text, task_nodes, task_edges, task_ids = _ensure_task_state_text(
            snapshot,
            task_state_budget,
            already_visible_node_ids=visible_nodes,
            node_steps=node_steps,
            compacted_step_ids=set(range(1, plan.evicted_steps + 1)),
        )
        task_msg = (
            {"role": "user", "content": "<task_state>\n" + task_text + "\n</task_state>"} if task_text else None
        )
        if cached_task_msg is not None:
            cached_task_msg.update(
                cache_key=cache_key,
                evicted_steps=plan.evicted_steps,
                message=task_msg,
                nodes=task_nodes,
                edges=task_edges,
                task_ids=task_ids,
            )
    result = _assemble_with_prefix_and_tail(messages, plan, replacements, task_msg)
    return result, {
        "context_mode": "bcg_compaction",
        "compaction_route": "delta_stream",
        "retained_indices": plan.retained_indices,
        "evicted_steps": plan.evicted_steps,
        "selected_node_ids": sorted(set(visible_nodes)),
        "selected_relation_ids": sorted(set(visible_rels)),
        "graph_chars": sum(len(b["content"]) for b in compacted),
        "compacted_messages": compacted,
        "task_state_message": task_msg,
        "task_state": {
            "available": True,
            "injected": task_msg is not None,
            "scope": "full_graph",
            "placement": "after_graph_before_raw",
            "task_ids": task_ids,
            "source_node_ids": task_nodes,
            "relation_ids": task_edges,
            "chars": len(task_text),
        },
    }


# =====================================================================
# Route W: Watermark Lazy Compaction (raw until high watermark -> batch archive)
# =====================================================================

def compute_watermark_evict_steps(
    messages: list[Message],
    project_fn: Any,
    *,
    current_archived: int,
    frozen_blocks: dict[int, dict[str, Any]],
    input_limit: int,
    high_ratio: float = 0.92,
    low_ratio: float = 0.72,
) -> int:
    """Decide how many oldest completed steps should be archived under Route W."""
    total_steps = count_completed_steps(messages, project_fn)
    archived = min(current_archived, max(0, total_steps - 1))
    if input_limit <= 0 or total_steps <= 1:
        return archived

    def _estimate_with(evict_count: int) -> int:
        raw_keep = max(1, total_steps - evict_count)
        plan = project_fn(messages, raw_keep)
        retained_tokens = _tokens_of(plan.retained)
        archived_tokens = 0
        for s in range(1, plan.evicted_steps + 1):
            blk = frozen_blocks.get(s)
            archived_tokens += (len(blk["content"]) // 4 + 12) if blk else 180
        return retained_tokens + archived_tokens + 1600  # buffer for <task_state> & system guide

    est = _estimate_with(archived)
    if est <= int(input_limit * high_ratio):
        return archived
    target = int(input_limit * low_ratio)
    new_archived = archived
    while new_archived < total_steps - 1 and _estimate_with(new_archived) > target:
        new_archived += 1
    return new_archived


def project_watermark(
    messages: list[Message],
    plan: Projection,
    snapshot: dict[str, Any],
    *,
    frozen_blocks: dict[int, dict[str, Any]],
    cached_task_msg: dict[str, Any],
    task_state_budget: int | None,
    omit_through: int = 0,
    step_block_style: str = "v1",
) -> tuple[list[Message], dict[str, Any]]:
    """Route W: keep raw turns until high watermark, then batch-archive immutable fact blocks.

    To preserve prefix KV cache between batch evictions, <task_state> is refreshed
    only when newly archived steps enter the prefix (evicted_steps changes).
    """
    if plan.evicted_steps == 0:
        return list(plan.retained), {
            "context_mode": "bcg_compaction",
            "compaction_route": "watermark",
            "retained_indices": plan.retained_indices,
            "evicted_steps": 0,
            "selected_node_ids": [],
            "selected_relation_ids": [],
            "graph_chars": 0,
            "compacted_messages": [],
            "task_state_message": None,
            "task_state": {"available": True, "injected": False, "scope": "full_graph", "chars": 0},
        }

    # Reuse the immutable delta renderer for archived blocks, freezing <task_state>
    # keyed by (evicted_steps, omit_through) so prefix KV cache holds between evictions
    # while findings from omitted blocks resurface automatically when floor advances.
    result, details = project_delta_stream(
        messages,
        plan,
        snapshot,
        frozen_blocks=frozen_blocks,
        cached_task_msg=cached_task_msg,
        task_state_budget=task_state_budget,
        omit_through=omit_through,
        step_block_style=step_block_style,
    )
    details["compaction_route"] = "watermark"
    return result, details


# =====================================================================
# Route T: BCG/TSG-Guided Autonomous Batched In-Place Targeted Compaction
# =====================================================================

def _numeric_runs(step_ids: Collection[int]) -> list[tuple[int, int]]:
    ordered = sorted({s for s in step_ids if type(s) is int and s > 0})
    if not ordered:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = ordered[0]
    for s in ordered[1:]:
        if s == prev + 1:
            prev = s
        else:
            runs.append((start, prev))
            start = prev = s
    runs.append((start, prev))
    return runs


def _estimate_compacted_span_tokens(
    comp_set: Collection[int],
    frozen_blocks: dict[Any, dict[str, Any]],
    *,
    use_precise_estimator: bool = True,
) -> int:
    """Estimate archived token cost across contiguous merged span blocks (with per-step fallback)."""
    total = 0
    for a, b in _numeric_runs(comp_set):
        span_blk = frozen_blocks.get(("span", a, b))
        if isinstance(span_blk, dict):
            content = str(span_blk.get("content") or "")
            if content:
                total += (
                    estimate_text_tokens(content) + 12
                    if use_precise_estimator
                    else (len(content) // 4 + 12)
                )
            continue
        run_toks = 0
        has_any = False
        for s in range(a, b + 1):
            legacy_blk = frozen_blocks.get(s)
            if isinstance(legacy_blk, dict):
                c = str(legacy_blk.get("content") or "")
                if c:
                    has_any = True
                    run_toks += (
                        estimate_text_tokens(c) + 12
                        if use_precise_estimator
                        else (len(c) // 4 + 12)
                    )
                continue
            est_entry = frozen_blocks.get(("step_est", s))
            if isinstance(est_entry, dict):
                has_any = True
                run_toks += int(
                    est_entry.get("tokens" if use_precise_estimator else "approx_tokens", 200)
                )
            else:
                has_any = True
                run_toks += 240 if use_precise_estimator else 220
        if has_any:
            total += run_toks + 12
    return total


def resolve_semantic_targeted_steps(
    messages: list[Message],
    snapshot: dict[str, Any],
    *,
    current_compacted: Collection[int],
    frozen_blocks: dict[Any, dict[str, Any]],
    input_limit: int,
    total_steps: int,
    overhead_tokens: int = 2400,
    force_fold_excess_tokens: int = 0,
) -> tuple[set[int], dict[str, Any]]:
    """Combine TSG Organizer's autonomous ``memory_action`` with a physical hard-limit safety valve.

    Never evicts the latest completed step (``total_steps``). Once compacted, a step stays
    compacted (monotonic set) so between semantic batches the message sequence stays frozen.
    """
    from .messages import partition_targeted

    compacted = {s for s in current_compacted if type(s) is int and 1 <= s < total_steps}
    ts = snapshot.get("task_state") if isinstance(snapshot, dict) else None
    org = ts.get("organized") if isinstance(ts, dict) else None
    ma = org.get("memory_action") if isinstance(org, dict) else None

    tsg_decision = "hold"
    tsg_reason = ""
    tsg_added: list[int] = []
    if isinstance(ma, dict):
        tsg_decision = str(ma.get("decision") or "hold")
        tsg_reason = str(ma.get("reason") or "")
        for s in ma.get("compacted_step_ids") or ():
            if type(s) is int and 1 <= s < total_steps and s not in compacted:
                compacted.add(s)
                tsg_added.append(s)

    has_state_overhead = bool(compacted or isinstance(org, dict))
    eff_overhead = max(1600, int(overhead_tokens)) if has_state_overhead else 0

    def _estimate(comp_set: set[int]) -> int:
        plan = partition_targeted(messages, comp_set)
        retained_toks = _tokens_of(plan.retained)
        archived_toks = _estimate_compacted_span_tokens(
            comp_set, frozen_blocks, use_precise_estimator=True,
        )
        extra = max(1600, int(overhead_tokens)) if (comp_set or has_state_overhead) else eff_overhead
        return retained_toks + archived_toks + extra

    safety_valve_added: list[int] = []
    est_tokens = _estimate(compacted) if (input_limit > 0 or force_fold_excess_tokens > 0) and total_steps >= 2 else 0
    need_safety = (
        total_steps >= 2
        and (
            (input_limit > 0 and est_tokens > int(input_limit * 0.97))
            or force_fold_excess_tokens > 0
        )
    )
    if need_safety:
        if force_fold_excess_tokens > 0:
            hard_fit_target = max(0, est_tokens - int(force_fold_excess_tokens))
            if input_limit > 0:
                hard_fit_target = min(hard_fit_target, int(input_limit * 0.88))
            low_loss_target = (
                min(hard_fit_target, int(input_limit * 0.84))
                if input_limit > 0
                else hard_fit_target
            )
            dense_or_conflict_target = hard_fit_target
        else:
            hard_fit_target = int(input_limit * 0.86)
            low_loss_target = int(input_limit * 0.82)
            dense_or_conflict_target = int(input_limit * 0.86)
        raw_profiles = org.get("step_profiles") if isinstance(org, dict) else None
        p_by_step = {
            p["step"]: p
            for p in (raw_profiles if isinstance(raw_profiles, list) else ())
            if isinstance(p, dict) and type(p.get("step")) is int
        }
        protected_tail_floor = max(1, total_steps - 2)
        candidates = [s for s in range(1, total_steps) if s not in compacted]
        candidates.sort(
            key=lambda s: (
                s >= protected_tail_floor,
                not bool(p_by_step.get(s, {}).get("is_dead_end", False)),
                bool(p_by_step.get(s, {}).get("has_unresolved_contradiction", False)),
                bool(p_by_step.get(s, {}).get("is_data_dense", False)),
                int(p_by_step.get(s, {}).get("last_reused_step", s)),
                s,
            )
        )
        for s in candidates:
            s_prof = p_by_step.get(s) or {}
            is_high_detail = bool(s_prof.get("is_data_dense", False)) or bool(
                s_prof.get("has_unresolved_contradiction", False)
            )
            step_target = (
                hard_fit_target
                if s >= protected_tail_floor
                else (dense_or_conflict_target if is_high_detail else low_loss_target)
            )
            if (s >= protected_tail_floor or is_high_detail) and est_tokens <= step_target:
                break
            if s >= protected_tail_floor and force_fold_excess_tokens <= 0:
                # Only invade the active 3-step working tail during proactive pre-window checks if raw
                # retained messages alone exceed hard_fit_target; when force_fold_excess_tokens > 0
                # (WindowRequest hit floor > 0), always fold older raw steps before dropping <belief_graph>.
                retained_only_est = _tokens_of(partition_targeted(messages, compacted).retained) + eff_overhead
                if retained_only_est <= hard_fit_target:
                    break
            compacted.add(s)
            safety_valve_added.append(s)
            est_tokens = _estimate(compacted)
            if est_tokens <= step_target:
                break

    return compacted, {
        "tsg_decision": tsg_decision,
        "tsg_reason": tsg_reason,
        "tsg_added_steps": sorted(tsg_added),
        "safety_valve_added_steps": sorted(safety_valve_added),
        "est_tokens_after_resolve": est_tokens,
    }


def _node_step_owners_from_plan(
    snapshot: dict[str, Any],
    plan: Projection,
    *,
    turn_offset: int = 1,
) -> dict[int, int]:
    """Map every active node ID to its latest owning 1-based Agent step number."""
    all_turns = plan.all_step_turn_indices or plan.evicted_step_turn_indices
    turn_to_step: dict[int, int] = {}
    for idx, turn_list in enumerate(all_turns):
        snum = (
            idx + 1
            if plan.all_step_turn_indices
            else (plan.evicted_step_nums[idx] if idx < len(plan.evicted_step_nums) else idx + 1)
        )
        for t in turn_list:
            turn_to_step[t + turn_offset] = snum
    nodes = _nodes(snapshot)
    provenance = dict(nodes)
    for merge in snapshot.get("merges", ()):
        if isinstance(merge, dict):
            for member in merge.get("absorbed_snapshots", ()):
                if isinstance(member, dict) and type(member.get("id")) is int:
                    provenance[member["id"]] = member
    owners: dict[int, int] = {}
    for nid, node in nodes.items():
        for member in (nid, *(node.get("merged_from") or ())):
            src = (provenance.get(member) or {}).get("source") or {}
            turn = src.get("turn_id")
            if type(turn) is int and turn in turn_to_step:
                owners[nid] = max(owners.get(nid, 0), turn_to_step[turn])
    return owners


_SPAN_SC_STRIP_RE = re.compile(r"\[S\d{1,3}(?:\s+https?://[^\]]+)?\]")
_SPAN_BREF_STRIP_RE = re.compile(r"\[B\d+\]")
_SPAN_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z_])\d+(?:,\d{3})*(?:\.\d+)?%?")
_BARE_SID_TAG_RE = re.compile(r"\[(S\d{1,3})\](?!\s*\()")
_ZERO_RESULTS_RE = re.compile(r"no results found|returned (?:no|0) result", re.I)
_NON_TOPIC_ENTITY_RE = re.compile(
    r"^(?:web_search|web_fetch|read_source|find_in_source|run_python_code|bash|"
    r"bcg_recover|recover_result|grep_search|glob_search|download_file|tool|python|"
    r"[SBTR]\d{1,4})$",
    re.I,
)
_QUOTED_BREF_META_RE = re.compile(r"[\"'“”‘’\[(\s]B\d{1,4}[\"'“”‘’\])\s]", re.I)


def _span_numeric_tokens(raw_text: str) -> frozenset[str]:
    """Extract normalized quantitative tokens (excluding source IDs and URLs) for number-safe dedup."""
    cleaned = _SPAN_SC_STRIP_RE.sub(" ", raw_text or "")
    cleaned = _SPAN_BREF_STRIP_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    return frozenset(m.group(0).replace(",", "") for m in _SPAN_NUM_TOKEN_RE.finditer(cleaned))


def _is_semantic_graph_edge(edge: dict[str, Any], nodes: dict[int, dict[str, Any]]) -> bool:
    """True for non-mechanical semantic edges (depends_on, supplements, contradicts)."""
    if edge.get("type") not in {"depends_on", "supplements", "contradicts"}:
        return False
    a, b = edge.get("from_id"), edge.get("to_id")
    if a == b or a not in nodes or b not in nodes:
        return False
    if _v1_action(nodes[a]) or _v1_action(nodes[b]):
        return False
    note = str(edge.get("note") or edge.get("reason") or "").strip()
    return not bool(_MECHANICAL_SAME_SOURCE_RE.match(note))


def _clip_edge_note(raw_note: Any, limit: int = 110) -> str:
    txt = " ".join(str(raw_note or "").split()).strip()
    if not txt:
        return ""
    if len(txt) <= limit:
        return escape(txt, quote=False)
    return escape(txt[: max(20, limit - 3)].rstrip() + "...", quote=False)


def _split_contiguous_compacted_spans(
    step_nums: list[int],
    plan: Projection,
    *,
    omit_through: int = 0,
) -> list[tuple[list[int], list[int], list[list[int]]]]:
    """Group compacted steps (> omit_through) into maximal in-place contiguous spans.

    Two compacted steps merge ONLY when their 1-based step numbers are consecutive
    (``s_curr == s_prev + 1``) AND no retained raw message (e.g., an uncompacted step
    or pinned multi-turn human follow-up) sits between their transcript positions.
    """
    retained_sorted = sorted(plan.retained_indices)
    entries: list[tuple[int, int, list[int]]] = []
    for idx, snum in enumerate(step_nums):
        if snum <= omit_through:
            continue
        pos = plan.evicted_step_message_indices[idx]
        turns = (
            list(plan.evicted_step_turn_indices[idx])
            if idx < len(plan.evicted_step_turn_indices)
            else []
        )
        entries.append((snum, pos, turns))
    if not entries:
        return []

    def _has_retained_between(pos_a: int, pos_b: int) -> bool:
        lo, hi = (pos_a, pos_b) if pos_a <= pos_b else (pos_b, pos_a)
        ins = bisect.bisect_right(retained_sorted, lo)
        return ins < len(retained_sorted) and retained_sorted[ins] < hi

    spans: list[tuple[list[int], list[int], list[list[int]]]] = []
    cur_steps = [entries[0][0]]
    cur_positions = [entries[0][1]]
    cur_turns = [entries[0][2]]
    for snum, pos, turns in entries[1:]:
        if snum == cur_steps[-1] + 1 and not _has_retained_between(cur_positions[-1], pos):
            cur_steps.append(snum)
            cur_positions.append(pos)
            cur_turns.append(turns)
        else:
            spans.append((cur_steps, cur_positions, cur_turns))
            cur_steps = [snum]
            cur_positions = [pos]
            cur_turns = [turns]
    spans.append((cur_steps, cur_positions, cur_turns))
    return spans


def _format_span_node_body(
    node: dict[str, Any],
    *,
    seen_sids: set[str],
    seen_urls: set[str],
    strip_self_report: bool = False,
) -> str:
    """Format one finding/synthesis/calculation body with span-wide first-use [Sx url] dedup."""
    raw_content = str(node.get("belief") or node.get("decision") or "").strip()
    if node.get("role") == "tool":
        raw_body = _clean_rule_result_body(node, raw_content)
    elif strip_self_report:
        raw_body = unescape(_display(node)).strip() or " ".join(raw_content.split()).strip()
    else:
        raw_body = " ".join(raw_content.split()).strip()

    sc = node.get("source_cache") if isinstance(node.get("source_cache"), dict) else None
    sc_sid = str(sc.get("source_id") or "").strip() if sc else ""
    sc_url = _clean_display_url(str(sc.get("url") or "").strip()) if sc else ""

    def _replace_sc_url(match: re.Match[str]) -> str:
        sid_m = match.group(1).strip()
        url_m = _clean_display_url(match.group(2).strip())
        already = sid_m in seen_sids or (bool(url_m) and url_m in seen_urls)
        seen_sids.add(sid_m)
        if url_m:
            seen_urls.add(url_m)
        if already or not url_m:
            return f"[{sid_m}]"
        return f"[{sid_m} {url_m}]"

    raw_body = _SC_URL_TAG_RE.sub(_replace_sc_url, raw_body)

    # Upgrade a bare [Sx] on its first appearance in the span if source_cache carries its URL.
    if sc_sid and sc_url and sc_sid not in seen_sids and sc_url not in seen_urls:
        def _upgrade_bare_sid(match: re.Match[str]) -> str:
            if match.group(1) == sc_sid and sc_sid not in seen_sids:
                seen_sids.add(sc_sid)
                seen_urls.add(sc_url)
                return f"[{sc_sid} {sc_url}]"
            return match.group(0)

        upgraded = _BARE_SID_TAG_RE.sub(_upgrade_bare_sid, raw_body, count=1)
        raw_body = upgraded

    # Record any remaining bare [Sx] already present in text.
    for m_bare in _BARE_SID_TAG_RE.finditer(raw_body):
        seen_sids.add(m_bare.group(1))

    escaped_body = escape(raw_body, quote=False)
    if not sc_sid or f"[{sc_sid}" in escaped_body or f"({sc_sid}" in escaped_body:
        return escaped_body

    already_seen = sc_sid in seen_sids or (bool(sc_url) and sc_url in seen_urls)
    seen_sids.add(sc_sid)
    if sc_url:
        seen_urls.add(sc_url)
    tag = sc_sid if (already_seen or not sc_url) else f"{sc_sid} {sc_url}"
    opening, sep, remainder = escaped_body.partition("\n")
    return f"{opening} [{escape(tag, quote=False)}]" + (sep + remainder if sep else "")


def _cluster_span_substantive_nodes(
    substantive_ids: list[int],
    nodes: dict[int, dict[str, Any]],
    semantic_rels: list[dict[str, Any]],
    snapshot: dict[str, Any],
) -> list[tuple[str, list[int], set[int]]]:
    """Deterministically partition ``substantive_ids`` into thematic belief subgraphs (0 LLM calls).

    Returns ``[(theme_title, sorted_node_ids, explicit_seed_ids), ...]``. An empty
    ``theme_title`` signals a single unclustered ``Findings`` section for small spans.
    """
    if not substantive_ids:
        return []
    sub_set = set(substantive_ids)

    sem_adj: dict[int, set[int]] = {}
    edge_types_between: dict[tuple[int, int], set[str]] = {}
    for e in semantic_rels:
        a, b = e["from_id"], e["to_id"]
        sem_adj.setdefault(a, set()).add(b)
        sem_adj.setdefault(b, set()).add(a)
        edge_types_between.setdefault((a, b), set()).add(str(e["type"]))
        edge_types_between.setdefault((b, a), set()).add(str(e["type"]))

    state = snapshot.get("task_state") if isinstance(snapshot.get("task_state"), dict) else {}
    organized = state.get("organized") if isinstance(state.get("organized"), dict) else {}
    raw_delivs = [
        d for d in (organized.get("deliverables") or ())
        if isinstance(d, dict) and str(d.get("item") or "").strip()
    ]

    nterms_cache: dict[int, set[str]] = {}
    nents_cache: dict[int, set[str]] = {}

    def _nterms(nid: int) -> set[str]:
        val = nterms_cache.get(nid)
        if val is None:
            val = _thematic_terms(_display(nodes[nid]))
            nterms_cache[nid] = val
        return val

    def _nents(nid: int) -> set[str]:
        val = nents_cache.get(nid)
        if val is None:
            val = {
                _text_key(str(ent))
                for ent in (nodes[nid].get("entities") or ())
                if isinstance(ent, str) and len(ent.strip()) >= 2
            }
            nents_cache[nid] = val
        return val

    assigned_theme: dict[int, int] = {}
    theme_titles: list[str] = []
    theme_seeds: list[set[int]] = []
    node_theme_score: dict[int, float] = {}

    if raw_delivs:
        profiles: list[dict[str, Any]] = []
        term_df: Counter[str] = Counter()
        ent_df: Counter[str] = Counter()
        sid_df: Counter[str] = Counter()
        for d in raw_delivs:
            title = " ".join(str(d.get("item") or "").split()).strip()
            cids = [eid for eid in (d.get("evidence_ids") or ()) if type(eid) is int and eid in nodes]
            cset = set(cids)
            header_txt = " ".join(str(d.get(k) or "") for k in ("item", "synthesis", "missing_detail"))
            h_terms = _thematic_terms(header_txt)
            s_terms = set().union(*(_nterms(cid) for cid in cids), set())
            s_ents = set().union(*(_nents(cid) for cid in cids), set())
            for tok in re.findall(r"[A-Za-z][A-Za-z0-9_§.-]{2,}", header_txt):
                s_ents.add(_text_key(tok))
            s_sids = {_node_source_id(nodes[cid]) for cid in cids} - {""}
            hop1 = set().union(*(sem_adj.get(cid, set()) for cid in cids), set())
            hop2 = set().union(*(sem_adj.get(mid, set()) for mid in hop1), set()) - hop1 - cset
            for t in (h_terms | s_terms):
                term_df[t] += 1
            for ent in s_ents:
                ent_df[ent] += 1
            for sid in s_sids:
                sid_df[sid] += 1
            profiles.append({
                "title": title,
                "seed_set": cset,
                "header_terms": h_terms,
                "seed_terms": s_terms,
                "seed_ents": s_ents,
                "seed_sids": s_sids,
                "hop1": hop1,
                "hop2": hop2,
            })
            theme_titles.append(title)
            theme_seeds.append(set(cset))

        def _score_deliv(nid: int, p: dict[str, Any]) -> float:
            if nid in p["seed_set"]:
                return 25.0
            score = 0.0
            direct = len(sem_adj.get(nid, set()) & p["seed_set"])
            if direct:
                score += min(8.0, 4.0 * direct)
            elif nid in p["hop1"]:
                score += 3.8
            elif nid in p["hop2"]:
                score += 1.6
            shared_ents = _nents(nid) & p["seed_ents"]
            if shared_ents:
                score += min(5.0, sum(2.4 / max(1, ent_df[e]) for e in shared_ents))
            nt = _nterms(nid)
            if nt:
                hs = nt & p["header_terms"]
                if hs and p["header_terms"]:
                    hw = sum(1.0 / max(1, term_df[t]) for t in hs)
                    score += min(4.5, 4.5 * (hw / max(3.0, min(12.0, float(len(p["header_terms"]))))))
                ss = nt & p["seed_terms"]
                if ss and p["seed_terms"]:
                    sw = sum(1.0 / max(1, term_df[t]) for t in ss)
                    score += min(2.5, 2.5 * (sw / max(5.0, min(20.0, float(len(p["seed_terms"]))))))
            nsid = _node_source_id(nodes[nid])
            if nsid and nsid in p["seed_sids"] and score >= 0.45:
                score += 1.2 / max(1, sid_df[nsid])
            return score

        for nid in substantive_ids:
            best_idx, best_sc = max(
                ((idx, _score_deliv(nid, p)) for idx, p in enumerate(profiles)),
                key=lambda pair: pair[1],
            )
            if best_sc >= 0.65:
                assigned_theme[nid] = best_idx
                node_theme_score[nid] = best_sc
    else:
        # Fallback when Organizer has not run yet: use task_state subtask records if present.
        for rec in (state.get("nodes") or ()):
            tid = rec.get("belief_id")
            if type(tid) is not int or tid not in nodes:
                continue
            linked = {
                fid for fid in (
                    *rec.get("evidence_ids", ()),
                    *rec.get("conclusion_ids", ()),
                    *rec.get("associated_belief_ids", ()),
                )
                if fid in sub_set
            }
            if not linked:
                continue
            t_idx = len(theme_titles)
            raw_lbl = unescape(_display(nodes[tid])).strip()
            theme_titles.append(raw_lbl[:90].rstrip() + ("..." if len(raw_lbl) > 90 else ""))
            theme_seeds.append(set(linked))
            for fid in linked:
                if fid not in assigned_theme:
                    assigned_theme[fid] = t_idx
                    node_theme_score[fid] = 10.0

    # Propagate theme membership along semantic edges (contradicts > supplements > depends_on)
    # so corroboration chains and conflict pairs stay co-located.
    edge_prio = {"contradicts": 3, "supplements": 2, "depends_on": 1}
    for _ in range(2):
        updates: dict[int, int] = {}
        for nid in substantive_ids:
            if nid in assigned_theme:
                continue
            candidates: list[tuple[int, float, int]] = []
            for nb in (sem_adj.get(nid, set()) & sub_set):
                if nb not in assigned_theme:
                    continue
                etypes = edge_types_between.get((nid, nb), set())
                best_ep = max((edge_prio.get(et, 0) for et in etypes), default=0)
                candidates.append((best_ep, node_theme_score.get(nb, 1.0), assigned_theme[nb]))
            if candidates:
                candidates.sort(reverse=True)
                updates[nid] = candidates[0][2]
        if not updates:
            break
        for nid, tidx in updates.items():
            assigned_theme[nid] = tidx
            node_theme_score[nid] = 1.5

    # Co-locate intra-span contradiction pairs whenever at least one side is not a locked deliverable seed.
    for e in semantic_rels:
        if e.get("type") != "contradicts":
            continue
        a, b = e["from_id"], e["to_id"]
        if a not in sub_set or b not in sub_set:
            continue
        ta, tb = assigned_theme.get(a), assigned_theme.get(b)
        if ta is not None and tb is not None and ta != tb:
            a_locked = a in theme_seeds[ta]
            b_locked = b in theme_seeds[tb]
            if a_locked and not b_locked:
                assigned_theme[b] = ta
            elif b_locked and not a_locked:
                assigned_theme[a] = tb
            elif not a_locked and not b_locked:
                if node_theme_score.get(a, 0.0) >= node_theme_score.get(b, 0.0):
                    assigned_theme[b] = ta
                else:
                    assigned_theme[a] = tb

    unassigned = [nid for nid in substantive_ids if nid not in assigned_theme]

    # Small spans with zero deliverable/subtask matches render cleanly without artificial headers.
    if not assigned_theme and len(substantive_ids) <= 5:
        return [("", sorted(substantive_ids), set())]

    clusters_out: list[tuple[str, list[int], set[int]]] = []
    for tidx, title in enumerate(theme_titles):
        members = sorted(nid for nid, t in assigned_theme.items() if t == tidx)
        if members:
            clusters_out.append((title, members, theme_seeds[tidx]))

    # When Organizer deliverables already define the report's primary thematic outline,
    # keep all non-matching cross-cutting items in one clean catch-all section aligned 1-to-1
    # with <task_state> deliverables instead of spawning noisy micro-entity subheaders.
    if raw_delivs and clusters_out:
        if unassigned:
            clusters_out.append(("Additional Findings", sorted(set(unassigned)), set()))
        return clusters_out

    # Secondary clustering (when Organizer deliverables are absent): semantic components + salient entities.
    unassigned_set = set(unassigned)
    ent_display_by_key: dict[str, str] = {}
    ent_freq: Counter[str] = Counter()
    for nid in unassigned:
        seen_k: set[str] = set()
        for raw_ent in (nodes[nid].get("entities") or ()):
            if not isinstance(raw_ent, str):
                continue
            clean_ent = " ".join(raw_ent.split()).strip()
            if len(clean_ent) < 2 or _NON_TOPIC_ENTITY_RE.match(clean_ent):
                continue
            ek = _text_key(clean_ent)
            if not ek or ek in seen_k:
                continue
            seen_k.add(ek)
            ent_freq[ek] += 1
            if ek not in ent_display_by_key or len(clean_ent) > len(ent_display_by_key[ek]):
                ent_display_by_key[ek] = clean_ent

    # Build semantic connected components inside unassigned_set
    visited_cc: set[int] = set()
    components: list[list[int]] = []
    for nid in unassigned:
        if nid in visited_cc:
            continue
        comp: list[int] = []
        q = deque([nid])
        visited_cc.add(nid)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in sorted(sem_adj.get(cur, set()) & unassigned_set):
                if nb not in visited_cc:
                    visited_cc.add(nb)
                    q.append(nb)
        components.append(sorted(comp))

    sec_buckets: dict[str, list[int]] = {}
    leftover_ids: list[int] = []
    for comp in components:
        comp_ents: Counter[str] = Counter()
        for nid in comp:
            for ek in _nents(nid):
                if ent_freq.get(ek, 0) >= 2 and ek in ent_display_by_key:
                    comp_ents[ek] += 1
        if comp_ents:
            best_ek = max(comp_ents, key=lambda k: (comp_ents[k], ent_freq[k], len(ent_display_by_key.get(k, ""))))
            sec_buckets.setdefault(ent_display_by_key[best_ek], []).extend(comp)
        elif len(comp) >= 2:
            anchor_txt = unescape(_display(nodes[comp[0]])).strip()
            short_lbl = anchor_txt[:65].rstrip() + ("..." if len(anchor_txt) > 65 else "")
            sec_buckets.setdefault(short_lbl, []).extend(comp)
        else:
            leftover_ids.extend(comp)

    # Cap secondary buckets at 6 largest; fold tiny tail buckets into Additional Findings.
    sorted_sec = sorted(sec_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    for lbl, members in sorted_sec[:6]:
        if len(members) >= 2:
            clusters_out.append((lbl, sorted(set(members)), set()))
        else:
            leftover_ids.extend(members)
    for _, members in sorted_sec[6:]:
        leftover_ids.extend(members)

    if leftover_ids:
        fallback_title = "Additional Findings" if clusters_out else ""
        clusters_out.append((fallback_title, sorted(set(leftover_ids)), set()))
    return clusters_out


_SEARCH_REDIRECT_URL_RE = re.compile(
    r"^https?://(?:www\.)?(?:google\.[a-z.]+/(?:goto|url)\b|bing\.com/ck/\b|duckduckgo\.com/l/\b|r\.search\.yahoo\.com/)",
    re.I,
)
_TENTATIVE_STANCES = frozenset({"possible", "unknown", "unlikely", "doubtful"})


def _clean_unfetched_candidate_url(
    raw_url: str,
    *,
    excluded_urls: set[str],
) -> str:
    """Return a clean direct HTTP(S) candidate URL from search snippets, rejecting opaque redirect wrappers."""
    u = (raw_url or "").strip()
    if not u.startswith(("http://", "https://")):
        return ""
    if _SEARCH_REDIRECT_URL_RE.match(u):
        return ""
    cleaned = _clean_display_url(u).strip()
    if not cleaned or len(cleaned) > 180 or cleaned in excluded_urls:
        return ""
    if cleaned.rstrip("/") in excluded_urls:
        return ""
    return cleaned


def _collect_global_source_dossier_meta(
    nodes: dict[int, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Build per-Sx dossier metadata (title, clean URL, inspection status) and all fetched/failed URLs."""
    smeta: dict[str, dict[str, Any]] = {}
    excluded_urls: set[str] = set()
    inspected_sids: set[str] = set()

    for n in nodes.values():
        if _v1_action(n):
            tlow = str(n.get("tool_name") or "").strip().lower()
            args = n.get("tool_arguments") if isinstance(n.get("tool_arguments"), dict) else {}
            if tlow in {"read_source", "find_in_source"}:
                asid = str(args.get("source_id") or "").strip()
                if asid:
                    inspected_sids.add(asid)
            elif tlow in {"run_python_code", "bash"}:
                code_blob = str(args.get("code") or args.get("command") or "") + "\n" + str(n.get("belief") or "")
                for py_sid in re.findall(r"/sources/(S[1-9]\d*)\.txt\b", code_blob):
                    inspected_sids.add(py_sid)
            raw_u = str(args.get("url") or n.get("url") or "").strip()
            if raw_u.startswith(("http://", "https://")):
                cu = _clean_display_url(raw_u)
                if _v1_blocked_result(n):
                    excluded_urls.update({cu, cu.rstrip("/")})
            continue

        sc = n.get("source_cache")
        if isinstance(sc, dict) and sc.get("source_id"):
            sid = str(sc["source_id"]).strip()
            raw_u = str(sc.get("url") or "").strip()
            clean_u = _clean_display_url(raw_u) if raw_u else ""
            if clean_u:
                excluded_urls.update({clean_u, clean_u.rstrip("/")})
            rec = smeta.setdefault(
                sid,
                {"title": "", "url": "", "total_lines": None, "inspected": False, "preview_truncated": False},
            )
            if clean_u and not rec["url"]:
                rec["url"] = clean_u
            t_raw = " ".join(str(sc.get("title") or "").split()).strip()
            if t_raw and not rec["title"] and not t_raw.startswith(("http://", "https://")):
                rec["title"] = t_raw[:85].rstrip()
            if isinstance(sc.get("total_lines"), int) and rec["total_lines"] is None:
                rec["total_lines"] = sc["total_lines"]
            tname = str(sc.get("tool_name") or n.get("tool_name") or "").strip().lower()
            if tname in {"read_source", "find_in_source"}:
                rec["inspected"] = True
            if sc.get("preview_truncated"):
                rec["preview_truncated"] = True

    for sid, rec in smeta.items():
        if sid in inspected_sids:
            rec["inspected"] = True
    return smeta, excluded_urls


def _render_consolidated_span_block(
    span_steps: list[int],
    grouped: dict[int, list[int]],
    nodes: dict[int, dict[str, Any]],
    all_rels: list[dict[str, Any]],
    snapshot: dict[str, Any],
    *,
    node_steps: dict[int, int],
    prior_finding_records: list[tuple[set[str], frozenset[str]]] | None = None,
    prior_source_ids: set[str] | None = None,
) -> tuple[str, list[int], list[int], list[int]]:
    """Render one contiguous compacted span [a..b] into orthogonal Primary Source Dossiers + Leads.

    Orthogonal Dual-Axis Design:
    - ``<belief_graph>`` organizes historical evidence along the **Source / Provenance Axis**
      (Primary ``[Sx]`` Source Dossiers in natural document order, Verbatim Calculations,
      Search Findings with direct ``[unfetched URL: ...]`` leads, Cross-Source Contradictions &
      Grounded Syntheses, and Retrieval/Dead-End Ledger).
    - Trailing ``<task_state>`` organizes progress along the **Deliverable & Causal Synthesis Axis**.
    This prevents deliverable-heading completeness illusions while preserving 100% document coherence,
    every distinct quantitative figure, and direct search-to-fetch URL continuity in 0 LLM calls.
    """
    if not span_steps:
        return "", [], [], []
    s_start, s_end = span_steps[0], span_steps[-1]
    multi_step = s_end > s_start
    span_set = set(span_steps)
    span_nids = sorted({nid for s in span_steps for nid in grouped.get(s, ()) if nid in nodes})
    if not span_nids:
        return "", [], [], []

    semantic_rels = [e for e in all_rels if _is_semantic_graph_edge(e, nodes)]
    contradiction_nids: set[int] = set()
    has_ext_support_edge: set[int] = set()
    for e in semantic_rels:
        if e.get("type") == "contradicts":
            contradiction_nids.add(e["from_id"])
            contradiction_nids.add(e["to_id"])
        elif e.get("type") == "depends_on" and (nodes.get(e["to_id"]) or {}).get("role") == "tool":
            has_ext_support_edge.add(e["from_id"])

    # Only lock explicit contradiction endpoints and Organizer-selected anchor IDs (NOT every
    # supplements edge endpoint, so near-paraphrase multi-step repetitions collapse cleanly!).
    locked_nids: set[int] = set(contradiction_nids)
    state = snapshot.get("task_state") if isinstance(snapshot.get("task_state"), dict) else {}
    organized = state.get("organized") if isinstance(state.get("organized"), dict) else {}
    raw_delivs = [
        d for d in (organized.get("deliverables") or ())
        if isinstance(d, dict) and str(d.get("item") or "").strip()
    ]
    for d in raw_delivs:
        for eid in (d.get("evidence_ids") or ()):
            if type(eid) is int:
                locked_nids.add(eid)
    for key in ("backbone_finding_ids", "verify_finding_ids"):
        for eid in (organized.get(key) or ()):
            if type(eid) is int:
                locked_nids.add(eid)

    smeta_by_sid, excluded_urls = _collect_global_source_dossier_meta(nodes)

    # 1. Partition span nodes into actions, failed stubs, calculations, grounded syntheses, and facts.
    action_ids: list[int] = []
    tool_result_ids: list[int] = []
    failed_tool_set: set[int] = set()
    recovery_tool_set: set[int] = set()
    calc_ids: list[int] = []
    raw_fact_ids: list[int] = []
    raw_synth_ids: list[int] = []
    task_anchor_ids: list[int] = []

    for nid in span_nids:
        n = nodes[nid]
        if _v1_action(n):
            action_ids.append(nid)
            continue
        role = n.get("role")
        raw_txt = str(n.get("belief") or n.get("decision") or "").strip()
        if role == "tool":
            tool_result_ids.append(nid)
            tlow = str(n.get("tool_name") or "").strip().lower()
            if (
                _v1_blocked_result(n)
                or _FAILED_TOOL_STUB_RE.search(raw_txt)
                or bool(_classify_failed_tool_outcome(raw_txt))
            ):
                failed_tool_set.add(nid)
                continue
            if tlow in _RECOVERY_AUDIT_TOOLS:
                recovery_tool_set.add(nid)
                continue
            if tlow in _VERBATIM_RULE_TOOLS:
                calc_ids.append(nid)
                continue
            raw_fact_ids.append(nid)
            continue
        if role == "assistant":
            trole = n.get("task_role")
            if trole in {"plan", "progress", "other"}:
                continue
            if (
                is_meta_graph_chatter(raw_txt)
                or _QUOTED_BREF_META_RE.search(f" {raw_txt} ")
                or _PROCESS_META_RE.search(raw_txt)
                or _ATTEMPT_FAILURE_RE.search(raw_txt)
            ):
                continue
            if trole in {"conclusion", "decision"}:
                stance_low = str(n.get("stance") or "").strip().lower()
                conf_val = n.get("confidence")
                has_good_conf = not isinstance(conf_val, (int, float)) or isinstance(conf_val, bool) or float(conf_val) >= 0.56
                if nid not in locked_nids:
                    if stance_low in _TENTATIVE_STANCES:
                        continue
                    if raw_delivs and not (nid in has_ext_support_edge or has_good_conf):
                        continue
                raw_synth_ids.append(nid)
            elif trole == "evidence" and is_eligible_finding_node(n):
                raw_synth_ids.append(nid)
            elif trole == "task" and not raw_delivs:
                task_anchor_ids.append(nid)

    # Deduplicate grounded syntheses newest-first (cap at 10 most recent/anchored to prevent early-draft clutter).
    synthesis_ids: list[int] = []
    synth_records: list[tuple[set[str], frozenset[str]]] = []
    for nid in sorted(raw_synth_ids, key=lambda i: (i in locked_nids, i), reverse=True):
        n = nodes[nid]
        raw_txt = str(n.get("belief") or n.get("decision") or "")
        words = _node_tokens(_clean_text(n))
        nums = _span_numeric_tokens(raw_txt)
        if nid not in locked_nids and len(words) >= 4 and any(
            nums <= s_nums
            and (
                len(words & s_words) / len(words) >= 0.75
                or len(words & s_words) / max(1, len(words | s_words)) >= 0.62
            )
            for s_words, s_nums in synth_records
        ):
            continue
        synthesis_ids.append(nid)
        if words:
            synth_records.append((words, nums))
        if len(synthesis_ids) >= 10 and nid not in locked_nids:
            # Still include any remaining locked anchors
            for rem_id in raw_synth_ids:
                if rem_id in locked_nids and rem_id not in synthesis_ids:
                    synthesis_ids.append(rem_id)
            break
    synthesis_ids.sort()

    # 2. True number-safe deduplication of tool findings (collapses cross-step paraphrases while keeping
    #    100% of distinct numbers and recording cross-source corroboration tags!).
    absorbed_nids: list[int] = []
    kept_fact_set: set[int] = set()
    corroborated_by_sids: dict[int, list[str]] = {}
    # (winner_nid, words, nums, sid)
    intra_records: list[tuple[int, set[str], frozenset[str], str]] = []

    ranked_candidates = sorted(
        raw_fact_ids,
        key=lambda i: (
            i in locked_nids,
            bool(_node_source_id(nodes[i])),
            len(_clean_text(nodes[i])),
            i,
        ),
        reverse=True,
    )
    for nid in ranked_candidates:
        n = nodes[nid]
        raw_txt = str(n.get("belief") or n.get("decision") or "")
        clean_txt = _clean_text(n)
        words = _node_tokens(clean_txt)
        nums = _span_numeric_tokens(raw_txt)
        sid = _node_source_id(n)
        is_locked = nid in locked_nids

        if not is_locked and prior_finding_records:
            is_new_source = bool(sid) and (prior_source_ids is None or sid not in prior_source_ids)
            if not is_new_source and len(words) >= 5 and any(
                nums <= p_nums
                and len(words & p_words) / len(words) >= 0.80
                and len(words & p_words) / max(1, len(words | p_words)) >= 0.68
                for p_words, p_nums in prior_finding_records
            ):
                absorbed_nids.append(nid)
                continue

        matched_winner: int | None = None
        if not is_locked and len(words) >= 5:
            for win_id, k_words, k_nums, k_sid in intra_records:
                if (
                    nums <= k_nums
                    and len(words & k_words) / len(words) >= 0.80
                    and len(words & k_words) / max(1, len(words | k_words)) >= 0.68
                ):
                    matched_winner = win_id
                    if sid and sid != k_sid:
                        c_list = corroborated_by_sids.setdefault(win_id, [])
                        if sid not in c_list:
                            c_list.append(sid)
                    break
        if matched_winner is not None:
            absorbed_nids.append(nid)
            continue

        kept_fact_set.add(nid)
        if words:
            intra_records.append((nid, words, nums, sid))

    fact_ids = sorted(kept_fact_set)

    # 3. Pair tool results to actions for Retrieval & Dead-End Ledger and track blocked URLs.
    mech_dep_by_from: dict[int, list[int]] = {}
    for e in all_rels:
        if e.get("type") == "depends_on":
            mech_dep_by_from.setdefault(e["from_id"], []).append(e["to_id"])

    actions_by_step: dict[int, list[int]] = {}
    for aid in action_ids:
        actions_by_step.setdefault(node_steps.get(aid, s_start), []).append(aid)

    paired_results: dict[int, list[int]] = {aid: [] for aid in action_ids}
    for rid in tool_result_ids:
        r_step = node_steps.get(rid, s_start)
        cands = actions_by_step.get(r_step) or action_ids
        if not cands:
            continue
        rn = nodes[rid]
        tcid = rn.get("tool_call_id")
        matched = (
            next((aid for aid in cands if nodes[aid].get("tool_call_id") == tcid), None)
            if tcid
            else None
        )
        if matched is None:
            matched = next((tid for tid in mech_dep_by_from.get(rid, ()) if tid in set(cands)), None)
        if matched is None:
            rtname = rn.get("tool_name")
            matched = next((aid for aid in cands if rtname and nodes[aid].get("tool_name") == rtname), cands[0])
        paired_results[matched].append(rid)

    good_tool_set = kept_fact_set | set(absorbed_nids) | set(calc_ids) | recovery_tool_set
    source_ledger: dict[str, dict[str, Any]] = {}
    executed_searches: list[str] = []
    seen_search_norm: set[str] = set()
    recovery_ledger: list[str] = []
    dead_end_ledger: list[str] = []
    seen_dead_end: set[str] = set()
    has_non_failed_action = False

    def _record_sid(sid: str, url: str = "", op: str = "") -> None:
        if not sid:
            return
        rec = source_ledger.setdefault(sid, {"host": "", "ops": []})
        if url and not rec["host"]:
            try:
                h = (urlsplit(url).hostname or "").lower()
                rec["host"] = h[4:] if h.startswith("www.") else h
            except ValueError:
                pass
        if op and op not in rec["ops"]:
            rec["ops"].append(op)

    for rid in (*fact_ids, *absorbed_nids):
        sc = nodes[rid].get("source_cache")
        if isinstance(sc, dict) and sc.get("source_id"):
            _record_sid(str(sc["source_id"]).strip(), str(sc.get("url") or "").strip())

    for aid in action_ids:
        an = nodes[aid]
        info = classify_node(an)
        tname = str(an.get("tool_name") or info.get("tool") or "tool").strip()
        tlow = tname.lower()
        args = an.get("tool_arguments") if isinstance(an.get("tool_arguments"), dict) else {}
        p_rids = paired_results.get(aid, [])
        has_good = any(r in good_tool_set for r in p_rids)
        bad_reasons: list[str] = []
        for r in p_rids:
            if r not in failed_tool_set:
                continue
            rn = nodes[r]
            rtxt = str(rn.get("belief") or rn.get("decision") or "")
            if _v1_blocked_result(rn):
                bad_reasons.append("blocked")
            elif _ZERO_RESULTS_RE.search(rtxt):
                bad_reasons.append("0 results")
            else:
                cls_out = _classify_failed_tool_outcome(rtxt)
                bad_reasons.append(cls_out.split(" (")[0] if cls_out else "failed")

        compact_act = _compact_v1_action_body(an, info) or f"{escape(tname, quote=False)}"
        if len(compact_act) > 115:
            compact_act = compact_act[:112].rstrip() + "..."

        if bad_reasons and not has_good:
            raw_dead_u = str(args.get("url") or an.get("url") or "").strip()
            if raw_dead_u.startswith(("http://", "https://")):
                cu_dead = _clean_display_url(raw_dead_u)
                excluded_urls.update({cu_dead, cu_dead.rstrip("/")})
            entry = f"{compact_act} ({bad_reasons[0]})"
            if entry not in seen_dead_end:
                seen_dead_end.add(entry)
                dead_end_ledger.append(entry)
            continue

        has_non_failed_action = True
        for r in p_rids:
            sc = nodes[r].get("source_cache")
            if isinstance(sc, dict) and sc.get("source_id"):
                op_lbl = "fetched" if tlow == "web_fetch" else ""
                _record_sid(str(sc["source_id"]).strip(), str(sc.get("url") or "").strip(), op_lbl)

        arg_sid = str(args.get("source_id") or "").strip()
        if arg_sid:
            if tlow == "read_source":
                sl, el = args.get("start_line"), args.get("end_line")
                rng = f"read L{sl}-{el}" if (sl is not None and el is not None) else (f"read L{sl}+" if sl is not None else "read")
                _record_sid(arg_sid, op=rng)
            elif tlow == "find_in_source":
                _record_sid(arg_sid, op="searched")
            else:
                _record_sid(arg_sid)
        elif tlow in _RECOVERY_AUDIT_TOOLS:
            if compact_act not in recovery_ledger:
                recovery_ledger.append(compact_act)
        elif tlow not in {"web_fetch", *_VERBATIM_RULE_TOOLS}:
            q_val = (
                an.get("query")
                or info.get("query")
                or args.get("q")
                or args.get("query")
                or args.get("search_query")
            )
            if isinstance(q_val, list):
                q_val = ", ".join(str(x) for x in q_val[:4])
            if isinstance(q_val, str) and q_val.strip():
                q_clean = " ".join(q_val.split()).strip()
                if len(q_clean) > 85:
                    q_clean = q_clean[:82].rstrip() + "..."
                q_key = q_clean.casefold()
                if q_key not in seen_search_norm:
                    seen_search_norm.add(q_key)
                    executed_searches.append(escape(q_clean, quote=False))

    for rid in sorted(recovery_tool_set):
        if not any(rid in paired_results.get(aid, ()) for aid in action_ids):
            rec_line = _clean_rule_result_body(nodes[rid], str(nodes[rid].get("belief") or ""))
            if rec_line:
                recovery_ledger.append(escape(rec_line[:110], quote=False))

    substantive_ids = sorted(set(fact_ids) | set(calc_ids) | set(synthesis_ids) | set(task_anchor_ids))
    span_heading = (
        f"## Steps {s_start}–{s_end} (Consolidated Source Dossiers & Evidence)"
        if multi_step
        else f"## Step {s_start}"
    )

    def _sid_sort_key(sid: str) -> tuple[int, str]:
        m = re.match(r"^[A-Za-z]+(\d+)$", sid)
        return (int(m.group(1)) if m else 10**9, sid)

    def _build_ledger_lines(*, include_cached_sources: bool) -> list[str]:
        l_out: list[str] = []
        if include_cached_sources and source_ledger:
            s_parts: list[str] = []
            for sid in sorted(source_ledger, key=_sid_sort_key):
                rec = source_ledger[sid]
                details = [x for x in (rec["host"], ", ".join(rec["ops"][:3])) if x]
                s_parts.append(f"{escape(sid, quote=False)} ({'; '.join(details)})" if details else escape(sid, quote=False))
            l_out.append(f"- Cached sources: {', '.join(s_parts)}")
        if executed_searches:
            q_joined = "; ".join(f'"{q}"' for q in executed_searches)
            l_out.append(f"- Searches executed: {q_joined}")
        if recovery_ledger:
            l_out.append(f"- Memory inspections: {'; '.join(recovery_ledger)}")
        if dead_end_ledger:
            l_out.append(f"- Dead-ends / blocked (do not repeat): {'; '.join(dead_end_ledger)}")
        return l_out

    if not substantive_ids:
        if not has_non_failed_action:
            return "", [], [], sorted(set(absorbed_nids))
        ledger_only = _build_ledger_lines(include_cached_sources=True)
        if not ledger_only:
            return "", [], [], sorted(set(absorbed_nids))
        scope_lbl = f"Steps {s_start}–{s_end}" if multi_step else f"Step {s_start}"
        text = "\n".join([
            "<belief_graph>",
            span_heading,
            f"### Retrieval & Source Ledger ({scope_lbl} — no new task-relevant facts extracted)",
            *ledger_only,
            "</belief_graph>",
        ])
        return text, [], [], sorted(set(absorbed_nids))

    # 4. Partition surviving facts into Primary [Sx] Source Dossiers vs Search Leads & Snippets.
    sub_set = set(substantive_ids)
    dossier_facts_by_sid: dict[str, list[int]] = {}
    search_lead_fact_ids: list[int] = []
    for nid in fact_ids:
        sid = _node_source_id(nodes[nid])
        if sid:
            dossier_facts_by_sid.setdefault(sid, []).append(nid)
        else:
            search_lead_fact_ids.append(nid)

    seen_sids: set[str] = set()
    seen_urls: set[str] = set()
    seen_unfetched_urls: set[str] = set()
    kept_rids: set[int] = set()

    outgoing_sem: dict[int, list[dict[str, Any]]] = {nid: [] for nid in substantive_ids}
    incoming_contradicts: dict[int, list[dict[str, Any]]] = {nid: [] for nid in substantive_ids}
    intra_span_conflicts: list[dict[str, Any]] = []
    for e in semantic_rels:
        a, b = e["from_id"], e["to_id"]
        if a in sub_set:
            outgoing_sem[a].append(e)
            kept_rids.add(e["id"])
        if e.get("type") == "contradicts":
            if a in sub_set and b in sub_set:
                intra_span_conflicts.append(e)
                kept_rids.add(e["id"])
            elif b in sub_set and a not in sub_set:
                incoming_contradicts[b].append(e)
                kept_rids.add(e["id"])
    for nid in outgoing_sem:
        outgoing_sem[nid].sort(key=lambda e: (0 if e.get("type") == "contradicts" else 1, e["id"]))

    # Also record independent cross-source corroborations from semantic `supplements` edges.
    for e in semantic_rels:
        if e.get("type") != "supplements":
            continue
        a, b = e["from_id"], e["to_id"]
        if a in nodes and b in sub_set:
            sid_a = _node_source_id(nodes[a])
            sid_b = _node_source_id(nodes[b])
            if sid_a and sid_a != sid_b:
                clist = corroborated_by_sids.setdefault(b, [])
                if sid_a not in clist:
                    clist.append(sid_a)

    def _target_loc(target_id: int) -> str:
        tn = nodes.get(target_id)
        if not tn:
            return ""
        if tn.get("role") == "user":
            return "user request"
        t_sid = _node_source_id(tn)
        ts = node_steps.get(target_id)
        if target_id in sub_set and t_sid:
            return f"in [{t_sid}]"
        if type(ts) is int and ts > 0:
            if target_id not in sub_set or ts not in span_set or multi_step:
                return f"Step {ts}"
        return ""

    def _step_label(nid: int) -> str:
        if not multi_step:
            return ""
        s = node_steps.get(nid)
        return f"Step {s}" if type(s) is int and s > 0 else ""

    def _external_snippet(target_id: int) -> str:
        tn = nodes.get(target_id)
        if not tn:
            return ""
        txt = unescape(_display(tn)).strip()
        txt = _SPAN_SC_STRIP_RE.sub("", txt).strip()
        if len(txt) > 110:
            txt = txt[:107].rstrip() + "..."
        return escape(txt, quote=False)

    def _format_inline_relations(nid: int, *, current_dossier_sid: str = "") -> str:
        parts: list[str] = []
        corr_sids = [s for s in corroborated_by_sids.get(nid, ()) if s != current_dossier_sid]
        if corr_sids:
            parts.append(f"corroborated by {', '.join(f'[{escape(s, quote=False)}]' for s in corr_sids[:3])}")
        for e in outgoing_sem.get(nid, ()):
            tid = e["to_id"]
            etype = e["type"]
            t_sid = _node_source_id(nodes[tid]) if tid in nodes else ""
            # Inside the same [Sx] dossier, document order already groups related facts together.
            if current_dossier_sid and t_sid == current_dossier_sid and tid in sub_set:
                if etype == "supplements":
                    continue
                if (
                    etype == "depends_on"
                    and nodes[nid].get("role") == "tool"
                    and (nodes.get(tid) or {}).get("role") == "tool"
                ):
                    continue
            loc = _target_loc(tid)
            loc_str = f" ({loc})" if loc else ""
            if etype == "contradicts":
                note = _clip_edge_note(e.get("note") or e.get("reason"), 110)
                note_str = f": {note}" if note else ""
                ext_snip = f' — vs [B{tid}]: "{_external_snippet(tid)}"' if tid not in sub_set and _external_snippet(tid) else ""
                parts.append(f"contradicts [B{tid}]{loc_str}{note_str}{ext_snip}")
            elif etype == "depends_on":
                note = _clip_edge_note(e.get("note") or e.get("reason"), 90)
                note_str = f": {note}" if note else ""
                parts.append(f"depends_on [B{tid}]{loc_str}{note_str}")
            elif etype == "supplements":
                parts.append(f"supplements [B{tid}]{loc_str}")
        for e in incoming_contradicts.get(nid, ()):
            fid = e["from_id"]
            loc = _target_loc(fid)
            loc_str = f" ({loc})" if loc else ""
            note = _clip_edge_note(e.get("note") or e.get("reason"), 110)
            note_str = f": {note}" if note else ""
            parts.append(f"contested by [B{fid}]{loc_str}{note_str}")
        return f" ({'; '.join(parts)})" if parts else ""

    def _strip_own_dossier_tag(text: str, own_sid: str) -> str:
        if not own_sid:
            return text
        pat = re.compile(rf"\s*\[{re.escape(own_sid)}(?:\s+https?://[^\]]+)?\]")
        return pat.sub("", text).strip()

    lines: list[str] = ["<belief_graph>", span_heading]

    # (A) Primary Source Dossiers: each cached Sx document presented as one cohesive reading dossier!
    if dossier_facts_by_sid:
        lines.append("### Primary Source Dossiers")
        for sid in sorted(dossier_facts_by_sid, key=_sid_sort_key):
            meta = smeta_by_sid.get(sid) or {}
            s_url = str(meta.get("url") or "").strip()
            s_title = str(meta.get("title") or "").strip()
            s_lines = meta.get("total_lines")
            rec_ops = (source_ledger.get(sid) or {}).get("ops") or []
            status_bits: list[str] = []
            if isinstance(s_lines, int) and s_lines > 0:
                status_bits.append(f"{s_lines} lines")
            if rec_ops:
                status_bits.append(", ".join(rec_ops[:3]))
            elif meta.get("inspected"):
                status_bits.append("inspected")
            elif meta.get("preview_truncated"):
                status_bits.append("preview only")
            else:
                status_bits.append("fetched")
            status_str = f" ({'; '.join(status_bits)})" if status_bits else ""
            title_str = f" {escape(s_title, quote=False)}" if s_title else ""
            url_str = f" — {escape(s_url, quote=False)}" if s_url else ""
            lines.append(f"#### [{escape(sid, quote=False)}]{title_str}{url_str}{status_str}")
            seen_sids.add(sid)
            if s_url:
                seen_urls.add(s_url)

            for nid in sorted(dossier_facts_by_sid[sid]):
                n = nodes[nid]
                s_lbl = _step_label(nid)
                step_prefix = f"({s_lbl}) " if s_lbl else ""
                has_conf = (
                    nid in contradiction_nids
                    and (
                        any(e["type"] == "contradicts" for e in outgoing_sem.get(nid, ()))
                        or bool(incoming_contradicts.get(nid))
                    )
                )
                warn = "⚠ " if has_conf else ""
                body = _format_span_node_body(n, seen_sids=seen_sids, seen_urls=seen_urls)
                body = _strip_own_dossier_tag(body, sid)
                rel_suffix = _format_inline_relations(nid, current_dossier_sid=sid)
                lines.append(f"- {warn}[B{nid}] {step_prefix}{body}{rel_suffix}")

    # (B) Verbatim Calculations & Quantitative Tables (with prose-dump guard & dedup)
    if calc_ids:
        calc_lines: list[str] = []
        seen_calc_sigs: list[set[str]] = []
        for nid in sorted(calc_ids):
            n = nodes[nid]
            body = _format_span_node_body(n, seen_sids=seen_sids, seen_urls=seen_urls)
            if not body:
                continue
            c_sig = _node_tokens(body)
            if len(c_sig) >= 8 and any(
                len(c_sig & prev) / len(c_sig) >= 0.88
                and len(c_sig & prev) / max(1, len(c_sig | prev)) >= 0.80
                for prev in seen_calc_sigs
            ):
                absorbed_nids.append(nid)
                continue
            if c_sig:
                seen_calc_sigs.append(c_sig)
            if len(body) > 650:
                digit_cnt = sum(1 for ch in body if ch.isdigit())
                has_table_delim = body.count("|") >= 6 or body.count("\t") >= 4
                if digit_cnt / max(1, len(body)) < 0.025 and not has_table_delim:
                    body = body[:420].rstrip() + " ... [prose print excerpt; full text remains in /sources]"
            s_lbl = _step_label(nid)
            tags = ["Calculation", *([s_lbl] if s_lbl else [])]
            rel_suffix = _format_inline_relations(nid)
            if "\n" in body:
                indented = "\n".join(f"  {ln}" for ln in body.splitlines())
                calc_lines.append(f"- [B{nid}] [{', '.join(tags)}]{rel_suffix}\n{indented}")
            else:
                calc_lines.append(f"- [B{nid}] [{', '.join(tags)}] {body}{rel_suffix}")
        if calc_lines:
            lines.append("### Verbatim Calculations & Quantitative Outputs")
            lines.extend(calc_lines)

    # (C) Search Findings & Unfetched Primary Leads (preserving clean direct unfetched URLs!)
    if search_lead_fact_ids:
        lines.append("### Search Findings & Unfetched Primary Leads")
        for nid in sorted(search_lead_fact_ids):
            n = nodes[nid]
            s_lbl = _step_label(nid)
            step_prefix = f"({s_lbl}) " if s_lbl else ""
            has_conf = any(e["type"] == "contradicts" for e in outgoing_sem.get(nid, ())) or bool(incoming_contradicts.get(nid))
            warn = "⚠ " if has_conf else ""
            body = _format_span_node_body(n, seen_sids=seen_sids, seen_urls=seen_urls)
            cand_url = _clean_unfetched_candidate_url(
                str(n.get("source_url") or ""),
                excluded_urls=excluded_urls | seen_urls | seen_unfetched_urls,
            )
            url_lead = ""
            if cand_url and cand_url not in body:
                seen_unfetched_urls.add(cand_url)
                url_lead = f" [unfetched URL: {escape(cand_url, quote=False)}]"
            rel_suffix = _format_inline_relations(nid)
            lines.append(f"- {warn}[B{nid}] {step_prefix}{body}{url_lead}{rel_suffix}")

    # (D) Cross-Source Contradictions & Grounded Syntheses
    if intra_span_conflicts or synthesis_ids or task_anchor_ids:
        lines.append("### Cross-Source Contradictions & Grounded Syntheses")
        for e in intra_span_conflicts:
            a, b = e["from_id"], e["to_id"]
            loc_a = f" ({_target_loc(a)})" if _target_loc(a) else ""
            loc_b = f" ({_target_loc(b)})" if _target_loc(b) else ""
            note = _clip_edge_note(e.get("note") or e.get("reason"), 140)
            note_suffix = f": {note}" if note else ""
            lines.append(f"- ⚠ Contradiction ([B{a}]{loc_a} vs [B{b}]{loc_b}){note_suffix}")
        for nid in (*synthesis_ids, *task_anchor_ids):
            n = nodes[nid]
            s_lbl = _step_label(nid)
            kind = "Subtask" if nid in set(task_anchor_ids) else "Synthesis"
            tags = [kind, *([s_lbl] if s_lbl else [])]
            has_conf = any(e["type"] == "contradicts" for e in outgoing_sem.get(nid, ())) or bool(incoming_contradicts.get(nid))
            warn = "⚠ " if has_conf else ""
            body = _format_span_node_body(n, seen_sids=seen_sids, seen_urls=seen_urls, strip_self_report=True)
            rel_suffix = _format_inline_relations(nid)
            lines.append(f"- {warn}[B{nid}] [{', '.join(tags)}] {body}{rel_suffix}")

    # (E) Compact Retrieval & Dead-End Ledger (omit cached_sources list when already shown in Primary Source Dossiers!)
    ledger_lines = _build_ledger_lines(include_cached_sources=not bool(dossier_facts_by_sid))
    if ledger_lines:
        scope_lbl = f"Steps {s_start}–{s_end}" if multi_step else f"Step {s_start}"
        lines.append(f"### Retrieval & Dead-End Ledger ({scope_lbl} — already executed, do not repeat)")
        lines.extend(ledger_lines)

    lines.append("</belief_graph>")
    block_text = "\n".join(lines)
    rendered_nids = [nid for nid in substantive_ids if f"[B{nid}]" in block_text]
    return block_text, rendered_nids, sorted(kept_rids), sorted(set(absorbed_nids))


def _project_consolidated_span_blocks(
    step_nums: list[int],
    plan: Projection,
    grouped: dict[int, list[int]],
    nodes: dict[int, dict[str, Any]],
    all_rels: list[dict[str, Any]],
    snapshot: dict[str, Any],
    *,
    frozen_blocks: dict[Any, dict[str, Any]],
    node_steps: dict[int, int],
    omit_through: int,
    step_block_style: str = "v1",
) -> tuple[list[dict[str, Any]], dict[int, Message], list[int], list[int], list[int]]:
    """Scheme A: consolidate each maximal contiguous compacted step span in-place with immediate confluence.

    Unchanged spans hit ``frozen_blocks[("span", s_start, s_end)]`` byte-for-byte (preserving
    prefix KV cache on all ``hold`` turns and on non-adjacent spans). Whenever newly compacted
    steps touch an existing span, the expanded span key immediately triggers unified thematic
    subgraph consolidation across the full contiguous range.
    """
    if step_block_style == "flat":
        comp, repl, vis_n, vis_r = _project_compacted_step_blocks(
            step_nums,
            plan,
            grouped,
            nodes,
            all_rels,
            frozen_blocks=frozen_blocks,
            node_steps=node_steps,
            omit_through=omit_through,
            step_block_style="flat",
        )
        return comp, repl, vis_n, vis_r, []

    spans = _split_contiguous_compacted_spans(step_nums, plan, omit_through=omit_through)
    compacted: list[dict[str, Any]] = []
    replacements: dict[int, Message] = {}
    visible_nodes: list[int] = []
    visible_rels: list[int] = []
    absorbed_nodes: list[int] = []

    prior_finding_records: list[tuple[set[str], frozenset[str]]] = []
    prior_source_ids: set[str] = set()

    def _record_prior_span(nids: Collection[int]) -> None:
        for nid in nids:
            n = nodes.get(nid)
            if not n or n.get("role") != "tool":
                continue
            clean_t = _clean_text(n)
            words = _node_tokens(clean_t)
            if len(words) >= 5:
                nums = _span_numeric_tokens(str(n.get("belief") or n.get("decision") or ""))
                prior_finding_records.append((words, nums))
            sid = _node_source_id(n)
            if sid:
                prior_source_ids.add(sid)

    for span_steps, span_positions, span_turn_lists in spans:
        s_start, s_end = span_steps[0], span_steps[-1]
        cache_key = ("span", s_start, s_end)
        cached = frozen_blocks.get(cache_key)
        if cached is None:
            block_text, kept_nids, kept_rids, span_absorbed = _render_consolidated_span_block(
                span_steps,
                grouped,
                nodes,
                all_rels,
                snapshot,
                node_steps=node_steps,
                prior_finding_records=prior_finding_records,
                prior_source_ids=prior_source_ids,
            )
            cached = {
                "content": block_text,
                "node_ids": kept_nids,
                "relation_ids": kept_rids,
                "absorbed_node_ids": span_absorbed,
                "steps": list(span_steps),
            }
            frozen_blocks[cache_key] = cached
            if block_text:
                exact_toks = max(40, estimate_text_tokens(block_text))
                approx_toks = max(40, len(block_text) // 4)
                per_exact = max(30, exact_toks // len(span_steps))
                per_approx = max(30, approx_toks // len(span_steps))
                for s in span_steps:
                    frozen_blocks[("step_est", s)] = {
                        "tokens": per_exact,
                        "approx_tokens": per_approx,
                    }
        _record_prior_span(cached.get("node_ids") or ())
        _record_prior_span(cached.get("absorbed_node_ids") or ())
        absorbed_nodes.extend(cached.get("absorbed_node_ids") or ())
        if not cached["content"]:
            continue
        anchor_pos = span_positions[0]
        replacements[anchor_pos] = {"role": "user", "content": cached["content"]}
        compacted.append({
            "agent_step": s_end,
            "agent_step_start": s_start,
            "agent_steps": list(span_steps),
            "original_message_index": anchor_pos,
            "graph_turn_ids": [t + 1 for tlist in span_turn_lists for t in tlist],
            "role": "user",
            "content": cached["content"],
            "node_ids": cached["node_ids"],
            "relation_ids": cached["relation_ids"],
        })
        visible_nodes.extend(cached["node_ids"])
        visible_rels.extend(cached["relation_ids"])
    return compacted, replacements, visible_nodes, visible_rels, absorbed_nodes


def project_semantic_targeted(
    messages: list[Message],
    plan: Projection,
    snapshot: dict[str, Any],
    *,
    frozen_blocks: dict[Any, dict[str, Any]],
    cached_task_msg: dict[str, Any],
    task_state_budget: int | None,
    omit_through: int = 0,
    decision_meta: dict[str, Any] | None = None,
    step_block_style: str = "v1",
    route_name: str = "semantic_targeted",
) -> tuple[list[Message], dict[str, Any]]:
    """Route T: replace TSG-selected (possibly non-contiguous) steps in-place with consolidated span blocks.

    Contiguous runs of compacted steps merge in-place into unified thematic belief-subgraph
    ``<belief_graph>`` blocks (Scheme A: immediate confluence when adjacent spans meet, byte-frozen
    on ``hold`` turns and non-adjacent spans). Untouched hot steps remain verbatim at their original
    chronological indices, and ``<task_state>`` is freshly rendered as a trailing live developer guide.
    """
    _ = cached_task_msg  # Kept in signature for caller compatibility; live trailing TSG is never stale-frozen.
    step_nums = list(plan.evicted_step_nums or range(1, plan.evicted_steps + 1))
    evicted_set = set(step_nums)
    ts_raw = snapshot.get("task_state") if isinstance(snapshot, dict) else None
    has_organized_ts = isinstance(ts_raw, dict) and isinstance(ts_raw.get("organized"), dict)

    if not step_nums and not has_organized_ts:
        return list(plan.retained), {
            "context_mode": "bcg_compaction",
            "compaction_route": route_name,
            "compacted_step_nums": [],
            "retained_indices": plan.retained_indices,
            "evicted_steps": 0,
            "selected_node_ids": [],
            "selected_relation_ids": [],
            "graph_chars": 0,
            "compacted_messages": [],
            "task_state_message": None,
            "task_state": {"available": isinstance(ts_raw, dict), "injected": False, "scope": "full_graph", "chars": 0},
            **({"memory_decision": decision_meta} if decision_meta else {}),
        }

    nodes = _nodes(snapshot)
    owners = _node_step_owners_from_plan(snapshot, plan)
    grouped: dict[int, list[int]] = {}
    for nid, snum in owners.items():
        if nid in nodes:
            grouped.setdefault(snum, []).append(nid)

    all_rels = [
        e for e in snapshot.get("relations", ())
        if isinstance(e, dict) and type(e.get("id")) is int
        and e.get("from_id") in nodes and e.get("to_id") in nodes
    ]

    compacted, replacements, visible_nodes, visible_rels = _project_compacted_step_blocks(
        step_nums,
        plan,
        grouped,
        nodes,
        all_rels,
        frozen_blocks=frozen_blocks,
        node_steps=owners,
        omit_through=omit_through,
        step_block_style=step_block_style,
    )
    # Deduplicate any finding (assistant or tool) already visible in compacted <belief_graph>
    # blocks OR verbatim in uncompacted raw steps; only genuinely omitted steps resurface in <task_state>.
    visible_all_nodes = set(visible_nodes)
    for snum, s_nids in grouped.items():
        if snum not in evicted_set:
            visible_all_nodes.update(s_nids)
    current_step = (
        len(plan.all_step_turn_indices)
        if plan.all_step_turn_indices
        else sum(1 for m in messages if m.get("role") == "assistant")
    )
    task_text, task_nodes, task_edges, task_ids = _ensure_task_state_text(
        snapshot,
        task_state_budget,
        already_visible_node_ids=visible_all_nodes,
        current_step=current_step,
        node_steps=owners,
        compacted_step_ids=evicted_set if route_name == "semantic_targeted" else None,
    )
    task_msg: Message | None = (
        {"role": "developer", "content": "<task_state>\n" + task_text + "\n</task_state>"} if task_text else None
    )

    result = (
        _assemble_with_prefix_and_tail(messages, plan, replacements, None, place_state_after_graph=False)
        if step_nums
        else list(plan.retained)
    )
    if task_msg is not None:
        if (
            result
            and isinstance(result[-1], dict)
            and result[-1].get("role") == "user"
            and result[-1].get("bcg_origin") == "runtime_nudge"
        ):
            result.insert(len(result) - 1, task_msg)
        else:
            result.append(task_msg)

    return result, {
        "context_mode": "bcg_compaction",
        "compaction_route": route_name,
        "compacted_step_nums": step_nums,
        "retained_indices": plan.retained_indices,
        "evicted_steps": len(step_nums),
        "selected_node_ids": sorted(set(visible_nodes)),
        "selected_relation_ids": sorted(set(visible_rels)),
        "graph_chars": sum(len(b["content"]) for b in compacted),
        "compacted_messages": compacted,
        "task_state_message": task_msg,
        "task_state": {
            "available": True,
            "injected": task_msg is not None,
            "scope": "full_graph",
            "placement": "trailing_live",
            "task_ids": task_ids,
            "source_node_ids": task_nodes,
            "relation_ids": task_edges,
            "chars": len(task_text),
        },
        **({"memory_decision": decision_meta} if decision_meta else {}),
    }


# =====================================================================
# Route A: Graph-as-State (Periodic Topic/Task-Clustered Knowledge Graph Workspace)
# =====================================================================

def compute_workspace_checkpoint(
    messages: list[Message],
    project_fn: Any,
    *,
    current_checkpoint: int,
    workspace_chars: int,
    input_limit: int,
    interval: int = 4,
) -> int:
    """Consolidate history every ``interval`` steps (or earlier if raw turns approach budget)."""
    total_steps = count_completed_steps(messages, project_fn)
    if total_steps <= interval:
        # Check early overflow even before first interval
        if input_limit > 0 and total_steps >= 2:
            raw_toks = _tokens_of(messages)
            if raw_toks > int(input_limit * 0.80):
                return max(current_checkpoint, total_steps - 1)
        return current_checkpoint

    # Always keep at least 1 raw step after consolidation: checkpoints at 4, 8, 12, ... when total_steps = 5, 9, 13, ...
    periodic = ((total_steps - 1) // interval) * interval
    checkpoint = max(current_checkpoint, periodic)
    if input_limit > 0 and checkpoint < total_steps - 1:
        raw_keep = max(1, total_steps - checkpoint)
        plan = project_fn(messages, raw_keep)
        est = _tokens_of(plan.retained) + workspace_chars // 4 + 800
        if est > int(input_limit * 0.80):
            checkpoint = total_steps - 1
    return min(checkpoint, max(0, total_steps - 1))


def _render_structured_graph_workspace(
    snapshot: dict[str, Any],
    *,
    task_state_budget: int | None,
    max_facts: int = 90,
) -> tuple[str, list[int], list[int], list[str]]:
    """Render ONE unified, topic/task-clustered Belief Context Graph workspace (no Step 1..N log)."""
    nodes = _nodes(snapshot)
    state = snapshot.get("task_state")
    if not isinstance(state, dict) or state.get("version") not in READABLE_VERSIONS:
        state = build_task_state(snapshot)
        snapshot = {**snapshot, "task_state": state}

    # 1. Core task state (deliverables, subtasks, open gaps, blocked attempts, latest plan)
    ts_text, ts_nodes, ts_edges, ts_tasks = render_task_state(snapshot, task_state_budget)

    # 2. Gather ALL deduplicated high-value factual nodes (both tool/evidence & assistant conclusions)
    eligible = [
        nid for nid, n in nodes.items()
        if is_eligible_finding_node(n) and nid not in set(ts_nodes)
    ]
    dedup_facts = _dedup_node_ids(eligible, nodes)
    # Prioritize conclusions, URL/source-backed facts, and newer facts if over cap.
    if len(dedup_facts) > max_facts:
        dedup_facts = sorted(
            sorted(
                dedup_facts,
                key=lambda i: (
                    nodes[i].get("task_role") == "conclusion",
                    bool(_URL_RE.search(str(nodes[i].get("belief") or "")) or "[S" in str(nodes[i].get("belief") or "")),
                    i,
                ),
            )[-max_facts:]
        )

    # 3. Cluster facts by linked task or top salient entity (true graph organization, not chronological steps!)
    task_records = {t["belief_id"]: t for t in state.get("nodes", []) if type(t.get("belief_id")) is int}
    fact_to_task: dict[int, int] = {}
    for tid, rec in sorted(task_records.items()):
        for fid in (*rec.get("evidence_ids", ()), *rec.get("conclusion_ids", ()), *rec.get("associated_belief_ids", ())):
            if fid in nodes and fid not in fact_to_task:
                fact_to_task[fid] = tid

    # Count entities across facts for entity clustering of facts not directly tied to a task
    entity_freq: Counter[str] = Counter()
    for fid in dedup_facts:
        if fid not in fact_to_task:
            for ent in nodes[fid].get("entities") or ():
                if isinstance(ent, str) and len(ent.strip()) >= 2:
                    entity_freq[ent.strip()] += 1

    clusters: dict[str, list[int]] = {}
    for fid in dedup_facts:
        if fid in fact_to_task and fact_to_task[fid] in nodes:
            tid = fact_to_task[fid]
            label = f"Topic [T{tid}]: {_clean_text(nodes[tid])[:95]}"
        else:
            ents = [
                e.strip() for e in (nodes[fid].get("entities") or ())
                if isinstance(e, str) and entity_freq.get(e.strip(), 0) >= 2
            ]
            if ents:
                best = max(ents, key=lambda e: (entity_freq[e], len(e)))
                label = f"Entity: {escape(best, quote=False)}"
            else:
                label = "Cross-cutting & General Evidence"
        clusters.setdefault(label, []).append(fid)

    # 4. Key graph relations (contradicts + cross-node inference chains)
    shown_set = set(ts_nodes) | set(dedup_facts)
    key_rels = [
        e for e in _relations_between(snapshot, shown_set, allowed_types={"contradicts", "depends_on"})
        if nodes[e["from_id"]].get("extraction_method") != "rule_tool_call"
        and nodes[e["to_id"]].get("extraction_method") != "rule_tool_call"
    ]
    conflicts = [e for e in key_rels if e["type"] == "contradicts"][-10:]
    chains = [e for e in key_rels if e["type"] == "depends_on"][-12:]

    parts = ["<belief_graph_workspace>"]
    if ts_text:
        parts.append(ts_text)
    if clusters:
        parts.append("\n## Consolidated Evidence Graph (clustered by topic/entity; full provenance retained)")
        # Render task-linked clusters first, then entity clusters by size, then general
        ordered_labels = sorted(
            clusters.keys(),
            key=lambda lbl: (
                0 if lbl.startswith("Topic ") else (2 if lbl.startswith("Cross-cutting") else 1),
                -len(clusters[lbl]),
                lbl,
            ),
        )
        for lbl in ordered_labels:
            parts.append(f"### {lbl}")
            for fid in clusters[lbl]:
                role_tag = "conclusion" if nodes[fid].get("task_role") == "conclusion" else "evidence"
                parts.append(f"- [B{fid}] ({role_tag}) {_clean_text(nodes[fid])}")
    if conflicts:
        parts.append("\n## Recorded Contradictions (verify before concluding)")
        for e in conflicts:
            reason = f": {escape(str(e.get('reason') or '')[:120], quote=False)}" if e.get("reason") else ""
            parts.append(f"- [B{e['from_id']}] contradicts [B{e['to_id']}]{reason}")
    if chains:
        parts.append("\n## Key Reasoning Dependencies")
        for e in chains:
            reason = f": {escape(str(e.get('reason') or '')[:100], quote=False)}" if e.get("reason") else ""
            parts.append(f"- [B{e['from_id']}] depends_on [B{e['to_id']}]{reason}")
    parts.append("</belief_graph_workspace>")

    text = "\n".join(parts)
    all_nids = sorted(shown_set)
    all_rids = sorted(set(ts_edges) | {e["id"] for e in (*conflicts, *chains)})
    return text, all_nids, all_rids, ts_tasks


def project_graph_workspace(
    messages: list[Message],
    plan: Projection,
    snapshot: dict[str, Any],
    *,
    cached_workspace: dict[str, Any],
    task_state_budget: int | None,
) -> tuple[list[Message], dict[str, Any]]:
    """Route A: single consolidated Knowledge Graph workspace frozen between checkpoints."""
    if plan.evicted_steps == 0:
        return list(plan.retained), {
            "context_mode": "bcg_compaction",
            "compaction_route": "graph_workspace",
            "retained_indices": plan.retained_indices,
            "evicted_steps": 0,
            "selected_node_ids": [],
            "selected_relation_ids": [],
            "graph_chars": 0,
            "compacted_messages": [],
            "task_state_message": None,
            "task_state": {"available": True, "injected": False, "scope": "full_graph", "chars": 0},
        }

    # Reuse the exact frozen workspace string while checkpoint (evicted_steps) hasn't changed!
    if cached_workspace.get("checkpoint") == plan.evicted_steps and cached_workspace.get("content"):
        ws_text = cached_workspace["content"]
        nids = cached_workspace["node_ids"]
        rids = cached_workspace["relation_ids"]
        tids = cached_workspace["task_ids"]
    else:
        ws_text, nids, rids, tids = _render_structured_graph_workspace(
            snapshot, task_state_budget=task_state_budget,
        )
        cached_workspace.update(
            checkpoint=plan.evicted_steps,
            content=ws_text,
            node_ids=nids,
            relation_ids=rids,
            task_ids=tids,
        )

    ws_msg: Message = {"role": "user", "content": ws_text}
    result = _assemble_with_prefix_and_tail(messages, plan, {}, ws_msg, place_state_after_graph=False)
    compacted_entry = [{
        "agent_step": plan.evicted_steps,
        "original_message_index": plan.evicted_step_message_indices[-1],
        "graph_turn_ids": [i + 1 for idxs in plan.evicted_step_turn_indices for i in idxs],
        "role": "user",
        "content": ws_text,
        "node_ids": nids,
        "relation_ids": rids,
    }]
    return result, {
        "context_mode": "bcg_compaction",
        "compaction_route": "graph_workspace",
        "workspace_checkpoint_step": plan.evicted_steps,
        "retained_indices": plan.retained_indices,
        "evicted_steps": plan.evicted_steps,
        "selected_node_ids": nids,
        "selected_relation_ids": rids,
        "graph_chars": len(ws_text),
        "compacted_messages": compacted_entry,
        "task_state_message": ws_msg,
        "task_state": {
            "available": True,
            "injected": True,
            "scope": "full_graph",
            "placement": "unified_workspace",
            "task_ids": tids,
            "source_node_ids": nids,
            "relation_ids": rids,
            "chars": len(ws_text),
        },
    }


# =====================================================================
# Route B: Graph-Conditioned Subgraph Retrieval + Synthesis Expansion
# =====================================================================

def _should_use_synthesis_view(
    snapshot: dict[str, Any],
    plan: Projection,
    nodes: dict[int, dict[str, Any]],
) -> bool:
    """Expand from focused exploration subgraph to full evidence graph when ready to synthesize."""
    state = snapshot.get("task_state") or {}
    org = state.get("organized") if isinstance(state.get("organized"), dict) else {}
    if org.get("ready_to_write") is True:
        return True
    delivs = [d for d in (org.get("deliverables") or ()) if isinstance(d, dict)]
    if delivs and plan.evicted_steps >= 8:
        addressed = sum(1 for d in delivs if d.get("status") in {"covered", "partial", "blocked"})
        if addressed == len(delivs) or (plan.evicted_steps >= 12 and addressed * 2 >= len(delivs)):
            return True
    # Approaching search budget ceiling -> give full evidence graph so final synthesis is complete.
    search_calls = sum(
        1 for n in nodes.values()
        if n.get("extraction_method") == "rule_tool_call" and n.get("tool_name") == "web_search"
    )
    return search_calls >= 30


def project_subgraph_retrieval(
    messages: list[Message],
    plan: Projection,
    snapshot: dict[str, Any],
    *,
    cached_subgraph: dict[str, Any] | None = None,
    task_state_budget: int | None,
    hops: int = 2,
) -> tuple[list[Message], dict[str, Any]]:
    """Route B: k-hop task/entity subgraph during exploration; full evidence graph during synthesis."""
    if plan.evicted_steps == 0:
        return list(plan.retained), {
            "context_mode": "bcg_compaction",
            "compaction_route": "subgraph_retrieval",
            "retrieval_phase": "raw_only",
            "retained_indices": plan.retained_indices,
            "evicted_steps": 0,
            "selected_node_ids": [],
            "selected_relation_ids": [],
            "graph_chars": 0,
            "compacted_messages": [],
            "task_state_message": None,
            "task_state": {"available": True, "injected": False, "scope": "full_graph", "chars": 0},
        }

    nodes = _nodes(snapshot)
    state = snapshot.get("task_state")
    if not isinstance(state, dict) or state.get("version") not in READABLE_VERSIONS:
        state = build_task_state(snapshot)
        snapshot = {**snapshot, "task_state": state}

    synthesis_mode = _should_use_synthesis_view(snapshot, plan, nodes)
    phase = "synthesis_full_evidence" if synthesis_mode else "exploration_subgraph"
    # Reuse frozen checkpoint subgraph & TSG between checkpoints (unless phase upgrades to synthesis!)
    if (
        cached_subgraph is not None
        and cached_subgraph.get("checkpoint") == plan.evicted_steps
        and cached_subgraph.get("phase") == phase
        and cached_subgraph.get("subgraph_text")
    ):
        subgraph_text = cached_subgraph["subgraph_text"]
        selected_ids = cached_subgraph["selected_ids"]
        rel_ids = cached_subgraph["rel_ids"]
        hidden_count = cached_subgraph["hidden_count"]
        task_msg = cached_subgraph["task_msg"]
        task_text = cached_subgraph["task_text"]
        task_nodes = cached_subgraph["task_nodes"]
        task_edges = cached_subgraph["task_edges"]
        task_ids = cached_subgraph["task_ids"]
        sub_pos = plan.evicted_step_message_indices[-1]
        replacements: dict[int, Message] = {sub_pos: {"role": "user", "content": subgraph_text}}
        result = _assemble_with_prefix_and_tail(messages, plan, replacements, task_msg)
        compacted_entry = [{
            "agent_step": plan.evicted_steps,
            "original_message_index": sub_pos,
            "graph_turn_ids": [i + 1 for idxs in plan.evicted_step_turn_indices for i in idxs],
            "role": "user",
            "content": subgraph_text,
            "node_ids": selected_ids,
            "relation_ids": rel_ids,
        }]
        return result, {
            "context_mode": "bcg_compaction",
            "compaction_route": "subgraph_retrieval",
            "retrieval_phase": phase,
            "hidden_evidence_count": hidden_count,
            "retained_indices": plan.retained_indices,
            "evicted_steps": plan.evicted_steps,
            "selected_node_ids": selected_ids,
            "selected_relation_ids": rel_ids,
            "graph_chars": len(subgraph_text),
            "compacted_messages": compacted_entry,
            "task_state_message": task_msg,
            "task_state": {
                "available": True,
                "injected": task_msg is not None,
                "scope": "full_graph",
                "placement": "after_graph_before_raw",
                "task_ids": task_ids,
                "source_node_ids": task_nodes,
                "relation_ids": task_edges,
                "chars": len(task_text),
            },
        }
    eligible_facts = _dedup_node_ids([nid for nid, n in nodes.items() if is_eligible_finding_node(n)], nodes)
    eligible_set = set(eligible_facts)

    if synthesis_mode:
        selected_ids = list(eligible_facts[-110:])
        phase = "synthesis_full_evidence"
    else:
        phase = "exploration_subgraph"
        # 1. Build seed set from: active tasks, open gaps, latest evicted step, and query token/entity overlap!
        owners = step_window_selection(snapshot, plan, "all")[1]
        latest_step_idx = plan.evicted_steps - 1
        seeds: set[int] = {nid for nid, sidx in owners.items() if sidx == latest_step_idx and nid in nodes}
        for t in state.get("nodes", ()):
            if t.get("status") not in {"reported_complete", "cancelled"} and type(t.get("belief_id")) is int:
                seeds.add(t["belief_id"])
                seeds.update(i for i in t.get("open_gap_ids", ()) if i in nodes)
        # Match salient entities & tokens from the current focus (plan.query = latest retained interaction text!)
        focus_tokens = _node_tokens(plan.query or "")
        for nid in eligible_facts:
            ents = [str(e).lower() for e in (nodes[nid].get("entities") or ()) if isinstance(e, str)]
            ntoks = _node_tokens(_clean_text(nodes[nid]))
            if any(len(e) >= 3 and e in (plan.query or "").lower() for e in ents) or len(focus_tokens & ntoks) >= 2:
                seeds.add(nid)

        # 2. Expand k hops over real graph edges + bounded entity co-occurrence links
        adj: dict[int, set[int]] = {nid: set() for nid in nodes}
        for e in _relations_between(snapshot, set(nodes)):
            adj[e["from_id"]].add(e["to_id"])
            adj[e["to_id"]].add(e["from_id"])
        # Entity co-occurrence bridges (ignore overly generic hub entities > 18 nodes)
        by_ent: dict[str, list[int]] = {}
        for nid in eligible_facts:
            for ent in nodes[nid].get("entities") or ():
                if isinstance(ent, str) and len(ent.strip()) >= 3:
                    by_ent.setdefault(ent.strip().lower(), []).append(nid)
        for ent_nids in by_ent.values():
            if 2 <= len(ent_nids) <= 16:
                for a in ent_nids:
                    adj[a].update(b for b in ent_nids if b != a)

        visited = set(seeds)
        q = deque((s, 0) for s in sorted(seeds))
        while q:
            cur, dist = q.popleft()
            if dist >= hops:
                continue
            for nb in sorted(adj.get(cur, ())):
                if nb not in visited:
                    visited.add(nb)
                    q.append((nb, dist + 1))

        # Keep eligible factual evidence/conclusions inside the reachable subgraph (plus top recent facts fallback)
        selected_ids = sorted(visited & eligible_set)
        if len(selected_ids) < 12:
            selected_ids = sorted(set(selected_ids) | set(eligible_facts[-18:]))
        elif len(selected_ids) > 55:
            # Score by direct seed match + conclusion role + recency
            selected_ids = sorted(
                sorted(
                    selected_ids,
                    key=lambda i: (i in seeds, nodes[i].get("task_role") == "conclusion", i),
                )[-55:]
            )

    selected_set = set(selected_ids)
    rels = [
        e for e in _relations_between(snapshot, selected_set)
        if nodes[e["from_id"]].get("extraction_method") != "rule_tool_call"
        and nodes[e["to_id"]].get("extraction_method") != "rule_tool_call"
    ]
    hidden_count = max(0, len(eligible_facts) - len(selected_ids))

    header = (
        "## Full Consolidated Evidence Graph (synthesis view — all deduplicated verified facts & URLs)"
        if synthesis_mode else
        f"## Active Subgraph ({len(selected_ids)} relevant facts via {hops}-hop task/entity topology; "
        f"{hidden_count} additional background facts remain stored in full graph & expand automatically for synthesis)"
    )
    lines = ["<belief_graph>", header]
    for nid in selected_ids:
        role_tag = str(nodes[nid].get("task_role") or "evidence")
        lines.append(f"- [B{nid}] ({role_tag}) {_clean_text(nodes[nid])}")
    if rels:
        lines.append("")
        lines.append("### Relations")
        for e in rels[-20:]:
            reason = f": {escape(str(e.get('reason') or '')[:100], quote=False)}" if e.get("reason") else ""
            lines.append(f"- [B{e['from_id']}] {e['type']} [B{e['to_id']}]{reason}")
    lines.append("</belief_graph>")
    subgraph_text = "\n".join(lines)

    task_text, task_nodes, task_edges, task_ids = _ensure_task_state_text(
        snapshot, task_state_budget, already_visible_node_ids=selected_ids,
    )
    task_msg: Message | None = (
        {"role": "user", "content": "<task_state>\n" + task_text + "\n</task_state>"} if task_text else None
    )
    if cached_subgraph is not None:
        cached_subgraph.update(
            checkpoint=plan.evicted_steps,
            phase=phase,
            subgraph_text=subgraph_text,
            selected_ids=selected_ids,
            rel_ids=[e["id"] for e in rels],
            hidden_count=hidden_count,
            task_msg=task_msg,
            task_text=task_text,
            task_nodes=task_nodes,
            task_edges=task_edges,
            task_ids=task_ids,
        )
    sub_pos = plan.evicted_step_message_indices[-1]
    replacements: dict[int, Message] = {sub_pos: {"role": "user", "content": subgraph_text}}
    result = _assemble_with_prefix_and_tail(messages, plan, replacements, task_msg)
    compacted_entry = [{
        "agent_step": plan.evicted_steps,
        "original_message_index": sub_pos,
        "graph_turn_ids": [i + 1 for idxs in plan.evicted_step_turn_indices for i in idxs],
        "role": "user",
        "content": subgraph_text,
        "node_ids": selected_ids,
        "relation_ids": [e["id"] for e in rels],
    }]
    return result, {
        "context_mode": "bcg_compaction",
        "compaction_route": "subgraph_retrieval",
        "retrieval_phase": phase,
        "hidden_evidence_count": hidden_count,
        "retained_indices": plan.retained_indices,
        "evicted_steps": plan.evicted_steps,
        "selected_node_ids": selected_ids,
        "selected_relation_ids": [e["id"] for e in rels],
        "graph_chars": len(subgraph_text),
        "compacted_messages": compacted_entry,
        "task_state_message": task_msg,
        "task_state": {
            "available": True,
            "injected": task_msg is not None,
            "scope": "full_graph",
            "placement": "after_graph_before_raw",
            "task_ids": task_ids,
            "source_node_ids": task_nodes,
            "relation_ids": task_edges,
            "chars": len(task_text),
        },
    }
