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

import re
from collections import Counter, deque
from collections.abc import Collection
from html import escape
from typing import Any

from agent_core.tokens import estimate_message_tokens, estimate_text_tokens

from bcg.construct.unified.task_state import (
    READABLE_VERSIONS,
    build_task_state,
    is_eligible_finding_node,
    render_task_state,
)
from frontier_agent.core.messages import Message

from .client import GraphError
from .messages import Projection, has_explicit_user_provenance, is_human_user_message
from .recent import step_window_selection
from .rendering import _nodes, _v1_action, _v1_blocked_result, render_v1_block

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
        # Drop purely procedural Thought chatter (plan/progress) and failed/empty tool stubs.
        if n.get("role") == "assistant" and not _v1_action(n) and n.get("task_role") in {"plan", "progress"}:
            continue
        if n.get("role") == "tool":
            if _v1_blocked_result(n):
                continue
            raw_b = str(n.get("belief") or n.get("decision") or "")
            if _FAILED_TOOL_STUB_RE.search(raw_b):
                continue
            # Cache-safe cross-step duplicate pruning: only skip a repeated finding when it
            # matches an already-frozen earlier finding, carries no new cached source, and is
            # not involved in any contradiction.
            if prior_finding_sigs is not None and nid not in contradiction_nids:
                sid = _node_source_id(n)
                is_new_source = bool(sid) and (prior_source_ids is None or sid not in prior_source_ids)
                if not is_new_source:
                    sig = _node_tokens(_clean_text(n))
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

    prior_finding_sigs: list[set[str]] = []
    prior_source_ids: set[str] = set()

    def _record_prior(nids: Collection[int]) -> None:
        for nid in nids:
            n = nodes.get(nid)
            if not n or n.get("role") != "tool":
                continue
            sig = _node_tokens(_clean_text(n))
            if len(sig) >= 5:
                prior_finding_sigs.append(sig)
            sid = _node_source_id(n)
            if sid:
                prior_source_ids.add(sid)

    for prev_step in sorted(frozen_blocks):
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
                prior_finding_sigs=prior_finding_sigs,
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

def resolve_semantic_targeted_steps(
    messages: list[Message],
    snapshot: dict[str, Any],
    *,
    current_compacted: Collection[int],
    frozen_blocks: dict[int, dict[str, Any]],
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
        archived_toks = 0
        for s in comp_set:
            blk = frozen_blocks.get(s)
            archived_toks += (estimate_text_tokens(blk["content"]) + 12) if blk else 260
        extra = max(1600, int(overhead_tokens)) if (comp_set or has_state_overhead) else eff_overhead
        return retained_toks + archived_toks + extra

    safety_valve_added: list[int] = []
    est_tokens = _estimate(compacted) if (input_limit > 0 or force_fold_excess_tokens > 0) and total_steps >= 2 else 0
    need_safety = (
        total_steps >= 2
        and (
            (input_limit > 0 and est_tokens > int(input_limit * 0.94))
            or force_fold_excess_tokens > 0
        )
    )
    if need_safety:
        if force_fold_excess_tokens > 0:
            hard_fit_target = max(0, est_tokens - int(force_fold_excess_tokens))
            if input_limit > 0:
                hard_fit_target = min(hard_fit_target, int(input_limit * 0.84))
            deep_non_tail_target = (
                min(hard_fit_target, int(input_limit * 0.60))
                if input_limit > 0
                else hard_fit_target
            )
        else:
            hard_fit_target = int(input_limit * 0.78)
            deep_non_tail_target = int(input_limit * 0.60)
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
            if s >= protected_tail_floor and est_tokens <= hard_fit_target:
                break
            compacted.add(s)
            safety_valve_added.append(s)
            est_tokens = _estimate(compacted)
            step_target = deep_non_tail_target if s < protected_tail_floor else hard_fit_target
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


def project_semantic_targeted(
    messages: list[Message],
    plan: Projection,
    snapshot: dict[str, Any],
    *,
    frozen_blocks: dict[int, dict[str, Any]],
    cached_task_msg: dict[str, Any],
    task_state_budget: int | None,
    omit_through: int = 0,
    decision_meta: dict[str, Any] | None = None,
    step_block_style: str = "v1",
    route_name: str = "semantic_targeted",
) -> tuple[list[Message], dict[str, Any]]:
    """Route T: replace TSG-selected (possibly non-contiguous) steps in-place with immutable blocks.

    Untouched hot steps remain verbatim at their original chronological indices so early
    raw turns stay KV-cached across batches. ``<task_state>`` is decoupled from compaction:
    whenever task-state guidance is available (even before the first compaction or on ``hold``
    turns), it is freshly rendered and appended as a transient trailing message right before
    the agent's next decision so the entire preceding history prefix stays KV-cacheable.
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
    # blocks OR verbatim in uncompacted raw steps; only genuinely omitted steps resurface.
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
