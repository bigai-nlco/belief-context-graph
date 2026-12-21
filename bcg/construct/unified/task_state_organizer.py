"""Grounded LLM Reasoning & Synthesis Advisor (TSG Organizer) for Unified BCG.

Inspects the structured BCG candidate pool anchored to real ``[Bn]`` belief IDs
(carrying propagated confidence tiers, source authority, independent source
counts, and conflict taint chains), ``[Rn]`` conflict edges, ``Sx`` cached
sources, and ``ROOT`` (the original user request), then emits a compact
validated JSON overlay:
  * deliverable checklist mapped to supporting ``[Bn]`` IDs (``strong`` /
    ``partial`` / ``contested`` / ``missing`` / ``blocked``),
  * ``verify_finding_ids`` (0–3 genuinely low-confidence or conflict-tainted
    claims worth checking; untainted high-confidence nodes are excluded),
  * ``backbone_finding_ids`` (0–8 high-value reasoning anchors for synthesis),
  * constructive tactical/synthesis ``focus``,
  * ``resolved_conflict_ids`` retiring contradictions settled by newer evidence,
  * optional autonomous ``memory_action`` (``hold`` vs batched ``compact``).

Every output ID is verified against the candidate snapshot; invalid IDs are
dropped and malformed responses fall back cleanly without failing the turn.
"""
from __future__ import annotations

import contextlib
import inspect
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Collection
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from . import llm
from .extract import _extraction_token_limit
from .task_state import (
    _ATTEMPT_FAILURE_RE,
    _INVENTORY_WORDS,
    _TOOL_BLOCKED_RE,
    _TOOL_FAILED_RE,
    READABLE_VERSIONS,
    _call_target,
    _display,
    _distinct,
    _task_node_view,
    _turn,
    build_task_state,
    collect_cached_sources,
    collect_failed_attempts,
    collect_substantive_conflicts,
    compute_epistemic_signals,
    is_eligible_finding_node,
)

DEFAULT_ORGANIZER_CONFIG: dict[str, Any] = {
    "enabled": False,
    "min_turns": 4,
    "interval_turns": 4,
    "max_output_tokens": 3584,
    "reasoning_effort": None,
    "trigger_mode": "periodic",
    "memory_control": False,
    "context_limit_tokens": 0,
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S | re.I)
_BREF_RE = re.compile(r"\[B(\d+)\]")
_RREF_RE = re.compile(r"\[?R(\d+)\]?")
_INLINE_SRC_URL_RE = re.compile(r"\[(S[1-9]\d*)\s+https?://[^\]]*\]?")


def _node_host_and_sid(node: dict[str, Any]) -> tuple[str, str]:
    host = str(node.get("source_host") or "").strip().lower()
    sid = str(node.get("source_id") or "").strip()
    if not re.match(r"^S[1-9]\d*$", sid):
        sid = ""
    sc = node.get("source_cache")
    if isinstance(sc, dict):
        if not sid:
            raw_sid = str(sc.get("source_id") or "").strip()
            if re.match(r"^S[1-9]\d*$", raw_sid):
                sid = raw_sid
        if not host and sc.get("url"):
            try:
                host = (urlsplit(str(sc["url"])).hostname or "").lower()
            except ValueError:
                host = ""
    if not host and node.get("source_url"):
        try:
            host = (urlsplit(str(node["source_url"])).hostname or "").lower()
        except ValueError:
            host = ""
    if host.startswith("www."):
        host = host[4:]
    return host, sid
_REUSE_NOTE_RE = re.compile(r"^\[(?:reuses_source|same_source):(S\d{1,3})\]", re.I)
# Never drop findings carrying concrete downloadable file/URL/source-index leads unless superseded.
_CONCRETE_LEAD_RE = re.compile(
    r"https?://|\bS\d{1,3}(?:\.txt)?\b|\.(?:csv|xlsx?|tsv|zip|parquet)\b|fredgraph|raw\.githubusercontent",
    re.I,
)


def normalize_organizer_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULT_ORGANIZER_CONFIG)
    if not isinstance(raw, dict):
        return cfg
    if "enabled" in raw:
        if type(raw["enabled"]) is not bool:
            raise ValueError("pipeline.task_state.organizer.enabled must be a boolean")
        cfg["enabled"] = raw["enabled"]
    if raw.get("min_turns") is not None:
        cfg["min_turns"] = max(1, int(raw["min_turns"]))
    if raw.get("interval_turns") is not None:
        cfg["interval_turns"] = max(1, int(raw["interval_turns"]))
    if raw.get("max_output_tokens") is not None:
        cfg["max_output_tokens"] = max(256, int(raw["max_output_tokens"]))
    if raw.get("reasoning_effort") is not None:
        cfg["reasoning_effort"] = llm.resolve_reasoning_effort("", str(raw["reasoning_effort"]))
    if raw.get("trigger_mode") is not None:
        mode = str(raw["trigger_mode"]).strip().lower()
        if mode not in {"periodic", "event"}:
            raise ValueError("pipeline.task_state.organizer.trigger_mode must be 'periodic' or 'event'")
        cfg["trigger_mode"] = mode
    if "memory_control" in raw:
        if type(raw["memory_control"]) is not bool:
            raise ValueError("pipeline.task_state.organizer.memory_control must be a boolean")
        cfg["memory_control"] = raw["memory_control"]
    if raw.get("context_limit_tokens") is not None:
        cfg["context_limit_tokens"] = max(0, int(raw["context_limit_tokens"]))
    for key in ("model", "base_url", "api_key_env"):
        if isinstance(raw.get(key), str) and raw[key].strip():
            cfg[key] = raw[key].strip()
    if raw.get("max_tokens") is not None:
        cfg["max_tokens"] = max(1, int(raw["max_tokens"]))
    if raw.get("temperature") is not None:
        cfg["temperature"] = float(raw["temperature"])
    return cfg


def resolve_organizer_endpoint(
    organizer_cfg: dict[str, Any],
    *,
    fallback_client: Any,
    fallback_model: str,
    fallback_max_tokens: int | None,
    cached_client: Any = None,
) -> tuple[Any, str, int | None, Any]:
    """Return `(client, model, max_tokens, client_to_cache)` for the TSG organizer."""
    custom_url = organizer_cfg.get("base_url")
    custom_model = organizer_cfg.get("model")
    if not custom_url or not custom_model:
        return (
            fallback_client,
            custom_model or fallback_model,
            organizer_cfg.get("max_tokens", fallback_max_tokens),
            cached_client,
        )
    if cached_client is None and fallback_client is not None:
        route_cfg: dict[str, Any] = {
            "base_url": custom_url,
            "model": custom_model,
        }
        if organizer_cfg.get("api_key_env"):
            route_cfg["api_key_env"] = organizer_cfg["api_key_env"]
        if organizer_cfg.get("temperature") is not None:
            route_cfg["temperature"] = organizer_cfg["temperature"]
        llm._resolve_config_api_key(
            route_cfg,
            default_env="OPENAI_API_KEY",
            config_path="pipeline.task_state.organizer",
        )
        cached_client = llm.make_client(route_cfg)
    return (
        cached_client if cached_client is not None else fallback_client,
        custom_model,
        organizer_cfg.get("max_tokens", fallback_max_tokens),
        cached_client,
    )


def _map_turns_to_steps(
    nodes: dict[int, dict[str, Any]],
    trajectory: list[dict[str, Any]] | None,
) -> tuple[dict[int, int], dict[int, list[int]], dict[int, int]]:
    """Map raw turn indices to 1-based Agent step numbers and raw character counts."""
    turn_to_step: dict[int, int] = {}
    step_turn_ids: dict[int, list[int]] = {}
    step_raw_chars: dict[int, int] = {}

    if trajectory:
        step = 0
        for flat_idx, entry in enumerate(trajectory):
            role = str(entry.get("role") or "").strip().lower()
            content = str(entry.get("content") or "")
            if role == "assistant" and content.strip():
                step += 1
                step_turn_ids[step] = [flat_idx]
                step_raw_chars[step] = len(content)
                turn_to_step[flat_idx] = step
            elif role in {"tool", "function"} and step > 0:
                step_turn_ids[step].append(flat_idx)
                step_raw_chars[step] = step_raw_chars.get(step, 0) + len(content)
                turn_to_step[flat_idx] = step
        return turn_to_step, step_turn_ids, step_raw_chars

    turns_by_idx: dict[int, list[dict[str, Any]]] = {}
    for n in nodes.values():
        t = _turn(n)
        if t is not None:
            turns_by_idx.setdefault(t, []).append(n)
    step = 0
    for tidx in sorted(turns_by_idx):
        t_nodes = turns_by_idx[tidx]
        roles = {str(n.get("role") or "").lower() for n in t_nodes}
        chars = sum(len(str(n.get("belief") or n.get("decision") or "")) for n in t_nodes)
        if "assistant" in roles:
            step += 1
            step_turn_ids[step] = [tidx]
            step_raw_chars[step] = chars
            turn_to_step[tidx] = step
        elif "tool" in roles and step > 0:
            step_turn_ids[step].append(tidx)
            step_raw_chars[step] = step_raw_chars.get(step, 0) + chars
            turn_to_step[tidx] = step
    return turn_to_step, step_turn_ids, step_raw_chars


def _collect_step_profiles(
    snapshot: dict[str, Any],
    nodes: dict[int, dict[str, Any]],
    *,
    eligible_finding_ids: set[int],
    closed_gap_sources: set[int],
    unresolved_conflicts: list[dict[str, Any]] | None = None,
    trajectory: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Build deterministic per-step profiles from BCG nodes, edges, and raw turn lengths."""
    turn_to_step, step_turn_ids, step_raw_chars = _map_turns_to_steps(nodes, trajectory)
    if not step_turn_ids:
        return [], {}

    node_step: dict[int, int] = {}
    step_nodes: dict[int, list[dict[str, Any]]] = {s: [] for s in step_turn_ids}
    for nid, n in sorted(nodes.items()):
        t = _turn(n)
        if t is not None and t in turn_to_step:
            s = turn_to_step[t]
            node_step[nid] = s
            step_nodes[s].append(n)

    reused_by: dict[int, set[int]] = {s: set() for s in step_turn_ids}
    reused_sources: dict[int, set[str]] = {s: set() for s in step_turn_ids}
    contradiction_steps: set[int] = set()
    if unresolved_conflicts is not None:
        for c in unresolved_conflicts:
            fid, tid = c.get("from_id"), c.get("to_id")
            if fid in node_step:
                contradiction_steps.add(node_step[fid])
            if tid in node_step:
                contradiction_steps.add(node_step[tid])
    for edge in snapshot.get("relations") or ():
        if not isinstance(edge, dict):
            continue
        fid, tid = edge.get("from_id"), edge.get("to_id")
        if fid not in node_step or tid not in node_step:
            continue
        fs, ts = node_step[fid], node_step[tid]
        etype = edge.get("type")
        if etype == "contradicts":
            if unresolved_conflicts is None:
                contradiction_steps.add(fs)
                contradiction_steps.add(ts)
            continue
        if fs > ts and etype in {"depends_on", "supplements"}:
            reused_by[ts].add(fs)
            note = str(edge.get("note") or "")
            m = _REUSE_NOTE_RE.match(note)
            if m:
                reused_sources[fs].add(m.group(1).upper())

    profiles: list[dict[str, Any]] = []
    for s in sorted(step_turn_ids):
        snodes = step_nodes.get(s, [])
        tool_counts: Counter[str] = Counter()
        fact_ids: list[int] = []
        created_sids: set[str] = set()
        step_entities: list[str] = []
        seen_ent: set[str] = set()
        step_tasks: set[int] = set()
        tool_result_nodes = 0
        bad_tool_results = 0
        has_conclusion = False
        has_closure = False
        max_nid = -1

        for n in snodes:
            nid = n["id"]
            if nid > max_nid:
                max_nid = nid
            if n.get("extraction_method") == "rule_tool_call":
                tool_counts[str(n.get("tool_name") or "tool")] += 1
                args = n.get("tool_arguments")
                if isinstance(args, dict) and isinstance(args.get("source_id"), str) and args["source_id"].strip():
                    reused_sources[s].add(args["source_id"].strip().upper())
                continue
            if nid in eligible_finding_ids:
                fact_ids.append(nid)
            if n.get("task_role") == "conclusion":
                has_conclusion = True
            if (
                n.get("task_role") == "progress"
                and n.get("task_status") in {"reported_complete", "cancelled", "blocked"}
            ) or nid in closed_gap_sources:
                has_closure = True
            sc = n.get("source_cache")
            if isinstance(sc, dict) and isinstance(sc.get("source_id"), str) and sc["source_id"].strip():
                created_sids.add(sc["source_id"].strip().upper())
            if n.get("role") == "tool":
                tool_result_nodes += 1
                raw_b = str(n.get("belief") or "")
                if (
                    _TOOL_BLOCKED_RE.search(raw_b)
                    or _TOOL_FAILED_RE.search(raw_b)
                    or _ATTEMPT_FAILURE_RE.search(raw_b)
                    or "returned no results" in raw_b.lower()
                    or "[tool call skipped]" in raw_b.lower()
                ):
                    bad_tool_results += 1
            for tid in n.get("task_ids") or ():
                if type(tid) is int:
                    step_tasks.add(tid)
            if n.get("task_role") == "task":
                step_tasks.add(nid)
            for ent in n.get("entities") or ():
                if isinstance(ent, str):
                    ek = ent.strip().lower()
                    if len(ek) >= 3 and ek not in seen_ent:
                        seen_ent.add(ek)
                        step_entities.append(ek)
                        if len(step_entities) >= 8:
                            break

        reused_list = sorted(reused_by.get(s, ()))
        is_dead_end = bool(tool_counts) and not fact_ids and (
            (tool_result_nodes > 0 and bad_tool_results == tool_result_nodes) or tool_result_nodes == 0
        )
        est_tok = max(60, step_raw_chars.get(s, 0) // 4 + 16)
        graph_chars = sum(
            len(str(n.get("belief") or n.get("decision") or ""))
            for n in snodes
            if n.get("extraction_method") != "rule_tool_call"
        )
        graph_tok = max(20, graph_chars // 4 + 8) if fact_ids else 20
        has_code_tool = any(t in {"run_python_code", "bash"} for t in tool_counts)
        has_deep_inspect = any(t in {"read_source", "find_in_source"} for t in tool_counts)
        is_pure_search = (
            bool(tool_counts)
            and not created_sids
            and not has_code_tool
            and all("search" in t for t in tool_counts)
        )
        # Mark DATA-DENSE for inline computations, targeted multi-thousand-token deep-inspection
        # passages/tables, or genuinely oversized raw pages (>=3.6K tok & >=8x graph), excluding search hit lists.
        is_data_dense = (not is_dead_end) and (not is_pure_search) and (
            (has_code_tool and est_tok >= 600 and est_tok >= int(2.5 * graph_tok))
            or (has_deep_inspect and est_tok >= 2400 and est_tok >= 5 * graph_tok and bool(fact_ids))
            or (est_tok >= 3600 and est_tok >= 8 * graph_tok and bool(fact_ids))
        )
        profiles.append({
            "step": s,
            "turn_ids": list(step_turn_ids[s]),
            "est_tokens": est_tok,
            "graph_tokens": graph_tok,
            "is_data_dense": is_data_dense,
            "tools": dict(sorted(tool_counts.items())),
            "fact_ids": sorted(fact_ids),
            "created_sources": sorted(created_sids),
            "reused_sources": sorted(reused_sources.get(s, ())),
            "reused_by_steps": reused_list,
            "last_reused_step": reused_list[-1] if reused_list else s,
            "is_dead_end": is_dead_end,
            "has_unresolved_contradiction": s in contradiction_steps,
            "entities": step_entities[:8],
            "task_ids": sorted(step_tasks),
            "max_node_id": max_nid,
            "has_conclusion": has_conclusion,
            "has_closure": has_closure,
        })
    return profiles, node_step


def collect_organizer_candidates(
    snapshot: dict[str, Any],
    *,
    trajectory: list[dict[str, Any]] | None = None,
    previous_organized: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the grounded `[Bn]` / `[Rn]` / `Sx` candidate pool from the full graph snapshot."""
    state = snapshot.get("task_state") or {}
    if state.get("version") not in READABLE_VERSIONS:
        state = build_task_state(snapshot)
    elif state.get("version") == 1:
        hops = state.get("max_hops", 3)
        state = build_task_state(snapshot, max_hops=hops if type(hops) is int and hops >= 0 else 3)

    nodes = _task_node_view(snapshot.get("nodes", []))
    edges = {r["id"]: r for r in snapshot.get("relations", []) if isinstance(r, dict) and type(r.get("id")) is int}
    max_node_id = max(nodes.keys(), default=-1)
    root = state.get("root") or {}
    tasks = {
        t["belief_id"]: t
        for t in state.get("nodes", [])
        if t.get("kind") == "task" and t.get("belief_id") in nodes
    }
    task_gap_ids = {i for t in tasks.values() for i in t.get("open_gap_ids", []) if i in nodes}
    global_gap_ids = {
        i for i in (*root.get("open_gap_ids", []), *state.get("unassigned_gap_ids", [])) if i in nodes
    }
    open_gaps = task_gap_ids | global_gap_ids
    failure_notes = {i for i in open_gaps if _ATTEMPT_FAILURE_RE.search(nodes[i].get("belief") or "")}
    for i, n in nodes.items():
        if (
            n.get("role") == "assistant"
            and _ATTEMPT_FAILURE_RE.search(n.get("belief") or "")
            and n["task_role"] in {"evidence", "conclusion", "progress", "other"}
        ):
            failure_notes.add(i)

    closed_gaps = {c.get("gap_id") for c in state.get("gap_closures", []) if isinstance(c, dict)}
    shown_header = set(tasks)
    if root.get("status_source_id") in nodes:
        shown_header.add(root["status_source_id"])

    raw_findings = [
        i
        for i, n in nodes.items()
        if i not in shown_header
        and i not in open_gaps
        and i not in failure_notes
        and (not n.get("gap_quote") or i in closed_gaps)
        and is_eligible_finding_node(n, _display(n))
    ]
    dedup_findings = _distinct(
        raw_findings,
        nodes,
        cover_threshold=0.72,
        jaccard_threshold=0.62,
        extra_stop=_INVENTORY_WORDS,
    )

    prev_as_of = -1
    prev_cited: set[int] = set()
    prev_resolved_conflicts: set[int] = set()
    if isinstance(previous_organized, dict):
        if type(previous_organized.get("as_of_node_id")) is int:
            prev_as_of = previous_organized["as_of_node_id"]
        for d in previous_organized.get("deliverables") or ():
            if isinstance(d, dict):
                prev_cited.update(i for i in (d.get("evidence_ids") or ()) if type(i) is int)
        for key in ("verify_finding_ids", "backbone_finding_ids"):
            prev_cited.update(i for i in (previous_organized.get(key) or ()) if type(i) is int)
        prev_resolved_conflicts = {
            i for i in (previous_organized.get("resolved_conflict_ids") or ()) if type(i) is int
        }

    conflicts = collect_substantive_conflicts(
        nodes,
        edges,
        resolved_conflict_ids=prev_resolved_conflicts,
    )
    epistemic, conflict_taints = compute_epistemic_signals(nodes, edges, conflicts)

    # Incremental-first bounded pool (64..128 slots): guarantee newly added findings and
    # conflict-tainted conclusions are never squeezed out, while preserving cited and multi-entity evidence.
    if len(dedup_findings) > 64:
        new_ids = [i for i in dedup_findings if i > prev_as_of][-36:]
        tainted_ids = [i for i in dedup_findings if epistemic.get(i, {}).get("tainted_by_conflicts")][-8:]
        keep_set = set(new_ids) | set(tainted_ids)
        remaining = max(0, 128 - len(keep_set))
        if remaining > 0:
            older = [i for i in dedup_findings if i not in keep_set]
            ranked_older = sorted(
                older,
                key=lambda i: (
                    i in prev_cited,
                    epistemic.get(i, {}).get("tier") == "high",
                    nodes[i]["task_role"] == "conclusion",
                    len(nodes[i].get("entities") or ()) >= 2,
                    bool(_CONCRETE_LEAD_RE.search(str(nodes[i].get("belief") or ""))),
                    nodes[i].get("role") == "tool",
                    i,
                ),
            )
            keep_set.update(ranked_older[-remaining:])
        dedup_findings = sorted(keep_set)

    cached_sources = collect_cached_sources(nodes, min_lines=10, max_items=24)
    cached_by_sid = {s["source_id"]: s for s in cached_sources}

    candidate_findings = []
    for i in dedup_findings:
        host_i, sid_i = _node_host_and_sid(nodes[i])
        cs_i = cached_by_sid.get(sid_i) if sid_i else None
        unread_i = bool(cs_i and cs_i.get("preview_truncated") and not cs_i.get("inspected"))
        candidate_findings.append(
            {
                "id": i,
                "turn": _turn(nodes[i]),
                "role": nodes[i]["task_role"],
                "source_role": nodes[i].get("role") or "assistant",
                "text": _display(nodes[i]),
                "is_new": i > prev_as_of,
                "has_concrete_lead": bool(_CONCRETE_LEAD_RE.search(str(nodes[i].get("belief") or ""))),
                "confidence": epistemic.get(i, {}).get("confidence"),
                "tier": epistemic.get(i, {}).get("tier", ""),
                "source_category": epistemic.get(i, {}).get("source_category", ""),
                "source_host": host_i,
                "source_id": sid_i,
                "source_unread": unread_i,
                "independent_sources": epistemic.get(i, {}).get("independent_sources", 0),
                "tainted_by_conflicts": epistemic.get(i, {}).get("tainted_by_conflicts", []),
            }
        )

    for c in conflicts:
        sf = epistemic.get(c["from_id"]) or {}
        st = epistemic.get(c["to_id"]) or {}
        c["from_confidence"] = sf.get("confidence")
        c["from_tier"] = sf.get("tier", "")
        c["from_source_category"] = sf.get("source_category", "")
        c["to_confidence"] = st.get("confidence")
        c["to_tier"] = st.get("tier", "")
        c["to_source_category"] = st.get("source_category", "")
        c["tainted_downstream_ids"] = conflict_taints.get(c["id"], [])

    failed_attempts, raw_attempt_ids = collect_failed_attempts(nodes, max_items=8, target_limit=180)

    all_tool_actions = [
        (i, n) for i, n in sorted(nodes.items()) if n.get("extraction_method") == "rule_tool_call"
    ]
    tool_counts = dict(Counter(str(n.get("tool_name") or "tool") for _, n in all_tool_actions))
    recent_actions: list[str] = []
    for aid, action in all_tool_actions[-8:]:
        tname = str(action.get("tool_name") or "tool")
        target = str(
            action.get("query") or action.get("url") or _call_target(str(action.get("belief") or ""))
        ).strip()
        recent_actions.append(f"[B{aid}] {tname}: {target[:140]}" if target else f"[B{aid}] {tname}")

    closed_gap_sources = {
        c["source_id"]
        for c in state.get("gap_closures", [])
        if isinstance(c, dict) and type(c.get("source_id")) is int
    }
    step_profiles, node_step = _collect_step_profiles(
        snapshot,
        nodes,
        eligible_finding_ids=set(raw_findings),
        closed_gap_sources=closed_gap_sources,
        unresolved_conflicts=conflicts,
        trajectory=trajectory,
    )
    for c in conflicts:
        c["steps"] = sorted({s for nid in (c["from_id"], c["to_id"]) if (s := node_step.get(nid)) is not None})

    return {
        "max_node_id": max_node_id,
        "all_node_ids": set(nodes.keys()),
        "all_evidence_ids": set(raw_findings),
        "candidate_findings": candidate_findings,
        "conflicts": conflicts,
        "cached_sources": cached_sources,
        "failed_attempts": failed_attempts,
        "raw_attempt_ids": raw_attempt_ids,
        "tool_counts": tool_counts,
        "total_tool_calls": len(all_tool_actions),
        "recent_actions": recent_actions,
        "step_profiles": step_profiles,
    }


def _summarize_working_memory(
    profiles: list[dict[str, Any]],
    *,
    previous_organized: dict[str, Any] | None,
    context_limit_tokens: int = 0,
    context_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a unified working-memory snapshot combining BCG step profiles and client telemetry."""
    latest_step = profiles[-1]["step"] if profiles else 0
    prev_ma = (previous_organized or {}).get("memory_action") if isinstance(previous_organized, dict) else None
    prev_compacted = {
        s for s in (prev_ma.get("compacted_step_ids") or ())
        if type(s) is int and 1 <= s < latest_step
    } if isinstance(prev_ma, dict) else set()

    cs = context_state if isinstance(context_state, dict) else {}
    client_compacted = {
        s for s in (cs.get("compacted_step_ids") or ())
        if type(s) is int and 1 <= s < latest_step
    }
    compacted_set = prev_compacted | client_compacted
    raw_steps = [p for p in profiles if p["step"] not in compacted_set]

    # Prefix-cache invalidation scope: folding step s forces all later raw steps to re-prefill.
    downstream_raw: dict[int, int] = {}
    running_after = 0
    for p in reversed(raw_steps):
        downstream_raw[p["step"]] = running_after
        running_after += int(p.get("est_tokens") or 0)

    raw_tokens = sum(int(p.get("est_tokens") or 0) for p in raw_steps)
    protected_tail_floor = max(1, latest_step - 2)
    recent_conflict_floor = max(protected_tail_floor, latest_step - 4)
    eligible_sweep_steps = [
        p for p in raw_steps
        if p["step"] < protected_tail_floor
        and not (bool(p.get("has_unresolved_contradiction")) and p["step"] >= recent_conflict_floor)
    ]
    eligible_sweep_save_tokens = sum(
        max(0, int(p.get("est_tokens") or 0) - int(p.get("graph_tokens") or 20))
        for p in eligible_sweep_steps
    )
    cold_steps = [
        p for p in eligible_sweep_steps
        if not p.get("has_unresolved_contradiction")
        and (
            bool(p.get("is_dead_end"))
            or not (
                (p.get("reused_by_steps") or [])
                and int(p["reused_by_steps"][-1]) >= max(1, latest_step - 2)
            )
        )
    ]
    cold_tokens = sum(int(p.get("est_tokens") or 0) for p in cold_steps)
    # Steps backed by persistent /sources/Sx.txt caches remain recoverable after folding,
    # so only un-cached DATA-DENSE steps (e.g., inline computation outputs) incur irrecoverable loss.
    low_loss_cold_steps = [
        p for p in cold_steps
        if not p.get("is_data_dense") or bool(p.get("created_sources"))
    ]
    low_loss_save_tokens = sum(
        max(0, int(p.get("est_tokens") or 0) - int(p.get("graph_tokens") or 20))
        for p in low_loss_cold_steps
    )
    dense_cold_steps = [
        p for p in cold_steps
        if p.get("is_data_dense") and not bool(p.get("created_sources"))
    ]
    dense_save_tokens = sum(
        max(0, int(p.get("est_tokens") or 0) - int(p.get("graph_tokens") or 20))
        for p in dense_cold_steps
    )

    limit_tokens = int(cs.get("input_limit_tokens") or context_limit_tokens or 0)
    if type(cs.get("current_tokens")) is int and cs["current_tokens"] > 0:
        current_tokens = int(cs["current_tokens"])
        telemetry_source = "client"
    else:
        current_tokens = 1600 + len(compacted_set) * 260 + raw_tokens
        telemetry_source = "estimated"

    if type(cs.get("recent_step_tokens")) is int and cs["recent_step_tokens"] > 0:
        recent_step_tokens = int(cs["recent_step_tokens"])
    else:
        recent_samples = [int(p.get("est_tokens") or 0) for p in profiles[-3:] if int(p.get("est_tokens") or 0) > 0]
        recent_step_tokens = max(500, round(sum(recent_samples) / len(recent_samples))) if recent_samples else 2000

    if type(cs.get("median_step_tokens")) is int and cs["median_step_tokens"] > 0:
        median_step_tokens = int(cs["median_step_tokens"])
    else:
        all_samples = sorted(int(p.get("est_tokens") or 0) for p in profiles if int(p.get("est_tokens") or 0) > 0)
        median_step_tokens = max(500, all_samples[len(all_samples) // 2]) if all_samples else recent_step_tokens

    remaining_tokens = max(0, limit_tokens - current_tokens) if limit_tokens > 0 else 0
    hs_raw = cs.get("headroom_steps")
    if limit_tokens > 0 and isinstance(hs_raw, (int, float)) and not isinstance(hs_raw, bool) and hs_raw >= 0:
        headroom_steps: float | None = round(float(hs_raw), 1)
    elif limit_tokens > 0:
        eff_pace = max(
            500,
            round(0.55 * median_step_tokens + 0.45 * min(recent_step_tokens, round(2.2 * median_step_tokens))),
        )
        headroom_steps = round(remaining_tokens / eff_pace, 1)
    else:
        headroom_steps = None

    ths_raw = cs.get("typical_headroom_steps")
    if limit_tokens > 0 and isinstance(ths_raw, (int, float)) and not isinstance(ths_raw, bool) and ths_raw >= 0:
        typical_headroom_steps: float | None = round(float(ths_raw), 1)
    elif limit_tokens > 0:
        typical_headroom_steps = round(remaining_tokens / max(500, median_step_tokens), 1)
    else:
        typical_headroom_steps = None

    steps_since_compaction = (
        int(cs["steps_since_last_compaction"])
        if type(cs.get("steps_since_last_compaction")) is int and cs["steps_since_last_compaction"] >= 0
        else None
    )
    return {
        "latest_step": latest_step,
        "protected_tail_floor": protected_tail_floor,
        "recent_conflict_floor": recent_conflict_floor,
        "compacted_set": compacted_set,
        "compacted_list": sorted(compacted_set),
        "raw_steps": raw_steps,
        "raw_tokens": raw_tokens,
        "downstream_raw": downstream_raw,
        "eligible_sweep_steps": eligible_sweep_steps,
        "eligible_sweep_save_tokens": eligible_sweep_save_tokens,
        "cold_steps": cold_steps,
        "cold_tokens": cold_tokens,
        "low_loss_cold_steps": low_loss_cold_steps,
        "low_loss_save_tokens": low_loss_save_tokens,
        "dense_cold_steps": dense_cold_steps,
        "dense_save_tokens": dense_save_tokens,
        "current_tokens": current_tokens,
        "limit_tokens": limit_tokens,
        "remaining_tokens": remaining_tokens,
        "recent_step_tokens": recent_step_tokens,
        "median_step_tokens": median_step_tokens,
        "headroom_steps": headroom_steps,
        "typical_headroom_steps": typical_headroom_steps,
        "steps_since_last_compaction": steps_since_compaction,
        "telemetry_source": telemetry_source,
    }


def should_organize_task_state(
    cfg: dict[str, Any],
    *,
    assistant_turns: int,
    last_organized_assistant_turn: int,
    candidates: dict[str, Any],
    last_organized_node_id: int,
    previous_organized: dict[str, Any] | None = None,
    context_state: dict[str, Any] | None = None,
    phase_boundary_steps: Collection[int] = (),
) -> tuple[bool, str]:
    """Decide whether to wake TSG Organizer (periodic cadence or model-guided phase boundary)."""
    if not cfg.get("enabled"):
        return False, "disabled"
    min_turns = int(cfg.get("min_turns", 4))
    interval = int(cfg.get("interval_turns", 4))
    max_node_id = int(candidates.get("max_node_id", -1))
    if max_node_id <= last_organized_node_id:
        return False, "no_new_nodes"
    if (
        not candidates.get("candidate_findings")
        and not candidates.get("conflicts")
        and not candidates.get("cached_sources")
        and not candidates.get("failed_attempts")
    ):
        return False, "empty_candidates"
    if cfg.get("trigger_mode") != "event":
        if assistant_turns < min_turns:
            return False, "before_min_turns"
        if last_organized_assistant_turn <= 0:
            return True, "initial"
        if assistant_turns - last_organized_assistant_turn >= interval:
            return True, "interval"
        return False, "cooldown"

    profiles = candidates.get("step_profiles") or []
    ctx_limit = int(cfg.get("context_limit_tokens") or 0)
    wm = _summarize_working_memory(
        profiles,
        previous_organized=previous_organized,
        context_limit_tokens=ctx_limit,
        context_state=context_state,
    )
    eff_limit = wm["limit_tokens"]
    headroom_steps = wm["headroom_steps"]
    typical_headroom = wm["typical_headroom_steps"]
    realistic_pace = max(500, wm["median_step_tokens"], round(wm["recent_step_tokens"] * 0.45))
    realistic_steps_left = wm["remaining_tokens"] / realistic_pace if eff_limit > 0 else None

    # Urgent high-water override: if a large tool batch suddenly pushes context near the wall
    # while Organizer was on a 1-turn cooldown (after a "hold" turn) or at Turn >= 2 before min_turns,
    # wake Organizer immediately so it performs one deep semantic sweep rather than falling into the
    # mechanical safety valve.
    if cfg.get("memory_control") and eff_limit > 0 and assistant_turns >= 2:
        prev_ma = (previous_organized or {}).get("memory_action") if isinstance(previous_organized, dict) else None
        prev_just_compacted = (
            isinstance(prev_ma, dict)
            and bool(prev_ma.get("newly_compacted_step_ids"))
            and (assistant_turns - last_organized_assistant_turn <= 1)
        )
        since_comp = wm.get("steps_since_last_compaction")
        is_urgent = (
            (headroom_steps is not None and headroom_steps <= 1.6 and (typical_headroom is None or typical_headroom <= 3.5))
            or wm["current_tokens"] >= int(eff_limit * 0.88)
        )
        if (
            is_urgent
            and len(wm["eligible_sweep_steps"]) >= 1
            and (
                last_organized_assistant_turn <= 0
                or (
                    assistant_turns > last_organized_assistant_turn
                    and not prev_just_compacted
                    and (since_comp is None or since_comp >= 2)
                )
            )
        ):
            return True, "pressure_event"

    if assistant_turns < min_turns:
        return False, "before_min_turns"

    # Model-guided event wakeup: initial setup, low headroom pressure,
    # Graph-LLM phase_boundary flag, newly deep-read cached source Sx,
    # or periodic heartbeat fallback aligned to interval_turns.
    if last_organized_assistant_turn <= 0:
        return True, "initial_event"

    steps_since = assistant_turns - last_organized_assistant_turn
    if steps_since < 2:
        return False, "event_cooldown"

    if (
        eff_limit > 0
        and (not profiles or len(wm["eligible_sweep_steps"]) >= 1)
        and headroom_steps is not None
        and headroom_steps <= 3.0
        and (typical_headroom is None or typical_headroom <= 5.5 or (realistic_steps_left is not None and realistic_steps_left <= 5.5))
    ):
        return True, "pressure_event"

    if any(type(s) is int and s > last_organized_assistant_turn for s in phase_boundary_steps):
        return True, "phase_boundary_event"

    if isinstance(previous_organized, dict) and "inspected_source_ids" in previous_organized:
        prev_inspected = {
            str(s)
            for s in (previous_organized.get("inspected_source_ids") or ())
            if isinstance(s, str) and s.strip()
        }
        curr_inspected = {
            str(s["source_id"])
            for s in (candidates.get("cached_sources") or ())
            if isinstance(s, dict)
            and s.get("inspected")
            and isinstance(s.get("source_id"), str)
            and s["source_id"].strip()
        }
        if curr_inspected - prev_inspected:
            return True, "source_inspected_event"

    heartbeat_steps = max(3, interval)
    if steps_since >= heartbeat_steps:
        return True, "heartbeat_event"
    return False, "no_bcg_event"


def _bounded_root(text: str, limit: int = 6400) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    head = limit * 2 // 3
    tail = limit - head
    return cleaned[:head] + "\n[...]\n" + cleaned[-tail:]


def _clip_organizer_item(text: str, limit: int = 360) -> str:
    """Keep organizer prompts compact while preserving trailing [Sx url] citations."""
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    # Preserve a trailing source tag or URL if present in the tail.
    tail_match = re.search(r"(\[S\d+[^\]]*\]|https?://\S+)\s*$", cleaned)
    if tail_match and len(tail_match.group(1)) <= limit // 2:
        tail = tail_match.group(1)
        head_budget = max(40, limit - len(tail) - 5)
        return f"{cleaned[:head_budget].rstrip()} ... {tail}"
    return cleaned[: max(20, limit - 3)].rstrip() + "..."


def _extract_previous_state_summary(
    previous_organized: dict[str, Any] | None,
) -> tuple[dict[str, Any], int]:
    """Return compact JSON-serializable summary of prior organizer state and stagnant count."""
    if not isinstance(previous_organized, dict):
        return {}, 0
    prev_state: dict[str, Any] = {}
    prev_stagnant = int(previous_organized.get("stagnant_cycles", 0))
    prev_deliverables = []
    for d in previous_organized.get("deliverables") or ():
        if isinstance(d, dict) and d.get("item"):
            entry: dict[str, Any] = {
                "item": d["item"],
                "status": d.get("status"),
                "evidence_ids": d.get("evidence_ids", []),
            }
            if d.get("synthesis"):
                entry["synthesis"] = d["synthesis"]
            if d.get("missing_detail"):
                entry["missing_detail"] = d["missing_detail"]
            prev_deliverables.append(entry)
    if prev_deliverables:
        prev_state["deliverables"] = prev_deliverables
    prev_explore = str(
        previous_organized.get("next_explore")
        or previous_organized.get("focus")
        or previous_organized.get("readiness_reason")
        or previous_organized.get("strategy_note")
        or ""
    ).strip()
    if prev_explore:
        prev_state["next_explore"] = prev_explore
    prev_synth = str(previous_organized.get("synthesis_angle") or "").strip()
    if prev_synth:
        prev_state["synthesis_angle"] = prev_synth
    prev_contract = str(previous_organized.get("output_contract") or "").strip()
    if prev_contract:
        prev_state["output_contract"] = prev_contract
    for key in ("verify_finding_ids", "backbone_finding_ids", "resolved_conflict_ids"):
        vals = [i for i in (previous_organized.get(key) or ()) if type(i) is int]
        if vals:
            prev_state[key] = vals
    return prev_state, prev_stagnant


def _format_finding_candidate_lines(
    candidate_findings: list[dict[str, Any]],
    *,
    mark_new: bool,
) -> list[str]:
    lines: list[str] = []
    for f in candidate_findings:
        meta_bits: list[str] = []
        if f.get("is_new") and mark_new:
            meta_bits.append("NEW")
        if f.get("tier") and f.get("confidence") is not None:
            meta_bits.append(f"{f['tier']} {f['confidence']:.2f}")
        elif f.get("tier"):
            meta_bits.append(str(f["tier"]))
        src_cat = f.get("source_category") or f.get("source_role") or ""
        if src_cat:
            meta_bits.append(str(src_cat))
        if f.get("source_host"):
            meta_bits.append(f"host={f['source_host']}")
        if f.get("independent_sources") is not None:
            meta_bits.append(f"indep_src={f['independent_sources']}")
        if f.get("source_id"):
            sid_lbl = f"{f['source_id']}[unread]" if f.get("source_unread") else str(f["source_id"])
            meta_bits.append(f"src={sid_lbl}")
        if f.get("tainted_by_conflicts"):
            meta_bits.append(f"TAINTED_BY:[{','.join(f'R{r}' for r in f['tainted_by_conflicts'])}]")
        meta_bits.append(f"turn={f['turn']}")
        meta_bits.append(str(f["role"]))
        lines.append(f"- [B{f['id']}] ({', '.join(meta_bits)}) {_clip_organizer_item(f['text'], 360)}")
    return lines


def _format_conflict_candidate_lines(conflicts: list[dict[str, Any]]) -> list[str]:
    def _ep_meta(tier: str, conf: Any, cat: str) -> str:
        bits = []
        if tier and conf is not None:
            bits.append(f"{tier} {conf:.2f}")
        elif tier:
            bits.append(tier)
        if cat:
            bits.append(cat)
        return f"({', '.join(bits)})" if bits else ""

    lines: list[str] = []
    for c in conflicts[-12:]:
        fm = _ep_meta(c.get("from_tier", ""), c.get("from_confidence"), c.get("from_source_category", ""))
        tm = _ep_meta(c.get("to_tier", ""), c.get("to_confidence"), c.get("to_source_category", ""))
        note = f" (note: {_clip_organizer_item(c['note'], 140)})" if c.get("note") else ""
        taints = c.get("tainted_downstream_ids") or []
        taint_str = f" | taints downstream: [{', '.join(f'B{tid}' for tid in taints[:6])}]" if taints else ""
        lines.append(
            f"- [R{c['id']}] [B{c['from_id']}]{fm} \"{_clip_organizer_item(c['from_text'], 160)}\" "
            f"vs [B{c['to_id']}]{tm} \"{_clip_organizer_item(c['to_text'], 160)}\"{note}{taint_str}"
        )
    return lines


def _format_working_memory_catalog(
    profiles: list[dict[str, Any]],
    *,
    previous_organized: dict[str, Any] | None,
    context_limit_tokens: int,
    context_state: dict[str, Any] | None,
) -> list[str]:
    wm = _summarize_working_memory(
        profiles,
        previous_organized=previous_organized,
        context_limit_tokens=context_limit_tokens,
        context_state=context_state,
    )
    latest_step = wm["latest_step"]
    protected_tail_floor = wm["protected_tail_floor"]
    uncompacted_raw = wm["raw_steps"]
    downstream_raw = wm["downstream_raw"]
    cur_k = wm["current_tokens"] / 1000.0
    lim_tok = wm["limit_tokens"]
    if lim_tok > 0:
        pct = round(wm["current_tokens"] / lim_tok * 100)
        rem_k = wm["remaining_tokens"] / 1000.0
        window_line = f"Context window: ~{cur_k:.1f}K / {lim_tok / 1000.0:.1f}K tok (~{pct}% used, ~{rem_k:.1f}K remaining)"
        ths = wm.get("typical_headroom_steps")
        hs = wm.get("headroom_steps")
        if ths is not None and hs is not None and abs(ths - hs) >= 0.2:
            lo_h, hi_h = (hs, ths) if hs <= ths else (ths, hs)
            headroom_span = f"~{lo_h:.1f}–{hi_h:.1f} steps before window limit"
        elif hs is not None:
            headroom_span = f"~{hs:.1f} steps before window limit"
        else:
            headroom_span = "unknown"
        pace_line = (
            f"Step token pace: recent ~{wm['recent_step_tokens'] / 1000.0:.1f}K tok/step, "
            f"typical median ~{wm['median_step_tokens'] / 1000.0:.1f}K tok/step -> "
            f"estimated headroom: {headroom_span}"
        )
    else:
        window_line = f"Context window: ~{cur_k:.1f}K tok"
        pace_line = f"Step token pace: recent ~{wm['recent_step_tokens'] / 1000.0:.1f}K tok/step"
    since_part = (
        f" ({wm['steps_since_last_compaction']} steps since last compaction)"
        if wm["steps_since_last_compaction"] is not None
        else ""
    )
    protected_label = (
        f"Steps {protected_tail_floor}..{latest_step}"
        if protected_tail_floor < latest_step
        else f"Step {latest_step}"
    )
    recent_conflict_floor = wm["recent_conflict_floor"]
    catalog_lines: list[str] = [
        window_line,
        pace_line,
        f"Already compacted steps: {wm['compacted_list'] or 'none'}{since_part}",
        f"Uncompacted raw steps: {len(uncompacted_raw)} (~{wm['raw_tokens'] / 1000.0:.1f}K raw tok; "
        f"low-loss foldable pool: {len(wm['low_loss_cold_steps'])} steps saving ~{wm['low_loss_save_tokens'] / 1000.0:.1f}K net tok; "
        f"full eligible sweep pool: {len(wm['eligible_sweep_steps'])} steps saving ~{wm['eligible_sweep_save_tokens'] / 1000.0:.1f}K net tok; "
        f"recent active {protected_label} kept raw).",
    ]
    for p in uncompacted_raw:
        s = p["step"]
        if s == latest_step:
            continue
        tools_s = ", ".join(f"{k}×{v}" if v > 1 else k for k, v in (p.get("tools") or {}).items()) or "synthesis"
        facts_s = ", ".join(f"[B{fid}]" for fid in (p.get("fact_ids") or ())[:5])
        if len(p.get("fact_ids") or ()) > 5:
            facts_s += f" (+{len(p['fact_ids']) - 5})"
        if not facts_s:
            facts_s = "none"
        src_s = f" | src:{','.join(p['created_sources'][:4])}" if p.get("created_sources") else ""
        reused_by = p.get("reused_by_steps") or []
        heat_tags: list[str] = []
        if s >= protected_tail_floor:
            heat_tags.append("RECENT-TAIL(keep raw)")
        if p.get("has_unresolved_contradiction"):
            if s >= recent_conflict_floor:
                heat_tags.append("CONFLICT(keep raw)")
            else:
                heat_tags.append("OLD-CONFLICT(claims in graph)")
        if reused_by and reused_by[-1] >= max(1, latest_step - 2):
            heat_tags.append(f"HOT(reused@Step {','.join(str(x) for x in reused_by[-3:])})")
        elif reused_by:
            heat_tags.append(f"reused@Step {','.join(str(x) for x in reused_by[-3:])}")
        elif p.get("is_dead_end"):
            heat_tags.append("DEAD-END")
        if p.get("is_data_dense"):
            heat_tags.append("DATA-DENSE(raw>>graph)")
        heat = "+".join(heat_tags) if heat_tags else "cold"
        tasks_s = f" | tasks:{','.join(f'T{t}' for t in p['task_ids'][:3])}" if p.get("task_ids") else ""
        after_k = downstream_raw.get(s, 0) / 1000.0
        raw_tok = int(p.get("est_tokens") or 0)
        g_tok = int(p.get("graph_tokens") or 20)
        save_k = max(0, raw_tok - g_tok) / 1000.0
        g_tok_k = g_tok / 1000.0
        catalog_lines.append(
            f"- Step {s} (save ~{save_k:.1f}K: ~{raw_tok / 1000.0:.1f}K raw -> ~{g_tok_k:.1f}K graph, downstream_raw ~{after_k:.1f}K) | "
            f"{heat} | tools: {tools_s} | facts: {facts_s}{src_s}{tasks_s}"
        )
    return catalog_lines


def build_organizer_system_prompt(*, memory_control: bool = False) -> str:
    """Build the pure static system prompt for TSG Organizer (100% cacheable across turns and tasks)."""
    lines: list[str] = [
        "You are the Belief Context Graph (BCG) Reasoning & Synthesis Advisor for a long-horizon research agent.",
        "BCG provides structured epistemic signals over the agent's findings: propagated confidence (`high >= 0.70`, `medium 0.50-0.69`, `low < 0.50`), source authority (`primary_official`, `scholarly_publisher`, `encyclopedia`, `general_web`, `community`, `assistant`), independent external source count (`indep_src`), cached full-text source status (`Sx`), and conflict-taint chains (`TAINTED_BY:[Rn]`).",
        "",
        "Your job has three coupled responsibilities:" if memory_control else "Your job has two coupled responsibilities:",
        "1. Audit true coverage of the user request (`ROOT`) without premature closure or unproductive looping.",
        "2. Connect verified cross-step `[Bn]` findings into explicit causal mechanisms, structural trends, and comparative trade-offs.",
    ]
    if memory_control:
        lines.append("3. Manage working memory by deciding when and which settled steps to fold into `<belief_graph>` blocks.")
    lines.extend([
        "",
        "## CORE EPISTEMIC & OPERATIONAL PRINCIPLES",
        "- **Rigorous Closure (`\"strong\"` vs `\"partial\"`)**: Mark a deliverable `\"strong\"` ONLY when:",
        "  (a) all core requested sub-dimensions, named entities/frameworks/cohorts, and temporal bounds in `ROOT` for that deliverable are covered by external evidence (applying verified theoretical, institutional, or system mechanisms to explain a requested case is valid analytical synthesis — never demand unobtainable confidential commercial contracts, internal personnel rosters, or historical personalized UI archives when authoritative public mechanisms and case facts establish the answer);",
        "  (b) core factual and quantitative claims rest on authoritative external evidence (`high` confidence, or corroborated/subject-primary `medium` confidence) with definition alignment across sources and no unresolved `[Rn]` conflict (for macro/industry/multi-year statistics or cross-entity comparisons, do not settle on a single secondary aggregator or search snippet alone without fetching/checking an accessible primary official agency, standard, filing, or original study — EXCEPT for a specific single study/statute/consensus definition, an entity's own official documentation or `>= 2` consistent independent sources, or when the official host already failed/403 `>= 2` times);",
        "  (c) every key readable cached primary source `Sx` directly serving this deliverable has been inspected beyond its initial truncated preview (not still `preview only — unread` / `src=Sx[unread]`; sources marked `full text fetched` are already read in full); and",
        "  (d) where `ROOT` asks for explanation, evaluation, or comparison, the underlying causal mechanisms, functional rationales, drivers, or boundary conditions are substantiated by evidence rather than isolated numbers alone.",
        "  Otherwise keep `\"partial\"` and name the highest-value open check.",
        "- **Stop-Loss & Pivot Discipline**:",
        "  - Once a cached source `Sx` is marked `thoroughly searched` (`>= 4` inspection calls), treat missing details as absent from `Sx` and never ask to query `Sx` again.",
        "  - Once a target host or query pattern has failed `>= 2` times with permanent refusal/absence (`blocked`, `denied (HTTP 403)`, `not found (HTTP 404)`), never ask to retry it; pivot to alternative authoritative public sources (or mark `\"strong\"` if consistent reputable public sources already establish the answer). Only a single `transient timeout` or transient network/server error may be retried once with narrower scope.",
        "  - Mark `\"blocked\"` (stop-loss) only after `>= 3` failed/blocked attempts for the same unavailable source/dataset with no viable public alternative (or `>= 2` stagnant cycles on the same unobtainable item), so the agent records the limitation objectively and moves on.",
        "- **Constructive Synthesis**: Treat untainted external `medium`-confidence institutional, company, or single-study empirical facts as valid citable evidence (having `indep_src=1` is normal for a specific study or entity's own primary documentation). Connect evidence into explicit overarching domain conclusions, structural/trend characterizations, and multi-party trade-off syntheses; never output generic meta-disclaimers (e.g., \"do not generalize\" or \"avoid concluding\").",
        "",
        "## OUTPUT FORMAT",
        "Return ONLY one valid raw JSON object with these exact keys (all natural-language strings MUST use the SAME language as `ROOT`; never invent `[Bn]` or `[Rn]` IDs outside the provided lists):",
        "1. `\"deliverables\"`: array of 3 to 7 checkable knowledge, data, or analytical deliverables required by `ROOT` (keep decomposition stable when `PREVIOUS ORGANIZED STATE` is given; never list formatting or section-layout instructions as deliverables).",
        "   Each element: `{\"item\": \"...\", \"status\": \"strong\"|\"partial\"|\"contested\"|\"missing\"|\"blocked\", \"evidence_ids\": [int, ...], \"synthesis\": \"...\", \"missing_detail\": \"...\"}`.",
        "   - `\"evidence_ids\"`: 3 to 8 strongest supporting `[Bn]` IDs.",
        "   - `\"synthesis\"` (`<= 260` chars; `\"\"` only when `\"missing\"` or `\"blocked\"` without evidence): constructive cross-step analytical takeaway explicitly citing `[Bn]` IDs — preserving concrete technical parameters/exemplars/classifications while stating complete `mechanism -> functional purpose / downstream consequence` causal links and direct `A vs B` comparative contrasts (never bare `R...` IDs; state ONLY positively established mechanisms, trade-offs, and conclusions here, placing any remaining open check strictly in `\"missing_detail\"` and NEVER appending negative meta-caveats such as \"not proven\", \"remains unconfirmed\", or \"cannot conclude\").",
        "   - `\"status\"`: `\"strong\"`, `\"partial\"`, `\"contested\"` (active external conflict or `TAINTED_BY` premise; retire conflicts caused solely by an early unbacked `assistant` guess `indep_src=0` or an unobtainable `>= 2-3x` blocked source), `\"missing\"` (untried), or `\"blocked\"`.",
        "   - `\"missing_detail\"` (`<= 180` chars; `\"\"` when `\"strong\"`): ONE concrete publicly verifiable qualifier, unread `Sx`, missing mechanism, or conflicting `[Bn]` pair to resolve next (never list confidential contracts, proprietary internal records, or historical personalized UI screenshots as open gaps).",
        "2. `\"verify_finding_ids\"`: array of 0 to 3 high-impact fragile `[Bn]` IDs strictly limited to `low` confidence (`< 0.50`), `TAINTED_BY:[Rn]`, or unbacked `assistant` numerical guesses (`indep_src=0`). Never flag untainted `high`-confidence or valid external `medium`-confidence facts.",
        "3. `\"backbone_finding_ids\"`: array of 0 to 8 highest-value `[Bn]` IDs (authoritative facts and cross-step conclusions, especially from earlier steps) forming the analytical backbone.",
        "4. `\"next_explore\"` (`<= 240` chars): 1–2 highest-information-gain next actions (inspecting an unread/lightly-inspected primary `Sx`, fetching a promising primary URL already surfaced in earlier search findings, verifying an open qualifier/mechanism, or pivoting to an alternative source). Prefer reading cached `Sx` documents or fetching already-surfaced primary URLs in batches over issuing redundant broad queries or single-slice scrolling. Return `\"\"` ONLY when all deliverables are genuinely `\"strong\"` (or legitimately `\"blocked\"`). Never command premature stopping.",
        "5. `\"synthesis_angle\"` (`<= 240` chars): overarching constructive cross-deliverable analytical spine naming the core causal chain, structural trend, or comparative framework established by the evidence (populate even while `\"next_explore\"` is active; never inject negative \"not proven\" or \"unconfirmed\" disclaimers).",
        "6. `\"resolved_conflict_ids\"`: array of integer `[Rn]` IDs from `UNRESOLVED CONFLICTS` settled by newer authoritative evidence, where one side was an unbacked `assistant` guess (`indep_src=0`), or tied to a permanently blocked/403 source (`[]` if none).",
        "7. `\"output_contract\"` (`<= 320` chars): concise verbatim reminder of any explicit section headings/count, required entity/role labels (e.g. `(A)`/`(B)`), numerical precision/unit rules, or exact table column headers specified in `ROOT` (keep stable from `PREVIOUS ORGANIZED STATE`; `\"\"` if `ROOT` leaves layout open).",
    ])
    if memory_control:
        lines.extend([
            "8. `\"memory_action\"`: `{\"decision\": \"hold\"|\"compact\", \"compact_step_ids\": [int, ...], \"reason\": \"...\"}` (`reason <= 140` chars).",
            "   `<task_state>` already refreshes at the tail without breaking prefix cache, whereas folding a step permanently discards verbatim primary text/tables AND step-level reasoning blocks while forcing every raw token *after* the earliest folded step (`downstream_raw`) to be re-read:",
            "   - **Strongly default to `\"hold\"` (`compact_step_ids: []`)**:",
            "     - whenever remaining window headroom still covers at least the next ~2–3 expected exploration steps (settling a sub-phase is NOT a reason to fold early while headroom remains comfortable — keeping verbatim primary passages and step reasoning intact maximizes downstream analytical precision);",
            "     - OR when research is close to final synthesis/writing (within ~1–3 steps of completion), because retaining verbatim primary passages, tables, and calculations in raw context directly improves causal nuance and table precision (unused empty window tokens at synthesis buy zero quality);",
            "     - OR when total net tokens freed (`save`) would be small relative to `downstream_raw` beneath the edit (mind what lies below your edit: never fold a small early region while a much larger useful raw tail sits beneath it — wait until enough older steps cool so head + middle can be folded together, UNLESS you expect to hit the context limit soon).",
            "   - **Decisive batching ONLY when `\"compact\"` IS imminently needed**: Compact ONLY when free window headroom is genuinely running tight (`<= ~1.5–2` expected steps remaining) AND open deliverables still require further multi-step tool calls. Once compaction is genuinely needed, fold older low-loss settled steps in ONE clean batch (`DEAD-END` steps, older `cold` query/overview steps, and older settled fetch-preview steps already backed by `/sources/Sx.txt`) to free ~8K–13K working tokens rather than 1–2 step dribbles — while **preserving `DATA-DENSE(raw>>graph)` computation / deep-inspection steps and active `HOT` or `CONFLICT` steps verbatim in place** so final synthesis retains rich verbatim primary context.",
            "   - **Step priority** (NEVER select the latest 3 active steps `RECENT-TAIL` or recent active conflicts `CONFLICT(keep raw)`): fold (1) `DEAD-END` zero-fact steps first, (2) older `cold` query/overview steps and older settled `src:Sx` fetch-preview steps, and only last (3) older `OLD-CONFLICT` or `DATA-DENSE(raw>>graph)` steps if low-loss steps alone cannot fit upcoming work.",
        ])
    return "\n".join(lines)


def build_organizer_prompt(
    original_task: str,
    candidates: dict[str, Any],
    previous_organized: dict[str, Any] | None,
    *,
    assistant_turns: int,
    memory_control: bool = False,
    context_limit_tokens: int = 0,
    context_state: dict[str, Any] | None = None,
) -> str:
    """Build the dynamic user prompt containing current BCG state (ordered most-stable first)."""
    prev_state, prev_stagnant = _extract_previous_state_summary(previous_organized)

    tool_counts = candidates.get("tool_counts") or {}
    budget_summary = (
        f"assistant_turns={assistant_turns}, total_tool_calls={candidates.get('total_tool_calls', 0)}, "
        f"by_tool={json.dumps(tool_counts, ensure_ascii=False)}, prior_stagnant_cycles={prev_stagnant}"
    )

    sections: list[str] = [
        "## ORIGINAL USER REQUEST (ROOT)",
        _bounded_root(original_task),
    ]
    if prev_state:
        sections.extend([
            "",
            "## PREVIOUS ORGANIZED STATE",
            json.dumps(prev_state, ensure_ascii=False),
        ])

    sections.extend([
        "",
        "## EXECUTION PROGRESS",
        budget_summary,
    ])

    finding_lines = _format_finding_candidate_lines(
        candidates.get("candidate_findings") or [],
        mark_new=bool(prev_state),
    )
    sections.extend([
        "",
        "## CANDIDATE FINDINGS",
        *(finding_lines or ["(none yet)"]),
    ])

    conflicts = candidates.get("conflicts") or []
    if conflicts:
        sections.extend([
            "",
            "## UNRESOLVED CONFLICTS",
            *_format_conflict_candidate_lines(conflicts),
        ])
    cached_sources = candidates.get("cached_sources") or []
    if cached_sources:
        src_lines = []
        for s in cached_sources:
            meta: list[str] = []
            if s.get("total_lines") is not None:
                meta.append(f"{s['total_lines']} lines")
            if s.get("inspected"):
                icalls = int(s.get("inspect_calls") or 0)
                if icalls >= 4:
                    meta.append(f"inspected {icalls} calls — thoroughly searched")
                elif icalls >= 2:
                    meta.append(f"inspected {icalls} calls")
                else:
                    meta.append("inspected")
            elif s.get("preview_truncated"):
                meta.append("preview only — unread")
            elif s.get("total_lines") is not None:
                meta.append("full text fetched")
            meta_str = f" ({', '.join(meta)})" if meta else ""
            label_str = f": {s['label']}" if s.get("label") else ""
            src_lines.append(f"- {s['source_id']}{meta_str}{label_str}")
        sections.extend([
            "",
            "## CACHED SOURCES",
            *src_lines,
        ])
    sections.extend([
        "",
        "## RECENT FAILED OR BLOCKED ATTEMPTS",
        *(
            [
                f"- [B{a['id']}] (+{a['extra_count']} similar) {a['tool']}: \"{a['target']}\" -> {a['outcome']}"
                if a["extra_count"]
                else f"- [B{a['id']}] {a['tool']}: \"{a['target']}\" -> {a['outcome']}"
                for a in candidates.get("failed_attempts") or ()
            ]
            or ["(none)"]
        ),
        "",
        "## RECENT ACTIONS",
        *([f"- {line}" for line in candidates.get("recent_actions") or ()] or ["(none)"]),
    ])

    if memory_control and candidates.get("step_profiles"):
        catalog_lines = _format_working_memory_catalog(
            candidates["step_profiles"],
            previous_organized=previous_organized,
            context_limit_tokens=context_limit_tokens,
            context_state=context_state,
        )
        sections.extend([
            "",
            "## UNCOMPACTED RAW STEPS (Working Memory Ledger)",
            *catalog_lines,
        ])

    return "\n".join(sections)


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    if not cleaned:
        return None
    candidates = [cleaned]
    fenced = _FENCE_RE.search(cleaned)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    first, last = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= first < last:
        candidates.append(cleaned[first : last + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _sanitize_note(
    value: Any,
    allowed_all_ids: set[int],
    max_chars: int,
    conflict_pair_by_id: dict[int, tuple[int, int]] | None = None,
) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split()).strip()
    if not text or text.lower() in {"none", "null", "n/a"}:
        return ""

    if conflict_pair_by_id:
        def _replace_rref(match: re.Match[str]) -> str:
            rid = int(match.group(1))
            pair = conflict_pair_by_id.get(rid)
            if pair is not None:
                return f"[B{pair[0]}] vs [B{pair[1]}]"
            return ""

        text = _RREF_RE.sub(_replace_rref, text)

    def _check_ref(match: re.Match[str]) -> str:
        bid = int(match.group(1))
        return match.group(0) if bid in allowed_all_ids else ""

    text = " ".join(_BREF_RE.sub(_check_ref, text).split()).strip(" ,;:-")
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars]
    # Remove any dangling incomplete [B... citation token at the boundary.
    open_b = clipped.rfind("[")
    close_b = clipped.rfind("]")
    if open_b > close_b:
        clipped = clipped[:open_b].rstrip()
    # Prefer cutting at a clean whitespace or CJK sentence/clause boundary inside the tail 20%.
    min_cut = int(max_chars * 0.80)
    last_space = max(clipped.rfind(" "), clipped.rfind("；"), clipped.rfind("，"), clipped.rfind("。"), clipped.rfind(";"))
    if last_space >= min_cut:
        clipped = clipped[:last_space].rstrip(" ,;:-，；")
    return clipped


def parse_and_validate_organized_state(
    raw_text: str,
    candidates: dict[str, Any],
    *,
    assistant_turns: int,
    trigger_reason: str,
    previous_organized: dict[str, Any] | None = None,
    memory_control: bool = False,
    context_limit_tokens: int = 0,
    context_state: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Validate every ID and enforce grounding + monotonic conflict/compaction invariants."""
    parsed = _extract_json_dict(raw_text)
    if parsed is None:
        return None

    finding_by_id = {f["id"]: f for f in candidates.get("candidate_findings", ())}
    allowed_findings = set(finding_by_id)
    allowed_all = set(candidates.get("all_node_ids", ()))
    all_evidence_ids = set(candidates.get("all_evidence_ids", ()))
    allowed_evidence = (
        allowed_findings
        | all_evidence_ids
        | {a["id"] for a in candidates.get("failed_attempts", ())}
    )

    active_conflicts_all = candidates.get("conflicts") or []
    conflict_pair_by_id: dict[int, tuple[int, int]] = {
        int(c["id"]): (int(c["from_id"]), int(c["to_id"]))
        for c in active_conflicts_all
        if isinstance(c, dict)
        and type(c.get("id")) is int
        and type(c.get("from_id")) is int
        and type(c.get("to_id")) is int
    }

    clean_deliverables: list[dict[str, Any]] = []
    raw_deliverables = parsed.get("deliverables")
    if isinstance(raw_deliverables, list):
        for entry in raw_deliverables[:8]:
            if not isinstance(entry, dict):
                continue
            item = _sanitize_note(entry.get("item"), allowed_all, 220, conflict_pair_by_id)
            if not item:
                continue
            raw_eids = entry.get("evidence_ids")
            eids = sorted({
                i for i in (raw_eids if isinstance(raw_eids, list) else [])
                if type(i) is int and i in allowed_evidence
            })
            if len(eids) > 8:
                eids = eids[-8:]
            status = str(entry.get("status") or "missing").strip().lower()
            if status == "covered":
                status = "strong"
            if status not in {"strong", "partial", "contested", "missing", "blocked"}:
                status = "missing"
            # Grounding invariant: strong/partial/contested require real [Bn] evidence;
            # blocked requires actual failed/blocked attempts and sufficient exploration.
            if status in {"strong", "partial", "contested"} and not eids:
                status = "missing"
            total_failed_calls = sum(
                1 + int(a.get("extra_count") or 0) for a in candidates.get("failed_attempts", ())
            )
            if status == "blocked" and (assistant_turns < 6 or total_failed_calls < 3):
                status = "missing"
            synthesis = (
                "" if status == "missing"
                else _sanitize_note(entry.get("synthesis"), allowed_all, 300, conflict_pair_by_id)
            )
            missing_detail = (
                "" if status == "strong"
                else _sanitize_note(entry.get("missing_detail"), allowed_all, 220, conflict_pair_by_id)
            )
            clean_deliverables.append({
                "item": item,
                "status": status,
                "evidence_ids": eids,
                **({"synthesis": synthesis} if synthesis else {}),
                **({"missing_detail": missing_detail} if missing_detail else {}),
            })

    if not clean_deliverables:
        return None

    next_explore = _sanitize_note(
        parsed.get("next_explore")
        or parsed.get("focus")
        or parsed.get("readiness_reason")
        or parsed.get("strategy_note"),
        allowed_all,
        300,
        conflict_pair_by_id,
    )
    synthesis_angle = _sanitize_note(parsed.get("synthesis_angle"), allowed_all, 280, conflict_pair_by_id)
    raw_contract = parsed.get("output_contract")
    if not (isinstance(raw_contract, str) and raw_contract.strip()) and isinstance(previous_organized, dict):
        raw_contract = previous_organized.get("output_contract")
    output_contract = _sanitize_note(raw_contract, allowed_all, 420, conflict_pair_by_id)

    raw_verify = parsed.get("verify_finding_ids")
    verify_finding_ids: list[int] = []
    if isinstance(raw_verify, list):
        seen_v: set[int] = set()
        for i in raw_verify:
            if type(i) is int and i in allowed_evidence and i not in seen_v:
                fmeta = finding_by_id.get(i) or {}
                # Guardrail: never raise verification alarms on untainted high-confidence findings.
                if fmeta.get("tier") == "high" and not fmeta.get("tainted_by_conflicts"):
                    continue
                seen_v.add(i)
                verify_finding_ids.append(i)
                if len(verify_finding_ids) >= 3:
                    break

    raw_backbone = parsed.get("backbone_finding_ids")
    backbone_finding_ids: list[int] = []
    if isinstance(raw_backbone, list):
        seen_b: set[int] = set(verify_finding_ids)
        for i in raw_backbone:
            if type(i) is int and i in allowed_evidence and i not in seen_b:
                seen_b.add(i)
                backbone_finding_ids.append(i)
                if len(backbone_finding_ids) >= 8:
                    break

    prev_resolved = {
        i for i in ((previous_organized or {}).get("resolved_conflict_ids") or ())
        if type(i) is int
    } if isinstance(previous_organized, dict) else set()
    active_conflicts = candidates.get("conflicts") or []
    allowed_conflict_ids = {c["id"] for c in active_conflicts if type(c.get("id")) is int}
    raw_resolved = parsed.get("resolved_conflict_ids")
    newly_resolved = {
        i for i in (raw_resolved if isinstance(raw_resolved, list) else [])
        if type(i) is int and i in allowed_conflict_ids
    }
    resolved_conflicts = prev_resolved | newly_resolved

    # Honest stagnation accounting across both assistant and tool evidence.
    strong_count = sum(1 for d in clean_deliverables if d["status"] in {"strong", "covered"})
    stagnant_cycles = 0
    if isinstance(previous_organized, dict):
        prev_strong = sum(
            1 for d in (previous_organized.get("deliverables") or ())
            if isinstance(d, dict) and d.get("status") in {"strong", "covered"}
        )
        prev_as_of = int(previous_organized.get("as_of_node_id", -1))
        new_evidence_count = sum(1 for fid in (allowed_findings | all_evidence_ids) if fid > prev_as_of)
        if strong_count <= prev_strong and new_evidence_count == 0:
            stagnant_cycles = int(previous_organized.get("stagnant_cycles", 0)) + 1

    inspected_source_ids = sorted({
        str(s["source_id"])
        for s in (candidates.get("cached_sources") or ())
        if isinstance(s, dict)
        and s.get("inspected")
        and isinstance(s.get("source_id"), str)
        and s["source_id"].strip()
    })

    out: dict[str, Any] = {
        "version": 1,
        "as_of_node_id": int(candidates.get("max_node_id", -1)),
        "assistant_turns": assistant_turns,
        "trigger": trigger_reason,
        "stagnant_cycles": stagnant_cycles,
        "deliverables": clean_deliverables,
        "verify_finding_ids": verify_finding_ids,
        "backbone_finding_ids": backbone_finding_ids,
        "next_explore": next_explore,
        "focus": next_explore,
        **({"synthesis_angle": synthesis_angle} if synthesis_angle else {}),
        **({"output_contract": output_contract} if output_contract else {}),
        "resolved_conflict_ids": sorted(resolved_conflicts),
        "inspected_source_ids": inspected_source_ids,
    }

    if memory_control:
        profiles = candidates.get("step_profiles") or []
        p_by_step = {p["step"]: p for p in profiles if type(p.get("step")) is int}
        wm = _summarize_working_memory(
            profiles,
            previous_organized=previous_organized,
            context_limit_tokens=context_limit_tokens,
            context_state=context_state,
        )
        latest_step = wm["latest_step"]
        protected_tail_floor = wm["protected_tail_floor"]
        prev_compacted = wm["compacted_set"]
        # Recompute still-active conflict steps after honoring newly resolved conflicts.
        if active_conflicts:
            conflict_steps = {
                s
                for c in active_conflicts
                if c.get("id") not in resolved_conflicts
                for s in (c.get("steps") or ())
                if type(s) is int
            }
        else:
            conflict_steps = {
                s for s, p in p_by_step.items() if p.get("has_unresolved_contradiction")
            }
        recent_conflict_floor = wm["recent_conflict_floor"]
        recent_conflict_steps = {s for s in conflict_steps if s >= recent_conflict_floor}
        eligible_raw = {
            s for s in p_by_step
            if s < protected_tail_floor and s not in prev_compacted and s not in recent_conflict_steps
        }

        raw_ma = parsed.get("memory_action")
        raw_decision = (
            str(raw_ma.get("decision") or "hold").strip().lower()
            if isinstance(raw_ma, dict) else "hold"
        )
        if raw_decision not in {"hold", "compact"}:
            raw_decision = "hold"
        ma_reason = (
            _sanitize_note(raw_ma.get("reason"), allowed_all, 160)
            if isinstance(raw_ma, dict) else ""
        )
        raw_ids = raw_ma.get("compact_step_ids") if isinstance(raw_ma, dict) else []
        proposed_ids = sorted({
            s for s in (raw_ids if isinstance(raw_ids, list) else [])
            if type(s) is int and s in eligible_raw
        })

        decision = raw_decision
        newly_compacted: list[int] = []
        guardrail = ""

        if decision == "compact":
            newly_compacted = list(proposed_ids)
            if not newly_compacted:
                decision = "hold"
                guardrail = "no_eligible_steps"

        compacted_step_ids = sorted(prev_compacted | set(newly_compacted))
        out["memory_action"] = {
            "decision": decision,
            "newly_compacted_step_ids": newly_compacted,
            "compacted_step_ids": compacted_step_ids,
            "reason": ma_reason,
            **({"guardrail": guardrail} if guardrail else {}),
        }
        out["step_profiles"] = [
            {
                "step": p["step"],
                "est_tokens": p["est_tokens"],
                "graph_tokens": p.get("graph_tokens", 20),
                "is_data_dense": bool(p.get("is_data_dense", False)),
                "is_dead_end": p["is_dead_end"],
                "last_reused_step": p["last_reused_step"],
                "has_unresolved_contradiction": p["step"] in conflict_steps,
            }
            for p in profiles
        ]

    return out


def _call_organizer_model(
    client: Any,
    model: str,
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    retries: int = 3,
    backoff: float = 2.0,
    usage_label: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Invoke chat completions with separated `[system, user]` messages while preserving test seams."""
    call_fn = getattr(llm, "call_model", None)
    is_monkeypatched = call_fn is not None and getattr(call_fn, "__module__", "") != "bcg.construct.unified.llm"
    if is_monkeypatched or not hasattr(client, "chat"):
        extra_kw: dict[str, Any] = {}
        if call_fn is not None:
            sig = inspect.signature(call_fn)
            if "system_prompt" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                extra_kw["system_prompt"] = system_prompt
        return llm.call_model(
            client,
            model,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
            backoff=backoff,
            usage_label=usage_label,
            reasoning_effort=reasoning_effort,
            **extra_kw,
        )

    configured_temperature = getattr(client, getattr(llm, "_CLIENT_TEMPERATURE_ATTRIBUTE", "_bcg_model_temperature"), None)
    if "qwen" in model.casefold() and isinstance(configured_temperature, (int, float)):
        temperature = float(configured_temperature)
    norm_temp = llm._normalize_temperature_for_model(model, temperature)
    if model.lower().startswith("gpt-6") and norm_temp is not None:
        norm_temp = 1
    eff_effort = llm.resolve_reasoning_effort(model, reasoning_effort)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if "qwen" in model.casefold():
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": eff_effort != "none"}}
    else:
        kwargs["reasoning_effort"] = eff_effort
    if norm_temp is not None:
        kwargs["temperature"] = norm_temp
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    full_audit_text = f"{system_prompt}\n\n{user_prompt}"
    with contextlib.suppress(Exception):
        llm._log_prompt(
            {
                "ts": datetime.now(UTC).isoformat(),
                "model": model,
                "label": usage_label,
                "max_tokens": max_tokens,
                "temperature": norm_temp,
                "reasoning_effort": eff_effort,
                "system_prompt_len": len(system_prompt),
                "prompt_len": len(user_prompt),
                "system_prompt": system_prompt,
                "prompt": user_prompt,
            }
        )
    create_with_charge = getattr(llm, "create_chat_with_charge", None)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            if callable(create_with_charge):
                resp, charge = create_with_charge(client, kwargs)
                llm._record_usage(resp, model=model, prompt=full_audit_text, label=usage_label, charge=charge)
            else:
                resp = client.chat.completions.create(**kwargs)
                llm._record_usage(resp, model=model, prompt=full_audit_text, label=usage_label)
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
            print(f"    [retry {attempt + 1}/{retries}] {type(e).__name__}: {e}", file=sys.stderr)
            if attempt < retries - 1:
                time.sleep(backoff**attempt)
    raise RuntimeError(f"All retries failed: {last_err}")


def organize_task_state(
    *,
    client: Any,
    model: str,
    snapshot: dict[str, Any],
    original_task: str,
    previous_organized: dict[str, Any] | None,
    organizer_cfg: dict[str, Any],
    assistant_turns: int,
    turn_index: int,
    trigger_reason: str,
    max_tokens: int | None = None,
    default_reasoning_effort: str | None = None,
    candidates: dict[str, Any] | None = None,
    context_state: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Run one grounded organizer LLM call and return the validated overlay."""
    if not original_task.strip():
        return None
    pool = (
        candidates
        if candidates is not None
        else collect_organizer_candidates(snapshot, previous_organized=previous_organized)
    )
    memory_control = bool(organizer_cfg.get("memory_control"))
    context_limit_tokens = int(organizer_cfg.get("context_limit_tokens") or 0)
    system_prompt = build_organizer_system_prompt(memory_control=memory_control)
    user_prompt = build_organizer_prompt(
        original_task,
        pool,
        previous_organized,
        assistant_turns=assistant_turns,
        memory_control=memory_control,
        context_limit_tokens=context_limit_tokens,
        context_state=context_state,
    )
    effort = organizer_cfg.get("reasoning_effort") or default_reasoning_effort
    json_limit = int(organizer_cfg.get("max_output_tokens", 4096))
    token_cap = _extraction_token_limit(model, effort, max_tokens, json_limit)
    raw = _call_organizer_model(
        client,
        model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        max_tokens=token_cap,
        usage_label=f"t{turn_index}.task_state_organizer",
        reasoning_effort=effort,
    )
    parsed = parse_and_validate_organized_state(
        raw,
        pool,
        assistant_turns=assistant_turns,
        trigger_reason=trigger_reason,
        previous_organized=previous_organized,
        memory_control=memory_control,
        context_limit_tokens=context_limit_tokens,
        context_state=context_state,
    )
    if parsed is None and str(effort or "").strip().lower() in {"high", "xhigh"}:
        # Fallback retry if high-effort internal reasoning exhausted token_cap before closing JSON.
        fallback_cap = _extraction_token_limit(model, "medium", max_tokens, json_limit)
        raw_retry = _call_organizer_model(
            client,
            model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=fallback_cap,
            usage_label=f"t{turn_index}.task_state_organizer",
            reasoning_effort="medium",
        )
        parsed = parse_and_validate_organized_state(
            raw_retry,
            pool,
            assistant_turns=assistant_turns,
            trigger_reason=trigger_reason,
            previous_organized=previous_organized,
            memory_control=memory_control,
            context_limit_tokens=context_limit_tokens,
            context_state=context_state,
        )
    return parsed
