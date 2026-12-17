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

import json
import re
from collections import Counter
from collections.abc import Collection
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
        is_data_dense = (not is_dead_end) and (
            has_code_tool or (est_tok >= 1800 and est_tok >= 4 * graph_tok and bool(fact_ids))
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

    # Incremental-first bounded pool (56 slots): guarantee newly added findings and
    # conflict-tainted conclusions are never squeezed out, while preserving cited evidence.
    if len(dedup_findings) > 56:
        new_ids = [i for i in dedup_findings if i > prev_as_of][-32:]
        tainted_ids = [i for i in dedup_findings if epistemic.get(i, {}).get("tainted_by_conflicts")][-8:]
        keep_set = set(new_ids) | set(tainted_ids)
        remaining = max(0, 96 - len(keep_set))
        if remaining > 0:
            older = [i for i in dedup_findings if i not in keep_set]
            ranked_older = sorted(
                older,
                key=lambda i: (
                    i in prev_cited,
                    epistemic.get(i, {}).get("tier") == "high",
                    nodes[i]["task_role"] == "conclusion",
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
    cold_steps = [
        p for p in raw_steps
        if p["step"] < protected_tail_floor
        and not p.get("has_unresolved_contradiction")
        and (
            bool(p.get("is_dead_end"))
            or not (
                (p.get("reused_by_steps") or [])
                and int(p["reused_by_steps"][-1]) >= max(1, latest_step - 2)
            )
        )
    ]
    cold_tokens = sum(int(p.get("est_tokens") or 0) for p in cold_steps)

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
    below_compaction_watermark = bool(
        limit_tokens > 0
        and telemetry_source == "client"
        and current_tokens < int(limit_tokens * 0.80)
    )
    return {
        "latest_step": latest_step,
        "protected_tail_floor": protected_tail_floor,
        "below_compaction_watermark": below_compaction_watermark,
        "compacted_set": compacted_set,
        "compacted_list": sorted(compacted_set),
        "raw_steps": raw_steps,
        "raw_tokens": raw_tokens,
        "downstream_raw": downstream_raw,
        "cold_steps": cold_steps,
        "cold_tokens": cold_tokens,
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
    if assistant_turns < min_turns:
        return False, "before_min_turns"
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
        if last_organized_assistant_turn <= 0:
            return True, "initial"
        if assistant_turns - last_organized_assistant_turn >= interval:
            return True, "interval"
        return False, "cooldown"

    # Model-guided event wakeup: initial setup, low headroom pressure,
    # Graph-LLM phase_boundary flag, newly deep-read cached source Sx,
    # or periodic heartbeat fallback aligned to interval_turns.
    if last_organized_assistant_turn <= 0:
        return True, "initial_event"

    steps_since = assistant_turns - last_organized_assistant_turn
    if steps_since < 2:
        return False, "event_cooldown"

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
    if eff_limit > 0 and (
        (
            headroom_steps is not None
            and headroom_steps <= 3.0
            and wm["current_tokens"] >= int(eff_limit * 0.80)
        )
        or wm["current_tokens"] >= int(eff_limit * 0.85)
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


def _bounded_root(text: str, limit: int = 3600) -> str:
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
        floor_note = (
            ' [below 80% compaction floor — refresh <task_state> only; keep memory_action.decision="hold"]'
            if wm["below_compaction_watermark"]
            else ""
        )
        window_line = f"Context window: ~{cur_k:.1f}K / {lim_tok / 1000.0:.1f}K tok (~{pct}% used, ~{rem_k:.1f}K remaining){floor_note}"
        typ_part = (
            f" (typical median pace: ~{wm['median_step_tokens'] / 1000.0:.1f}K tok/step -> ~{wm['typical_headroom_steps']:.1f} typical steps)"
            if wm.get("typical_headroom_steps") is not None
            else ""
        )
        pace_line = (
            f"Recent step growth: ~{wm['recent_step_tokens'] / 1000.0:.1f}K tok/step -> "
            f"estimated headroom: ~{wm['headroom_steps']:.1f} steps before window limit{typ_part}"
        )
    else:
        window_line = f"Context window: ~{cur_k:.1f}K tok"
        pace_line = f"Recent step growth: ~{wm['recent_step_tokens'] / 1000.0:.1f}K tok/step"
    since_part = (
        f" ({wm['steps_since_last_compaction']} steps since last compaction)"
        if wm["steps_since_last_compaction"] is not None
        else ""
    )
    protected_label = (
        f"Steps {protected_tail_floor}..{latest_step} are"
        if protected_tail_floor < latest_step
        else f"Step {latest_step} is"
    )
    catalog_lines: list[str] = [
        window_line,
        pace_line,
        f"Already compacted steps: {wm['compacted_list'] or 'none'}{since_part}",
        f"Uncompacted raw steps: {len(uncompacted_raw)} (~{wm['raw_tokens'] / 1000.0:.1f}K raw tok; "
        f"~{wm['cold_tokens'] / 1000.0:.1f}K tok across {len(wm['cold_steps'])} cold/dead-end steps; "
        f"recent active {protected_label} ALWAYS kept raw).",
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
            heat_tags.append("CONFLICT(keep raw)")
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
        g_tok_k = int(p.get("graph_tokens") or 20) / 1000.0
        catalog_lines.append(
            f"- Step {s} (~{p['est_tokens'] / 1000:.1f}K raw -> ~{g_tok_k:.1f}K graph, downstream_raw ~{after_k:.1f}K) | "
            f"{heat} | tools: {tools_s} | facts: {facts_s}{src_s}{tasks_s}"
        )
    return catalog_lines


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
    prev_state, prev_stagnant = _extract_previous_state_summary(previous_organized)

    tool_counts = candidates.get("tool_counts") or {}
    budget_summary = (
        f"assistant_turns={assistant_turns}, total_tool_calls={candidates.get('total_tool_calls', 0)}, "
        f"by_tool={json.dumps(tool_counts, ensure_ascii=False)}, prior_stagnant_cycles={prev_stagnant}"
    )

    sections: list[str] = [
        "You are the global Belief Context Graph (BCG) Reasoning & Synthesis Advisor for a long-horizon Deep Research agent.",
        "Unlike raw linear chat history, BCG gives you propagated confidence scores (`high >= 0.70`, `medium 0.50-0.69`, `low < 0.50`), source authority categories (`primary_official`, `scholarly_publisher`, `general_web`, `assistant`), independent external source counts (`indep_src`), and conflict-tainted downstream dependency chains (`TAINTED_BY:[Rn]`).",
        "Use these graph-level signals for TWO balanced goals: (1) help the agent resolve genuine factual gaps, unread primary sources, low-confidence guesses, and active `[Rn]` contradictions; and (2) catalyze deep analytical synthesis by connecting high-confidence cross-step findings into explicit causal mechanisms, structural trends, and comparative insights — NEVER acting as an over-skeptical critic that discourages drawing reasoned domain conclusions.",
        "",
        "## ORIGINAL USER REQUEST (ROOT)",
        _bounded_root(original_task),
        "",
        f"## EXECUTION PROGRESS METRICS\n{budget_summary}",
    ]
    if prev_state:
        sections.extend([
            "",
            "## PREVIOUS ORGANIZED STATE (keep deliverable decomposition stable; update incrementally)",
            json.dumps(prev_state, ensure_ascii=False),
        ])

    finding_lines = _format_finding_candidate_lines(
        candidates.get("candidate_findings") or [],
        mark_new=bool(prev_state),
    )
    sections.extend([
        "",
        "## CANDIDATE FINDINGS (BCG confidence, authority, independent corroboration, and conflict tainting)",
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
        "## RECENT BLOCKED OR FAILED TOOL ATTEMPTS",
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
        "## RECENT TOOL CALLS",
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
            "## UNCOMPACTED RAW STEPS (Working Memory State & Step Catalog)",
            *catalog_lines,
        ])

    sections.extend([
        "",
        "## INSTRUCTIONS & STRICT GROUNDING RULES",
        "Return ONLY one valid JSON object with these exact keys:",
        "1. `deliverables`: array of 3 to 7 research & analytical deliverables required by ROOT, in the SAME language as ROOT.",
        "   Each element: `{\"item\": \"...\", \"status\": \"strong\"|\"partial\"|\"contested\"|\"missing\"|\"blocked\", \"evidence_ids\": [int, ...], \"synthesis\": \"...\", \"missing_detail\": \"...\"}`.",
        "   - ONLY list checkable knowledge, data, or analytical dimensions — NEVER turn report-formatting, section-organization, or writing-style instructions (e.g., \"organize into two parts\") into a deliverable.",
        "   - Keep the decomposition stable across updates when PREVIOUS ORGANIZED STATE is provided, and cite the 3 to 8 strongest anchor `[Bn]` IDs per deliverable in `evidence_ids` (the renderer automatically expands and indexes connected cross-step `[Bn]` details under each deliverable).",
        "   - Populate `\"synthesis\"` (`<= 240` chars, same language as ROOT) for EVERY deliverable whose status is `\"strong\"`, `\"partial\"`, or `\"contested\"`: write the cross-step analytical takeaway connecting `[Bn]` findings across steps for THIS deliverable — highlighting concrete comparative differences, structural/temporal trends, or causal mechanisms (cite supporting `[Bn]` IDs explicitly; NEVER write generic filler, `[Rn]` edge codes, or \"do not generalize\" disclaimers; use `\"\"` only when status is `\"missing\"` or `\"blocked\"` without substantive evidence).",
        "   - Mark `\"strong\"` ONLY when ALL core requested sub-dimensions for this deliverable — including key named institutions, policy/technical frameworks, databases, representative cases, comparative dimensions, and primary empirical evidence — are substantively covered by `high`-confidence (`primary_official`/`scholarly_publisher`) or authoritative subject-primary/corroborated `medium`-confidence empirical findings without active external contradictions, AND both anti-premature-closure checks pass:",
        "     (a) **Quantitative / statistical definition cross-check (`indep_src` & `host`)**: For deliverables centered on macro/industry statistics, multi-year quantitative series, market/fiscal figures, or cross-country/cross-institution comparisons, do NOT mark `\"strong\"` when figures rely solely on a single secondary aggregator/compilation portal (e.g., `ourworldindata.org`, `statista.com`, `macrotrends.net`, news/blog summaries) or a single uncross-checked measurement definition (`indep_src=1` from one `host`) without checking the primary official statistical agency/yearbook/database (e.g., World Bank WDI, UN/OECD/IMF, National Bureau of Statistics, ministry communiqués/filings) for definition alignment (such as total arrivals vs overnight visitors, consolidated vs parent-only, full-scope vs above-scale). Keep `\"partial\"` until cross-checked against a primary official source or until RECENT TOOL CALLS / FAILED ATTEMPTS confirms a targeted cross-check search was already tried and no alternative official series exists. (Exceptions that MAY be marked `\"strong\"` directly without artificial government-yearbook padding: (i) a specific single study, statute, or primary filing explicitly asked for by ROOT, or standard textbook/consensus definitions; (ii) a specific company, manufacturer, product, open-source project, or non-governmental organization's own official domain/documentation or >= 2 consistent independent reliable sources covering its own specs/facts; (iii) when the target government/official portal has already failed or hit HTTP 403 >= 2 times in RECENT BLOCKED OR FAILED TOOL ATTEMPTS — or only exposed an unreadable binary cache such as raw `.xlsx`/ZIP bytes — and consistent reputable public sources such as complete encyclopedia/academic/media records already establish the exact answer without external conflict.)",
        "     (b) **Unread primary cached-source check (`src=Sx[unread]` / `preview only — unread`)**: Do NOT mark `\"strong\"` while a high-value readable text primary official report, statute, filing, or long data table `Sx` directly serving this deliverable remains `preview only — unread` (meaning only the truncated `web_fetch` preview was seen and `read_source` / `find_in_source` has not yet inspected its full tables, methodology notes, or later sections; ignore unreadable binary/garbled `.xlsx`/ZIP caches). Keep `\"partial\"` and point `missing_detail` to inspecting `Sx`.",
        "   - Mark `\"partial\"` when high-level or single-portal evidence exists yet concrete requested sub-dimensions, primary official statistical definition cross-checks, specific named entities/frameworks/databases, unread primary cached sources (`preview only — unread` / `src=Sx[unread]`), or core comparative mechanisms are still open (`missing_detail` <= 120 chars naming ONE concrete primary official source/definition check, entity, or unread `Sx` section to search or read next). **Exhausted-source & blocked-query pivot rule**: once a cached source `Sx` is marked `inspected N calls — thoroughly searched` (`N >= 4`) or confirmed to be an unreadable binary/garbled blob, any historical series, city/entity breakdown, or sub-dimension still absent from CANDIDATE FINDINGS does NOT exist in `Sx` — NEVER tell `missing_detail` or `next_explore` to keep querying that exhausted/binary `Sx`, and NEVER tell `missing_detail` or `next_explore` to keep retrying an official site that already returned permanent `blocked`/`denied (HTTP 403)`/`not found (HTTP 404)` >= 2 times when consistent public sources already verify the answer (whereas if a primary official endpoint failed only once due to a `transient timeout` or `transient server/network error` on a multi-item batch request, you MAY suggest retrying once with a narrower per-entity/smaller scope); instead either mark `\"strong\"` if verified by consistent public sources or pivot to external alternative open sources. NEVER write prohibitive disclaimers like \"prevalence is not established\", \"do not generalize\", or \"avoid concluding X\".",
        "   - Mark `\"contested\"` when an active unresolved conflict between externally backed findings or `TAINTED_BY` premise directly affects this deliverable (`missing_detail` names the conflicting `[Bn]` claims and what to verify — never write bare `R...` edge numbers). If one side of a conflict is merely an early unbacked `assistant` guess (`indep_src=0`) superseded by external evidence, or if the conflict depends solely on a source/roster that already failed or hit 403/paywalls >= 2-3 times in RECENT BLOCKED OR FAILED TOOL ATTEMPTS, do NOT keep it `\"contested\"` — retire it via `resolved_conflict_ids`.",
        "   - Mark `\"missing\"` when not yet addressed or still obtainable via untried sources/code (`missing_detail` <= 120 chars).",
        "   - Mark `\"blocked\"` (stop-loss) once RECENT BLOCKED OR FAILED TOOL ATTEMPTS shows >= 3 failed/blocked attempts for the same paywalled roster, dataset, or document with NO alternative public source covering the answer (or the same gap persisted unchanged across >= 2 stagnant cycles); objectively state what is unavailable so the report notes the limitation cleanly and the agent redirects effort to higher-value dimensions.",
        "2. `verify_finding_ids`: array of 0 to 3 highest-impact integer `[Bn]` IDs from CANDIDATE FINDINGS that are genuinely fragile — strictly `low` confidence (`< 0.50`), `TAINTED_BY:[Rn]`, or uncorroborated `assistant` numerical estimates (`indep_src=0`) — and need cross-checking. Return `[]` if none; NEVER flag untainted `high`-confidence nodes, externally sourced company/official-product `medium`-confidence specs, reputable single-paper empirical studies (having `indep_src=1` is normal for a specific study), standard textbook definitions, or requested policy designs.",
        "3. `backbone_finding_ids`: array of 0 to 8 highest-value integer `[Bn]` IDs from CANDIDATE FINDINGS (`high`-confidence primary/scholarly facts, verified `medium`-confidence empirical anchors, or key cross-step analytical insights, especially from earlier/compacted steps) that form the core reasoning backbone for final synthesis.",
        "4. `next_explore`: single concise actionable exploration target (<= 200 chars, same language as ROOT) naming the 1–2 highest-information-gain concrete search or deep-read actions while any core deliverable remains `missing`/`partial`/`contested`, quantitative series still rely on a single uncross-checked aggregator/definition without primary official verification, high-value readable `preview only — unread` primary `Sx` sources remain uninspected (specify `find_in_source` / `read_source` on `Sx`), or key frameworks/databases/agencies mentioned in snippets have not yet been investigated. **Pivot away from exhausted `Sx` and blocked query templates**: NEVER ask to re-search an `Sx` already marked `thoroughly searched` (`>= 4` calls) or binary/unreadable, NEVER ask to keep retrying a government/official host that already returned permanent `blocked` / `denied (HTTP 403)` / `not found (HTTP 404)` >= 2 times when consistent public records already answer the question (if an official endpoint failed only once with a `transient timeout` or `transient server/network error` on a batch request, retrying once with smaller per-entity scope is allowed), and when RECENT BLOCKED OR FAILED TOOL ATTEMPTS shows repeated `blocked` `web_search` queries sharing a broad keyword bundle, pivot to shorter per-entity/per-year queries or alternative official domains (e.g., government statistical communiqués `site:gov.cn`, ministry/municipal releases, or open statistical compendia). Return `\"\"` ONLY once core deliverables genuinely pass all `strong` checks and key readable primary `Sx` sources are inspected. NEVER keep chasing a paywalled/blocked item after >= 3 failures, and NEVER command the agent to stop searching early.",
        "5. `synthesis_angle`: single concise analytical synthesis spine (<= 220 chars, same language as ROOT) — ALWAYS populate once meaningful `high`- or verified `medium`-confidence findings exist (EVEN while `next_explore` is still active!), explicitly naming the key causal mechanisms, structural trends, and cross-dimension comparisons connecting verified evidence across steps so the agent always has clear analytical scaffolding whenever it writes. NEVER issue \"do not generalize / avoid concluding\" cautions.",
        "6. `resolved_conflict_ids`: array of integer `[R...]` IDs from UNRESOLVED CONFLICTS that have been settled by newer authoritative/external findings, where one side was merely an earlier unbacked `assistant` guess (`indep_src=0`) refuted by external tool evidence, or proved unresolvable due to >= 2-3 failed/blocked attempts on a 403/paywalled source (return `[]` if none).",
    ])
    if memory_control:
        sections.extend([
            "7. `memory_action`: object `{\"decision\": \"hold\"|\"compact\", \"compact_step_ids\": [int, ...], \"reason\": \"...\"}`.",
            "   Autonomously decide whether to leave the live raw transcript intact (`\"hold\"`) or fold selected steps from UNCOMPACTED RAW STEPS into immutable `<belief_graph>` blocks (`\"compact\"`). Non-contiguous targeted selection is supported so active or data-dense raw steps stay verbatim in place.",
            "   Judge compaction timing by balancing **remaining research workload against actual remaining window capacity**, step data density, and prefix-cache cost (do NOT follow a blind fixed step-count rule):",
            "   - Raw fidelity & prefix-cache principle: verbatim history preserves full tables/nuances and keeps KV-cache prefixes intact, whereas folding an earlier step invalidates prefix reuse for EVERY uncompacted step after it (`downstream_raw`) and replaces raw text with distilled belief nodes (cached `/sources/Sx.txt` files remain accessible via `find_in_source`/`read_source` and `bcg_recover`).",
            "   - When to `\"hold\"` (`compact_step_ids: []`): choose `\"hold\"` whenever (a) real window usage is below 80% of the context limit (or `remaining` tokens / `typical steps` are still comfortable and a transient spike in `Recent step growth` came from a large page fetch rather than genuine saturation), OR (b) most `deliverables` are already `strong` and the remaining `missing`/`partial`/`contested` gaps likely require fewer exploration steps than the available headroom (never fold right before convergence just to pad extra empty headroom — doing so discards verbatim data and resets prefix cache for zero gain). Choosing `\"hold\"` still refreshes `<task_state>` immediately.",
            "   - When to `\"compact\"`: choose `\"compact\"` only once window usage reaches >= 80% AND open deliverables still require substantial multi-step exploration that will genuinely exceed the remaining token budget. Once compaction is genuinely needed, batch decisively in ONE sweep (avoid 1-2 step dribbles that repeatedly reset prefix cache) so subsequent research turns run undisturbed.",
            "   - Step selection by information-loss priority: ALWAYS exclude the latest 3 active steps and unresolved `CONFLICT` steps (unless settled via `resolved_conflict_ids`). Fold lowest-loss steps first: (1) `DEAD-END` / zero-fact steps, (2) older `cold` search or overview steps whose claims are already captured in `[Bn]` nodes (`~raw` close to `~graph`), and (3) older settled narrative steps backed by cached `Sx`. Preferentially keep `DATA-DENSE(raw>>graph)` steps (carrying rich raw tables, multi-year series, or `run_python_code` calculations) verbatim in place unless space remains critically tight after folding low-loss steps.",
            "   - `reason` <= 140 chars in the same language as ROOT.",
        ])
    sections.append("Never invent `[Bn]` or `[Rn]` IDs outside the lists above. Output raw JSON only.")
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
    return text[:max_chars]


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
            item = _sanitize_note(entry.get("item"), allowed_all, 140, conflict_pair_by_id)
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
                else _sanitize_note(entry.get("synthesis"), allowed_all, 260, conflict_pair_by_id)
            )
            missing_detail = (
                "" if status == "strong"
                else _sanitize_note(entry.get("missing_detail"), allowed_all, 120, conflict_pair_by_id)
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
        200,
        conflict_pair_by_id,
    )
    synthesis_angle = _sanitize_note(parsed.get("synthesis_angle"), allowed_all, 220, conflict_pair_by_id)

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
        eligible_raw = {
            s for s in p_by_step
            if s < protected_tail_floor and s not in prev_compacted and s not in conflict_steps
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
            if wm["below_compaction_watermark"]:
                decision = "hold"
                guardrail = "below_compaction_watermark"
            else:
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
    prompt = build_organizer_prompt(
        original_task,
        pool,
        previous_organized,
        assistant_turns=assistant_turns,
        memory_control=memory_control,
        context_limit_tokens=context_limit_tokens,
        context_state=context_state,
    )
    effort = organizer_cfg.get("reasoning_effort") or default_reasoning_effort
    json_limit = int(organizer_cfg.get("max_output_tokens", 3584))
    token_cap = _extraction_token_limit(model, effort, max_tokens, json_limit)
    raw = llm.call_model(
        client,
        model,
        prompt,
        temperature=0.0,
        max_tokens=token_cap,
        usage_label=f"t{turn_index}.task_state_organizer",
        reasoning_effort=effort,
    )
    return parse_and_validate_organized_state(
        raw,
        pool,
        assistant_turns=assistant_turns,
        trigger_reason=trigger_reason,
        previous_organized=previous_organized,
        memory_control=memory_control,
        context_limit_tokens=context_limit_tokens,
        context_state=context_state,
    )
