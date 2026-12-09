"""Grounded, periodic LLM task-state organizer for Unified BCG.

Instead of rewriting raw transcripts or inventing free-form summaries, this
stage inspects the deterministic candidate pool already anchored to real
``[Bn]`` belief IDs and ``ROOT`` (the original user request), then emits a
strictly validated JSON overlay:
  * deliverable checklist mapped to supporting ``[Bn]`` IDs (`covered` /
    `partial` / `missing` / `blocked`),
  * conservative ``drop_finding_ids`` (pruning only superseded duplicates or
    disproved process chatter while preserving concrete URLs, source IDs, and
    quantitative findings by default),
  * semantically unresolved ``keep_gap_ids`` vs ``retired_gap_ids``,
  * ``completed_subtask_ids``,
  * optional tactical ``strategy_note`` on repeated tool blocks/loops, and
  * stagnation circuit breaker + ``ready_to_write`` + ``readiness_reason`` so
    tasks with unobtainable external series stop burning search quota.

Every output ID is verified against the candidate snapshot; invalid IDs are
dropped and malformed responses fall back cleanly without failing the turn.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from . import llm
from .extract import _extraction_token_limit
from .task_state import (
    _ACTIVE_GAP_HORIZON,
    _ATTEMPT_FAILURE_RE,
    _DONE_STATUSES,
    _GAP_BOILERPLATE_WORDS,
    _INVENTORY_WORDS,
    _TOOL_BLOCKED_RE,
    _TOOL_FAILED_RE,
    READABLE_VERSIONS,
    _call_target,
    _content_tokens,
    _display,
    _distinct,
    _gap_text,
    _is_generic_action,
    _normalize_attempt_target,
    _task_node_view,
    _turn,
    build_task_state,
    is_eligible_finding_node,
)

DEFAULT_ORGANIZER_CONFIG: dict[str, Any] = {
    "enabled": False,
    "min_turns": 4,
    "interval_turns": 4,
    "max_output_tokens": 2560,
    "reasoning_effort": None,
    "trigger_mode": "periodic",
    "memory_control": False,
    "context_limit_tokens": 0,
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S | re.I)
_BREF_RE = re.compile(r"\[B(\d+)\]")
_REUSE_NOTE_RE = re.compile(r"^\[(?:reuses_source|same_source):(S\d{1,3})\]", re.I)
_INTERNAL_ID_ENT_RE = re.compile(r"^(?:s\d{1,3}|b\d{1,4}|t\d{1,4}|step\s*\d+)$", re.I)
_ENT_TOKEN_RE = re.compile(r"[a-z0-9]{3,}|[\u4e00-\u9fff]{2,}", re.I)
_TOOL_ENTITY_STOP = frozenset({
    "web_search", "web_fetch", "read_source", "find_in_source", "run_python_code",
    "bcg_recover", "bash", "grep_search", "glob_search", "download_file", "recover_result",
    "tool", "search", "fetch", "source", "sources", "python", "code", "script",
})
# Never drop findings carrying concrete downloadable file/URL/source-index leads unless superseded.
_CONCRETE_LEAD_RE = re.compile(
    r"https?://|\bS\d{1,3}(?:\.txt)?\b|\.(?:csv|xlsx?|tsv|zip|parquet)\b|fredgraph|raw\.githubusercontent",
    re.I,
)


def _domain_entity_tokens(entities: list[str]) -> list[str]:
    """Tokenize cleaned domain entities so phrase variants share topic tokens."""
    toks: set[str] = set()
    for ent in entities:
        el = ent.strip().lower()
        if not el or el in _TOOL_ENTITY_STOP or _INTERNAL_ID_ENT_RE.match(el):
            continue
        for w in _ENT_TOKEN_RE.findall(el):
            wl = w.lower()
            if wl not in _TOOL_ENTITY_STOP and not _INTERNAL_ID_ENT_RE.match(wl):
                toks.add(wl)
    return sorted(toks)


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


def _collect_step_profiles(
    snapshot: dict[str, Any],
    nodes: dict[int, dict[str, Any]],
    *,
    eligible_finding_ids: set[int],
    closed_gap_sources: set[int],
    trajectory: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic per-step profiles from BCG nodes, edges, and raw turn lengths."""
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
    else:
        # Derive steps directly from snapshot nodes when raw trajectory is absent.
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

    if not step_turn_ids:
        return []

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
    for edge in snapshot.get("relations") or ():
        if not isinstance(edge, dict):
            continue
        fid, tid = edge.get("from_id"), edge.get("to_id")
        if fid not in node_step or tid not in node_step:
            continue
        fs, ts = node_step[fid], node_step[tid]
        etype = edge.get("type")
        if etype == "contradicts":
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
                    if (
                        len(ek) >= 3
                        and ek not in seen_ent
                        and ek not in _TOOL_ENTITY_STOP
                        and not _INTERNAL_ID_ENT_RE.match(ek)
                    ):
                        seen_ent.add(ek)
                        step_entities.append(ek)
                        if len(step_entities) >= 8:
                            break

        reused_list = sorted(reused_by.get(s, ()))
        is_dead_end = bool(tool_counts) and not fact_ids and (
            (tool_result_nodes > 0 and bad_tool_results == tool_result_nodes) or tool_result_nodes == 0
        )
        cleaned_entities = step_entities[:8]
        profiles.append({
            "step": s,
            "turn_ids": list(step_turn_ids[s]),
            "est_tokens": max(60, step_raw_chars.get(s, 0) // 4 + 16),
            "tools": dict(sorted(tool_counts.items())),
            "fact_ids": sorted(fact_ids),
            "created_sources": sorted(created_sids),
            "reused_sources": sorted(reused_sources.get(s, ())),
            "reused_by_steps": reused_list,
            "last_reused_step": reused_list[-1] if reused_list else s,
            "is_dead_end": is_dead_end,
            "has_unresolved_contradiction": s in contradiction_steps,
            "entities": cleaned_entities,
            "entity_tokens": _domain_entity_tokens(cleaned_entities),
            "task_ids": sorted(step_tasks),
            "max_node_id": max_nid,
            "has_conclusion": has_conclusion,
            "has_closure": has_closure,
        })
    return profiles


def collect_organizer_candidates(
    snapshot: dict[str, Any],
    *,
    trajectory: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the grounded `[Bn]` candidate pool from the full graph snapshot."""
    state = snapshot.get("task_state") or {}
    if state.get("version") not in READABLE_VERSIONS:
        state = build_task_state(snapshot)
    elif state.get("version") == 1:
        hops = state.get("max_hops", 3)
        state = build_task_state(snapshot, max_hops=hops if type(hops) is int and hops >= 0 else 3)

    nodes = _task_node_view(snapshot.get("nodes", []))
    max_node_id = max(nodes.keys(), default=-1)
    root = state.get("root") or {}
    tasks = {
        t["belief_id"]: t
        for t in state.get("nodes", [])
        if t.get("kind") == "task" and t.get("belief_id") in nodes
    }
    active_tasks = {i: t for i, t in tasks.items() if t["status"] not in _DONE_STATUSES}

    constraints: list[tuple[int, str]] = []
    distinct_active_task_ids = _distinct(
        list(active_tasks), nodes, cover_threshold=0.72, jaccard_threshold=0.62,
    )[-24:]
    active_subtasks = [
        {
            "id": active_tasks[i]["id"],
            "belief_id": i,
            "status": active_tasks[i]["status"],
            "text": _display(nodes[i]),
        }
        for i in distinct_active_task_ids
    ]

    task_gap_ids = {i for t in active_tasks.values() for i in t.get("open_gap_ids", []) if i in nodes}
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
    shown_header = {i for i, _ in constraints} | set(tasks)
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
    if len(dedup_findings) > 44:
        conclusions = [i for i in dedup_findings if nodes[i]["task_role"] == "conclusion"]
        evidences = [i for i in dedup_findings if nodes[i]["task_role"] != "conclusion"]
        keep_concl = conclusions[-16:]
        remaining_slots = 44 - len(keep_concl)
        # Prioritize concrete URL/source-ID/quantitative evidence alongside recent findings.
        ranked_ev = sorted(
            evidences,
            key=lambda i: (
                bool(_CONCRETE_LEAD_RE.search(str(nodes[i].get("belief") or ""))),
                nodes[i].get("role") == "tool",
                i,
            ),
        )
        keep_set = set(keep_concl) | set(ranked_ev[-remaining_slots:])
        dedup_findings = sorted(keep_set)

    candidate_findings = [
        {
            "id": i,
            "turn": _turn(nodes[i]),
            "role": nodes[i]["task_role"],
            "source_role": nodes[i].get("role") or "assistant",
            "text": _display(nodes[i]),
            "has_concrete_lead": bool(_CONCRETE_LEAD_RE.search(str(nodes[i].get("belief") or ""))),
        }
        for i in dedup_findings
    ]

    active_task_gaps = [
        i for i in sorted(task_gap_ids - failure_notes)
        if i not in shown_header and not _is_generic_action(_display(nodes[i]))
    ]
    recent_global_gaps = sorted(
        (
            i for i in global_gap_ids - task_gap_ids - failure_notes
            if i not in shown_header and not _is_generic_action(_display(nodes[i]))
        ),
        reverse=True,
    )[: max(_ACTIVE_GAP_HORIZON, 12)]
    dedup_gaps = _distinct(
        [*active_task_gaps, *recent_global_gaps],
        nodes,
        cover_threshold=0.80,
        jaccard_threshold=0.70,
        extra_stop=_GAP_BOILERPLATE_WORDS,
    )[-18:]
    candidate_gaps = [
        {
            "id": i,
            "turn": _turn(nodes[i]),
            "text": _gap_text(nodes[i]) or _display(nodes[i]),
        }
        for i in dedup_gaps
    ]

    calls = {
        n["tool_call_id"]: i
        for i, n in nodes.items()
        if n.get("extraction_method") == "rule_tool_call" and n.get("tool_call_id")
    }
    raw_attempts: list[tuple[int, str, str, str, str, frozenset[str]]] = []
    for _, n in sorted(nodes.items()):
        body = str(n.get("belief") or "")
        if n.get("role") != "tool" or n.get("tool_call_id") not in calls:
            continue
        outcome = (
            "blocked" if _TOOL_BLOCKED_RE.search(body)
            else "failed" if _TOOL_FAILED_RE.search(body)
            else ""
        )
        aid = calls[n["tool_call_id"]]
        action = nodes[aid]
        tname = str(action.get("tool_name") or "tool")
        target = str(
            action.get("query") or action.get("url") or _call_target(str(action.get("belief") or ""))
        ).strip()
        if not outcome or not target:
            continue
        norm = _normalize_attempt_target(tname, target)
        raw_attempts.append((aid, tname, outcome, target, norm, _content_tokens(target)))

    clusters: list[list[Any]] = []
    for aid, tname, outcome, target, norm, sig in reversed(raw_attempts):
        matched = None
        for cluster in clusters:
            c_tname, c_outcome, c_norms, c_sig = cluster[1], cluster[2], cluster[4], cluster[5]
            if tname != c_tname or outcome != c_outcome:
                continue
            if norm in c_norms or (
                tname == "web_search"
                and sig
                and c_sig
                and (
                    len(sig & c_sig) / max(1, len(sig | c_sig)) >= 0.50
                    or len(sig & c_sig) / len(sig) >= 0.65
                )
            ):
                matched = cluster
                break
        if matched is not None:
            matched[4].add(norm)
            matched[6] += 1
        else:
            clusters.append([aid, tname, outcome, target, {norm}, sig, 0])

    failed_attempts = [
        {
            "id": aid,
            "tool": tname,
            "outcome": outcome,
            "target": target[:220],
            "extra_count": extra_count,
        }
        for aid, tname, outcome, target, _, _, extra_count in reversed(clusters)
    ]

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
    step_profiles = _collect_step_profiles(
        snapshot,
        nodes,
        eligible_finding_ids=set(raw_findings),
        closed_gap_sources=closed_gap_sources,
        trajectory=trajectory,
    )

    return {
        "max_node_id": max_node_id,
        "all_node_ids": set(nodes.keys()),
        "all_evidence_ids": set(raw_findings),
        "constraints": constraints,
        "active_subtasks": active_subtasks,
        "candidate_findings": candidate_findings,
        "candidate_gaps": candidate_gaps,
        "failed_attempts": failed_attempts,
        "raw_attempt_ids": [a[0] for a in raw_attempts],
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
    cold_steps = [
        p for p in raw_steps
        if p["step"] < latest_step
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

    remaining_tokens = max(0, limit_tokens - current_tokens) if limit_tokens > 0 else 0
    hs_raw = cs.get("headroom_steps")
    if limit_tokens > 0 and isinstance(hs_raw, (int, float)) and not isinstance(hs_raw, bool) and hs_raw >= 0:
        headroom_steps: float | None = round(float(hs_raw), 1)
    elif limit_tokens > 0:
        headroom_steps = round(remaining_tokens / max(500, recent_step_tokens), 1)
    else:
        headroom_steps = None

    steps_since_compaction = (
        int(cs["steps_since_last_compaction"])
        if type(cs.get("steps_since_last_compaction")) is int and cs["steps_since_last_compaction"] >= 0
        else None
    )
    return {
        "latest_step": latest_step,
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
        "headroom_steps": headroom_steps,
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
) -> tuple[bool, str]:
    """Decide whether to wake TSG Organizer (periodic cadence or BCG event-driven)."""
    if not cfg.get("enabled"):
        return False, "disabled"
    min_turns = int(cfg.get("min_turns", 4))
    interval = int(cfg.get("interval_turns", 4))
    if assistant_turns < min_turns:
        return False, "before_min_turns"
    max_node_id = int(candidates.get("max_node_id", -1))
    if max_node_id <= last_organized_node_id:
        return False, "no_new_nodes"
    if not candidates.get("candidate_findings") and not candidates.get("candidate_gaps"):
        return False, "empty_candidates"
    if cfg.get("trigger_mode") != "event":
        if last_organized_assistant_turn <= 0:
            return True, "initial"
        if assistant_turns - last_organized_assistant_turn >= interval:
            return True, "interval"
        return False, "cooldown"

    # Event-driven wakeup guided purely by deterministic BCG signals.
    if last_organized_assistant_turn <= 0:
        return True, "initial_event"

    profiles = candidates.get("step_profiles") or []
    ctx_limit = int(cfg.get("context_limit_tokens") or 0)
    wm = _summarize_working_memory(
        profiles,
        previous_organized=previous_organized,
        context_limit_tokens=ctx_limit,
        context_state=context_state,
    )
    raw_steps = wm["raw_steps"]
    latest_step = wm["latest_step"] or assistant_turns
    steps_since = assistant_turns - last_organized_assistant_turn

    eff_limit = wm["limit_tokens"]
    headroom_steps = wm["headroom_steps"]
    if eff_limit > 0 and steps_since >= 2 and (
        (headroom_steps is not None and headroom_steps <= 3.0)
        or wm["current_tokens"] >= int(eff_limit * 0.85)
    ):
        return True, "pressure_event"
    if steps_since < 2:
        return False, "event_cooldown"

    new_steps = [p for p in profiles if p["step"] > last_organized_assistant_turn]
    if any(p.get("has_closure") for p in new_steps):
        return True, "closure_event"

    # Topic / focus shift: latest step shares NO domain entity tokens, NO task anchors,
    # and NO cached source handles (Sx) with the prior 2 raw steps.
    if len(raw_steps) >= 3:
        cur = raw_steps[-1]
        prev_two = raw_steps[-3:-1]
        cur_toks = set(cur.get("entity_tokens") or _domain_entity_tokens(cur.get("entities") or []))
        prev_toks = {
            tok
            for p in prev_two
            for tok in (p.get("entity_tokens") or _domain_entity_tokens(p.get("entities") or []))
        }
        cur_tasks = set(cur.get("task_ids") or ())
        prev_tasks = {t for p in prev_two for t in (p.get("task_ids") or ())}
        cur_srcs = set(cur.get("created_sources") or ()) | set(cur.get("reused_sources") or ())
        prev_srcs = {
            sid
            for p in prev_two
            for sid in (*(p.get("created_sources") or ()), *(p.get("reused_sources") or ()))
        }
        if (
            cur_toks
            and prev_toks
            and not (cur_toks & prev_toks)
            and not (cur_tasks & prev_tasks)
            and not (cur_srcs & prev_srcs)
        ):
            return True, "topic_shift_event"

    uncompacted_dead = [p for p in raw_steps if p["step"] < latest_step and p.get("is_dead_end")]
    if len(uncompacted_dead) >= 2 and any(p["step"] > last_organized_assistant_turn for p in uncompacted_dead):
        return True, "dead_end_event"

    if any(p.get("has_conclusion") for p in new_steps) and (steps_since >= 3 or len(raw_steps) >= 5):
        return True, "conclusion_event"

    cold_raw = [
        p for p in raw_steps
        if p["step"] < latest_step and int(p.get("last_reused_step", p["step"])) < max(1, latest_step - 1)
    ]
    cold_tokens = sum(p["est_tokens"] for p in cold_raw)
    if len(cold_raw) >= 2 and cold_tokens >= 10_000 and steps_since >= 3:
        return True, "cold_mass_event"

    if steps_since >= 6:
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
    prev_deliverables = []
    prev_stagnant = 0
    if isinstance(previous_organized, dict):
        prev_stagnant = int(previous_organized.get("stagnant_cycles", 0))
        for d in previous_organized.get("deliverables") or ():
            if isinstance(d, dict) and d.get("item"):
                prev_deliverables.append(
                    {"item": d["item"], "status": d.get("status"), "evidence_ids": d.get("evidence_ids", [])}
                )

    tool_counts = candidates.get("tool_counts") or {}
    budget_summary = (
        f"assistant_turns={assistant_turns}, total_tool_calls={candidates.get('total_tool_calls', 0)}, "
        f"by_tool={json.dumps(tool_counts, ensure_ascii=False)}, prior_stagnant_cycles={prev_stagnant}"
    )

    sections: list[str] = [
        "You organize the injected `<task_state>` working memory for a long-horizon Deep Research agent.",
        "Your goal is to improve research efficiency WITHOUT losing concrete leads: help the agent see which ROOT deliverables are already satisfied, retire duplicate/resolved gaps, preserve actionable URLs/source IDs/data leads, and stop futile search loops when external datasets are genuinely unobtainable.",
        "",
        "## ORIGINAL USER REQUEST (ROOT)",
        _bounded_root(original_task),
        "",
        f"## EXECUTION PROGRESS METRICS\n{budget_summary}",
    ]
    if prev_deliverables:
        sections.extend([
            "",
            "## PREVIOUS DELIVERABLE CHECKLIST (keep decomposition stable)",
            json.dumps(prev_deliverables, ensure_ascii=False),
        ])
    if candidates["constraints"]:
        sections.extend([
            "",
            "## CONSTRAINTS",
            *(f"- [B{i}] {text}" for i, text in candidates["constraints"]),
        ])
    if candidates["active_subtasks"]:
        sections.extend([
            "",
            "## ACTIVE SUBTASKS",
            *(
                f"- [{t['id']}] (belief_id={t['belief_id']}, status={t['status']}) {_clip_organizer_item(t['text'], 240)}"
                for t in candidates["active_subtasks"]
            ),
        ])
    sections.extend([
        "",
        "## CANDIDATE FINDINGS",
        *(
            [
                f"- [B{f['id']}] (turn={f['turn']}, {f['role']}) {_clip_organizer_item(f['text'], 360)}"
                for f in candidates["candidate_findings"]
            ]
            or ["(none yet)"]
        ),
        "",
        "## CANDIDATE OPEN GAPS",
        *(
            [f"- [B{g['id']}] (turn={g['turn']}) {_clip_organizer_item(g['text'], 240)}" for g in candidates["candidate_gaps"]]
            or ["(none)"]
        ),
        "",
        "## BLOCKED OR FAILED TOOL ATTEMPTS",
        *(
            [
                f"- [B{a['id']}] (+{a['extra_count']} similar) {a['tool']}: \"{a['target']}\" -> {a['outcome']}"
                if a["extra_count"]
                else f"- [B{a['id']}] {a['tool']}: \"{a['target']}\" -> {a['outcome']}"
                for a in candidates["failed_attempts"]
            ]
            or ["(none)"]
        ),
        "",
        "## RECENT TOOL CALLS",
        *([f"- {line}" for line in candidates["recent_actions"]] or ["(none)"]),
    ])

    if memory_control and candidates.get("step_profiles"):
        profiles = candidates["step_profiles"]
        wm = _summarize_working_memory(
            profiles,
            previous_organized=previous_organized,
            context_limit_tokens=context_limit_tokens,
            context_state=context_state,
        )
        latest_step = wm["latest_step"]
        uncompacted_raw = wm["raw_steps"]
        downstream_raw = wm["downstream_raw"]
        cur_k = wm["current_tokens"] / 1000.0
        lim_tok = wm["limit_tokens"]
        if lim_tok > 0:
            pct = round(wm["current_tokens"] / lim_tok * 100)
            rem_k = wm["remaining_tokens"] / 1000.0
            window_line = f"Context window: ~{cur_k:.1f}K / {lim_tok / 1000.0:.1f}K tok (~{pct}% used, ~{rem_k:.1f}K remaining)"
            pace_line = (
                f"Recent step growth: ~{wm['recent_step_tokens'] / 1000.0:.1f}K tok/step -> "
                f"estimated headroom: ~{wm['headroom_steps']:.1f} steps before window limit"
            )
        else:
            window_line = f"Context window: ~{cur_k:.1f}K tok"
            pace_line = f"Recent step growth: ~{wm['recent_step_tokens'] / 1000.0:.1f}K tok/step"
        since_part = (
            f" ({wm['steps_since_last_compaction']} steps since last compaction)"
            if wm["steps_since_last_compaction"] is not None
            else ""
        )
        catalog_lines: list[str] = [
            window_line,
            pace_line,
            f"Already compacted steps: {wm['compacted_list'] or 'none'}{since_part}",
            f"Uncompacted raw steps: {len(uncompacted_raw)} (~{wm['raw_tokens'] / 1000.0:.1f}K raw tok; "
            f"~{wm['cold_tokens'] / 1000.0:.1f}K tok across {len(wm['cold_steps'])} cold/dead-end steps; "
            f"latest active Step {latest_step} is ALWAYS kept raw).",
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
            if p.get("has_unresolved_contradiction"):
                heat_tags.append("CONFLICT(keep raw)")
            if reused_by and reused_by[-1] >= max(1, latest_step - 2):
                heat_tags.append(f"HOT(reused@Step {','.join(str(x) for x in reused_by[-3:])})")
            elif reused_by:
                heat_tags.append(f"reused@Step {','.join(str(x) for x in reused_by[-3:])}")
            elif p.get("is_dead_end"):
                heat_tags.append("DEAD-END")
            heat = "+".join(heat_tags) if heat_tags else "cold"
            tasks_s = f" | tasks:{','.join(f'T{t}' for t in p['task_ids'][:3])}" if p.get("task_ids") else ""
            after_k = downstream_raw.get(s, 0) / 1000.0
            catalog_lines.append(
                f"- Step {s} (~{p['est_tokens'] / 1000:.1f}K tok, downstream_raw ~{after_k:.1f}K) | "
                f"{heat} | tools: {tools_s} | facts: {facts_s}{src_s}{tasks_s}"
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
        "1. `deliverables`: array of 3 to 7 checkable deliverables required by ROOT, in the SAME language as ROOT.",
        "   Each element: `{\"item\": \"...\", \"status\": \"covered\"|\"partial\"|\"missing\"|\"blocked\", \"evidence_ids\": [int, ...], \"missing_detail\": \"...\"}`.",
        "   - Mark `\"covered\"` as soon as Candidate Findings contain substantive facts/definitions/figures answering that deliverable (`evidence_ids` non-empty). Do NOT nitpick minor wording/acronym trivia on definitional items once core definitions are found — marking solved definitions `partial` wastes search quota!",
        "   - Mark `\"partial\"` when part of the required scope/calculations is present (`evidence_ids`) and obtainable work remains (`missing_detail` <= 90 chars).",
        "   - Mark `\"missing\"` when not yet attempted or still obtainable via untried sources/code (`missing_detail` <= 90 chars).",
        "   - Mark `\"blocked\"` when an external raw dataset/series has ALREADY been sought across multiple distinct channels (e.g., >= 15 assistant turns or >= 25 web_search calls) and proved inaccessible/truncated in the sandbox (`missing_detail` explains what is unavailable so the agent stops burning search quota and documents the limitation cleanly).",
        "2. `drop_finding_ids`: array of integer IDs from CANDIDATE FINDINGS to REMOVE (conservative blacklist).",
        "   - By default KEEP findings! ONLY put an ID in `drop_finding_ids` if it is (a) an older partial/duplicate statement superseded by a more complete `[Bm]` in Candidate Findings, or (b) generic process narration with zero domain facts.",
        "   - NEVER drop a finding that names specific URLs, cached source IDs (`S5`, `S12`, `S15`), downloadable CSV/GitHub/API paths, file formats, or quantitative numbers unless a newer `[Bm]` already contains that exact information.",
        "3. `keep_gap_ids` and `retired_gap_ids`: partition CANDIDATE OPEN GAPS.",
        "   - Retire any gap already answered by Candidate Findings (including cross-language matches) OR belonging to a `blocked` unobtainable dataset.",
        "   - Collapse duplicate gaps expressing the same missing work to the single clearest ID in `keep_gap_ids`.",
        "4. `completed_subtask_ids`: integer `belief_id`s from ACTIVE SUBTASKS already fulfilled by Candidate Findings.",
        "5. `strategy_note`: string (<= 180 chars, same language as ROOT). Leave `\"\"` if progress is healthy.",
        "   - If raw CSV/series download is needed, suggest concrete direct file endpoints (e.g. `fred.stlouisfed.org/graph/fredgraph.csv?id=...`, `cdn.cboe.com/api/global/us_indices/daily_prices/...`, GitHub raw CSV, or writing Python on cached `S*` files) rather than repeating broad web_search queries.",
        "   - If datasets are `blocked` after extensive searches, explicitly tell the agent to STOP searching and write the structured final report using available literature/cached evidence.",
        "6. `ready_to_write`: boolean, and `readiness_reason`: string (<= 140 chars, same language as ROOT).",
        "   - Set `ready_to_write: true` when every deliverable is `\"covered\"` OR every non-covered deliverable is `\"blocked\"` after sufficient multi-channel attempts.",
        "   - Otherwise `false`, and `readiness_reason` names the single most productive next action (e.g. direct CSV fetch / Python calculation, NOT re-searching covered definitions).",
    ])
    if memory_control:
        sections.extend([
            "7. `memory_action`: object `{\"decision\": \"hold\"|\"compact\", \"compact_step_ids\": [int, ...], \"reason\": \"...\"}`.",
            "   Autonomously decide whether to leave the live raw transcript untouched (`\"hold\"`) or fold selected steps from UNCOMPACTED RAW STEPS into immutable `<belief_graph>` blocks (`\"compact\"`). Non-contiguous targeted selection is supported so active raw steps stay verbatim in place.",
            "   Weigh the BCG step signals together with `estimated headroom` and prefix-cache cost:",
            "   - Prefix-cache & detail trade-off: folding an earlier step invalidates KV-cache prefix reuse for EVERY uncompacted step after it (`downstream_raw`) and replaces verbatim tables/quotes with concise belief nodes (cached `/sources/Sx.txt` files remain readable via `find_in_source`/`read_source`). Fewer, larger consolidations preserve far better cache efficiency and analytical depth than frequent piecemeal folds.",
            "   - Prefer `\"hold\"` (`compact_step_ids: []`) when `estimated headroom` is still comfortable AND folding a small cold prefix would force a much larger active `downstream_raw` span to re-prefill, or while the active investigation thread is still mid-flight. Choosing `\"hold\"` still updates `<task_state>` on the server without disrupting the agent's cached context.",
            "   - Choose `\"compact\"` when `estimated headroom` is tightening OR a substantial volume of settled/dead-end steps has accumulated at a natural research boundary (completed deliverable, topic shift, or failed branch). When compacting, consolidate ALL currently cold, settled, and `DEAD-END` steps in a single sweep so subsequent turns can run undisturbed for several steps.",
            "   - Always KEEP RAW (exclude from `compact_step_ids`): the latest step, `HOT` steps referenced by recent turns, `CONFLICT` steps with unresolved contradictions, and raw steps whose exact tables/figures are actively needed for `partial` or `missing` deliverables.",
            "   - `reason` <= 140 chars in the same language as ROOT.",
        ])
    sections.append("Never invent `[Bn]` IDs outside the lists above. Output raw JSON only.")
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


def _sanitize_note(value: Any, allowed_all_ids: set[int], max_chars: int) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split()).strip()
    if not text or text.lower() in {"none", "null", "n/a"}:
        return ""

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
    """Validate every ID and enforce grounding + anti-premature-stop + stagnation invariants."""
    parsed = _extract_json_dict(raw_text)
    if parsed is None:
        return None

    finding_by_id = {f["id"]: f for f in candidates.get("candidate_findings", ())}
    allowed_findings = set(finding_by_id)
    allowed_gaps = {g["id"] for g in candidates.get("candidate_gaps", ())}
    allowed_subtasks = {t["belief_id"] for t in candidates.get("active_subtasks", ())}
    allowed_all = set(candidates.get("all_node_ids", ()))
    all_evidence_ids = set(candidates.get("all_evidence_ids", ()))
    allowed_evidence = (
        allowed_findings
        | all_evidence_ids
        | allowed_subtasks
        | {c[0] for c in candidates.get("constraints", ())}
        | {a["id"] for a in candidates.get("failed_attempts", ())}
    )

    clean_deliverables: list[dict[str, Any]] = []
    cited_findings: set[int] = set()
    raw_deliverables = parsed.get("deliverables")
    if isinstance(raw_deliverables, list):
        for entry in raw_deliverables[:8]:
            if not isinstance(entry, dict):
                continue
            item = _sanitize_note(entry.get("item"), allowed_all, 140)
            if not item:
                continue
            raw_eids = entry.get("evidence_ids")
            eids = sorted({
                i for i in (raw_eids if isinstance(raw_eids, list) else [])
                if type(i) is int and i in allowed_evidence
            })
            status = str(entry.get("status") or "missing").strip().lower()
            if status not in {"covered", "partial", "missing", "blocked"}:
                status = "missing"
            # Grounding invariant: covered/partial require real [Bn] evidence;
            # blocked requires actual failed/blocked attempts and sufficient exploration.
            if status in {"covered", "partial"} and not eids:
                status = "missing"
            if status == "blocked" and (assistant_turns < 10 or len(candidates.get("failed_attempts", ())) < 2):
                status = "missing"
            missing_detail = (
                "" if status == "covered"
                else _sanitize_note(entry.get("missing_detail"), allowed_all, 110)
            )
            cited_findings.update(i for i in eids if i in allowed_findings)
            clean_deliverables.append({
                "item": item,
                "status": status,
                "evidence_ids": eids,
                **({"missing_detail": missing_detail} if missing_detail else {}),
            })

    # Protect concrete URL/source-ID/CSV leads from accidental pruning unless superseded by newer leads.
    protected_leads = {
        fid for fid, f in finding_by_id.items() if f.get("has_concrete_lead")
    }
    has_drop = isinstance(parsed.get("drop_finding_ids"), list)
    has_keep = isinstance(parsed.get("keep_finding_ids"), list)
    if has_drop:
        dropped = {
            i for i in parsed["drop_finding_ids"]
            if type(i) is int and i in allowed_findings
        } - protected_leads
        keep_findings = (allowed_findings - dropped) | cited_findings
    elif has_keep:
        keep_findings = (
            {
                i for i in parsed["keep_finding_ids"]
                if type(i) is int and i in allowed_findings
            }
            | cited_findings
            | protected_leads
        )
    else:
        return None

    if allowed_findings and not keep_findings and not clean_deliverables:
        return None

    has_keep_gaps = isinstance(parsed.get("keep_gap_ids"), list)
    has_retired_gaps = isinstance(parsed.get("retired_gap_ids"), list)
    raw_keep_gaps = {
        i for i in (parsed.get("keep_gap_ids") if has_keep_gaps else [])
        if type(i) is int and i in allowed_gaps
    }
    raw_retired_gaps = {
        i for i in (parsed.get("retired_gap_ids") if has_retired_gaps else [])
        if type(i) is int and i in allowed_gaps
    }
    if has_keep_gaps:
        keep_gaps = raw_keep_gaps - raw_retired_gaps
        retired_gaps = allowed_gaps - keep_gaps
    elif has_retired_gaps:
        retired_gaps = raw_retired_gaps
        keep_gaps = allowed_gaps - retired_gaps
    else:
        keep_gaps = set(allowed_gaps)
        retired_gaps = set()

    raw_subtasks = parsed.get("completed_subtask_ids")
    completed_subtasks = {
        i for i in (raw_subtasks if isinstance(raw_subtasks, list) else [])
        if type(i) is int and i in allowed_subtasks
    }

    # Honest stagnation accounting across BOTH assistant and tool evidence (never forcibly mutating missing -> blocked).
    covered_count = sum(1 for d in clean_deliverables if d["status"] == "covered")
    stagnant_cycles = 0
    if isinstance(previous_organized, dict):
        prev_covered = sum(
            1 for d in (previous_organized.get("deliverables") or ())
            if isinstance(d, dict) and d.get("status") == "covered"
        )
        prev_as_of = int(previous_organized.get("as_of_node_id", -1))
        new_evidence_count = sum(1 for fid in (keep_findings | all_evidence_ids) if fid > prev_as_of)
        if covered_count <= prev_covered and new_evidence_count == 0:
            stagnant_cycles = int(previous_organized.get("stagnant_cycles", 0)) + 1

    strategy_note = _sanitize_note(parsed.get("strategy_note"), allowed_all, 220)
    readiness_reason = _sanitize_note(parsed.get("readiness_reason"), allowed_all, 180)
    ready_to_write = bool(parsed.get("ready_to_write") is True)
    searches_used = int((candidates.get("tool_counts") or {}).get("web_search", 0))

    # Anti-premature-stop invariant: never signal ready_to_write if actionable missing deliverables remain.
    if not clean_deliverables or any(d["status"] == "missing" for d in clean_deliverables):
        ready_to_write = False
    elif all(d["status"] == "blocked" for d in clean_deliverables):
        ready_to_write = assistant_turns >= 14 and (stagnant_cycles >= 2 or searches_used >= 20)
    elif not any(d["status"] == "covered" for d in clean_deliverables) or (
        any(d["status"] == "partial" for d in clean_deliverables) and assistant_turns < 10
    ):
        ready_to_write = False

    out: dict[str, Any] = {
        "version": 1,
        "as_of_node_id": int(candidates.get("max_node_id", -1)),
        "assistant_turns": assistant_turns,
        "trigger": trigger_reason,
        "stagnant_cycles": stagnant_cycles,
        "deliverables": clean_deliverables,
        "keep_finding_ids": sorted(keep_findings),
        "keep_gap_ids": sorted(keep_gaps),
        "retired_gap_ids": sorted(retired_gaps),
        "completed_subtask_ids": sorted(completed_subtasks),
        "strategy_note": strategy_note,
        "ready_to_write": ready_to_write,
        "readiness_reason": readiness_reason,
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
        prev_compacted = wm["compacted_set"]
        conflict_steps = {
            s for s, p in p_by_step.items() if p.get("has_unresolved_contradiction")
        }
        eligible_raw = {
            s for s in p_by_step
            if s < latest_step and s not in prev_compacted and s not in conflict_steps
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
                "is_dead_end": p["is_dead_end"],
                "last_reused_step": p["last_reused_step"],
                "has_unresolved_contradiction": p["has_unresolved_contradiction"],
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
    pool = candidates if candidates is not None else collect_organizer_candidates(snapshot)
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
    json_limit = int(organizer_cfg.get("max_output_tokens", 2560))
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
