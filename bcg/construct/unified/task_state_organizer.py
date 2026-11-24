"""Grounded, periodic LLM task-state organizer for Unified BCG.

Instead of rewriting raw transcripts or inventing free-form summaries, this
stage inspects the deterministic candidate pool already anchored to real
``[Bn]`` belief IDs and ``ROOT`` (the original user request), then emits a
strictly validated JSON overlay:
  * deliverable checklist mapped to supporting ``[Bn]`` IDs (`covered` /
    `partial` / `missing`),
  * durable ``keep_finding_ids`` (pruning superseded process/source chatter),
  * semantically unresolved ``keep_gap_ids`` vs ``retired_gap_ids``,
  * ``completed_subtask_ids``,
  * optional tactical ``strategy_note`` on repeated tool blocks/loops, and
  * anti-premature-stop ``ready_to_write`` + ``readiness_reason``.

Every output ID is verified against the candidate snapshot; invalid IDs are
dropped and malformed responses fall back cleanly without failing the turn.
"""
from __future__ import annotations

import json
import re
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
    _is_substantive_finding,
    _normalize_attempt_target,
    _task_node_view,
    _turn,
    build_task_state,
)

DEFAULT_ORGANIZER_CONFIG: dict[str, Any] = {
    "enabled": False,
    "min_turns": 3,
    "interval_turns": 3,
    "max_output_tokens": 1200,
    "reasoning_effort": None,
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S | re.I)
_BREF_RE = re.compile(r"\[B(\d+)\]")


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
    return cfg


def collect_organizer_candidates(snapshot: dict[str, Any]) -> dict[str, Any]:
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

    constraints = [
        (i, _display(nodes[i]))
        for i in sorted(nodes)
        if nodes[i]["task_role"] == "constraint" and nodes[i].get("role") in {"user", "assistant"}
    ]
    active_subtasks = [
        {
            "id": t["id"],
            "belief_id": i,
            "status": t["status"],
            "text": _display(nodes[i]),
        }
        for i, t in sorted(active_tasks.items())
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
            and n["task_role"] in {"evidence", "intermediate_conclusion", "progress", "other"}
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
        and n.get("role") == "assistant"
        and n["task_role"] in {"evidence", "intermediate_conclusion"}
        and _is_substantive_finding(n, _display(n))
    ]
    dedup_findings = _distinct(
        raw_findings,
        nodes,
        cover_threshold=0.72,
        jaccard_threshold=0.62,
        extra_stop=_INVENTORY_WORDS,
    )
    # Cap prompt size while keeping all intermediate conclusions + newest findings.
    if len(dedup_findings) > 32:
        conclusions = [i for i in dedup_findings if nodes[i]["task_role"] == "intermediate_conclusion"]
        evidences = [i for i in dedup_findings if nodes[i]["task_role"] != "intermediate_conclusion"]
        keep_set = set(conclusions[-16:]) | set(evidences[-(32 - min(16, len(conclusions))):])
        dedup_findings = sorted(keep_set)

    candidate_findings = [
        {
            "id": i,
            "turn": _turn(nodes[i]),
            "role": nodes[i]["task_role"],
            "text": _display(nodes[i]),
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

    # Recent tool actions (last 8) so the organizer can spot repetitive search loops.
    recent_actions: list[str] = []
    tool_actions = [
        (i, n) for i, n in sorted(nodes.items()) if n.get("extraction_method") == "rule_tool_call"
    ][-8:]
    for aid, action in tool_actions:
        tname = str(action.get("tool_name") or "tool")
        target = str(
            action.get("query") or action.get("url") or _call_target(str(action.get("belief") or ""))
        ).strip()
        recent_actions.append(f"[B{aid}] {tname}: {target[:140]}" if target else f"[B{aid}] {tname}")

    return {
        "max_node_id": max_node_id,
        "all_node_ids": set(nodes.keys()),
        "constraints": constraints,
        "active_subtasks": active_subtasks,
        "candidate_findings": candidate_findings,
        "candidate_gaps": candidate_gaps,
        "failed_attempts": failed_attempts,
        "raw_attempt_ids": [a[0] for a in raw_attempts],
        "recent_actions": recent_actions,
    }


def should_organize_task_state(
    cfg: dict[str, Any],
    *,
    assistant_turns: int,
    last_organized_assistant_turn: int,
    candidates: dict[str, Any],
    last_organized_node_id: int,
) -> tuple[bool, str]:
    """Decide whether to spend one organizer LLM call on this step boundary."""
    if not cfg.get("enabled"):
        return False, "disabled"
    min_turns = int(cfg.get("min_turns", 3))
    interval = int(cfg.get("interval_turns", 3))
    if assistant_turns < min_turns:
        return False, "before_min_turns"
    max_node_id = int(candidates.get("max_node_id", -1))
    if max_node_id <= last_organized_node_id:
        return False, "no_new_nodes"
    if not candidates.get("candidate_findings") and not candidates.get("candidate_gaps"):
        return False, "empty_candidates"
    if last_organized_assistant_turn <= 0:
        return True, "initial"
    if assistant_turns - last_organized_assistant_turn >= interval:
        return True, "interval"
    new_failures = sum(1 for aid in candidates.get("raw_attempt_ids", ()) if aid > last_organized_node_id)
    if new_failures >= 2:
        return True, "new_failures"
    new_items = sum(
        1 for item in (*candidates.get("candidate_findings", ()), *candidates.get("candidate_gaps", ()))
        if item["id"] > last_organized_node_id
    )
    if new_items >= 6:
        return True, "backlog"
    return False, "cooldown"


def _bounded_root(text: str, limit: int = 3600) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    head = limit * 2 // 3
    tail = limit - head
    return cleaned[:head] + "\n[...]\n" + cleaned[-tail:]


def build_organizer_prompt(
    original_task: str,
    candidates: dict[str, Any],
    previous_organized: dict[str, Any] | None,
    *,
    assistant_turns: int,
) -> str:
    prev_deliverables = []
    if isinstance(previous_organized, dict):
        for d in previous_organized.get("deliverables") or ():
            if isinstance(d, dict) and d.get("item"):
                prev_deliverables.append(
                    {"item": d["item"], "status": d.get("status"), "evidence_ids": d.get("evidence_ids", [])}
                )

    sections: list[str] = [
        "You organize the injected `<task_state>` working memory for a long-horizon Deep Research agent.",
        "Your goal is to maximize research efficiency and report completeness: help the agent see EXACTLY which required deliverables from ROOT are already backed by findings, prune obsolete process/scaffolding notes and resolved/duplicate gaps, break repetitive search loops, and signal when evidence is sufficient to write the final report.",
        "",
        "## ORIGINAL USER REQUEST (ROOT)",
        _bounded_root(original_task),
    ]
    if prev_deliverables:
        sections.extend([
            "",
            "## PREVIOUS DELIVERABLE CHECKLIST (keep decomposition stable unless a ROOT requirement was missed)",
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
                f"- [{t['id']}] (belief_id={t['belief_id']}, status={t['status']}) {t['text']}"
                for t in candidates["active_subtasks"]
            ),
        ])
    sections.extend([
        "",
        f"## CANDIDATE FINDINGS (assistant turns completed: {assistant_turns})",
        *(
            [
                f"- [B{f['id']}] (turn={f['turn']}, {f['role']}) {f['text']}"
                for f in candidates["candidate_findings"]
            ]
            or ["(none yet)"]
        ),
        "",
        "## CANDIDATE OPEN GAPS",
        *(
            [f"- [B{g['id']}] (turn={g['turn']}) {g['text']}" for g in candidates["candidate_gaps"]]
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
        "",
        "## INSTRUCTIONS & STRICT GROUNDING RULES",
        "Return ONLY one valid JSON object with these exact keys:",
        "1. `deliverables`: array of 3 to 7 checkable deliverables/sections/tables required by ROOT, written in the SAME language as ROOT.",
        "   Each element: `{\"item\": \"...\", \"status\": \"covered\"|\"partial\"|\"missing\", \"evidence_ids\": [int, ...], \"missing_detail\": \"...\"}`.",
        "   - Mark `\"covered\"` ONLY when Candidate Findings ALREADY contain the actual numbers, facts, definitions, or computed results required for that deliverable (must cite real integer IDs in `evidence_ids`). Mere plans or candidate URLs are NOT `\"covered\"`.",
        "   - Mark `\"partial\"` when some required subjects/metrics are in `evidence_ids` but specific parts are still missing (name ONLY what is missing in `missing_detail`, <= 90 chars).",
        "   - Mark `\"missing\"` when no substantive result is obtained yet (`evidence_ids`: [], concise `missing_detail` <= 90 chars).",
        "2. `keep_finding_ids`: array of integer IDs from CANDIDATE FINDINGS to retain in `<task_state>`.",
        "   - KEEP durable domain facts, quantitative results, verified definitions, confirmed dataset locations/formats, and analytical conclusions.",
        "   - DROP obsolete candidate-source speculation (e.g. 'X or Y might have data') once actual data was obtained or tested, process chatter, and older partial statements superseded by a more complete `[Bn]`.",
        "   - Include every finding ID cited in `deliverables[*].evidence_ids`.",
        "3. `keep_gap_ids` and `retired_gap_ids`: partition CANDIDATE OPEN GAPS.",
        "   - Put any gap already answered/superseded by Candidate Findings (including cross-language or reworded matches) into `retired_gap_ids`.",
        "   - If multiple gaps express the same missing work, keep ONLY the single clearest, most specific ID in `keep_gap_ids` and put the duplicates in `retired_gap_ids`.",
        "4. `completed_subtask_ids`: array of integer `belief_id`s from ACTIVE SUBTASKS whose objective is already substantively fulfilled by Candidate Findings (use [] if none).",
        "5. `strategy_note`: string (<= 180 chars, same language as ROOT). Leave `\"\"` if progress is healthy. Populate ONLY when the agent is repeating blocked/failed sources, re-searching already-covered deliverables, or stuck on a data/code obstacle — state concisely what to stop repeating and what concrete pivot to take.",
        "6. `ready_to_write`: boolean, and `readiness_reason`: string (<= 140 chars, same language as ROOT).",
        "   - `ready_to_write` is `true` ONLY when every core deliverable in `deliverables` is `\"covered\"` (including any required calculations/comparisons), OR after >= 10 turns all obtainable deliverables are `\"covered\"` and remaining `\"partial\"` gaps face confirmed unobtainable sources.",
        "   - When `false`, `readiness_reason` names the highest-priority unresolved deliverable/calculation so the agent focuses strictly on finishing it instead of re-checking covered items.",
        "Never invent `[Bn]` IDs outside the lists above. Output raw JSON only.",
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
) -> dict[str, Any] | None:
    """Validate every ID and enforce grounding + anti-premature-stop invariants."""
    parsed = _extract_json_dict(raw_text)
    if parsed is None:
        return None

    allowed_findings = {f["id"] for f in candidates.get("candidate_findings", ())}
    allowed_gaps = {g["id"] for g in candidates.get("candidate_gaps", ())}
    allowed_subtasks = {t["belief_id"] for t in candidates.get("active_subtasks", ())}
    allowed_all = set(candidates.get("all_node_ids", ()))
    allowed_evidence = (
        allowed_findings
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
            if status not in {"covered", "partial", "missing"}:
                status = "missing"
            # Grounding invariant: a deliverable cannot be covered/partial without real [Bn] evidence.
            if status in {"covered", "partial"} and not eids:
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

    raw_keep_findings = parsed.get("keep_finding_ids")
    keep_findings = {
        i for i in (raw_keep_findings if isinstance(raw_keep_findings, list) else [])
        if type(i) is int and i in allowed_findings
    } | cited_findings
    # Safety floor: never wipe out all non-empty findings if the model returned an empty list.
    if allowed_findings and not keep_findings and not isinstance(raw_keep_findings, list):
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

    strategy_note = _sanitize_note(parsed.get("strategy_note"), allowed_all, 220)
    readiness_reason = _sanitize_note(parsed.get("readiness_reason"), allowed_all, 180)
    ready_to_write = bool(parsed.get("ready_to_write") is True)
    # Anti-premature-stop invariant: never signal ready_to_write if deliverables are missing
    # or before partial-only edge cases have had sufficient turns.
    if (
        not clean_deliverables
        or any(d["status"] == "missing" for d in clean_deliverables)
        or not any(d["status"] == "covered" for d in clean_deliverables)
        or (any(d["status"] == "partial" for d in clean_deliverables) and assistant_turns < 8)
    ):
        ready_to_write = False

    return {
        "version": 1,
        "as_of_node_id": int(candidates.get("max_node_id", -1)),
        "assistant_turns": assistant_turns,
        "trigger": trigger_reason,
        "deliverables": clean_deliverables,
        "keep_finding_ids": sorted(keep_findings),
        "keep_gap_ids": sorted(keep_gaps),
        "retired_gap_ids": sorted(retired_gaps),
        "completed_subtask_ids": sorted(completed_subtasks),
        "strategy_note": strategy_note,
        "ready_to_write": ready_to_write,
        "readiness_reason": readiness_reason,
    }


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
) -> dict[str, Any] | None:
    """Run one grounded organizer LLM call and return the validated overlay."""
    if not original_task.strip():
        return None
    pool = candidates if candidates is not None else collect_organizer_candidates(snapshot)
    prompt = build_organizer_prompt(
        original_task,
        pool,
        previous_organized,
        assistant_turns=assistant_turns,
    )
    effort = organizer_cfg.get("reasoning_effort") or default_reasoning_effort
    json_limit = int(organizer_cfg.get("max_output_tokens", 1200))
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
    )
