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
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S | re.I)
_BREF_RE = re.compile(r"\[B(\d+)\]")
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
    }


def should_organize_task_state(
    cfg: dict[str, Any],
    *,
    assistant_turns: int,
    last_organized_assistant_turn: int,
    candidates: dict[str, Any],
    last_organized_node_id: int,
) -> tuple[bool, str]:
    """Strict periodic step cadence so multi-turn fetch/code plans are not disrupted mid-flight."""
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
    if last_organized_assistant_turn <= 0:
        return True, "initial"
    if assistant_turns - last_organized_assistant_turn >= interval:
        return True, "interval"
    return False, "cooldown"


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
    previous_organized: dict[str, Any] | None = None,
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

    return {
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
    )
