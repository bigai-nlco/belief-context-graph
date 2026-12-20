"""Grounded task-state projection over beliefs; no model calls or new confidence.

Task records have their own namespace. Their links describe workflow state and
never participate in the belief graph's factual-confidence propagation.
"""
from __future__ import annotations

import copy
import json
import re
import unicodedata
from collections import Counter, deque
from collections.abc import Collection, Sequence
from html import escape
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from .confidence import _registrable_site_key

ANCHOR_ROLES = frozenset({"task"})
TASK_ROLES = ANCHOR_ROLES | {"plan", "evidence", "progress", "conclusion", "other"}
ALL_TASK_ROLES = TASK_ROLES | {"decision"}
LEGACY_ROLES = {
    "goal": "task",
    "subgoal": "task",
    "next_action": "plan",
    "intermediate_conclusion": "conclusion",
    "constraint": "other",
    "tool_action": "other",
}
STATUSES = frozenset({"open", "in_progress", "blocked", "reported_complete", "cancelled"})
ROOT_REF = "ROOT"  # A reference to the original input, never a factual node or a T ID.
READABLE_VERSIONS = frozenset({1, 2, 3, 4})

_ASSISTANT_WORKFLOW = (
    "## Task-state annotations\n"
    "First extract the substantive beliefs of THIS turn. Keep independently checkable findings, figures, and unresolved questions separate; a progress summary does not replace these facts. Then label EVERY belief with task_role:\n"
    "- task = a substantive knowledge question, verification target, contradiction to resolve, or checkable deliverable the assistant decides to establish (WHAT must be known, verified, or computed — even if phrased as \"I need to check/verify/clarify X\").\n"
    "- plan = an operational retrieval, query, or processing tactic for the immediate next step (HOW to retrieve, inspect, or compute right now: e.g., adjusting query terms or language, inspecting an already-retrieved source, or choosing a lookup channel).\n"
    "- evidence = reported observation or attributed fact.\n"
    "- progress = explicit change in work status.\n"
    "- conclusion = inference, synthesis, or claim derived from evidence.\n"
    "- other = restatements of ROOT, general constraints, or procedural filler.\n"
    "Final answers belong in decisions (which receive task_role=decision automatically); never label a belief as decision.\n\n"
    "CRITICAL BOUNDARY (task vs plan):\n"
    "- Do NOT put substantive research questions into plan just because they start with \"I need to / will / should check...\".\n"
    "- If the statement specifies WHAT domain fact, distinction, calculation, or contradiction must be established -> task.\n"
    "- Use plan ONLY for HOW to execute immediate retrieval, inspection, query phrasing, or computation actions right now.\n\n"
    "ROOT is the original assignment, a read-only reference. Restating it or listing all of its requested outputs is not a new task (label other). Selecting a bounded research subgoal IS a task: cite this choice and the part of ROOT still outstanding (narrower_scope), or the new research question / checkable output and the ROOT objective it serves (new_deliverable), in root_refinement. Omit generic intentions to keep searching.\n\n"
    "For a task, plan, gap or progress update, identify its target: use task_ids for a shown task it addresses; use task_scope=\"root\" when it addresses the original assignment (including a specific subject's gap or first-level task when no shown child task covers it); leave unattached if uncertain. When the assistant explicitly notes missing substantive evidence for a named subject, program, country or analytical dimension, preserve the belief and attach a verbatim gap_quote that includes both the subject and what is missing (do not bury per-subject gaps inside generic progress, and do not mark routine tool/fetch error counts without a missing subject as gap_quote). Copy quotes verbatim from a cited current sentence.\n\n"
    "Only explicit reported progress sets task_status. A gap is not necessarily a blocker. A tool result, confidence or report submission never proves completion. Only close a shown gap when the current speaker explicitly answers that same gap; cite the answer. The output shows the available fields: use only applicable ones, never copy placeholders, and do not create nodes just to populate a field."
)

_ORGANIZER_ASSISTANT_WORKFLOW = (
    "## Task-state annotations\n"
    "First extract the substantive beliefs of THIS turn. Keep independently checkable findings, figures, derived conclusions, and unresolved questions separate; a progress summary never replaces these facts. Then label EVERY belief with task_role:\n"
    "- task = a substantive domain question, verification target, contradiction to resolve, or checkable deliverable the assistant decides to establish (WHAT must be known, verified, or computed — even if phrased as \"I need to check/verify/clarify X\").\n"
    "- plan = an immediate operational tactic (HOW to query, retrieve, inspect, or compute in the next action, rather than WHAT domain claim must be established).\n"
    "- evidence = reported observation or attributed fact.\n"
    "- progress = explicit update on work status (include task_status: open | in_progress | blocked | reported_complete | cancelled).\n"
    "- conclusion = inference, synthesis, or claim derived from evidence.\n"
    "- other = prompt restatements, general constraints, or generic procedural filler (omit generic \"keep searching\" intentions).\n"
    "Final answers belong in decisions (which receive task_role=decision automatically); never label a belief as decision.\n\n"
    "CRITICAL BOUNDARY (task vs plan, and explicit evidence gaps):\n"
    "- Do NOT put substantive research questions into plan just because they start with \"I need to / will / should check...\"; if it states WHAT domain fact, distinction, calculation, or contradiction must be established -> task.\n"
    "- Whenever the assistant explicitly notes missing substantive evidence for a named subject, entity, or analytical dimension, you MUST preserve that belief and attach a verbatim gap_quote copied from a cited current sentence that includes BOTH the named subject and what is missing (do not leave missing-evidence statements without gap_quote, do not bury per-subject gaps inside generic progress, and do not mark routine fetch/error retries without a missing subject as gap_quote)."
)

_USER_DELIVERABLES = (
    "When the user explicitly requests separately checkable outcomes for named subjects, "
    "retain those outcomes as distinct, self-contained task beliefs rather than merging all subjects into one large task."
)

_ROLE_GUIDANCE = (
    "## Task-state annotations\n"
    "In this SAME extraction, add task_role to each new belief: task (a substantive requested outcome, bounded knowledge subgoal, or verification target whose completion can be tracked), plan (an operational tool, search, or source-channel tactic for the immediate next step — HOW to fetch/process right now, not WHAT research question must be established), evidence (observed or attributed information), progress (explicit report of work status), conclusion (a derived claim, synthesis, or hypothesis), or other. Final selected answers go in decisions (which receive task_role=decision automatically); never output task_role=\"decision\" on a belief.\n"
    "Only task creates a task record; plan records immediate operational tactics without creating persistent subtasks. Omit generic procedural filler such as \"keep searching\". "
    + _USER_DELIVERABLES
    + " Preserve each outcome's scope. Do not invent subtasks not stated in the current turn. Keep observations separate from derived conclusions.\n"
    "For a blocker or progress note, preserve the specific missing evidence or unresolved question and the target task when explicit. Generic intentions to keep searching are not progress or tasks. A tool failure records a failed attempt, not completion or absence of the sought fact.\n\n"
    "Optional task_ids lists integer IDs of SHOWN historical task beliefs explicitly addressed by the new belief. For a task, these identify its parent task(s); for plan or progress, the task(s) being planned or updated. Use [] if the target is uncertain or not shown. Never reference a plan as a task. Do not use IDs from other sessions, guess an ID, or refer to an output-array index.\n"
)
_REFINEMENT_GUIDANCE = (
    "Rephrasing an existing outcome, shortening its description, dropping examples, or switching from \"the user wants\" to \"the report must\" is NOT a subtask. Keep a source-backed restatement as other with the existing task_ids, not as a new root, a new task or a progress update.\n"
    "Before making a child task, ask: if it were finished, what part of the parent's requested work would still be open, or what concrete investigation step/deliverable does it introduce? For task_role=task with nonempty task_ids, task_refinements is REQUIRED inside that belief, one object per proposed parent, as in the Output format below. Copy short contiguous spans in their original languages. 42 in that format is an example number, not a suggested parent.\n"
    "For narrower_scope, child_quote names the bounded work in the current source; parent_quote names the wider scope or a different part still outstanding in the shown parent's text. Do not cherry-pick one subject when the child covers them all. Alternatively use kind=new_deliverable: child_quote names a distinct, independently checkable output or concrete planned investigation step first specified here; parent_quote names the objective it serves. If the output was already listed among several, use narrower_scope instead.\n"
    "Both quotes must support this particular belief. If neither test holds, do not claim a child. Omit task_refinements for independent tasks and all non-task roles.\n"
)
_STATUS_GUIDANCE = (
    "For progress only, add task_status: open | in_progress | blocked | reported_complete | cancelled. Use reported_complete only when the current speaker explicitly says that the identified work item is complete; it is a claim, not independent verification. Tool calls, returned results, confidence and a final report do not by themselves establish completion of a work item.\n\n"
    "These optional fields go inside each belief object alongside the existing text, stance, entities and source evidence, for example: \"task_role\": \"progress\", \"task_ids\": [42], \"task_status\": \"blocked\". Source evidence requirements still apply. Do not output new relation types, numeric confidence, or a separate task summary. Final decisions stay decisions.\n"
)
EXTRACTION_GUIDANCE = _ROLE_GUIDANCE + _STATUS_GUIDANCE


def canonical_task_role(value: Any) -> str | None:
    """Read old role labels without changing stored historical graphs."""
    if not isinstance(value, str):
        return None
    kind = LEGACY_ROLES.get(value, value)
    return kind if kind in ALL_TASK_ROLES else None


def _task_node_view(values: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Normalize a projection only; map legacy role labels to the 6 canonical roles."""
    nodes = {n["id"]: {**n, "task_role": canonical_task_role(n.get("task_role")) or "other"}
             for n in values if type(n.get("id")) is int}

    def resolve(refs: Any) -> list[int]:
        pending = list(refs) if isinstance(refs, list) else []
        seen: set[int] = set()
        anchors: set[int] = set()
        while pending:
            ident = pending.pop()
            if type(ident) is not int or ident in seen or ident not in nodes:
                continue
            seen.add(ident)
            target = nodes[ident]
            if target["task_role"] in ANCHOR_ROLES:
                anchors.add(ident)
        return sorted(anchors)

    # Compute every result before replacing references so input order is irrelevant.
    resolved = {i: resolve(n.get("task_ids", [])) for i, n in nodes.items()}
    return {i: {**n, "task_ids": [ref for ref in resolved[i] if ref != i]}
            for i, n in nodes.items()}


def clean_annotation(raw: dict[str, Any]) -> dict[str, Any]:
    kind = canonical_task_role(raw.get("task_role"))
    if kind not in TASK_ROLES:
        return {}
    refs = raw.get("task_ids")
    out: dict[str, Any] = {"task_role": kind, "task_ids": sorted({
        i for i in refs if type(i) is int and i >= 0
    }) if isinstance(refs, list) else []}
    if kind == "task":
        proofs = raw.get("task_refinements")
        if isinstance(proofs, list):
            out["task_refinements"] = [
                {k: proof[k] for k in ("parent_id", "kind", "parent_quote", "child_quote")}
                for proof in proofs if isinstance(proof, dict)
                and type(proof.get("parent_id")) is int and proof["parent_id"] in out["task_ids"]
                and proof.get("kind") in ("narrower_scope", "new_deliverable")
                and all(isinstance(proof.get(k), str) and proof[k].strip() for k in ("parent_quote", "child_quote"))
            ]
        if (refs or proofs) and not out["task_ids"]:
            # A malformed claim about a parent must not turn into an independent task.
            return {"task_role": "other", "task_ids": []}
    status = raw.get("task_status")
    if kind == "progress" and isinstance(status, str) and status in STATUSES:
        out["task_status"] = status
    if raw.get("task_scope") == "root" and not refs:
        out["task_scope"] = "root"
    proof = raw.get("root_refinement")
    if (kind == "task" and isinstance(proof, dict) and proof.get("kind") in ("narrower_scope", "new_deliverable")
            and all(isinstance(proof.get(k), str) and proof[k].strip() for k in ("parent_quote", "child_quote"))):
        out["root_refinement"] = {k: proof[k] for k in ("kind", "parent_quote", "child_quote")}
    if isinstance(raw.get("gap_quote"), str) and raw["gap_quote"].strip():
        out["gap_quote"] = raw["gap_quote"].strip()
    if isinstance(raw.get("closes_gaps"), list):
        out["closes_gaps"] = [{"id": p["id"], "quote": p["quote"].strip()} for p in raw["closes_gaps"]
                              if isinstance(p, dict) and type(p.get("id")) is int
                              and isinstance(p.get("quote"), str) and p["quote"].strip()]
    return out


def _text_key(value: str) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split()).strip(" .。!?！？")


def _has_quote(text: str, quote: str) -> bool:
    text, quote = _text_key(text), _text_key(quote)
    if not quote or not any(ch.isalnum() for ch in quote):
        return False
    # E.g. do not ground 'UK' in 'Ukraine'. CJK spans need no spaces.
    left = r"(?<![a-z0-9])" if quote[0].isascii() and quote[0].isalnum() else ""
    right = r"(?![a-z0-9])" if quote[-1].isascii() and quote[-1].isalnum() else ""
    return re.search(left + re.escape(quote) + right, text) is not None


def _is_abridgement(quote: str, text: str) -> bool:
    """Order-preserving omissions are not evidence of a NEW deliverable.

    Use only to reject a claimed contrast, never to discover parents. Keep
    numbers and word order; don't treat character overlap as Chinese semantics.
    """
    if _has_quote(text, quote):
        return True
    def words(value: str) -> list[str]:
        return re.findall(r"[^\W_]+", re.sub(r"^\d+(?:[.)](?=\s)|、)\s*", "", _text_key(value)))
    target = words(quote)
    if len(target) < 2:
        return False
    tokens = iter(words(text))
    return all(token in tokens for token in target)


def shown_task_texts(graph_nodes: str) -> dict[int, str]:
    try:
        rows = json.loads(graph_nodes)
    except (TypeError, ValueError):
        return {}
    if not isinstance(rows, list):
        return {}
    return {r["id"]: r.get("content") or r.get("belief") or "" for r in rows
            if isinstance(r, dict) and type(r.get("id")) is int
            and canonical_task_role(r.get("task_role")) in ANCHOR_ROLES}


def extraction_guidance(
    has_parents: bool,
    *,
    grounded_assistant: bool = False,
    organizer_enabled: bool = False,
) -> str:
    # An Assistant chooses work; a user listing desired outcomes is not a decomposition.
    if organizer_enabled:
        return _ORGANIZER_ASSISTANT_WORKFLOW
    if grounded_assistant:
        return _ASSISTANT_WORKFLOW + ("\n" + _REFINEMENT_GUIDANCE if has_parents else "")
    return _ROLE_GUIDANCE + (_REFINEMENT_GUIDANCE if has_parents else "") + _STATUS_GUIDANCE


def shown_workflow(history: str) -> tuple[str, set[int]]:
    try:
        rows = json.loads(history)
    except (ValueError, TypeError):
        return "", set()
    rows = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
    root = next((r["content"] for r in rows if r.get("ref") == ROOT_REF
                 and isinstance(r.get("content"), str)), "")
    return root, {r["id"] for r in rows if type(r.get("id")) is int and r.get("gap_quote")}


def restrict_to_shown_tasks(nodes: list[dict[str, Any]], anchors: dict[int, str], *,
                            root: str = "", gaps: set[int] | None = None) -> None:
    """Historical IDs and quoted parent text must actually be in this model request."""
    for node in nodes:
        refs = node.get("task_ids", [])
        node["task_rejected_ids"] = [i for i in refs if i not in anchors]
        node["task_ids"] = [i for i in refs if i in anchors]
        if not root:
            for k in ("task_scope", "root_refinement", "gap_quote", "closes_gaps", "next_action_quote"):
                node.pop(k, None)
        else:
            if not _has_quote(root, node.get("root_refinement", {}).get("parent_quote", "")):
                node.pop("root_refinement", None)
            if "closes_gaps" in node:
                node["closes_gaps"] = [p for p in node["closes_gaps"] if p["id"] in (gaps or set())]
        if node.get("task_role") != "task":
            continue
        key = _text_key(node.get("belief", ""))
        duplicates = [i for i, text in anchors.items() if key and _text_key(text) == key]
        if duplicates:
            node.update(task_role="other", task_ids=duplicates)
            node.pop("task_refinements", None)
        elif "task_refinements" in node:
            node["task_refinements"] = [p for p in node["task_refinements"]
                                        if p["parent_id"] in anchors and _has_quote(anchors[p["parent_id"]], p["parent_quote"])]


def _valid_refinement(proof: dict[str, Any], child: dict[str, Any], parent: dict[str, Any]) -> bool:
    claim, objective = child.get("belief", ""), parent.get("belief", "")
    focus, wider = proof["child_quote"], proof["parent_quote"]
    if not claim or not objective or _text_key(claim) == _text_key(objective) or not _has_quote(objective, wider):
        return False
    if not any(_has_quote(s, focus) for s in child.get("supporting_excerpts", [])):
        return False
    if _text_key(focus) == _text_key(wider):
        return False
    parent_texts = [objective, *parent.get("supporting_excerpts", [])]
    already_specified = any(_is_abridgement(focus, s) for s in parent_texts)
    if proof["kind"] == "narrower_scope":
        if already_specified and (_is_abridgement(focus, wider) or
                                  any(_text_key(wider) == _text_key(s) for s in parent_texts)):
            # Quoting the whole old outcome alongside an abridged copy proves
            # no boundary. A previously named component can still cite a
            # specific outstanding peer (e.g. Nepal vs Pakistan).
            return False
        if not _has_quote(claim, wider) and not _has_quote(focus, wider):
            return True  # An explicit remaining part of the parent is outside the child.
        # A new literal boundary can refine the same named subject (e.g.
        # "Nepal" -> "Nepal, 2018–2020"). Require the qualifier in the claim
        # AND its cited source, not just a shared subject or different wording.
        return not already_specified and not _has_quote(focus, wider) and _has_quote(claim, focus)
    # An already specified output is not a NEW deliverable. An explicitly
    # separated component of an existing list can still pass the scope test.
    return not already_specified


def classify_node(node: dict[str, Any], annotation: dict[str, Any], previous: list[dict[str, Any]], *,
                  original_task: str = "", organizer_enabled: bool = False) -> None:
    """Accept semantic labels only from source-backed user/assistant extraction."""
    role = node.get("role")
    if node.get("node_type") == "decision":
        node["task_role"] = "decision"
    elif node.get("extraction_method") == "rule_tool_call":
        node["task_role"] = "other"
    elif role in {"tool", "function"}:
        node["task_role"] = "evidence"
    else:
        parsed = clean_annotation(annotation) if node.get("supporting_excerpts") else {}
        if role not in {"user", "assistant"}:
            parsed = {}
        node.update(parsed or {"task_role": "other"})
        if organizer_enabled and role == "assistant":
            cited = node.get("supporting_excerpts", [])
            if node["task_role"] == "task":
                claim_txt = str(node.get("belief") or "").strip()
                if (
                    claim_txt.endswith((":", "："))
                    or _is_generic_action(claim_txt)
                    or (cited and all(str(ex).strip().endswith((":", "：")) for ex in cited))
                ):
                    node["task_role"] = "other"
            if "gap_quote" in node and not any(_has_quote(s, node["gap_quote"]) for s in cited):
                node.pop("gap_quote", None)
            node["task_ids"] = []
            for field in ("task_scope", "root_refinement", "task_refinements", "next_action_quote", "closes_gaps", "task_rejected_ids"):
                node.pop(field, None)
        else:
            allowed = {n["id"]: n for n in previous if canonical_task_role(n.get("task_role")) in ANCHOR_ROLES}
            raw_ids = node.get("task_ids", [])
            node["task_ids"] = [i for i in raw_ids if i in allowed]
            rejected = set(annotation.get("task_rejected_ids", [])) | {i for i in raw_ids if i not in allowed}
            if rejected:
                node["task_rejected_ids"] = sorted(rejected)
            proofs = node.pop("task_refinements", [])
            if node["task_role"] == "task" and (raw_ids or rejected):
                valid = {}
                for proof in proofs:
                    i = proof["parent_id"]
                    if i in node["task_ids"] and _valid_refinement(proof, node, allowed[i]):
                        valid.setdefault(i, proof)
                unproven = sorted(set(node["task_ids"]) - valid.keys())
                if unproven:
                    node["task_unproven_parent_ids"] = unproven
                if valid:
                    node["task_ids"] = sorted(valid)
                    node["task_refinements"] = [valid[i] for i in sorted(valid)]
                else:
                    # Keep the sourced belief and its valid addresses links, but do
                    # not create a child OR silently promote it to a top-level task.
                    node["task_role"] = "other"
            if original_task and role == "assistant" and parsed:
                cited = node.get("supporting_excerpts", [])
                if node["task_role"] == "task" and not node["task_ids"]:
                    proof = node.get("root_refinement")
                    focus = proof.get("child_quote", "") if isinstance(proof, dict) else ""
                    if (node.get("task_scope") != "root" or not proof
                            or focus.endswith((":", "：")) or _is_generic_action(focus)
                            or not _valid_refinement(proof, node, {"belief": original_task})):
                        node["task_role"] = "other"
                if node["task_role"] != "task" or node.get("task_ids"):
                    node.pop("root_refinement", None)
                if "gap_quote" in node and not any(_has_quote(s, node["gap_quote"]) for s in cited):
                    node.pop("gap_quote")
                if "closes_gaps" in node:
                    node["closes_gaps"] = [p for p in node["closes_gaps"] if any(_has_quote(s, p["quote"]) for s in cited)]
                # Never promote an invalid named target to ROOT, even after filtering.
                if rejected or node.get("task_ids"):
                    node.pop("task_scope", None)
            else:
                # Disabled, legacy and classifier paths cannot volunteer workflow-v4 annotations.
                for field in ("task_scope", "root_refinement", "gap_quote", "next_action_quote", "closes_gaps"):
                    node.pop(field, None)
    node["task_annotation_source"] = (
        "graph_model" if role in {"user", "assistant"} and annotation.get("task_role")
        and node.get("task_role") not in {"decision", "other"} else "source_role"
    )


def task_history(recent: list[dict[str, Any]], all_nodes: list[dict[str, Any]], budget: int, *,
                 original_task: str = "") -> str:
    """Keep old task anchors addressable, within the existing extraction cap."""
    if budget < 2:
        return ""
    view = _task_node_view(all_nodes)
    anchors = [n for _, n in sorted(view.items()) if n["task_role"] in ANCHOR_ROLES][-12:]
    unresolved, _ = _gap_ledger(view) if original_task else ({}, {})
    ordered = [*reversed(anchors), *(view[i] for i in sorted(unresolved, reverse=True)[:8]),
               *(view[n["id"]] for n in reversed(recent) if n["id"] in view)]
    rows: list[dict[str, Any]] = []
    root_rows = []
    if original_task:
        cap = min(4000, budget // 3)
        excerpt = original_task if len(original_task) <= cap else (
            original_task[:cap * 2 // 3] + "\n[…]\n" + original_task[-max(1, cap // 3):])
        row = {"ref": ROOT_REF, "content": excerpt}
        if cap and len(json.dumps([row], ensure_ascii=False)) <= budget:
            root_rows.append(row)
    seen: set[int] = set()
    for node in ordered:
        if node["id"] in seen:
            continue
        row = {"id": node["id"], "content": str(node.get("belief") or node.get("decision") or "")[:400]}
        for key in ("task_role", "task_status", "task_ids"):
            if key in node:
                row[key] = node[key]
        if node["id"] in unresolved:
            row["gap_quote"] = node["gap_quote"]
        if len(json.dumps([*root_rows, *rows, row], ensure_ascii=False)) > budget:
            continue
        seen.add(node["id"])
        rows.append(row)
    return json.dumps(root_rows + sorted(rows, key=lambda r: r["id"]), ensure_ascii=False)


def _targets(node: dict[str, Any]) -> set[int | str]:
    return set(node.get("task_ids", ())) or ({ROOT_REF} if node.get("task_scope") == "root" else set())


def _gap_ledger(nodes: dict[int, dict[str, Any]]) -> tuple[dict[int, set[int | str]], dict[int, int]]:
    """A closure must cite an earlier open gap and cover its explicit scope (if any)."""
    opened, closed = {}, {}
    for i, n in sorted(nodes.items()):
        targets = _targets(n)
        for p in n.get("closes_gaps", []):
            j = p["id"]
            if j in opened and opened[j] <= targets:
                closed[j] = i
                del opened[j]
        if n.get("gap_quote") and (targets or not n.get("task_rejected_ids")):
            opened[i] = targets
    return opened, closed


def build_task_state(snapshot: dict[str, Any], *, max_hops: int = 3) -> dict[str, Any]:
    """Recompute an auditable view, without modifying beliefs, edges or scores."""
    raw_nodes = snapshot.get("nodes", [])
    raw_roles = {n["id"]: n.get("task_role") for n in raw_nodes if isinstance(n, dict) and type(n.get("id")) is int}
    nodes = _task_node_view(raw_nodes)
    anchors = {i for i, n in nodes.items() if n.get("task_role") in ANCHOR_ROLES}
    edges = [r for r in snapshot.get("relations", []) if r.get("from_id") in nodes and r.get("to_id") in nodes]
    adjacent: dict[int, list[tuple[int, int]]] = {i: [] for i in nodes}
    for edge in edges:
        if edge.get("type") in {"depends_on", "supplements"}:
            a, b = edge["from_id"], edge["to_id"]
            adjacent[a].append((b, edge["id"]))
            adjacent[b].append((a, edge["id"]))
    records, links = [], []
    open_gaps, closed_gaps = _gap_ledger(nodes)
    for anchor in sorted(anchors):
        source = nodes[anchor]
        associated = [n for n in nodes.values() if anchor in n.get("task_ids", [])]
        updates = sorted((n for n in associated if n.get("task_role") == "progress" and n.get("task_status") in STATUSES),
                         key=lambda n: n["id"])
        latest = updates[-1] if updates else None
        # Explicit task references connect later conclusions/progress back to an
        # old goal even when local factual-edge windows no longer reach it. This
        # is an attribution link, NOT an invented factual dependency.
        roots = {anchor} | {n["id"] for n in associated if n["id"] not in anchors}
        paths: dict[int, list[int]] = {i: [] for i in sorted(roots)}
        path_roots = {i: i for i in roots}
        queue = deque((i, []) for i in sorted(roots))
        while queue:
            current, path = queue.popleft()
            if len(path) >= max_hops:
                continue
            for neighbor, rid in sorted(adjacent[current]):
                if neighbor in paths or (neighbor in anchors and neighbor != anchor):
                    continue
                paths[neighbor] = [*path, rid]
                path_roots[neighbor] = path_roots[current]
                queue.append((neighbor, paths[neighbor]))
        evidence = sorted(i for i in paths if nodes[i].get("task_role") == "evidence")
        conclusions = sorted(i for i in paths if nodes[i].get("task_role") == "conclusion")
        conflicts = sorted(r["id"] for r in edges if r.get("type") == "contradicts"
                           and (r["from_id"] in paths or r["to_id"] in paths))
        record = {
            "id": f"T{anchor}", "kind": source["task_role"], "belief_id": anchor,
            "text": source.get("belief") or source.get("decision"),
            "status": latest["task_status"] if latest else "open",
            "status_source_id": latest["id"] if latest else None,
            "status_provenance": f"{latest.get('role', 'assistant')}_report" if latest else "not_reported",
            "update_ids": [n["id"] for n in updates],
            "associated_belief_ids": sorted(n["id"] for n in associated),
            "parent_ids": [f"T{i}" for i in source.get("task_ids", []) if i in anchors and i < anchor],
            "plan_ids": sorted(n["id"] for n in associated if n.get("task_role") == "plan"),
            "evidence_ids": evidence, "conclusion_ids": conclusions, "intermediate_conclusion_ids": conclusions,
            "related_action_ids": sorted(
                i for i in paths
                if nodes[i].get("extraction_method") == "rule_tool_call" or raw_roles.get(i) == "tool_action"
            ),
            "relation_paths": {str(i): paths[i] for i in sorted(paths) if i != anchor},
            "path_roots": {str(i): path_roots[i] for i in sorted(paths) if i != anchor},
            "contradiction_ids": conflicts, "needs_review": bool(conflicts),
            "open_gap_ids": sorted(i for i, targets in open_gaps.items() if anchor in targets),
        }
        records.append(record)
        links.append({"from_id": record["id"], "to_id": f"B{anchor}", "type": "described_by"})
        proofs = {f"T{p['parent_id']}": p for p in source.get("task_refinements", []) if isinstance(p, dict) and "parent_id" in p}
        for parent in record["parent_ids"]:
            link: dict[str, Any] = {"from_id": record["id"], "to_id": parent, "type": "part_of"}
            if parent in proofs:  # Old snapshots have no refinement evidence; don't invent it.
                link["basis"] = {k: proofs[parent][k] for k in ("kind", "parent_quote", "child_quote") if k in proofs[parent]}
            links.append(link)
        links.extend({"from_id": record["id"], "to_id": f"B{n['id']}", "type": "updated_by"} for n in updates)
        links.extend({"from_id": f"B{n['id']}", "to_id": record["id"], "type": "addresses"} for n in associated)
        links.extend({"from_id": record["id"], "to_id": f"B{i}", "type": "related_via_graph",
                      "via_belief_id": path_roots[i], "relation_ids": paths[i]}
                     for i in sorted(set(evidence + conclusions)) if paths[i])
    global_items = [n for n in nodes.values() if _targets(n) == {ROOT_REF}]
    root_updates = sorted(n["id"] for n in global_items if n.get("task_role") == "progress"
                          and n.get("task_status") in STATUSES)
    return {
        "version": 4, "derived": True, "max_hops": max_hops, "nodes": records, "relations": links,
        "root": {"ref": ROOT_REF, "plan_ids": sorted(n["id"] for n in global_items if n.get("task_role") == "plan"),
                 "update_ids": root_updates, "status_source_id": root_updates[-1] if root_updates else None,
                 "open_gap_ids": sorted(i for i, targets in open_gaps.items() if ROOT_REF in targets)},
        "gap_closures": [{"gap_id": j, "source_id": i} for j, i in sorted(closed_gaps.items())],
        "status_counts": dict(sorted(Counter(r["status"] for r in records).items())),
        "unassigned_gap_ids": sorted(i for i, targets in open_gaps.items() if not targets),
        "unassigned_plan_ids": sorted(i for i, n in nodes.items() if n.get("task_role") == "plan"
                                      and not _targets(n)),
        "unassigned_progress_ids": sorted(i for i, n in nodes.items() if n.get("task_role") == "progress"
                                          and not _targets(n)),
    }


_GENERIC_ACTION_WORDS = frozenset({
    "a", "about", "access", "across", "additional", "after", "again", "all", "also", "an", "analysis",
    "and", "another", "any", "are", "aren", "aspect", "aspects", "available", "be", "been", "before",
    "begin", "beyond", "both", "but", "by", "cached", "can", "categories", "category", "check",
    "checking", "collect", "collected", "collecting", "compile", "compiling", "comprehensive",
    "continue", "continuing", "could", "countries", "country", "cover", "d", "data", "detailed",
    "details", "do", "does", "doesn", "doing", "don", "each", "eight", "ensure", "exclusion",
    "exclusions", "existing", "explore", "explored", "failure", "failures", "fetch", "fetching",
    "file", "files", "fill", "filling", "finalize", "finalizing", "find", "finding", "findings",
    "first", "five", "focus", "focusing", "for", "four", "from", "further", "gap", "gaps", "gather",
    "gathering", "get", "getting", "has", "hasn", "have", "haven", "i", "in", "info", "information",
    "into", "is", "isn", "issue", "issues", "it", "item", "items", "key", "let", "ll", "look",
    "looking", "m", "made", "main", "make", "me", "mentioned", "might", "more", "my", "need", "needed",
    "next", "nine", "now", "of", "on", "one", "or", "organize", "organizing", "other", "prepare",
    "proceed", "program", "programs", "provide", "queries", "query", "re", "read", "reading",
    "relevant", "remaining", "report", "requested", "research", "researching", "result", "results",
    "returned", "s", "saved", "search", "searches", "searching", "section", "sections", "seek", "seven",
    "should", "six", "some", "source", "sources", "specific", "start", "still", "structure",
    "structuring", "such", "synthesize", "synthesizing", "systematic", "systematically", "t",
    "targeted", "ten", "that", "the", "then", "these", "this", "those", "three", "to", "topic",
    "topics", "try", "trying", "two", "use", "various", "ve", "was", "we", "web", "web_fetch",
    "web_search", "were", "what", "which", "while", "will", "with", "would", "write", "writing", "yet",
})
_GENERIC_CJK_TERMS = (
    "继续搜索", "进一步搜索", "继续检索", "继续查找", "搜索", "检索", "查找", "收集", "获取", "整理", "汇总",
    "阅读", "查看", "读取", "编写", "撰写", "完成", "更多", "相关", "具体", "详细", "全面", "进一步", "已有",
    "剩余", "信息", "资料", "数据", "结果", "内容", "来源", "报告", "结构", "文件", "问题", "缺口", "下一步",
    "接下来", "需要", "准备", "开始", "尝试", "进行", "我们", "我将", "先", "再", "并", "的", "了", "和", "与",
    "以", "及", "等", "对", "中", "在", "将", "把",
)
_LEADING_LIST_MARKER_RE = re.compile(r"^(?:[-*•]+|\d+(?:[.)]|、))\s+")


def _clean_item_quote(value: str) -> str:
    """Strip orphan list bullets/numbers copied from enumerated source sentences."""
    return _LEADING_LIST_MARKER_RE.sub("", (value or "").strip()).strip()


def _is_generic_action(quote: str) -> bool:
    """Detect pure procedural search/report transition filler that names no concrete target."""
    text = _clean_item_quote(quote)
    if not text:
        return True
    if re.search(r"\d{2,}|/[A-Za-z0-9_.-]+", text):
        return False
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", text))
    if cjk:
        rest = cjk
        for term in _GENERIC_CJK_TERMS:
            rest = rest.replace(term, "")
        if rest:
            return False
    words = re.findall(r"[A-Za-z][A-Za-z0-9_]*", text)
    if any(len(w) >= 2 and any(c.isupper() for c in w[1:]) for w in words):
        return False
    return all(w.casefold() in _GENERIC_ACTION_WORDS for w in words)


def _item_signature(text: str) -> frozenset[str]:
    """Distinctive non-boilerplate tokens for collapsing reworded duplicate gaps/plans."""
    cleaned = _clean_item_quote(text)
    tokens = {
        w.casefold()
        for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_/-]*", cleaned)
        if w.casefold() not in _GENERIC_ACTION_WORDS
    }
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", cleaned))
    if cjk:
        rest = cjk
        for term in _GENERIC_CJK_TERMS:
            rest = rest.replace(term, "")
        tokens.update(rest)
    return frozenset(tokens)


_STATUS_PHRASES = {
    "open": "open (reported)",
    "in_progress": "in progress (reported)",
    "blocked": "blocked (reported)",
    "reported_complete": "complete (reported, not verified)",
    "cancelled": "cancelled (reported)",
}
_DONE_STATUSES = frozenset({"reported_complete", "cancelled"})


def _task_status_text(task: dict[str, Any]) -> str:
    """Explain the recorded state without upgrading it to verified progress."""
    if task["status"] == "open" and task.get("status_provenance") == "not_reported":
        return "no progress reported"
    return _STATUS_PHRASES[task["status"]]


# Display-only: the stored belief keeps the extractor's third-person wording.
_SELF_REPORT_RE = re.compile(
    r"^(?:the assistant|the agent|the report)\s+(?:"
    r"(?:reports|reported|concludes|assesses|notes|finds|found|states|indicates|observes|confirms|"
    r"determines|believes|judges|infers|acknowledges|explains|says|records|summarizes|attributes|describes|"
    r"considers|recognizes|recommends|proposes)(?:\s+that)?"
    r"|has (?:found|gathered|collected|obtained)(?: information stating)?(?:\s+that)?"
    r"|identifies a need (?:to|for)"
    r"|plans to|planned to|intends to|will|has a task to|has the task to|is tasked to|decides to|aims to)\s+"
    r"|^(?:basic information has been found|research has already covered)\s*:\s*",
    re.I,
)
_SELF_MODAL_RE = re.compile(
    r"^(?:the assistant|the agent)\s+(?=(?:must|should|cannot|can't|may not|needs to|still needs|lacks)\b)",
    re.I,
)
# A note about the research PROCESS hitting a wall, as opposed to a finding
# about the subject (e.g. "elite capture blocked benefits" is not matched).
_ATTEMPT_FAILURE_RE = re.compile(
    r"\b(?:search\w*|quer(?:y|ies)|fetch\w*|url\w*|source\w*|site\w*|page\w*|article\w*|access\w*)\b"
    r"[^.;]{0,80}\b(?:blocked|failed|failing|unavailable|inaccessible|timed out|denied)\b"
    r"|\b(?:blocked|failed)\b[^.;]{0,30}\b(?:search\w*|quer(?:y|ies)|fetch\w*|url\w*)\b"
    r"|\bweb_fetch\b[^.;]{0,60}\b(?:fail\w*|error\w*|unavailable)"
    r"|\b(?:failed|unable) to (?:fetch|access|retrieve|load|open)\b",
    re.I,
)
# Runtime / sandbox / scratchpad mechanics that are not domain findings.
_PROCESS_META_RE = re.compile(
    r"\b(?:pip|pandas|numpy|yfinance|virtual environment|python environment|python code|run_python_code|"
    r"sandbox|tool_call|tool calls|structured tool_call)\b[^.;]{0,80}"
    r"\b(?:not installed|unavailable|lacks?|failed|cannot|prevent\w*|used to compile|did not)\b"
    r"|\bdid not (?:make|emit|issue) any tool calls\b"
    r"|\bS\d+\s+(?:mentions separate files|provides only a README|is README documentation)\b"
    r"|^(?:having (?:found|gathered|collected|obtained)\b[^0-9%;:]*$)"
    r"|^(?:from search results|search results include|finding mentions of)\b",
    re.I,
)
# Self-referential chatter about the graph/memory overlay itself (not domain facts).
_SELF_META_CHATTER_RE = re.compile(
    r"\b(?:earlier|previous|prior)\s+graph\b"
    r"|\b(?:task_state|belief_graph)\b"
    r"|\b(?:direct\s+IDs?|node\s+IDs?|belief\s+IDs?)\b"
    r"|\b(?:source\s+evidence|evidence|beliefs?)\s+B\d+\b"
    r"|\btool\s+budgets?\b",
    re.I,
)
_TOOL_BLOCKED_RE = re.compile(r"\[BLOCKED\]|source is unavailable|blocked for this task|unavailable for this task", re.I)
_TOOL_FAILED_RE = re.compile(r"fetch unavailable|failed to fetch|\bHTTP [45]\d\d\b|timed out", re.I)
_TOOL_TRANSIENT_TIMEOUT_RE = re.compile(
    r"\b(?:ReadTimeout|ConnectTimeout|PoolTimeout|WriteTimeout|TimeoutError)\b|timed out",
    re.I,
)
_TOOL_TRANSIENT_NET_RE = re.compile(
    r"\b(?:ConnectError|RemoteProtocolError|NetworkError|ProxyError)\b|connection (?:reset|aborted|closed)",
    re.I,
)
_TOOL_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+(4\d\d|5\d\d)\b", re.I)


def _classify_failed_tool_outcome(body: str) -> str:
    """Distinguish permanent policy/access refusals from retryable transient timeouts or network errors."""
    if _TOOL_BLOCKED_RE.search(body):
        return "blocked"
    if m := _TOOL_HTTP_STATUS_RE.search(body):
        code = int(m.group(1))
        if code in {401, 403, 451}:
            return f"denied (HTTP {code})"
        if code in {404, 410}:
            return f"not found (HTTP {code})"
        if code == 429 or 500 <= code < 600:
            return f"transient server/rate error (HTTP {code} — retryable once)"
        return f"failed (HTTP {code})"
    if _TOOL_TRANSIENT_TIMEOUT_RE.search(body):
        return "transient timeout (retryable once with smaller scope)"
    if _TOOL_TRANSIENT_NET_RE.search(body):
        return "transient network error (retryable once)"
    if _TOOL_FAILED_RE.search(body):
        return "failed"
    return ""

_INVENTORY_WORDS = frozenset({
    "belief", "graph", "current", "knowledge", "base", "includes", "include", "including", "contains",
    "findings", "finding", "collected", "gathered", "information", "reported", "problems", "issues",
    "studies", "results", "mixed", "some", "substantial", "programme", "programs", "program",
})
_GAP_BOILERPLATE_WORDS = frozenset({
    "assistant", "agent", "lacks", "lack", "missing", "still", "needs", "need", "needed", "identifies",
    "outstanding", "unresolved", "open", "gaps", "gap", "specific", "detailed", "details", "detail",
    "authoritative", "explanations", "explanation", "studies", "study", "academic", "identified",
    "complete", "completing", "section", "table", "part", "possible", "methods", "method", "obtain",
    "obtaining", "difficult", "challenges", "facing", "accessing", "figures", "figure",
})
_ACTIVE_GAP_HORIZON = 8  # Matches task_history's maximum closable gap window.
_RECENT_FINDING_WINDOW_TURNS = 3  # Covered by the recent <belief_graph> window below <task_state>.
_STATE_HEADER = ("## Task state\n"
                 "Your own research state from earlier turns, rebuilt from the full graph. "
                 "Statuses, findings and plans are self-reported, not independently verified.")
_SECTIONS = (
    "### Task status and constraints",
    "### Established findings (your earlier syntheses)",
    "### Open gaps (evidence still missing)",
    "### Blocked or failed attempts (do not repeat as-is)",
    "### Latest plan (intended next steps, not verified as done)",
    "### Cached sources (query deeper with find_in_source / read_source, or inspect /sources/Sx.txt in run_python_code)",
)


def _display(node: dict[str, Any]) -> str:
    text = _clean_item_quote(" ".join(str(node.get("belief") or node.get("decision") or "").split()))
    match = _SELF_REPORT_RE.match(text) or _SELF_MODAL_RE.match(text)
    if match and match.end() < len(text):
        stripped_that = match.group(0).rstrip().lower().endswith("that")
        rest = re.sub(r"^that,\s*", "", text[match.end():], flags=re.I)
        if rest != text[match.end():]:
            stripped_that = True
        text = re.sub(r"^(?:it|its)\s+", "", rest, flags=re.I)
        if stripped_that:  # "reports that A, and that B" -> "A, and B"
            text = re.sub(r"\b(and|but|while) that\s+", r"\1 ", text)
        if "_" not in text.split(" ", 1)[0]:
            text = text[:1].upper() + text[1:]
    return escape(text, quote=False)


def _content_tokens(text: str, *, extra_stop: frozenset[str] = frozenset()) -> frozenset[str]:
    words = re.findall(r"\d+(?:\.\d+)?%?|[^\W\d_][\w-]*", unicodedata.normalize("NFKC", text).casefold())
    return frozenset(w for w in words if len(w) > 2 and w not in _GENERIC_ACTION_WORDS and w not in extra_stop)


def _turn(node: dict[str, Any]) -> int | None:
    source = node.get("source")
    turn = source.get("turn_id") if isinstance(source, dict) else None
    return turn if type(turn) is int else None


def _distinct(
    ids: Sequence[int],
    nodes: dict[int, dict[str, Any]],
    *,
    newest_first: bool = True,
    cover_threshold: float = 0.65,
    jaccard_threshold: float = 0.55,
    extra_stop: frozenset[str] = frozenset(),
) -> list[int]:
    """Collapse reworded duplicates. Newer statements usually supersede older ones."""
    chosen: list[int] = []
    seen_keys: set[str] = set()
    seen_sigs: list[frozenset[str]] = []
    for i in sorted(set(ids), reverse=newest_first):
        text = _display(nodes[i])
        key = _text_key(text)
        if not key or key in seen_keys:
            continue
        sig = _content_tokens(text, extra_stop=extra_stop) or _item_signature(text)
        if any(
            sig and (
                sig <= prev
                or len(sig & prev) / max(1, len(sig | prev)) >= jaccard_threshold
                or len(sig & prev) / len(sig) >= cover_threshold
            )
            for prev in seen_sigs
        ):
            continue
        seen_keys.add(key)
        if sig:
            seen_sigs.append(sig)
        chosen.append(i)
    return sorted(chosen)


_DISTILLED_TOOL_METHODS = frozenset({"compact_llm_body_result", "compact_llm_tool_result"})


_ORGANIZED_SECTIONS = (
    "### Deliverables, analytical synthesis & evidence map",
    "### Open contradictions & claims to verify",
    "### Earlier findings outside current window",
    "### Cached sources (query with find_in_source / read_source, or inspect /sources/Sx.txt in run_python_code)",
    "### Recent blocked / failed attempts (do not repeat blocked/403/404; transient timeouts may be retried once with smaller scope)",
)

_HIGH_CONF_BOUND = 0.70
_LOW_CONF_BOUND = 0.50
_REUSE_OR_SAME_NOTE_RE = re.compile(r"^\[(?:reuses_source|reuses_url|same_source)[:\]]", re.I)


def confidence_tier(node: dict[str, Any]) -> str:
    """Return 'high' / 'medium' / 'low' from propagated confidence, or '' if absent."""
    raw = node.get("confidence")
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return ""
    val = float(raw)
    if val >= _HIGH_CONF_BOUND:
        return "high"
    if val >= _LOW_CONF_BOUND:
        return "medium"
    return "low"


def _external_source_key(node: dict[str, Any]) -> str:
    """Canonical external source identity (registrable site or source_id) for independence accounting."""
    if node.get("role") != "tool":
        return ""
    host = str(node.get("source_host") or "").strip().lower()
    if host:
        return _registrable_site_key(host) or (host[4:] if host.startswith("www.") else host)
    url = str(node.get("source_url") or "").strip()
    sc = node.get("source_cache")
    if not url and isinstance(sc, dict):
        url = str(sc.get("url") or "").strip()
    if url:
        try:
            h = (urlsplit(url).hostname or "").lower()
            if h:
                return _registrable_site_key(h) or (h[4:] if h.startswith("www.") else h)
        except ValueError:
            pass
    if isinstance(sc, dict) and sc.get("source_id"):
        return str(sc["source_id"]).strip().upper()
    if node.get("source_id"):
        return str(node["source_id"]).strip().upper()
    return ""


def compute_epistemic_signals(
    nodes: dict[int, dict[str, Any]],
    edges: dict[int, dict[str, Any]],
    unresolved_conflicts: Sequence[dict[str, Any]] = (),
) -> tuple[dict[int, dict[str, Any]], dict[int, list[int]]]:
    """Compute BCG-native per-node epistemic graph telemetry (confidence tier, authority,
    independent corroborating sources, and multi-hop conflict tainting along depends_on).

    Returns ``(signals_by_node_id, tainted_downstream_by_conflict_id)``.
    """
    ext_key = {nid: _external_source_key(n) for nid, n in nodes.items()}
    support_sources: dict[int, set[str]] = {
        nid: ({k} if k else set()) for nid, k in ext_key.items()
    }
    corroboration_neighbors: dict[int, set[int]] = {}
    dependents: dict[int, set[int]] = {}

    for e in edges.values():
        a, b = e.get("from_id"), e.get("to_id")
        if a not in nodes or b not in nodes:
            continue
        etype = e.get("type")
        note = str(e.get("note") or "").strip()
        if _REUSE_OR_SAME_NOTE_RE.match(note):
            continue
        na, nb = nodes[a], nodes[b]
        if na.get("extraction_method") == "rule_tool_call" or nb.get("extraction_method") == "rule_tool_call":
            continue
        if etype == "depends_on":
            # a depends_on b -> b's external source supports a; changes/conflicts on b taint a.
            if ext_key.get(b):
                support_sources[a].add(ext_key[b])
            if na.get("task_role") in {"evidence", "conclusion"}:
                dependents.setdefault(b, set()).add(a)
                corroboration_neighbors.setdefault(b, set()).add(a)
        elif etype == "supplements":
            # Non-same-source supplements between distinct external sites corroborate target (from_id -> to_id).
            if ext_key.get(a) and ext_key.get(a) != ext_key.get(b):
                support_sources[b].add(ext_key[a])
                corroboration_neighbors.setdefault(b, set()).add(a)

    # Propagate unresolved contradictions forward along depends_on (up to 3 hops)
    # so downstream calculations/conclusions resting on a contested premise are flagged.
    tainted_by: dict[int, set[int]] = {}
    tainted_downstream_by_conflict: dict[int, list[int]] = {}
    for c in unresolved_conflicts:
        cid = c.get("id")
        if type(cid) is not int:
            continue
        endpoints = {x for x in (c.get("from_id"), c.get("to_id")) if x in nodes}
        for ep in endpoints:
            tainted_by.setdefault(ep, set()).add(cid)
        visited = set(endpoints)
        frontier = deque((ep, 0) for ep in endpoints)
        downstream: list[int] = []
        while frontier:
            cur, depth = frontier.popleft()
            if depth >= 3:
                continue
            for nxt in sorted(dependents.get(cur, ())):
                if nxt in visited:
                    continue
                visited.add(nxt)
                tainted_by.setdefault(nxt, set()).add(cid)
                downstream.append(nxt)
                frontier.append((nxt, depth + 1))
        tainted_downstream_by_conflict[cid] = sorted(downstream)

    signals: dict[int, dict[str, Any]] = {}
    for nid, n in nodes.items():
        raw_c = n.get("confidence")
        conf_val = round(float(raw_c), 3) if isinstance(raw_c, (int, float)) and not isinstance(raw_c, bool) else None
        src_cat = str(n.get("source_category") or "")
        if not src_cat:
            src_cat = str(n.get("role") or "unknown")
        signals[nid] = {
            "confidence": conf_val,
            "tier": confidence_tier(n),
            "source_category": src_cat,
            "independent_sources": len(support_sources.get(nid, ())),
            "corroboration_degree": len(corroboration_neighbors.get(nid, ())),
            "tainted_by_conflicts": sorted(tainted_by.get(nid, ())),
        }
    return signals, tainted_downstream_by_conflict


def is_meta_graph_chatter(text: str) -> bool:
    """True for self-referential chatter about graph overlays, belief IDs, or tool budgets."""
    return bool(_SELF_META_CHATTER_RE.search(text or ""))


_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_STANDALONE_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])")


def _effective_token_count(text: str, own: frozenset[str]) -> int:
    cjk_n = len(_CJK_CHAR_RE.findall(text))
    return len(own) + (cjk_n // 3)


def _is_substantive_finding(node: dict[str, Any], text: str) -> bool:
    """Keep conclusion-grade or multi-fact/quantitative syntheses, not scratchpad chatter."""
    raw_belief = str(node.get("belief") or "")
    if (
        _PROCESS_META_RE.search(text)
        or _PROCESS_META_RE.search(raw_belief)
        or is_meta_graph_chatter(text)
        or is_meta_graph_chatter(raw_belief)
    ):
        return False
    if node["task_role"] == "conclusion":
        return True
    own = _content_tokens(text, extra_stop=_INVENTORY_WORDS)
    eff_len = _effective_token_count(text, own)
    if re.search(r"\d+(?:\.\d+)?%|\$\d+|[¥€£]\d+", text) or len(_STANDALONE_NUM_RE.findall(text)) >= 2:
        return eff_len >= 4
    entities = node.get("entities") or ()
    clause_seps = sum(text.count(p) for p in (",", "，", "、"))
    has_semi = ";" in text or "；" in text
    return eff_len >= 8 and (len(entities) >= 2 or has_semi or clause_seps >= 2)


def is_eligible_finding_node(node: dict[str, Any], text: str | None = None) -> bool:
    """Source-agnostic finding eligibility: both assistant syntheses and distilled tool evidence count."""
    if node.get("task_role") not in {"evidence", "conclusion"}:
        return False
    raw_belief = str(node.get("belief") or "")
    display_text = text if text is not None else _display(node)
    if not display_text:
        return False
    role = node.get("role")
    if role == "tool":
        if (
            _TOOL_BLOCKED_RE.search(raw_belief)
            or _TOOL_FAILED_RE.search(raw_belief)
            or _ATTEMPT_FAILURE_RE.search(raw_belief)
            or "returned no results" in raw_belief.lower()
            or "search budget exhausted" in raw_belief.lower()
            or "[tool call skipped]" in raw_belief.lower()
        ):
            return False
        if node.get("extraction_method") in _DISTILLED_TOOL_METHODS:
            own = _content_tokens(display_text, extra_stop=_INVENTORY_WORDS)
            return _effective_token_count(display_text, own) >= 3
        return _is_substantive_finding(node, display_text)
    if role == "assistant":
        return _is_substantive_finding(node, display_text)
    return False


def _normalize_attempt_target(tool_name: str, target: str) -> str:
    cleaned = target.strip().strip("[] ")
    if tool_name == "web_fetch":
        cleaned = re.sub(r"^https?://(?:www\.)?", "", cleaned, flags=re.I).rstrip("/")
    return _text_key(cleaned)


def _call_target(text: str) -> str:
    """The exact query/URL of a rule-extracted tool call, as the Agent sent it."""
    match = re.search(r"arguments\s*(\{.*\})", text)
    if match:
        try:
            args = json.loads(match[1])
        except ValueError:
            args = None
        if isinstance(args, dict):
            for key in ("url", "query", "q", "urls", "queries"):
                value = args.get(key)
                if isinstance(value, list):
                    value = "; ".join(str(v) for v in value)
                if isinstance(value, str) and value.strip():
                    return value
    quoted = re.search(r'(?:search for|call|fetch)\s+"([^"]+)"', text)
    return quoted[1] if quoted else ""


def format_cached_source_label(title: str, url: str) -> str:
    """Compact human-readable source label: strips noisy query parameters while preserving host/filename."""
    clean_title = " ".join((title or "").split()).strip()
    clean_url = (url or "").strip()
    host = ""
    tail = ""
    if clean_url:
        try:
            parsed = urlsplit(clean_url)
            host = (parsed.hostname or "").lower()
            if host.startswith("www."):
                host = host[4:]
            path_segs = [unquote(seg) for seg in parsed.path.split("/") if seg]
            if path_segs:
                tail = "/".join(path_segs[-2:]) if len(path_segs[-1]) < 12 and len(path_segs) >= 2 else path_segs[-1]
        except ValueError:
            host = ""
            tail = ""
    if clean_title and clean_title != clean_url:
        short_title = clean_title[:70].rstrip()
        return f"{short_title} ({host})" if host else short_title
    if host and tail:
        short_tail = tail if len(tail) <= 72 else tail[:69].rstrip() + "..."
        return f"{host} — {short_tail}"
    if host:
        return host
    return clean_url[:90]


_BINARY_CACHE_URL_RE = re.compile(
    r"\.(?:xlsx?|zip|gz|tgz|bz2|xz|7z|rar|parquet|feather|npy|npz|sqlite3?|db|bin|woff2?|ttf|otf|png|jpe?g|gif|webp|mp[34]|wav)(?:$|[?#])",
    re.I,
)
_BINARY_GARBLED_TEXT_RE = re.compile(r"(?:PK\x03\x04|\ufffd{3,}|\braw\s+binary\b|\bunreadable\s+binary\b)", re.I)


def collect_cached_sources(
    nodes: dict[int, dict[str, Any]],
    *,
    min_lines: int = 10,
    max_items: int = 20,
) -> list[dict[str, Any]]:
    """Collect deduplicated cached sources, filtering uninspected stub/challenge/binary blobs."""
    cached_sources: dict[str, dict[str, Any]] = {}
    action_inspect_counts: Counter[str] = Counter()
    result_inspect_keys: dict[str, set[tuple[Any, Any]]] = {}

    for nid, n in sorted(nodes.items()):
        if n.get("extraction_method") == "rule_tool_call":
            t_call = n.get("tool_name")
            if t_call in {"read_source", "find_in_source"}:
                args = n.get("tool_arguments")
                arg_sid = ""
                if isinstance(args, dict) and isinstance(args.get("source_id"), str):
                    arg_sid = args["source_id"].strip()
                if not arg_sid:
                    m_sid = re.search(r'"source_id"\s*:\s*"(S[1-9]\d*)"', str(n.get("belief") or ""))
                    if m_sid:
                        arg_sid = m_sid.group(1)
                if arg_sid:
                    action_inspect_counts[arg_sid] += 1
            elif t_call in {"run_python_code", "bash"}:
                args = n.get("tool_arguments")
                code_blob = (
                    (str(args.get("code") or args.get("command") or "") if isinstance(args, dict) else "")
                    + "\n"
                    + str(n.get("belief") or "")
                )
                for py_sid in set(re.findall(r"/sources/(S[1-9]\d*)\.txt\b", code_blob)):
                    action_inspect_counts[py_sid] += 1

        sc = n.get("source_cache")
        if not isinstance(sc, dict):
            continue
        sid = str(sc.get("source_id") or "").strip()
        if not sid:
            continue
        entry = cached_sources.setdefault(
            sid,
            {
                "source_id": sid,
                "url": "",
                "title": "",
                "python_path": "",
                "total_lines": None,
                "inspected": False,
                "inspect_calls": 0,
                "preview_truncated": False,
                "first_nid": nid,
            },
        )
        if sc.get("url") and not entry["url"]:
            entry["url"] = str(sc["url"])
        if sc.get("title") and not entry["title"]:
            entry["title"] = str(sc["title"])
        if sc.get("python_path") and not entry["python_path"]:
            entry["python_path"] = str(sc["python_path"])
        if isinstance(sc.get("total_lines"), int) and entry["total_lines"] is None:
            entry["total_lines"] = sc["total_lines"]
        tname = str(sc.get("tool_name") or n.get("tool_name") or "")
        if tname in {"read_source", "find_in_source"}:
            entry["inspected"] = True
            call_key = (_turn(n), n.get("tool_call_id") or f"res:{_turn(n)}:{n.get('tool_result_index', 0)}")
            result_inspect_keys.setdefault(sid, set()).add(call_key)
        if sc.get("preview_truncated"):
            entry["preview_truncated"] = True
        if _BINARY_GARBLED_TEXT_RE.search(str(n.get("belief") or "")) or _BINARY_GARBLED_TEXT_RE.search(str(sc.get("title") or "")):
            entry["is_binary"] = True

    for sid, entry in cached_sources.items():
        if _BINARY_CACHE_URL_RE.search(entry["url"]):
            entry["is_binary"] = True
        if entry.get("is_binary"):
            entry["preview_truncated"] = False
        calls_n = max(action_inspect_counts.get(sid, 0), len(result_inspect_keys.get(sid, ())))
        entry["inspect_calls"] = calls_n
        if calls_n > 0:
            entry["inspected"] = True

    def _sid_key(sid: str) -> tuple[int, str]:
        m = re.match(r"^[A-Za-z]+(\d+)$", sid)
        return (int(m.group(1)) if m else 10**9, sid)

    out: list[dict[str, Any]] = []
    for sid in sorted(cached_sources, key=_sid_key):
        entry = cached_sources[sid]
        if entry.get("is_binary") and not entry["inspected"]:
            continue
        lines_n = entry["total_lines"]
        if isinstance(lines_n, int) and lines_n < min_lines and not entry["inspected"] and not entry["preview_truncated"]:
            continue
        entry["label"] = format_cached_source_label(entry["title"], entry["url"])
        out.append(entry)
        if len(out) >= max_items:
            break
    return out


def _compute_external_backing_ids(
    nodes: dict[int, dict[str, Any]],
    edges: dict[int, dict[str, Any]],
    *,
    max_hops: int = 2,
) -> set[int]:
    """Return node IDs backed directly by external tool observations or via depends_on."""
    backed: set[int] = set()
    for nid, n in nodes.items():
        if n.get("extraction_method") == "rule_tool_call":
            continue
        if n.get("role") in {"tool", "function"} or bool(_external_source_key(n)):
            backed.add(nid)
            continue
        sc = n.get("source_cache")
        if (
            n.get("source_host")
            or n.get("source_url")
            or n.get("source_id")
            or (isinstance(sc, dict) and (sc.get("url") or sc.get("source_id")))
        ):
            backed.add(nid)
    if not backed:
        return backed
    for _ in range(max_hops):
        added = False
        for e in edges.values():
            if e.get("type") != "depends_on":
                continue
            a, b = e.get("from_id"), e.get("to_id")
            if a in nodes and b in backed and a not in backed:
                backed.add(a)
                added = True
        if not added:
            break
    return backed


def collect_substantive_conflicts(
    nodes: dict[int, dict[str, Any]],
    edges: dict[int, dict[str, Any]],
    *,
    resolved_conflict_ids: Collection[int] = (),
) -> list[dict[str, Any]]:
    """Return unresolved factual contradictions between substantive evidence/conclusion nodes."""
    resolved = {i for i in resolved_conflict_ids if type(i) is int}
    ext_backed = _compute_external_backing_ids(nodes, edges)
    out: list[dict[str, Any]] = []
    for rid, e in sorted(edges.items()):
        if rid in resolved or e.get("type") != "contradicts":
            continue
        a, b = e.get("from_id"), e.get("to_id")
        if a not in nodes or b not in nodes:
            continue
        na, nb = nodes[a], nodes[b]
        if na.get("task_role") not in {"evidence", "conclusion"} or nb.get("task_role") not in {"evidence", "conclusion"}:
            continue
        # An earlier unbacked assistant conjecture refuted by newer externally-backed evidence
        # is a superseded hypothesis, not an unresolved factual contradiction.
        a_backed, b_backed = a in ext_backed, b in ext_backed
        if a_backed != b_backed:
            unbacked_id, backed_id = (b, a) if a_backed else (a, b)
            if nodes[unbacked_id].get("role") == "assistant" and unbacked_id < backed_id:
                continue
        if any(
            _PROCESS_META_RE.search(str(end.get("belief") or ""))
            or is_meta_graph_chatter(str(end.get("belief") or ""))
            or _ATTEMPT_FAILURE_RE.search(str(end.get("belief") or ""))
            or "[exit code" in str(end.get("belief") or "")
            or "Traceback (most recent call last)" in str(end.get("belief") or "")
            for end in (na, nb)
        ):
            continue
        out.append({
            "id": rid,
            "from_id": a,
            "to_id": b,
            "from_text": _display(na),
            "to_text": _display(nb),
            "note": str(e.get("note") or "").strip(),
        })
    return out


def collect_failed_attempts(
    nodes: dict[int, dict[str, Any]],
    *,
    max_items: int | None = None,
    target_limit: int = 160,
    exclude_ids: Collection[int] = (),
) -> tuple[list[dict[str, Any]], list[int]]:
    """Cluster failed/blocked tool calls newest-first; return (chronological clusters, raw_attempt_ids)."""
    excluded = set(exclude_ids)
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
        outcome = _classify_failed_tool_outcome(body)
        aid = calls[n["tool_call_id"]]
        action = nodes[aid]
        tname = str(action.get("tool_name") or "tool")
        target = str(
            action.get("query") or action.get("url") or _call_target(str(action.get("belief") or ""))
        ).strip()
        if not outcome or not target or aid in excluded:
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

    if max_items is not None and len(clusters) > max_items:
        clusters = clusters[:max_items]
    formatted = [
        {
            "id": aid,
            "tool": tname,
            "outcome": outcome,
            "target": target if len(target) <= target_limit else target[: max(20, target_limit - 3)].rstrip() + "...",
            "extra_count": extra_count,
        }
        for aid, tname, outcome, target, _, _, extra_count in reversed(clusters)
    ]
    return formatted, [a[0] for a in raw_attempts]


_SENSITIVE_OR_TRACKING_QUERY_KEYS = frozenset({
    "token", "access_token", "auth", "sig", "signature", "api_key", "apikey",
    "expires", "exp", "fbclid", "gclid", "mc_cid", "mc_eid",
})


def _clean_display_url(url: str) -> str:
    """Keep the full official URL while stripping ephemeral auth/tracking query parameters."""
    raw = (url or "").strip()
    if not raw or "?" not in raw:
        return raw
    try:
        parsed = urlsplit(raw)
        kept = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if k.lower() not in _SENSITIVE_OR_TRACKING_QUERY_KEYS and not k.lower().startswith("utm_")
        ]
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(kept, doseq=True), parsed.fragment))
    except ValueError:
        return raw


def _format_cached_source_line(entry: dict[str, Any]) -> str:
    """Render one cached-source registry bullet with full official URL (single-point Sx↔URL binding)."""
    meta_parts: list[str] = []
    if entry["python_path"]:
        meta_parts.append(entry["python_path"])
    if entry["total_lines"] is not None:
        meta_parts.append(f"{entry['total_lines']} lines")
    if entry["inspected"]:
        meta_parts.append("inspected")
    elif entry["preview_truncated"]:
        meta_parts.append("preview only — unread")
    meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""
    raw_url = str(entry.get("url") or "").strip()
    clean_url = _clean_display_url(raw_url)
    clean_title = " ".join(str(entry.get("title") or "").split()).strip()
    has_distinct_title = bool(clean_title) and clean_title != raw_url and not clean_title.startswith(("http://", "https://"))
    if has_distinct_title and clean_url:
        short_title = clean_title[:70].rstrip()
        suffix = f": {escape(short_title, quote=False)} — {escape(clean_url, quote=False)}"
    elif clean_url:
        suffix = f" — {escape(clean_url, quote=False)}"
    elif entry.get("label"):
        suffix = f": {escape(entry['label'], quote=False)}"
    else:
        suffix = ""
    return f"- {escape(entry['source_id'], quote=False)}{meta_str}{suffix}"


_STATE_INLINE_SOURCE_URL_RE = re.compile(r"\[(S[1-9]\d*)\s+https?://[^\]]*\]?")
_STATE_RREF_RE = re.compile(r"\[?R(\d+)\]?")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _compact_state_source_tags(text: str) -> str:
    """Replace verbose `[Sx https://...]` tags with compact `[Sx]` (full URLs live in Cached sources)."""
    return _STATE_INLINE_SOURCE_URL_RE.sub(r"[\1]", text or "")


def _replace_edge_refs(text: str, edges: dict[int, dict[str, Any]]) -> str:
    """Translate internal `Rn` / `[Rn]` relation codes into `[Bfrom] vs [Bto]` node pairs."""
    if not text or "R" not in text:
        return text

    def _sub(match: re.Match[str]) -> str:
        rid = int(match.group(1))
        edge = edges.get(rid)
        if isinstance(edge, dict) and type(edge.get("from_id")) is int and type(edge.get("to_id")) is int:
            return f"[B{edge['from_id']}] vs [B{edge['to_id']}]"
        return match.group(0)

    return _STATE_RREF_RE.sub(_sub, text)


def _clip_state_text(text: str, limit: int = 240) -> str:
    cleaned = " ".join(_compact_state_source_tags(text or "").split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(20, limit - 3)].rstrip() + "..."


def _infer_node_steps(
    nodes: dict[int, dict[str, Any]],
    trajectory: list[dict[str, Any]] | None = None,
) -> dict[int, int]:
    """Infer 1-based chronological Step numbers for belief nodes when not supplied by caller."""
    turn_to_step: dict[int, int] = {}
    step = 0
    if isinstance(trajectory, list) and trajectory:
        for flat_idx, entry in enumerate(trajectory):
            if not isinstance(entry, dict):
                continue
            role = str(entry.get("role") or "").strip().lower()
            content = str(entry.get("content") or "")
            if role == "assistant" and content.strip():
                step += 1
                turn_to_step[flat_idx] = step
            elif role in {"tool", "function"} and step > 0:
                turn_to_step[flat_idx] = step
    else:
        turns_by_idx: dict[int, set[str]] = {}
        for n in nodes.values():
            t = _turn(n)
            if t is not None:
                turns_by_idx.setdefault(t, set()).add(str(n.get("role") or "").lower())
        for tidx in sorted(turns_by_idx):
            roles = turns_by_idx[tidx]
            if "assistant" in roles:
                step += 1
                turn_to_step[tidx] = step
            elif "tool" in roles and step > 0:
                turn_to_step[tidx] = step

    out: dict[int, int] = {}
    for nid, n in nodes.items():
        t = _turn(n)
        if t is not None and t in turn_to_step:
            out[nid] = turn_to_step[t]
    return out


def _thematic_terms(text: str) -> set[str]:
    """Extract bilingual matching terms (alphanumeric tokens + CJK character bigrams)."""
    norm = unicodedata.normalize("NFKC", _compact_state_source_tags(text or "")).casefold()
    terms: set[str] = set(_content_tokens(norm, extra_stop=_INVENTORY_WORDS))
    for span in _CJK_SPAN_RE.findall(norm):
        for idx in range(len(span) - 1):
            terms.add(span[idx : idx + 2])
    return terms


def _node_cached_source_id(node: dict[str, Any]) -> str:
    sc = node.get("source_cache")
    if isinstance(sc, dict):
        sid = str(sc.get("source_id") or "").strip()
        if sid:
            return sid
    sid_top = str(node.get("source_id") or "").strip()
    if re.match(r"^S[1-9]\d*$", sid_top):
        return sid_top
    return ""


def _build_deliverable_evidence_map(
    deliverables: Sequence[dict[str, Any]],
    nodes: dict[int, dict[str, Any]],
    edges: dict[int, dict[str, Any]],
    epistemic: dict[int, dict[str, Any]],
    *,
    backbone_ids: Sequence[int] = (),
    excluded_verify_ids: set[int] = frozenset(),
    max_related_per_deliverable: int = 18,
) -> list[dict[str, Any]]:
    """Deterministically expand each deliverable's anchor IDs with connected cross-step findings."""
    if not deliverables:
        return []

    sem_adj: dict[int, set[int]] = {}
    for e in edges.values():
        if e.get("type") not in {"depends_on", "supplements"}:
            continue
        if _REUSE_OR_SAME_NOTE_RE.match(str(e.get("note") or "").strip()):
            continue
        a, b = e.get("from_id"), e.get("to_id")
        if a in nodes and b in nodes and a != b:
            sem_adj.setdefault(a, set()).add(b)
            sem_adj.setdefault(b, set()).add(a)

    node_terms_cache: dict[int, set[str]] = {}
    node_ents_cache: dict[int, set[str]] = {}

    def _nterms(nid: int) -> set[str]:
        cached = node_terms_cache.get(nid)
        if cached is None:
            cached = _thematic_terms(_display(nodes[nid]))
            node_terms_cache[nid] = cached
        return cached

    def _nents(nid: int) -> set[str]:
        cached = node_ents_cache.get(nid)
        if cached is None:
            raw_ents = nodes[nid].get("entities") or ()
            cached = {
                _text_key(str(ent))
                for ent in raw_ents
                if isinstance(ent, str) and len(ent.strip()) >= 2
            }
            node_ents_cache[nid] = cached
        return cached

    profiles: list[dict[str, Any]] = []
    all_core_ids: set[int] = set()
    for entry in deliverables:
        cids = [eid for eid in entry.get("evidence_ids", ()) if type(eid) is int and eid in nodes]
        seen_c: set[int] = set()
        dedup_cids: list[int] = []
        for cid in cids:
            if cid not in seen_c:
                seen_c.add(cid)
                dedup_cids.append(cid)
        all_core_ids.update(dedup_cids)
        header_txt = " ".join(
            str(entry.get(k) or "")
            for k in ("item", "synthesis", "missing_detail")
        )
        h_terms = _thematic_terms(header_txt)
        s_terms = set().union(*(_nterms(cid) for cid in dedup_cids), set())
        s_ents = set().union(*(_nents(cid) for cid in dedup_cids), set())
        for ent_candidate in re.findall(r"[A-Za-z][A-Za-z0-9_§.-]{2,}", header_txt):
            s_ents.add(_text_key(ent_candidate))
        s_sids = {_node_cached_source_id(nodes[cid]) for cid in dedup_cids} - {""}
        hop1 = set().union(*(sem_adj.get(cid, set()) for cid in dedup_cids), set())
        hop2 = set().union(*(sem_adj.get(mid, set()) for mid in hop1), set()) - hop1 - set(dedup_cids)
        profiles.append({
            "core_ids": dedup_cids,
            "header_terms": h_terms,
            "seed_terms": s_terms,
            "seed_ents": s_ents,
            "seed_sids": s_sids,
            "hop1": hop1,
            "hop2": hop2,
            "related": [],
        })

    term_df: Counter[str] = Counter()
    ent_df: Counter[str] = Counter()
    sid_df: Counter[str] = Counter()
    for p in profiles:
        for t in (p["header_terms"] | p["seed_terms"]):
            term_df[t] += 1
        for ent in p["seed_ents"]:
            ent_df[ent] += 1
        for sid in p["seed_sids"]:
            sid_df[sid] += 1

    def _score_node_for_profile(nid: int, p: dict[str, Any]) -> float:
        score = 0.0
        cset = set(p["core_ids"])
        direct_Core = len(sem_adj.get(nid, set()) & cset)
        if direct_Core:
            score += min(8.0, 4.0 * direct_Core)
        elif nid in p["hop1"]:
            score += 4.0
        elif nid in p["hop2"]:
            score += 1.5

        ents = _nents(nid)
        shared_ents = ents & p["seed_ents"]
        if shared_ents:
            score += min(5.0, sum(2.4 / max(1, ent_df[e]) for e in shared_ents))

        nterms = _nterms(nid)
        if nterms:
            h_shared = nterms & p["header_terms"]
            if h_shared and p["header_terms"]:
                h_weight = sum(1.0 / max(1, term_df[t]) for t in h_shared)
                h_norm = max(3.0, min(12.0, float(len(p["header_terms"]))))
                score += min(4.5, 4.5 * (h_weight / h_norm))
            s_shared = nterms & p["seed_terms"]
            if s_shared and p["seed_terms"]:
                s_weight = sum(1.0 / max(1, term_df[t]) for t in s_shared)
                s_norm = max(5.0, min(20.0, float(len(p["seed_terms"]))))
                score += min(2.5, 2.5 * (s_weight / s_norm))

        nsid = _node_cached_source_id(nodes[nid])
        if nsid and nsid in p["seed_sids"] and score >= 0.6:
            score += 1.0 / max(1, sid_df[nsid])
        return score

    # Fold any unattached organizer backbone_finding_ids into their best-matching deliverable.
    for bid in backbone_ids:
        if type(bid) is not int or bid not in nodes or bid in all_core_ids or bid in excluded_verify_ids:
            continue
        best_idx = max(range(len(profiles)), key=lambda idx: _score_node_for_profile(bid, profiles[idx]))
        if _score_node_for_profile(bid, profiles[best_idx]) >= 0.5:
            profiles[best_idx]["core_ids"].append(bid)
            all_core_ids.add(bid)

    # Collect all substantive non-core findings in the graph and deduplicate near-identical paraphrases.
    candidate_pool: list[int] = []
    for nid, n in nodes.items():
        if nid in all_core_ids or nid in excluded_verify_ids:
            continue
        sig = epistemic.get(nid) or {}
        if sig.get("tier") == "low" and sig.get("independent_sources", 0) == 0:
            continue
        if not is_eligible_finding_node(n, _display(n)):
            continue
        candidate_pool.append(nid)

    distinct_pool = _distinct(
        candidate_pool,
        nodes,
        cover_threshold=0.75,
        jaccard_threshold=0.65,
        extra_stop=_INVENTORY_WORDS,
    )

    tier_rank = {"high": 3, "medium": 2, "low": 1, "": 0}
    for nid in distinct_pool:
        scored = [(idx, _score_node_for_profile(nid, profiles[idx])) for idx in range(len(profiles))]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        best_idx, best_score = scored[0]
        if best_score < 1.25:
            continue
        profiles[best_idx]["related"].append((nid, best_score))
        if len(scored) > 1:
            sec_idx, sec_score = scored[1]
            if sec_score >= 2.8 and sec_score >= 0.82 * best_score:
                profiles[sec_idx]["related"].append((nid, sec_score))

    out: list[dict[str, Any]] = []
    for p in profiles:
        rel_sorted = sorted(
            p["related"],
            key=lambda pair: (
                round(pair[1] + 0.85 * tier_rank.get((epistemic.get(pair[0]) or {}).get("tier", ""), 0), 3),
                (epistemic.get(pair[0]) or {}).get("independent_sources", 0),
                pair[0],
            ),
            reverse=True,
        )[:max_related_per_deliverable]
        related_ids = sorted(pair[0] for pair in rel_sorted)
        all_ids = sorted(set(p["core_ids"]) | set(related_ids))
        out.append({
            "core_ids": list(p["core_ids"]),
            "related_ids": related_ids,
            "all_ids": all_ids,
        })
    return out


def _render_organized_task_state(
    state: dict[str, Any],
    nodes: dict[int, dict[str, Any]],
    edges: dict[int, dict[str, Any]],
    organized: dict[str, Any],
    budget: int | None,
    *,
    visible_elsewhere: set[int],
    current_step: int | None,
    node_steps: dict[int, int] | None = None,
    compacted_step_ids: Collection[int] | None = None,
) -> tuple[str, list[int], list[int], list[str]]:
    """Render confidence-guided `<task_state>` thematic index & analytical spine from BCG + TSG Organizer."""
    org_step = organized.get("assistant_turns")
    cur_step = (
        current_step
        if type(current_step) is int and current_step > 0
        else len({t for n in nodes.values() if n.get("role") == "assistant" and (t := _turn(n)) is not None})
    )
    compacted_set = {int(s) for s in compacted_step_ids} if compacted_step_ids is not None else None
    has_compacted_steps = compacted_set is None or bool(compacted_set)
    recover_clause = (
        "; use `bcg_recover` only for compacted findings without an `Sx` cache file (such as earlier search hit lists)"
        if has_compacted_steps
        else ""
    )
    blocks_ref = (
        "`## Step K` blocks and `(raw)` turns above"
        if has_compacted_steps
        else "`(raw)` turns above"
    )
    guide_body = (
        "IMPORTANT: Each deliverable below indexes relevant findings across steps. "
        f"Treat this block as your thematic navigation map and analytical spine — read the {blocks_ref} "
        "first for exact figures, causal mechanisms, qualifying conditions, quotes, and tables; when finer "
        "original text or full tables are needed, inspect cached documents (`->Sx` / `/sources/Sx.txt`) "
        f"directly via `read_source`, `find_in_source`, or `run_python_code`{recover_clause} (and fetch promising `[URL: ...]` "
        "primary leads from earlier search steps directly rather than repeating broad queries). "
        "Continue targeted searching and reading while key sub-dimensions, named frameworks/entities, or unread "
        "primary sources remain open; once core evidence is well covered, synthesize clear causal mechanisms "
        "(explaining both how a mechanism works and what functional purpose or downstream consequence it produces), "
        "direct side-by-side cross-framework/case comparisons, and boundary conditions from high- and externally sourced "
        "medium-confidence findings (treat medium-confidence external web/company/institutional facts as valid citable "
        "evidence — never omit or mark them 'unverified'), and cross-check only genuinely low-confidence unbacked guesses or conflicted items."
    )
    lag = 0
    if type(org_step) is int and org_step > 0:
        lag = max(0, cur_step - org_step) if cur_step >= org_step else 0
        if lag == 0:
            freshness = "up to date through your latest turn"
        elif lag == 1:
            freshness = "assessed before your latest turn — reconcile with your last turn above"
        else:
            freshness = f"assessed {lag} turns ago — reconcile with your last {lag} turns above"
        header = f"## Task state\nLive BCG thematic index & reasoning state ({freshness}).\n{guide_body}"
    else:
        header = f"## Task state\nLive BCG thematic index & reasoning state.\n{guide_body}"

    resolved_conflicts = {i for i in organized.get("resolved_conflict_ids", ()) if type(i) is int}
    conflicts = collect_substantive_conflicts(nodes, edges, resolved_conflict_ids=resolved_conflicts)
    epistemic, conflict_taints = compute_epistemic_signals(nodes, edges, conflicts)
    step_by_nid = dict(node_steps) if node_steps is not None else _infer_node_steps(nodes)

    conflict_endpoints: set[int] = set()
    for c in conflicts:
        conflict_endpoints.add(c["from_id"])
        conflict_endpoints.add(c["to_id"])

    verify_ids = [
        i for i in (organized.get("verify_finding_ids") or ())
        if type(i) is int and i in nodes
        and not (
            (epistemic.get(i) or {}).get("tier") == "high"
            and not (epistemic.get(i) or {}).get("tainted_by_conflicts")
        )
    ][:3]
    backbone_ids = [
        i for i in (organized.get("backbone_finding_ids") or ())
        if type(i) is int and i in nodes and i not in verify_ids
    ][:8]

    valid_cached_sids = {
        entry["source_id"]
        for entry in collect_cached_sources(nodes, min_lines=10, max_items=50)
    }

    def _sid_sort_key(sid: str) -> tuple[int, str]:
        m = re.match(r"^[A-Za-z]+(\d+)$", sid)
        return (int(m.group(1)) if m else 10**9, sid)

    def _node_conf_phrase(nid: int) -> str:
        sig = epistemic.get(nid) or {}
        if nid in conflict_endpoints or sig.get("tainted_by_conflicts"):
            return "contested"
        tier = sig.get("tier") or ""
        return f"{tier} confidence" if tier else "unrated"

    def _format_core_evidence(cids: list[int]) -> str:
        if not cids:
            return "(none yet)"
        labels = [_node_conf_phrase(cid) for cid in cids]
        unique_labels = set(labels)
        if len(unique_labels) == 1:
            only = labels[0]
            id_str = ", ".join(f"B{cid}" for cid in cids)
            return f"[{id_str}] ({only})" if only != "unrated" else f"[{id_str}]"
        label_order = ("high confidence", "medium confidence", "low confidence", "contested", "unrated")
        parts: list[str] = []
        for lbl in label_order:
            group = [cid for cid, l in zip(cids, labels) if l == lbl]
            if not group:
                continue
            id_str = ", ".join(f"B{cid}" for cid in group)
            parts.append(f"[{id_str}] ({lbl})" if lbl != "unrated" else f"[{id_str}]")
        return ", ".join(parts)

    def _format_step_directory(nids: list[int]) -> str:
        by_step: dict[int, list[int]] = {}
        for nid in sorted(set(nids)):
            s = int(step_by_nid.get(nid) or 0)
            by_step.setdefault(s, []).append(nid)
        chunks: list[str] = []
        for s in sorted(k for k in by_step if k > 0):
            step_nids = by_step[s]
            is_raw_step = compacted_set is not None and s not in compacted_set
            if is_raw_step:
                raw_sids = sorted(
                    {
                        sid
                        for nid in step_nids
                        if (sid := _node_cached_source_id(nodes[nid]))
                        and (not valid_cached_sids or sid in valid_cached_sids)
                    },
                    key=_sid_sort_key,
                )
                has_contested = any(
                    nid in conflict_endpoints or (epistemic.get(nid) or {}).get("tainted_by_conflicts")
                    for nid in step_nids
                )
                tags = ["raw", *raw_sids, *(["contested"] if has_contested else [])]
                chunks.append(f"Step {s} ({', '.join(tags)})")
                continue
            refs: list[str] = []
            for nid in step_nids:
                sid = _node_cached_source_id(nodes[nid])
                if sid and valid_cached_sids and sid not in valid_cached_sids:
                    sid = None
                base_ref = f"B{nid}->{sid}" if sid else f"B{nid}"
                is_contested = nid in conflict_endpoints or (epistemic.get(nid) or {}).get("tainted_by_conflicts")
                refs.append(f"{base_ref} (contested)" if is_contested else base_ref)
            chunks.append(f"Step {s} [{', '.join(refs)}]")
        if 0 in by_step:
            refs0 = [
                f"B{nid}->{sid}" if (sid := _node_cached_source_id(nodes[nid])) else f"B{nid}"
                for nid in by_step[0]
            ]
            chunks.append(f"[{', '.join(refs0)}]")
        return "; ".join(chunks)

    # (section, priority, order, lines, belief ids, edge ids)
    items: list[tuple[int, int, int, list[str], set[int], set[int]]] = []

    def add(section: int, priority: int, order: int, lines: list[str], ids: set[int],
            edge_ids: set[int] = frozenset()) -> None:
        items.append((section, priority, order, lines, set(ids), set(edge_ids)))

    # 0. Deliverables, analytical synthesis & cross-step evidence map
    raw_delivs = [
        entry for entry in (organized.get("deliverables") or ())
        if isinstance(entry, dict) and entry.get("item")
    ]
    pure_low_verify = {
        vid for vid in verify_ids
        if (epistemic.get(vid) or {}).get("tier") == "low"
        and not (epistemic.get(vid) or {}).get("tainted_by_conflicts")
    }
    expanded_map = _build_deliverable_evidence_map(
        raw_delivs,
        nodes,
        edges,
        epistemic,
        backbone_ids=backbone_ids,
        excluded_verify_ids=pure_low_verify,
    )

    def _nents_for_cover(nid: int) -> set[str]:
        return {
            _text_key(str(ent))
            for ent in (nodes[nid].get("entities") or ())
            if isinstance(ent, str) and len(ent.strip()) >= 3
        }

    def _format_compacted_deref_bullet(nid: int, *, prefix: str = "     * ", max_chars: int = 320) -> str:
        s_n = int(step_by_nid.get(nid) or 0)
        sid_n = _node_cached_source_id(nodes[nid])
        if sid_n and valid_cached_sids and sid_n not in valid_cached_sids:
            sid_n = None
        loc_parts = [f"B{nid}"]
        if s_n > 0:
            loc_parts.append(f"Step {s_n}->{sid_n}" if sid_n else f"Step {s_n}")
        elif sid_n:
            loc_parts.append(f"->{sid_n}")
        claim_txt = _clip_state_text(_display(nodes[nid]), max_chars)
        return f"{prefix}[{', '.join(loc_parts)}] {claim_txt}"

    shown_compacted_deref: set[int] = set()
    covered_entities: set[str] = set()
    for m_ev in expanded_map:
        for aid_m in m_ev["all_ids"]:
            if aid_m in nodes:
                covered_entities.update(_nents_for_cover(aid_m))

    for idx, (entry, ev_map) in enumerate(zip(raw_delivs, expanded_map), start=1):
        d_status = str(entry.get("status") or "missing")
        core_ids = ev_map["core_ids"]
        all_ids = ev_map["all_ids"]
        deliv_sids = sorted(
            {
                sid
                for nid in all_ids
                if (sid := _node_cached_source_id(nodes[nid]))
                and (not valid_cached_sids or sid in valid_cached_sids)
            },
            key=_sid_sort_key,
        )
        entry_lines = [
            f"{idx}. [{escape(d_status, quote=False)}] {escape(_replace_edge_refs(str(entry['item']), edges), quote=False)}"
        ]
        if core_ids:
            src_part = f" | Sources: {', '.join(deliv_sids)}" if deliv_sids else ""
            entry_lines.append(f"   - Core evidence: {_format_core_evidence(core_ids)}{src_part}")
        if all_ids:
            step_dir = _format_step_directory(all_ids)
            if step_dir:
                entry_lines.append(f"   - Cross-step findings by step: {step_dir}")
        if compacted_set:
            # Dereference compacted-step findings inline at the tail so the agent sees concrete
            # figures, dates, mechanisms, and named entities without losing recency attention
            # (skipping uncompacted raw steps which already sit verbatim right above <task_state>).
            comp_cands: list[int] = []
            for cand_nid in (*core_ids, *ev_map["related_ids"]):
                if (
                    cand_nid in shown_compacted_deref
                    or cand_nid not in nodes
                    or cand_nid in conflict_endpoints
                    or cand_nid in pure_low_verify
                ):
                    continue
                s_cand = int(step_by_nid.get(cand_nid) or 0)
                if s_cand not in compacted_set:
                    continue
                if nodes[cand_nid].get("role") != "tool" and nodes[cand_nid].get("task_role") != "conclusion":
                    continue
                if not is_eligible_finding_node(nodes[cand_nid], _display(nodes[cand_nid])):
                    continue
                comp_cands.append(cand_nid)
            comp_distinct = _distinct(
                comp_cands,
                nodes,
                cover_threshold=0.62,
                jaccard_threshold=0.52,
                extra_stop=_INVENTORY_WORDS,
            )
            core_set_d = set(core_ids)
            ordered_deref = [i for i in comp_distinct if i in core_set_d] + [
                i for i in comp_distinct if i not in core_set_d
            ]
            picked_deref = ordered_deref[:5]
            if picked_deref:
                entry_lines.append("   - Key compacted findings:")
                for p_nid in picked_deref:
                    shown_compacted_deref.add(p_nid)
                    covered_entities.update(_nents_for_cover(p_nid))
                    entry_lines.append(_format_compacted_deref_bullet(p_nid))
        synth_txt = _replace_edge_refs(str(entry.get("synthesis") or "").strip(), edges)
        if synth_txt and d_status not in {"missing"}:
            entry_lines.append(f"   - Cross-step synthesis: {escape(synth_txt, quote=False)}")
        raw_missing = _replace_edge_refs(str(entry.get("missing_detail") or "").strip(), edges)
        if d_status == "blocked":
            detail_text = escape(raw_missing or "unavailable in environment", quote=False)
            entry_lines.append(f"   - Scope / availability limitation: {detail_text} (note limitation clearly in report)")
        elif d_status == "contested" and raw_missing:
            entry_lines.append(f"   - Disputed point to resolve: {escape(raw_missing, quote=False)}")
        elif d_status not in {"strong", "covered"} and raw_missing:
            entry_lines.append(f"   - Open gap to investigate: {escape(raw_missing, quote=False)}")
        add(0, 0, idx, entry_lines, set(all_ids))

    # Submodular greedy entity-cover safety net over compacted tool findings: surface up to 7
    # distinct compacted findings carrying proper-noun entities not yet covered by deliverables.
    if compacted_set and raw_delivs:
        all_mapped_ids = set().union(*(set(m_ev["all_ids"]) for m_ev in expanded_map), set())
        unmapped_compacted = [
            nid
            for nid, n in nodes.items()
            if nid not in all_mapped_ids
            and nid not in shown_compacted_deref
            and nid not in conflict_endpoints
            and nid not in pure_low_verify
            and int(step_by_nid.get(nid) or 0) in compacted_set
            and n.get("role") == "tool"
            and (epistemic.get(nid) or {}).get("independent_sources", 0) >= 1
            and not (epistemic.get(nid) or {}).get("tainted_by_conflicts")
            and is_eligible_finding_node(n, _display(n))
        ]
        unmapped_distinct = set(
            _distinct(
                unmapped_compacted,
                nodes,
                cover_threshold=0.72,
                jaccard_threshold=0.62,
                extra_stop=_INVENTORY_WORDS,
            )
        )
        novel_entity_picks: list[int] = []
        for _ in range(5):
            best_pick: tuple[float, int, set[str]] | None = None
            for nid in unmapped_distinct:
                nov = _nents_for_cover(nid) - covered_entities
                if len(nov) < 2:
                    continue
                conf_v = float((epistemic.get(nid) or {}).get("confidence") or 0.0)
                sc_v = min(5.0, float(len(nov))) + 1.2 * conf_v
                if best_pick is None or (sc_v, nid) > (best_pick[0], best_pick[1]):
                    best_pick = (sc_v, nid, nov)
            if best_pick is None:
                break
            novel_entity_picks.append(best_pick[1])
            unmapped_distinct.remove(best_pick[1])
            covered_entities.update(best_pick[2])
        if novel_entity_picks:
            nov_lines = ["- Additional compacted findings covering distinct entities:"]
            for nov_nid in novel_entity_picks:
                nov_lines.append(_format_compacted_deref_bullet(nov_nid, prefix="  * ", max_chars=280))
            add(0, 0, 990, nov_lines, set(novel_entity_picks))

    next_explore = _replace_edge_refs(
        str(
            organized.get("next_explore")
            or organized.get("focus")
            or organized.get("readiness_reason")
            or organized.get("strategy_note")
            or ""
        ).strip(),
        edges,
    )
    if next_explore:
        lag_note = ""
        if lag == 1 and type(org_step) is int and org_step > 0:
            lag_note = f" (from Step {org_step}; skip actions already completed in Step {cur_step} above)"
        elif lag > 1 and type(org_step) is int and org_step > 0:
            lag_note = f" (from Step {org_step}; skip actions already completed in Steps {org_step + 1}-{cur_step} above)"
        add(0, 0, 1000, [f"- Next explore: {escape(next_explore, quote=False)}{lag_note}"], set())
    elif raw_delivs:
        add(
            0,
            0,
            1000,
            [
                "- Synthesis readiness (core evidence converged — produce complete final response now):",
                "  * Causal & functional depth: wherever mechanisms, policies, designs, or drivers are analyzed, explain the complete chain (HOW the mechanism operates -> WHY it exists / what functional purpose, rationale, or downstream consequence it produces).",
                "  * Comparative & factual completeness: integrate all verified dereferenced [Bn] figures, dates, named cases/entities, and qualifying conditions above plus verbatim raw turns, make direct side-by-side A vs B comparisons (objectives, mechanisms, trade-offs, boundary conditions), verify full table row/column completeness, and cite original verified URLs.",
            ],
            set(),
        )
    synthesis_angle = _replace_edge_refs(str(organized.get("synthesis_angle") or "").strip(), edges)
    if synthesis_angle:
        add(0, 0, 1001, [f"- Overall synthesis: {escape(synthesis_angle, quote=False)}"], set())

    # 1. Open contradictions & claims to verify (plain language, zero cryptic [Rn] or decimal codes)
    def _conflict_side_summary(nid: int) -> str:
        sig = epistemic.get(nid) or {}
        tier = sig.get("tier") or ""
        tier_txt = f"{tier} confidence" if tier else "unrated"
        s = step_by_nid.get(nid)
        loc = f"Step {s} [B{nid}]" if s else f"[B{nid}]"
        snippet = _clip_state_text(_display(nodes[nid]), 110)
        return f'{loc} ({tier_txt}: "{snippet}")'

    already_flagged_in_conflicts: set[int] = set()
    for c in conflicts[-8:]:
        a_id, b_id = c["from_id"], c["to_id"]
        already_flagged_in_conflicts.update({a_id, b_id})
        reason_part = f" — Reason: {escape(_replace_edge_refs(c['note'], edges), quote=False)}" if c["note"] else ""
        tainted_ids = conflict_taints.get(c["id"]) or []
        already_flagged_in_conflicts.update(tainted_ids[:4])
        downstream_part = (
            f" | Downstream conclusions relying on this disputed premise: {', '.join(f'[B{tid}]' for tid in tainted_ids[:4])}"
            if tainted_ids
            else ""
        )
        add(
            1,
            1,
            c["id"],
            [f"- Contradiction: {_conflict_side_summary(a_id)} conflicts with {_conflict_side_summary(b_id)}{reason_part}{downstream_part}"],
            {a_id, b_id, *tainted_ids[:4]},
            {c["id"]},
        )

    for order_idx, vid in enumerate(verify_ids):
        if vid in already_flagged_in_conflicts:
            continue
        sig = epistemic.get(vid) or {}
        tier = sig.get("tier") or ""
        if sig.get("tainted_by_conflicts"):
            why = "relies on an unresolved disputed premise"
        elif sig.get("independent_sources", 0) == 0:
            why = "assistant inference with no external source yet"
        else:
            why = "single or weak source needing corroboration"
        qual = f"{tier} confidence; {why}" if tier else why
        v_step = step_by_nid.get(vid)
        v_loc = f"Step {v_step} [B{vid}]" if v_step else f"[B{vid}]"
        add(
            1,
            1,
            10**6 + order_idx,
            [f"- Needs verification: {v_loc} ({qual}): {_clip_state_text(_display(nodes[vid]), 180)}"],
            {vid},
        )

    # 2. Safety net ONLY for earlier findings whose step blocks were evicted outside the visible window.
    closed_gaps = {c.get("gap_id") for c in state.get("gap_closures", []) if isinstance(c, dict)}
    org_as_of = organized["as_of_node_id"]
    org_keep_findings = {i for i in organized.get("keep_finding_ids", ()) if type(i) is int}
    omitted_candidates = [
        i for i, n in nodes.items()
        if i not in visible_elsewhere
        and i not in verify_ids
        and (not n.get("gap_quote") or i in closed_gaps)
        and not _ATTEMPT_FAILURE_RE.search(str(n.get("belief") or ""))
        and is_eligible_finding_node(n, _display(n))
    ]
    if org_keep_findings:
        omitted_candidates = [
            i for i in omitted_candidates
            if (i <= org_as_of and i in org_keep_findings) or i > org_as_of or i in backbone_ids
        ]
    omitted_kept = _distinct(
        omitted_candidates,
        nodes,
        cover_threshold=0.60,
        jaccard_threshold=0.50,
        extra_stop=_INVENTORY_WORDS,
    )
    if len(omitted_kept) > 12:
        backbone_set = set(backbone_ids)
        ranked = sorted(
            omitted_kept,
            key=lambda i: (
                i in backbone_set,
                epistemic.get(i, {}).get("confidence") or 0.0,
                nodes[i].get("task_role") == "conclusion",
                i,
            ),
        )
        omitted_kept = sorted(ranked[-12:])
    for i in omitted_kept:
        sig = epistemic.get(i) or {}
        tier = sig.get("tier") or ""
        t_tag = f" ({tier} confidence)" if tier else ""
        s_i = step_by_nid.get(i)
        loc_i = f"Step {s_i} [B{i}]" if s_i else f"[B{i}]"
        add(2, 4, 10**6 + i, [f"- {loc_i}{t_tag}: {_clip_state_text(_display(nodes[i]), 220)}"], {i})

    # 3. Cached sources (live deterministic registry, filtered & compacted)
    for order_idx, entry in enumerate(collect_cached_sources(nodes, min_lines=10, max_items=20)):
        add(3, 2, order_idx, [_format_cached_source_line(entry)], {entry["first_nid"]})

    # 4. Recent blocked / failed tool attempts (live deterministic registry, bounded to 6 recent clusters)
    failed_clusters, _ = collect_failed_attempts(nodes, max_items=6, target_limit=140)
    for order_idx, item in enumerate(failed_clusters):
        suffix = f" (+{item['extra_count']} similar)" if item["extra_count"] else ""
        add(
            4,
            3,
            order_idx,
            [f"- [B{item['id']}]{suffix} {item['tool']}: \"{escape(item['target'], quote=False)}\" → {item['outcome']}"],
            {item["id"]},
        )

    if not items:
        return "", [], [], []
    selected = items
    if budget is not None:
        selected, size, used = [], len(header) + 1, set()
        for item in sorted(items, key=lambda x: (x[1], x[2])):
            extra = sum(len(line) + 1 for line in item[3]) + (
                0 if item[0] in used else len(_ORGANIZED_SECTIONS[item[0]]) + 1
            )
            if size + extra > budget:
                continue
            size += extra
            used.add(item[0])
            selected.append(item)
        if not selected:
            return "", [], [], []

    lines = [header]
    for section, title in enumerate(_ORGANIZED_SECTIONS):
        block = sorted((x for x in selected if x[0] == section), key=lambda x: (x[1], x[2]))
        if block:
            lines.append(title)
            lines.extend(line for x in block for line in x[3])
    ids = sorted(set().union(*(x[4] for x in selected))) if selected else []
    edge_ids = sorted(set().union(*(x[5] for x in selected))) if selected else []
    return "\n".join(lines), ids, edge_ids, []


def render_task_state(
    snapshot: dict[str, Any],
    budget: int | None,
    *,
    already_visible_node_ids: Collection[int] = (),
    current_step: int | None = None,
    node_steps: dict[int, int] | None = None,
    compacted_step_ids: Collection[int] | None = None,
) -> tuple[str, list[int], list[int], list[str]]:
    """Render the workspace task state.

    When TSG Organizer output is available (with deliverables or focus), renders the
    thematic navigation map & analytical synthesis dashboard (Deliverables + cross-step
    evidence map, Open contradictions & claims to verify, evicted-window safety net,
    Cached sources, Recent blocked attempts). Otherwise falls back to the deterministic
    five-section graph projection.
    """
    state = snapshot.get("task_state") or {}
    if state.get("version") not in READABLE_VERSIONS:
        return "", [], [], []
    if state["version"] == 1:
        hops = state.get("max_hops", 3)
        state = build_task_state(snapshot, max_hops=hops if type(hops) is int and hops >= 0 else 3)
    visible_elsewhere = {i for i in already_visible_node_ids if type(i) is int}
    raw_node_list = snapshot.get("nodes")
    if not isinstance(raw_node_list, list):
        raw_node_list = snapshot.get("beliefs") or []
    nodes = _task_node_view(raw_node_list)
    edges = {r["id"]: r for r in snapshot.get("relations", []) if type(r.get("id")) is int}
    root = state.get("root") or {}
    raw_org = state.get("organized")
    organized = (
        raw_org
        if isinstance(raw_org, dict)
        and raw_org.get("version") == 1
        and type(raw_org.get("as_of_node_id")) is int
        else None
    )
    if organized is not None and (
        organized.get("deliverables")
        or organized.get("next_explore")
        or organized.get("synthesis_angle")
        or organized.get("focus")
    ):
        resolved_node_steps = (
            node_steps
            if node_steps is not None
            else _infer_node_steps(nodes, snapshot.get("trajectory"))
        )
        return _render_organized_task_state(
            state,
            nodes,
            edges,
            organized,
            budget,
            visible_elsewhere=visible_elsewhere,
            current_step=current_step,
            node_steps=resolved_node_steps,
            compacted_step_ids=compacted_step_ids,
        )
    org_as_of = organized["as_of_node_id"] if organized else -1
    org_done_subtasks = set(organized.get("completed_subtask_ids", ())) if organized else set()
    org_keep_findings = set(organized.get("keep_finding_ids", ())) if organized else set()
    org_keep_gaps = set(organized.get("keep_gap_ids", ())) if organized else set()
    org_retired_gaps = set(organized.get("retired_gap_ids", ())) if organized else set()
    tasks = {t["belief_id"]: t for t in state.get("nodes", [])
             if t.get("kind") == "task" and t.get("belief_id") in nodes}

    def _is_org_done_subtask(bid: int, t: dict[str, Any]) -> bool:
        return (
            organized is not None
            and bid <= org_as_of
            and bid in org_done_subtasks
            and t["status"] not in _DONE_STATUSES
            and (t.get("status_source_id") or 0) <= org_as_of
        )

    active_tasks = {
        i: t for i, t in tasks.items()
        if t["status"] not in _DONE_STATUSES and not _is_org_done_subtask(i, t)
    }
    # (section, priority, order, lines, belief ids, edge ids, task ids)
    items: list[tuple[int, int, int, list[str], set[int], set[int], list[str]]] = []
    shown: set[int] = set()

    def tag(node: dict[str, Any]) -> str:
        refs = [f"[T{i}]" for i in node.get("task_ids", []) if i in tasks]
        return f" (for {', '.join(refs)})" if refs else ""

    def add(section: int, priority: int, order: int, lines: list[str], ids: set[int],
            edge_ids: set[int] = frozenset(), task_ids: Sequence[str] = (),
            *, mark_shown: bool = True) -> None:
        items.append((section, priority, order, lines, set(ids), set(edge_ids), list(task_ids)))
        if mark_shown:
            shown.update(ids)

    # 1. Overall status, constraints and the subtask tree.
    status_id = root.get("status_source_id")
    if status_id in nodes:
        phrase = _STATUS_PHRASES.get(nodes[status_id].get("task_status"), "reported")
        add(0, 0, 0, [f"- Overall task (the original user request): {phrase} [B{status_id}] — "
                      f"{_display(nodes[status_id])}"], {status_id})
    elif not tasks:
        loose = [i for i in state.get("unassigned_progress_ids", []) if i in nodes]
        if loose:
            add(0, 0, 0, [f"- Latest reported progress [B{max(loose)}]: {_display(nodes[max(loose)])}"], {max(loose)})
    if tasks:
        children: dict[int | None, list[int]] = {}
        for i, t in tasks.items():
            parents = [int(p[1:]) for p in t.get("parent_ids", []) if p[1:].isdigit() and int(p[1:]) in tasks]
            children.setdefault(max(parents) if parents else None, []).append(i)
        # Collapse near-duplicate open assistant leaf subtasks without hiding distinct user items or numbered entities.
        open_leaves = [
            i for i, t in tasks.items()
            if i not in children and nodes[i].get("role") == "assistant"
            and t["status"] == "open" and not t.get("status_source_id")
            and not _is_org_done_subtask(i, t)
        ]
        dropped_leaves: set[int] = set()
        if len(open_leaves) > 6:
            keep_open_leaves = set(
                _distinct(open_leaves, nodes, cover_threshold=0.82, jaccard_threshold=0.75)
            )
            dropped_leaves = set(open_leaves) - keep_open_leaves
        for parent_key, kids in list(children.items()):
            kids = [k for k in kids if k not in dropped_leaves]
            kids.sort(key=lambda i: (tasks[i]["status"] in _DONE_STATUSES or _is_org_done_subtask(i, tasks[i]), i))
            children[parent_key] = kids
        add(0, 2, 0, ["- Subtasks:"], set())
        stack = [(i, 1) for i in reversed(children.get(None, []))]
        visited: set[int] = set()
        order = 1
        while stack:
            i, depth = stack.pop()
            if i in visited:
                continue
            visited.add(i)
            t, pad = tasks[i], "  " * depth
            status_label = (
                "complete (supported by findings, not verified)"
                if _is_org_done_subtask(i, t)
                else _task_status_text(t)
            )
            lines = [f"{pad}- [T{i}] {status_label} — {_display(nodes[i])} [B{i}]"]
            ids = {i}
            update = t.get("status_source_id")
            if update in nodes:
                body = "" if update in shown else f": {_display(nodes[update])}"
                lines.append(f"{pad}  latest update [B{update}]{body}")
                ids.add(update)
            add(0, 2, order, lines, ids, task_ids=[t["id"]])
            order += 1
            stack.extend((k, depth + 1) for k in reversed(children.get(i, [])))

    # Classify open gaps and process-level failure notes up front so findings exclude both.
    task_gap_ids = {i for t in active_tasks.values() for i in t.get("open_gap_ids", []) if i in nodes}
    global_gap_ids = {i for i in (*root.get("open_gap_ids", []), *state.get("unassigned_gap_ids", [])) if i in nodes}
    open_gaps = task_gap_ids | global_gap_ids
    failure_notes = {i for i in open_gaps if _ATTEMPT_FAILURE_RE.search(nodes[i].get("belief") or "")}
    for i, n in nodes.items():
        if (i not in shown and n.get("role") == "assistant" and _ATTEMPT_FAILURE_RE.search(n.get("belief") or "")
                and n["task_role"] in {"evidence", "conclusion", "progress", "other"}):
            failure_notes.add(i)

    # 2. Findings: consolidated conclusions and substantive evidence (assistant + distilled tool facts).
    assistant_turns = sorted({t for n in nodes.values() if n.get("role") == "assistant" and (t := _turn(n)) is not None})
    recent_window = min(_RECENT_FINDING_WINDOW_TURNS, len(assistant_turns) - 1) if len(assistant_turns) >= 2 else 0
    recent_assistant_turns = set(assistant_turns[-recent_window:]) if recent_window else set()
    closed_gaps = {c.get("gap_id") for c in state.get("gap_closures", []) if isinstance(c, dict)}
    substantive_findings = [
        i for i, n in nodes.items()
        if i not in shown and i not in open_gaps and i not in failure_notes
        and (not n.get("gap_quote") or i in closed_gaps)
        and is_eligible_finding_node(n, _display(n))
    ]
    all_finding_tokens = {
        i: _content_tokens(_display(nodes[i]), extra_stop=_INVENTORY_WORDS)
        for i in substantive_findings
    }
    findings = [
        i for i in substantive_findings
        if not (
            nodes[i].get("role") == "assistant"
            and nodes[i]["task_role"] == "evidence"
            and _turn(nodes[i]) in recent_assistant_turns
        )
    ]
    kept = _distinct(findings, nodes, cover_threshold=0.60, jaccard_threshold=0.50, extra_stop=_INVENTORY_WORDS)
    for i in sorted(kept, reverse=True):
        # An inventory ("the graph has findings on A, B and C") adds nothing once A, B, C are shown.
        own = all_finding_tokens[i]
        rest = set().union(*(all_finding_tokens[j] for j in kept if j != i))
        if len(kept) > 2 and own and len(own & rest) / len(own) >= 0.65:
            kept.remove(i)
    if organized is not None:
        # Retain organizer-curated durable findings up to org_as_of, plus any new incremental findings after it.
        kept = sorted(
            {i for i in substantive_findings if i <= org_as_of and i in org_keep_findings}
            | {i for i in kept if i > org_as_of}
        )
    for i in kept:
        # Deduplicate bulky tool-evidence prose already shown verbatim in preceding <belief_graph> blocks,
        # while always preserving compact assistant syntheses/conclusions and resurfacing omitted tool facts.
        if i in visible_elsewhere and nodes[i].get("role") == "tool":
            continue
        add(1, 6, i, [f"- [B{i}]{tag(nodes[i])} {_display(nodes[i])}"], {i})

    # 3. Open gaps: bounded to the active closable horizon and retired once later findings cover them.
    active_task_gaps = [
        i for i in task_gap_ids - failure_notes
        if i not in shown and not _is_generic_action(_display(nodes[i]))
    ]
    recent_global_gaps = sorted(
        (
            i for i in global_gap_ids - task_gap_ids - failure_notes - org_retired_gaps
            if i not in shown and not _is_generic_action(_display(nodes[i]))
        ),
        reverse=True,
    )[:_ACTIVE_GAP_HORIZON]
    kept_org_gaps = [
        i for i in sorted(global_gap_ids - task_gap_ids - failure_notes)
        if i <= org_as_of and i in org_keep_gaps and i not in shown and not _is_generic_action(_display(nodes[i]))
    ]
    candidate_gaps = _distinct(
        [*active_task_gaps, *kept_org_gaps, *recent_global_gaps],
        nodes,
        cover_threshold=0.60,
        jaccard_threshold=0.50,
        extra_stop=_GAP_BOILERPLATE_WORDS,
    )
    for i in candidate_gaps:
        if (
            organized is not None
            and i <= org_as_of
            and (i in org_retired_gaps or (org_keep_gaps and i not in org_keep_gaps))
        ):
            continue
        gap_sig = _content_tokens(_display(nodes[i]), extra_stop=_GAP_BOILERPLATE_WORDS)
        later_tokens = set().union(*(all_finding_tokens[fid] for fid in substantive_findings if fid > i), set())
        if gap_sig and len(gap_sig & later_tokens) / len(gap_sig) >= 0.60:
            continue
        add(2, 4, i, [f"- [B{i}]{tag(nodes[i])} {_display(nodes[i])}"], {i})

    # 5. Plans from the most recent turn that recorded any; older intentions retire.
    plan_ids = {*root.get("plan_ids", [])}
    for t in active_tasks.values():
        plan_ids.update(t.get("plan_ids", []))
    plan_ids = {i for i in plan_ids if i in nodes and i not in shown}
    if plan_ids:
        turns = {i: _turn(nodes[i]) for i in plan_ids}
        latest = max((v for v in turns.values() if v is not None), default=None)
        current = [i for i in plan_ids if turns[i] == latest] if latest is not None else [max(plan_ids)]
        concrete = [i for i in current if not _is_generic_action(_display(nodes[i]))]
        for i in _distinct(concrete or current, nodes):
            add(4, 3, i, [f"- [B{i}]{tag(nodes[i])} {_display(nodes[i])}"], {i})

    # 4. Blocked or failed attempts: cluster exact failed tool calls; omit redundant prose notes.
    if organized and organized.get("strategy_note"):
        add(3, 5, 0, [f"- Strategy note: {escape(str(organized['strategy_note']), quote=False)}"],
            set(), mark_shown=False)
    failed_clusters, _ = collect_failed_attempts(nodes, max_items=None, target_limit=1000, exclude_ids=shown)
    for item in failed_clusters:
        aid = item["id"]
        suffix = f" (+{item['extra_count']} similar)" if item["extra_count"] else ""
        add(3, 5, 10**9 + aid, [
            f"- [B{aid}]{suffix} {item['tool']}: \"{escape(item['target'], quote=False)}\" → {item['outcome']}"], {aid})

    if not failed_clusters:
        for i in _distinct(failure_notes, nodes):
            add(3, 5, i, [f"- [B{i}]{tag(nodes[i])} {_display(nodes[i])}"], {i})
    else:
        for i in _distinct([fid for fid in failure_notes if tag(nodes[fid])], nodes):
            add(3, 5, i, [f"- [B{i}]{tag(nodes[i])} {_display(nodes[i])}"], {i})
    conflict_scope = shown | {i for t in tasks.values() for i in t.get("associated_belief_ids", [])}
    conflict_ids = {r for t in tasks.values() for r in t.get("contradiction_ids", [])}

    def ref(v: int) -> str:
        return f"[B{v}]" if (v in shown or v in visible_elsewhere) else f"[B{v}] \"{_display(nodes[v])}\""

    for rid, e in sorted(edges.items()):
        a, b = e.get("from_id"), e.get("to_id")
        if e.get("type") != "contradicts" or a not in nodes or b not in nodes:
            continue
        if organized is not None and any(
            _PROCESS_META_RE.search(str(nodes[end].get("belief") or ""))
            or "[exit code" in str(nodes[end].get("belief") or "")
            or "Traceback (most recent call last)" in str(nodes[end].get("belief") or "")
            for end in (a, b)
        ):
            continue
        if rid not in conflict_ids and a not in conflict_scope and b not in conflict_scope:
            continue
        note = f": {escape(e['note'], quote=False)}" if e.get("note") else ""
        add(1, 6, max(a, b), [f"- Conflict: {ref(a)} contradicts {ref(b)}{note}"], {a, b}, {rid})

    # 6. Cached sources registry: deterministic Source ID / Python file handles preserved across graph compaction.
    for order_idx, entry in enumerate(collect_cached_sources(nodes, min_lines=0, max_items=30)):
        add(5, 3, order_idx, [_format_cached_source_line(entry)], {entry["first_nid"]}, mark_shown=False)

    if not items:
        return "", [], [], []
    selected = items
    if budget is not None:
        selected, size, used = [], len(_STATE_HEADER) + 1, set()
        for item in sorted(items, key=lambda x: (x[1], -x[2] if x[1] == 6 else x[2])):
            extra = sum(len(line) + 1 for line in item[3]) + (0 if item[0] in used else len(_SECTIONS[item[0]]) + 1)
            if size + extra > budget:
                continue
            size += extra
            used.add(item[0])
            selected.append(item)
        if not selected or all(not x[4] for x in selected):
            return "", [], [], []
    # A subtask header without any surviving subtask is noise.
    if not any(x[6] for x in selected):
        selected = [x for x in selected if x[3] != ["- Subtasks:"]]
    lines = [_STATE_HEADER]
    for section, title in enumerate(_SECTIONS):
        block = sorted((x for x in selected if x[0] == section), key=lambda x: (x[1], x[2]))
        if block:
            lines.append(title)
            lines.extend(line for x in block for line in x[3])
    ids = sorted(set().union(*(x[4] for x in selected)))
    edge_ids = sorted(set().union(*(x[5] for x in selected)))
    task_ids = [t for x in sorted(selected, key=lambda x: (x[1], x[2])) for t in x[6]]
    return "\n".join(lines), ids, edge_ids, task_ids


def classify_legacy_snapshot(snapshot: dict[str, Any], labels: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Offline, explicit-label replay. Never pretend old runs emitted annotations."""
    result = copy.deepcopy(snapshot)
    prior: list[dict[str, Any]] = []
    for node in sorted(result.get("nodes", []), key=lambda n: n["id"]):
        for key in ("task_role", "task_ids", "task_status", "task_annotation_source", "task_rejected_ids",
                    "task_refinements", "task_unproven_parent_ids"):
            node.pop(key, None)
        classify_node(node, labels.get(node["id"], {}), prior)
        if node["id"] in labels:
            node["task_annotation_source"] = "offline_explicit_label"
        prior.append(node)
    result["task_state"] = build_task_state(result)
    return result
