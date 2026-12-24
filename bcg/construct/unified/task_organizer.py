"""Two-stage prefix controller.
1. Lightweight Fold Judge (periodic 4-step beat -> decides `"hold"` vs `"fold"` up to `k`).
2. Direct-Context Task State Organizer (on an advancing fold or a refresh of already folded steps, emitting
   `<task_state>...</task_state>` directly in the task's natural language without Python re-organization).
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from typing import Any

from .graph_builder import (
    STANCE_RANK,
    belief_entities_as_of,
    belief_stance_as_of,
    belief_text_as_of,
    build_evidence_table,
    call_responses_json,
    call_responses_text,
    causal_independent_sources_count,
    causal_node_evidences,
    classify_node_evidence_form,
    compact_source_label,
    extract_belief_id_refs,
    extract_lossless_numeric_tokens,
    is_lossless_proposition_cover,
    is_meta_empty_non_belief,
    normalize_doc_url,
    sanitize_phantom_belief_and_source_refs,
)

FOLD_JUDGE_SYSTEM_PROMPT = """You are the Prefix Working-Memory Fold Judge for a multi-step research agent operating under a fixed context window.

## How the Agent's Context & Folding Mechanism Work
The main research agent executes iteratively (`Step 1, Step 2, ...`). Normally, every completed step stays verbatim in the conversation (preserving full tool outputs and the agent's native reasoning blocks, while hitting the append-only prefix cache).
When you choose to `"fold"` up to `Step k`, raw `Steps 1..k` are permanently removed from the conversation and replaced at the top of the context by two synthesized summary blocks, followed by verbatim raw `Steps k+1..latest`:
1. **`<belief_graph>` (What survives of facts & reasoning from `Steps 1..k`)**:
   - Retains ONLY the extracted single-sentence propositions (`[Bn]`, like the previews shown in the step catalog below), their logical/conflict links (`depends_on`, `supplements`, `contradicts`), and source URLs / `S#` IDs, grouped under the agent's sub-tasks.
   - Does NOT retain full primary-source paragraphs, complete data tables, enumerated sub-clauses/examples, or the agent's verbatim step-by-step reasoning text from `Steps 1..k` (previously fetched `S#` files stay on disk, but re-opening them costs extra `read_source` turns).
2. **`<task_state>` (What survives of execution progress from `Steps 1..k`)**:
   - Summarizes the agent's sub-tasks with three tracking lines per sub-task (`Ready inputs` citing `[Bn]`/`S#` IDs, `Needed inputs`, `Pending outputs`), ruled-out assumptions, Step `k` handoff focus, and a deterministic list of cached `S#` files and failed dead-end attempts.

## Reading the Step Catalog & Folding Ladder
For each foldable candidate `Step s`, the catalog shows:
- `frees ~X.XK cumulative net tok`: estimated net context space reclaimed if `Steps 1..s` are folded (raw token size minus compact graph/state size).
- `cache_reset_reencode ~Y.YK tok`: total uncached tokens that must be re-encoded on the next turn if you fold at `Step s` (the newly regenerated `<belief_graph>` + `<task_state>` prefix covering `Steps 1..s` PLUS all remaining unfolded raw steps below `Step s`, whose prefix cache is invalidated whenever the prefix updates).
- Step status tags:
  * `DEAD_END`: tool calls failed or yielded no usable beliefs.
  * `SEARCH_TRANSITION`: exploratory `web_search` / `find_in_source` step without newly fetched full documents.
  * `COLD`: older step whose cached documents are not being actively re-inspected in the latest steps.
  * `DATA_DENSE`: computation step or large primary-source step rich in detailed data/text.
  * `HOT(reused@Step ...)` / `unread_src:S#`: cached `S#` document created here is actively being read in the tail or was truncated on fetch (`preview_only`) and has not yet been inspected via `read_source`.
  * `ACTIVE_CONFLICT`: contains a belief currently in an unresolved contradiction with a recent tail step.

## Trade-offs & Deferral Asymmetry Between `"hold"` and `"fold"`
1. **Pros & Cons of `"hold"` (Deferrable & Lossless)**:
   - **Pros**: Zero abstraction loss (preserves full primary-source passages, exact figures/terminology/clauses/tables, and native reasoning blocks directly in view); maintains 100% append-only prefix-cache continuity (`0` cache-reset tokens) and `0` Task State Organizer cost.
   - **Deferral Asymmetry (Waiting Loses Zero Future Space)**: Holding is reversible — any settled searches, `COLD` steps, or `DEAD_END` steps left unfolded while window headroom is comfortable can still be folded **together in a single consolidated batch later** if and when window capacity actually tightens, achieving the exact same total space relief with **one** prefix-cache reset and **one** Organizer call instead of repeated piecemeal resets.
   - **Cons**: Unfolded steps occupy context window capacity; continuing to hold when remaining window headroom is already tight for upcoming retrieval or multi-turn report synthesis risks window exhaustion or a forced cut across active work.
2. **Pros & Cons of `"fold"` (Irreversible & Cache-Resetting)**:
   - **Pros**: Reclaims substantial window headroom when capacity is genuinely tightening, replacing bulky tool dumps and dead-ends with structured `[Bn]` propositions and an updated `<task_state>` sub-task I/O checklist so long-horizon research can continue without overflow.
   - **Cons**: Irreversibly drops verbatim raw text and native reasoning of `Steps 1..k` from direct view, invalidates the prefix cache (`cache_reset_reencode` tokens paid uncached), and invokes the Task State Organizer. Reclaiming extra free space when the window already has comfortable room yields **zero immediate benefit** while paying detail loss and repeated cache-reset costs upfront.

## Decision Principles
- **Default to `"hold"`** whenever:
  * Remaining window headroom comfortably accommodates the next several research steps — even if earlier steps are `COLD`, `DEAD_END`, or `SEARCH_TRANSITION`, let settled work accumulate in raw form rather than folding piecemeal while plenty of window space remains; OR
  * Remaining sub-tasks already have most external inputs ready (approaching final report writing) and remaining window headroom fits the report — preserving verbatim evidence and native reasoning directly into synthesis maximizes recall and analytical depth.
- **Choose `"fold"`** ONLY when:
  * Remaining window headroom is genuinely tightening relative to the further retrieval, verification, and report synthesis still required (so reclaiming space now is needed to prevent window exhaustion or a worse mid-subtask cut later), AND folding up to `k` reclaims substantial net space relative to its `cache_reset_reencode` cost and detail loss.
- **Choosing `fold_upto_step` (`k`) when folding**:
  * Pick `k` (`current_fold < k <= max_foldable_step`) at a clean settled sub-task or phase boundary (`COLD`, `SEARCH_TRANSITION`, `DEAD_END`) that consolidates a substantial batch of settled work in one fold while avoiding cuts across active document inspection (`HOT`, `unread_src`) or `ACTIVE_CONFLICT` unless window pressure leaves no earlier viable cut.

## Output Schema (Strict JSON Only)
{"decision": "hold|fold", "fold_upto_step": null, "reason": "<=140 chars concise trade-off rationale"}"""


TSG_ORGANIZER_DIRECT_SYSTEM_PROMPT = """You are the Task State Organizer for a multi-step research agent.
Steps `1..k` of the agent's raw trajectory are being folded into `<belief_graph>`. Your job is to output the paired `<task_state>...</task_state>` block covering `Steps 1..k` so the agent retains its OWN sub-task decomposition, input/output progress, ruled-out assumptions, and Step `k` handoff focus without seeing raw turns `1..k`.

## Core Principles
1. **Stay Faithful to the Agent's Own Sub-tasks**:
   - Reconstruct and evolve sub-tasks strictly from `PREVIOUS FOLDED TASK STATE` (if any) and `NEWLY FOLDED AGENT REASONING & PLAN TRACE` (grounded in `ORIGINAL RESEARCH QUESTION`).
   - Keep sub-task numbering and titles stable across folds unless the agent's reasoning explicitly split or added a substantive sub-task. Never create one-off tool-action sub-tasks ("search X", "read S3").
2. **Three-Line Input/Output Ledger per Sub-task**:
   - **Ready inputs (`已就绪输入` / `Ready inputs`)**: Organize as a compact **micro-labeled directory index** grouping existing `[Bn]` IDs by distinct item, entity, source/case/study, or sub-topic using a **2–6 word semantic micro-label** followed by `[Bn]` IDs and short `S#`/evidence status, separated by `; ` (e.g., `<2-6 word item/sub-topic label>: [B13], [B20]–[B22] (S1 inspected); <2-6 word item/sub-topic label>: [B50]–[B52] (S3 inspected); <2-6 word unverified lead>: [B64] (search_snippet only); [B76] contradicts [B88]`). List every distinct item or sub-topic already supported in `<belief_graph>` for this sub-task as its own micro-labeled entry rather than dumping a flat unlabeled list of `[Bn]` IDs, so the agent can inventory all gathered evidence items without omission. **Keep micro-labels strictly to 2–6 words — NEVER copy or paraphrase full belief sentences** (the full belief propositions appear verbatim in `<belief_graph>` right above `<task_state>`).
   - **Needed inputs (`还需要的输入` / `Needed inputs`)**: Reconcile what the agent planned to gather against `[Bn]` already obtained in `Steps 1..k`. Strike off external facts already backed by inspected `primary_doc` or `computed` beliefs; list ONLY genuinely missing, still-obtainable external facts yet to be fetched, recently fetched `preview_only` `S#` documents still needing `read_source` (do NOT force reading an old `preview_only` `S#` fetched many steps ago and bypassed by the agent when later inspected sources already cover that sub-task), or genuinely unexamined `contradicts` discrepancies lacking primary context.
     * **Crucial Conflict Closure Rule**: Whenever a discrepancy is listed under `Reconciled Discrepancies`, OR one side is merely an unfetched `search_snippet` superseded by an inspected `primary_doc`, OR both sides come from already-inspected primary sources whose scope/context/terminology/doctrinal distinction is already established in `[Bn]` or `NEWLY FOLDED AGENT REASONING & PLAN TRACE`, **do NOT list it in `Needed inputs`** — move explaining/contrasting that distinction into `Pending outputs`!
     * **Crucial Unreachable External Evidence Closure Rule**: Cross-check `FAILED, BLOCKED & ZERO-YIELD RETRIEVAL ATTEMPTS` and `NEWLY FOLDED AGENT REASONING & PLAN TRACE`. Close out external retrieval ONLY for a specific target URL or query subject that has ALREADY encountered repeated objective access failures (`http_403`, `http_404`, `fetch_unavailable`, `blocked_source`, `empty_result`) or zero-yield dead-ends across multiple attempts — do NOT close out unattempted targets merely because other external links failed. When a specific target truly remains inaccessible after repeated attempts, remove it from `Needed inputs`, record the objective access boundary in Section 2 (`Ruled-Out Assumptions & Constraints`), and note in `Pending outputs` to synthesize transparently from the readable sources and verified evidence already obtained (closing out further fetching of a blocked external link stops redundant re-fetching only — never omit scope-eligible items already supported by other readable sources).
     * **Never treat user-specified hypothetical policy/design parameters, causal synthesis, or cross-entity comparisons as missing external documents** — once obtainable external inputs for a sub-task are ready (or closed out under the rules above), state explicitly that external inputs are complete (`无（外部输入已齐）` / `None (external inputs ready)`).
   - **Pending outputs (`还没完成的输出` / `Pending outputs`)**: List intermediate calculations not yet run in `Steps 1..k` AND the concrete analytical deliverables (`premise/incentive -> mechanism -> downstream consequence` causal chains, scope/terminology/context reconciliations across sources, comparative dimensions/tables, and analytical deliverables required by the question) that must be written in the final report. Do NOT strike off final-report synthesis/table outputs before the report is written, and NEVER add defensive self-censoring caveats ("avoid claiming causality", "unproven").
3. **Direct Context Format + Post-Block Surgical Belief-Pruning Tag**:
   - First, output `<task_state>...</task_state>` in the **EXACT SAME natural language as `ORIGINAL RESEARCH QUESTION`**, containing ONLY these 3 sections:
     * Section 1: Sub-task Progress & I/O Ledger (`1. **<Sub-task Title>**` followed by the 3 bullets: Ready inputs / Needed inputs / Pending outputs).
     * Section 2: Ruled-Out Assumptions & Constraints (hypotheses/definitions ruled out in `Steps 1..k`, objective access boundaries for externally paywalled/unreachable sources, plus hard user scope/exclusion/layout rules — do NOT list cached document file paths/URLs or raw failed URL dumps, because runtime code appends Section 4 deterministically).
     * Section 3: `Step k` Handoff Focus (1–2 sentences on what `Step k` hands off to raw `Step k+1`).
   - Immediately AFTER `</task_state>`, output ONE machine-parsed `<pruned_beliefs>...</pruned_beliefs>` tag (or `<pruned_beliefs>none</pruned_beliefs>` if nothing qualifies; runtime code strips this tag from `<task_state>` and runs a deterministic lossless verifier on every entry before omitting useless nodes from `<belief_graph>`):
     * **Goal = Simultaneously Keep 100% of Useful Beliefs AND Remove 100% of Genuinely Useless Beliefs**:
       - Keep every `[Bn]` that contributes any unique fact, number, date, vote tally, named study/scholar/case finding, statutory/textual clause, quote/metaphor, technical acronym, mechanism, conflict endpoint, or analytical conclusion (even if uncited in `Ready inputs`), as well as independent corroborations from different primary sources (`S#`).
       - Actively sweep through `ACTIVE BELIEFS` (grouped by source below) and list **ALL** genuinely useless beliefs using ONLY these 3 typed line formats (group multiple IDs concisely where applicable):
         1. `stub: [B12, B29, B96–B99]` — sweep ALL zero-finding bibliography/reference-list lines, study-aim/topic-only blurbs (`"Author (Year) examined X and Y"` with no result), insufficient-excerpt notes (`"excerpt does not provide enough detail..."`), and obsolete meta-planning/tentative-expectation notes (`"agent is uncertain / tentatively expects / plans to check"`).
         2. `excluded: [B57, B67–B70] (<concise scope-violation reason>)` — sweep ALL beliefs about an explicitly ineligible population/age/outcome/period outside `ORIGINAL RESEARCH QUESTION`'s scope (e.g., adult outcomes when child/adolescent outcomes are required), wrong namesake entities from unrelated domains, or off-topic background trivia unrelated to all sub-tasks.
         3. `superseded: [B17, B18] -> [B2]` (one kept target `[Bm]` per line) — sweep ALL earlier `search_snippet` previews, tentative `"possible"` hypotheses, and same-`S#` repeated extraction clones whose factual content and figures are already covered by fuller kept belief `[Bm]` (`Bm != Bn`, `[Bm]` not pruned; never merge across two different `S#` primary documents, and keep both beliefs whenever `[Bn]` carries any distinct number, acronym, quote, or named entity absent from `[Bm]`)."""

_TASK_STATE_BLOCK_RE = re.compile(r"<task_state>\s*([\s\S]*?)\s*</task_state>", re.I)
_PRUNED_BELIEFS_BLOCK_RE = re.compile(r"<pruned_beliefs>\s*([\s\S]*?)\s*(?:</pruned_beliefs>|\Z)", re.I)
_FENCE_STRIP_RE = re.compile(r"^```(?:markdown|md|text|xml)?\s*|\s*```$", re.I)
# Support bolded (`1. **Title**`, `### 2. **乙**`), bold-wrapped (`**2. 乙**`), and unbolded heading (`### 2. 乙`, `2、乙`) sub-tasks (`P1-R3-05`, `R5-P0-18`)!
_SUBTASK_ITEM_RE = re.compile(
    r"(?m)^[ \t]{0,3}(?:(?:#{2,4}[ \t]+)?\d+[.)、]\s*\*\*([^*\n]{1,180})\*\*|\*\*\d+[.)、]\s*([^*\n]{1,180})\*\*|#{2,4}[ \t]+\d+[.)、]\s*([^\n*]{1,180}))"
    r"([\s\S]*?)(?=^[ \t]{0,3}(?:(?:#{2,4}[ \t]+)?\d+[.)、]\s*\*\*|\*\*\d+[.)、]\s*[^*\n]{1,180}\*\*|#{1,4}\s+)|\Z)"
)
# Applied only to items already matched by _SUBTASK_ITEM_RE.
_NUMBER_ONE_RE = re.compile(r"[ \t#*]*1[.)、]")
_SECTION1_TITLE_RE = re.compile(
    r"(?:section\s*1\b|sub[ -]?task\s+progress\b|(?:i\s*/\s*o|input\s*/\s*output)\s+ledger\b|"
    r"子任务进[度展]|输入\s*[/／]?\s*输出台账)(?=$|\s*(?:[:：(&（]|and\b|与|及))",
    re.I,
)
# Match ONLY genuine Section 2 / Section 3 headings (with `#` OR standalone bold `**Section 2...**`) — NEVER `### 2. Subtask B` (`P1-R04`, `P1-R3-05`)!
_SECTION2_BOUNDARY_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,4}[ \t]*|\*{2})(?:section\s*[23]\b|二[、.．\s]*(?:已排除|排除|假设|约束|范围)|三[、.．\s]*(?:step|第|交接)|"
    r"(?:\d+[.)、\s]+)?\*{0,2}(?:ruled[\-\s]?out|excluded\s+assumptions|assumptions\s*(?:&|and)\s*constraints|"
    r"已排除|排除的假设|假设与约束|范围与约束|step\s+\d+\s+handoff|handoff\s+focus|交接重点))"
)
_IO_LEDGER_MARKER_RE = re.compile(
    r"(?:ready\s+inputs?|needed\s+inputs?|pending\s+outputs?|已就绪输入|还需要的输入|还没完成的输出)",
    re.I,
)
_IO_LEDGER_BULLET_PARSE_RE = re.compile(
    r"^([ \t]*)[-*•][ \t]*\*{0,2}(ready\s+inputs?|needed\s+inputs?|pending\s+outputs?|已就绪输入|还需要的输入|还没完成的输出)"
    r"[ \t]*[:：]?\*{0,2}[ \t]*[:：]?[ \t]*(.*)$",
    re.I,
)
_NEEDED_MARKER_ONLY_RE = re.compile(r"^(?:needed\s+inputs?|还需要的输入)$", re.I)


def _strip_md_empty_wrappers(val_s: str) -> str:
    return re.sub(r"^[\*_`~\s:：]+|[\*_`~\s]+$", "", str(val_s or "")).strip()


def _has_nonempty_io_ledger_value(body: str) -> bool:
    """Return True iff `body` has at least one IO ledger line with genuine content after stripping Markdown `**` wrappers (`R5-P0-18`)."""
    for ln in (body or "").splitlines():
        m = _IO_LEDGER_BULLET_PARSE_RE.match(ln)
        if not m:
            continue
        if ":" not in ln and "：" not in ln:
            continue
        if _strip_md_empty_wrappers(m.group(3)):
            return True
    return False


def _extract_needed_inputs_entries(section_txt: str) -> list[tuple[str, str, list[str]]]:
    """Deterministic line-by-line `Needed inputs` scanner preserving indented continuation bullets even across blank lines (`R5-P0-18`)."""
    entries: list[tuple[str, str, list[str]]] = []
    lines = (section_txt or "").splitlines()
    n = len(lines)
    i = 0
    while i < n:
        ln = lines[i]
        m = _IO_LEDGER_BULLET_PARSE_RE.match(ln)
        if not m or (":" not in ln and "：" not in ln) or not _NEEDED_MARKER_ONLY_RE.fullmatch(" ".join(m.group(2).split())):
            i += 1
            continue
        base_indent = len(m.group(1).expandtabs(4))
        head_val = _strip_md_empty_wrappers(m.group(3))
        cont_lines: list[str] = []
        j = i + 1
        while j < n:
            nxt = lines[j]
            if not nxt.strip():
                j += 1
                continue
            if _IO_LEDGER_BULLET_PARSE_RE.match(nxt):
                break
            nxt_indent = len(nxt.expandtabs(4)) - len(nxt.lstrip(" \t"))
            # Check relative indentation FIRST so indented numbered sub-items (`  1. Still need...`) and hanging
            # prose lines (`  Still require...`) stay attached to `Needed inputs` (`R6-P0-16`)!
            if nxt_indent > base_indent and not nxt.lstrip().startswith("#"):
                cont_lines.append(nxt)
                j += 1
                continue
            if re.match(r"^[ \t]{0,3}(?:#{1,4}\s+|\*{0,2}\d+[.)、])", nxt):
                break
            break
        full_val = "\n".join([head_val, *(c.strip() for c in cont_lines if c.strip())]).strip()
        entries.append((head_val, full_val, cont_lines))
        i = j
    return entries
_READY_NONE_PREFIX_RE = re.compile(
    r"^(?:无(?=[（(\s。；;，,]|$)|暂无(?=[（(\s。；;，,]|$)|none\b(?!\s+of\b)|no\s+(?:remaining|further|additional)\b|nothing\b|n/?a\b)",
    re.I,
)
_NONE_EXCEPTION_GUARD_RE = re.compile(
    r"(?:但|除外|除了|(?:仍|尚|还)(?:需|缺|待|未)|(?<!此前)(?<!已)(?:待查|待补|待核)|"
    r"\bexcept\b|\bbut\b|\bhowever\b|\bstill\s+need|\b(?:still\s+)?require(?:s|d)?\b|\bneed\s+(?:to|the|more|further)\b|"
    r"\b(?:still\s+|yet\s+)?missing\b(?!\s+inputs?\s+(?:obtained|resolved))|\byet\s+to\b|\bunless\b)",
    re.I,
)


def _section1_subtasks(section: str) -> Iterator[tuple[str, str]]:
    """Share the same numbered sub-tasks between clustering and the write lock."""
    items = list(_SUBTASK_ITEM_RE.finditer(section))
    for i, sm in enumerate(items):
        title = " ".join((sm[1] or sm[2] or sm[3] or "").split()).strip(" :：-*")
        body = sm[4]
        if not title or _IO_LEDGER_MARKER_RE.fullmatch(title):
            continue
        if i == 0 and len(items) > 1 and _NUMBER_ONE_RE.match(sm[0]):
            # A section heading and its first task can both be numbered 1.
            # An empty ledger bullet still belongs to a real, incomplete task.
            if not body.strip() and sm.end() == items[1].start() and _NUMBER_ONE_RE.match(items[1][0]):
                continue
            if _SECTION1_TITLE_RE.match(title) and not any(
                _IO_LEDGER_BULLET_PARSE_RE.match(line) for line in body.splitlines()
            ):
                continue
        yield title, body


def are_all_subtask_external_inputs_ready(task_state_md: str) -> bool:
    """True when `<task_state>` is structurally complete, Section 1 defines >=1 sub-tasks, EVERY Section 1 sub-task
    explicitly contains an IO ledger + `Needed inputs` / `还需要的输入` bullet, AND every such bullet (including any
    indented continuation sub-lines — `P1-10`) is marked complete (`无` / `None`) without caveats (`P1-R3-05`, `P1-10`).
    """
    txt = (task_state_md or "").strip()
    if not txt:
        return False
    if "<task_state>" in txt.lower() and "</task_state>" not in txt.lower():
        return False
    sec2_m = _SECTION2_BOUNDARY_RE.search(txt)
    sec1_txt = txt[: sec2_m.start()] if sec2_m else txt
    subtask_bodies: list[str] = []
    for _, st_body in _section1_subtasks(sec1_txt):
        # Every numbered sub-task in Section 1 MUST carry an explicit non-empty IO ledger; never skip an incomplete or 1-char-titled sub-task (`P1-10`, `R4-P0-13`, `R5-P0-18`)!
        if not _has_nonempty_io_ledger_value(st_body):
            return False
        subtask_bodies.append(st_body)
    all_sec1_blocks = _extract_needed_inputs_entries(sec1_txt)
    if not subtask_bodies or not all_sec1_blocks or len(all_sec1_blocks) < len(subtask_bodies):
        return False
    for head_val, full_val, cont_lines in all_sec1_blocks:
        if not head_val or not _READY_NONE_PREFIX_RE.match(head_val) or _NONE_EXCEPTION_GUARD_RE.search(full_val):
            return False
        # Any non-empty indented continuation line under `Needed inputs: None` (bullet, numbered item, or hanging prose — `R5-P0-18`, `R6-P0-16`) vetoes lock!
        if cont_lines and any(cl.strip() for cl in cont_lines):
            return False
    for body in subtask_bodies:
        ni_entries = [hv for hv, _fv, _cl in _extract_needed_inputs_entries(body) if hv]
        if not ni_entries:
            return False
    return True


def _extract_belief_ids_from_text(text: str, allowed_belief_ids: set[int]) -> list[int]:
    return extract_belief_id_refs(text, allowed_belief_ids)


def _resurrect_dependents_bfs(
    valid_nodes: dict[int, dict[str, Any]],
    relations: list[dict[str, Any]] | None,
    hidden_ids: set[int],
    *,
    max_step: int | None = None,
) -> None:
    """O(|V| + |E|) queue-based `depends_on` closure: any hidden node directly or transitively depended upon by a kept node is resurrected (`P2-R04`)."""
    if not relations or not hidden_ids or not valid_nodes:
        return
    dep_adj: dict[int, list[int]] = defaultdict(list)
    for r in relations:
        if not isinstance(r, dict) or r.get("type") != "depends_on":
            continue
        if max_step is not None and isinstance(r.get("created_step"), int) and int(r["created_step"]) > max_step:
            continue
        u, v = r.get("from_id"), r.get("to_id")
        if u in valid_nodes and v in valid_nodes:
            dep_adj[int(u)].append(int(v))
    if not dep_adj:
        return
    q: deque[int] = deque(nid for nid in valid_nodes if nid not in hidden_ids and nid in dep_adj)
    while q:
        u = q.popleft()
        for v in dep_adj.get(u, ()):
            if v in hidden_ids:
                hidden_ids.discard(v)
                if v in dep_adj:
                    q.append(v)
def _get_step_summary(step_summaries: dict[Any, Any] | None, step: int) -> dict[str, Any]:
    if not isinstance(step_summaries, dict):
        return {}
    val = step_summaries.get(step) or step_summaries.get(str(step))
    return val if isinstance(val, dict) else {}


def _inspect_count_upto(reg: dict[str, Any] | None, max_step: int | None = None) -> int:
    if not isinstance(reg, dict):
        return 0
    steps_list = reg.get("inspect_steps")
    if isinstance(steps_list, list):
        if max_step is None:
            return len(steps_list)
        return sum(1 for st in steps_list if isinstance(st, int) and st <= max_step)
    return int(reg.get("inspect_calls") or 0)


def _node_source_tag(
    node: dict[str, Any],
    source_registry: dict[str, dict[str, Any]],
    *,
    max_step: int | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
) -> str:
    evs = causal_node_evidences(node, max_step=max_step, evidence_table=evidence_table)
    sids_in_node = list(
        dict.fromkeys(
            str(ev.get("source_id"))
            for ev in evs
            if isinstance(ev, dict) and ev.get("source_id")
            and (max_step is None or int((source_registry.get(str(ev.get("source_id"))) or {}).get("created_step") or 0) <= max_step)
        )
    )
    if sids_in_node:
        parts: list[str] = []
        for sid in sids_in_node:
            reg = source_registry.get(sid) or {}
            unread = bool(reg.get("preview_truncated") and _inspect_count_upto(reg, max_step) == 0)
            parts.append(f"{sid}[unread]" if unread else sid)
        return ",".join(parts)
    slbl = compact_source_label(evs)
    if slbl and slbl != "assistant_reasoning":
        return slbl
    return ""


def _compute_conflict_taints(
    nodes: dict[int, dict[str, Any]],
    relations: list[dict[str, Any]],
    resolved_conflict_ids: set[int] | None = None,
    *,
    max_step: int | None = None,
) -> tuple[list[dict[str, Any]], dict[int, list[int]], list[dict[str, Any]]]:
    resolved = resolved_conflict_ids or set()
    conflicts: list[dict[str, Any]] = []
    reconciled: list[dict[str, Any]] = []
    dep_children: dict[int, list[int]] = defaultdict(list)
    for r in relations:
        u, v, rt = r.get("from_id"), r.get("to_id"), r.get("type")
        if u not in nodes or v not in nodes:
            continue
        if max_step is not None and isinstance(r.get("created_step"), int) and int(r["created_step"]) > max_step:
            continue
        if nodes[u].get("extraction_method") == "rule_tool_call" or nodes[v].get("extraction_method") == "rule_tool_call":
            continue
        if rt == "depends_on":
            dep_children[int(v)].append(int(u))
        elif rt == "contradicts":
            is_res = bool(r.get("resolved") or r.get("id") in resolved)
            if is_res and max_step is not None and isinstance(r.get("resolved_step"), int) and int(r["resolved_step"]) > max_step:
                is_res = False
            if is_res:
                reconciled.append(r)
            else:
                conflicts.append(r)

    tainted_by: dict[int, list[int]] = defaultdict(list)
    for c in conflicts:
        rid = int(c["id"])
        seeds = [int(c["from_id"]), int(c["to_id"])]
        visited = set(seeds)
        queue = list(seeds)
        while queue:
            cur = queue.pop(0)
            tainted_by[cur].append(rid)
            for child in dep_children.get(cur, ()):
                if child not in visited:
                    visited.add(child)
                    queue.append(child)
    return conflicts, tainted_by, reconciled


def _get_org_cfg(builder: Any) -> dict[str, Any]:
    options = getattr(builder, "options", None)
    if options is None:
        return {}
    direct = getattr(options, "task_state_organizer", None)
    if isinstance(direct, dict):
        return direct
    ts_cfg = getattr(options, "task_state", None)
    if isinstance(ts_cfg, dict) and isinstance(ts_cfg.get("organizer"), dict):
        return ts_cfg["organizer"]
    return {}


def _compute_fold_bounds(builder: Any, prev_org: dict[str, Any] | None, limit_tokens: int) -> tuple[int, int, int, int, Any]:
    cs = builder._client_context_state or {}
    if "folded_upto_step" in cs:
        prev_fold = max(0, int(cs.get("folded_upto_step") or 0))
    else:
        prev_fold = max(
            int((prev_org or {}).get("fold_upto_step") or 0),
            int(((prev_org or {}).get("memory_action") or {}).get("fold_upto_step") or 0),
        )
    cur_tok = int(cs.get("current_tokens") or 0)
    eff_limit = int(cs.get("input_limit_tokens") or limit_tokens or 57344)
    latest_client_step = max(
        int(cs.get("upcoming_completed_steps") or 0),
        int(cs.get("total_completed_steps") or 0),
        int(builder._step_counter),
    )
    hs_val = cs.get("headroom_steps")
    raw_tail_floor = 1 if (isinstance(hs_val, (int, float)) and hs_val <= 2.0) else 2
    max_foldable = max(prev_fold, min(int(builder._step_counter), max(0, latest_client_step - raw_tail_floor)))
    return prev_fold, max_foldable, cur_tok, eff_limit, hs_val


def _resolve_causal_prev_org(
    builder: Any,
    prev_org: dict[str, Any] | None,
    prev_fold: int,
) -> dict[str, Any] | None:
    """Resolve the highest committed/historical Organizer version `<= prev_fold` from `task_state_organized_history`
    so an unadopted server proposal `S_k'` (`k' > prev_fold`) NEVER wipes or mislabels `S_k` (`P0-R3-02`)!
    """
    if prev_fold <= 0:
        return None
    cs = getattr(builder, "_client_context_state", None) or {}
    cap_fold = prev_fold
    if "committed_org_fold" in cs:
        c_org_f = int(cs.get("committed_org_fold") or 0)
        if c_org_f <= 0:
            return None
        cap_fold = min(prev_fold, c_org_f)
    hist_attr = getattr(builder.graph, "task_state_organized_history", None)
    hist_map = hist_attr if isinstance(hist_attr, dict) else {}
    cands: list[tuple[int, dict[str, Any]]] = []
    if isinstance(prev_org, dict):
        pk = int(prev_org.get("fold_upto_step") or 0)
        if 0 < pk <= cap_fold and str(prev_org.get("task_state_markdown") or "").strip():
            cands.append((pk, prev_org))
    for _hk, hv in hist_map.items():
        if isinstance(hv, dict):
            hk = int(hv.get("fold_upto_step") or 0)
            if 0 < hk <= cap_fold and str(hv.get("task_state_markdown") or "").strip():
                cands.append((hk, hv))
    if not cands:
        return None
    cands.sort(key=lambda item: item[0], reverse=True)
    return cands[0][1]


def _catchup_bounds(
    builder: Any, prev_org: dict[str, Any] | None, prev_fold: int, org_cfg: dict[str, Any],
) -> tuple[int, int, bool]:
    """Only client-committed coverage pays down the debt of the acknowledged prefix."""
    cs = builder._client_context_state or {}
    if "committed_org_fold" in cs:
        committed = max(0, min(prev_fold, int(cs.get("committed_org_fold") or 0)))
    else:
        causal = _resolve_causal_prev_org(builder, prev_org, prev_fold)
        committed = int((causal or {}).get("fold_upto_step") or 0)
    target = min(prev_fold, int(builder._step_counter))
    requested = int(getattr(builder, "_catchup_target_fold", 0) or 0)
    if getattr(builder, "_catchup_only", False) and 0 < requested <= target:
        target = requested
    debt_steps = max(1, int(org_cfg.get("catchup_debt_steps", 6)))
    return committed, target, target > committed and target - committed >= debt_steps


def should_wake_organizer(builder: Any) -> tuple[bool, str]:
    org_cfg = _get_org_cfg(builder)
    if not org_cfg.get("enabled", False) or not bool(org_cfg.get("memory_control", True)):
        return False, "disabled"

    step = int(builder._step_counter)
    if step < 2 and int(org_cfg.get("catchup_debt_steps", 6)) > step:
        return False, "too_early"

    has_substantive = any(
        n.get("extraction_method") != "rule_tool_call"
        for n in builder.graph.beliefs.values()
    )
    if not has_substantive:
        return False, "no_substantive_beliefs"

    limit_tokens = int(org_cfg.get("context_limit_tokens") or 57344)
    prev_org = builder.graph.task_state_organized if isinstance(builder.graph.task_state_organized, dict) else None
    prev_fold, max_foldable, cur_tok, eff_limit, headroom = _compute_fold_bounds(builder, prev_org, limit_tokens)
    _, _, due = _catchup_bounds(builder, prev_org, prev_fold, org_cfg)

    def defer(reason: str) -> tuple[bool, str]:
        return (True, "safety_valve_debt_catchup") if due else (False, reason)

    # Stage two can run independently. Its timestamp must not start a Judge cooldown.
    last_judged = int(getattr(builder, "_last_judged_step", getattr(builder, "_last_organized_step", 0)) or 0)
    agent_max_out = int(org_cfg.get("agent_max_output_tokens") or 8192)
    if eff_limit > 0:
        agent_max_out = min(agent_max_out, max(512, eff_limit // 4))
    rem_tok = (eff_limit - cur_tok) if (eff_limit > 0 and cur_tok > 0) else None

    if getattr(builder, "_catchup_only", False):
        return defer("below_catchup_debt")
    if max_foldable <= prev_fold:
        return defer("no_foldable_steps")

    is_urgent = bool(builder._force_organize) or (
        eff_limit > 0
        and step > last_judged
        and (
            (isinstance(headroom, (int, float)) and headroom <= 1.8)
            or (rem_tok is not None and rem_tok <= agent_max_out)
        )
    )
    if is_urgent:
        return True, "pressure_wakeup"

    wakeup_mode = str(org_cfg.get("wakeup_mode") or "budget_zone").strip().lower()
    if wakeup_mode == "periodic":
        min_turns = max(3, int(org_cfg.get("min_turns", 4)))
        interval = max(3, int(org_cfg.get("interval_turns", 4)))
        if step < min_turns:
            return defer("before_min_turns")
        if last_judged <= 0:
            return True, "initial_periodic"
        if step - last_judged >= interval:
            return True, "periodic_interval"
        return defer("cooldown")

    # Physical remaining-budget proactive selection zone:
    # Silent while remaining capacity > 2x single-turn output budget AND headroom > 5 steps;
    # once entering the 2x-output / 5-step selection buffer, inspect every `recheck_steps` (default 2)
    # so the Judge can pick a clean search/read phase transition before hitting the 1x-output emergency line.
    recheck_steps = max(1, int(org_cfg.get("proactive_recheck_turns", 2)))
    in_proactive_zone = eff_limit > 0 and (
        (isinstance(headroom, (int, float)) and headroom <= 5.0)
        or (rem_tok is not None and rem_tok <= 2 * agent_max_out)
    )
    if not in_proactive_zone:
        return defer("below_proactive_zone")
    if last_judged <= 0:
        return True, "initial_proactive"
    if step - last_judged >= recheck_steps:
        return True, "proactive_recheck"
    return defer("proactive_cooldown")


def build_fold_judge_user_prompt(
    builder: Any,
    prev_org: dict[str, Any] | None,
    *,
    limit_tokens: int,
) -> tuple[str, dict[str, Any]]:
    prev_fold, max_foldable, cur_tok, eff_limit, hs_val = _compute_fold_bounds(builder, prev_org, limit_tokens)
    cs = builder._client_context_state or {}
    latest_client_step = max(
        int(cs.get("upcoming_completed_steps") or 0),
        int(cs.get("total_completed_steps") or 0),
        int(builder._step_counter),
    )
    step_tok_map: dict[int, int] = {
        int(k): int(v)
        for k, v in ((cs.get("step_tokens_by_step") or {}).items())
        if str(k).isdigit()
    }

    action_nodes = [n for n in builder.graph.active() if n.get("extraction_method") == "rule_tool_call"]
    tool_counts = dict(Counter(str(n.get("tool_name") or "tool") for n in action_nodes))

    all_sids = sorted(
        builder.source_registry.keys(),
        key=lambda s: int(s[1:]) if s[1:].isdigit() else 999,
    )
    unread_sids = [
        sid
        for sid in all_sids
        if builder.source_registry[sid].get("preview_truncated")
        and int(builder.source_registry[sid].get("inspect_calls") or 0) == 0
    ]
    inspected_cnt = len(all_sids) - len(unread_sids)
    unread_part = f", {len(unread_sids)} preview_only unread: {', '.join(unread_sids)}" if unread_sids else ", 0 unread"

    rem_tok = max(0, eff_limit - cur_tok) if eff_limit > 0 else 0
    pct = round(cur_tok / eff_limit * 100) if eff_limit > 0 and cur_tok > 0 else 0
    hs_str = f", headroom ~{hs_val} steps" if hs_val is not None else ""

    causal_prev_org = _resolve_causal_prev_org(builder, prev_org, prev_fold)
    causal_prev_k = int((causal_prev_org or {}).get("fold_upto_step") or 0)
    prev_ts_md = str((causal_prev_org or {}).get("task_state_markdown") or "").strip() if causal_prev_k > 0 else ""

    # Map created source -> later steps that inspected it, and active cross-boundary conflicts
    sid_reused_by: dict[str, list[int]] = defaultdict(list)
    for s_raw, s_sum in sorted(
        (builder.step_summaries or {}).items(),
        key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0,
    ):
        if not str(s_raw).isdigit() or not isinstance(s_sum, dict):
            continue
        for r_sid in s_sum.get("reused_sources") or ():
            sid_reused_by[str(r_sid)].append(int(s_raw))

    substantive_nodes = {
        nid: n
        for nid, n in builder.graph.beliefs.items()
        if n.get("extraction_method") != "rule_tool_call"
    }
    tail_conflict_steps: set[int] = set()
    for r in builder.graph.relations:
        if r.get("type") != "contradicts" or r.get("resolved"):
            continue
        u, v = r.get("from_id"), r.get("to_id")
        if u not in substantive_nodes or v not in substantive_nodes:
            continue
        su = int(substantive_nodes[u].get("created_step") or 0)
        sv = int(substantive_nodes[v].get("created_step") or 0)
        if max(su, sv) > max_foldable:
            tail_conflict_steps.update({su, sv})

    total_unfolded_client_raw = sum(
        step_tok_map.get(s, 2200)
        for s in range(prev_fold + 1, max(int(builder._step_counter), latest_client_step) + 1)
    )
    prior_folded_beliefs = sum(
        1 for n in substantive_nodes.values() if 0 < int(n.get("created_step") or 0) <= prev_fold
    )
    prior_folded_srcs = sum(
        1 for reg in builder.source_registry.values() if int(reg.get("created_step") or 0) <= prev_fold
    )
    ev_table = build_evidence_table(builder.graph)
    cum_raw_above = 0
    cum_free = 0
    cum_new_beliefs = 0
    cum_new_srcs = 0
    ladder_lines: list[str] = []

    for s in range(prev_fold + 1, int(builder._step_counter) + 1):
        raw_s_tok = step_tok_map.get(s, 2200)
        cum_raw_above += raw_s_tok
        s_sum = _get_step_summary(builder.step_summaries, s)
        b_ids = [int(b) for b in (s_sum.get("belief_ids") or ()) if int(b) in substantive_nodes]
        created_sids: list[str] = s_sum.get("created_sources") or []
        cum_new_beliefs += len(b_ids)
        cum_new_srcs += len(created_sids)
        # Preserve signed net release (`P2-R03`): a short raw step emitting many beliefs can have negative net relief!
        net_s = raw_s_tok - (80 * len(b_ids) + 45)
        cum_free += net_s
        raw_tail_after_s = max(0, total_unfolded_client_raw - cum_raw_above)
        est_new_prefix_tok = (
            1050
            + 75 * (prior_folded_beliefs + cum_new_beliefs)
            + 35 * (prior_folded_srcs + cum_new_srcs)
        )
        cache_reset_reencode = est_new_prefix_tok + raw_tail_after_s

        tools_dict: dict[str, int] = s_sum.get("tools") or {}
        failures_s: list[str] = s_sum.get("failures") or []

        # Non-exclusive deterministic step heat & character tags (`P2-R03`): `ACTIVE_CONFLICT`, `HOT`, and `DATA_DENSE`
        # are never masked by `SEARCH_TRANSITION`!
        heat_tags: list[str] = []
        recent_reusers = sorted({
            rs for c_sid in created_sids for rs in sid_reused_by.get(c_sid, ())
            if rs > s and rs >= max(1, int(builder._step_counter) - 1)
        })
        if s > max_foldable:
            heat_tags.append("RECENT_TAIL(keep raw)")
        else:
            if tools_dict and not b_ids and failures_s:
                heat_tags.append("DEAD_END")
            if tools_dict and set(tools_dict.keys()) <= {"web_search", "find_in_source"} and not created_sids:
                heat_tags.append("SEARCH_TRANSITION")
            if recent_reusers:
                heat_tags.append(f"HOT(reused@Step {','.join(str(x) for x in recent_reusers)})")
            if s in tail_conflict_steps:
                heat_tags.append("ACTIVE_CONFLICT")
            if ("run_python_code" in tools_dict or "bash" in tools_dict or raw_s_tok >= 4800) and b_ids:
                heat_tags.append("DATA_DENSE")
            if not heat_tags:
                heat_tags.append("COLD")

            unread_created = [sid for sid in created_sids if sid in unread_sids]
            read_created = [sid for sid in created_sids if sid not in unread_sids]
            if unread_created:
                heat_tags.append(f"unread_src:{','.join(unread_created)}")
            if read_created:
                heat_tags.append(f"src:{','.join(read_created)}")

        if s <= max_foldable:
            hdr = (
                f"- Step {s} [fold_upto_step={s} frees ~{cum_free / 1000.0:.1f}K cumulative net tok | "
                f"cache_reset_reencode ~{cache_reset_reencode / 1000.0:.1f}K tok] [{' | '.join(heat_tags)}]"
            )
        else:
            hdr = f"- Step {s} [{' | '.join(heat_tags)}]"

        intent_txt = str(s_sum.get("step_intent") or "").strip() or "(tool step)"
        tools_s = ", ".join(f"{k} x{v}" if v > 1 else k for k, v in tools_dict.items()) or "tools"
        if b_ids:
            b_previews: list[str] = []
            for bid in b_ids:
                bn = substantive_nodes[bid]
                b_form = classify_node_evidence_form(bn, evidence_table=ev_table)
                b_src = _node_source_tag(bn, builder.source_registry, evidence_table=ev_table)
                b_full = " ".join(str(bn.get("belief") or "").split())
                lbl = f"{b_form} {b_src}".strip() if b_src and b_src != b_form else b_form
                b_previews.append(f"[B{bid}]({lbl}: {b_full})")
            tb_line = f"{tools_s} -> {'; '.join(b_previews)}"
        elif failures_s:
            tb_line = f"{tools_s} -> failed ({', '.join(failures_s)})"
        else:
            tb_line = f"{tools_s} -> (no new beliefs)"

        ladder_lines.extend([
            hdr,
            f"  * Agent intent: {intent_txt}",
            f"  * Tools & beliefs: {tb_line}",
        ])

    def _assemble_judge(cur_ladder: list[str]) -> str:
        return "\n".join([
            "## ORIGINAL RESEARCH QUESTION",
            builder.original_question or "",
            "",
            "## WINDOW & TOOL TELEMETRY",
            f"- Context window: ~{cur_tok / 1000.0:.1f}K / {eff_limit / 1000.0:.1f}K tok (~{pct}% used, ~{rem_tok / 1000.0:.1f}K remaining{hs_str})",
            f"- Tool calls so far: {len(action_nodes)} total ({json.dumps(tool_counts, ensure_ascii=False)})",
            f"- Current folded prefix: {'Steps 1..' + str(prev_fold) if prev_fold > 0 else 'none (all steps currently raw)'}",
            f"- Max foldable boundary right now: Step {max_foldable} (Steps {max_foldable + 1}..{max(max_foldable + 1, latest_client_step)} stay raw in active tail)",
            f"- Cached sources summary: {len(all_sids)} cached ({inspected_cnt} inspected/full{unread_part})",
            "",
            f"## PREVIOUS FOLDED TASK STATE{f' (Steps 1..{causal_prev_k})' if causal_prev_k > 0 else ''}",
            prev_ts_md or "(none — no steps folded yet)",
            "",
            f"## UNFOLDED STEP CATALOG & FOLDING LADDER (Steps {prev_fold + 1}..{int(builder._step_counter)})",
            *(cur_ladder or ["(no unfolded steps)"]),
            "",
            f"Decide whether to `\"hold\"` or `\"fold\"` (and if `\"fold\"`, choose `fold_upto_step` in `{prev_fold + 1}..{max_foldable}`). "
            "Return strict JSON only: `{\"decision\": \"hold|fold\", \"fold_upto_step\": int|null, \"reason\": \"...\"}`.",
        ])

    from agent_core.tokens import estimate_text_tokens

    total_ctx_j = max(65_536, int(limit_tokens or 57_344))
    max_judge_in_tok = max(1_024, min(int(limit_tokens or 57_344), total_ctx_j - 1_536) - estimate_text_tokens(FOLD_JUDGE_SYSTEM_PROMPT) - 512)
    judge_text = _assemble_judge(ladder_lines)
    if estimate_text_tokens(judge_text) > max_judge_in_tok:
        compact_ladder = list(ladder_lines)
        for idx_l in range(2, len(compact_ladder), 3):
            if estimate_text_tokens(judge_text) <= max_judge_in_tok:
                break
            if len(compact_ladder[idx_l]) > 180:
                compact_ladder[idx_l] = compact_ladder[idx_l][:160] + " ...)"
                judge_text = _assemble_judge(compact_ladder)
        while len(compact_ladder) > 3 and estimate_text_tokens(judge_text) > max_judge_in_tok:
            compact_ladder = compact_ladder[3:]
            judge_text = _assemble_judge(compact_ladder)
        if estimate_text_tokens(judge_text) > max_judge_in_tok:
            raw_untrunc_j = judge_text
            char_lim = max(512, int(max_judge_in_tok * 1.1))
            while estimate_text_tokens(judge_text) > max_judge_in_tok and char_lim >= 256:
                if len(raw_untrunc_j) > char_lim:
                    head_c = int(char_lim * 0.55)
                    tail_c = max(64, char_lim - head_c - 64)
                    judge_text = raw_untrunc_j[:head_c] + "\n[... truncated to fit Judge context ceiling ...]\n" + raw_untrunc_j[-tail_c:]
                if estimate_text_tokens(judge_text) <= max_judge_in_tok or char_lim <= 256:
                    break
                char_lim = max(256, int(char_lim * 0.72))
    return judge_text, {"prev_fold": prev_fold, "max_foldable": max_foldable}


def build_tsg_organizer_direct_user_prompt(
    builder: Any,
    prev_org: dict[str, Any] | None,
    *,
    prev_fold: int,
    new_fold: int,
) -> tuple[str, dict[str, Any]]:
    ev_table = build_evidence_table(builder.graph)
    eff_prev_org = _resolve_causal_prev_org(builder, prev_org, prev_fold)
    prev_org_k = int((eff_prev_org or {}).get("fold_upto_step") or 0)
    prev_ts_md = str((eff_prev_org or {}).get("task_state_markdown") or "").strip() if (prev_fold > 0 and 0 < prev_org_k <= prev_fold) else ""
    org_covered_fold = prev_org_k if (prev_fold > 0 and prev_ts_md) else 0
    prev_pruned_ids = {
        int(x)
        for x in ((eff_prev_org or {}).get("pruned_belief_ids") or ())
        if type(x) is int
    } if org_covered_fold > 0 else set()
    all_eligible_nodes = {
        nid: n
        for nid, n in sorted(builder.graph.beliefs.items())
        if n.get("extraction_method") != "rule_tool_call"
        and 0 < int(n.get("created_step") or n.get("step") or 0) <= new_fold
        and not is_meta_empty_non_belief(belief_text_as_of(n, new_fold))
    }

    def _causal_updated_in_window(node_x: dict[str, Any], lo_excl: int, hi_incl: int) -> bool:
        for ev_x in causal_node_evidences(node_x, max_step=hi_incl, evidence_table=ev_table):
            if lo_excl < int(ev_x.get("step") or 0) <= hi_incl:
                return True
        for h_x in (node_x.get("belief_history") or ()):
            if isinstance(h_x, dict) and lo_excl < int(h_x.get("before_step") or 0) <= hi_incl:
                return True
        u_st = int(node_x.get("last_updated_step") or node_x.get("created_step") or 0)
        return lo_excl < u_st <= hi_incl

    # Resurrect any historical pruned node that was updated in `(org_covered_fold, new_fold]` or gained a new dependent/conflict (`P0-08`, `P1-R14`)!
    eff_pruned_seed = {
        nid
        for nid in prev_pruned_ids
        if nid in all_eligible_nodes
        and not _causal_updated_in_window(all_eligible_nodes[nid], org_covered_fold, new_fold)
    }
    if eff_pruned_seed:
        for nid_c, node_c in all_eligible_nodes.items():
            if classify_node_evidence_form(node_c, max_step=new_fold, evidence_table=ev_table) == "computed":
                eff_pruned_seed.discard(nid_c)
        for r in builder.graph.relations:
            if not isinstance(r, dict):
                continue
            if isinstance(r.get("created_step"), int) and int(r["created_step"]) > new_fold:
                continue
            u, v, rt = r.get("from_id"), r.get("to_id"), r.get("type")
            if rt == "contradicts":
                if not r.get("resolved") or (isinstance(r.get("resolved_step"), int) and int(r["resolved_step"]) > new_fold):
                    eff_pruned_seed.discard(u)
                    eff_pruned_seed.discard(v)
                elif isinstance(r.get("resolved_by"), int):
                    eff_pruned_seed.discard(int(r["resolved_by"]))
        _resurrect_dependents_bfs(all_eligible_nodes, builder.graph.relations, eff_pruned_seed, max_step=new_fold)

    substantive_nodes = {nid: n for nid, n in all_eligible_nodes.items() if nid not in eff_pruned_seed}
    conflicts, tainted_by, reconciled_conflicts = _compute_conflict_taints(
        substantive_nodes, builder.graph.relations, max_step=new_fold,
    )

    depends_map: dict[int, list[int]] = defaultdict(list)
    supplements_map: dict[int, list[int]] = defaultdict(list)
    verified_by_map: dict[int, list[int]] = defaultdict(list)
    for r in builder.graph.relations:
        if isinstance(r.get("created_step"), int) and int(r["created_step"]) > new_fold:
            continue
        u, v, rt = r.get("from_id"), r.get("to_id"), r.get("type")
        if u not in substantive_nodes or v not in substantive_nodes:
            continue
        if rt == "depends_on":
            depends_map[int(u)].append(int(v))
        elif rt == "supplements":
            supplements_map[int(u)].append(int(v))
            if substantive_nodes[u].get("role") == "tool" and substantive_nodes[v].get("role") == "assistant":
                verified_by_map[int(v)].append(int(u))

    # Order shown_ids by causal source group (`as_of_step = new_fold`, `P0-R05`)
    def _belief_group_sort_key(nid: int) -> tuple[int, int, int]:
        n = substantive_nodes[nid]
        fm = classify_node_evidence_form(n, max_step=new_fold, evidence_table=ev_table)
        sids_n = [
            str(ev.get("source_id"))
            for ev in causal_node_evidences(n, max_step=new_fold, evidence_table=ev_table)
            if isinstance(ev, dict) and ev.get("source_id")
        ]
        if fm == "primary_doc" and sids_n:
            s0 = sids_n[0]
            s_num = int(s0[1:]) if s0[1:].isdigit() else 999
            return (0, s_num, nid)
        if fm == "primary_doc":
            return (1, 0, nid)
        if fm == "computed":
            return (2, 0, nid)
        if fm == "thought":
            return (3, 0, nid)
        return (4, 0, nid)

    shown_ids = sorted(substantive_nodes.keys(), key=_belief_group_sort_key)

    trace_lines: list[str] = []
    for s in range(org_covered_fold + 1, new_fold + 1):
        s_sum = _get_step_summary(builder.step_summaries, s)
        intent = str(s_sum.get("step_intent") or "").strip()
        tools_dict = s_sum.get("tools") or {}
        tools_s = ", ".join(f"{k} x{v}" if v > 1 else k for k, v in tools_dict.items())
        fails_s = s_sum.get("failures") or []
        fail_note = f" [failed: {', '.join(fails_s)}]" if fails_s and not (s_sum.get("belief_ids")) else ""
        if intent:
            trace_lines.append(f"- Step {s}: {intent}{fail_note}")
        elif tools_s:
            trace_lines.append(f"- Step {s}: Executed {tools_s}{fail_note}")

    folded_sids = sorted(
        [
            sid
            for sid, reg in builder.source_registry.items()
            if isinstance(reg, dict) and int(reg.get("created_step") or 0) <= new_fold
        ],
        key=lambda s: int(s[1:]) if s[1:].isdigit() else 999,
    )
    inspected_sids = [
        sid
        for sid in folded_sids
        if _inspect_count_upto(builder.source_registry[sid], new_fold) > 0
        or not builder.source_registry[sid].get("preview_truncated")
    ]
    unread_sids = [sid for sid in folded_sids if sid not in inspected_sids]

    def _fmt_sid_status(sid: str) -> str:
        reg = builder.source_registry.get(sid) or {}
        ic = _inspect_count_upto(reg, new_fold)
        c_st = int(reg.get("created_step") or 0)
        tl_step = int(reg.get("total_lines_step") or c_st or 0)
        tl = reg.get("total_lines") if tl_step <= new_fold else None
        ln_s = f"{tl} lines, " if tl else ""
        if ic > 0:
            st_s = f"inspected {ic}x"
        elif reg.get("preview_truncated"):
            age = new_fold - c_st
            if c_st > 0 and age >= 15:
                st_s = f"fetched@Step {c_st}, preview_only uninspected across {age} subsequent steps"
            elif c_st > 0:
                st_s = f"fetched@Step {c_st}, preview_only unread"
            else:
                st_s = "preview_only unread"
        else:
            st_s = "full_text"
        return f"{sid} ({ln_s}{st_s})"

    inspected_status_str = ", ".join(_fmt_sid_status(s) for s in inspected_sids) if inspected_sids else "(none)"
    unread_status_str = ", ".join(_fmt_sid_status(s) for s in unread_sids) if unread_sids else "(none)"

    # Deterministic failed, blocked & zero-yield retrieval summary (ONLY genuine objective tool failures & 0-belief dead-ends)
    failed_log = [
        fa
        for fa in (getattr(builder, "failed_attempts", None) or ())
        if isinstance(fa, dict)
        and int(fa.get("step") or 0) <= new_fold
        and not (int(fa.get("succeeded_step") or 0) > 0 and int(fa.get("succeeded_step") or 0) <= new_fold)
    ]
    agg_fail: Counter[tuple[str, str, str]] = Counter()
    for fa in failed_log:
        agg_fail[(str(fa.get("tool") or ""), str(fa.get("target") or ""), str(fa.get("outcome") or ""))] += 1
    fail_summary_lines: list[str] = []
    for (tname, tgt, outc), cnt in agg_fail.items():
        rep = f" ({cnt}x)" if cnt > 1 else ""
        fail_summary_lines.append(f"- {tname} \"{tgt}\" -> {outc}{rep}")
    for s in range(1, new_fold + 1):
        s_sum = _get_step_summary(builder.step_summaries, s)
        if s_sum.get("belief_ids") or s_sum.get("failures"):
            continue
        tdict = s_sum.get("tools") or {}
        if any(k in tdict for k in ("web_fetch", "web_search")):
            csids = s_sum.get("created_sources") or []
            sid_note = f" (created {', '.join(csids)} with 0 usable beliefs — cookie/access gate or off-topic)" if csids else ""
            intent_s = str(s_sum.get("step_intent") or "").strip()
            fail_summary_lines.append(f"- Step {s} zero-yield {', '.join(tdict.keys())}{sid_note}: {intent_s}")

    c_lines: list[str] = []
    for c in conflicts:
        u, v = int(c["from_id"]), int(c["to_id"])
        nu, nv = substantive_nodes[u], substantive_nodes[v]
        u_tag = " ".join(
            p
            for p in (
                classify_node_evidence_form(nu, max_step=new_fold, evidence_table=ev_table),
                _node_source_tag(nu, builder.source_registry, max_step=new_fold, evidence_table=ev_table),
            )
            if p
        )
        v_tag = " ".join(
            p
            for p in (
                classify_node_evidence_form(nv, max_step=new_fold, evidence_table=ev_table),
                _node_source_tag(nv, builder.source_registry, max_step=new_fold, evidence_table=ev_table),
            )
            if p
        )
        note_s = f" (note: {c.get('note','')})" if c.get("note") else ""
        u_btxt = " ".join(belief_text_as_of(nu, new_fold).split())
        v_btxt = " ".join(belief_text_as_of(nv, new_fold).split())
        c_lines.append(
            f"- [R{c['id']}] [B{u}] ({u_tag}) \"{u_btxt}\" "
            f"contradicts [B{v}] ({v_tag}) \"{v_btxt}\"{note_s}"
        )

    rc_lines: list[str] = []
    for rc in reconciled_conflicts:
        u, v = int(rc["from_id"]), int(rc["to_id"])
        rb = rc.get("resolved_by")
        rb_str = f" by [B{rb}]" if isinstance(rb, int) and rb in substantive_nodes else ""
        rnote = str(rc.get("resolution_note") or rc.get("note") or "").strip()
        rc_lines.append(
            f"- [R{rc['id']}] [B{u}] vs [B{v}] -> RECONCILED{rb_str}: {rnote}"
        )

    b_lines_by_id: dict[int, str] = {}
    for nid in shown_ids:
        n = substantive_nodes[nid]
        c_step = int(n.get("created_step") or n.get("step") or 0)
        tags: list[str] = []
        if org_covered_fold > 0:
            if c_step > org_covered_fold:
                tags.append("NEW")
            elif _causal_updated_in_window(n, org_covered_fold, new_fold):
                tags.append("MERGED_UPDATE")
        role_lbl = "evidence" if n.get("role") == "tool" else "assistant"
        ev_form = classify_node_evidence_form(n, max_step=new_fold, evidence_table=ev_table)
        tags.append(role_lbl)
        tags.append(f"form={ev_form}")
        indep = causal_independent_sources_count(n, max_step=new_fold, evidence_table=ev_table)
        tags.append(f"indep_docs={max(1, indep) if role_lbl == 'evidence' else 0}")
        src_tag = _node_source_tag(n, builder.source_registry, max_step=new_fold, evidence_table=ev_table)
        if src_tag:
            tags.append(f"src={src_tag}")
        if depends_map.get(nid):
            tags.append(f"depends_on:[{','.join(f'B{x}' for x in depends_map[nid])}]")
        if supplements_map.get(nid):
            tags.append(f"supplements:[{','.join(f'B{x}' for x in supplements_map[nid])}]")
        if verified_by_map.get(nid):
            tags.append(f"verified_by:[{','.join(f'B{x}' for x in verified_by_map[nid])}]")
        if tainted_by.get(nid):
            tags.append(f"TAINTED_BY:[{','.join(f'R{r}' for r in tainted_by[nid])}]")
        tags.append(f"step={c_step}")
        b_txt = " ".join(belief_text_as_of(n, new_fold).split())
        b_lines_by_id[nid] = f"- [B{nid}] ({', '.join(tags)}) {b_txt}"

    def _assemble_prompt(active_ids: list[int]) -> str:
        secs: list[str] = [
            "## ORIGINAL RESEARCH QUESTION",
            builder.original_question or "",
            "",
            f"## PREVIOUS FOLDED TASK STATE{f' (Steps 1..{org_covered_fold})' if org_covered_fold > 0 else ''}",
            prev_ts_md or "(none — first fold)",
            "",
            f"## NEWLY FOLDED AGENT REASONING & PLAN TRACE (Steps {org_covered_fold + 1}..{new_fold})",
            *(trace_lines or ["(none)"]),
            "",
            f"## CACHED SOURCE READ STATUS (Steps 1..{new_fold}, for input-readiness check only — do NOT output a document ledger)",
            f"- Inspected / full-text read: {inspected_status_str}",
            f"- Truncated preview only (unread): {unread_status_str}",
            "",
            *(
                [
                    f"## FAILED, BLOCKED & ZERO-YIELD RETRIEVAL ATTEMPTS (Steps 1..{new_fold}, close out multi-attempt paywalled/unreachable external targets from Needed inputs)",
                    *fail_summary_lines,
                    "",
                ]
                if fail_summary_lines
                else []
            ),
            f"## ACTIVE BELIEFS & TOPOLOGY (Steps 1..{new_fold})",
        ]
        if c_lines:
            secs.extend(["### Unresolved Conflicts", *c_lines, ""])
        if rc_lines:
            secs.extend(["### Reconciled Discrepancies (Already Explained — Put Distinction Analysis in Pending Outputs, NOT Needed Inputs)", *rc_lines, ""])
        secs.extend([
            "### Beliefs",
            *([b_lines_by_id[i] for i in active_ids] or ["(none)"]),
            "",
            f"Output `<task_state>...</task_state>` covering `Steps 1..{new_fold}` in the exact same language as "
            f"`ORIGINAL RESEARCH QUESTION` (reconciling the agent's own sub-tasks, `[Bn]`/`S#` ready-input IDs, remaining obtainable needed inputs, "
            f"pending outputs, ruled-out assumptions/access boundaries, and Step {new_fold} handoff focus — do NOT copy belief texts and do NOT output a cached-document or failed-URL ledger), "
            f"followed immediately by `<pruned_beliefs>...</pruned_beliefs>` using ONLY typed lines (`stub: [Bn]`, `excluded: [Bn] (scope reason)`, `superseded: [Bn] -> [Bm]`, or `none`).",
        ])
        return "\n".join(secs)

    prompt_text = _assemble_prompt(shown_ids)
    # Physical context-window ceiling guard ONLY (never fires under normal graph sizes; prevents HTTP 400 if >48K tokens)
    from agent_core.tokens import estimate_text_tokens

    org_cfg = _get_org_cfg(builder)
    phys_limit = int(org_cfg.get("context_limit_tokens") or 57_344)
    org_max_out = min(16_384, max(8_192, int(org_cfg.get("max_output_tokens") or 12_288)))
    total_ctx_org = (
        int(org_cfg["total_context_tokens"])
        if org_cfg.get("total_context_tokens")
        else (max(65_536, phys_limit) if phys_limit >= 49_152 else max(2_048, phys_limit + 12_288))
    )
    min_org_out = min(org_max_out, max(256, min(2_048, total_ctx_org // 5)))
    eff_in_lim = min(phys_limit, max(384, total_ctx_org - min_org_out - 64))
    sys_prompt_toks = estimate_text_tokens(TSG_ORGANIZER_DIRECT_SYSTEM_PROMPT)
    max_prompt_toks = max(256, eff_in_lim - sys_prompt_toks - 64)
    kept_shown_ids = list(shown_ids)
    if estimate_text_tokens(prompt_text) > max_prompt_toks:
        prev_cited = set(_extract_belief_ids_from_text(prev_ts_md, set(substantive_nodes.keys())))
        tier1_snippets = [
            nid
            for nid in kept_shown_ids
            if nid not in prev_cited
            and nid not in tainted_by
            and substantive_nodes[nid].get("role") != "assistant"
            and int(substantive_nodes[nid].get("created_step") or 0) <= prev_fold
            and classify_node_evidence_form(substantive_nodes[nid], max_step=new_fold, evidence_table=ev_table) == "search_snippet"
        ]
        tier2_older = sorted(
            [
                nid
                for nid in kept_shown_ids
                if nid not in prev_cited
                and nid not in tainted_by
                and nid not in tier1_snippets
                and classify_node_evidence_form(substantive_nodes[nid], max_step=new_fold, evidence_table=ev_table) != "computed"
            ],
            key=lambda i: (1 if int(substantive_nodes[i].get("created_step") or 0) > prev_fold else 0, int(substantive_nodes[i].get("created_step") or 0), i),
        )
        tier3_any = sorted(
            [nid for nid in kept_shown_ids if nid not in tier1_snippets and nid not in tier2_older],
            key=lambda i: (int(substantive_nodes[i].get("created_step") or 0), i),
        )
        removable = [*tier1_snippets, *tier2_older, *tier3_any]
        while removable and len(kept_shown_ids) > 1 and estimate_text_tokens(prompt_text) > max_prompt_toks:
            drop_id = removable.pop(0)
            if drop_id in kept_shown_ids:
                kept_shown_ids.remove(drop_id)
                prompt_text = _assemble_prompt(kept_shown_ids)
        if estimate_text_tokens(prompt_text) > max_prompt_toks:
            if kept_shown_ids and estimate_text_tokens(_assemble_prompt([])) <= max_prompt_toks:
                kept_shown_ids = []
                prompt_text = _assemble_prompt([])
            if estimate_text_tokens(prompt_text) > max_prompt_toks:
                raw_untrunc_o = prompt_text
                char_cap_org = max(384, int(max_prompt_toks * 1.1))
                while estimate_text_tokens(prompt_text) > max_prompt_toks and char_cap_org >= 192:
                    if len(raw_untrunc_o) > char_cap_org:
                        h_c = int(char_cap_org * 0.55)
                        t_c = max(64, char_cap_org - h_c - 64)
                        prompt_text = raw_untrunc_o[:h_c] + "\n[... truncated to fit Organizer context ceiling ...]\n" + raw_untrunc_o[-t_c:]
                    if estimate_text_tokens(prompt_text) <= max_prompt_toks or char_cap_org <= 192:
                        break
                    char_cap_org = max(192, int(char_cap_org * 0.72))

    # Synchronize `allowed_belief_ids` strictly with `[Bn]` nodes ACTUALLY present in final `prompt_text` (`R6-P0-17`)!
    # A reference in a question, prior state or relation is not a displayed
    # proposition. Only the final character-level fallback can split a row.
    if kept_shown_ids:
        complete_rows = set(prompt_text.splitlines())
        kept_shown_ids = [nid for nid in kept_shown_ids if b_lines_by_id[nid] in complete_rows]

    carried_sup_map: dict[int, int] = {}
    if org_covered_fold > 0 and isinstance((eff_prev_org or {}).get("superseded_map"), dict):
        for ks, vs in (eff_prev_org or {})["superseded_map"].items():
            if str(ks).isdigit() and type(vs) is int and int(ks) in eff_pruned_seed:
                carried_sup_map[int(ks)] = vs

    conflict_resolver_nids = {
        int(rc["resolved_by"])
        for rc in reconciled_conflicts
        if isinstance(rc.get("resolved_by"), int) and int(rc["resolved_by"]) in substantive_nodes
    }
    return prompt_text, {
        "allowed_belief_ids": set(kept_shown_ids),
        "allowed_sids": set(folded_sids),
        "carried_pruned_ids": set(eff_pruned_seed),
        "carried_superseded_map": carried_sup_map,
        "unresolved_conflict_nids": {
            int(nid)
            for c in conflicts
            for nid in (c.get("from_id"), c.get("to_id"))
            if isinstance(nid, int)
        },
        "conflict_resolver_nids": conflict_resolver_nids,
        "substantive_nodes": all_eligible_nodes,
        "relations": list(builder.graph.relations),
        "source_registry": dict(builder.source_registry),
        "evidence_table": ev_table,
        "new_fold": new_fold,
    }


_QUANT_FINDING_RE = re.compile(
    r"(?:(?<![A-Za-z])(?:a?OR|IRR|HR|RR|SMD|MD)(?:\s*[=:≈,]\s*|\s+)[-−+]?\d|95[%％]\s*CI(?![A-Za-z])|"
    r"(?<![A-Za-z])p\s*[<=>]\s*0?\.\d|[βr]\s*=\s*[-−+]?\d|[-−+]?\d+(?:\.\d+)?(?:\s*[%％]|\s+percent\b)|"
    r"\d+(?:\.\d+)?-fold(?![A-Za-z])|"
    r"\d+(?:\.\d+)?\s*times(?![A-Za-z])|(?<![A-Za-z])vote\s+of\s+\d+|\d+\s+in\s+favour(?![A-Za-z])|"
    r"\d{4}年\d{1,2}月|\b\d{4}-\d{2}-\d{2}\b|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b|"
    r"\d+(?:\.\d+)?\s*(?:万亿|亿|万)?(?:元|美元|欧元|例|人|mg|kg|g|mL|ml|mm|cm|km)\b|"
    r"(?:减少|降低|提高|提升|下降|增长|增加|误差为)(?:约)?\s*[-−+]?\d+(?:\.\d+)?)",
    re.I,
)
_EXPLICIT_STUB_OR_PROCESS_RE = re.compile(
    r"(?:(?:(?:该|此|本|上述|当前)?(?:摘要|片段|节选|引文|检索结果|搜索结果|预览|工具输出|页面|目录|条目).{0,12})"
    r"(?:未提供|没有提供|未给出|没有给出|未呈现|没有呈现|不足以(?:确认|确定|概括|说明)|未能获得|未取得可用)|"
    r"仍是待核实|工作假设|尚不能确定|尚无法确定|尚不足以(?:确认|确定|判断)|仍需.{0,12}(?:核实|佐证|验证|查证)|"
    r"提供了(?:具体)?(?:文献|文本|研究)?(?:线索|入口)|该线索指向|可作为(?:梳理|追查).{0,30}(?:依据|线索)|"
    r"可用于(?:核对|追查)|"
    r"\b(?:the\s+)?(?:excerpt|snippet|abstract|preview|search\s+result|output|passage|entry)\s+does\s+not\s+(?:provide|establish|identify|report|specify)\b|"
    r"\bnot\s+provide\s+enough\s+detail\b|\binsufficient\s+detail\s+to\b|\blacks?\s+sufficient\s+detail\b|"
    r"\btentatively\s+expects\b|\bagent\s+is\s+uncertain\b|\band\s+is\s+checking\b)",
    re.I,
)
_TENTATIVE_THOUGHT_RE = re.compile(
    r"(?:尚不能确定|尚无法确定|待核实|工作假设|仍需(?:进一步)?(?:核实|验证|查证|确认)|尚不足以(?:确认|确定|判断)|"
    r"\btentatively\b|\bworking\s+hypothesis\b|\bagent\s+is\s+uncertain\b|\bstill\s+needs?\s+(?:to\s+be\s+)?(?:verified|checked)\b)",
    re.I,
)
_QUOTED_SPAN_RE = re.compile(r"“([^”]{2,64})”|\"([^\"]{2,64})\"|《([^》]{2,64})》|「([^」]{2,64})」")
_AIM_OR_BIBLIO_RE = re.compile(
    r"(?:\b(?:examined|examines|examining|investigated|investigates|investigating|explored|explores|exploring|"
    r"aimed to|aims to|set out to|evaluated|evaluates|evaluating|studied|studies|studying|"
    r"addressed|addresses|addressing|discussed|discusses|discussing|is analyzed in connection|"
    r"describes a study|titled)\b|考察|探讨|为讨论对象|列有针对)",
    re.I,
)
_SUBSTANTIVE_FINDING_RE = re.compile(
    r"(?:\b(?:lower|higher|reduced|increased|favorable|unfavorable|inconsistent|consistent|"
    r"no significant|not significantly|positively|negatively|improved|outperformed|prohibited|mandated|"
    r"approved|rejected|enacted|effective|invalid|void|exempt|liable|confirmed|ruled|held|dismissed|upheld|"
    r"awarded|convicted|acquitted|died|deaths?|killed|injured|"
    r"found\s+that|showed\s+that|demonstrated\s+that|held\s+that|established\s+that)\b|"
    r"显著|较低|较高|降低|提高|减少|增加|无显著|不一致|反驳|批判|评破|主张|规定|否定|指出|表明|证实|发现|显示|揭示|导致|要求|禁止|允许|裁定|判决|生效|无效|有效|驳回|豁免|死亡|遇难)",
    re.I,
)
_CONTRASTIVE_CONNECTOR_RE = re.compile(
    r"(?:但|然而|不过|却|而另一|\bhowever\b|\bbut\b|\bwhereas\b|\balthough\b)",
    re.I,
)
_DUPLICATE_REASON_GUARD_RE = re.compile(
    r"(?:重复|冗余|相同|一致|一样|同义(?:改写|表述|重复)?|已(?:被|有|见)?(?:覆盖|包含|收录|提及|涵盖|载明|出现|阐述)|"
    r"(?:无|没有|未提供)(?:新增|新的|额外)(?:信息|内容|事实)|前文|上文|他处|见上|等同|等价|克隆|"
    r"\bduplicate|\bredundant|\balready\b|\bincluded\s+elsewhere\b|\bcovered\b|\bsee\s+above\b|"
    r"\bno\s+(?:new|additional)\s+(?:info(?:rmation)?|facts?|details?|content)\b|"
    r"\brestates?\b|\bparaphrase|\bsuperseded\b|\bsame\b|\bidentical\b|\brepeat(?:s|ed|ing)?\b|"
    r"\brepetition\b|\breiterat|\boverlap|\bclone\b|\bequivalent\b|\[?B\d+\]?)",
    re.I,
)
_NAMESAKE_DISAMBIG_ALLOW_RE = re.compile(
    r"(?:\bwrong\s+(?:entity|person|company|domain|target)\b|\bnamesake\b|\bhomonym\b|同名(?:异物|异义|不同)|非同一(?:实体|主体))",
    re.I,
)


def _primary_only_doc_keys(
    node: dict[str, Any],
    source_registry: dict[str, dict[str, Any]] | None = None,
    *,
    max_step: int | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
) -> set[str]:
    """Extract document keys strictly from causal primary/cached evidences up to `max_step` (ignoring merged `search_snippet` URLs and post-`max_step` `source_id` — `P0-09`, `P0-R05`)."""
    keys: set[str] = set()
    reg_map = source_registry or {}
    sids: list[str] = []
    evs = causal_node_evidences(node, max_step=max_step, evidence_table=evidence_table)
    for ev in evs:
        if not isinstance(ev, dict):
            continue
        kind = str(ev.get("kind") or "")
        sid_ev = str(ev.get("source_id") or "").strip().upper()
        if sid_ev:
            sids.append(sid_ev)
        if sid_ev or kind in {"cached_source", "fetched_url"}:
            u = normalize_doc_url(str(ev.get("url") or ""))
            if u:
                keys.add(f"doc:{u}")
    if not evs and not (node.get("evidence_ids") or node.get("evidences_meta")):
        c_step = int(node.get("created_step") or node.get("step") or 0)
        if node.get("source_id") and (max_step is None or c_step <= max_step):
            sids.append(str(node["source_id"]).strip().upper())
    for sid in sids:
        keys.add(f"sid:{sid}")
        reg_u = normalize_doc_url(str((reg_map.get(sid) or {}).get("url") or ""))
        if reg_u:
            keys.add(f"doc:{reg_u}")
    if (
        not keys
        and not evs
        and not (node.get("evidence_ids") or node.get("evidences_meta"))
        and node.get("source_url")
        and classify_node_evidence_form(node, max_step=max_step, evidence_table=evidence_table) == "primary_doc"
    ):
        u0 = normalize_doc_url(str(node["source_url"]))
        if u0:
            keys.add(f"doc:{u0}")
    return keys


def _is_tentative_thought(node: dict[str, Any], ev_form: str, *, max_step: int | None = None) -> bool:
    if ev_form != "thought":
        return False
    if belief_stance_as_of(node, max_step).lower() in {"possible", "unlikely", "doubtful"}:
        return True
    return bool(_TENTATIVE_THOUGHT_RE.search(belief_text_as_of(node, max_step)))


def _is_valid_stub_belief(
    node: dict[str, Any],
    *,
    max_step: int | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
) -> bool:
    raw_txt = str(belief_text_as_of(node, max_step) or "").strip()
    if is_meta_empty_non_belief(raw_txt):
        return True
    txt = " ".join(raw_txt.split()).strip()
    ev_form = classify_node_evidence_form(node, max_step=max_step, evidence_table=evidence_table)
    if ev_form == "computed":
        return False
    if _QUANT_FINDING_RE.search(txt):
        return False
    masked_raw = _QUOTED_SPAN_RE.sub(" ", raw_txt)
    masked = " ".join(masked_raw.split())
    if _CONTRASTIVE_CONNECTOR_RE.search(masked) and _SUBSTANTIVE_FINDING_RE.search(masked):
        return False
    # Split at sentence/semicolon/newline boundaries so bibliographic citations with commas stay intact,
    # while checking comma sub-clauses inside any sentence so `"该摘要未提供可用证据，法院裁定合同无效。"` /
    # `"The excerpt does not provide dates, the measure was prohibited."` ALWAYS vetoes stub deletion (`R5-P0-16`)!
    clauses = [
        " ".join(c.split()).strip()
        for c in re.split(
            r"(?:[。！？!?；;\n]+|(?<!\bet al)(?<!\bvs)(?<!\bFig)(?<!\bArt)(?<!\bSec)(?<!\bNo)(?<!\bDr)(?<!\bProf)(?<!\be\.g)(?<!\bi\.e)(?<=[A-Za-z0-9%”\"'\)])\.\s+)",
            masked_raw,
        )
        if c and c.strip()
    ]
    if not clauses:
        return False
    for cl in clauses:
        if _QUANT_FINDING_RE.search(cl):
            return False
        sub_clauses = [
            " ".join(sc.split()).strip()
            for sc in re.split(r"[，,]+", cl)
            if sc and sc.strip()
        ]
        has_explicit_diag = bool(_EXPLICIT_STUB_OR_PROCESS_RE.search(cl) or _TENTATIVE_THOUGHT_RE.search(cl))
        for sc in sub_clauses:
            if _QUANT_FINDING_RE.search(sc):
                return False
            if (
                _SUBSTANTIVE_FINDING_RE.search(sc)
                and not _EXPLICIT_STUB_OR_PROCESS_RE.search(sc)
                and not _TENTATIVE_THOUGHT_RE.search(sc)
                and not _AIM_OR_BIBLIO_RE.search(sc)
            ):
                return False
            # When a sentence carries a diagnostic stub sub-clause (`"The excerpt does not provide dates, 25 people died."`),
            # EVERY comma sub-clause must itself be diagnostic/tentative without factual numbers (`R6-P0-15`)!
            if has_explicit_diag:
                if not (_EXPLICIT_STUB_OR_PROCESS_RE.search(sc) or _TENTATIVE_THOUGHT_RE.search(sc) or is_meta_empty_non_belief(sc)):
                    return False
                if extract_lossless_numeric_tokens(sc) and not re.search(r"\b(?:step|page|line|section|item)\s+\d+", sc, re.I):
                    return False
        is_clause_stub = has_explicit_diag or (
            bool(_AIM_OR_BIBLIO_RE.search(cl)) and not bool(_SUBSTANTIVE_FINDING_RE.search(cl))
        )
        if not is_clause_stub:
            return False
    return True


def _is_valid_supersession(
    node_n: dict[str, Any],
    node_m: dict[str, Any],
    *,
    source_registry: dict[str, dict[str, Any]] | None = None,
    max_step: int | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
) -> bool:
    raw_txt_n = str(belief_text_as_of(node_n, max_step) or "")
    raw_txt_m = str(belief_text_as_of(node_m, max_step) or "")
    if not raw_txt_n.strip() or not raw_txt_m.strip():
        return False

    form_n = classify_node_evidence_form(node_n, max_step=max_step, evidence_table=evidence_table)
    form_m = classify_node_evidence_form(node_m, max_step=max_step, evidence_table=evidence_table)
    st_n = belief_stance_as_of(node_n, max_step).lower()
    st_m = belief_stance_as_of(node_m, max_step).lower()
    tentative_n = _is_tentative_thought(node_n, form_n, max_step=max_step)
    rejected_hypothesis_n = form_n == "thought" and st_n in {"unlikely", "doubtful"}

    # 1. Evidence-form rank & independent primary-source protection
    if form_n == "computed":
        return False
    if form_n == "primary_doc":
        if form_m != "primary_doc":
            return False
        dk_n = _primary_only_doc_keys(node_n, source_registry, max_step=max_step, evidence_table=evidence_table)
        dk_m = _primary_only_doc_keys(node_m, source_registry, max_step=max_step, evidence_table=evidence_table)
        if not dk_n or not dk_m or not (dk_n & dk_m):
            return False
    elif form_n == "thought":
        if tentative_n:
            if form_m not in {"primary_doc", "computed", "thought"}:
                return False
            if form_m == "thought" and STANCE_RANK.get(st_m, 0) < STANCE_RANK.get(st_n, 0):
                return False
        else:
            # Definitive analytical `thought` can ONLY be superseded by another `thought` of >= stance (`P0-09`)
            if form_m != "thought":
                return False
            if STANCE_RANK.get(st_m, 0) < STANCE_RANK.get(st_n, 0):
                return False

    # 2–4. Unified lossless proposition guard (`P0-R08`, `P0-R11`, `P0-R12`, `R5-P0-15`):
    # Pass raw uncollapsed `raw_txt_n` / `raw_txt_m` so `\n` boundaries survive into polarity/exemption sub-clause analysis!
    return is_lossless_proposition_cover(
        raw_txt_n,
        belief_entities_as_of(node_n, max_step),
        raw_txt_m,
        belief_entities_as_of(node_m, max_step),
        check_nums_and_acronyms=not rejected_hypothesis_n,
        check_entities_and_polarity=True,
        check_lexical_overlap=True,
    )


def verify_and_extract_pruned_beliefs(
    pruned_raw_txt: str,
    *,
    allowed_belief_ids: set[int],
    protected_ids: set[int],
    substantive_nodes: dict[int, dict[str, Any]] | None = None,
    relations: list[dict[str, Any]] | None = None,
    source_registry: dict[str, dict[str, Any]] | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
    max_step: int | None = None,
    out_superseded_map: dict[int, int] | None = None,
) -> set[int]:
    """Parse `<pruned_beliefs>` and deterministically veto any prune entry that risks losing unique facts, metrics, acronyms, quotes, or independent sources."""
    txt = (pruned_raw_txt or "").strip()
    if not txt or txt.lower() in {"none", "null", "n/a", "无"}:
        return set()

    if not substantive_nodes:
        return set(_extract_belief_ids_from_text(txt, allowed_belief_ids)) - protected_ids

    hard_protected = set(protected_ids)
    for nid, node in substantive_nodes.items():
        if classify_node_evidence_form(node, max_step=max_step, evidence_table=evidence_table) == "computed":
            hard_protected.add(nid)

    accepted_stubs_or_excl: set[int] = set()
    superseded_pairs: dict[int, int] = {}

    for raw_ln in re.split(r"[\n]+", txt):
        ln = raw_ln.strip().lstrip("-*•0123456789.) ").strip()
        if not ln or ln.lower() in {"none", "无"}:
            continue
        m_kind = re.match(r"^(stub|excluded|superseded)\s*[:：]\s*(.+)$", ln, re.I)
        if not m_kind:
            continue
        kind = m_kind.group(1).lower()
        rest = m_kind.group(2).strip()

        if kind == "stub":
            for nid in _extract_belief_ids_from_text(rest, allowed_belief_ids):
                if nid in hard_protected or nid not in substantive_nodes:
                    continue
                if _is_valid_stub_belief(substantive_nodes[nid], max_step=max_step, evidence_table=evidence_table):
                    accepted_stubs_or_excl.add(nid)
        elif kind == "excluded":
            m_reason = re.search(r"[（(]([^()（）]{4,})[)）]", rest)
            if not m_reason:
                continue
            reason_txt = " ".join(m_reason.group(1).split()).strip()
            # Require actual alphabetic/CJK words (rejecting pure punctuation like `(......)` — `R5-P0-16`)
            if len(re.findall(r"[A-Za-z\u4e00-\u9fff]", reason_txt)) < 3:
                continue
            # Prevent bypassing `superseded` lossless verification by labeling duplicates/other beliefs as `excluded` (`P0-R13C`, `R5-P0-16`)!
            if _DUPLICATE_REASON_GUARD_RE.search(reason_txt) and not _NAMESAKE_DISAMBIG_ALLOW_RE.search(reason_txt):
                continue
            lhs = rest[: m_reason.start()]
            for nid in _extract_belief_ids_from_text(lhs, allowed_belief_ids):
                if nid in hard_protected or nid not in substantive_nodes:
                    continue
                accepted_stubs_or_excl.add(nid)
        elif kind == "superseded":
            if "->" not in rest and "→" not in rest:
                continue
            lhs, rhs = re.split(r"->|→", rest, maxsplit=1)
            rhs_ids = _extract_belief_ids_from_text(rhs, allowed_belief_ids)
            if not rhs_ids:
                continue
            tgt_id = rhs_ids[0]
            for src_id in _extract_belief_ids_from_text(lhs, allowed_belief_ids):
                if (src_id != tgt_id and src_id in substantive_nodes and tgt_id in substantive_nodes
                        and src_id not in hard_protected):
                    superseded_pairs[src_id] = tgt_id

    accepted_superseded: set[int] = set()
    accepted_sup_map: dict[int, int] = {}
    for src_id, raw_tgt in superseded_pairs.items():
        if src_id in accepted_stubs_or_excl or src_id in hard_protected:
            continue
        tgt = raw_tgt
        seen = {src_id}
        while tgt in superseded_pairs and tgt not in seen:
            seen.add(tgt)
            tgt = superseded_pairs[tgt]
        if tgt == src_id or tgt in accepted_stubs_or_excl or tgt not in substantive_nodes:
            continue
        if _is_valid_supersession(
            substantive_nodes[src_id],
            substantive_nodes[tgt],
            source_registry=source_registry,
            max_step=max_step,
            evidence_table=evidence_table,
        ):
            accepted_superseded.add(src_id)
            accepted_sup_map[src_id] = tgt

    pruned = (accepted_stubs_or_excl | accepted_superseded) - hard_protected
    _resurrect_dependents_bfs(substantive_nodes, relations, pruned, max_step=max_step)
    if isinstance(out_superseded_map, dict):
        out_superseded_map.clear()
        for s_k, t_v in accepted_sup_map.items():
            if s_k in pruned:
                out_superseded_map[s_k] = t_v
    return pruned


def sanitize_and_parse_direct_task_state(
    raw_text: str,
    *,
    allowed_belief_ids: set[int],
    allowed_sids: set[str],
    carried_pruned_ids: set[int] | None = None,
    carried_superseded_map: dict[int, int] | None = None,
    unresolved_conflict_nids: set[int] | None = None,
    conflict_resolver_nids: set[int] | None = None,
    substantive_nodes: dict[int, dict[str, Any]] | None = None,
    relations: list[dict[str, Any]] | None = None,
    source_registry: dict[str, dict[str, Any]] | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
    max_step: int | None = None,
    out_meta: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]], list[int]]:
    """Extract `<task_state>...</task_state>` without reorganizing prose, strip `<pruned_beliefs>` from wire prose,
    guard against phantom IDs, parse sub-task `[Bn]` clusters, and return protected `pruned_belief_ids`.
    """
    cleaned = _FENCE_STRIP_RE.sub("", (raw_text or "").strip()).strip()
    pm = _PRUNED_BELIEFS_BLOCK_RE.search(cleaned)
    pruned_raw_txt = pm.group(1).strip() if pm else ""
    cleaned_no_prune = _PRUNED_BELIEFS_BLOCK_RE.sub("", cleaned).strip()

    m = _TASK_STATE_BLOCK_RE.search(cleaned_no_prune)
    inner = m.group(1).strip() if m else cleaned_no_prune
    inner = re.sub(r"</?task_state>", "", inner, flags=re.I).strip()
    inner = re.sub(r"<pruned_beliefs>[\s\S]*?(?:</pruned_beliefs>|$)", "", inner, flags=re.I).strip()

    all_valid_ids = allowed_belief_ids | set(carried_pruned_ids or ())
    inner = sanitize_phantom_belief_and_source_refs(inner, all_valid_ids, allowed_sids)
    # Preserve leading Markdown indentation (`  - Still need...`) while cleaning intra-line double spaces (`R4-P0-13`)!
    norm_lines: list[str] = []
    for ln in inner.splitlines():
        lead = len(ln) - len(ln.lstrip(" \t"))
        norm_lines.append((ln[:lead] + re.sub(r" {2,}", " ", ln[lead:])).rstrip())
    final_md = "<task_state>\n" + "\n".join(norm_lines).strip() + "\n</task_state>"

    sec2_m = _SECTION2_BOUNDARY_RE.search(final_md)
    sec1_md = final_md[: sec2_m.start()] if sec2_m else final_md
    clusters: list[dict[str, Any]] = []
    for title, body in _section1_subtasks(sec1_md):
        if not _has_nonempty_io_ledger_value(body):
            continue
        bids = _extract_belief_ids_from_text(body, all_valid_ids)
        clusters.append({"title": title, "belief_ids": bids})

    all_cited_in_ts = set(_extract_belief_ids_from_text(final_md, all_valid_ids))
    protected_ids = (
        all_cited_in_ts
        | set(unresolved_conflict_nids or ())
        | set(conflict_resolver_nids or ())
    )
    new_sup_map: dict[int, int] = {}
    newly_pruned = verify_and_extract_pruned_beliefs(
        pruned_raw_txt,
        allowed_belief_ids=allowed_belief_ids,
        protected_ids=protected_ids,
        substantive_nodes=substantive_nodes,
        relations=relations,
        source_registry=source_registry,
        evidence_table=evidence_table,
        max_step=max_step,
        out_superseded_map=new_sup_map,
    )
    combined_pruned = (set(carried_pruned_ids or ()) | newly_pruned) - protected_ids
    merged_sup_map: dict[int, int] = {}
    for sk, tv in (carried_superseded_map or {}).items():
        if type(sk) is int and type(tv) is int and sk in combined_pruned:
            merged_sup_map[sk] = tv
    for sk, tv in new_sup_map.items():
        if sk in combined_pruned:
            merged_sup_map[sk] = tv

    # Cross-fold transitive `superseded` chain invariant (`R5-P0-17`): re-verify `_is_valid_supersession`
    # (including evidence-rank & primary-source document intersection!) from `src_id` to its FINAL unpruned target!
    if substantive_nodes and merged_sup_map:
        sup_changed = True
        while sup_changed:
            sup_changed = False
            for src_id, raw_t in list(merged_sup_map.items()):
                if src_id not in combined_pruned or src_id not in substantive_nodes:
                    merged_sup_map.pop(src_id, None)
                    continue
                fin_t = raw_t
                seen_c = {src_id}
                while fin_t in merged_sup_map and fin_t not in seen_c:
                    seen_c.add(fin_t)
                    fin_t = merged_sup_map[fin_t]
                if (
                    fin_t == src_id
                    or fin_t in combined_pruned
                    or fin_t not in substantive_nodes
                    or not _is_valid_supersession(
                        substantive_nodes[src_id],
                        substantive_nodes[fin_t],
                        source_registry=source_registry,
                        max_step=max_step,
                        evidence_table=evidence_table,
                    )
                ):
                    combined_pruned.discard(src_id)
                    merged_sup_map.pop(src_id, None)
                    sup_changed = True
                else:
                    merged_sup_map[src_id] = fin_t

    if substantive_nodes:
        for nid_c, node_c in substantive_nodes.items():
            if classify_node_evidence_form(node_c, max_step=max_step, evidence_table=evidence_table) == "computed":
                combined_pruned.discard(nid_c)
        _resurrect_dependents_bfs(substantive_nodes, relations, combined_pruned, max_step=max_step)
    final_pruned = sorted(combined_pruned)
    if isinstance(out_meta, dict):
        out_meta["superseded_map"] = {sk: tv for sk, tv in merged_sup_map.items() if sk in combined_pruned}

    return final_md, clusters, final_pruned


def run_organizer_if_due(builder: Any) -> bool:
    should_run, reason = should_wake_organizer(builder)
    if not should_run:
        return False

    restore_judged = int(getattr(builder, "_last_judged_step", 0) or 0)
    recorded_hold = False
    builder._force_organize = False
    org_cfg = _get_org_cfg(builder)

    try:
        from .options import resolve_organizer_endpoint

        org_client, org_model, _org_mt, builder._organizer_client_cache = resolve_organizer_endpoint(
            org_cfg,
            fallback_client=builder.client,
            fallback_model=builder.model,
            fallback_max_tokens=builder.max_tokens,
            cached_client=builder._organizer_client_cache,
        )

        limit_tokens = int(org_cfg.get("context_limit_tokens") or 57344)
        prev_org = builder.graph.task_state_organized if isinstance(builder.graph.task_state_organized, dict) else None

        prev_fold, max_foldable, *_ = _compute_fold_bounds(builder, prev_org, limit_tokens)
        committed, target, due = _catchup_bounds(builder, prev_org, prev_fold, org_cfg)
        only_refresh = (
            bool(getattr(builder, "_catchup_only", False))
            or max_foldable <= prev_fold
            or reason == "safety_valve_debt_catchup"
        )
        total_ctx_limit = (
            int(org_cfg["total_context_tokens"])
            if org_cfg.get("total_context_tokens")
            else (max(65_536, limit_tokens) if limit_tokens >= 49_152 else max(2_048, limit_tokens + 12_288))
        )
        catchup = only_refresh
        if only_refresh:
            new_fold = target
            judge_reason = reason
        else:
            builder._last_judged_step = int(builder._step_counter)
            # Stage 1: Lightweight Fold Judge
            judge_prompt, jmeta = build_fold_judge_user_prompt(
                builder,
                prev_org,
                limit_tokens=limit_tokens,
            )
            prev_fold = int(jmeta["prev_fold"])
            max_foldable = int(jmeta["max_foldable"])
            judge_effort = str(org_cfg.get("judge_reasoning_effort") or "low").strip().lower()
            if judge_effort not in {"none", "minimal", "low", "medium", "high"}:
                judge_effort = "low"

            def _validate_judge_json(obj: dict[str, Any]) -> None:
                dec = str(obj.get("decision") or "").strip().lower()
                if dec not in {"hold", "fold", "advance_fold", "compact"}:
                    raise ValueError(f"Invalid Fold Judge decision: {dec!r}")
                if dec != "hold" and type(obj.get("fold_upto_step")) is not int:
                    raise ValueError("Fold Judge must supply an integer fold_upto_step when advancing")

            jparsed = call_responses_json(
                org_client,
                org_model,
                [
                    {"role": "system", "content": FOLD_JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": judge_prompt},
                ],
                effort=judge_effort,
                max_output_tokens=1536,
                usage_label=f"s{builder._step_counter}.task_state_organizer:fold_judge",
                json_validator=_validate_judge_json,
                total_context_tokens=total_ctx_limit,
            )

            _validate_judge_json(jparsed)
            raw_dec = str(jparsed.get("decision") or "hold").strip().lower()
            raw_k = jparsed.get("fold_upto_step")
            judge_reason = " ".join(str(jparsed.get("reason") or "").split()).strip()

            new_fold = prev_fold
            if raw_dec in {"fold", "advance_fold", "compact"} and type(raw_k) is int:
                clamped_k = min(max_foldable, max(prev_fold, raw_k))
                if clamped_k > prev_fold:
                    new_fold = clamped_k

            if new_fold <= prev_fold:
                # Publish the hold before stage two. Even a malformed refresh must
                # supersede any earlier, unaccepted instruction to advance.
                causal_base = _resolve_causal_prev_org(builder, prev_org, prev_fold)
                updated = dict(causal_base) if causal_base else {
                    "version": 3,
                    "fold_upto_step": prev_fold,
                    "assistant_turns": int(builder._step_counter),
                    "trigger": reason,
                    "task_state_markdown": "",
                    "subtask_clusters": [],
                }
                updated["last_judge"] = {
                    "step": int(builder._step_counter),
                    "trigger": reason,
                    "decision": "hold",
                    "fold_upto_step": prev_fold,
                    "reason": judge_reason,
                }
                updated["memory_action"] = {
                    "decision": "hold",
                    "prev_fold_upto_step": prev_fold,
                    "fold_upto_step": prev_fold,
                    "compacted_step_ids": list(range(1, prev_fold + 1)),
                    "reason": judge_reason,
                }
                builder.graph.task_state_organized = updated
                if raw_dec != "hold" or not due:
                    return True
                recorded_hold = True
                restore_judged = builder._last_judged_step
                updated["last_judge"]["catchup_fold_upto_step"] = target
                updated["last_judge"]["user_turns_count"] = len(getattr(builder, "_ingested_user_turns", ()) or ())
                catchup = True
                new_fold = target

        # Stage 2 uses the last committed version as its trace baseline for either decision.
        cfg_effort = str(org_cfg.get("reasoning_effort") or "medium").strip().lower()
        org_effort = cfg_effort if cfg_effort in {"none", "minimal", "low", "medium", "high"} else "medium"
        org_prompt, ometa = build_tsg_organizer_direct_user_prompt(
            builder,
            prev_org,
            prev_fold=new_fold if catchup else prev_fold,
            new_fold=new_fold,
        )
        org_max_out = min(16_384, max(8_192, int(org_cfg.get("max_output_tokens") or 12_288)))
        raw_ts_text = call_responses_text(
            org_client,
            org_model,
            [
                {"role": "system", "content": TSG_ORGANIZER_DIRECT_SYSTEM_PROMPT},
                {"role": "user", "content": org_prompt},
            ],
            effort=org_effort,
            max_output_tokens=org_max_out,
            usage_label=f"s{builder._step_counter}.task_state_organizer:direct_state",
            total_context_tokens=total_ctx_limit,
            allow_input_trim=False,
        )
        raw_ts_str = str(raw_ts_text or "").strip()
        low_raw_ts = raw_ts_str.lower()
        # Reject truncated or missing `<task_state>` lacking closing `</task_state>` or any valid sub-task structure (`P1-04`, `P1-11`)!
        if not raw_ts_str or ("<task_state>" in low_raw_ts and "</task_state>" not in low_raw_ts):
            builder._last_judged_step = restore_judged
            return recorded_hold
        if "<task_state>" not in low_raw_ts and "<pruned_beliefs>" in low_raw_ts:
            builder._last_judged_step = restore_judged
            return recorded_hold
        parse_meta: dict[str, Any] = {}
        clean_ts_md, clusters, pruned_ids = sanitize_and_parse_direct_task_state(
            raw_ts_str,
            allowed_belief_ids=ometa["allowed_belief_ids"],
            allowed_sids=ometa["allowed_sids"],
            carried_pruned_ids=ometa.get("carried_pruned_ids"),
            carried_superseded_map=ometa.get("carried_superseded_map"),
            unresolved_conflict_nids=ometa.get("unresolved_conflict_nids"),
            conflict_resolver_nids=ometa.get("conflict_resolver_nids"),
            substantive_nodes=ometa.get("substantive_nodes"),
            relations=ometa.get("relations"),
            source_registry=ometa.get("source_registry"),
            evidence_table=ometa.get("evidence_table"),
            max_step=ometa.get("new_fold"),
            out_meta=parse_meta,
        )
        inner_check = re.sub(r"</?task_state>", "", clean_ts_md, flags=re.I).strip()
        if not inner_check or not clusters:
            builder._last_judged_step = restore_judged
            return recorded_hold
    except Exception as exc:
        import sys

        builder._last_judged_step = restore_judged
        print(f"    [task organizer warning] Judge/Organizer failed safely (defaulting to hold): {type(exc).__name__}: {exc}", file=sys.stderr)
        return recorded_hold

    new_org_record = {
        "version": 3,
        "fold_upto_step": new_fold,
        "user_turns_count": len(getattr(builder, "_ingested_user_turns", ()) or ()),
        "as_of_node_id": max(ometa["allowed_belief_ids"], default=0),
        "assistant_turns": int(builder._step_counter),
        "trigger": reason,
        "last_judged_step": int(getattr(builder, "_last_judged_step", 0) or 0),
        "task_state_markdown": clean_ts_md,
        "subtask_clusters": clusters,
        "pruned_belief_ids": pruned_ids,
        "superseded_map": {str(sk): int(tv) for sk, tv in (parse_meta.get("superseded_map") or {}).items()},
        "inputs_all_ready": are_all_subtask_external_inputs_ready(clean_ts_md),
        "memory_action": {
            "decision": "catchup_organize" if catchup else "advance_fold",
            "prev_fold_upto_step": committed if catchup else prev_fold,
            "fold_upto_step": new_fold,
            "compacted_step_ids": list(range(1, new_fold + 1)),
            "reason": judge_reason,
        },
    }
    builder.graph.task_state_organized = new_org_record
    hist_attr = getattr(builder.graph, "task_state_organized_history", None)
    if not isinstance(hist_attr, dict):
        hist_attr = {}
        builder.graph.task_state_organized_history = hist_attr
    hist_attr[new_fold] = copy.deepcopy(new_org_record)
    builder._last_organized_step = int(builder._step_counter)
    builder._last_organized_node_id = max(ometa["allowed_belief_ids"], default=0)
    return True
