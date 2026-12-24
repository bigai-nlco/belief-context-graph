"""Prefix belief graph builder. 1.5-turn native reasoning extraction + verified merge & edge linking."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import (
    parse_qsl,
    quote_from_bytes,
    quote_plus,
    unquote_to_bytes,
    urlparse,
)

import numpy as np
from agent_core.messages import text_of
from agent_core.providers.openai_responses import (
    _parse_responses_output,
    _to_responses_input,
)
from openai import OpenAI

from bcg.core.billing import response_cost
from bcg.core.confidence import posterior_confidence

from . import llm
from .reranker import get_local_reranker
from .evidence import locate_excerpt
from .graph import BeliefGraph

# ---------------------------------------------------------------------------
# Prompts (~300 words each, zero ad-hoc dataset patches)
# ---------------------------------------------------------------------------

TRUE_BELIEF_SYSTEM_PROMPT = """You are a Belief Graph Step Extractor for a multi-step research agent.
Given the Original Research Question, TARGET Step t (the first assistant turn and its numbered tool outputs `[TARGET_CALL #1 (<tool_name>)..#K (<tool_name>)]`), and optionally a read-only LOOKAHEAD Step t+1 (a second assistant turn showing what the agent pursued next), extract self-contained BELIEF nodes for TARGET Step t ONLY.

## What is a Belief
A belief is an epistemic proposition about the research world itself — a claim, rule, causal mechanism, quantitative relationship, constraint, or hypothesis that can be corroborated, refined, or contradicted by other evidence — NOT a bibliographic summary card ("Article X says..."). Source attribution is stored separately in node provenance metadata.

## Principles
1. **Scope**: Extract beliefs ONLY from TARGET Step t. Use Step t+1 (if present) solely to see which clues in Step t's outputs mattered next. Skip tool-action narration ("searched for...", "will fetch...") and unusable outputs (errors, skipped calls, blocked/cookie-gated/loading pages, empty matches, garbled text). If a tool output is skipped, unreadable, off-topic, or yields only a bare bibliographic citation or study-purpose statement without substantive findings, emit ZERO `evidence_beliefs` for that call — NEVER emit a meta-belief stating that an output lacked usable evidence.
2. **Two Epistemic Belief Slots & Information-Proportional Density**:
   - `assistant_beliefs` (from TARGET Step t's native reasoning, scaled proportionally to actual reasoning conclusions; `[]` when purely operational): Extract the agent's own substantive cognitive state — working hypotheses, **reconciliations or scope/context/terminology explanations of apparent contradictions between earlier sources**, ruled-out assumptions or interpretations, and cross-evidence causal mechanisms, comparative trade-offs, or intermediate analytical deductions. Whenever the agent's reasoning explains *why* two figures, clauses, or texts differ (or rejects a naive reading), ALWAYS capture that explanation as an `assistant_belief`. Omit pure operational plans ("next I will query...").
   - `evidence_beliefs` (scaled per tool call and sub-result strictly by actual information density — never pad trivial outputs, and never omit distinct findings when a batch call or rich primary text contains many independent items):
     * Search/locator outputs (`web_search`, `find_in_source`): extract only high-value leads that answer Step t's lookup goal, support Step t+1's pivot, or directly address the Original Research Question (typically 0–3 per query/sub-result, or more when a batch search surfaces multiple distinct scope-eligible primary entities/sources).
     * Primary-text reading & computation outputs (`web_fetch`, `read_source`, `run_python_code`, `bash`): extract as many distinct self-contained beliefs as needed to cover every independent category, statutory regime/clause, study finding, batch document, time period, or quantitative result present in the output (1–2 for narrow single-fact lookups; full coverage across all distinct items for dense statutes, multi-URL fetches, review papers, or computed tables).
   - **Capture Mechanisms Alongside Facts**: Do not strip findings down to bare numbers; preserve causal mechanisms ("how/why it works"), institutional or functional purposes, target layers/scopes, and adverse effects or trade-offs supported by the text.
3. **Cohesive World-Level Proposition Form & Exact Formal Granularity**:
   - State each proposition directly about the real-world subject with explicit entity/program/statute, mechanism or figures, time period, and applicable scope (no vague pronouns; no "The report states..." meta-shells unless a specific scholar's doctrine is the subject itself).
   - **Cohesive Grouping (Do Not Over-Fragment)**: Consolidate tightly coupled attributes of the SAME entity, therapy, or statutory section from one passage (e.g., rule + numbered sub-clauses + exception, or mechanism + efficacy + side effects/recurrence) into ONE rich, self-contained belief (1–3 concise sentences) rather than splitting one item into fragments; use separate beliefs for distinct entities, regimes, periods, or independent mechanisms.
   - **Verbatim Formal Designators & Dual Precision**: Preserve exact statutory/regulatory article and sub-clause identifiers (e.g., `§ 1b Abs. 2 Nr. 1–2`, `§ 7 Abs. 3`, `Art. 4(1)(a)`), official document/chapter/declaration titles, judicial case citations (`BGHZ 51, 91`), standard/mission codes, complete downstream causal links (`driver -> mechanism -> downstream effect`), and both exact and headline-rounded figures when rounding is involved (e.g., `8,705.18亿元（约8.71万亿元）`), keeping the source's natural language and original units. When a primary text (e.g., classical, historical, philosophical, or statutory) expresses a core thesis in distinctive canonical wording, preserve its key short quoted original phrase(s) alongside the clear proposition. Do NOT append self-authored meta-disclaimers ("still needs verification", "use with caution") to `belief` strings.
4. **Agent Reasoning & Sub-task Intent Trace (`step_intent`)**:
   - In 1–3 concise plaintext sentences (same natural language as the Original Research Question), record what the agent is doing and concluding in TARGET Step t's native reasoning: at Step 1 (or when decomposing the problem), capture the agent's own planned sub-tasks and initial lookup goal; at subsequent steps, capture which sub-task it is advancing, any discrepancy cause / scope reconciliation / ruled-out assumption it established in its reasoning, and what it intends to check or compute next.
5. **Epistemic `stance` (Credibility of the Proposition Itself, NOT Quote Fidelity)**:
   - `confirmed`: Directly established by primary authoritative text (enacted statute, official statistical communiqué, primary court holding, or deterministic calculation).
   - `almost_certain` / `probable`: Strongly supported by peer-reviewed/institutional research or solid multi-premise inference, with no known conflict.
   - `possible`: Plausible candidate belief or working hypothesis resting only on a truncated search snippet, secondary media/blog post, or incomplete context requiring verification.
   - `unlikely` / `doubtful`: Weakened by methodological/scope flaws or challenged by stronger evidence.

## Output Schema (Strict JSON Only)
{
  "step_intent": "1-2 concise sentences summarizing the agent's sub-task plan/progress, identified input gap or ruled-out assumption, and immediate goal in TARGET Step t",
  "assistant_beliefs": [
    {"belief": "...", "stance": "almost_certain|probable|possible|unlikely|doubtful", "entities": ["..."]}
  ],
  "evidence_beliefs": [
    {
      "call_index": 1,
      "source_rank": null,
      "cited_source_id": null,
      "quote": "...",
      "belief": "...",
      "stance": "confirmed|almost_certain|probable|possible|unlikely|doubtful",
      "entities": ["..."]
    }
  ]
}
Field notes: `call_index` is integer `1..K` of `[TARGET_CALL #k (...)]`; `source_rank` is integer `[rank]` only for numbered search lists (`null` otherwise); `cited_source_id` is `"S#"` whenever the tool output carries `Source ID: S#` or code execution reads `/sources/S#.txt` (`null` otherwise). Include `quote` for each evidence belief, a short verbatim anchor (typically 15–80 characters) copied character-for-character from the corresponding `[TARGET_CALL #k]` output. Choose the exact key clause, original primary wording, statutory phrase, or figure/row that directly supports the belief. No ellipsis or paraphrase."""


CROSS_STEP_EDGE_SYSTEM_PROMPT_V2 = """You are a Belief Graph Linker maintaining an evolving epistemic graph for a research agent.
Given `HISTORICAL_BELIEFS` (active beliefs from earlier steps) and `NEW_BELIEFS` (beliefs extracted from the current step), output:

1. `equivalents`: pairs where a `NEW_BELIEFS` item (`new_id`) and an existing `HISTORICAL_BELIEFS` item — or an earlier `NEW_BELIEFS` item from the same step (`target_id < new_id`) — of the SAME `role` express the same underlying proposition — either:
   - exact propositional equivalence (identical subject, metric or legal rule, time period, scope, and value, including across languages or equivalent scale units such as `8.7 trillion RMB` = `8.7万亿元`), or
   - strict subsumption where one belief is merely a briefer/partial restatement of the other without adding any distinct mechanism, exception, time period, or conflicting figure (e.g., an abbreviated search-snippet summary vs a fuller primary-text statement of the same rule or datum, or a duplicate snippet filling in a missing year from the exact same `source` document).
   Write `merged_belief` as the most complete, accurately qualified single proposition preserving EVERY formal sub-clause designator (e.g., `Abs. 2 Nr. 1/2`), judicial case citation, exemption, and exact/headline-rounded numeric precision from either belief. NEVER merge if figures, time periods, denominators, or scopes conflict, and NEVER merge distinct numbered statutory clauses/exemptions into a coarser unnumbered summary.

2. `relations`: directed semantic edges (`from` = an unmerged `NEW_BELIEFS` id; `to` = a `HISTORICAL_BELIEFS` id, or another unmerged `NEW_BELIEFS` id from a DIFFERENT `source` document):
   - `contradicts`: Both beliefs assert incompatible figures, percentages, rules, or conclusions for the same subject, metric, and period (compare actual magnitudes across units and languages; also use `contradicts` when an analytical belief explicitly questions or diagnoses a factual error in an earlier claim). State the exact discrepancy in `note`.
   - `supplements`: `from` independently corroborates from a different `source` document, qualifies/refines, extends a time series, or provides evidence answering/updating an `assistant` hypothesis in `to`. Always link to the MOST SPECIFIC matching proposition (e.g., the specific statutory section or metric belief) rather than a broad multi-topic overview belief, and never link two `tool` beliefs from the exact same `source` document.
   - `depends_on`: `from` is a calculation, analytical deduction, or synthesis that relies on `to` as an explicit input figure, statutory premise, or methodological constraint.

Sparsity: at most 2 non-contradiction edges + 1 `contradicts` edge per `from` node.

3. `resolved_conflicts`: if `ACTIVE_CONFLICTS` is provided and one of `NEW_BELIEFS` (either an `assistant` analytical reconciliation belief or a fuller authoritative primary-text `tool` belief) explains or resolves an active conflict — e.g., clarifying distinct scopes, periods, denominators, or doctrinal/contextual layers across the two claims so they no longer represent an unverified factual contradiction, or proving from primary text that one side was a misattributed rival view / truncated search-snippet artifact — record `{"relation_id": <int>, "resolved_by": <new_id>, "resolution": "<concise specific reconciliation>"}`. Only mark a conflict resolved when the cause or resolution of the discrepancy is substantively established.

Return `{"equivalents": [], "relations": [], "resolved_conflicts": []}` when no substantive link exists.

## Output Schema (Strict JSON Only)
{
  "equivalents": [
    {"new_id": 12, "target_id": 3, "merged_belief": "..."}
  ],
  "relations": [
    {"from": 14, "to": 5, "type": "contradicts|supplements|depends_on", "note": "concise specific reason"}
  ],
  "resolved_conflicts": [
    {"relation_id": 9, "resolved_by": 14, "resolution": "concise explanation of how B14 reconciles or resolves R9"}
  ]
}"""


# ---------------------------------------------------------------------------
# Epistemic priors & source document normalization
# ---------------------------------------------------------------------------

STANCE_RANK: dict[str, int] = {
    "unknown": 0,
    "doubtful": 1,
    "unlikely": 2,
    "possible": 3,
    "probable": 4,
    "almost_certain": 5,
    "confirmed": 6,
}

STANCE_PRIOR: dict[tuple[str, str], float] = {
    ("assistant", "confirmed"): 0.68,
    ("assistant", "almost_certain"): 0.65,
    ("assistant", "probable"): 0.58,
    ("assistant", "possible"): 0.45,
    ("assistant", "unlikely"): 0.30,
    ("assistant", "doubtful"): 0.22,
    ("tool", "confirmed"): 0.82,
    ("tool", "almost_certain"): 0.78,
    ("tool", "probable"): 0.70,
    ("tool", "possible"): 0.52,
    ("tool", "unlikely"): 0.32,
    ("tool", "doubtful"): 0.22,
}

_SOURCE_HEADER_RE = re.compile(
    r"Source:\s*(?P<url>https?://\S+)\s*\nSource ID:\s*(?P<sid>S\d+)"
    r"(?:\nTitle:[ \t]*(?P<title>[^\n]*))?"
    r"(?:\n(?P<lines>\d+)\s+lines,\s*(?P<chars>\d+)\s+characters)?",
    re.I,
)
_SEARCH_ITEM_RE = re.compile(
    r"(?m)^\[(?P<rank>\d+)\]\s*(?:\*\*(?P<title>[^\n]+?)\*\*|Title:[ \t]*(?P<title_pt>[^\n]+))[\s\S]*?^[ \t]*URL:\s*(?P<url>https?://\S+)",
)
_CODE_SID_RE = re.compile(r"/sources/(S\d+)\.txt\b")
_XML_BLOCK_RE = re.compile(r"<(tool_call|tool_result)>\s*(\{[\s\S]*?\})\s*</\1>")
_FAILURE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\s*\[tool call (?:skipped|not executed)\]", re.I), "tool_skipped"),
    (re.compile(r"\[BLOCKED\]|blocked for this task|unavailable for this task", re.I), "blocked_source"),
    (re.compile(r"\bHTTP\s*403\b|403\s+Forbidden|Access Denied", re.I), "http_403"),
    (re.compile(r"\bHTTP\s*404\b|404\s+Not Found", re.I), "http_404"),
    (re.compile(r"Fetch unavailable\s*\(([^)]+)\)", re.I), "fetch_unavailable"),
    (re.compile(r"^No results found\b|^0 matching lines\b|\b0 matching lines;|No matching text in this page of cached-source matches\.", re.I | re.M), "empty_result"),
    (re.compile(r"^\s*\[exit code\s+(?!0\])-?\d+\]", re.I), "execution_error"),
    (re.compile(r"Traceback \(most recent call last\):", re.I), "execution_error"),
    (re.compile(r"^\s*(?:Fetch|Search)\s+budget\s+exhausted\b", re.I), "budget_exhausted"),
    (re.compile(r"^\s*Error:\s+\S", re.I), "tool_error"),
)

_BENCHMARK_FOOTER_RE = re.compile(
    r"\n{2,}(?:Report benchmark contract:\s*\n-\s|RESEARCH FILESYSTEM:\s*\nEvery\s+web_fetch\b)[\s\S]*\Z"
)


def clean_research_question(raw_user_text: str) -> str:
    txt = (raw_user_text or "").strip()
    return _BENCHMARK_FOOTER_RE.sub("", txt).strip()


def sanitize_citation_url(url: str) -> str:
    """Unwrap search-engine redirect URLs when target is a real URL; drop opaque redirect tracking blobs."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        p = urlparse(url)
    except ValueError:
        return url
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if (host == "google.com" or host.startswith("google.")) and p.path in {"/url", "/goto"}:
        for k, v in parse_qsl(p.query, keep_blank_values=False):
            if k in {"url", "q", "target"} and v.startswith(("http://", "https://")):
                return v.strip()
        return ""
    return url


def _user_sequence_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def _lossless_url_param_norm(raw_seg_part: str) -> tuple[str, str]:
    """Return `(utf8_or_latin1_key_for_filter, canonical_encoded)` preserving raw non-UTF-8 bytes (`%FE` vs `%FF` — `R6-P1-08`)!"""
    raw_bytes = unquote_to_bytes(raw_seg_part.replace("+", " "))
    try:
        dec_txt = raw_bytes.decode("utf-8", errors="strict")
        return dec_txt, quote_plus(dec_txt)
    except UnicodeDecodeError:
        enc_b = quote_from_bytes(raw_bytes, safe=b"-._~").replace("%20", "+")
        return raw_bytes.decode("latin-1"), enc_b


def normalize_doc_url(url: str) -> str:
    url = sanitize_citation_url(url)
    if not url:
        return ""
    try:
        p = urlparse(url)
    except ValueError:
        return url
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    try:
        port = p.port
    except ValueError:
        port = None
    if port and not ((p.scheme == "http" and port == 80) or (p.scheme == "https" and port == 443)):
        host = f"{host}:{port}"
    path = (p.path or "").rstrip("/")
    if p.params:
        path = f"{path};{p.params}"
    _TRACKING_KEYS = {"fbclid", "gclid", "referer", "referrer", "spm", "mc_cid", "mc_eid"}
    q_parts: list[str] = []
    if p.query:
        for raw_seg in p.query.split("&"):
            if not raw_seg:
                continue
            has_eq = "=" in raw_seg
            raw_k, raw_v = raw_seg.split("=", 1) if has_eq else (raw_seg, "")
            k, enc_k = _lossless_url_param_norm(raw_k)
            _v, enc_v = _lossless_url_param_norm(raw_v)
            if not k and not has_eq:
                continue
            if k and (k.lower().startswith("utm_") or k.lower() in _TRACKING_KEYS):
                continue
            q_parts.append(f"{enc_k}={enc_v}" if has_eq else enc_k)
    q_str = ("?" + "&".join(q_parts)) if q_parts else ""
    return f"{host}{path}{q_str}"


def source_host(prov: dict[str, Any] | None) -> str:
    if not isinstance(prov, dict):
        return ""
    url = str(prov.get("url") or "").strip()
    if url:
        try:
            h = (urlparse(url).hostname or "").lower()
            return h[4:] if h.startswith("www.") else h
        except ValueError:
            return ""
    if prov.get("kind") == "local_computation":
        return "local_computation"
    return ""


def source_doc_key(prov: dict[str, Any] | None) -> str:
    if not isinstance(prov, dict):
        return ""
    norm_u = normalize_doc_url(str(prov.get("url") or ""))
    if norm_u:
        return f"doc:{norm_u}"
    sid = str(prov.get("source_id") or "").strip()
    if sid:
        return f"sid:{sid}"
    kind = str(prov.get("kind") or "").strip()
    if kind in ("local_computation", "assistant_reasoning"):
        return kind
    return ""


def build_evidence_table(snapshot_or_graph: Any) -> dict[int, dict[str, Any]]:
    """Index immutable per-step evidence records by integer `evidence_id` from either a `BeliefGraph` or a snapshot dict."""
    if snapshot_or_graph is None:
        return {}
    if isinstance(snapshot_or_graph, dict):
        raw_ev = snapshot_or_graph.get("evidence")
        if isinstance(raw_ev, list):
            return {
                int(ev["id"]): ev
                for ev in raw_ev
                if isinstance(ev, dict) and type(ev.get("id")) is int
            }
        if isinstance(raw_ev, dict):
            return {
                int(k): v
                for k, v in raw_ev.items()
                if str(k).isdigit() and isinstance(v, dict)
            }
        return {}
    ev_attr = getattr(snapshot_or_graph, "evidence", None)
    if isinstance(ev_attr, dict):
        return {int(k): v for k, v in ev_attr.items() if type(k) is int and isinstance(v, dict)}
    return {}


def causal_node_evidences(
    node: dict[str, Any],
    *,
    max_step: int | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Recover exact causal per-step evidence records for `node` up to `max_step` without post-`max_step` merge overwrite (`P0-R05`)."""
    eids = [eid for eid in (node.get("evidence_ids") or ()) if type(eid) is int]
    if evidence_table and eids:
        matched = [evidence_table[eid] for eid in eids if eid in evidence_table]
        if matched:
            if max_step is None:
                return matched
            return [ev for ev in matched if int(ev.get("step") or 0) <= max_step]
    raw_evs = [ev for ev in (node.get("evidences_meta") or ()) if isinstance(ev, dict)]
    if max_step is None:
        return raw_evs
    filtered: list[dict[str, Any]] = []
    for ev in raw_evs:
        ev_step = int(ev.get("step") or 0)
        if ev_step <= max_step:
            if ev.get("locator_steps"):
                # Older snapshots may have display metadata but no evidence table.
                times = {loc: s for loc, s in ev["locator_steps"].items() if s <= max_step}
                ev = {**ev, "locators": list(times), "locator_steps": times}
            filtered.append(ev)
        elif ev.get("first_step") and int(ev["first_step"]) <= max_step and ev.get("url"):
            # Reconstruct pre-upgrade snippet if `evidence_table` wasn't supplied
            filtered.append({
                "kind": "search_snippet",
                "source_id": None,
                "url": ev.get("url"),
                "step": int(ev["first_step"]),
            })
    if not filtered and raw_evs and all(not ev.get("step") for ev in raw_evs):
        return raw_evs
    return filtered


def classify_node_evidence_form(
    node: dict[str, Any],
    *,
    max_step: int | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
) -> str:
    """Return deterministic objective evidence form: 'thought' | 'primary_doc' | 'computed' | 'search_snippet' | 'tool_output'."""
    if str(node.get("role") or "tool") == "assistant":
        return "thought"
    evs = causal_node_evidences(node, max_step=max_step, evidence_table=evidence_table)
    if evs:
        if any(ev.get("kind") == "local_computation" or ev.get("is_computed") for ev in evs):
            return "computed"
        if any(ev.get("source_id") or ev.get("kind") in {"cached_source", "fetched_url"} for ev in evs):
            return "primary_doc"
        if any(ev.get("kind") == "search_snippet" for ev in evs):
            return "search_snippet"
        return "tool_output"
    has_any_ev_history = bool(node.get("evidence_ids") or node.get("evidences_meta"))
    c_step = int(node.get("created_step") or node.get("step") or 0)
    if not has_any_ev_history and node.get("source_id") and (max_step is None or c_step <= max_step):
        return "primary_doc"
    return "tool_output"


def compact_source_label(evidences: list[dict[str, Any]]) -> str:
    if not evidences:
        return ""
    ordered = sorted(
        (ev for ev in evidences if isinstance(ev, dict)),
        key=lambda ev: 0 if (ev.get("source_id") or ev.get("kind") in {"cached_source", "fetched_url"}) else 1,
    )
    labels: list[str] = []
    for ev in ordered[:2]:
        url = sanitize_citation_url(str(ev.get("url") or "").strip())
        sid = str(ev.get("source_id") or "").strip()
        kind = str(ev.get("kind") or "").strip()
        if url:
            try:
                p = urlparse(url)
                host = (p.hostname or "").lower()
                if host.startswith("www."):
                    host = host[4:]
                segs = [s for s in (p.path or "").split("/") if s]
                tail = "/".join(segs[-2:]) if len(segs) >= 2 else (segs[0] if segs else "")
                if len(tail) > 96:
                    tail = tail[:64] + "..." + tail[-24:]
                q = f"?{p.query[:24]}" if p.query else ""
                lbl = f"{host}/{tail}{q}" if tail else host
            except ValueError:
                lbl = url[:60]
            if len(lbl) > 160:
                lbl = lbl[:120] + "..." + lbl[-24:]
            if sid:
                lbl += f" [{sid}]"
            elif kind == "search_snippet":
                lbl = f"snippet:{lbl}"
            labels.append(lbl)
        elif sid:
            labels.append(f"[{sid}]")
        elif kind == "local_computation":
            labels.append("computed")
        elif kind == "search_snippet":
            labels.append("snippet")
        elif kind:
            labels.append(kind)
    return "; ".join(labels)


def belief_text_as_of(node: dict[str, Any], max_step: int | None = None) -> str:
    """Return the node's causal proposition text as of `max_step` (before any post-`max_step` equivalence merge)."""
    if max_step is not None:
        hist = node.get("belief_history")
        if isinstance(hist, list):
            for entry in hist:
                if isinstance(entry, dict) and int(entry.get("before_step") or 0) > max_step:
                    return str(entry.get("belief") or node.get("belief") or "")
    return str(node.get("belief") or "")


def belief_stance_as_of(node: dict[str, Any], max_step: int | None = None) -> str:
    """Return the node's causal stance as of `max_step` (before any post-`max_step` equivalence merge)."""
    if max_step is not None:
        hist = node.get("belief_history")
        if isinstance(hist, list):
            for entry in hist:
                if isinstance(entry, dict) and int(entry.get("before_step") or 0) > max_step:
                    return str(entry.get("stance") or node.get("stance") or "possible")
    return str(node.get("stance") or "possible")


def belief_entities_as_of(node: dict[str, Any], max_step: int | None = None) -> list[str]:
    """Return the node's causal entities list as of `max_step` (before any post-`max_step` equivalence merge)."""
    if max_step is not None:
        hist = node.get("belief_history")
        if isinstance(hist, list):
            for entry in hist:
                if isinstance(entry, dict) and int(entry.get("before_step") or 0) > max_step:
                    if isinstance(entry.get("entities"), list):
                        return [str(x) for x in entry["entities"] if str(x).strip()]
                    break
    return [str(x) for x in (node.get("entities") or ()) if str(x).strip()]


def causal_independent_sources_count(
    node: dict[str, Any],
    *,
    max_step: int | None = None,
    evidence_table: dict[int, dict[str, Any]] | None = None,
) -> int:
    evs = causal_node_evidences(node, max_step=max_step, evidence_table=evidence_table)
    ext_docs = {
        source_doc_key(ev)
        for ev in evs
        if source_doc_key(ev).startswith(("doc:", "sid:"))
    }
    return len(ext_docs)


def extract_cjk_aware_terms(text: str) -> set[str]:
    """Tokenize ASCII words (>=3 chars), numeric values, and overlapping 2-char CJK bigrams."""
    s = str(text or "").lower()
    if not s:
        return set()
    _EN_STOP = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have", "had"}
    terms = {t for t in re.findall(r"[a-z0-9]{3,}|\d+(?:\.\d+)?%?", s) if t not in _EN_STOP}
    terms.update(extract_lossless_numeric_tokens(s))
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", s):
        if len(run) == 2:
            terms.add(run)
        else:
            for i in range(len(run) - 1):
                terms.add(run[i : i + 2])
    return terms


_SHARED_BGROUP_RE = re.compile(r"\[B\d+(?:[\s,，、;；\-–—~～]+B?\d+)*\]")
_SHARED_BGROUP_ELEM_RE = re.compile(r"B?(\d+)(?:\s*[-–—~～]\s*B?(\d+))?")
# Require explicit `[B<num>]` or `B<num>` with ASCII-alphanumeric right boundary so `[B1] -5%` is never corrupted while `如[B1]–B3所示` expands `[1, 2, 3]` (`P0-10`, `R4-P1-08`)!
_SHARED_BRANGE_CROSS_RE = re.compile(r"\[B(\d+)\]\s*[-–—~～]\s*(?:\[B(\d+)\]|B(\d+)(?![A-Za-z0-9]))")


def extract_belief_id_refs(text: str, valid_ids: set[int] | None = None) -> list[int]:
    """Shared belief citation parser across Organizer & Renderer supporting `[B1]`, `[B1, B2–B8]`, and `[B1]–[B3]` without span caps (`P0-R10`, `P0-10`)."""
    if not text:
        return []
    span_events: list[tuple[int, list[int]]] = []
    for gm in _SHARED_BGROUP_RE.finditer(text):
        grp_vals: list[int] = []
        for em in _SHARED_BGROUP_ELEM_RE.finditer(gm.group(0)):
            lo = int(em.group(1))
            hi_s = em.group(2)
            if hi_s is not None:
                hi = int(hi_s)
                if lo > hi:
                    lo, hi = hi, lo
                if valid_ids is not None:
                    grp_vals.extend(v for v in sorted(valid_ids) if lo <= v <= hi)
                elif hi - lo <= 512:
                    grp_vals.extend(range(lo, hi + 1))
            elif valid_ids is None or lo in valid_ids:
                grp_vals.append(lo)
        if grp_vals:
            span_events.append((gm.start(), grp_vals))
    for rm in _SHARED_BRANGE_CROSS_RE.finditer(text):
        lo = int(rm.group(1))
        hi = int(rm.group(2) or rm.group(3))
        if lo > hi:
            lo, hi = hi, lo
        if valid_ids is not None:
            expanded = [v for v in sorted(valid_ids) if lo <= v <= hi]
        elif hi - lo <= 512:
            expanded = list(range(lo, hi + 1))
        else:
            expanded = [lo, hi]
        if expanded:
            span_events.append((rm.start(), expanded))
    span_events.sort(key=lambda x: x[0])
    out: list[int] = []
    for _pos, vals in span_events:
        out.extend(vals)
    return list(dict.fromkeys(out))


_EXPLICIT_SPOINTER_CLEAN_RE = re.compile(
    r"(/sources/S(\d+)\.txt|\[S(\d+)\]|(?<=\bCached\s)S(\d+)\b|\bS(\d+)(?=\s+(?:preview_only|inspected\b|unread\b|phantom\b)))"
)
_SLIST_CONTEXT_RE = re.compile(
    r"(primary_doc:\s*)((?:S\d+\s*[,，;；]\s*)*S\d+)|(\()((?:S\d+\s*[,，;；]\s*)+S\d+)(\))"
)


def sanitize_phantom_belief_and_source_refs(
    text: str,
    valid_belief_ids: set[int],
    allowed_sids: set[str],
) -> str:
    """Strip hallucinated `[B999]` (including inside `[B1, B999]` or `[B1]–B999`) and explicit runtime source pointers (`S99`)
    without touching natural-language domain tokens like `S100`, `AWS S3`, `study arm S3`, or `vitamin B12` (`P2-R01`, `P0-R3-04`).
    """
    if not text:
        return ""

    def _clean_cross_range(rm: re.Match[str]) -> str:
        lo = int(rm.group(1))
        hi = int(rm.group(2) or rm.group(3))
        a, b = (lo, hi) if lo <= hi else (hi, lo)
        valid_in = [v for v in sorted(valid_belief_ids) if a <= v <= b]
        if not valid_in:
            return ""
        if len(valid_in) == (b - a + 1) and len(valid_in) >= 2:
            return f"[B{a}]–[B{b}]"
        return ", ".join(f"[B{v}]" for v in valid_in)

    cleaned = _SHARED_BRANGE_CROSS_RE.sub(_clean_cross_range, text)

    def _clean_bgroup(m: re.Match[str]) -> str:
        inner = m.group(0)[1:-1]
        kept_parts: list[str] = []
        for em in _SHARED_BGROUP_ELEM_RE.finditer(inner):
            lo = int(em.group(1))
            hi_s = em.group(2)
            if hi_s is not None:
                hi = int(hi_s)
                a, b = (lo, hi) if lo <= hi else (hi, lo)
                valid_in = [v for v in sorted(valid_belief_ids) if a <= v <= b]
                if len(valid_in) == (b - a + 1) and valid_in:
                    kept_parts.append(f"B{a}–B{b}")
                else:
                    kept_parts.extend(f"B{v}" for v in valid_in)
            elif lo in valid_belief_ids:
                kept_parts.append(f"B{lo}")
        return f"[{', '.join(kept_parts)}]" if kept_parts else ""

    cleaned = _SHARED_BGROUP_RE.sub(_clean_bgroup, cleaned)

    def _clean_slist(ml: re.Match[str]) -> str:
        if ml.group(1) is not None:
            kept_s = [s.strip() for s in re.split(r"[,，;；]\s*", ml.group(2)) if s.strip() in allowed_sids]
            return f"{ml.group(1)}{', '.join(kept_s)}" if kept_s else ""
        kept_p = [s.strip() for s in re.split(r"[,，;；]\s*", ml.group(4)) if s.strip() in allowed_sids]
        return f"({', '.join(kept_p)})" if kept_p else ""

    cleaned = _SLIST_CONTEXT_RE.sub(_clean_slist, cleaned)

    def _clean_spointer(ms: re.Match[str]) -> str:
        num = ms.group(2) or ms.group(3) or ms.group(4) or ms.group(5) or ""
        return ms.group(0) if f"S{num}" in allowed_sids else ""

    return _EXPLICIT_SPOINTER_CLEAN_RE.sub(_clean_spointer, cleaned)


_NEGATION_POLARITY_RE = re.compile(
    r"(?:并非|不存在|不含|不(?:适用|得|能|可|属于|包括|受|予|具备|成立|显著|支持|允许|构成|享受|享有|同|一致)|"
    r"未(?:获|见|显示|达到|纳入|适用|发现|能|规定|证实|观察到|检出)|"
    r"无(?:效|显著|豁免|权限|资格|差异|关|关联|需|法|权|证据|变化)|禁止|"
    r"\b(?:not|no|none|nothing|nobody|never|neither|nor|cannot|without|lacking|absent|"
    r"prohibited|forbidden|ineligible|invalid|void|excluded)\b|[A-Za-z]+n't\b|\bnon-[A-Za-z]{2,})",
    re.I,
)
_EXEMPTION_POLARITY_RE = re.compile(
    r"(?:免除|豁免|免税|免于|"
    r"\b(?:exempt(?:ed|ion|s)?|waived|immune|immunity)\b)",
    re.I,
)
_EXCLUSION_CLAUSE_RE = re.compile(
    r"(?:除外|除.{1,25}(?:外|以外|之外)|除非|惟.{1,20}除外|"
    r"\b(?:except(?:\s+for)?|unless|save\s+for|other\s+than)\b)",
    re.I,
)
_ONLY_RESTRICTION_CLAUSE_RE = re.compile(
    r"(?:仅限(?:于)?|只限(?:于)?|"
    r"\b(?:only\s+if|only\s+for|only\s+when|only\s+to|only\s+where|provided\s+that|subject\s+to)\b)",
    re.I,
)
_EXCEPTION_OR_RESTRICTION_CLAUSE_RE = re.compile(
    r"(?:除外|除.{1,25}(?:外|以外|之外)|除非|仅限(?:于)?|只限(?:于)?|惟.{1,20}除外|"
    r"\b(?:except(?:\s+for)?|unless|provided\s+that|save\s+for|only\s+if|only\s+for|only\s+when|only\s+to|only\s+where|subject\s+to|other\s+than)\b)",
    re.I,
)
_EXCEPTION_CIRCUMFIX_TARGET_RE = re.compile(
    r"(?:除(?:了)?(?P<cjk1>[^，,。；;！？!?\n]{1,25}?)(?:以外|之外|外)|惟(?P<cjk2>[^，,。；;！？!?\n]{1,20}?)除外)"
)
_EXCEPTION_MARKER_TOKEN_RE = re.compile(
    r"(?:除外|除非|仅限(?:于)?|只限(?:于)?|以外|之外|(?<=除)了|除(?=.{1,25}(?:外|以外|之外))|(?<=.{1})外|"
    r"\b(?:except(?:\s+for)?|unless|provided\s+that|save\s+for|only\s+if|only\s+for|only\s+when|only\s+to|only\s+where|subject\s+to|other\s+than)\b)",
    re.I,
)
_SENTENCE_OR_COMMA_SPLIT_RE = re.compile(
    r"(?:[，,。；;！？!?\n]+|"
    r"(?<!\bArt)(?<!\bAbs)(?<!\bNr)(?<!\bNo)(?<!\bVol)(?<!\bSec)(?<!\bCh)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bvs)"
    r"(?<=[A-Za-z0-9%”\"'\)])\.(?=\s|$)|"
    r"(?<=\S)\s+(?:but|while|whereas|though|although)\s+)",
    re.I,
)


_SUBCLAUSE_POLARITY_SPLIT_RE = re.compile(
    r"(?:[，,。；;！？!?\n]+|"
    r"(?<!\bArt)(?<!\bAbs)(?<!\bNr)(?<!\bNo)(?<!\bVol)(?<!\bSec)(?<!\bCh)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bvs)"
    r"(?<=[A-Za-z0-9%”\"'\)])\.(?=\s|$)|"
    r"(?<=\S)\s+(?:but|while|whereas|and|or|though|although)\s+)",
    re.I,
)
_AUX_VERB_AFTER_SUBJECT_A_RE = re.compile(
    r"^(?:is|are|was|were|has|have|had|can|could|may|might|must|shall|should|will|would|does|did|cannot|isn't|aren't|wasn't|weren't)\b",
    re.I,
)
_SHORT_EN_STOP_TOKENS = {
    "a", "an", "in", "on", "at", "to", "of", "or", "by", "as", "is", "be", "no", "it", "if", "so", "do", "up", "we", "he", "us", "am",
}


def _extract_polarity_clause_terms(clause_txt: str) -> tuple[set[str], set[str]]:
    """Extract content terms PLUS short 1-2 char subject identifiers (`A`, `B`) and mid-clause proper nouns (`Canada`, `France`) (`R4-P0-11`)."""
    terms = set(extract_cjk_aware_terms(clause_txt))
    anchor_ids: set[str] = set()
    stripped = str(clause_txt or "").strip()
    if not stripped:
        return terms, anchor_ids
    for m_sh in re.finditer(r"(?<![A-Za-z0-9])([A-Za-z0-9]{1,2})(?![A-Za-z0-9])", stripped):
        tok = m_sh.group(1)
        low_tok = tok.lower()
        tail_after = stripped[m_sh.end() :].lstrip()
        if low_tok == "a":
            # Capital `"A"` before an auxiliary/copula verb (`"A is not eligible"`) or mid-clause (`"Group A"`) is a subject identifier, not an article!
            if tok == "A" and (m_sh.start() > 0 or _AUX_VERB_AFTER_SUBJECT_A_RE.match(tail_after)):
                terms.add("id:a")
                anchor_ids.add("id:a")
        elif low_tok not in _SHORT_EN_STOP_TOKENS and (any(c.isupper() or c.isdigit() for c in tok) or len(tok) == 1):
            terms.add(f"id:{low_tok}")
            anchor_ids.add(f"id:{low_tok}")
    # Track capitalized ASCII proper nouns (`Canada` vs `France`) appearing after clause start
    first_word_end = 0
    m_fw = re.match(r"^\W*[A-Za-z0-9_-]+", stripped)
    if m_fw:
        first_word_end = m_fw.end()
    for m_cap in re.finditer(r"(?<![A-Za-z0-9])([A-Z][a-zA-Z0-9_-]{1,})(?![A-Za-z0-9])", stripped):
        if m_cap.start() >= first_word_end:
            anchor_ids.add(m_cap.group(1).lower())
    return terms, anchor_ids


def entity_present_in_text(ent: str, text: str) -> bool:
    """Case-insensitive boundary-safe entity / proper-noun presence check (`P0-11C`: `'York'` NEVER matches `'Yorkshire'`)."""
    ent_s = " ".join(str(ent or "").split()).strip()
    if len(ent_s) < 2 or not text:
        return False
    t_norm = " ".join(str(text).split())
    pat_parts = [re.escape(p) for p in ent_s.split() if p]
    if not pat_parts:
        return False
    body_pat = r"\s+".join(pat_parts)
    if ent_s[0].isascii() and ent_s[0].isalnum():
        body_pat = r"(?<![A-Za-z0-9])" + body_pat
    if ent_s[-1].isascii() and ent_s[-1].isalnum():
        body_pat = body_pat + r"(?![A-Za-z0-9])"
    return bool(re.search(body_pat, t_norm, re.I))


def has_unmatched_polarity_or_exception(src_text: str, tgt_text: str) -> bool:
    """Return True if `src_text` carries an explicit exception/restriction qualifier absent or retargeted in `tgt_text`,
    or if negation / exemption polarity differs globally OR flips subjects across sub-clauses (`P0-R09`, `P0-R12`, `P0-11`).
    """
    raw_s = str(src_text or "").strip()
    raw_t = str(tgt_text or "").strip()
    s = " ".join(raw_s.split())
    t = " ".join(raw_t.split())
    if not s or not t:
        return False
    s_has_excl = bool(_EXCLUSION_CLAUSE_RE.search(s))
    t_has_excl = bool(_EXCLUSION_CLAUSE_RE.search(t))
    s_has_only = bool(_ONLY_RESTRICTION_CLAUSE_RE.search(s))
    t_has_only = bool(_ONLY_RESTRICTION_CLAUSE_RE.search(t))
    # Distinguish exclusion (`except for A`) vs positive restriction (`only for A` — opposite scope direction, `R6-P0-14`!)
    if (s_has_excl and not t_has_excl) or (s_has_only and not t_has_only) or (s_has_excl != t_has_excl and (s_has_only or t_has_only)):
        return True
    s_has_ex = s_has_excl or s_has_only
    t_has_ex = t_has_excl or t_has_only
    s_has_neg = bool(_NEGATION_POLARITY_RE.search(s))
    t_has_neg = bool(_NEGATION_POLARITY_RE.search(t))
    if s_has_neg != t_has_neg:
        return True
    if bool(_EXEMPTION_POLARITY_RE.search(s)) != bool(_EXEMPTION_POLARITY_RE.search(t)):
        return True

    # Clause-scoped polarity, SVO argument-order, exemption-target, & coordinated restriction-target verification (`P0-11`, `R4-P0-11`, `R5-P0-15`, `R6-P0-14`)
    if _is_cjk_dominant_script(s) == _is_cjk_dominant_script(t):
        s_clauses = [" ".join(c.split()).strip() for c in _SUBCLAUSE_POLARITY_SPLIT_RE.split(raw_s) if c and c.strip()]
        t_clauses = [" ".join(c.split()).strip() for c in _SUBCLAUSE_POLARITY_SPLIT_RE.split(raw_t) if c and c.strip()]
        s_has_exemp = bool(_EXEMPTION_POLARITY_RE.search(s))
        t_has_exemp = bool(_EXEMPTION_POLARITY_RE.search(t))

        def _clauses_flip_subject(marker_re: re.Pattern[str]) -> bool:
            t_pos_parsed = [
                _extract_polarity_clause_terms(marker_re.sub(" ", tc))
                for tc in t_clauses
                if marker_re.search(tc)
            ]
            t_pos_terms = [pt[0] for pt in t_pos_parsed]
            t_pos_all = (set().union(*t_pos_terms) if t_pos_terms else set()) | {
                a for _, anc in t_pos_parsed for a in anc
            }
            t_opp_terms = [
                _extract_polarity_clause_terms(tc)[0]
                for tc in t_clauses
                if not marker_re.search(tc)
            ]
            # Track pre-marker (subject) vs post-marker (object/predicate) sides for SVO swap detection (`A must not pay B` vs `B must not pay A` — `R6-P0-14`)!
            t_lr_sides: list[tuple[set[str], set[str], set[str], set[str]]] = []
            for tc in t_clauses:
                tm_m = marker_re.search(tc)
                if tm_m:
                    tl_t, tl_a = _extract_polarity_clause_terms(tc[: tm_m.start()])
                    tr_t, tr_a = _extract_polarity_clause_terms(marker_re.sub(" ", tc[tm_m.end() :]))
                    t_lr_sides.append((tl_t, tl_a, tr_t, tr_a))
            for sc in s_clauses:
                sm_m = marker_re.search(sc)
                if not sm_m:
                    continue
                sc_terms, sc_anchors = _extract_polarity_clause_terms(marker_re.sub(" ", sc))
                if not sc_terms:
                    continue
                if sc_anchors and not (sc_anchors <= t_pos_all):
                    return True
                sl_t, sl_a = _extract_polarity_clause_terms(sc[: sm_m.start()])
                sr_t, sr_a = _extract_polarity_clause_terms(marker_re.sub(" ", sc[sm_m.end() :]))
                if sl_a and sr_a and (sl_a != sr_a):
                    if not any((sl_a <= tl_a) and (sr_a <= tr_a) for _tlt, tl_a, _trt, tr_a in t_lr_sides):
                        return True
                elif sl_t and sr_t and not (sl_t <= sr_t) and any(
                    ((sl_t - sr_t) <= tr_t) and ((sr_t - sl_t) <= tl_t) and not ((sl_t - sr_t) <= tl_t)
                    for tl_t, _tla, tr_t, _tra in t_lr_sides
                ):
                    return True
                best_cov = 0.0
                has_exact_or_superset = False
                for tnt in t_pos_terms:
                    if not tnt:
                        continue
                    cov = len(sc_terms & tnt) / len(sc_terms)
                    if cov > best_cov:
                        best_cov = cov
                    missing_sc = sc_terms - tnt
                    extra_tnt = tnt - sc_terms
                    if not missing_sc or (cov >= 0.85 and not (1 <= len(missing_sc) <= 4 and 1 <= len(extra_tnt) <= 4)):
                        has_exact_or_superset = True
                opp_cov = max((len(sc_terms & tat) / len(sc_terms) for tat in t_opp_terms if tat), default=0.0)
                if best_cov < 0.80 or not has_exact_or_superset or opp_cov > best_cov:
                    return True
            s_pos_terms = [
                _extract_polarity_clause_terms(marker_re.sub(" ", sc))[0]
                for sc in s_clauses
                if marker_re.search(sc)
            ]
            s_opp_terms = [
                _extract_polarity_clause_terms(sc)[0]
                for sc in s_clauses
                if not marker_re.search(sc)
            ]
            for tc in t_clauses:
                if not marker_re.search(tc):
                    continue
                tc_terms, _ = _extract_polarity_clause_terms(marker_re.sub(" ", tc))
                if not tc_terms:
                    continue
                s_pos_cov = max((len(tc_terms & snt) / len(tc_terms) for snt in s_pos_terms if snt), default=0.0)
                s_opp_cov = max((len(tc_terms & sat) / len(tc_terms) for sat in s_opp_terms if sat), default=0.0)
                if s_opp_cov >= 0.50 and s_opp_cov > s_pos_cov:
                    return True
            return False

        if s_has_neg and t_has_neg and _clauses_flip_subject(_NEGATION_POLARITY_RE):
            return True
        if s_has_exemp and t_has_exemp and _clauses_flip_subject(_EXEMPTION_POLARITY_RE):
            return True

        # Evaluate exception/restriction targets on sentence/comma clauses BEFORE splitting on `and`/`or`
        # so coordinated targets (`"All except A and B apply"` vs `"All except A and C apply"`) stay intact (`R6-P0-14`)!
        if s_has_ex and t_has_ex:
            s_sent_clauses = [" ".join(c.split()).strip() for c in _SENTENCE_OR_COMMA_SPLIT_RE.split(raw_s) if c and c.strip()]
            t_sent_clauses = [" ".join(c.split()).strip() for c in _SENTENCE_OR_COMMA_SPLIT_RE.split(raw_t) if c and c.strip()]
            for cls_re in (_EXCLUSION_CLAUSE_RE, _ONLY_RESTRICTION_CLAUSE_RE):
                t_ex_clauses = [tc for tc in t_sent_clauses if cls_re.search(tc)]
                if not t_ex_clauses:
                    continue
                t_ex_parsed = [
                    _extract_polarity_clause_terms(_EXCEPTION_MARKER_TOKEN_RE.sub(" ", tc))
                    for tc in t_ex_clauses
                ]
                t_ex_all_terms = (
                    set().union(*(pt[0] for pt in t_ex_parsed)) if t_ex_parsed else set()
                ) | {a for _, anc in t_ex_parsed for a in anc}
                for sc in s_sent_clauses:
                    m_ex = cls_re.search(sc)
                    if not m_ex:
                        continue
                    m_circ = _EXCEPTION_CIRCUMFIX_TARGET_RE.search(sc)
                    if m_circ:
                        focus_span = (m_circ.group("cjk1") or m_circ.group("cjk2") or "").strip()
                    else:
                        rhs_tail = sc[m_ex.end() :].strip()
                        lhs_head = sc[: m_ex.start()].strip()
                        focus_span = rhs_tail if len(rhs_tail) >= 1 else lhs_head
                    focus_terms, focus_anchors = _extract_polarity_clause_terms(focus_span)
                    if focus_anchors and not (focus_anchors <= t_ex_all_terms):
                        return True
                    if focus_terms:
                        req_cov = 1.0 if len(focus_terms) <= 4 else 0.75
                        if (len(focus_terms & t_ex_all_terms) / len(focus_terms)) < req_cov:
                            return True
                    clause_terms, clause_anchors = _extract_polarity_clause_terms(_EXCEPTION_MARKER_TOKEN_RE.sub(" ", sc))
                    if clause_anchors and not (clause_anchors <= t_ex_all_terms):
                        return True
                    if clause_terms:
                        req_c_cov = 1.0 if len(clause_terms) <= 4 else 0.75
                        if (len(clause_terms & t_ex_all_terms) / len(clause_terms)) < req_c_cov:
                            return True
    return False


def merge_evidence_metas(
    target_evs: list[dict[str, Any]],
    new_evs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for ev in [*target_evs, *new_evs]:
        if not isinstance(ev, dict):
            continue
        ev_clean = dict(ev)
        if "url" in ev_clean:
            ev_clean["url"] = sanitize_citation_url(str(ev_clean.get("url") or ""))
        if ev_clean.get("source_id"):
            steps = ev_clean.get("locator_steps") or {}
            locs = [ev_clean.get("locator"), *(ev_clean.get("locators") or ())]
            locs = list(dict.fromkeys(loc for loc in locs if loc))[:2]
            if locs:
                ev_clean["locators"] = locs
                ev_clean["locator_steps"] = {loc: steps.get(loc, ev_clean.get("step") or 0) for loc in locs}
        base_k = source_doc_key(ev_clean) or f"anon:{len(order)}"
        is_comp = bool(ev_clean.get("kind") == "local_computation" or ev_clean.get("is_computed"))
        k = f"computed:{base_k}" if is_comp else base_k
        if k not in by_key:
            by_key[k] = ev_clean
            order.append(k)
        else:
            cur = by_key[k]
            if not cur.get("source_id") and ev_clean.get("source_id"):
                merged = dict(ev_clean)
                merged.setdefault("first_step", cur.get("step"))
                by_key[k] = merged
            elif cur.get("source_id") == ev_clean.get("source_id") and ev_clean.get("locators"):
                times = cur.setdefault("locator_steps", {})
                for loc, step in ev_clean["locator_steps"].items():
                    if len(times) < 2:
                        times.setdefault(loc, step)
                cur["locators"] = list(times)
    merged_list = [by_key[k] for k in order]
    has_real = any(ev.get("source_id") or ev.get("url") or ev.get("kind") == "local_computation" for ev in merged_list)
    if has_real:
        merged_list = [
            ev for ev in merged_list
            if ev.get("source_id") or ev.get("url") or ev.get("kind") == "local_computation"
        ]
    return merged_list


def causal_replay_node(
    node: dict[str, Any], step: int, evidence: dict[int, dict[str, Any]], absorbed: set[int],
) -> dict[str, Any]:
    """Reconstruct a mutable builder node without importing later merges into replay."""
    out = copy.deepcopy(node)
    out["evidence_ids"] = [eid for eid in node.get("evidence_ids", ()) if eid in evidence]
    if node.get("extraction_method") == "rule_tool_call":
        return out
    out["belief"] = belief_text_as_of(node, step)
    out["stance"] = belief_stance_as_of(node, step)
    out["entities"] = belief_entities_as_of(node, step)
    history = [
        entry for entry in out.get("belief_history", ())
        if int(entry.get("before_step") or 0) <= step
    ]
    if history:
        out["belief_history"] = history
    else:
        out.pop("belief_history", None)
    out["merged_from"] = [nid for nid in out.get("merged_from", ()) if nid in absorbed]
    out["last_updated_step"] = max(
        int(node.get("created_step") or node.get("step") or 0),
        max((int(entry["before_step"]) for entry in history), default=0),
    )
    # The display list may already have replaced a snippet by a later primary source.
    records = causal_node_evidences(node, max_step=step, evidence_table=evidence)
    metas = merge_evidence_metas([], [
        {k: v for k, v in ev.items() if k not in {"id", "node_type"}} for ev in records
    ])
    out["evidences_meta"] = metas
    if node.get("role") == "tool":
        out["source_id"] = next((ev["source_id"] for ev in records if ev.get("source_id")), "")
        source = next((ev for ev in records if ev.get("url")), {})
        out["source_url"] = source.get("url", "")
        out["source_host"] = source_host(source)
    return out


def waterfill_tool_outputs(
    texts: list[str],
    *,
    total_budget: int,
    min_each: int = 4_000,
) -> list[str]:
    if not texts:
        return []
    if total_budget <= 0:
        return ["" for _ in texts]
    total_len = sum(len(t) for t in texts)
    if total_len <= total_budget:
        return list(texts)
    n = len(texts)
    # Never allow `min_each` or fixed floor to exceed `total_budget // n` (`P1-08A`)!
    strict_share = max(0, total_budget // max(1, n))
    per_floor = min(strict_share, max(0, min_each))
    caps = [len(t) for t in texts]
    lo, hi = per_floor, max(per_floor, max(caps))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(c, mid) for c in caps) <= total_budget:
            lo = mid
        else:
            hi = mid - 1
    out: list[str] = []
    short_marker = " [...trunc...]"
    for t in texts:
        if len(t) <= lo:
            out.append(t)
        elif lo <= len(short_marker) + 4:
            out.append(t[: max(0, lo)])
        elif lo < 220:
            keep_h = max(1, lo - len(short_marker))
            out.append((t[:keep_h] + short_marker)[:lo])
        else:
            omitted_est = max(1, len(t) - lo)
            mid_marker = f"\n[... truncated {omitted_est} chars ...]\n"
            avail_body = max(32, lo - len(mid_marker))
            head = max(16, int(avail_body * 0.70))
            tail = max(16, avail_body - head)
            piece = f"{t[:head].rstrip()}{mid_marker}{t[-tail:].lstrip()}"
            out.append(piece[:lo] if len(piece) > lo else piece)
    return out


def fit_step_tool_outputs_to_window(
    texts: list[str],
    *,
    wire_overhead_tokens: int,
    context_limit_tokens: int = 57_344,
    reserve_output_tokens: int = 8_192,
) -> list[str]:
    """Pass raw step tool outputs 100% untruncated unless the single step alone would overflow the physical input window."""
    if not texts:
        return []
    from agent_core.tokens import estimate_text_tokens

    total_ctx = max(65_536, context_limit_tokens) if context_limit_tokens > 58_000 else 65_536
    eff_input_limit = min(
        context_limit_tokens if context_limit_tokens <= 58_000 else (total_ctx - reserve_output_tokens),
        max(4_096, total_ctx - reserve_output_tokens),
    )
    available_tokens = max(0, eff_input_limit - wire_overhead_tokens - 512)
    if available_tokens <= 0:
        return ["" for _ in texts]
    tok_counts = [max(1, estimate_text_tokens(t)) for t in texts]
    total_toks = sum(tok_counts)
    if total_toks <= available_tokens:
        return list(texts)

    total_chars = sum(len(t) for t in texts)
    avg_chars_per_tok = max(1.0, total_chars / max(1, total_toks))
    physical_char_budget = max(0, int(available_tokens * avg_chars_per_tok * 0.92))
    fitted = waterfill_tool_outputs(
        texts,
        total_budget=physical_char_budget,
        min_each=min(4_000, max(0, physical_char_budget // max(1, len(texts)))),
    )
    while sum(estimate_text_tokens(t) for t in fitted) > available_tokens and physical_char_budget > 0:
        next_b = int(physical_char_budget * 0.75)
        physical_char_budget = next_b if next_b < physical_char_budget else (physical_char_budget - 1)
        fitted = waterfill_tool_outputs(
            texts,
            total_budget=physical_char_budget,
            min_each=min(4_000, max(0, physical_char_budget // max(1, len(texts)))),
        )
    return fitted


_META_EMPTY_BELIEF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:无[:：]|none[:：])\s*(?:该工具调用|this tool call)", re.I),
    re.compile(r"超出单轮工具调用上限而跳过|tool call skipped:\s*exceeded", re.I),
    re.compile(r"(?:文本乱码严重|乱码严重|garbled text).{0,30}(?:无法可靠提取|无法提取)", re.I),
    re.compile(r"(?:没有返回可用(?:研究|文本)?证据|未返回可用(?:研究|文本)?证据|没有提供.{0,50}可用(?:研究|文本)?证据|未提供.{0,50}可用(?:研究|文本)?证据)", re.I),
    re.compile(r"\b(?:does not provide|provided no|returned no) usable (?:evidence|text evidence|article information|findings)\b", re.I),
)
_CONTRASTIVE_OR_FINDING_GUARD_RE = re.compile(
    r"(?:但|然而|不过|却|而另一|\bhowever\b|\bbut\b|\bwhereas\b|\balthough\b|"
    r"[-−+]?\d+(?:\.\d+)?%|\bp\s*[<=>]\s*0?\.\d|(?:a?OR|IRR|HR|RR|SMD|MD)\s*[=:≈]|"
    r"\d{4}年\d{1,2}月|\d{4}年(?:\d{1,2}月)?\d{1,2}日|\b\d{4}-\d{2}-\d{2}\b|"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b|"
    r"\d+(?:\.\d+)?\s*(?:万亿|亿|万)?(?:元|美元|欧元|例|人|mg|kg|g|mL|ml|mm|cm|km)\b|"
    r"(?:生效|裁定|判决|废止|豁免|禁止|显著降低|显著提高|显著减少|显著增加))",
    re.I,
)
_PURE_DIAGNOSTIC_SUBCLAUSE_RE = re.compile(
    r"(?:无法(?:可靠)?提取|无法识别|未包含(?:可用)?正文|没有返回可用|未返回可用|没有提供.{0,30}可用|未提供.{0,30}可用|"
    r"文本乱码|乱码严重|超出单轮工具调用上限|tool call skipped|garbled text|cannot reliably extract|"
    r"(?:does not|did not|provided no|returned no)\s+provide|no usable (?:evidence|findings|text))",
    re.I,
)

_EN_UNIT_WORDS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS_WORDS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_SCALE_WORDS: dict[str, int] = {
    "hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000, "trillion": 1_000_000_000_000,
}
_EN_ALL_NUM_TOKENS = set(_EN_UNIT_WORDS) | set(_EN_TENS_WORDS) | set(_EN_SCALE_WORDS)
_EN_NUM_PHRASE_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:"
    + "|".join(sorted(_EN_ALL_NUM_TOKENS, key=len, reverse=True))
    + r")(?:[\s\-]+(?:and[\s\-]+)?(?:"
    + "|".join(sorted(_EN_ALL_NUM_TOKENS, key=len, reverse=True))
    + r"))*)(?![A-Za-z0-9])",
    re.I,
)
_ROMAN_VALS: dict[str, str] = {
    "I": "1", "II": "2", "III": "3", "IV": "4", "V": "5",
    "VI": "6", "VII": "7", "VIII": "8", "IX": "9", "X": "10",
    "XI": "11", "XII": "12", "XIII": "13", "XIV": "14", "XV": "15",
    "XVI": "16", "XVII": "17", "XVIII": "18", "XIX": "19", "XX": "20",
}
_ROMAN_CTX_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])(?:Chapter|Article|Part|Section|Volume|Vol\.?)\s+(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|XX)(?![A-Za-z0-9])"
    r"|\(\s*(XV|XVI|XVII|XVIII|ES-I|ES-II)\s*\))",
)
_CN_DIGIT_MAP: dict[str, int] = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_SCALE_MAP: dict[str, int] = {"十": 10, "百": 100, "千": 1_000, "万": 10_000}
_CN_STRUCT_NUM_RE = re.compile(
    r"(?:第([零〇一二两三四五六七八九十百千万]{1,7})[章节条款段卷部分类品次]|"
    r"卷([零〇一二两三四五六七八九十百千]{1,6})|"
    r"([二两三四五六七八九十百千]{1,5})(?:种|类|家|身|项|卷|章|条|款|篇|部))"
)
_SIGNED_NEG_NUM_RE = re.compile(r"(?<![0-9A-Za-z])(?<![0-9]\s)[-−](\d+(?:\.\d+)?)")
_SIGNED_POS_NUM_RE = re.compile(r"(?<![0-9A-Za-z])\+(\d+(?:\.\d+)?)")
_PREFIX_CURRENCY_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9])([-−+]?)[ \t]*(US\$|HK\$|NT\$|CA?\$|AU?\$|S\$|\$|€|£|¥)[ \t]*([-−+]?)[ \t]*((?:(?<!\d)\.\d+|\d+(?:\.\d+)?))"
)
_NUM_WITH_UNIT_RE = re.compile(
    r"(?<![0-9A-Za-z])((?:(?<!\d)\.\d+|\d+(?:\.\d+)?))[ \t]*"
    r"("
    r"(?:%|‰|°C(?![A-Za-z])|°F(?![A-Za-z]))|"
    r"(?:percent|pct|percentage\s+points?|kelvins?|K|"
    r"μg|ug|mg|Mg|kg|g|ml|mL|ML|L|nm|μm|mm|Mm|cm|km|m|ms|Ms|μs|ns|s|min|hr|h|"
    r"GHz|MHz|mHz|kHz|Hz|Gbps|Mbps|kbps|bps|GB|MB|KB|TB|MW|kW|mW|W|MV|kV|mV|V|MA|kA|mA|A|MPa|kPa|mPa|Pa|dB|kcal|mmol|Mmol|mol|"
    r"trillion|billion|million|thousand|USD|RMB|CNY|EUR|GBP|JPY|HKD|dollars?|euros?|pounds?)(?![A-Za-z])|"
    r"(?:万亿元人民币|万亿元|万亿美元|万亿欧元|万亿港元|万亿日元|万亿英镑|万亿(?!元)|"
    r"亿元人民币|亿美元|亿欧元|亿港元|亿日元|亿英镑|亿元|亿人|亿(?!元)|"
    r"万元人民币|万美元|万欧元|万港元|万日元|万英镑|万元|万人|万(?!元)|"
    r"元人民币|人民币|美元|欧元|英镑|日元|港元|百分点|倍|人|例|元)"
    r")",
    re.I,
)
_CASE_SENSITIVE_SI_UNITS = {
    "mg", "Mg", "mW", "MW", "mL", "ML", "L", "MB", "Mb", "GB", "Gb", "KB", "kB", "kb", "TB", "Tb",
    "MHz", "mHz", "GHz", "kHz", "ms", "Ms", "mm", "Mm", "mV", "MV", "mA", "MA", "mPa", "MPa", "mmol", "Mmol",
    "°C", "°F", "K",
}
_PAREN_SUBCLAUSE_RE = re.compile(r"\(\s*([a-z]|i{1,3}|iv|vi{0,3}|ix)\s*\)")
_ACRONYM_STOPWORDS = {
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII", "XV", "XVI", "XVII",
    "AM", "PM", "AD", "BC", "CE", "BCE", "ET", "AL", "OR", "IN", "ON", "AT", "BY", "TO", "OF", "AS", "IS", "IT", "AN", "NO", "US", "UK", "UN",
}
# Pure ASCII alphanumeric boundaries supporting both letter-leading (CABAC, QoE, DoFP+, x264) and digit-leading (7a, 1b, 5G, 3GPP, 5-HT) identifiers
_ASCII_TECH_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*)(?:-[A-Za-z0-9]+)*\+?(?![A-Za-z0-9])"
)
_POINTER_ID_RE = re.compile(r"^[BSLR]\d+$")
# STRICTLY CASE-SENSITIVE unit/ordinal filter so uppercase `5G` (5th-gen wireless) is NEVER mistaken for lowercase `5g` (5 grams) (`P2-R01`)!
_PURE_NUM_UNIT_OR_ORDINAL_CS_RE = re.compile(
    r"^\d+(?:st|nd|rd|th|s|ug|mg|kg|g|ml|mL|L|nm|um|mm|cm|km|m|ms|us|ns|min|hr|h|"
    r"GHz|MHz|kHz|Hz|Gbps|Mbps|kbps|bps|GB|MB|KB|TB|MW|kW|mW|W|dB|kcal|mmol|mol|x|fold)$"
)


def _parse_en_num_phrase(phrase: str) -> str | None:
    raw_toks = [t for t in re.split(r"[\s\-]+", phrase.lower().strip()) if t]
    if not raw_toks:
        return None
    # Allow "and" ONLY immediately after a scale word ("one hundred and twenty"), never summing "two and three" into 5 (`P2-R01`)!
    toks: list[str] = []
    for idx, tk in enumerate(raw_toks):
        if tk == "and":
            if idx == 0 or raw_toks[idx - 1] not in _EN_SCALE_WORDS:
                return None
            continue
        toks.append(tk)
    if not toks:
        return None
    if len(toks) == 1 and toks[0] == "one":
        return None
    total = 0
    current = 0
    matched = False
    prev_kind = ""
    has_hundred_in_group = False
    last_major_scale: int | None = None
    for tok in toks:
        if tok in _EN_UNIT_WORDS:
            if prev_kind == "unit":
                return None
            current += _EN_UNIT_WORDS[tok]
            prev_kind = "unit"
            matched = True
        elif tok in _EN_TENS_WORDS:
            if prev_kind in {"unit", "tens"}:
                return None
            current += _EN_TENS_WORDS[tok]
            prev_kind = "tens"
            matched = True
        elif tok == "hundred":
            # Reject repeated `"hundred"` within the same scale group (`"one hundred and two hundred"` -> split on `and`, NEVER `10200` — `R5-P0-14`)!
            if has_hundred_in_group:
                return None
            current = max(1, current) * 100
            has_hundred_in_group = True
            prev_kind = "scale"
            matched = True
        elif tok in {"thousand", "million", "billion", "trillion"}:
            scale = _EN_SCALE_WORDS[tok]
            if last_major_scale is not None and scale >= last_major_scale:
                return None
            last_major_scale = scale
            has_hundred_in_group = False
            total += max(1, current) * scale
            current = 0
            prev_kind = "scale"
            matched = True
        else:
            return None
    val = total + current
    if not matched or val < 0:
        return None
    return str(val)


def _parse_cn_numeral(s: str) -> str | None:
    if not s:
        return None
    total = 0
    section = 0
    num = 0
    has_any = False
    for ch in s:
        if ch in _CN_DIGIT_MAP:
            num = _CN_DIGIT_MAP[ch]
            has_any = True
        elif ch in _CN_SCALE_MAP:
            scale = _CN_SCALE_MAP[ch]
            has_any = True
            if scale == 10_000:
                section = (section + (num if num else (1 if section == 0 else 0))) * scale
                total += section
                section = 0
                num = 0
            else:
                digit = num if num > 0 else 1
                section += digit * scale
                num = 0
        else:
            return None
    val = total + section + num
    return str(val) if (has_any and val > 0) else None


def _norm_num_str(num_s: str) -> str:
    if "." in num_s:
        int_p, dec_p = num_s.split(".", 1)
        return f"{int_p.lstrip('0') or '0'}.{dec_p}"
    return num_s.lstrip("0") or "0"


def _detect_unary_sign(norm_txt: str, num_start: int, *, has_unit_after: bool = False) -> str:
    """Return `'-'` or `'+'` if `norm_txt[num_start]` is preceded by a genuine unary sign (including `'In 2025 − 5%'` vs `'+ 5%'`, excluding year/number ranges `'2020 - 2024'` — `R5-P0-14`, `R6-P0-13`)."""
    if num_start <= 0:
        return ""
    s_ch = norm_txt[num_start - 1]
    if s_ch in "-−+":
        prev_ch = norm_txt[num_start - 2] if num_start >= 2 else ""
        if prev_ch and prev_ch.isascii() and prev_ch.isalnum():
            return ""
        if prev_ch and prev_ch in "-−+":
            return ""
        return "-" if s_ch in "-−" else "+"
    m_sp = re.search(r"([-−+])[ \t]+$", norm_txt[:num_start])
    if m_sp:
        sig_c = m_sp.group(1)
        if sig_c == "+":
            return "+"
        before_sig = norm_txt[: m_sp.start()].rstrip(" \t")
        if not before_sig:
            return "-"
        last_b = before_sig[-1]
        if not last_b.isdigit() and last_b not in "%‰)]}-−+":
            return "-"
        # Distinguish post-year signed deltas (`"In 2025 − 5%"`) from numeric ranges (`"2020 - 2024"` / `"10% - 20%"`) (`R6-P0-13`)!
        if has_unit_after and re.search(r"(?:^|[\s,;(（])(?:19|20)\d{2}$", before_sig):
            return "-"
    return ""


def extract_lossless_numeric_tokens(text: str) -> set[str]:
    """Extract sign-bound and unit-bound numeric tokens (distinguishing `.5%` vs `5%`, `50％` vs `50`, `$500` vs `€500`, `$-5` vs `€-5`, `8.7亿元人民币` vs `8.7万亿元人民币`, `5 °C` vs `5 °F`, `0.5mg` vs `0.5Mg` — `R5-P0-14`, `R6-P0-13`)."""
    txt = str(text or "")
    if not txt:
        return set()
    norm = (
        txt.replace("％", "%")
        .replace("＋", "+")
        .replace("－", "-")
        .replace("℃", "°C")
        .replace("℉", "°F")
        .replace("＄", "$")
    )
    norm = re.sub(r"(?<=\d),(?=\d{3}(?![0-9]))", "", norm)
    out: set[str] = set()
    unit_num_spans: set[tuple[int, int]] = set()
    span_signs: dict[tuple[int, int], str] = {}
    for cm_p in _PREFIX_CURRENCY_NUM_RE.finditer(norm):
        sp_key = (cm_p.start(4), cm_p.end(4))
        unit_num_spans.add(sp_key)
        raw_s1, c_sym_raw, raw_s2, raw_num_c = cm_p.group(1), cm_p.group(2), cm_p.group(3), cm_p.group(4)
        eff_sig = raw_s2 or raw_s1
        if eff_sig in {"-", "−"}:
            sign_p = "-"
        elif eff_sig == "+":
            sign_p = "+"
        else:
            sign_p = _detect_unary_sign(norm, cm_p.start(2), has_unit_after=True)
        span_signs[sp_key] = sign_p
        n_val = _norm_num_str(raw_num_c)
        c_sym = c_sym_raw.upper()
        out.add(f"{sign_p}{n_val}")
        # A leading currency and trailing magnitude qualify the same number.
        scale = re.match(r"[ \t]*(trillion|billion|million|thousand)(?![A-Za-z])|[ \t]*(万亿|亿|万)",
                         norm[cm_p.end(4):], re.I)
        magnitude = scale.group(0).strip().lower() if scale else ""
        out.add(f"{sign_p}{n_val}curr:{c_sym}{magnitude}")
    for um in _NUM_WITH_UNIT_RE.finditer(norm):
        sp_key = (um.start(1), um.end(1))
        if sp_key in unit_num_spans:
            continue
        unit_num_spans.add(sp_key)
        sign_p = _detect_unary_sign(norm, um.start(1), has_unit_after=True)
        span_signs[sp_key] = sign_p
        n_val = _norm_num_str(um.group(1))
        raw_u = um.group(2).strip()
        low_u = " ".join(raw_u.lower().split())
        if low_u in {"percent", "pct"}:
            u_norm = "%"
        elif low_u.startswith("percentage point") or low_u == "百分点":
            u_norm = "pp"
        elif low_u in {"trillion", "billion", "million", "thousand"}:
            currency = re.match(r"[ \t]*(USD|RMB|CNY|EUR|GBP|JPY|HKD|dollars?|euros?|pounds?)(?![A-Za-z])",
                                norm[um.end():], re.I)
            u_norm = low_u + (":" + currency.group(1).lower() if currency else "")
        elif low_u in {"万亿元人民币"}:
            u_norm = "万亿元"
        elif low_u in {"亿元人民币"}:
            u_norm = "亿元"
        elif low_u in {"万元人民币"}:
            u_norm = "万元"
        elif low_u in {"元人民币"}:
            u_norm = "元"
        elif raw_u == "μg":
            u_norm = "ug"
        elif raw_u == "μs":
            u_norm = "us"
        elif raw_u == "μm":
            u_norm = "um"
        elif raw_u in _CASE_SENSITIVE_SI_UNITS:
            u_norm = raw_u
        elif low_u in {"°c"}:
            u_norm = "°C"
        elif low_u in {"°f"}:
            u_norm = "°F"
        else:
            u_norm = low_u
        out.add(f"{sign_p}{n_val}")
        out.add(f"{sign_p}{n_val}{u_norm}")
    for nm in re.finditer(r"(?:(?<!\d)\.\d+|\d+(?:\.\d+)?)", norm):
        sp_key = (nm.start(), nm.end())
        sign_p = span_signs.get(sp_key) if sp_key in span_signs else _detect_unary_sign(norm, nm.start(), has_unit_after=False)
        n_val = _norm_num_str(nm.group(0))
        out.add(f"{sign_p}{n_val}")
        if sp_key not in unit_num_spans:
            out.add(f"bare:{sign_p}{n_val}")
    for m in _EN_NUM_PHRASE_RE.finditer(norm):
        raw_phrase = m.group(1)
        parsed_en = _parse_en_num_phrase(raw_phrase)
        has_pct_suffix = bool(re.match(r"\s+(?:percent|pct)\b", norm[m.end() :], re.I))
        if parsed_en is None and raw_phrase.strip().lower() == "one" and has_pct_suffix:
            parsed_en = "1"
        if parsed_en is not None:
            out.add(parsed_en)
            if has_pct_suffix:
                out.add(f"{parsed_en}%")
            else:
                out.add(f"bare:{parsed_en}")
        else:
            # Fallback for parallel English numeral phrases like `"one and two documents"` / `"zero and two documents"` (`P0-09B`, `R4-P0-10B`)
            sub_chunks = [sp.strip() for sp in re.split(r"\band\b", raw_phrase, flags=re.I) if sp.strip()]
            is_parallel_coord = len(sub_chunks) >= 2
            for idx_sc, sc_txt in enumerate(sub_chunks):
                sub_val = _parse_en_num_phrase(sc_txt)
                if sub_val is None and is_parallel_coord and sc_txt.lower() in {"zero", "one"}:
                    sub_val = str(_EN_UNIT_WORDS[sc_txt.lower()])
                if sub_val is not None:
                    out.add(sub_val)
                    if has_pct_suffix and idx_sc == len(sub_chunks) - 1:
                        out.add(f"{sub_val}%")
                    else:
                        out.add(f"bare:{sub_val}")
                else:
                    for w_tok in re.split(r"[\s\-]+", sc_txt.lower()):
                        if w_tok in _EN_UNIT_WORDS and (is_parallel_coord or w_tok != "one"):
                            sv = str(_EN_UNIT_WORDS[w_tok])
                            out.add(sv)
                            out.add(f"bare:{sv}")
                        elif w_tok in _EN_TENS_WORDS:
                            sv = str(_EN_TENS_WORDS[w_tok])
                            out.add(sv)
                            out.add(f"bare:{sv}")
                        elif w_tok in _EN_SCALE_WORDS:
                            sv = str(_EN_SCALE_WORDS[w_tok])
                            out.add(sv)
                            out.add(f"bare:{sv}")
    for rm in _ROMAN_CTX_RE.finditer(norm):
        tok = rm.group(1) or rm.group(2) or ""
        if tok in _ROMAN_VALS:
            out.add(_ROMAN_VALS[tok])
        elif tok:
            out.add(tok.lower())
    for cm in _CN_STRUCT_NUM_RE.finditer(norm):
        cn_s = cm.group(1) or cm.group(2) or cm.group(3) or ""
        parsed = _parse_cn_numeral(cn_s)
        if parsed:
            out.add(parsed)
    return out


_LOSSLESS_QUOTED_SPAN_RE = re.compile(r"“([^”]{2,64})”|\"([^\"]{2,64})\"|《([^》]{2,64})》|「([^」]{2,64})」")
_LOSSLESS_LATIN_PROPER_PHRASE_RE = re.compile(
    r"(?<![A-Za-z])([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]{2,}(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]{2,})+)(?![A-Za-z])"
)


def _is_cjk_dominant_script(s: str) -> bool:
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    asc = sum(1 for ch in s if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    return cjk * 2 >= max(1, asc)


def is_lossless_proposition_cover(
    src_text: str,
    src_entities: list[str] | tuple[str, ...] | None,
    tgt_text: str,
    tgt_entities: list[str] | tuple[str, ...] | None = None,
    *,
    check_nums_and_acronyms: bool = True,
    check_entities_and_polarity: bool = True,
    check_lexical_overlap: bool = False,
) -> bool:
    """Unified deterministic lossless proposition guard shared across Equivalence Merge and Layer-2 Supersession (`P0-R08`, `P0-R11`, `P0-R12`, `P0-R3-04`)."""
    del tgt_entities  # Never allow `combined_entities` metadata to mask an entity/quote erased from `tgt_text` (`P0-R3-04.1`)!
    s_txt = " ".join(str(src_text or "").split()).strip()
    t_txt = " ".join(str(tgt_text or "").split()).strip()
    if not s_txt or not t_txt:
        return False
    same_script = _is_cjk_dominant_script(s_txt) == _is_cjk_dominant_script(t_txt)
    s_nums = extract_lossless_numeric_tokens(s_txt)
    s_acrs = extract_lossless_acronyms(s_txt)
    if check_nums_and_acronyms:
        if not (s_nums <= extract_lossless_numeric_tokens(t_txt)):
            return False
        if same_script and not (s_acrs <= extract_lossless_acronyms(t_txt)):
            return False
    if check_entities_and_polarity:
        # Pass uncollapsed `src_text` / `tgt_text` so `\n` and `.` sentence boundaries stay intact (`R4-P0-11`)!
        if has_unmatched_polarity_or_exception(str(src_text or ""), str(tgt_text or "")):
            return False
        # Cross-script & same-script quoted spans, named entities, and multi-word Latin proper names MUST survive in visible `tgt_text` with boundary safety (`P0-R3-04.1`, `P0-11C`)!
        for qm in _LOSSLESS_QUOTED_SPAN_RE.finditer(s_txt):
            q_tok = (qm.group(1) or qm.group(2) or qm.group(3) or qm.group(4) or "").strip()
            if 2 <= len(q_tok) <= 64 and not entity_present_in_text(q_tok, t_txt):
                return False
        for ent in src_entities or ():
            ent_s = " ".join(str(ent or "").split()).strip()
            if len(ent_s) < 2 or not entity_present_in_text(ent_s, s_txt):
                continue
            if not entity_present_in_text(ent_s, t_txt):
                return False
        for pm in _LOSSLESS_LATIN_PROPER_PHRASE_RE.finditer(s_txt):
            phrase_s = " ".join(pm.group(1).split())
            if not entity_present_in_text(phrase_s, t_txt):
                return False
    if check_lexical_overlap and same_script:
        s_terms = extract_cjk_aware_terms(s_txt)
        t_terms = extract_cjk_aware_terms(t_txt)
        min_cov = 0.45 if (s_nums or s_acrs) else 0.55
        if s_terms and (len(s_terms & t_terms) / len(s_terms)) < min_cov:
            return False
    return True


def extract_lossless_acronyms(text: str) -> set[str]:
    """Domain-general ASCII boundary technical acronym & mixed-case/alphanumeric identifier extractor (zero domain wordlists)."""
    txt = str(text or "")
    if not txt:
        return set()
    out: set[str] = set()
    for m in _ASCII_TECH_CANDIDATE_RE.finditer(txt):
        raw = m.group(0)
        has_plus = raw.endswith("+")
        core = raw[:-1] if has_plus else raw
        compact = core.replace("-", "")
        if len(compact) < 2 or len(compact) > 24:
            continue
        # Only ignore `[B12]` / `[R9]` / `/sources/S3` runtime pointers when bracketed or path-prefixed, preserving `vitamin B12` & `S100` (`P2-R01`)!
        if _POINTER_ID_RE.fullmatch(compact):
            is_bracket_ptr = m.start() > 0 and txt[m.start() - 1] == "["
            is_path_ptr = m.start() >= 9 and txt[m.start() - 9 : m.start()] == "/sources/"
            if is_bracket_ptr or is_path_ptr:
                continue
        upper_compact = compact.upper()
        if upper_compact in _ACRONYM_STOPWORDS and not has_plus:
            continue
        if compact[0].isdigit() and not has_plus and _PURE_NUM_UNIT_OR_ORDINAL_CS_RE.fullmatch(compact):
            continue
        n_upper = sum(1 for ch in compact if ch.isupper())
        has_internal_upper = any(ch.isupper() for ch in compact[1:])
        has_alpha = any(ch.isalpha() for ch in compact)
        has_digit = any(ch.isdigit() for ch in compact)
        # Accept: (1) >=2 uppercase letters (all-caps or mixed-case like CABAC, QoE, DoFP+, GreenABR, macOS, mRNA);
        # or (2) internal uppercase after leading lowercase (iOS, pH, eGFR);
        # or (3) mixed letter+digit technical code (x264, H265, A3C, GPT4, COVID19).
        if n_upper >= 2 or has_internal_upper or (has_alpha and has_digit):
            out.add(upper_compact + ("+" if has_plus else ""))
    # Preserve parenthesized statutory sub-clause designators like `(a)` vs `(b)` or `(i)` vs `(ii)` (`P0-R3-04.3`)
    for m_sc in _PAREN_SUBCLAUSE_RE.finditer(txt):
        out.add(f"SUBCLAUSE:({m_sc.group(1)})")
    return out


_SENTENCE_SPLIT_RE = re.compile(r"(?:[。！？!?；;\n]+|(?<=[A-Za-z0-9%”\"\)])\.\s+(?=[A-Z\u4e00-\u9fff]))")


def is_meta_empty_non_belief(text: str) -> bool:
    """True ONLY when EVERY non-empty sentence and comma sub-clause in `text` (preserving `\n` boundaries!) is purely a tool-failure / no-evidence diagnostic (`P0-R13A`, `P0-12A`, `R4-P0-12`)."""
    raw_txt = str(text or "").strip()
    if not raw_txt:
        return True
    if _CONTRASTIVE_OR_FINDING_GUARD_RE.search(raw_txt):
        return False
    # Split BEFORE collapsing `\n` whitespace so multi-line beliefs never merge into a single clause (`P0-12A`)!
    clauses = [" ".join(c.split()).strip() for c in _SENTENCE_SPLIT_RE.split(raw_txt) if c and c.strip()]
    if not clauses:
        return True
    for cl in clauses:
        if _CONTRASTIVE_OR_FINDING_GUARD_RE.search(cl):
            return False
        if not any(pat.search(cl) for pat in _META_EMPTY_BELIEF_PATTERNS):
            return False
        # Verify comma-separated sub-clauses so `"该摘要未提供可用证据，法院裁定合同无效。"` is never discarded (`R4-P0-12`)!
        sub_parts = [" ".join(sp.split()).strip() for sp in re.split(r"[，,；;]+", cl) if sp and sp.strip()]
        if len(sub_parts) >= 2:
            for sp in sub_parts:
                if _CONTRASTIVE_OR_FINDING_GUARD_RE.search(sp):
                    return False
                if not (
                    any(pat.search(sp) for pat in _META_EMPTY_BELIEF_PATTERNS)
                    or _PURE_DIAGNOSTIC_SUBCLAUSE_RE.search(sp)
                ):
                    return False
    return True


def _has_substantive_web_search_result(seg_txt: str) -> bool:
    """True when a `web_search` output or sub-block contains real ranked hits, `## Direct Answer`, or `## Knowledge Graph:` (`R6-P0-18`)."""
    if not seg_txt:
        return False
    if _SEARCH_ITEM_RE.search(seg_txt):
        return True
    return bool(re.search(r"(?m)^##\s+(?:Direct Answer\b|Knowledge Graph:)", seg_txt))


_SOURCE_ERROR_LINE = re.compile(
    r"^[ \t]*(?:URL:[ \t]*https?://\S+[ \t]*\r?\n[ \t]*)?"
    r"(?:Error:|\[BLOCKED\]|Fetch unavailable\b|(?:Fetch|Search) budget exhausted\b|"
    r"HTTP\s*[45]\d\d\b|403\s+Forbidden\b|404\s+Not Found\b)[^\n]*",
    re.I | re.M,
)


_FETCH_DIAGNOSTIC = re.compile(
    r"\[BLOCKED\][^\r\n]*|Fetch unavailable[ \t]*\([^\r\n]*\)\.?|Fetch budget exhausted\b[^\r\n]*|"
    r"URL:[ \t]*https?://\S+[ \t]*\r?\n[ \t]*(?:HTTP[ \t]*[45]\d\d\b|403 Forbidden|404 Not Found)[^\r\n]*|"
    r"(?P<generic>Error:[^\r\n]+)",
    re.I,
)
_BLANK_LINE = re.compile(r"\n[ \t]*\r?\n")
_FETCH_PREVIEW_META = re.compile(
    r"; [^\r\n]*\r?\nRead-only Python file: /sources/(?P<sid>S\d+)\.txt\r?\n\r?\n"
)
_FETCH_PREVIEW_TRUNCATED = re.compile(r"\n\[Preview truncated, not the cached source\.[^\n]*\](?=\n\n|\Z)")


def _fetch_preview_end(raw: str, header: re.Match[str]) -> int:
    """Skip the known SourceStore.preview payload when scanning for sibling boundaries."""
    meta = _FETCH_PREVIEW_META.match(raw, header.end())
    if not meta or meta["sid"] != header["sid"] or not header["chars"]:
        return header.end()
    end = meta.end() + int(header["chars"])
    # The full cached size of a truncated preview can land on a later item's boundary.
    marker = _FETCH_PREVIEW_TRUNCATED.search(raw, meta.end())
    if marker and marker.start() < end:
        return marker.end()
    if end == len(raw) or raw.startswith("\n\n", end):
        return end
    return header.end()


def _expected_fetch_count(args: dict[str, Any]) -> int | None:
    urls = args.get("url")
    if isinstance(urls, list):
        return len(urls[:20])  # web_fetch executes exactly this slice, including repeated URLs.
    return 1 if isinstance(urls, str) else None


def _fetch_item_starts(
    raw: str, headers: list[re.Match[str]], expected_count: int | None,
) -> dict[int, re.Match[str] | None]:
    """Reserve positions for headers before looking for missing, headerless fetch results."""
    # A document can itself quote a Source header or an exact fetch diagnostic.
    # Reserve its payload before counting headers or splitting blank-line sections.
    boundaries = []
    protected_end = 0
    for header in headers:
        if header.start() < protected_end:
            continue
        protected_end = _fetch_preview_end(raw, header)
        boundaries.append((header, protected_end))
        if expected_count == 1:
            break
    starts: dict[int, re.Match[str] | None] = {}
    missing = None if expected_count is None else max(0, expected_count - len(boundaries))
    diagnostics: list[int] = []
    generic_errors: list[int] = []
    body_start = scan_start = 0
    for header, preview_end in [*boundaries, (None, len(raw))]:
        stop = header.start() if header else len(raw)
        if header:
            starts[stop] = header
        if not header and missing == 0:
            break
        # Each gap is the preceding page body followed by zero or more complete
        # diagnostics. A diagnostic in the same paragraph as an echoed header
        # invalidates that header but does not consume an additional position.
        errors = list(_SOURCE_ERROR_LINE.finditer(raw, scan_start, stop))
        for error in reversed(errors):
            pos = error.start()
            if header and stop == header.start() and not _BLANK_LINE.search(raw, pos, stop):
                del starts[stop]
                starts[pos] = None
                stop = pos
                continue
            if missing == 0 or raw[error.end():stop].strip():
                break
            if body_start and not raw[body_start:pos].strip():
                break  # The error is the body of the preceding header.
            previous_line = raw.rfind("\n", 0, max(0, pos - 1)) + 1
            if raw[previous_line:pos].strip():
                break
            # Bare HTTP status prose is never a sibling result. Generic Error:
            # lines inside a page require a known missing slot and a complete
            # diagnostic suffix, after accounting for the tool's own formats.
            diagnostic = _FETCH_DIAGNOSTIC.fullmatch(error.group().strip())
            if not body_start or (diagnostic and diagnostic.group("generic") is None):
                diagnostics.append(pos)
            elif diagnostic and missing is not None:
                generic_errors.append(pos)
            else:
                break
            stop = pos
        if header:
            body_start = header.end()
            scan_start = preview_end
    for pos in (diagnostics + generic_errors)[:missing]:
        starts[pos] = None
    return starts


def _source_output_items(
    tool_name: str, raw_output: str, is_error: bool = False, *, expected_count: int | None = None,
) -> list[tuple[re.Match[str] | None, str]]:
    """Keep each fetch position. A failed item has no usable header and retains its diagnostic."""
    if not raw_output:
        return []
    headers = list(_SOURCE_HEADER_RE.finditer(raw_output))
    if tool_name == "web_fetch":
        if expected_count == 1 and _SOURCE_ERROR_LINE.match(raw_output.lstrip()):
            return [(None, raw_output)]
        starts = _fetch_item_starts(raw_output, headers, expected_count)
    else:
        if not headers:
            return []
        if _SOURCE_ERROR_LINE.match(raw_output.lstrip()):
            # Cached reads are single calls. Blank lines cannot start a successful sibling.
            return [(None, raw_output)]
        starts = {header.start(): header for header in headers}

    rejected = is_error or bool(re.match(r"^\s*\[tool call (?:skipped|not executed)\]", raw_output, re.I))
    items: list[tuple[re.Match[str] | None, str]] = []
    offsets = sorted(starts)
    for i, start in enumerate(offsets):
        stop = offsets[i + 1] if i + 1 < len(offsets) else len(raw_output)
        header = starts[start]
        if header is not None and not rejected:
            body = raw_output[header.end():stop]
            stripped = body.lstrip()
            if stripped and not _SOURCE_ERROR_LINE.match(stripped):
                items.append((header, body))
                continue
        items.append((None, raw_output[start:stop]))
    return items


def _extract_verified_source_headers(
    tool_name: str,
    raw_output: str,
    is_error: bool = False,
    *,
    expected_count: int | None = None,
) -> list[tuple[re.Match[str], str]]:
    items = _source_output_items(tool_name, raw_output, is_error, expected_count=expected_count)
    return [(m, body) for m, body in items if m is not None]


def detect_tool_failure(
    tool_name: str, output_text: str, is_error: bool = False, *, expected_count: int | None = None,
) -> str | None:
    txt = (output_text or "").strip()
    if not txt:
        return "empty_output" if is_error else None
    head = txt[:800]
    if re.match(r"^\s*\[tool call (?:skipped|not executed)\]", head, re.I):
        return "tool_skipped"
    # Only treat `Source ID: S#` as succeeded when at least one verified non-error `S#` body exists (`R6-P0-11`)!
    verified_hdrs = _extract_verified_source_headers(tool_name, output_text, is_error, expected_count=expected_count)
    if verified_hdrs:
        if tool_name == "find_in_source" and re.search(
            r"^No results found\b|^0 matching lines\b|\b0 matching lines;|No matching text in this page of cached-source matches\.",
            head,
            re.I | re.M,
        ):
            return "empty_result"
        return None
    if tool_name in {"web_fetch", "read_source", "find_in_source"} and _SOURCE_HEADER_RE.search(txt):
        # A rejected header must not fall through to success merely because its
        # error body exceeds the generic HTTP diagnostic preview.
        body = _SOURCE_HEADER_RE.sub("", txt).strip()
        for pat, label in _FAILURE_PATTERNS:
            if pat.search(body):
                return label
        return "tool_error" if body else "empty_output"
    has_valid_search_hit = tool_name == "web_search" and _has_substantive_web_search_result(txt)
    if (
        tool_name == "web_search"
        and not has_valid_search_hit
        and re.search(r"All \d+ results were from low-value domains\b", head, re.I)
    ):
        return "empty_result"
    for pat, label in _FAILURE_PATTERNS:
        if label == "empty_result":
            if tool_name not in {"web_search", "find_in_source"}:
                continue
            if has_valid_search_hit:
                continue
        if label == "blocked_source" and has_valid_search_hit:
            continue
        if label in {"http_403", "http_404"} and not is_error and len(txt) > 1200:
            # Long non-error body is real content discussing HTTP codes, not an upstream fetch error stub
            continue
        if pat.search(head[:600]) or (not verified_hdrs and _SOURCE_HEADER_RE.search(head) and pat.search(head)):
            return label
    # Check STDERR tail of `run_python_code` / `bash` when stdout exceeded 600 chars before crashing (`P1-R3-06.2`)
    if tool_name in {"run_python_code", "bash"} and "--- STDERR ---" in txt:
        stderr_tail = txt.split("--- STDERR ---", 1)[1]
        if re.search(r"Traceback \(most recent call last\):|\b[A-Za-z]+Error:", stderr_tail):
            return "execution_error"
    if is_error:
        return "tool_error"
    return None


def _search_result_blocks(raw: str) -> list[tuple[re.Match[str], str]]:
    matches = list(_SEARCH_ITEM_RE.finditer(raw))
    blocks = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        # Batch queries can restart at [1], or have a direct answer before [1].
        boundary = re.search(
            r"(?m)^(?:## (?:Query:|Direct Answer|Knowledge Graph|Search Results)|No results found|"
            r"\[BLOCKED\]|Search budget exhausted|Error:)", raw[match.end():end],
        )
        if boundary:
            end = match.end() + boundary.start()
        blocks.append((match, raw[match.start():end].rstrip("\r\n")))
    return blocks


def evidence_subresult(raw: str, ev: dict[str, Any]) -> tuple[str, int]:
    """Return the original, unmodified result block and its offset in the tool output."""
    sid = ev.get("source_id")
    tool = ev.get("tool_name")
    if (
        sid and tool not in ("run_python_code", "bash")
        and ev.get("kind") != "local_computation" and _SOURCE_HEADER_RE.search(raw)
    ):
        items = _extract_verified_source_headers(
            tool or "web_fetch", raw, expected_count=ev.get("fetch_count"),
        )
        for header, body in items:
            if header["sid"].upper() == sid:
                end = header.end() + len(body)
                if end < len(raw) and raw.endswith("\n\n", 0, end):
                    end -= 2  # delimiter between batch items
                return raw[header.start():end], header.start()
        return "", 0  # Never substitute a sibling for an absent document.
    if ev.get("rank") is not None and not sid:
        results = _search_result_blocks(raw)
        for match, block in results:
            if int(match["rank"]) != ev["rank"]:
                continue
            if ev.get("url") and sanitize_citation_url(match["url"]) != ev["url"]:
                continue
            if ev.get("result_start") is not None and match.start() != ev["result_start"]:
                continue
            return block, match.start()
        if results:
            return "", 0
    return raw, 0


class _SourceLine(NamedTuple):
    number: int
    column: int
    start: int
    end: int


_READ_PREFIX = re.compile(r"^L(\d+)(?:@(\d+))?:[ \t]?", re.M)
_FIND_PREFIX = re.compile(r"^L(\d+) column (\d+)(?: \[[^\r\n]*\])?:[ \t]?", re.M)
_PREVIEW_FILE = re.compile(r"^Read-only Python file: /sources/S\d+\.txt\r?\n(?:\r?\n)?", re.M)


def _source_lines(block: str, tool: str) -> list[_SourceLine]:
    """Map only displayed source text to line/column and block-relative half-open spans."""
    lines = []
    if not tool:
        # Older evidence records have no tool name.
        if "Cached text (1-based lines" in block or _READ_PREFIX.search(block):
            tool = "read_source"
        elif _FIND_PREFIX.search(block):
            tool = "find_in_source"
        else:
            tool = "web_fetch"
    if tool in ("read_source", "find_in_source"):
        prefix = _READ_PREFIX if tool == "read_source" else _FIND_PREFIX
        for m in prefix.finditer(block):
            col = int(m[2] or 0)
            if tool == "find_in_source":
                col = max(0, col - 160)
            end = block.find("\n", m.end())
            end = len(block) if end < 0 else end
            if end > m.end() and block[end - 1] == "\r":
                end -= 1
            lines.append(_SourceLine(int(m[1]), col, m.end(), end))
    elif tool == "web_fetch" and (header := _SOURCE_HEADER_RE.match(block)):
        file_line = _PREVIEW_FILE.search(block, header.end())
        if not file_line:
            # A legacy summary without the preview boundary is not proof of line 1.
            return []
        start = file_line.end()
        footer = _FETCH_PREVIEW_TRUNCATED.search(block, start)
        end = footer.start() if footer and not block[footer.end():].strip() else len(block)
        text = block[start:end]
        for number, line in enumerate(text.splitlines(keepends=True), 1):
            size = len(line.splitlines()[0])
            lines.append(_SourceLine(number, 0, start, start + size))
            start += len(line)
    return lines


_SpanMap = dict[str, list[tuple[int, int, int]]]
_FINE_READ_SOURCE_MAX_CHARS = 10_000


def _span_map_chars(spans: _SpanMap) -> int:
    return sum(max(0, b - a) for entries in spans.values() for _, a, b in entries)


def merge_source_spans(*maps: _SpanMap) -> _SpanMap:
    """Canonical union of half-open intervals. JSON round trips can turn tuples into lists."""
    grouped: _SpanMap = defaultdict(list)
    for spans in maps:
        for sid, entries in spans.items():
            grouped[sid].extend(entries)
    result: _SpanMap = {}
    for sid, entries in grouped.items():
        merged = []
        for n, a, b in sorted(tuple(entry) for entry in entries):
            if a >= b:
                continue
            if merged and merged[-1][0] == n and a <= merged[-1][2]:
                merged[-1] = (n, merged[-1][1], max(b, merged[-1][2]))
            else:
                merged.append((n, a, b))
        if merged:
            result[sid] = merged
    return result


def _visible_ranges(raw: str, sent: str) -> list[tuple[int, int]]:
    """Map waterfill and final wire cuts to the retained head/tail of the original."""
    if raw == sent:
        return [(0, len(raw))]
    pieces = re.split(r"\n\[\.\.\. truncated \d+ chars \.\.\.\]\n| \[\.\.\.trunc\.\.\.\]|\n\[\.\.\.trunc\.\.\.\]\n", sent)
    visible = []
    if pieces[0] and raw.startswith(pieces[0]):
        visible.append((0, len(pieces[0])))
    if len(pieces) > 1 and pieces[-1] and raw.endswith(pieces[-1]):
        visible.append((len(raw) - len(pieces[-1]), len(raw)))
    return visible


def _returned_spans(call: dict[str, Any], raw: str, visible: list[tuple[int, int]]) -> _SpanMap:
    """Intersect raw source lines with exactly the character ranges sent for extraction."""
    tool = call.get("name")
    args = call.get("arguments") or {}
    spans: _SpanMap = defaultdict(list)
    if tool not in ("web_fetch", "read_source", "find_in_source"):
        return {}
    blocks = []
    for header, body in _extract_verified_source_headers(tool, raw, expected_count=_expected_fetch_count(args)):
        blocks.append((header["sid"].upper(), header.start(), header[0] + body))
    if not blocks and tool != "web_fetch" and args.get("source_id") and not _SOURCE_HEADER_RE.search(raw):
        blocks.append((str(args["source_id"]).strip().upper(), 0, raw))
    for sid, base, block in blocks:
        for line in _source_lines(block, tool):
            start = base + line.start
            for left, right in visible:
                a, b = max(start, left), min(base + line.end, right)
                if a < b:
                    spans[sid].append((line.number, line.column + a - start, line.column + b - start))
    return merge_source_spans(spans)


def _duplicate_source_read(
    call: dict[str, Any], raw: str, committed: _SpanMap, committed_fine: _SpanMap | None = None,
) -> str | None:
    if call.get("name") != "read_source":
        return None
    returned = _returned_spans(call, raw, [(0, len(raw))])
    if len(returned) != 1:
        return None
    sid = next(iter(returned))
    if str((call.get("arguments") or {}).get("source_id", sid)).strip().upper() != sid:
        return None
    ret_chars = _span_map_chars(returned)
    if ret_chars <= 0:
        return None
    # A broad sweep cannot certify that a focused passage was extracted in detail.
    ref_map = (committed_fine if ret_chars <= _FINE_READ_SOURCE_MAX_CHARS else committed) or {}
    if sid not in ref_map:
        return None
    previous = {sid: ref_map[sid]}
    return sid if merge_source_spans(previous, returned) == previous else None


def _fallback_anchor(text: str, belief: str, entities: list[str]) -> tuple[int | None, int | None, str]:
    """Prefer exact distinctive text over an approximate match to a paraphrased claim."""
    quotes = re.findall(r'“([^”]+)”|"([^"]+)"|「([^」]+)」', belief)
    phrases = [s for group in quotes for s in group if s]
    tokens = re.findall(r"[\u3400-\u9fff]{3,}|\d+(?:[.,]\d+)*%?|[^\W\d_]{4,}", belief)
    for candidates in (phrases, [belief, *entities], tokens):
        for term in sorted(dict.fromkeys(candidates), key=len, reverse=True):
            term = term.strip()
            if len(term) < 2:
                continue
            match = re.search(r"\s+".join(re.escape(word) for word in term.split()), text, re.I)
            if match:
                return match.start(), match.end(), "exact" if match[0] == term else "normalized"
    # Long unsegmented Chinese clauses may differ at either end.
    for token in tokens:
        if len(token) >= 5 and "\u3400" <= token[0] <= "\u9fff":
            for i in range(len(token) - 3):
                pos = text.find(token[i:i + 4])
                if pos >= 0:
                    return pos, pos + 4, "exact"
    return None, None, "not_found"


def locate_belief_anchor(
    block: str, base: int, ev: dict[str, Any], quote: str, belief: str, entities: list[str],
) -> dict[str, Any]:
    """Match in source text, then map both endpoints back to the unmodified tool output."""
    tool = ev.get("tool_name", "")
    lines = _source_lines(block, tool) if ev.get("source_id") else []
    missing = {"quote": "", "char_start": None, "char_end": None, "match_kind": "not_found"}
    if lines:
        if tool != "web_fetch":
            quote = _FIND_PREFIX.sub("", _READ_PREFIX.sub("", quote))
        text = "\n".join(block[line.start:line.end] for line in lines)
    elif tool in ("read_source", "find_in_source") and _PREVIEW_FILE.search(block):
        # A cached-source header with no returned lines is not a passage.
        return missing
    else:
        text = block
    start, end, kind = locate_excerpt(quote.strip()[:240], text)
    if start is None:
        start, end, kind = _fallback_anchor(text, belief, entities)
    if start is None or end is None:
        return missing

    # A bounded fuzzy hit may itself exceed the quote cap. Don't stop on
    # an artificial line separator, which has no source column.
    end = start + len(text[start:min(end, start + 240)].rstrip())
    result: dict[str, Any] = {"quote": " ".join(text[start:end].splitlines()), "match_kind": kind}
    if lines:
        cursor = 0
        is_find = tool == "find_in_source" or (not tool and _FIND_PREFIX.search(block))
        previous = None
        for line in lines:
            stop = cursor + line.end - line.start
            # Search results are independent excerpts in relevance order. A gap
            # in numbered read_source lines also cannot be quoted as continuous.
            if previous is not None and (is_find or line.number != previous + 1 or line.column):
                return missing
            if cursor <= start < stop:
                result.update(line_start=line.number, col_start=line.column + start - cursor)
                raw_start = line.start + start - cursor
            if "line_start" in result:
                previous = line.number
            if cursor < end <= stop:
                result["line_end"] = line.number
                raw_end = line.start + end - cursor
                break
            cursor = stop + 1
        if "line_start" not in result or "line_end" not in result:
            return missing
        first, last, col = result["line_start"], result["line_end"], result["col_start"]
        result["locator"] = (f"L{first}@{col}" if col >= 80 else
                             f"L{first}-L{last}" if last > first else f"L{first}")
        start, end = raw_start, raw_end
    result.update(char_start=base + start, char_end=base + end)
    return result


def resolve_provenance_deterministic(
    call_meta: dict[str, Any],
    raw_output: str,
    source_rank: Any,
    cited_source_id: Any,
    source_registry: dict[str, dict[str, Any]],
    *,
    belief_text: str = "",
) -> dict[str, Any]:
    tname = str(call_meta.get("name") or "")
    args = call_meta.get("arguments")
    if isinstance(args, str):
        with contextlib.suppress(ValueError):
            args = json.loads(args)
    if not isinstance(args, dict):
        args = {}

    # 3 first: Code / bash execution ALWAYS preserves `local_computation` (`is_computed=True`) while optionally linking referenced `S#`!
    if tname in {"run_python_code", "bash"}:
        code_txt = str(args.get("code") or args.get("command") or "")
        referenced_sids = set(_CODE_SID_RE.findall(code_txt)) | set(_CODE_SID_RE.findall(raw_output))
        csid = str(cited_source_id or "").strip().upper()
        chosen_sid = csid if csid in referenced_sids else (next(iter(referenced_sids)) if len(referenced_sids) == 1 else "")
        if chosen_sid and chosen_sid in source_registry:
            reg = source_registry[chosen_sid]
            url = reg.get("url", "")
            return {
                "kind": "local_computation",
                "is_computed": True,
                "source_id": chosen_sid,
                "url": url,
                "title": reg.get("title", ""),
                "tag": f"[computed from {chosen_sid} {url}]" if url else f"[computed from {chosen_sid}]",
            }
        return {"kind": "local_computation", "is_computed": True, "source_id": None, "url": "", "title": "", "tag": "[local_computation]"}

    # 1. Cached primary source (`web_fetch`, `read_source`, `find_in_source`), using ONLY verified non-error `Source ID: S#` segments (`R6-P0-11`)!
    fetch = tname == "web_fetch"
    expected_count = _expected_fetch_count(args) if fetch else None
    items = _source_output_items(tname, raw_output, expected_count=expected_count)
    verified_hdr_pairs = [(m, body) for m, body in items if m is not None]
    hdr_matches = [hm for hm, _sb in verified_hdr_pairs]
    sid_arg = str(args.get("source_id") or "").strip().upper()
    csid_norm = str(cited_source_id or "").strip().upper()
    rejected = {"kind": "tool_output", "source_id": None, "url": "", "title": "", "tag": "", "rejected_source": True}
    incomplete = expected_count is not None and len(items) != expected_count
    mixed = fetch and (incomplete or len(items) != len(hdr_matches))
    if fetch and items and not hdr_matches:
        return rejected
    if hdr_matches:
        chosen_m = None
        if fetch and source_rank is not None:
            if incomplete or type(source_rank) is not int or not 1 <= source_rank <= len(items):
                return rejected
            chosen_m = items[source_rank - 1][0]
            if chosen_m is None or (csid_norm and chosen_m.group("sid").upper() != csid_norm):
                return rejected
        elif fetch and csid_norm:
            chosen_m = next((m for m in hdr_matches if m.group("sid").upper() == csid_norm), None)
            if chosen_m is None:
                return rejected
        elif len(hdr_matches) == 1 and not mixed:
            chosen_m = hdr_matches[0]
        else:
            if csid_norm:
                chosen_m = next((m for m in hdr_matches if m.group("sid").upper() == csid_norm), None)
            if chosen_m is None and type(source_rank) is int and 1 <= source_rank <= len(hdr_matches):
                chosen_m = hdr_matches[source_rank - 1]
            if chosen_m is None and belief_text:
                # Numeric-consistency + CJK-bigram/ASCII lexical overlap disambiguation across batch sub-results (`P1-R05`)
                b_tokens = extract_cjk_aware_terms(belief_text)
                b_nums = extract_lossless_numeric_tokens(belief_text)
                scored_hdrs: list[tuple[int, int, Any]] = []
                # A rejected sibling can win or tie the existing disambiguation test,
                # but is never itself a source. Filtering it before comparing biases the survivor.
                for hm, body in items if mixed else verified_hdr_pairs:
                    seg_slice = hm.group(0) + "\n" + body if hm is not None else body
                    seg_terms = extract_cjk_aware_terms(seg_slice)
                    seg_nums = extract_lossless_numeric_tokens(seg_slice)
                    num_ok = 1 if (not b_nums or b_nums <= seg_nums) else 0
                    overlap = len(b_tokens & seg_terms)
                    scored_hdrs.append((num_ok, overlap, hm))
                scored_hdrs.sort(key=lambda x: (x[0], x[1]), reverse=True)
                if (
                    scored_hdrs[0][0] == 1
                    and (len(scored_hdrs) == 1 or scored_hdrs[0][:2] > scored_hdrs[1][:2])
                    and scored_hdrs[0][1] > 0
                ):
                    chosen_m = scored_hdrs[0][2]
        if chosen_m is not None:
            sid = chosen_m.group("sid").upper()
            url = chosen_m.group("url").strip()
            title = (chosen_m.group("title") or "").strip()
            if not source_registry or sid in source_registry:
                return {
                    "kind": "cached_source",
                    "source_id": sid,
                    "url": url,
                    "title": title,
                    "tag": f"[{sid} {url}]",
                }
        if mixed:
            return rejected
        return {"kind": "tool_output", "source_id": None, "url": "", "title": "", "tag": ""}

    if sid_arg and sid_arg in source_registry and detect_tool_failure(tname, raw_output, False) is None:
        reg = source_registry[sid_arg]
        url = reg.get("url", "")
        return {
            "kind": "cached_source",
            "source_id": sid_arg,
            "url": url,
            "title": reg.get("title", ""),
            "tag": f"[{sid_arg} {url}]" if url else f"[{sid_arg}]",
        }
    if tname == "web_fetch" and isinstance(args.get("url"), str) and args["url"].strip():
        u = args["url"].strip()
        return {"kind": "fetched_url", "source_id": None, "url": u, "title": "", "tag": f"[{u}]"}

    # 2. Numbered search snippet (`web_search`), supporting multi-query batch `q=[...]` without overwriting same rank!
    if "search" in tname:
        results = _search_result_blocks(raw_output)
        by_rank_multi: dict[int, list[tuple[str, str, str, int]]] = defaultdict(list)
        for m, seg_txt in results:
            t_str = (m.group("title") or m.group("title_pt") or "").strip()
            by_rank_multi[int(m.group("rank"))].append(
                (t_str, sanitize_citation_url(m.group("url").strip()), seg_txt, m.start())
            )
        rk = source_rank if type(source_rank) is int else None
        cands = by_rank_multi.get(rk, []) if rk is not None else []
        if len(cands) == 1:
            title, url, _seg, _pos = cands[0]
            return {
                "kind": "search_snippet",
                "source_id": None,
                "rank": rk,
                "title": title,
                "url": url,
                "tag": f"[{url}]" if url else "",
            }
        if len(cands) > 1 and belief_text:
            b_tokens = extract_cjk_aware_terms(belief_text)
            b_nums = extract_lossless_numeric_tokens(belief_text)
            scored_c = sorted(
                [
                    (
                        1 if (not b_nums or b_nums <= extract_lossless_numeric_tokens(seg)) else 0,
                        len(b_tokens & extract_cjk_aware_terms(seg)),
                        title,
                        url,
                        pos,
                    )
                    for title, url, seg, pos in cands
                ],
                key=lambda x: (x[0], x[1]),
                reverse=True,
            )
            if (
                scored_c[0][0] == 1
                and (scored_c[0][0], scored_c[0][1]) > (scored_c[1][0], scored_c[1][1])
                and scored_c[0][1] > 0
            ):
                _, _, title, url, pos = scored_c[0]
                return {
                    "kind": "search_snippet",
                    "result_start": pos,
                    "source_id": None,
                    "rank": rk,
                    "title": title,
                    "url": url,
                    "tag": f"[{url}]" if url else "",
                }
        if len(results) == 1:
            only_m = results[0][0]
            only_rk = int(only_m.group("rank"))
            title = (only_m.group("title") or only_m.group("title_pt") or "").strip()
            url = sanitize_citation_url(only_m.group("url").strip())
            return {
                "kind": "search_snippet",
                "source_id": None,
                "rank": only_rk,
                "title": title,
                "url": url,
                "tag": f"[{url}]" if url else "",
            }
        return {"kind": "search_snippet", "source_id": None, "url": "", "title": "", "tag": ""}

    return {"kind": "tool_output", "source_id": None, "url": "", "title": "", "tag": ""}


def _strip_encrypted_content_from_wire(wire_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in wire_msgs:
        if m.get("role") != "assistant" or not isinstance(m.get("content"), list):
            cleaned.append(m)
            continue
        new_blocks = []
        for b in m["content"]:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "reasoning":
                if b.get("summary"):
                    nb = {k: v for k, v in b.items() if k != "encrypted_content"}
                    new_blocks.append(nb)
            else:
                new_blocks.append(b)
        cleaned.append({**m, "content": new_blocks})
    return cleaned


def _flatten_wire_for_chat_completions(wire_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fallback serializer for non-Responses-API endpoints (e.g. local Qwen vLLM)."""
    out: list[dict[str, Any]] = []
    for m in wire_msgs:
        role = m.get("role") or "user"
        content = m.get("content")
        if role == "system":
            out.append({"role": "system", "content": str(content or "")})
        elif role == "user":
            out.append({"role": "user", "content": str(content or "")})
        elif role == "assistant":
            if isinstance(content, list):
                parts = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "reasoning":
                        s_txts = [
                            s.get("text", "")
                            for s in (b.get("summary") or [])
                            if isinstance(s, dict) and s.get("text")
                        ]
                        if s_txts:
                            parts.append("<thinking>\n" + "\n".join(s_txts) + "\n</thinking>")
                    elif bt == "text" and b.get("text"):
                        parts.append(str(b["text"]))
                    elif bt == "function_call":
                        parts.append(f"[tool_call {b.get('name')}({b.get('arguments')})]")
                out.append({"role": "user", "content": "[Assistant Turn]\n" + "\n".join(parts)})
            else:
                out.append({"role": "user", "content": f"[Assistant Turn]\n{content}"})
        elif role == "tool":
            out.append({"role": "user", "content": f"[Tool Output {m.get('tool_call_id','')}]\n{content}"})
    return out


def call_responses_text(
    client: Any,
    model: str,
    wire_msgs: list[dict[str, Any]],
    *,
    effort: str = "low",
    max_output_tokens: int = 4096,
    usage_label: str = "belief_v2",
    retries: int = 3,
    parse_json: bool = False,
    json_validator: Any = None,
    total_context_tokens: int = 65_536,
    allow_input_trim: bool = True,
    sent_tool_contents: dict[str, str] | None = None,
) -> Any:
    """Call OpenAI Responses API (with native encrypted_content support, billing & fallback) and return text or JSON."""
    use_chat_fallback = "qwen" in (model or "").casefold() or not hasattr(client, "responses")
    from agent_core.tokens import estimate_text_tokens

    def _est_wire_msgs_tok(msgs_in: list[dict[str, Any]]) -> int:
        tot = 0
        ec_tok = 0
        no_ec_copy: list[dict[str, Any]] = []
        for m in msgs_in:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if isinstance(c, list):
                nb_list: list[dict[str, Any]] = []
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "reasoning":
                        ec = str(b.get("encrypted_content") or "")
                        s_txt = " ".join(str(s.get("text") or "") for s in (b.get("summary") or ()) if isinstance(s, dict))
                        r_cost = max(len(ec) // 6, estimate_text_tokens(s_txt))
                        tot += r_cost
                        ec_tok += r_cost
                        # Preserve `id` and all non-`encrypted_content` fields serialized by `_to_responses_input` (`R6-P1-03`)!
                        nb_list.append({k_b: v_b for k_b, v_b in b.items() if k_b != "encrypted_content"})
                    else:
                        tot += estimate_text_tokens(json.dumps(b, ensure_ascii=False))
                        nb_list.append(b)
                no_ec_copy.append({**m, "content": nb_list})
            else:
                tot += estimate_text_tokens(str(c or ""))
                no_ec_copy.append(m)
            tot += 16
        wire_json_tok = estimate_text_tokens(json.dumps(_to_responses_input(no_ec_copy), ensure_ascii=False)) + ec_tok
        return max(tot, wire_json_tok)

    working_wire_msgs = [copy.deepcopy(m) if isinstance(m, dict) else m for m in wire_msgs]
    est_in_toks = _est_wire_msgs_tok(working_wire_msgs)
    min_protocol_out = min(16, max(1, int(max_output_tokens)))
    min_out_reserve = min(max(min_protocol_out, int(max_output_tokens)), max(32, min(256, int(total_context_tokens) // 8)))
    hard_in_cap = max(32, int(total_context_tokens) - min_out_reserve - 16)
    # Physical window input clamp + post-trim hard gate so `est_in_toks + eff_max_out` NEVER overflows `total_context_tokens` (`R4-P1-11A`, `R5-P0-11`)!
    trim_guard = 0
    while allow_input_trim and est_in_toks > hard_in_cap and trim_guard < 24:
        trim_guard += 1
        str_cands: list[tuple[int, int | None, int]] = []
        for i, m in enumerate(working_wire_msgs):
            if not isinstance(m, dict):
                continue
            mc = m.get("content")
            if isinstance(mc, str) and len(mc) > 64:
                str_cands.append((i, None, len(mc)))
            elif isinstance(mc, list):
                for bi, b in enumerate(mc):
                    if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str) and len(b["text"]) > 64:
                        str_cands.append((i, bi, len(b["text"])))
        if not str_cands:
            break
        longest_i, longest_bi, cur_len = max(str_cands, key=lambda x: x[2])
        keep_c = max(32, int(cur_len * max(0.25, min(0.80, hard_in_cap / max(1, est_in_toks) * 0.85))))
        if keep_c >= cur_len:
            keep_c = max(32, cur_len // 2)
        h_part = int(keep_c * 0.65)
        t_part = max(16, keep_c - h_part - 24)
        if longest_bi is None:
            cur_s = str(working_wire_msgs[longest_i]["content"])
            working_wire_msgs[longest_i] = {
                **working_wire_msgs[longest_i],
                "content": (cur_s[:h_part] + "\n[...trunc...]\n" + cur_s[-t_part:])[:keep_c],
            }
        else:
            blks = list(working_wire_msgs[longest_i]["content"])
            cur_s = str(blks[longest_bi]["text"])
            blks[longest_bi] = {
                **blks[longest_bi],
                "text": (cur_s[:h_part] + "\n[...trunc...]\n" + cur_s[-t_part:])[:keep_c],
            }
            working_wire_msgs[longest_i] = {**working_wire_msgs[longest_i], "content": blks}
        est_in_toks = _est_wire_msgs_tok(working_wire_msgs)

    est_in_toks = _est_wire_msgs_tok(working_wire_msgs)
    raw_rem_out = int(total_context_tokens) - est_in_toks
    if raw_rem_out < min_protocol_out:
        raise ValueError(
            f"belief_v2_context_window_exceeded: input {est_in_toks} + min_output {min_protocol_out} > total_context {total_context_tokens}"
        )
    avail_out_cap = max(min_protocol_out, raw_rem_out)
    eff_max_out = min(int(max_output_tokens), avail_out_cap)
    if sent_tool_contents is not None:
        for msg in working_wire_msgs:
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
                sent_tool_contents[str(msg["tool_call_id"])] = msg["content"]

    with contextlib.suppress(Exception):
        llm._log_prompt(
            {
                "ts": datetime.now(UTC).isoformat(),
                "model": model,
                "label": usage_label,
                "protocol": "chat_fallback" if use_chat_fallback else "responses",
                "reasoning_effort": effort,
                "max_output_tokens": eff_max_out,
                "n_messages": len(working_wire_msgs),
            }
        )

    current_msgs = working_wire_msgs
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            if use_chat_fallback:
                flat_msgs = _flatten_wire_for_chat_completions(current_msgs)
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": flat_msgs,
                    "max_tokens": eff_max_out,
                }
                if "qwen" in (model or "").casefold():
                    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": effort != "none"}}
                else:
                    kwargs["reasoning_effort"] = effort
                    kwargs["temperature"] = 1
                resp, charge = llm.create_chat_with_charge(client, kwargs)
                llm._record_usage(resp, model=model, prompt=json.dumps(flat_msgs, ensure_ascii=False), label=usage_label, charge=charge)
                raw_txt = (resp.choices[0].message.content or "").strip()
            else:
                r_kwargs: dict[str, Any] = {
                    "model": model,
                    "input": _to_responses_input(current_msgs),
                    "store": False,
                    "reasoning": {"effort": effort, "summary": "auto"},
                    "temperature": 1.0,
                    "max_output_tokens": eff_max_out,
                    "timeout": 120.0,
                }
                if isinstance(client, OpenAI) and hasattr(client.responses, "with_raw_response"):
                    raw_http = client.responses.with_raw_response.create(**r_kwargs)
                    raw_obj = raw_http.parse()
                    charge = response_cost(raw_http.headers, getattr(raw_obj, "usage", None))
                else:
                    raw_obj = client.responses.create(**r_kwargs)
                    charge = response_cost(None, getattr(raw_obj, "usage", None))
                parsed_resp = _parse_responses_output(raw_obj)
                u = parsed_resp.usage or {}
                llm.USAGE.record(
                    model=model,
                    prompt_tokens=u.get("prompt_tokens"),
                    completion_tokens=u.get("completion_tokens"),
                    total_tokens=u.get("total_tokens"),
                    reasoning_tokens=u.get("reasoning_tokens"),
                    total_cost=charge,
                    response_id=(parsed_resp.response_metadata or {}).get("id"),
                    label=usage_label,
                    estimated=False,
                )
                raw_txt = text_of(parsed_resp.content or "").strip()

            if parse_json:
                parsed_json = llm.parse_json_response(raw_txt)
                if not isinstance(parsed_json, dict) or "_parse_error" in parsed_json:
                    err_detail = parsed_json.get("_parse_error") if isinstance(parsed_json, dict) else f"non-object JSON ({type(parsed_json).__name__})"
                    eff_max_out = max(
                        16,
                        min(
                            16_384,
                            max(int(eff_max_out * 1.5), min(12_288, avail_out_cap)),
                            avail_out_cap,
                        ),
                    )
                    raise ValueError(f"JSON parse failure ({err_detail})")
                if callable(json_validator):
                    json_validator(parsed_json)
                return parsed_json
            if not raw_txt:
                raise ValueError("Empty response text")
            return raw_txt
        except Exception as exc:
            last_err = exc
            err_s = str(exc).lower()
            if "invalid_encrypted_content" in err_s or "encrypted_content" in err_s:
                print(
                    f"    [belief_v2 warn] {usage_label}: stripping encrypted_content after provider error: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                current_msgs = _strip_encrypted_content_from_wire(current_msgs)
                continue
            if ("404" in err_s or "not found" in err_s) and not use_chat_fallback:
                use_chat_fallback = True
                continue
            print(f"    [belief_v2 retry {attempt + 1}/{retries}] {usage_label}: {type(exc).__name__}: {exc}", file=sys.stderr)
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"belief_v2 {usage_label} failed after {retries} retries: {last_err}")


def call_responses_json(
    client: Any,
    model: str,
    wire_msgs: list[dict[str, Any]],
    *,
    effort: str = "low",
    max_output_tokens: int = 4096,
    usage_label: str = "belief_v2",
    retries: int = 3,
    json_validator: Any = None,
    total_context_tokens: int = 65_536,
    allow_input_trim: bool = True,
    sent_tool_contents: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Call OpenAI Responses API and parse strict JSON."""
    return call_responses_text(
        client,
        model,
        wire_msgs,
        effort=effort,
        max_output_tokens=max_output_tokens,
        usage_label=usage_label,
        retries=retries,
        parse_json=True,
        json_validator=json_validator,
        total_context_tokens=total_context_tokens,
        allow_input_trim=allow_input_trim,
        sent_tool_contents=sent_tool_contents,
    )


# ---------------------------------------------------------------------------
# Candidate Recall & Posterior Confidence Propagation
# ---------------------------------------------------------------------------


_GPU_RECALL_LOCK = threading.Lock()


def _try_free_cuda_cache() -> None:
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _all_node_doc_keys(node: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for ev in node.get("evidences_meta") or ():
        if isinstance(ev, dict):
            dk = source_doc_key(ev)
            if dk.startswith(("doc:", "sid:")):
                keys.add(dk)
            if ev.get("source_id"):
                keys.add(f"sid:{str(ev['source_id']).strip().upper()}")
    if node.get("source_id"):
        keys.add(f"sid:{str(node['source_id']).strip().upper()}")
    if node.get("source_url"):
        u = normalize_doc_url(str(node["source_url"]))
        if u:
            keys.add(f"doc:{u}")
    return keys


def recall_historical_candidates(
    new_nodes: list[dict[str, Any]],
    hist_nodes: list[dict[str, Any]],
    embedder: Any,
    reranker: Any,
    *,
    max_candidates: int = 36,
    max_per_doc: int = 4,
) -> list[dict[str, Any]]:
    if not hist_nodes or not new_nodes:
        return []

    new_doc_keys: set[str] = set()
    for n in new_nodes:
        new_doc_keys.update(_all_node_doc_keys(n))

    # Partition same-source historical nodes FIRST so they are 100% guaranteed to be recalled
    # without ever being truncated by cross-document Top-64 or `max_candidates` caps (C_same ∪ TopK(C_cross)).
    same_doc_hist: list[dict[str, Any]] = []
    cross_doc_hist: list[dict[str, Any]] = []
    for hn in hist_nodes:
        if new_doc_keys and (_all_node_doc_keys(hn) & new_doc_keys):
            same_doc_hist.append(hn)
        else:
            cross_doc_hist.append(hn)

    if not cross_doc_hist:
        return sorted(same_doc_hist, key=lambda n: n["id"])
    if len(hist_nodes) <= max_candidates:
        return sorted(hist_nodes, key=lambda n: n["id"])
    if embedder is None:
        chosen_fb: list[dict[str, Any]] = []
        fb_counts: Counter[str] = Counter()
        for hn in reversed(cross_doc_hist):
            if len(chosen_fb) >= max_candidates:
                break
            dks_h = _all_node_doc_keys(hn)
            if dks_h and any(fb_counts[dk] >= max_per_doc for dk in dks_h):
                continue
            chosen_fb.append(hn)
            for dk in dks_h:
                fb_counts[dk] += 1
        return sorted([*same_doc_hist, *chosen_fb], key=lambda n: n["id"])

    q_texts = [str(n.get("belief") or "") for n in new_nodes]
    h_texts = [str(n.get("belief") or "") for n in cross_doc_hist]

    # Serialize local GPU embedding + reranking across concurrent problem_id threads
    # and degrade gracefully on CUDA OOM (e.g. when sharing a GPU with local vLLM).
    try:
        with _GPU_RECALL_LOCK:
            q_vecs = np.asarray(embedder.embed(q_texts), dtype=np.float32)
            h_vecs = np.asarray(embedder.embed(h_texts), dtype=np.float32)
        q_norms = np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-9
        h_norms = np.linalg.norm(h_vecs, axis=1, keepdims=True) + 1e-9
        sim_mat = (q_vecs / q_norms) @ (h_vecs / h_norms).T
        best_qi = np.argmax(sim_mat, axis=0)
        best_cos = np.max(sim_mat, axis=0)
    except Exception as exc:
        print(f"    [belief_v2 recall embed fallback] {type(exc).__name__}: {exc}", file=sys.stderr)
        _try_free_cuda_cache()
        # Lexical token-Jaccard + recency fallback so POST /turns never returns 500 on GPU contention
        q_sets = [set(re.findall(r"\w+|[\u4e00-\u9fff]", qt.lower())) for qt in q_texts]
        best_qi_list: list[int] = []
        best_cos_list: list[float] = []
        for idx_h, ht in enumerate(h_texts):
            hs = set(re.findall(r"\w+|[\u4e00-\u9fff]", ht.lower()))
            best_s, best_j = 0.0, 0
            for idx_q, qs in enumerate(q_sets):
                if qs and hs:
                    sc = len(qs & hs) / max(1, len(qs | hs))
                    if sc > best_s:
                        best_s, best_j = sc, idx_q
            recency_bonus = 0.05 * (idx_h / max(1, len(h_texts)))
            best_qi_list.append(best_j)
            best_cos_list.append(best_s + recency_bonus)
        best_qi = np.asarray(best_qi_list, dtype=np.int64)
        best_cos = np.asarray(best_cos_list, dtype=np.float32)

    order = np.argsort(-best_cos)[:64]
    pairs = [(q_texts[int(best_qi[hi])], h_texts[int(hi)]) for hi in order]
    rscores: list[float] | None = None
    if reranker is not None:
        try:
            with _GPU_RECALL_LOCK:
                rscores = [float(x) for x in reranker.score_pairs(pairs)]
        except Exception as exc:
            print(f"    [belief_v2 recall rerank fallback] {type(exc).__name__}: {exc}", file=sys.stderr)
            _try_free_cuda_cache()
            rscores = None
    if rscores is None:
        rscores = [float(best_cos[int(hi)]) for hi in order]

    scored = sorted(
        [(float(rs) + 0.25 * float(best_cos[int(hi)]), int(hi)) for hi, rs in zip(order, rscores, strict=False)],
        reverse=True,
    )
    chosen_cross: list[dict[str, Any]] = []
    doc_counts: Counter[str] = Counter()
    for _sc, hi in scored:
        if len(chosen_cross) >= max_candidates:
            break
        hn = cross_doc_hist[hi]
        dks_h = _all_node_doc_keys(hn)
        if dks_h and any(doc_counts[dk] >= max_per_doc for dk in dks_h):
            continue
        chosen_cross.append(hn)
        for dk in dks_h:
            doc_counts[dk] += 1
    return sorted([*same_doc_hist, *chosen_cross], key=lambda n: n["id"])


def recompute_graph_confidences(graph: BeliefGraph) -> None:
    """2-pass log-odds posterior confidence propagation over active substantive beliefs."""
    substantive_ids = [
        nid
        for nid, n in graph.beliefs.items()
        if n.get("extraction_method") != "rule_tool_call"
    ]
    for nid in substantive_ids:
        n = graph.beliefs[nid]
        role = str(n.get("role") or "tool")
        st = str(n.get("stance") or "possible")
        init = STANCE_PRIOR.get((role, st), 0.50)
        n["initial_confidence"] = init
        evs = n.get("evidences_meta") or []
        ext_docs = {
            source_doc_key(ev)
            for ev in evs
            if source_doc_key(ev).startswith(("doc:", "sid:"))
        }
        ext_hosts = {
            source_host(ev)
            for ev in evs
            if source_host(ev) and source_host(ev) != "local_computation"
        }
        extra_hosts = max(0, len(ext_hosts) - 1)
        extra_same_host_docs = max(0, len(ext_docs) - max(1, len(ext_hosts)))
        ev_score = round(0.45 * extra_hosts + 0.20 * extra_same_host_docs, 3)
        n["evidence_confidence"] = ev_score
        n["independent_sources"] = len(ext_docs)
        n["factor_confidence"] = 0.0
        n["confidence"] = posterior_confidence(init, ev_score, 0.0)

    id_set = set(substantive_ids)
    for _ in range(2):
        cur_conf = {nid: float(graph.beliefs[nid]["confidence"]) for nid in substantive_ids}
        new_factors = {nid: 0.0 for nid in substantive_ids}
        for rel in graph.relations:
            u = rel.get("from_id")
            v = rel.get("to_id")
            rt = rel.get("type")
            if u not in id_set or v not in id_set:
                continue
            nu, nv = graph.beliefs[u], graph.beliefs[v]
            cu, cv = cur_conf[u], cur_conf[v]
            if rt == "contradicts":
                if rel.get("resolved"):
                    continue
                new_factors[v] -= 0.75 * cu
                if cv >= cu and nu.get("role") == nv.get("role"):
                    new_factors[u] -= 0.55 * cv
            elif rt == "supplements":
                du = source_doc_key((nu.get("evidences_meta") or [None])[0])
                dv = source_doc_key((nv.get("evidences_meta") or [None])[0])
                if nu.get("role") == "tool" and nv.get("role") == "assistant":
                    new_factors[v] += 0.45 * cu
                elif du and dv and du != dv:
                    new_factors[v] += 0.35 * cu
            elif rt == "depends_on":
                new_factors[u] += 0.30 * (cv - 0.40)
        for nid in substantive_ids:
            n = graph.beliefs[nid]
            n["factor_confidence"] = round(new_factors[nid], 3)
            n["confidence"] = posterior_confidence(
                n["initial_confidence"],
                n["evidence_confidence"],
                n["factor_confidence"],
            )


# ---------------------------------------------------------------------------
# Streaming graph builder (drop-in compatible with StreamingTrajectorySession)
# ---------------------------------------------------------------------------


class BeliefGraphBuilder:
    """Streaming prefix graph builder with 1.5-turn lookahead extraction, single-step merge+link, and TSG V2."""

    accepts_turn_meta = True

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        item_id: str,
        item_meta: dict[str, Any] | None = None,
        out_dir: Any = None,
        options: Any = None,
        embedder: Any = None,
        max_tokens: int | None = None,
        **_extra: Any,
    ) -> None:
        self.client = client
        self.model = model
        self.item_id = str(item_id)
        self.item_meta = dict(item_meta or {})
        self.out_dir = Path(out_dir) if out_dir else None
        self.options = options
        self.embedder = embedder
        self.max_tokens = max_tokens

        ts_enabled = bool(getattr(options, "task_state_enabled", True)) if options is not None else True
        conf_cfg = getattr(options, "confidence", None) if options is not None else None
        self.graph = BeliefGraph(conf_cfg, task_state_enabled=ts_enabled)
        # Start node IDs at 1 so [B1], [B2], ... match human expectations
        self.graph._next_id = 1
        self.graph._next_relation_id = 1

        # Lazy singleton GPU reranker
        reranker_model = "/home/yofuria/PLM/Qwen3-Reranker-0.6B"
        reranker_device = "cuda"
        reranker_dtype = "bfloat16"
        reranker_batch_size = 4
        edge_cfg = getattr(options, "edge_generation", None) if options is not None else None
        if isinstance(edge_cfg, dict):
            reranker_model = str(edge_cfg.get("reranker_model") or reranker_model)
            reranker_device = str(edge_cfg.get("reranker_device") or reranker_device)
            reranker_dtype = str(edge_cfg.get("reranker_dtype") or reranker_dtype)
            if edge_cfg.get("reranker_batch_size"):
                reranker_batch_size = max(1, int(edge_cfg["reranker_batch_size"]))
        self.reranker = None
        if Path(reranker_model).exists():
            with contextlib.suppress(Exception):
                self.reranker = get_local_reranker(
                    reranker_model,
                    device=reranker_device,
                    dtype=reranker_dtype,
                    batch_size=reranker_batch_size,
                )

        self.extract_effort = "low"
        self.link_effort = "low"
        tr_eff = getattr(options, "tool_result_reasoning_effort", None) if options is not None else None
        if isinstance(tr_eff, str) and tr_eff.strip():
            self.extract_effort = tr_eff.strip()
        tool_cfg = getattr(options, "tool_results", None) if options is not None else None
        if isinstance(tool_cfg, dict) and tool_cfg.get("reasoning_effort"):
            self.extract_effort = str(tool_cfg["reasoning_effort"])

        self.original_question: str = ""
        self._ingested_user_turns: list[str] = []
        self._ingested_user_digests: list[str] = []
        self.source_registry: dict[str, dict[str, Any]] = {}
        self.ingested_source_spans: _SpanMap = {}
        self.fine_ingested_source_spans: _SpanMap = {}
        self.failed_attempts: list[dict[str, Any]] = []
        self.step_summaries: dict[int, dict[str, Any]] = {}

        self._turn_counter: int = 0
        self._step_counter: int = 0
        self._pending_assistant: dict[str, Any] | None = None
        self._client_context_state: dict[str, Any] | None = None
        self._uses_context_state_protocol: bool = False
        self._step_had_context_state: bool = False
        self._force_organize: bool = False
        self._suppress_organizer: bool = False
        self._catchup_only = False
        self._catchup_target_fold = 0
        self._last_judged_step: int = 0
        self._last_organized_step: int = 0
        self._last_organized_node_id: int = 0
        self._organizer_client_cache: Any = None
        self._seeded_frozen_snapshot: dict[str, Any] | None = None

    def set_client_context_state(self, state: dict[str, Any] | None) -> None:
        self._client_context_state = dict(state) if isinstance(state, dict) else None
        cs = self._client_context_state or {}
        self._catchup_only = bool(cs.get("catchup_only"))
        self._catchup_target_fold = max(0, int(cs.get("catchup_fold_upto_step") or 0))
        self._suppress_organizer = bool(cs.get("suppress_organizer")) and not self._catchup_only
        self._force_organize = bool(cs.get("force_organize")) and not (self._suppress_organizer or self._catchup_only)

    def _parse_xml_blocks(self, content: str, tag: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in _XML_BLOCK_RE.finditer(content or ""):
            if m.group(1) == tag:
                with contextlib.suppress(ValueError):
                    obj = json.loads(m.group(2))
                    if isinstance(obj, dict):
                        out.append(obj)
        return out

    def _record_source_inspection(self, sid: str, step_num: int) -> None:
        entry = self.source_registry.get(sid)
        if not isinstance(entry, dict):
            return
        steps_list = entry.setdefault("inspect_steps", [])
        if step_num not in steps_list:
            steps_list.append(step_num)
            entry["inspect_calls"] = len(steps_list)

    def _update_source_registry_from_tool(
        self,
        step_num: int,
        call_meta: dict[str, Any],
        raw_output: str,
        *,
        is_error: bool = False,
    ) -> None:
        tname = str(call_meta.get("name") or "")
        args = call_meta.get("arguments")
        if isinstance(args, str):
            with contextlib.suppress(ValueError):
                args = json.loads(args)
        if not isinstance(args, dict):
            args = {}

        is_zero_match_find = (
            tname == "find_in_source"
            and bool(
                re.search(
                    r"^No results found\b|^0 matching lines\b|\b0 matching lines;|No matching text in this page of cached-source matches\.",
                    raw_output[:800],
                    re.I | re.M,
                )
            )
        )
        expected_count = _expected_fetch_count(args) if tname == "web_fetch" else None
        detected_fail = detect_tool_failure(tname, raw_output, is_error, expected_count=expected_count)

        if is_error:
            # Never register or mark inspected a cached `S#` from an explicit `is_error=True` tool failure (`R5-P0-13`)!
            return

        verified_hdrs = _extract_verified_source_headers(tname, raw_output, is_error, expected_count=expected_count)
        if verified_hdrs:
            for m_hdr, seg_body in verified_hdrs:
                sid = m_hdr.group("sid").upper()
                url = m_hdr.group("url").strip()
                title = (m_hdr.group("title") or "").strip()
                tlines = int(m_hdr.group("lines")) if m_hdr.group("lines") else None
                tchars = int(m_hdr.group("chars")) if m_hdr.group("chars") else None
                is_trunc = bool(
                    "[Preview truncated, not the cached source." in seg_body
                    or (tchars is not None and tchars > len(seg_body))
                )
                entry = self.source_registry.setdefault(
                    sid,
                    {
                        "source_id": sid,
                        "url": url,
                        "title": title,
                        "total_lines": tlines,
                        "total_lines_step": step_num if tlines else None,
                        "total_chars": tchars,
                        "created_step": step_num,
                        "inspect_calls": 0,
                        "inspect_steps": [],
                        "preview_truncated": is_trunc,
                    },
                )
                if tlines and not entry.get("total_lines"):
                    entry["total_lines"] = tlines
                    entry["total_lines_step"] = step_num
                if (
                    tname in {"read_source", "find_in_source"}
                    and not is_error
                    and not is_zero_match_find
                    and detected_fail is None
                ):
                    self._record_source_inspection(sid, step_num)
            return

        if is_error or detected_fail is not None:
            return

        if tname in {"read_source", "find_in_source"} and not is_zero_match_find and bool(raw_output.strip()):
            sid = str(args.get("source_id") or "").strip().upper()
            if sid in self.source_registry:
                self._record_source_inspection(sid, step_num)
        elif tname in {"run_python_code", "bash"}:
            code_txt = str(args.get("code") or args.get("command") or "")
            for sid in set(_CODE_SID_RE.findall(code_txt)):
                if sid in self.source_registry:
                    self._record_source_inspection(sid, step_num)

    def _capture_tx_state(self) -> dict[str, Any]:
        return {
            "graph": copy.deepcopy(self.graph),
            "source_registry": copy.deepcopy(self.source_registry),
            "ingested_source_spans": copy.deepcopy(self.ingested_source_spans),
            "fine_ingested_source_spans": copy.deepcopy(self.fine_ingested_source_spans),
            "failed_attempts": copy.deepcopy(self.failed_attempts),
            "step_summaries": copy.deepcopy(self.step_summaries),
            "original_question": self.original_question,
            "ingested_user_turns": list(self._ingested_user_turns),
            "ingested_user_digests": list(self._ingested_user_digests),
            "turn_counter": self._turn_counter,
            "step_counter": self._step_counter,
            "pending_assistant": copy.deepcopy(self._pending_assistant),
            "client_context_state": copy.deepcopy(self._client_context_state),
            "uses_context_state_protocol": self._uses_context_state_protocol,
            "step_had_context_state": self._step_had_context_state,
            "force_organize": self._force_organize,
            "suppress_organizer": self._suppress_organizer,
            "catchup_only": self._catchup_only,
            "catchup_target_fold": self._catchup_target_fold,
            "last_judged_step": self._last_judged_step,
            "last_organized_step": getattr(self, "_last_organized_step", 0),
            "last_organized_node_id": getattr(self, "_last_organized_node_id", 0),
            "seeded_frozen_snapshot": copy.deepcopy(self._seeded_frozen_snapshot),
        }

    def _restore_tx_state(self, tx: dict[str, Any]) -> None:
        self.graph = tx["graph"]
        self.source_registry = tx["source_registry"]
        self.ingested_source_spans = tx.get("ingested_source_spans", {})
        self.fine_ingested_source_spans = tx.get("fine_ingested_source_spans", {})
        self.failed_attempts = tx["failed_attempts"]
        self.step_summaries = tx["step_summaries"]
        self.original_question = tx["original_question"]
        self._ingested_user_turns = list(tx.get("ingested_user_turns") or [])
        self._ingested_user_digests = list(tx.get("ingested_user_digests") or [])
        self._turn_counter = tx["turn_counter"]
        self._step_counter = tx["step_counter"]
        self._pending_assistant = tx["pending_assistant"]
        self._client_context_state = tx["client_context_state"]
        self._uses_context_state_protocol = tx["uses_context_state_protocol"]
        self._step_had_context_state = tx["step_had_context_state"]
        self._force_organize = tx["force_organize"]
        self._suppress_organizer = tx["suppress_organizer"]
        self._catchup_only = tx["catchup_only"]
        self._catchup_target_fold = tx["catchup_target_fold"]
        self._last_judged_step = tx["last_judged_step"]
        self._last_organized_step = tx["last_organized_step"]
        self._last_organized_node_id = tx["last_organized_node_id"]
        self._seeded_frozen_snapshot = copy.deepcopy(tx.get("seeded_frozen_snapshot"))

    def _try_restore_seeded_frozen_step(
        self,
        *,
        step_num: int,
        calls_list: list[dict[str, Any]],
    ) -> bool:
        """Deterministically restore original node IDs, beliefs, and evidence for already-frozen Steps `1..k`
        during server-restart replay so `[Bn]` IDs in `<belief_graph>` NEVER drift from `bcg_recover` (`R6-P0-09`)!
        """
        seed = self._seeded_frozen_snapshot
        if not isinstance(seed, dict) or seed.get("engine") != "belief_v2":
            return False
        seed_k = int(seed.get("folded_upto_step") or 0)
        if step_num <= 0 or step_num > seed_k:
            return False

        incoming_cids = {str(c.get("call_id") or "") for c in calls_list if isinstance(c, dict) and c.get("call_id")}
        seed_evs_at_step = [
            ev
            for ev in (seed.get("evidence") or ())
            if isinstance(ev, dict) and int(ev.get("step") or 0) == step_num
        ]
        seed_cids_at_step = {
            str(ev.get("tool_call_id") or "")
            for ev in seed_evs_at_step
            if ev.get("tool_call_id")
        } | {
            str(n.get("tool_call_id") or "")
            for n in (seed.get("nodes") or ())
            if isinstance(n, dict)
            and int(n.get("created_step") or n.get("step") or 0) == step_num
            and n.get("tool_call_id")
        }
        if seed_cids_at_step and not (seed_cids_at_step <= incoming_cids):
            self._seeded_frozen_snapshot = None
            return False

        ev_by_id: dict[int, dict[str, Any]] = {}
        for ev in (seed.get("evidence") or ()):
            if isinstance(ev, dict) and isinstance(ev.get("id"), int) and int(ev.get("step") or 0) <= step_num:
                ev_c = copy.deepcopy(ev)
                self.graph.add_evidence(ev_c)
                ev_by_id[int(ev_c["id"])] = ev_c

        self.graph.merges = [
            copy.deepcopy(m) for m in (seed.get("merges") or ())
            if isinstance(m, dict) and int(m.get("step") or 0) <= step_num
        ]
        absorbed = {m["absorbed_id"] for m in self.graph.merges if type(m.get("absorbed_id")) is int}
        # Absorbed nodes still occupy their original IDs.
        self.graph._next_id = max(self.graph._next_id, max(absorbed, default=0) + 1)
        for raw_n in (seed.get("nodes") or ()):
            if not isinstance(raw_n, dict) or not isinstance(raw_n.get("id"), int):
                continue
            c_st = int(raw_n.get("created_step") or raw_n.get("step") or 0)
            if c_st <= 0 or c_st > step_num:
                continue
            nid = int(raw_n["id"])
            self.graph.add_belief(causal_replay_node(raw_n, step_num, ev_by_id, absorbed))
            if nid >= self.graph._next_id:
                self.graph._next_id = nid + 1

        self.graph.relations = []
        self.graph._next_relation_id = 1
        for raw_r in (seed.get("relations") or ()):
            if not isinstance(raw_r, dict):
                continue
            rc_step = int(raw_r.get("created_step") or 0)
            fid, tid = raw_r.get("from_id"), raw_r.get("to_id")
            if rc_step <= step_num and fid in self.graph.beliefs and tid in self.graph.beliefs:
                r_copy = copy.deepcopy(raw_r)
                res_step = r_copy.get("resolved_step")
                if r_copy.get("resolved") and (not isinstance(res_step, int) or res_step > step_num):
                    for k_rm in ("resolved", "resolved_by", "resolution_note", "resolved_step"):
                        r_copy.pop(k_rm, None)
                self.graph.relations.append(r_copy)
                rid_val = r_copy.get("id")
                if isinstance(rid_val, int) and rid_val >= self.graph._next_relation_id:
                    self.graph._next_relation_id = rid_val + 1

        reg_seed = seed.get("cached_sources_registry")
        if isinstance(reg_seed, dict):
            new_reg: dict[str, dict[str, Any]] = {}
            for sid, ent in reg_seed.items():
                if not isinstance(ent, dict) or int(ent.get("created_step") or 0) > step_num:
                    continue
                ec = copy.deepcopy(ent)
                ins_steps = [int(s) for s in (ec.get("inspect_steps") or ()) if isinstance(s, int) and s <= step_num]
                ec["inspect_steps"] = ins_steps
                ec["inspect_calls"] = len(ins_steps)
                tls = ec.get("total_lines_step")
                if isinstance(tls, int) and tls > step_num:
                    ec["total_lines"] = None
                    ec["total_lines_step"] = None
                new_reg[str(sid)] = ec
            self.source_registry = new_reg

        fa_seed = seed.get("failed_attempts_log")
        if isinstance(fa_seed, list):
            new_fas: list[dict[str, Any]] = []
            for fa in fa_seed:
                if not isinstance(fa, dict) or int(fa.get("step") or 0) > step_num:
                    continue
                fac = copy.deepcopy(fa)
                succ_st = fac.get("succeeded_step")
                if isinstance(succ_st, int) and succ_st > step_num:
                    fac.pop("succeeded_step", None)
                new_fas.append(fac)
            self.failed_attempts = new_fas

        ss_seed = seed.get("step_summaries")
        if isinstance(ss_seed, dict):
            raw_ss = ss_seed.get(step_num) if step_num in ss_seed else ss_seed.get(str(step_num))
            if isinstance(raw_ss, dict):
                self.step_summaries[step_num] = copy.deepcopy(raw_ss)
            else:
                self.step_summaries[step_num] = {
                    "step": step_num,
                    "step_intent": "",
                    "tools": dict(Counter(str(c.get("name") or "") for c in calls_list if isinstance(c, dict))),
                    "belief_ids": [
                        int(n["id"])
                        for n in self.graph.beliefs.values()
                        if int(n.get("created_step") or 0) == step_num and n.get("extraction_method") != "rule_tool_call"
                    ],
                    "failures": [],
                }

        # Never import a later step's coverage before that step has been replayed.
        summary = self.step_summaries.get(step_num, {})
        self.ingested_source_spans = merge_source_spans(self.ingested_source_spans, summary.get("source_spans", {}))
        self.fine_ingested_source_spans = merge_source_spans(
            self.fine_ingested_source_spans, summary.get("fine_source_spans", {}),
        )
        if step_num >= seed_k:
            self.ingested_source_spans = merge_source_spans(
                self.ingested_source_spans, seed.get("ingested_source_spans") or {},
            )
            self.fine_ingested_source_spans = merge_source_spans(
                self.fine_ingested_source_spans, seed.get("fine_ingested_source_spans") or {},
            )
            committed = seed.get("committed_org")
            if isinstance(committed, dict):
                org_fold = committed.get("fold_upto_step")
                if type(org_fold) is int and 0 < org_fold <= seed_k:
                    restored = copy.deepcopy(committed)
                    restored["memory_action"] = {
                        "decision": "hold",
                        "prev_fold_upto_step": org_fold,
                        "fold_upto_step": org_fold,
                        "compacted_step_ids": list(range(1, org_fold + 1)),
                    }
                    self.graph.task_state_organized = restored
                    self.graph.task_state_organized_history[org_fold] = copy.deepcopy(restored)
            self._seeded_frozen_snapshot = None

        recompute_graph_confidences(self.graph)
        return True

    def ingest_turn(
        self,
        role: str,
        content: str,
        *,
        date: str | None = None,
        has_answer: bool | None = None,
        turn_meta: dict[str, Any] | None = None,
    ) -> None:
        del date, has_answer
        saved_tx = self._capture_tx_state()
        try:
            self._ingest_turn(role, content, turn_meta)
        except Exception:
            self._restore_tx_state(saved_tx)
            raise

    def _ingest_turn(self, role: str, content: str, turn_meta: dict[str, Any] | None) -> None:
        turn_idx = self._turn_counter
        self._turn_counter += 1
        norm_role = str(role or "user").strip().lower()
        meta = turn_meta if isinstance(turn_meta, dict) else {}

        has_ctx_state = isinstance(meta.get("context_state"), dict)
        if has_ctx_state:
            self._uses_context_state_protocol = True
            self.set_client_context_state(meta["context_state"])

        if norm_role == "system":
            self._step_had_context_state = has_ctx_state
            seed_cand = meta.get("seed_frozen_snapshot")
            if (
                self._step_counter == 0
                and isinstance(seed_cand, dict)
                and seed_cand.get("engine") == "belief_v2"
                and type(seed_cand.get("folded_upto_step")) is int
                and seed_cand["folded_upto_step"] > 0
            ):
                self._seeded_frozen_snapshot = copy.deepcopy(seed_cand)
            return

        if norm_role == "user":
            # Reset `_step_had_context_state` to THIS user turn's telemetry so standalone user pushes NEVER inherit stale pressure telemetry (`R5-P1-03`),
            # and track user turns by position/digest so repeated identical human follow-ups (`Q -> tools -> Q`) stay synchronized (`R6-P0-07`, `R6-P1-04`)!
            self._step_had_context_state = has_ctx_state
            raw_u_clean = str(content or "").strip()
            q = clean_research_question(content)
            u_pos = meta.get("user_turn_index")
            if raw_u_clean and q:
                u_dig = _user_sequence_digest(raw_u_clean)
                if type(u_pos) is int and u_pos >= 0:
                    if u_pos < len(self._ingested_user_digests):
                        if self._ingested_user_digests[u_pos] == u_dig:
                            return
                        raise ValueError(f"Conflicting user_turn_index={u_pos} digest in BeliefGraphBuilder")
                    if u_pos > len(self._ingested_user_digests):
                        raise ValueError(f"Non-contiguous user_turn_index={u_pos} (expected {len(self._ingested_user_digests)})")
                    if not self.original_question:
                        self.original_question = q
                    else:
                        self.original_question = f"{self.original_question}\n\n[User Follow-up Constraint]:\n{q}"
                    self._ingested_user_turns.append(q)
                    self._ingested_user_digests.append(u_dig)
                else:
                    if not self.original_question:
                        self.original_question = q
                        self._ingested_user_turns.append(q)
                        self._ingested_user_digests.append(u_dig)
                    elif not self._ingested_user_turns and q == self.original_question:
                        self._ingested_user_turns.append(q)
                        self._ingested_user_digests.append(u_dig)
                    else:
                        self.original_question = f"{self.original_question}\n\n[User Follow-up Constraint]:\n{q}"
                        self._ingested_user_turns.append(q)
                        self._ingested_user_digests.append(u_dig)
            return

        if norm_role == "assistant":
            native_blocks = meta.get("native_blocks")
            calls_list = meta.get("calls_list")
            if not isinstance(calls_list, list):
                parsed_calls = self._parse_xml_blocks(content, "tool_call")
                calls_list = [
                    {
                        "call_id": str(c.get("id") or c.get("call_id") or ""),
                        "name": str(c.get("name") or ""),
                        "arguments": c.get("arguments") or {},
                    }
                    for c in parsed_calls
                    if c.get("id") or c.get("call_id")
                ]
            if not isinstance(native_blocks, list):
                # Reconstruct block list from XML text fallback if native_blocks wasn't sent
                blocks: list[dict[str, Any]] = []
                think_m = re.findall(r"<thinking>\s*([\s\S]*?)\s*</thinking>", content or "")
                if think_m:
                    blocks.append({
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "\n\n".join(think_m)}],
                    })
                vis = re.sub(r"<thinking>[\s\S]*?</thinking>", "", content or "")
                vis = _XML_BLOCK_RE.sub("", vis).strip()
                if vis:
                    blocks.append({"type": "text", "text": vis})
                for c in calls_list:
                    args_s = c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"], ensure_ascii=False)
                    blocks.append({
                        "type": "function_call",
                        "call_id": c["call_id"],
                        "name": c["name"],
                        "arguments": args_s,
                    })
                native_blocks = blocks

            self._pending_assistant = {
                "turn_id": turn_idx,
                "content_text": content,
                "native_blocks": native_blocks,
                "calls_list": calls_list,
            }
            return

        if norm_role in {"tool", "function"}:
            self._step_had_context_state = has_ctx_state
            asst = self._pending_assistant
            self._pending_assistant = None
            if asst is None:
                return
            if not self._ingested_user_turns and not self.original_question.strip():
                raise ValueError("belief_v2_uninitialized_session: missing initial user question before tool step")
            prev_step_counter = self._step_counter
            step_num = int(meta.get("step_num") or (prev_step_counter + 1))
            if step_num <= prev_step_counter:
                # Duplicate retry of an already-committed step: no-op cleanly
                return
            if step_num != prev_step_counter + 1:
                raise ValueError(
                    f"Non-contiguous step_num={step_num} in BeliefGraphBuilder (expected {prev_step_counter + 1})"
                )

            results_list = meta.get("tool_results_list")
            if not isinstance(results_list, list):
                parsed_res = self._parse_xml_blocks(content, "tool_result")
                results_list = [
                    {
                        "tool_call_id": str(r.get("tool_call_id") or ""),
                        "name": str(r.get("name") or ""),
                        "content": str(r.get("content") or ""),
                        "is_error": bool(r.get("is_error", False)),
                    }
                    for r in parsed_res
                ]

            lookahead_blocks = meta.get("lookahead_blocks")
            if not isinstance(lookahead_blocks, list):
                lookahead_blocks = None

            if not self._try_restore_seeded_frozen_step(
                step_num=step_num,
                calls_list=asst["calls_list"],
            ):
                self._process_completed_step(
                    step_num=step_num,
                    asst_turn_id=asst["turn_id"],
                    tool_turn_id=turn_idx,
                    asst_native_blocks=asst["native_blocks"],
                    calls_list=asst["calls_list"],
                    results_list=results_list,
                    lookahead_blocks=lookahead_blocks,
                )
            self._step_counter = max(prev_step_counter + 1, step_num)

    def _process_completed_step(
        self,
        *,
        step_num: int,
        asst_turn_id: int,
        tool_turn_id: int,
        asst_native_blocks: list[dict[str, Any]],
        calls_list: list[dict[str, Any]],
        results_list: list[dict[str, Any]],
        lookahead_blocks: list[dict[str, Any]] | None,
    ) -> None:
        # 1. Index tool calls and raw tool outputs
        native_fc_blocks = [
            b for b in asst_native_blocks
            if isinstance(b, dict) and b.get("type") == "function_call" and b.get("call_id")
        ]
        call_meta_by_id: dict[str, dict[str, Any]] = {}
        for c in calls_list:
            cid = str(c.get("call_id") or c.get("id") or "")
            if cid:
                args_val = c.get("arguments")
                if isinstance(args_val, str):
                    with contextlib.suppress(ValueError):
                        args_val = json.loads(args_val)
                call_meta_by_id[cid] = {
                    "call_id": cid,
                    "name": str(c.get("name") or ""),
                    "arguments": args_val if isinstance(args_val, dict) else {},
                }
        for b in native_fc_blocks:
            cid = str(b["call_id"])
            if cid not in call_meta_by_id:
                args_val = b.get("arguments")
                if isinstance(args_val, str):
                    with contextlib.suppress(ValueError):
                        args_val = json.loads(args_val)
                call_meta_by_id[cid] = {
                    "call_id": cid,
                    "name": str(b.get("name") or ""),
                    "arguments": args_val if isinstance(args_val, dict) else {},
                }

        raw_output_by_id: dict[str, str] = {}
        is_error_by_id: dict[str, bool] = {}
        for r in results_list:
            cid = str(r.get("tool_call_id") or "")
            if cid:
                raw_output_by_id[cid] = str(r.get("content") or "")
                is_error_by_id[cid] = bool(r.get("is_error", False))

        ordered_call_ids = [b["call_id"] for b in native_fc_blocks] if native_fc_blocks else list(call_meta_by_id.keys())
        executed_ids = [cid for cid in ordered_call_ids if cid in raw_output_by_id]
        if not executed_ids and raw_output_by_id:
            executed_ids = list(raw_output_by_id.keys())

        # 2. Update source registry & allocate deterministic rule_tool_call action nodes
        cid_to_action_nid: dict[str, int] = {}
        step_tools_counter: Counter[str] = Counter()
        pre_existing_sids = set(self.source_registry.keys())
        step_reused_sids: set[str] = set()
        step_failures: list[str] = []
        step_target_previews: list[str] = []
        unusable_call_ids: set[str] = set()
        for cid in executed_ids:
            cmeta = call_meta_by_id.get(cid, {"call_id": cid, "name": "tool", "arguments": {}})
            raw_out = raw_output_by_id.get(cid, "")
            tname = str(cmeta.get("name") or "tool")
            targs = cmeta.get("arguments") if isinstance(cmeta.get("arguments"), dict) else {}
            step_tools_counter[tname] += 1

            if tname in {"read_source", "find_in_source"}:
                sid_ref = str(targs.get("source_id") or "").strip().upper()
                if sid_ref in pre_existing_sids:
                    step_reused_sids.add(sid_ref)
            elif tname in {"run_python_code", "bash"}:
                code_txt = str(targs.get("code") or targs.get("command") or "")
                for sid_ref in set(_CODE_SID_RE.findall(code_txt)):
                    if sid_ref in pre_existing_sids:
                        step_reused_sids.add(sid_ref)

            is_err_cid = is_error_by_id.get(cid, False)
            self._update_source_registry_from_tool(step_num, cmeta, raw_out, is_error=is_err_cid)
            expected_count = _expected_fetch_count(targs) if tname == "web_fetch" else None
            fail_reason = detect_tool_failure(tname, raw_out, is_err_cid, expected_count=expected_count)

            if tname in {"find_in_source", "read_source"}:
                sid_scope = str(targs.get("source_id") or "").strip().upper()
                if tname == "find_in_source":
                    q_val = str(targs.get("query") or targs.get("q") or targs.get("pattern") or "").strip()
                    m_mode = str(targs.get("match_mode") or "").strip()
                    s_ln = targs.get("start_line")
                    off_v = targs.get("offset")
                    extra_quals: list[str] = []
                    # Real `SourceStore.find` defaults to `match_mode="any"` (`R4-P1-13C`)!
                    if m_mode and m_mode != "any":
                        extra_quals.append(f"mode={m_mode}")
                    if s_ln not in (None, "", 0, 1):
                        extra_quals.append(f"start={s_ln}")
                    if off_v not in (None, "", 0):
                        extra_quals.append(f"offset={off_v}")
                    q_part = "|".join([p for p in [q_val, *extra_quals] if p])
                else:
                    # Always expand `read_source` defaults (`start_line=1, line_count=100, MAX_READ_LINES=400`) even when omitted (`R5-P1-10`, `R6-P1-07`)!
                    s_ln = targs.get("start_line")
                    e_ln = targs.get("end_line")
                    l_cnt = targs.get("line_count")
                    s_col = targs.get("start_column")
                    s_eff = int(s_ln) if (type(s_ln) is int and s_ln > 0) else 1
                    lc_eff = min(int(l_cnt), 400) if (type(l_cnt) is int and l_cnt > 0) else 100
                    req_end = int(e_ln) if (type(e_ln) is int and e_ln > 0) else (s_eff + lc_eff - 1)
                    e_eff = min(req_end, s_eff + 399)
                    col_eff = int(s_col) if (type(s_col) is int and s_col > 0) else 0
                    col_sfx = f":col={col_eff}" if col_eff > 0 else ""
                    q_part = f"lines:{s_eff}-{e_eff}{col_sfx}"
                target_desc = f"{sid_scope}:{q_part}" if (sid_scope and q_part) else (sid_scope or q_part)
            else:
                target_desc = str(
                    targs.get("url")
                    or targs.get("q")
                    or targs.get("query")
                    or targs.get("source_id")
                    or str(targs.get("code") or targs.get("command") or "")
                ).strip()
            if target_desc and len(step_target_previews) < 4:
                step_target_previews.append(f"{tname}({target_desc})")

            # Detect per-URL partial failures inside batch `web_fetch(url=[u1, u2, ...])` (`P1-R06C`, `P1-R3-06.1`):
            # split ONLY at top-level `Source:` headers and top-level standalone fetch error items (NEVER inside `S#` article body paragraphs,
            # and aligning positionally `1..N` with `batch_urls` so HTTP redirects like `doi.org -> publisher.org` never steal a sibling's 403!).
            # Align batch caps strictly with `benchmarks/public/reports/runtime.py` (`urls[:20]` / `queries[:20]`, `R6-P0-18`)!
            batch_urls = [str(u).strip() for u in targs["url"][:20]] if (tname == "web_fetch" and isinstance(targs.get("url"), list)) else []
            batch_qs = (
                [str(q_sub).strip() for q_sub in targs["q"][:20] if str(q_sub).strip()]
                if (tname == "web_search" and isinstance(targs.get("q"), list))
                else []
            )
            if len(batch_urls or batch_qs) == 1:
                target_desc = (batch_urls or batch_qs)[0]
            if is_err_cid:
                unusable_call_ids.add(cid)
            if len(batch_urls) >= 2:
                top_items: list[tuple[bool, str, str | None]] = []
                for header, item_text in _source_output_items(tname, raw_out, is_err_cid, expected_count=expected_count):
                    if header is not None:
                        top_items.append((True, normalize_doc_url(header.group("url").strip()), None))
                    else:
                        item_text = item_text.strip()
                        top_items.append((False, item_text, detect_tool_failure(tname, item_text, is_err_cid) or "tool_error"))

                any_fetch_ok = False
                if len(top_items) == len(batch_urls):
                    for bu, (ok_item, item_meta, item_fail) in zip(batch_urls, top_items, strict=True):
                        norm_bu = normalize_doc_url(bu)
                        if ok_item:
                            any_fetch_ok = True
                            for fa in self.failed_attempts:
                                if fa.get("tool") == tname and normalize_doc_url(str(fa.get("target") or "")) in {norm_bu, item_meta} and not fa.get("succeeded_step"):
                                    fa["succeeded_step"] = step_num
                        elif item_fail and item_fail != "budget_exhausted":
                            step_failures.append(item_fail)
                            self.failed_attempts.append({
                                "step": step_num,
                                "tool": tname,
                                "target": bu,
                                "outcome": item_fail,
                            })
                else:
                    fetched_hdr_urls = {h_u for ok_i, h_u, _ in top_items if ok_i and h_u}
                    err_items = [(e_txt, e_f) for ok_i, e_txt, e_f in top_items if not ok_i and e_f]
                    unused_ei = 0
                    for bu in batch_urls:
                        norm_bu = normalize_doc_url(bu)
                        if norm_bu and norm_bu in fetched_hdr_urls:
                            any_fetch_ok = True
                            for fa in self.failed_attempts:
                                if fa.get("tool") == tname and normalize_doc_url(str(fa.get("target") or "")) == norm_bu and not fa.get("succeeded_step"):
                                    fa["succeeded_step"] = step_num
                        else:
                            matched_sf = next((ef for et, ef in err_items if bu in et or (norm_bu and norm_bu in et)), None)
                            if matched_sf is None and unused_ei < len(err_items):
                                matched_sf = err_items[unused_ei][1]
                                unused_ei += 1
                            if matched_sf and matched_sf != "budget_exhausted":
                                step_failures.append(matched_sf)
                                self.failed_attempts.append({
                                    "step": step_num,
                                    "tool": tname,
                                    "target": bu,
                                    "outcome": matched_sf,
                                })
                if not any_fetch_ok:
                    unusable_call_ids.add(cid)
                    fail_reason = fail_reason or "tool_error"
                else:
                    fail_reason = None
            elif len(batch_qs) >= 2:
                # Evaluate multi-query `web_search(q=[...])` (`queries[:20]`) supporting `## Direct Answer`, `## Knowledge Graph:`,
                # `## Search Results`, and all-filtered low-value outputs (`R5-P1-09`, `R6-P0-18`)!
                _CAND_SEARCH_HDR_RE = re.compile(
                    r"(?m)^(?:##\s+(?:Direct Answer\b|Knowledge Graph:|Search Results\b)|\[1\]\s+(?:\*\*|Title:)|"
                    r"\[BLOCKED\][^\n]*|Search budget exhausted[^\n]*|No results found[^\n]*|Error:\s+[^\n]+)"
                )
                sub_starts: list[int] = []
                last_search_header = None
                for m_sh in _CAND_SEARCH_HDR_RE.finditer(raw_out):
                    st_pos = m_sh.start()
                    matched_ln = m_sh.group(0)
                    if matched_ln.startswith("## Search Results"):
                        last_search_header = st_pos
                    before_txt = raw_out[:st_pos].rstrip(" \t\r\n")
                    # Within a single sub-query, sections (`Direct Answer` -> `Knowledge Graph` -> `Search Results`) are joined by `\n\n---\n\n`
                    if before_txt.endswith("---"):
                        continue
                    # Within a single `## Search Results` section, `[1] **` follows `## Search Results` (+ optional `(N low-value results filtered)`)
                    if matched_ln.startswith("[1]") and last_search_header is not None:
                        since_prev = raw_out[last_search_header : st_pos].strip()
                        last_search_header = None
                        if re.fullmatch(r"##\s+Search Results(?:\n\([^\n]*filtered\))?", since_prev):
                            continue
                    sub_starts.append(st_pos)
                any_sub_ok = False
                last_sub_fail: str | None = None
                if len(sub_starts) == len(batch_qs):
                    for idx_sq, q_sub in enumerate(batch_qs):
                        s_beg = sub_starts[idx_sq]
                        s_end = sub_starts[idx_sq + 1] if idx_sq + 1 < len(sub_starts) else len(raw_out)
                        sub_body = raw_out[s_beg:s_end].strip()
                        sub_fail = detect_tool_failure(tname, sub_body, is_err_cid)
                        if sub_fail:
                            last_sub_fail = sub_fail
                            step_failures.append(sub_fail)
                            if sub_fail not in {"budget_exhausted", "tool_skipped"}:
                                self.failed_attempts.append({
                                    "step": step_num,
                                    "tool": tname,
                                    "target": q_sub,
                                    "outcome": sub_fail,
                                })
                        elif _has_substantive_web_search_result(sub_body):
                            any_sub_ok = True
                            for fa in self.failed_attempts:
                                if fa.get("tool") == tname and fa.get("target") == q_sub and not fa.get("succeeded_step"):
                                    fa["succeeded_step"] = step_num
                else:
                    no_res_qs = {
                        m_nr.group(1).strip()
                        for m_nr in re.finditer(r"(?im)^No results found(?:\s+for:\s*([^\n]+))?$", raw_out)
                        if m_nr.group(1)
                    }
                    if _has_substantive_web_search_result(raw_out) and "budget exhausted" not in raw_out.lower():
                        any_sub_ok = True
                    for q_sub in batch_qs:
                        if q_sub in no_res_qs:
                            last_sub_fail = "empty_result"
                            step_failures.append("empty_result")
                            self.failed_attempts.append({
                                "step": step_num,
                                "tool": tname,
                                "target": q_sub,
                                "outcome": "empty_result",
                            })
                        elif fail_reason and not any_sub_ok:
                            last_sub_fail = fail_reason
                            step_failures.append(fail_reason)
                            if fail_reason not in {"budget_exhausted", "tool_skipped"}:
                                self.failed_attempts.append({
                                    "step": step_num,
                                    "tool": tname,
                                    "target": q_sub,
                                    "outcome": fail_reason,
                                })
                if any_sub_ok:
                    fail_reason = None
                else:
                    unusable_call_ids.add(cid)
                    fail_reason = last_sub_fail or fail_reason
            elif fail_reason:
                unusable_call_ids.add(cid)
                step_failures.append(fail_reason)
                if fail_reason not in {"budget_exhausted", "tool_skipped"}:
                    self.failed_attempts.append({
                        "step": step_num,
                        "tool": tname,
                        "target": target_desc,
                        "outcome": fail_reason,
                    })
            elif target_desc:
                # Causally mark any earlier transient failure on the exact same (tool, target) as succeeded at `step_num`
                for fa in self.failed_attempts:
                    if fa.get("tool") == tname and fa.get("target") == target_desc and not fa.get("succeeded_step"):
                        fa["succeeded_step"] = step_num

            aid = self.graph.allocate_id()
            ev_id = self.graph.add_evidence({
                "turn_id": asst_turn_id,
                "step": step_num,
                "role": "assistant",
                "tool_call_id": cid,
                "tool_name": tname,
            })
            action_text = f"{tname}: {target_desc}" if target_desc else tname
            if fail_reason:
                action_text += f" -> [{fail_reason}]"
            self.graph.add_belief({
                "id": aid,
                "node_type": "belief",
                "extraction_method": "rule_tool_call",
                "role": "assistant",
                "belief": action_text,
                "stance": "confirmed",
                "confidence": 0.80 if not fail_reason else 0.25,
                "initial_confidence": 0.80 if not fail_reason else 0.25,
                "evidence_confidence": 0.0,
                "factor_confidence": 0.0,
                "tool_name": tname,
                "tool_arguments": targs,
                "tool_call_id": cid,
                "is_failed": bool(fail_reason),
                "failure_reason": fail_reason,
                "step": step_num,
                "created_step": step_num,
                "source": {"turn_id": asst_turn_id, "role": "assistant", "step": step_num},
                "evidence_ids": [ev_id],
                "entities": [],
            })
            cid_to_action_nid[cid] = aid

        # 3. Build 1.5-turn Responses API wire messages & extract beliefs (zero arbitrary char truncation; physical window guard only)
        from agent_core.tokens import estimate_text_tokens

        def _blocks_token_est(blocks: list[dict[str, Any]] | None) -> int:
            if not blocks:
                return 0
            total_b = 0
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "reasoning":
                    ec = str(blk.get("encrypted_content") or "")
                    s_txt = " ".join(
                        str(s.get("text") or "") for s in (blk.get("summary") or ()) if isinstance(s, dict)
                    )
                    total_b += max(len(ec) // 6, estimate_text_tokens(s_txt))
                elif bt == "text":
                    total_b += estimate_text_tokens(str(blk.get("text") or ""))
                elif bt == "function_call":
                    total_b += estimate_text_tokens(str(blk.get("name") or "") + str(blk.get("arguments") or "")) + 12
            return total_b

        org_cfg_local = getattr(self.options, "task_state_organizer", None) if self.options is not None else None
        phys_ctx_limit = (
            int(org_cfg_local.get("context_limit_tokens") or 57_344)
            if isinstance(org_cfg_local, dict)
            else 57_344
        )
        index_to_cid = {idx + 1: cid for idx, cid in enumerate(executed_ids)}
        duplicate_covered_call_ids: set[str] = set()
        capped_by_id: dict[str, str] = {}
        for k, cid in index_to_cid.items():
            if cid in unusable_call_ids:
                continue
            sid = _duplicate_source_read(
                call_meta_by_id.get(cid, {}), raw_output_by_id[cid], self.ingested_source_spans,
                self.fine_ingested_source_spans,
            )
            if sid:
                duplicate_covered_call_ids.add(cid)
                capped_by_id[cid] = (
                    f"[DUPLICATE_ALREADY_EXTRACTED_SPAN: {sid} text in this call was 100% extracted in an "
                    f"earlier confirmed step; emit ZERO evidence_beliefs for call_index={k}, while still "
                    "extracting step_intent and any assistant_beliefs normally.]"
                )
        fresh_ids = [cid for cid in executed_ids if cid not in duplicate_covered_call_ids]
        wire_overhead_tok = (
            estimate_text_tokens(TRUE_BELIEF_SYSTEM_PROMPT)
            + sum(estimate_text_tokens(msg) for msg in capped_by_id.values())
            + estimate_text_tokens(self.original_question)
            + _blocks_token_est(asst_native_blocks)
            + _blocks_token_est(lookahead_blocks)
            + 512
        )
        capped_texts = fit_step_tool_outputs_to_window(
            [raw_output_by_id[cid] for cid in fresh_ids],
            wire_overhead_tokens=wire_overhead_tok,
            context_limit_tokens=phys_ctx_limit,
            reserve_output_tokens=8_192,
        )
        capped_by_id.update(zip(fresh_ids, capped_texts, strict=True))
        call_labels = {
            cid: f"[TARGET Step {step_num} — TARGET_CALL #{k} ({call_meta_by_id.get(cid, {}).get('name') or 'tool'})]\n"
            for k, cid in index_to_cid.items()
        }

        wire_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": TRUE_BELIEF_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Original Research Question:\n{self.original_question}\n\n"
                    f"[The immediately following assistant + tool interaction is TARGET Step {step_num}.]"
                ),
            },
            {"role": "assistant", "content": asst_native_blocks},
        ]
        # Ensure every function_call block in asst_native_blocks has a matching tool output
        seen_fc_ids: set[str] = set()
        for b in native_fc_blocks:
            cid = str(b["call_id"])
            seen_fc_ids.add(cid)
            if cid in capped_by_id:
                wire_msgs.append({"role": "tool", "tool_call_id": cid, "content": call_labels[cid] + capped_by_id[cid]})
            else:
                wire_msgs.append({"role": "tool", "tool_call_id": cid, "content": f"[TARGET Step {step_num} — tool call skipped: exceeded per-turn parallel cap]"})
        for cid in executed_ids:
            if cid not in seen_fc_ids:
                wire_msgs.append({"role": "tool", "tool_call_id": cid, "content": call_labels[cid] + capped_by_id[cid]})

        lookahead_fc = [
            b for b in (lookahead_blocks or [])
            if isinstance(b, dict) and b.get("type") == "function_call" and b.get("call_id")
        ]
        # Preserve native reasoning/text lookahead even when Step t+1 is a tool-free answer/synthesis turn (`R4-P1-12`)!
        has_lookahead = bool(lookahead_blocks)
        if has_lookahead:
            wire_msgs.append({"role": "assistant", "content": lookahead_blocks})
            for b in lookahead_fc:
                wire_msgs.append({
                    "role": "tool",
                    "tool_call_id": str(b["call_id"]),
                    "content": f"[LOOKAHEAD_ONLY (Step {step_num + 1}): tool output omitted; do not extract Step {step_num + 1}.]",
                })

        trigger = f"Extract belief nodes for TARGET Step {step_num} ONLY (`call_index` in 1..{max(1, len(index_to_cid))})."
        if has_lookahead:
            trigger += f" Step {step_num + 1} above is read-only lookahead; do not extract nodes from it."
        trigger += " Return strict JSON only."
        wire_msgs.append({"role": "user", "content": trigger})

        def _validate_extracted_schema(obj: dict[str, Any]) -> None:
            if not isinstance(obj, dict) or not all(k in obj for k in ("step_intent", "assistant_beliefs", "evidence_beliefs")):
                raise ValueError("Extractor JSON missing required root keys (step_intent, assistant_beliefs, evidence_beliefs)")
            if "step_intent" in obj and not isinstance(obj["step_intent"], str):
                raise ValueError("step_intent must be a non-null string")
            if "assistant_beliefs" in obj and not isinstance(obj["assistant_beliefs"], list):
                raise ValueError("assistant_beliefs must be a JSON array (not null)")
            if "evidence_beliefs" in obj and not isinstance(obj["evidence_beliefs"], list):
                raise ValueError("evidence_beliefs must be a JSON array (not null)")
            ab_raw = obj.get("assistant_beliefs")
            eb_raw = obj.get("evidence_beliefs")
            if ab_raw is not None:
                for item in ab_raw:
                    if not isinstance(item, dict):
                        raise ValueError("assistant_beliefs item must be an object")
                    if not isinstance(item.get("belief"), str) or not item["belief"].strip():
                        raise ValueError("assistant_beliefs item requires non-empty string belief")
                    if "stance" in item and item["stance"] is not None and not isinstance(item["stance"], str):
                        raise ValueError("assistant_beliefs.stance must be a string")
                    if item.get("entities") is not None and (
                        not isinstance(item["entities"], list) or not all(isinstance(x, str) for x in item["entities"])
                    ):
                        raise ValueError("assistant_beliefs.entities must be a list of strings")
            if eb_raw is not None:
                for item in eb_raw:
                    if not isinstance(item, dict):
                        raise ValueError("evidence_beliefs item must be an object")
                    if not isinstance(item.get("belief"), str) or not item["belief"].strip():
                        raise ValueError("evidence_beliefs item requires non-empty string belief")
                    if item.get("quote") is not None and not isinstance(item["quote"], str):
                        raise ValueError("evidence_beliefs.quote must be a string or null")
                    if "stance" in item and item["stance"] is not None and not isinstance(item["stance"], str):
                        raise ValueError("evidence_beliefs.stance must be a string")
                    if item.get("entities") is not None and (
                        not isinstance(item["entities"], list) or not all(isinstance(x, str) for x in item["entities"])
                    ):
                        raise ValueError("evidence_beliefs.entities must be a list of strings")
                    if "source_rank" in item and item["source_rank"] is not None:
                        sr = item["source_rank"]
                        if type(sr) is not int or sr < 1:
                            raise ValueError(f"Invalid source_rank={sr!r} in evidence_beliefs (must be int >= 1)")
                    if "cited_source_id" in item and item["cited_source_id"] is not None and not isinstance(item["cited_source_id"], str):
                        raise ValueError("evidence_beliefs.cited_source_id must be a string")
                    if not executed_ids:
                        raise ValueError("Non-empty evidence_beliefs returned when no tool calls executed")
                    k_i = item.get("call_index")
                    if not ((type(k_i) is int and k_i in index_to_cid) or (k_i is None and len(executed_ids) == 1)):
                        raise ValueError(f"Invalid call_index={k_i!r} in evidence_beliefs (valid: 1..{len(index_to_cid)})")

        total_ctx_extract = (
            int(org_cfg_local["total_context_tokens"])
            if (isinstance(org_cfg_local, dict) and org_cfg_local.get("total_context_tokens"))
            else (max(65_536, phys_ctx_limit) if phys_ctx_limit >= 49_152 else max(2_048, phys_ctx_limit + 8_192))
        )
        sent_tool_contents: dict[str, str] = {}
        extracted = call_responses_json(
            self.client,
            self.model,
            wire_msgs,
            effort=self.extract_effort,
            max_output_tokens=8192,
            usage_label=f"s{step_num}.extract:step_beliefs",
            json_validator=_validate_extracted_schema,
            total_context_tokens=total_ctx_extract,
            sent_tool_contents=sent_tool_contents,
        )
        _validate_extracted_schema(extracted)

        # 4. Materialize substantive assistant_beliefs & evidence_beliefs
        new_substantive: list[dict[str, Any]] = []
        for ab in extracted.get("assistant_beliefs") or []:
            if not isinstance(ab, dict):
                continue
            btxt = str(ab.get("belief") or "").strip()
            if not btxt or is_meta_empty_non_belief(btxt):
                continue
            st = str(ab.get("stance") or "possible").strip().lower()
            if st not in STANCE_RANK or st == "unknown":
                st = "possible"
            nid = self.graph.allocate_id()
            ev_meta = {"kind": "assistant_reasoning", "step": step_num, "turn_id": asst_turn_id}
            ev_id = self.graph.add_evidence(ev_meta)
            node = {
                "id": nid,
                "node_type": "belief",
                "role": "assistant",
                "belief": btxt,
                "stance": st,
                "entities": [str(x) for x in (ab.get("entities") or []) if str(x).strip()],
                "step": step_num,
                "created_step": step_num,
                "last_updated_step": step_num,
                "source": {"turn_id": asst_turn_id, "role": "assistant", "step": step_num},
                "evidences_meta": [ev_meta],
                "evidence_ids": [ev_id],
                "merged_from": [],
            }
            self.graph.add_belief(node)
            new_substantive.append(node)

        extracted_tool_call_ids: set[str] = set()
        for eb in extracted.get("evidence_beliefs") or []:
            if not isinstance(eb, dict):
                continue
            btxt = str(eb.get("belief") or "").strip()
            if not btxt or is_meta_empty_non_belief(btxt):
                continue
            k_idx = eb.get("call_index")
            cid = index_to_cid.get(k_idx) if (type(k_idx) is int) else (executed_ids[0] if (k_idx is None and len(executed_ids) == 1) else None)
            if not cid or cid in unusable_call_ids or cid in duplicate_covered_call_ids:
                # Never materialize evidence beliefs from explicit `is_error=True`, skipped, or wholly-failed tool calls (`R5-P0-13`)!
                continue
            st = str(eb.get("stance") or "possible").strip().lower()
            if st not in STANCE_RANK or st == "unknown":
                st = "possible"
            prov = resolve_provenance_deterministic(
                call_meta_by_id.get(cid, {}),
                raw_output_by_id.get(cid, ""),
                eb.get("source_rank"),
                eb.get("cited_source_id"),
                self.source_registry,
                belief_text=btxt,
            )
            if prov.get("rejected_source"):
                continue
            call = call_meta_by_id.get(cid, {})
            ev_meta = {
                **prov,
                "step": step_num,
                "turn_id": tool_turn_id,
                "tool_call_id": cid,
                "tool_name": call.get("name", ""),
            }
            if call.get("name") == "web_fetch":
                ev_meta["fetch_count"] = _expected_fetch_count(call.get("arguments", {}))
            block, base = evidence_subresult(raw_output_by_id[cid], ev_meta)
            ev_meta.update(locate_belief_anchor(
                block, base, ev_meta, eb.get("quote") or "", btxt, eb.get("entities") or [],
            ))
            ev_id = self.graph.add_evidence(ev_meta)
            nid = self.graph.allocate_id()
            node = {
                "id": nid,
                "node_type": "belief",
                "role": "tool",
                "belief": btxt,
                "stance": st,
                "entities": [str(x) for x in (eb.get("entities") or []) if str(x).strip()],
                "step": step_num,
                "created_step": step_num,
                "last_updated_step": step_num,
                "source": {"turn_id": tool_turn_id, "role": "tool", "step": step_num, "tool_call_id": cid},
                "source_id": prov.get("source_id") or "",
                "source_url": prov.get("url") or "",
                "source_host": source_host(prov),
                "evidences_meta": [ev_meta],
                "evidence_ids": [ev_id],
                "merged_from": [],
            }
            self.graph.add_belief(node)
            extracted_tool_call_ids.add(cid)  # The linker may absorb this node into an older belief.
            new_substantive.append(node)
            if cid in cid_to_action_nid:
                self.graph.add_relations([{
                    "from_id": nid,
                    "to_id": cid_to_action_nid[cid],
                    "type": "depends_on",
                    "note": "extracted from tool call",
                    "created_step": step_num,
                }])

        # 5. Single-Step Equivalence Merge & Semantic Edge Linking
        hist_active = [
            n
            for n in self.graph.active()
            if n.get("extraction_method") != "rule_tool_call" and int(n.get("created_step") or 0) < step_num
        ]
        recalled_hist = recall_historical_candidates(
            new_substantive,
            hist_active,
            self.embedder,
            self.reranker,
            max_candidates=36,
            max_per_doc=4,
        )
        has_intra_pair = len(new_substantive) >= 2

        if new_substantive and (recalled_hist or has_intra_pair):
            self._link_and_merge_step(step_num, new_substantive, recalled_hist)

        recompute_graph_confidences(self.graph)

        surviving_step_ids = [
            n["id"]
            for n in self.graph.active()
            if n.get("extraction_method") != "rule_tool_call"
            and (n.get("created_step") == step_num or n.get("last_updated_step") == step_num)
        ]
        step_created_sids = sorted(
            (set(self.source_registry.keys()) - pre_existing_sids),
            key=lambda s: int(s[1:]) if s[1:].isdigit() else 999,
        )
        raw_intent = " ".join(str(extracted.get("step_intent") or "").split()).strip()
        if is_meta_empty_non_belief(raw_intent) or re.search(r"(?:未提供第\s*\d+\s*步|did not provide Step\s*\d+)", raw_intent, re.I):
            raw_intent = ""
        if not raw_intent:
            asst_bs = [
                " ".join(str(ab.get("belief") or "").split()).strip()
                for ab in (extracted.get("assistant_beliefs") or ())
                if isinstance(ab, dict) and str(ab.get("belief") or "").strip()
            ]
            if asst_bs:
                raw_intent = asst_bs[0]
            elif step_target_previews:
                raw_intent = "Execute " + ", ".join(step_target_previews)
        self.step_summaries[step_num] = {
            "step": step_num,
            "step_intent": raw_intent,
            "tools": dict(step_tools_counter),
            "belief_ids": surviving_step_ids,
            "created_sources": step_created_sids,
            "reused_sources": sorted(step_reused_sids, key=lambda s: int(s[1:]) if s[1:].isdigit() else 999),
            "failures": step_failures,
        }

        # Commit only the displayed intervals, after both extraction and linking succeed.
        covered = []
        fine_covered = []
        for cid in fresh_ids:
            call = call_meta_by_id.get(cid, {})
            if cid in unusable_call_ids or call.get("name") != "read_source" or cid not in extracted_tool_call_ids:
                continue
            raw = raw_output_by_id[cid]
            sent = sent_tool_contents.get(cid)
            if sent is None:
                ranges = _visible_ranges(raw, capped_by_id[cid])
            else:
                # A final physical-window clamp can shorten even the pre-fitted wire message.
                label = call_labels[cid]
                ranges = [(a - len(label), b - len(label)) for a, b in _visible_ranges(label + raw, sent)]
            span = _returned_spans(call, raw, ranges)
            covered.append(span)
            # Classify each call before combining parallel reads of the same source.
            if 0 < _span_map_chars(span) <= _FINE_READ_SOURCE_MAX_CHARS:
                fine_covered.append(span)
        delta = merge_source_spans(*covered)
        if delta:
            self.step_summaries[step_num]["source_spans"] = delta
            self.ingested_source_spans = merge_source_spans(self.ingested_source_spans, delta)
        fine_delta = merge_source_spans(*fine_covered)
        if fine_delta:
            self.step_summaries[step_num]["fine_source_spans"] = fine_delta
            self.fine_ingested_source_spans = merge_source_spans(self.fine_ingested_source_spans, fine_delta)

    def _link_and_merge_step(
        self,
        step_num: int,
        new_substantive: list[dict[str, Any]],
        recalled_hist: list[dict[str, Any]],
    ) -> None:
        def _fmt(n: dict[str, Any], max_belief_chars: int | None = None, max_source_chars: int = 180) -> dict[str, Any]:
            b_txt = str(n["belief"])
            if max_belief_chars is not None and len(b_txt) > max_belief_chars:
                b_txt = b_txt[: max(128, max_belief_chars - 24)] + " [...preview...]"
            src_s = compact_source_label(n.get("evidences_meta") or [])
            if len(src_s) > max_source_chars:
                src_s = src_s[: max(64, max_source_chars - 28)] + "..." + src_s[-20:]
            return {
                "id": n["id"],
                "step": n.get("created_step", n.get("step")),
                "role": n["role"],
                "source": src_s,
                "belief": b_txt,
            }

        recalled_id_set = {n["id"] for n in recalled_hist}
        active_conflicts_payload: list[dict[str, Any]] = []
        extra_conflict_nodes: dict[int, dict[str, Any]] = {}
        for rel in self.graph.relations:
            if rel.get("type") != "contradicts" or rel.get("resolved"):
                continue
            cu, cv = rel.get("from_id"), rel.get("to_id")
            if cu not in self.graph.beliefs or cv not in self.graph.beliefs:
                continue
            if cu in recalled_id_set or cv in recalled_id_set:
                active_conflicts_payload.append({
                    "relation_id": rel["id"],
                    "from": cu,
                    "to": cv,
                    "note": rel.get("note", ""),
                })
                if cu not in recalled_id_set and self.graph.beliefs[cu].get("extraction_method") != "rule_tool_call":
                    extra_conflict_nodes[cu] = self.graph.beliefs[cu]
                if cv not in recalled_id_set and self.graph.beliefs[cv].get("extraction_method") != "rule_tool_call":
                    extra_conflict_nodes[cv] = self.graph.beliefs[cv]

        full_hist = sorted(
            [*recalled_hist, *extra_conflict_nodes.values()],
            key=lambda n: n["id"],
        )

        def _scoped_conflicts_for(
            cands_h: list[dict[str, Any]],
            max_note_chars: int | None = None,
        ) -> list[dict[str, Any]]:
            cand_h_ids = {int(n["id"]) for n in cands_h}
            out_c: list[dict[str, Any]] = []
            for c in active_conflicts_payload:
                if int(c["from"]) in cand_h_ids and int(c["to"]) in cand_h_ids:
                    nt = str(c.get("note") or "")
                    if max_note_chars is not None and len(nt) > max_note_chars:
                        nt = nt[: max(32, max_note_chars - 16)] + "..."
                    out_c.append({**c, "note": nt})
            return out_c

        def _build_link_payload(
            cands_h: list[dict[str, Any]],
            max_belief_chars: int | None = None,
            cands_new: list[dict[str, Any]] | None = None,
            max_source_chars: int = 180,
            max_note_chars: int | None = None,
        ) -> str:
            eff_new = new_substantive if cands_new is None else cands_new
            eff_note_cap = max_note_chars if max_note_chars is not None else (max(96, min(360, max_belief_chars)) if max_belief_chars is not None else None)
            scoped_conflicts = _scoped_conflicts_for(cands_h, max_note_chars=eff_note_cap)
            scoped_conf_sec = (
                "\n\n## ACTIVE_CONFLICTS\n"
                + json.dumps(scoped_conflicts, ensure_ascii=False, indent=2)
                if scoped_conflicts
                else ""
            )
            return (
                "## HISTORICAL_BELIEFS\n"
                + json.dumps([_fmt(n, max_belief_chars, max_source_chars=max_source_chars) for n in cands_h], ensure_ascii=False, indent=2)
                + "\n\n## NEW_BELIEFS\n"
                + json.dumps([_fmt(n, max_belief_chars, max_source_chars=max_source_chars) for n in eff_new], ensure_ascii=False, indent=2)
                + scoped_conf_sec
                + "\n\nIdentify same-role propositional `equivalents`, substantive `relations` (`contradicts`, `supplements`, `depends_on`), and any `resolved_conflicts`. Strict JSON only."
            )

        user_payload = _build_link_payload(full_hist)
        # Physical window ceiling guard (~42K input tokens so input + 16K retry max_output_tokens stays within 65K):
        # NEVER drop same-source historical nodes (`P1-R01`): drop cross-doc candidates first, and if same-doc + conflict
        # candidates alone still exceed 42K, evaluate them in window-safe batches so 100% of same-doc pairs are compared!
        from agent_core.tokens import estimate_text_tokens

        org_cfg_link = getattr(self.options, "task_state_organizer", None) if self.options is not None else None
        phys_ctx_link = (
            int(org_cfg_link.get("context_limit_tokens") or 57_344)
            if isinstance(org_cfg_link, dict)
            else 57_344
        )
        total_ctx_link = (
            int(org_cfg_link["total_context_tokens"])
            if (isinstance(org_cfg_link, dict) and org_cfg_link.get("total_context_tokens"))
            else (max(65_536, phys_ctx_link) if phys_ctx_link >= 49_152 else max(2_048, phys_ctx_link + 8_192))
        )

        new_doc_keys_link = set().union(*(_all_node_doc_keys(nn) for nn in new_substantive)) if new_substantive else set()
        protected_conf_ids = {int(c["from"]) for c in active_conflicts_payload} | {int(c["to"]) for c in active_conflicts_payload}
        same_doc_ids = {
            int(hn["id"])
            for hn in full_hist
            if new_doc_keys_link and (_all_node_doc_keys(hn) & new_doc_keys_link)
        }
        must_keep_hist_ids = protected_conf_ids | same_doc_ids

        link_in_budget = min(42_000, max(512, int(total_ctx_link * 0.65)))
        max_link_input_tok = max(384, link_in_budget - estimate_text_tokens(CROSS_STEP_EDGE_SYSTEM_PROMPT_V2))
        if estimate_text_tokens(user_payload) > max_link_input_tok:
            new_terms = set().union(*(extract_cjk_aware_terms(str(nn.get("belief") or "")) for nn in new_substantive))
            ranked_cross_drop = sorted(
                [n for n in full_hist if int(n["id"]) not in must_keep_hist_ids],
                key=lambda hn: (len(new_terms & extract_cjk_aware_terms(str(hn.get("belief") or ""))), int(hn["id"])),
            )
            trimmed_hist = list(full_hist)
            while ranked_cross_drop and estimate_text_tokens(user_payload) > max_link_input_tok:
                drop_n = ranked_cross_drop.pop(0)
                trimmed_hist = [x for x in trimmed_hist if x["id"] != drop_n["id"]]
                user_payload = _build_link_payload(trimmed_hist)
            full_hist = trimmed_hist

        def _validate_linker_schema(obj: dict[str, Any]) -> None:
            if (
                not isinstance(obj, dict)
                or "equivalents" not in obj
                or "relations" not in obj
                or not ("resolved_conflicts" in obj or "resolved_conflict_ids" in obj)
            ):
                raise ValueError("Linker JSON missing required root keys (equivalents, relations, resolved_conflicts)")
            for k_arr in ("equivalents", "relations", "resolved_conflicts"):
                if k_arr in obj and not isinstance(obj[k_arr], list):
                    raise ValueError(f"Linker {k_arr} must be a JSON array (not null)")
                v_arr = obj.get(k_arr)
                if v_arr is not None:
                    for el in v_arr:
                        if not isinstance(el, dict):
                            raise ValueError(f"Linker {k_arr} element must be an object")
                        if k_arr == "equivalents":
                            if type(el.get("new_id")) is not int or type(el.get("target_id")) is not int:
                                raise ValueError("Linker equivalents element requires int new_id and target_id")
                            if not isinstance(el.get("merged_belief"), str) or not el["merged_belief"].strip():
                                raise ValueError("Linker equivalents.merged_belief must be a non-empty string")
                        elif k_arr == "relations":
                            if type(el.get("from")) is not int or type(el.get("to")) is not int or not isinstance(el.get("type"), str):
                                raise ValueError("Linker relations element requires int from/to and string type")
                            if el["type"].strip().lower() not in {"contradicts", "supplements", "depends_on"}:
                                raise ValueError(f"Invalid Linker relation type: {el['type']!r}")
                            if "note" in el and el["note"] is not None and not isinstance(el["note"], str):
                                raise ValueError("Linker relations.note must be a string")
                        elif k_arr == "resolved_conflicts":
                            if type(el.get("relation_id")) is not int or type(el.get("resolved_by")) is not int:
                                raise ValueError("Linker resolved_conflicts element requires int relation_id and resolved_by")
                            if not isinstance(el.get("resolution"), str) or not el["resolution"].strip():
                                raise ValueError("Linker resolved_conflicts element requires non-empty string resolution")

        # Shard `new_substantive` into window-safe `new_chunks` (`<= 55%` of `max_link_input_tok` each) so huge `NEW_BELIEFS`
        # NEVER produce 0 batches or force destructive mid-JSON truncation (`R5-P0-19`)!
        new_chunk_cap = max(256, int(max_link_input_tok * 0.55))
        new_chunks: list[list[dict[str, Any]]] = []
        if estimate_text_tokens(_build_link_payload([], max_belief_chars=512, cands_new=new_substantive)) <= new_chunk_cap:
            new_chunks.append(list(new_substantive))
        else:
            cur_nc: list[dict[str, Any]] = []
            for nn in new_substantive:
                if cur_nc and estimate_text_tokens(_build_link_payload([], max_belief_chars=512, cands_new=[*cur_nc, nn])) > new_chunk_cap:
                    new_chunks.append(cur_nc)
                    cur_nc = [nn]
                else:
                    cur_nc.append(nn)
            if cur_nc:
                new_chunks.append(cur_nc)
            # Overlap the first anchor node of each earlier chunk into the next chunk so cross-chunk intra-step duplicates can merge
            if len(new_chunks) >= 2:
                anchor_carry = new_chunks[0][0]
                for ci in range(1, len(new_chunks)):
                    if all(x["id"] != anchor_carry["id"] for x in new_chunks[ci]):
                        new_chunks[ci] = [anchor_carry, *new_chunks[ci]]

        # Co-place active conflict connected components via Union-Find (`R4-P1-07`) AND split oversized components/batches
        # + append supplementary 2-node conflict mini-batches so 100% of active conflicts fit within `max_link_input_tok` (`R4-P1-11B`, `R5-P0-19`)!
        hist_by_id = {int(n["id"]): n for n in full_hist}
        uf_parent = {hid: hid for hid in hist_by_id}

        def _uf_find(x: int) -> int:
            while uf_parent[x] != x:
                uf_parent[x] = uf_parent[uf_parent[x]]
                x = uf_parent[x]
            return x

        def _uf_union(a: int, b: int) -> None:
            ra, rb = _uf_find(a), _uf_find(b)
            if ra != rb:
                if ra < rb:
                    uf_parent[rb] = ra
                else:
                    uf_parent[ra] = rb

        for c_item in active_conflicts_payload:
            cu_i, cv_i = int(c_item["from"]), int(c_item["to"])
            if cu_i in uf_parent and cv_i in uf_parent:
                _uf_union(cu_i, cv_i)

        comp_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for hn in full_hist:
            hid = int(hn["id"])
            comp_groups[_uf_find(hid)].append(hn)

        ref_new_for_pack = new_chunks[0] if new_chunks else new_substantive
        pack_units: list[list[dict[str, Any]]] = []
        for _root_id, grp_nodes in sorted(comp_groups.items(), key=lambda kv: (0 if len(kv[1]) > 1 else 1, kv[0])):
            if len(grp_nodes) <= 1 or estimate_text_tokens(_build_link_payload(grp_nodes, cands_new=ref_new_for_pack)) <= max_link_input_tok:
                pack_units.append(grp_nodes)
            else:
                sub_u: list[dict[str, Any]] = []
                for gn in grp_nodes:
                    if sub_u and estimate_text_tokens(_build_link_payload([*sub_u, gn], max_belief_chars=512, cands_new=ref_new_for_pack)) > max_link_input_tok:
                        pack_units.append(sub_u)
                        sub_u = [gn]
                    else:
                        sub_u.append(gn)
                if sub_u:
                    pack_units.append(sub_u)

        raw_batches: list[list[dict[str, Any]]] = []
        if len(new_chunks) == 1 and estimate_text_tokens(user_payload) <= max_link_input_tok:
            raw_batches.append(full_hist)
        elif not pack_units:
            # Guarantee at least one `[]` historical batch when `full_hist == []` so intra-step `NEW_BELIEFS` comparison ALWAYS runs (`R5-P0-19`)!
            raw_batches.append([])
        else:
            cur_batch: list[dict[str, Any]] = []
            for unit in pack_units:
                trial = [*cur_batch, *unit]
                if cur_batch and estimate_text_tokens(_build_link_payload(trial, cands_new=ref_new_for_pack)) > max_link_input_tok:
                    raw_batches.append(sorted(cur_batch, key=lambda n: int(n["id"])))
                    cur_batch = list(unit)
                else:
                    cur_batch = trial
            if cur_batch:
                raw_batches.append(sorted(cur_batch, key=lambda n: int(n["id"])))

        hist_batches: list[list[dict[str, Any]]] = []
        pending_q = list(raw_batches)
        while pending_q:
            cand_b = pending_q.pop(0)
            if len(cand_b) > 1 and estimate_text_tokens(_build_link_payload(cand_b, max_belief_chars=256, cands_new=ref_new_for_pack)) > max_link_input_tok:
                mid_b = max(1, len(cand_b) // 2)
                pending_q.insert(0, cand_b[mid_b:])
                pending_q.insert(0, cand_b[:mid_b])
            else:
                hist_batches.append(cand_b)

        covered_rids: set[int] = set()
        for hb in hist_batches:
            covered_rids.update(int(c["relation_id"]) for c in _scoped_conflicts_for(hb) if type(c.get("relation_id")) is int)
        for c_item in active_conflicts_payload:
            rid_c = c_item.get("relation_id")
            cu_i, cv_i = int(c_item["from"]), int(c_item["to"])
            if type(rid_c) is int and rid_c not in covered_rids and cu_i in hist_by_id and cv_i in hist_by_id:
                pair_batch = sorted([hist_by_id[cu_i], hist_by_id[cv_i]], key=lambda n: int(n["id"]))
                hist_batches.append(pair_batch)
                covered_rids.update(int(c["relation_id"]) for c in _scoped_conflicts_for(pair_batch) if type(c.get("relation_id")) is int)

        # Build concrete `(h_batch, n_chunk)` work pairs and split any still-oversized pair BEFORE `call_responses_json` (`allow_input_trim=False`, `R5-P0-19`)
        work_pairs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = [
            (hb, nc)
            for nc in new_chunks
            for hb in hist_batches
            if hb or len(nc) >= 2
        ]
        safe_pairs: list[tuple[list[dict[str, Any]], list[dict[str, Any]], str]] = []
        while work_pairs:
            hb_cur, nc_cur = work_pairs.pop(0)
            b_payload = _build_link_payload(hb_cur, cands_new=nc_cur)
            b_char_cap = 8_000
            while estimate_text_tokens(b_payload) > max_link_input_tok and b_char_cap >= 128:
                b_payload = _build_link_payload(hb_cur, max_belief_chars=b_char_cap, cands_new=nc_cur)
                b_char_cap //= 2
            if estimate_text_tokens(b_payload) > max_link_input_tok:
                if len(hb_cur) > 1:
                    mh = max(1, len(hb_cur) // 2)
                    work_pairs.insert(0, (hb_cur[mh:], nc_cur))
                    work_pairs.insert(0, (hb_cur[:mh], nc_cur))
                    continue
                if len(nc_cur) >= 3:
                    split_idx = max(2, (len(nc_cur) + 1) // 2)
                    work_pairs.insert(0, (hb_cur, [nc_cur[0], *nc_cur[split_idx:]]))
                    work_pairs.insert(0, (hb_cur, nc_cur[:split_idx]))
                    continue
                if hb_cur and len(nc_cur) == 2:
                    work_pairs.insert(0, ([], [nc_cur[0], nc_cur[1]]))
                    work_pairs.insert(0, (hb_cur, [nc_cur[1]]))
                    work_pairs.insert(0, (hb_cur, [nc_cur[0]]))
                    continue
                b_payload = _build_link_payload(hb_cur, max_belief_chars=64, cands_new=nc_cur, max_source_chars=48, max_note_chars=64)
            safe_pairs.append((hb_cur, nc_cur, b_payload))

        # Post-`safe_pairs` coverage closure (`R6-P1-09`):
        # 1) Guarantee 100% of `active_conflicts_payload` `relation_id`s appear in `ACTIVE_CONFLICTS` of at least one `safe_pairs` batch!
        final_shown_rids: set[int] = {
            int(c["relation_id"])
            for hb_s, _nc_s, _pl_s in safe_pairs
            for c in _scoped_conflicts_for(hb_s)
            if type(c.get("relation_id")) is int
        }
        ref_nc_min = [new_substantive[0]] if new_substantive else []
        for c_item in active_conflicts_payload:
            rid_c = c_item.get("relation_id")
            cu_i, cv_i = int(c_item["from"]), int(c_item["to"])
            if type(rid_c) is int and rid_c not in final_shown_rids and cu_i in hist_by_id and cv_i in hist_by_id and ref_nc_min:
                pair_hb = sorted([hist_by_id[cu_i], hist_by_id[cv_i]], key=lambda n: int(n["id"]))
                cp_pl = _build_link_payload(pair_hb, max_belief_chars=128, cands_new=ref_nc_min, max_source_chars=48, max_note_chars=96)
                if estimate_text_tokens(cp_pl) > max_link_input_tok:
                    cp_pl = _build_link_payload(pair_hb, max_belief_chars=64, cands_new=ref_nc_min, max_source_chars=36, max_note_chars=48)
                safe_pairs.append((pair_hb, ref_nc_min, cp_pl))
                final_shown_rids.update(
                    int(c["relation_id"])
                    for c in _scoped_conflicts_for(pair_hb)
                    if type(c.get("relation_id")) is int
                )

        # 2) Guarantee every cross-chunk same-role `new_substantive` candidate pair (sharing doc key, number, entity, or lexical term) co-appears in >=1 batch!
        if len(new_substantive) >= 2:
            co_seen_new: set[tuple[int, int]] = set()
            for _hb_s, nc_s, _pl_s in safe_pairs:
                nc_ids = sorted(int(n["id"]) for n in nc_s)
                for idx_a, id_a in enumerate(nc_ids):
                    for id_b in nc_ids[idx_a + 1 :]:
                        co_seen_new.add((id_a, id_b))
            new_meta_cache = {
                int(nn["id"]): (
                    nn,
                    nn.get("role"),
                    _all_node_doc_keys(nn),
                    extract_lossless_numeric_tokens(str(nn.get("belief") or "")),
                    extract_cjk_aware_terms(str(nn.get("belief") or "")),
                )
                for nn in new_substantive
            }
            new_sorted_ids = sorted(new_meta_cache.keys())
            uncovered_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for idx_a, id_a in enumerate(new_sorted_ids):
                na, ra, dka, numa, terma = new_meta_cache[id_a]
                for id_b in new_sorted_ids[idx_a + 1 :]:
                    if (id_a, id_b) in co_seen_new:
                        continue
                    nb, rb, dkb, numb, termb = new_meta_cache[id_b]
                    if ra == rb and ((dka & dkb) or (numa & numb) or (terma & termb)):
                        uncovered_pairs.append((na, nb))
            for na, nb in uncovered_pairs:
                pa, pb = int(na["id"]), int(nb["id"])
                if (pa, pb) in co_seen_new:
                    continue
                pair_nc = [na, nb]
                np_pl = _build_link_payload([], max_belief_chars=256, cands_new=pair_nc, max_source_chars=64)
                if estimate_text_tokens(np_pl) > max_link_input_tok:
                    np_pl = _build_link_payload([], max_belief_chars=64, cands_new=pair_nc, max_source_chars=36)
                safe_pairs.append(([], pair_nc, np_pl))
                co_seen_new.add((min(pa, pb), max(pa, pb)))

        eparsed: dict[str, list[Any]] = {"equivalents": [], "relations": [], "resolved_conflicts": []}
        for b_idx, (h_batch, n_chunk, b_payload) in enumerate(safe_pairs):
            batch_new_ids = {int(n["id"]) for n in n_chunk}
            batch_hist_ids = {int(n["id"]) for n in h_batch}
            batch_visible_ids = batch_hist_ids | batch_new_ids
            batch_shown_rids = {
                int(c["relation_id"])
                for c in _scoped_conflicts_for(h_batch)
                if type(c.get("relation_id")) is int
            }
            lbl_sfx = f"_b{b_idx + 1}" if len(safe_pairs) > 1 else ""
            sub_parsed = call_responses_json(
                self.client,
                self.model,
                [
                    {"role": "system", "content": CROSS_STEP_EDGE_SYSTEM_PROMPT_V2},
                    {"role": "user", "content": b_payload},
                ],
                effort=self.link_effort,
                max_output_tokens=8192,
                usage_label=f"s{step_num}.link:merge_and_edges{lbl_sfx}",
                json_validator=_validate_linker_schema,
                total_context_tokens=total_ctx_link,
                allow_input_trim=False,
            )
            _validate_linker_schema(sub_parsed)
            # Strictly scope `equivalents`, `relations`, AND `resolved_conflicts` to IDs actually serialized in `b_payload` (`R4-P1-10`, `R5-P0-19`)!
            for eq_item in (sub_parsed.get("equivalents") or ()):
                if (
                    isinstance(eq_item, dict)
                    and eq_item.get("new_id") in batch_new_ids
                    and eq_item.get("target_id") in batch_visible_ids
                ):
                    eparsed["equivalents"].append(eq_item)
            for rel_item in (sub_parsed.get("relations") or ()):
                if (
                    isinstance(rel_item, dict)
                    and rel_item.get("from") in batch_new_ids
                    and rel_item.get("to") in batch_visible_ids
                ):
                    eparsed["relations"].append(rel_item)
            for rc_item in (sub_parsed.get("resolved_conflicts") or ()):
                if (
                    isinstance(rc_item, dict)
                    and type(rc_item.get("relation_id")) is int
                    and rc_item["relation_id"] in batch_shown_rids
                    and rc_item.get("resolved_by") in batch_new_ids
                ):
                    eparsed["resolved_conflicts"].append(rc_item)

        new_id_set = {n["id"] for n in new_substantive}
        hist_id_set = {n["id"] for n in full_hist}
        merged_new_to_target: dict[int, int] = {}
        lossless_rejected_pairs: list[tuple[int, int]] = []

        def _canon_id(nid_x: int) -> int:
            cur = nid_x
            visited_c = {cur}
            while cur in merged_new_to_target:
                nxt = merged_new_to_target[cur]
                if nxt in visited_c:
                    break
                visited_c.add(nxt)
                cur = nxt
            return cur

        for eq in eparsed.get("equivalents") or []:
            if not isinstance(eq, dict):
                continue
            raw_new = eq.get("new_id")
            raw_tgt = eq.get("target_id")
            if type(raw_new) is not int or type(raw_tgt) is not int or raw_new not in new_id_set:
                continue
            # Resolve `raw_new` through `_canon_id` so an intra-step merged new node (`101 -> 100` in batch 1)
            # can still merge into a historical target (`100 -> 50`) in batch 2 (`P1-R3-06.5`)!
            nid_new = _canon_id(raw_new)
            if nid_new not in new_id_set or nid_new in merged_new_to_target:
                continue
            nid_tgt = _canon_id(raw_tgt)
            if nid_tgt == nid_new:
                continue
            if nid_tgt not in hist_id_set and nid_tgt not in new_id_set:
                continue
            # When merging two NEW_BELIEFS from the same step, keep the lower ID as canonical
            if nid_tgt in new_id_set and nid_tgt > nid_new and nid_tgt not in merged_new_to_target:
                nid_new, nid_tgt = nid_tgt, nid_new
            n_new = self.graph.beliefs.get(nid_new)
            n_tgt = self.graph.beliefs.get(nid_tgt)
            if not n_new or not n_tgt or n_new.get("role") != n_tgt.get("role"):
                continue

            old_txt = str(n_tgt.get("belief") or "")
            new_txt = str(n_new.get("belief") or "")
            old_stance = str(n_tgt.get("stance") or "possible")
            old_entities = list(n_tgt.get("entities") or [])
            new_entities = list(n_new.get("entities") or [])
            combined_entities = list(dict.fromkeys([*old_entities, *new_entities]))
            merged_txt = str(eq.get("merged_belief") or "").strip()
            if not merged_txt:
                # Never replace missing/empty `merged_belief` with `old_txt` (which silently deletes `new_txt` qualifiers — `R5-P0-12`)!
                continue

            # Deterministic lossless equivalence guard (`P0-R08`, `P0-R11`, `P0-R12`): reject destructive merge if `merged_txt`
            # drops any signed/unit number, technical identifier, quoted span, named entity, polarity, or exception clause!
            if not is_lossless_proposition_cover(old_txt, old_entities, merged_txt, combined_entities):
                lossless_rejected_pairs.append((nid_new, nid_tgt))
                continue
            if not is_lossless_proposition_cover(new_txt, new_entities, merged_txt, combined_entities):
                lossless_rejected_pairs.append((nid_new, nid_tgt))
                continue

            # Record pre-merge text/stance/entities history so causal slicing `as_of_step = k < step_num` reconstructs exact pre-merge state (`P0-R05`)
            if int(n_tgt.get("created_step") or 0) < step_num:
                n_tgt.setdefault("belief_history", []).append({
                    "before_step": step_num,
                    "belief": old_txt,
                    "stance": old_stance,
                    "entities": old_entities,
                })

            n_tgt["belief"] = merged_txt
            if STANCE_RANK.get(str(n_new.get("stance")), 0) > STANCE_RANK.get(old_stance, 0):
                n_tgt["stance"] = n_new["stance"]
            n_tgt["evidences_meta"] = merge_evidence_metas(
                n_tgt.get("evidences_meta") or [],
                n_new.get("evidences_meta") or [],
            )
            # Union all raw evidence_ids so bcg_recover & causal slicing can trace every merged step's raw evidence record
            seen_eids = list(dict.fromkeys([*(n_tgt.get("evidence_ids") or []), *(n_new.get("evidence_ids") or [])]))
            n_tgt["evidence_ids"] = seen_eids
            for evm in n_tgt["evidences_meta"]:
                if evm.get("source_id") and not n_tgt.get("source_id"):
                    n_tgt["source_id"] = evm["source_id"]
                if evm.get("url") and not n_tgt.get("source_url"):
                    n_tgt["source_url"] = evm["url"]
                    n_tgt["source_host"] = source_host(evm)
            n_tgt["entities"] = combined_entities
            n_tgt.setdefault("merged_from", []).append(nid_new)
            n_tgt["last_updated_step"] = step_num

            self.graph.remove_belief(nid_new)
            merged_new_to_target[nid_new] = nid_tgt
            self.graph.remap_relations({nid_new: nid_tgt})
            self.graph.merges.append({
                "step": step_num,
                "absorbed_id": nid_new,
                "canonical_id": nid_tgt,
                "old_canonical_belief": old_txt,
                "absorbed_belief": new_txt,
                "merged_belief": merged_txt,
                "stance": n_tgt["stance"],
            })

        surviving_new = new_id_set - set(merged_new_to_target.keys())
        touched_canonical = {_canon_id(t) for t in merged_new_to_target.values()}
        cand_by_from: dict[int, list[dict[str, Any]]] = defaultdict(list)

        for rel in eparsed.get("relations") or []:
            if not isinstance(rel, dict):
                continue
            raw_u, raw_v = rel.get("from"), rel.get("to")
            if type(raw_u) is not int or type(raw_v) is not int:
                continue
            u = _canon_id(raw_u)
            v = _canon_id(raw_v)
            rt = str(rel.get("type") or "").strip().lower()
            if rt not in {"contradicts", "supplements", "depends_on"} or u == v:
                continue
            if u not in surviving_new and u not in touched_canonical:
                continue
            if v not in hist_id_set and v not in surviving_new and v not in touched_canonical:
                continue
            nu = self.graph.beliefs.get(u)
            nv = self.graph.beliefs.get(v)
            if not nu or not nv:
                continue
            if rt == "supplements" and nu.get("role") == "tool" and nv.get("role") == "tool":
                dks_u = _all_node_doc_keys(nu)
                dks_v = _all_node_doc_keys(nv)
                if dks_u and dks_v and (dks_u & dks_v):
                    continue
            cand_by_from[u].append({
                "from_id": u,
                "to_id": v,
                "type": rt,
                "note": str(rel.get("note") or "").strip(),
                "created_step": step_num,
            })

        # Enforce CUMULATIVE sparse per-node outgoing budget (`P1-R07`): at most 2 semantic non-conflict
        # (`depends_on` prioritized over `supplements`) + 1 `contradicts` edge per canonical node (excluding `rule_tool_call` edges)!
        existing_sem_non_conf: Counter[int] = Counter()
        existing_sem_conf: Counter[int] = Counter()
        existing_edge_keys: set[tuple[int, int, str]] = set()
        for er in self.graph.relations:
            eu, ev_t, ert = er.get("from_id"), er.get("to_id"), str(er.get("type") or "")
            if type(eu) is not int or type(ev_t) is not int:
                continue
            existing_edge_keys.add((eu, ev_t, ert))
            tn = self.graph.beliefs.get(ev_t)
            if tn and tn.get("extraction_method") == "rule_tool_call":
                continue
            if ert == "contradicts":
                existing_sem_conf[eu] += 1
            elif ert in {"depends_on", "supplements"}:
                existing_sem_non_conf[eu] += 1

        to_add: list[dict[str, Any]] = []
        for u_id, rlist in cand_by_from.items():
            dedup_rlist: list[dict[str, Any]] = []
            seen_u_keys = set(existing_edge_keys)
            for cand_r in rlist:
                ck = (int(cand_r["from_id"]), int(cand_r["to_id"]), str(cand_r["type"]))
                if ck not in seen_u_keys:
                    seen_u_keys.add(ck)
                    dedup_rlist.append(cand_r)
            non_conf = [r for r in dedup_rlist if r["type"] != "contradicts"]
            non_conf.sort(key=lambda r: 0 if r["type"] == "depends_on" else 1)
            confs = [r for r in dedup_rlist if r["type"] == "contradicts"]
            rem_nc = max(0, 2 - existing_sem_non_conf[u_id])
            rem_c = max(0, 1 - existing_sem_conf[u_id])
            to_add.extend(non_conf[:rem_nc])
            to_add.extend(confs[:rem_c])
        if to_add:
            self.graph.add_relations(to_add)

        shown_conflict_rids = {int(c["relation_id"]) for c in active_conflicts_payload if type(c.get("relation_id")) is int}
        active_conflict_by_id = {
            rel["id"]: rel
            for rel in self.graph.relations
            if rel.get("type") == "contradicts" and not rel.get("resolved") and rel["id"] in shown_conflict_rids
        }
        ev_table_now = build_evidence_table(self.graph)
        for rc in eparsed.get("resolved_conflicts") or []:
            if not isinstance(rc, dict):
                continue
            rid = rc.get("relation_id")
            raw_by = rc.get("resolved_by")
            res_note = " ".join(str(rc.get("resolution") or "").split()).strip()
            if type(rid) is not int or rid not in active_conflict_by_id or not res_note:
                continue
            # Resolver must originate from a genuine Step `step_num` belief (`raw_by in new_id_set`), not an untouched old node (`P1-R07`)
            if type(raw_by) is not int or raw_by not in new_id_set:
                continue
            by_id = _canon_id(raw_by)
            if type(by_id) is not int or by_id not in self.graph.beliefs:
                continue
            rel_obj = active_conflict_by_id[rid]
            if by_id in {rel_obj.get("from_id"), rel_obj.get("to_id")}:
                continue
            by_node = self.graph.beliefs[by_id]
            # Only authoritative reasoning (`thought`) or `primary_doc` beliefs may reconcile an active conflict (Paper §3.2)
            if classify_node_evidence_form(by_node, evidence_table=ev_table_now) not in {"thought", "primary_doc"}:
                continue
            rel_obj["resolved"] = True
            rel_obj["resolved_by"] = by_id
            rel_obj["resolution_note"] = res_note
            rel_obj["resolved_step"] = step_num

    def maybe_organize_task_state(self) -> bool:
        """Run task organizer at the end of a client push (skipping intermediate catch-up or explicitly suppressed pushes)."""
        try:
            if self._suppress_organizer or (self._uses_context_state_protocol and not self._step_had_context_state):
                return False
            from .task_organizer import run_organizer_if_due

            return run_organizer_if_due(self)
        finally:
            self._suppress_organizer = self._catchup_only = False
            self._catchup_target_fold = 0

    def extra_snapshot_fields(self) -> dict[str, Any]:
        from .task_organizer import _get_org_cfg

        cfg = _get_org_cfg(self)
        return {
            "engine": "belief_v2",
            # Advertise only the two public thresholds so the client can apply the same gate.
            "catchup_policy": {k: cfg[k] for k in ("catchup_debt_steps", "write_lock_catchup_prefix_ratio") if k in cfg},
            "ingested_steps": self._step_counter,
            "user_turns_count": len(self._ingested_user_turns),
            "user_sequence_digests": list(self._ingested_user_digests),
            "ingested_source_spans": copy.deepcopy(self.ingested_source_spans),
            "fine_ingested_source_spans": copy.deepcopy(self.fine_ingested_source_spans),
            "cached_sources_registry": copy.deepcopy(self.source_registry),
            "failed_attempts_log": copy.deepcopy(self.failed_attempts),
            "step_summaries": copy.deepcopy(self.step_summaries),
        }

    def finalize(
        self,
        *,
        extra_meta: dict[str, Any] | None = None,
        pricing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.graph.snapshot(
            extra={
                **self.extra_snapshot_fields(),
                "problem_id": self.item_id,
                "item_id": self.item_id,
                "finalized": True,
                "meta": {**(self.item_meta or {}), **(extra_meta or {})},
                "token_usage": llm.USAGE.summary(pricing),
            }
        )
