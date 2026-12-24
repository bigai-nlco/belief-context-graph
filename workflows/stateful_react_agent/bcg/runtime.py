"""Transactional BCG context projection and source recovery for ReAct."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from frontier_agent.core.loop_types import (
    AgentLoopResult,
    BaseObserver,
    Intervention,
    ToolResult,
    TurnContext,
)
from frontier_agent.core.messages import Message, system_msg
from frontier_agent.core.runtime.loop._response import extract_final_content
from frontier_agent.core.tool import Tool, tool

from .client import GraphBackend, GraphError, HttpGraphBackend
from .messages import (
    Projection,
    Step,
    UnsupportedHistory,
    _has_any_tool_call_attempt,
    has_explicit_user_provenance,
    is_bcg_finalization_audit_nudge,
    is_truncation_continuation_nudge,
    split_truncation_continuation_tail,
    text_content,
    valid_message_metadata,
)
from .settings import BCGSettings
from .prefix_graph import PREFIX_GRAPH_CONTEXT_GUIDE
from .window import WindowLimits, WindowRequest

logger = logging.getLogger(__name__)

# BCG's focused selector reserves source turn 1 for the initial user request.
# System turns are skipped by extraction, so this marker costs no model tokens.
GRAPH_PREAMBLE = {"role": "system", "content": "FrontierAgent ReAct session memory."}

CONTEXT_GUIDE = PREFIX_GRAPH_CONTEXT_GUIDE


def _nodes(snapshot: dict[str, Any]) -> dict[int, dict[str, Any]]:
    nodes = snapshot.get("nodes")
    if nodes is None:
        beliefs, decisions = snapshot.get("beliefs", []), snapshot.get("decisions", [])
        if not isinstance(beliefs, list) or not isinstance(decisions, list):
            raise GraphError("invalid_graph_nodes")
        nodes = beliefs + decisions
    if not isinstance(nodes, list):
        raise GraphError("invalid_graph_nodes")
    return {
        node["id"]: node for node in nodes if isinstance(node, dict) and type(node.get("id")) is int
    }


class PreserveTranscriptPolicy:
    """Disable destructive legacy compaction, not BCG's per-request projection."""

    def should_compact(self, turn: int, messages: list[Message], estimated_tokens: int) -> bool:
        return False

    def compact(self, messages: list[Message], keep_recent: int) -> list[Message]:
        return messages


def _rewrite_report_continuation_tail(cont_tail: list[Message]) -> list[Message]:
    """Preserve full analytical synthesis depth across multi-chunk tool-free final responses.

    Replaces the generic loop nudge's ``Be brief and reach a tool call...`` suffix on a
    deep-copied continuation tail so raw ``messages`` stays untouched for digest/stitching.
    """
    copied = copy.deepcopy(cont_tail)
    for msg in copied:
        if is_truncation_continuation_nudge(msg) and isinstance(msg.get("content"), str):
            msg["content"] = msg["content"].replace(
                "Be brief and reach a tool call or a complete answer this time.",
                "Continue writing the remaining sections with full analytical depth, concrete evidence specificity, "
                "mechanism and structural explanations, side-by-side comparisons, clear analytical conclusions "
                "required by the user request, and complete References — do not abbreviate or compress remaining sections.",
            )
    return copied


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def _user_digest(text: str) -> str:
    """Canonical SHA-256 digest matching `BeliefGraphBuilder`'s stripped user turn digest (`R6-P0-07`, `R6-P1-04`)."""
    return _digest(str(text or "").strip())


_LEGACY_REACT_PREFIX = (
    "In this environment you have access to a set of tools you can use to answer the user's question."
)

# Byte-identical training-aligned ReAct base header from prompts.py (without the mandatory English search block).
_LEGACY_REACT_BASE = (
    "In this environment you have access to a set of tools you can use to answer the user's question.\n"
    "\n"
    "You only have access to the tools provided. You can use multiple tools per message, and will receive the results of those tools in the user's next response. You use tools step-by-step to accomplish a given task. \n"
    "# General Objective\n"
    "\n"
    "You accomplish a given task iteratively, breaking it down into clear steps and working through them methodically."
)

_MULTI_AGENT_LEFTOVER_SENTENCES = (
    "Specialists must still return their findings through submit_report.",
    "Search and fetch budgets are shared across the whole team.",
    "All specialists can read the same read-only task corpus.",
)


def _extract_legacy_task_env_tail(legacy_system: str) -> str:
    """Extract task/benchmark/environment instructions appended after the legacy ReAct base prompt."""
    marker = "you MUST formulate your `web_search` query in English."
    if marker in legacy_system:
        return legacy_system.split(marker, 1)[1].strip()
    if legacy_system.startswith(_LEGACY_REACT_BASE):
        return legacy_system[len(_LEGACY_REACT_BASE) :].strip()
    if legacy_system.startswith(_LEGACY_REACT_PREFIX):
        parts = legacy_system.split("# General Objective", 1)
        if len(parts) == 2 and "\n\n" in parts[1].strip():
            return parts[1].strip().split("\n\n", 1)[1].strip()
        return ""
    return ""


def _clean_single_agent_task_env_tail(tail: str) -> str:
    """Remove phantom multi-agent team sentences that do not apply to single-agent execution."""
    cleaned = tail
    for sentence in _MULTI_AGENT_LEFTOVER_SENTENCES:
        cleaned = cleaned.replace(" " + sentence, "").replace(sentence + " ", "").replace(sentence, "")
    return cleaned.strip()


def _permissive_text_content(content: Any) -> str:
    """Extract visible text from strings or native/multimodal block lists without raising `UnsupportedHistory` (`R5-P0-03`, `R5-P0-04B`)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif (
                isinstance(item, dict)
                and item.get("type") in ("text", "input_text", "output_text")
                and isinstance(item.get("text"), str)
            ):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def _safe_split_continuation_tail(messages: list[Message]) -> tuple[list[Message], list[Message], list[int]]:
    """Non-throwing wrapper around `split_truncation_continuation_tail` (`R5-P0-04A`)."""
    try:
        return split_truncation_continuation_tail(messages)
    except UnsupportedHistory:
        return list(messages), [], []


def _extract_organizer_core_markdown(raw_ts: str) -> str:
    """Extract the pure Organizer Sections 1..3 body from `<task_state>`, stripping outer tags and runtime-appended bridge/ledger sections (`R5-P1-02`)."""
    inner = re.sub(r"^\s*<task_state>\s*|\s*</task_state>\s*$", "", str(raw_ts or ""), flags=re.I).strip()
    inner = re.split(
        r"(?m)^###\s+(?:Incremental Folded Steps\b|增量折叠步骤摘要\b|Cached Documents & Failed Attempts Ledger\b)",
        inner,
        maxsplit=1,
    )[0].strip()
    return "\n".join(ln.rstrip() for ln in inner.splitlines()).strip()


def _append_task_env_to_first_user(result: list[Message], task_env_tail: str) -> None:
    """Attach task/environment requirements to a request-only copy of the initial user prompt (CLM-style)."""
    if not task_env_tail:
        return
    from .messages import is_human_user_message

    explicit_prov = has_explicit_user_provenance(result)
    for idx, msg in enumerate(result):
        if not isinstance(msg, dict) or not is_human_user_message(msg, explicit_provenance=explicit_prov):
            continue
        raw_txt = _permissive_text_content(msg.get("content")).lstrip()
        if raw_txt.startswith(("<belief_graph>", "<task_state>", "<belief_graph_workspace>")):
            continue
        user_copy = copy.deepcopy(msg)
        u_content = user_copy.get("content")
        if u_content is None or isinstance(u_content, str):
            base_txt = u_content or ""
            if task_env_tail not in base_txt:
                user_copy["content"] = f"{base_txt.rstrip()}\n\n{task_env_tail}" if base_txt.strip() else task_env_tail
        elif isinstance(u_content, list):
            if task_env_tail not in _permissive_text_content(u_content):
                user_copy["content"] = [*u_content, {"type": "text", "text": f"\n\n{task_env_tail}"}]
        result[idx] = user_copy
        return


def _with_system_memory(
    messages: list[Message],
    memory: str,
    *,
    replace_legacy_base: bool = False,
    task_contract_placement: str = "user",
) -> list[Message]:
    """Attach BCG system memory to a request-only copy of the first system message.

    When ``replace_legacy_base`` is enabled and the incoming system prompt starts
    with the legacy ReAct boilerplate, preserve the 5-line training-aligned ReAct
    base verbatim while stripping the mandatory English-only search ban and phantom
    multi-agent sentences, placing the task/environment contract either in ``system``
    (matching legacy BCG / Default 64K) or at the end of the initial ``user`` prompt
    (matching CLM).
    """
    result = list(messages)
    if result and isinstance(result[0], dict) and result[0].get("role") == "system":
        first = copy.deepcopy(result[0])
        content = first.get("content")
        if content is None or isinstance(content, str):
            if isinstance(content, str) and memory and content.endswith(memory):
                return result
            if replace_legacy_base and isinstance(content, str) and content.startswith(_LEGACY_REACT_PREFIX):
                task_env_tail = _clean_single_agent_task_env_tail(_extract_legacy_task_env_tail(content))
                if task_contract_placement == "user":
                    first["content"] = f"{_LEGACY_REACT_BASE}\n\n{memory}"
                    _append_task_env_to_first_user(result, task_env_tail)
                else:
                    first["content"] = (
                        f"{_LEGACY_REACT_BASE}\n\n{task_env_tail}\n\n{memory}"
                        if task_env_tail
                        else f"{_LEGACY_REACT_BASE}\n\n{memory}"
                    )
            else:
                first["content"] = (content + "\n\n" if content else "") + memory
        elif isinstance(content, list):
            first["content"] = [*content, {"type": "text", "text": memory}]
        else:
            raise UnsupportedHistory("unsupported_system_content")
        result[0] = first
    else:
        first = system_msg(memory)
        first["transient"] = True
        result.insert(0, first)
    return result


class BCGMemory:
    """One session's graph ledger. Only acknowledged history may be omitted."""

    context_guide = CONTEXT_GUIDE

    def __init__(
        self,
        settings: BCGSettings,
        directory: Path,
        scope: str,
        *,
        backend: GraphBackend | None = None,
        render_style: str = "v1",
    ) -> None:
        raw_session_scope = str(scope or "")
        self.settings = settings
        self.render_style = render_style
        compaction_scope_desc = ("All completed interactions" if settings.compaction_turns == "all"
                 else f"Up to the last {settings.compaction_turns} interactions")
        if settings.compaction_task_state_filter:
            compaction_scope_desc += (
                f" (filtered to nodes within {settings.compaction_task_state_hops} relation hops of active "
                "<task_state> items plus the latest completed interaction; empty steps are omitted)"
            )
        self.directory = directory
        # Preserve BOTH caller session identity (`raw_session_scope`) AND compaction config (`P1-R11`)!
        self.scope = _digest({
            "session_scope": raw_session_scope,
            "compaction_scope": compaction_scope_desc,
            "route": settings.compaction_route,
            "url": settings.url,
        })
        self.backend = backend or HttpGraphBackend(settings.url, settings.timeout, settings.api_key)
        self.lock = asyncio.Lock()
        self.problem_id = ""
        self.acknowledged: list[dict[str, str]] = []
        self.snapshot: dict[str, Any] = {}
        self.raw_results: dict[str, str] = {}
        self.raw_tool_errors: dict[str, bool] = {}
        self._observer_raw_cids: set[str] = set()
        self._observer_postproc_digests: dict[str, str] = {}
        self.tainted = False
        self.verify_remote = False
        self.calls = 0
        self.retry_at = 0
        self.last_event: dict[str, Any] = {}
        self._cached_key = ""
        self._cached_projection: list[Message] | None = None
        self._cached_eff_limit: int | None = None
        self._cached_extra_overhead = 0
        self._cached_event: dict[str, Any] = {}
        self._human_user_indices: set[int] | None = None
        self._prefix_folded_upto_step = 0
        self._frozen_prefix_graph_msg: Message | None = None
        self._frozen_prefix_task_state_msg: Message | None = None
        self._frozen_recovery_snapshot: dict[str, Any] = {}
        self._committed_ts_org: dict[str, Any] = {}
        self._committed_ts_org_explicit = False
        self._last_catchup_attempt_key: tuple[str, int, int, bool] | None = None
        self._session_epoch = 0
        self._event_seq = 0
        self._question_digest = ""
        self._user_sequence_digests: list[str] = []
        self._step_call_sigs: list[list[str]] = []
        self._step_digests: list[dict[str, str]] = []
        self._pending_graph_push: dict[str, Any] | None = None
        self._prefix_decision_meta: dict[str, Any] = {}
        self._ingested_steps = 0
        self._ingested_user_count = 0
        self._bg_ingest_lock = asyncio.Lock()
        self._persist_lock = asyncio.Lock()
        self._persist_io_lock = threading.Lock()
        self._persist_seq = 0
        self._last_written_persist_seq = 0
        self._bg_ingest_task: asyncio.Task[Any] | None = None
        self._bg_pending_messages: list[Message] | None = None
        self._bg_pending_job: tuple[list[Message], int, bool, Message | None] | None = None
        self._staged_messages: list[Message] | None = None
        self._staged_tail_msg: Message | None = None
        self._has_commit_barrier = False
        self._recorded_finish_reasons: dict[int, tuple[str, str]] = {}
        self._last_prompt_tokens = 0
        self._last_estimated_tokens = 0
        self._last_task_state_tokens = 0
        self._token_calibration_offset = 0
        self._last_compaction_step = 0
        self._pre_cont_key = ""
        self._pre_cont_projection: list[Message] | None = None
        self._pre_cont_event: dict[str, Any] = {}
        self._last_base_messages: list[Message] = []
        self._known_wire_tools_tokens = 0
        self._known_wire_tools: list[dict[str, Any]] | None = None
        self._known_wire_tools_recorded = False
        self._known_token_counter: Any = None
        self._known_effective_input_limit: int | None = None
        self._has_bcg_client = False
        self._prewarmed_graph_turns_written = 0
        self._load()

    def _load(self) -> None:
        try:
            value = json.loads((self.directory / "state.json").read_text())
            if value.get("version") != 1 or value.get("scope") != self.scope:
                return
            turns = value["acknowledged"]
            if not isinstance(turns, list) or any(
                not isinstance(t, dict)
                or t.get("role") not in ("system", "user", "assistant", "tool")
                or not isinstance(t.get("content"), str)
                for t in turns
            ):
                return
            self.problem_id = str(value["problem_id"])
            self.acknowledged = turns
            self.snapshot = value["snapshot"] if isinstance(value["snapshot"], dict) else {}
            self.raw_results = value.get("raw_results", {})
            if not isinstance(self.raw_results, dict):
                self.raw_results = {}
            saved_rte = value.get("raw_tool_errors", {})
            if isinstance(saved_rte, dict):
                self.raw_tool_errors = {str(k): bool(v) for k, v in saved_rte.items()}
            saved_orc = value.get("observer_raw_cids", [])
            if isinstance(saved_orc, list):
                self._observer_raw_cids = {str(x) for x in saved_orc if str(x)}
            saved_opd = value.get("observer_postproc_digests", {})
            if isinstance(saved_opd, dict):
                self._observer_postproc_digests = {str(k): str(v) for k, v in saved_opd.items() if str(k) and str(v)}
            self.tainted = bool(value.get("tainted"))
            saved_pf = value.get("prefix_folded_upto_step", 0)
            if type(saved_pf) is int and saved_pf > 0:
                self._prefix_folded_upto_step = saved_pf
            attempt = value.get("last_catchup_attempt_key")
            if isinstance(attempt, list) and len(attempt) == 4 and attempt[0] == self.problem_id:
                self._last_catchup_attempt_key = tuple(attempt)
            saved_fmsg = value.get("frozen_prefix_graph_msg")
            if isinstance(saved_fmsg, dict) and saved_fmsg.get("role") in ("developer", "user"):
                self._frozen_prefix_graph_msg = saved_fmsg
            saved_ftmsg = value.get("frozen_prefix_task_state_msg")
            if isinstance(saved_ftmsg, dict) and saved_ftmsg.get("role") in ("developer", "user"):
                self._frozen_prefix_task_state_msg = saved_ftmsg
            saved_frsnap = value.get("frozen_recovery_snapshot")
            if isinstance(saved_frsnap, dict) and saved_frsnap.get("engine") == "belief_v2":
                self._frozen_recovery_snapshot = saved_frsnap
            if "committed_ts_org" in value and isinstance(value["committed_ts_org"], dict):
                self._committed_ts_org = value["committed_ts_org"]
                self._committed_ts_org_explicit = True
            else:
                # Legacy checkpoint without `committed_ts_org`: hydrate ONLY if frozen task-state prose literally matches (`R4-P1-01`)!
                self._ensure_hydrated_committed_ts_org()
            saved_qdig = value.get("question_digest")
            if isinstance(saved_qdig, str):
                self._question_digest = saved_qdig
            saved_udigs = value.get("user_sequence_digests")
            if isinstance(saved_udigs, list):
                self._user_sequence_digests = [str(x) for x in saved_udigs if str(x)]
            else:
                self._user_sequence_digests = [
                    _user_digest(t["content"])
                    for t in turns
                    if t.get("role") == "user" and str(t.get("content") or "").strip()
                ]
            saved_pend = value.get("pending_v2_push")
            if isinstance(saved_pend, dict):
                self._pending_graph_push = saved_pend
            saved_csigs = value.get("v2_step_call_sigs")
            if isinstance(saved_csigs, list):
                self._step_call_sigs = [
                    [str(x) for x in row]
                    for row in saved_csigs
                    if isinstance(row, list)
                ]
            saved_sdigs = value.get("v2_step_digests")
            if isinstance(saved_sdigs, list):
                self._step_digests = [
                    {"own": str(d.get("own") or ""), "lookahead": str(d.get("lookahead") or "")}
                    for d in saved_sdigs
                    if isinstance(d, dict) and d.get("own")
                ]
            saved_rfr = value.get("recorded_finish_reasons")
            if isinstance(saved_rfr, dict):
                for rk, rv in saved_rfr.items():
                    if str(rk).isdigit() and isinstance(rv, list) and len(rv) == 2:
                        self._recorded_finish_reasons[int(rk)] = (str(rv[0]), str(rv[1]))
            saved_v2s = value.get("v2_ingested_steps", 0)
            if type(saved_v2s) is int and saved_v2s >= 0:
                self._ingested_steps = saved_v2s
            if "known_wire_tools_tokens" in value and type(value["known_wire_tools_tokens"]) is int and value["known_wire_tools_tokens"] >= 0:
                self._known_wire_tools_tokens = value["known_wire_tools_tokens"]
                self._known_wire_tools_recorded = bool(value.get("known_wire_tools_recorded", self._known_wire_tools_tokens > 0))
            saved_kel = value.get("known_effective_input_limit")
            if type(saved_kel) is int and saved_kel > 0:
                self._known_effective_input_limit = saved_kel
            saved_lpt = value.get("last_prompt_tokens", 0)
            if type(saved_lpt) is int and saved_lpt >= 0:
                self._last_prompt_tokens = saved_lpt
            saved_let = value.get("last_estimated_tokens", 0)
            if type(saved_let) is int and saved_let >= 0:
                self._last_estimated_tokens = saved_let
            saved_tco = value.get("token_calibration_offset", 0)
            if type(saved_tco) is int and saved_tco >= 0:
                self._token_calibration_offset = saved_tco
            self._ingested_user_count = (
                len(self._user_sequence_digests)
                if self._user_sequence_digests
                else sum(1 for t in turns if t.get("role") == "user" and str(t.get("content") or "").strip())
            )
            self._ensure_frozen_recovery_snapshot()
            self.verify_remote = True
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return

    def _build_checkpoint_payload(self) -> dict[str, Any]:
        """Snapshot all mutable checkpoint fields on the event-loop thread so `json.dump` in `to_thread` never races (`P1-04`)."""
        return {
            "version": 1,
            "scope": self.scope,
            "problem_id": self.problem_id,
            "acknowledged": copy.deepcopy(self.acknowledged),
            "snapshot": copy.deepcopy(self.snapshot),
            "raw_results": dict(self.raw_results),
            **({"raw_tool_errors": dict(self.raw_tool_errors)} if self.raw_tool_errors else {}),
            **({"observer_raw_cids": sorted(self._observer_raw_cids)} if self._observer_raw_cids else {}),
            **({"observer_postproc_digests": dict(self._observer_postproc_digests)} if self._observer_postproc_digests else {}),
            "tainted": self.tainted,
            **({"last_catchup_attempt_key": self._last_catchup_attempt_key} if self._last_catchup_attempt_key else {}),
            **(
                {"prefix_folded_upto_step": self._prefix_folded_upto_step}
                if self._prefix_folded_upto_step > 0
                else {}
            ),
            **(
                {"frozen_prefix_graph_msg": copy.deepcopy(self._frozen_prefix_graph_msg)}
                if self._frozen_prefix_graph_msg is not None
                else {}
            ),
            **(
                {"frozen_prefix_task_state_msg": copy.deepcopy(self._frozen_prefix_task_state_msg)}
                if self._frozen_prefix_task_state_msg is not None
                else {}
            ),
            **(
                {"frozen_recovery_snapshot": copy.deepcopy(self._frozen_recovery_snapshot)}
                if self._frozen_recovery_snapshot
                else {}
            ),
            **(
                {"committed_ts_org": copy.deepcopy(self._committed_ts_org)}
                if (self._committed_ts_org or self._committed_ts_org_explicit or self._prefix_folded_upto_step > 0)
                else {}
            ),
            **(
                {"question_digest": self._question_digest}
                if self._question_digest
                else {}
            ),
            **(
                {"user_sequence_digests": list(self._user_sequence_digests)}
                if self._user_sequence_digests
                else {}
            ),
            **(
                {"pending_v2_push": copy.deepcopy(self._pending_graph_push)}
                if isinstance(self._pending_graph_push, dict)
                else {}
            ),
            **(
                {"v2_step_call_sigs": copy.deepcopy(self._step_call_sigs)}
                if self._step_call_sigs
                else {}
            ),
            **(
                {"v2_step_digests": copy.deepcopy(self._step_digests)}
                if self._step_digests
                else {}
            ),
            **(
                {"recorded_finish_reasons": {str(k): [v[0], v[1]] for k, v in self._recorded_finish_reasons.items()}}
                if self._recorded_finish_reasons
                else {}
            ),
            **(
                {"v2_ingested_steps": self._ingested_steps}
                if self._ingested_steps > 0
                else {}
            ),
            **(
                {
                    "known_wire_tools_tokens": self._known_wire_tools_tokens,
                    "known_wire_tools_recorded": self._known_wire_tools_recorded,
                }
                if (self._known_wire_tools_recorded or self._known_wire_tools_tokens > 0)
                else {}
            ),
            **(
                {"known_effective_input_limit": self._known_effective_input_limit}
                if self._known_effective_input_limit is not None and self._known_effective_input_limit > 0
                else {}
            ),
            **(
                {"last_prompt_tokens": self._last_prompt_tokens}
                if self._last_prompt_tokens > 0
                else {}
            ),
            **(
                {"last_estimated_tokens": self._last_estimated_tokens}
                if self._last_estimated_tokens > 0
                else {}
            ),
            **(
                {"token_calibration_offset": self._token_calibration_offset}
                if self._token_calibration_offset > 0
                else {}
            ),
        }

    def _write_checkpoint_payload(self, payload: dict[str, Any], seq: int | None = None) -> None:
        with self._persist_io_lock:
            if seq is not None and seq < self._last_written_persist_seq:
                return
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            temporary = self.directory / f".state-{uuid.uuid4().hex}.tmp"
            try:
                with temporary.open("x", encoding="utf-8") as handle:
                    os.chmod(temporary, 0o600)
                    json.dump(payload, handle, ensure_ascii=False)
                os.replace(temporary, self.directory / "state.json")
                if seq is not None:
                    self._last_written_persist_seq = max(self._last_written_persist_seq, seq)
            finally:
                temporary.unlink(missing_ok=True)

    def _save(self) -> None:
        self._persist_seq += 1
        seq = self._persist_seq
        self._write_checkpoint_payload(self._build_checkpoint_payload(), seq)

    def _record(self, event: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.directory / "requests.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            os.chmod(path, 0o600)
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _record_snapshot(self) -> None:
        """Keep each acknowledged update locally, also with a remote Graph server.

        A batch acknowledgement is one snapshot, not reconstructed per-turn
        history. Preserve node/edge contents; omit repeated construction logs.
        """
        keys = (
            "problem_id", "engine", "ingested_steps", "nodes", "all_nodes", "beliefs", "decisions",
            "evidence", "relations", "merges", "step_summaries", "cached_sources_registry",
            "failed_attempts_log", "ingested_source_spans", "fine_ingested_source_spans",
            "n_turns_ingested", "token_usage", "finalized", "task_state",
        )
        event = {
            "problem_id": self.problem_id,
            "call": self.calls,
            "stream_turn_index": len(self.acknowledged) - 1,
            "snapshot_scope": "acknowledged_update",
            "snapshot": {key: self.snapshot[key] for key in keys if key in self.snapshot},
        }
        path = self.directory / "graph_snapshots.jsonl"
        slim = os.environ.get("BCG_SLIM_SNAPSHOTS", "").strip().lower() in {"1", "true", "yes", "on"}
        if slim:
            tmp_snap = self.directory / f".snap-{uuid.uuid4().hex}.tmp"
            try:
                with tmp_snap.open("x", encoding="utf-8") as handle:
                    os.chmod(tmp_snap, 0o600)
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                os.replace(tmp_snap, path)
            finally:
                tmp_snap.unlink(missing_ok=True)
        else:
            with path.open("a", encoding="utf-8") as handle:
                os.chmod(path, 0o600)
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    async def _persist(self) -> None:
        async with self._persist_lock:
            self._persist_seq += 1
            seq = self._persist_seq
            payload = self._build_checkpoint_payload()
            loop = asyncio.get_running_loop()
            fut = loop.run_in_executor(None, self._write_checkpoint_payload, payload, seq)
            try:
                await asyncio.shield(fut)
            except asyncio.CancelledError:
                # Wait for in-flight disk replace to finish before releasing `_persist_lock` so an older thread never overwrites a newer checkpoint (`R4-P1-05`)!
                with contextlib.suppress(Exception):
                    await fut
                raise
            except (OSError, RuntimeError, TypeError, ValueError):
                logger.warning("BCG checkpoint could not be saved; full transcript is retained")

    def _reset(self) -> None:
        self._session_epoch += 1
        self.problem_id = f"frontier_{self.scope[:12]}_{uuid.uuid4().hex}"
        # Persist ownership before the HTTP call: a timeout/kill can leave a
        # server-side graph even if the first Graph response never arrived.
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            with (self.directory / "sessions.jsonl").open("a", encoding="utf-8") as handle:
                os.chmod(handle.fileno(), 0o600)
                handle.write(json.dumps({"problem_id": self.problem_id}) + "\n")
        except OSError:
            logger.warning("BCG session ownership could not be recorded")
        self.acknowledged = []
        self.snapshot = {}
        self.tainted = False
        self.verify_remote = False
        self._cached_key = ""
        self._cached_projection = None
        self._cached_eff_limit = None
        self._cached_extra_overhead = 0
        self._cached_event = {}
        self._pre_cont_key = ""
        self._pre_cont_projection = None
        self._pre_cont_event = {}
        self._prefix_folded_upto_step = 0
        self._frozen_prefix_graph_msg = None
        self._frozen_prefix_task_state_msg = None
        self._frozen_recovery_snapshot = {}
        self._committed_ts_org = {}
        self._committed_ts_org_explicit = False
        self._last_catchup_attempt_key = None
        self._question_digest = ""
        self._user_sequence_digests = []
        self._step_call_sigs = []
        self._step_digests = []
        self._pending_graph_push = None
        self._prefix_decision_meta = {}
        self._ingested_steps = 0
        self._ingested_user_count = 0
        self._bg_pending_messages = None
        self._bg_pending_job = None
        self._staged_messages = None
        self._staged_tail_msg = None
        self._prewarmed_graph_turns_written = 0
        self._last_task_state_tokens = 0
        self._last_compaction_step = 0
        # Preserve `_last_prompt_tokens`, `_last_estimated_tokens`, and `_token_calibration_offset` across graph session
        # initialization/resets so Turn-1 provider prompt token receipts are never wiped at Step-2 graph init (`P1-R09`)!

    def _update_frozen_recovery_snapshot(self, fold_k: int) -> None:
        """Atomically capture a causal `1..fold_k` snapshot synchronized with `_frozen_prefix_graph_msg` (`R6-P0-09`)."""
        if fold_k <= 0 or not isinstance(self.snapshot, dict) or self.snapshot.get("engine") != "belief_v2":
            return
        from bcg.construct.unified.graph_builder import causal_replay_node, merge_source_spans

        ev_kept: list[dict[str, Any]] = []
        ev_by_id: dict[int, dict[str, Any]] = {}
        for ev in (self.snapshot.get("evidence") or ()):
            if isinstance(ev, dict) and int(ev.get("step") or 0) <= fold_k:
                ev_c = copy.deepcopy(ev)
                ev_kept.append(ev_c)
                if isinstance(ev_c.get("id"), int):
                    ev_by_id[ev_c["id"]] = ev_c

        merges_kept = [
            copy.deepcopy(m) for m in (self.snapshot.get("merges") or ())
            if isinstance(m, dict) and int(m.get("step") or 0) <= fold_k
        ]
        absorbed = {m["absorbed_id"] for m in merges_kept if type(m.get("absorbed_id")) is int}

        nodes_kept: list[dict[str, Any]] = []
        node_ids_kept: set[int] = set()
        for n in (self.snapshot.get("nodes") or ()):
            if not isinstance(n, dict) or not isinstance(n.get("id"), int):
                continue
            c_step = int(n.get("created_step") or n.get("step") or 0)
            if 0 < c_step <= fold_k:
                nc = causal_replay_node(n, fold_k, ev_by_id, absorbed)
                nodes_kept.append(nc)
                node_ids_kept.add(int(nc["id"]))

        rels_kept: list[dict[str, Any]] = []
        for r in (self.snapshot.get("relations") or ()):
            if not isinstance(r, dict):
                continue
            if int(r.get("created_step") or 0) <= fold_k and r.get("from_id") in node_ids_kept and r.get("to_id") in node_ids_kept:
                rc = copy.deepcopy(r)
                res_st = rc.get("resolved_step")
                if rc.get("resolved") and (not isinstance(res_st, int) or res_st > fold_k):
                    for rk in ("resolved", "resolved_by", "resolution_note", "resolved_step"):
                        rc.pop(rk, None)
                rels_kept.append(rc)

        raw_reg = self.snapshot.get("cached_sources_registry")
        reg_kept: dict[str, Any] = {}
        if isinstance(raw_reg, dict):
            for sid, ent in raw_reg.items():
                if isinstance(ent, dict) and int(ent.get("created_step") or 0) <= fold_k:
                    ec = copy.deepcopy(ent)
                    ins = [int(s) for s in (ec.get("inspect_steps") or ()) if isinstance(s, int) and s <= fold_k]
                    ec["inspect_steps"] = ins
                    ec["inspect_calls"] = len(ins)
                    tls = ec.get("total_lines_step")
                    if isinstance(tls, int) and tls > fold_k:
                        ec["total_lines"] = None
                        ec["total_lines_step"] = None
                    reg_kept[str(sid)] = ec

        raw_fas = self.snapshot.get("failed_attempts_log")
        fas_kept: list[dict[str, Any]] = []
        if isinstance(raw_fas, list):
            for fa in raw_fas:
                if isinstance(fa, dict) and int(fa.get("step") or 0) <= fold_k:
                    fac = copy.deepcopy(fa)
                    succ_st = fac.get("succeeded_step")
                    if isinstance(succ_st, int) and succ_st > fold_k:
                        fac.pop("succeeded_step", None)
                    fas_kept.append(fac)

        raw_ss = self.snapshot.get("step_summaries")
        ss_kept: dict[str, Any] = {}
        if isinstance(raw_ss, dict):
            for sk, sv in raw_ss.items():
                sk_str = str(sk)
                if sk_str.isdigit() and int(sk_str) <= fold_k and isinstance(sv, dict):
                    ss_kept[sk_str] = copy.deepcopy(sv)

        # The aggregate is safe only when this cut includes every ingested
        # step. Otherwise rebuild coverage exclusively from the causal deltas.
        ingested = self.snapshot.get("ingested_steps")
        include_aggregate = type(ingested) is int and 0 < ingested <= fold_k
        spans = self.snapshot.get("ingested_source_spans") if include_aggregate else None
        fine_spans = self.snapshot.get("fine_ingested_source_spans") if include_aggregate else None
        self._frozen_recovery_snapshot = {
            "engine": "belief_v2",
            "problem_id": self.problem_id,
            "folded_upto_step": fold_k,
            "step_digests": copy.deepcopy(self._step_digests[:fold_k]),
            "user_digests": list(self._user_sequence_digests),
            "nodes": nodes_kept,
            "evidence": ev_kept,
            "relations": rels_kept,
            "merges": merges_kept,
            "cached_sources_registry": reg_kept,
            "failed_attempts_log": fas_kept,
            "step_summaries": ss_kept,
            "ingested_source_spans": merge_source_spans(
                spans or {}, *(summary.get("source_spans", {}) for summary in ss_kept.values())
            ),
            "fine_ingested_source_spans": merge_source_spans(
                fine_spans or {}, *(summary.get("fine_source_spans", {}) for summary in ss_kept.values())
            ),
        }

    def _ensure_frozen_recovery_snapshot(self) -> None:
        if (
            self._prefix_folded_upto_step > 0
            and not self._frozen_recovery_snapshot
            and isinstance(self.snapshot, dict)
            and self.snapshot.get("engine") == "belief_v2"
        ):
            self._update_frozen_recovery_snapshot(self._prefix_folded_upto_step)

    def _frozen_node_mapping_matches(self, live_snap: dict[str, Any] | None) -> bool:
        """Verify every `[Bn]` frozen in `_frozen_recovery_snapshot` retains identical origin & provenance in `live_snap` (`R6-P0-09`)."""
        if not self._frozen_recovery_snapshot or self._frozen_recovery_snapshot.get("engine") != "belief_v2":
            return True
        if not isinstance(live_snap, dict) or live_snap.get("engine") != "belief_v2":
            return False
        frozen_ev_map = {
            int(e["id"]): e
            for e in (self._frozen_recovery_snapshot.get("evidence") or ())
            if isinstance(e, dict) and isinstance(e.get("id"), int)
        }
        live_ev_map = {
            int(e["id"]): e
            for e in (live_snap.get("evidence") or ())
            if isinstance(e, dict) and isinstance(e.get("id"), int)
        }
        live_nodes = {
            int(n["id"]): n
            for n in (live_snap.get("nodes") or ())
            if isinstance(n, dict) and isinstance(n.get("id"), int)
        }

        def _ev_pairs(node_obj: dict[str, Any], ev_tbl: dict[int, dict[str, Any]]) -> set[tuple[int, str]]:
            out: set[tuple[int, str]] = set()
            for eid in (node_obj.get("evidence_ids") or ()):
                if isinstance(eid, int) and eid in ev_tbl:
                    ev = ev_tbl[eid]
                    out.add((int(ev.get("step") or 0), str(ev.get("tool_call_id") or "")))
            for em in (node_obj.get("evidences_meta") or ()):
                if isinstance(em, dict) and em.get("tool_call_id"):
                    out.add((int(em.get("step") or 0), str(em.get("tool_call_id") or "")))
            if not out and node_obj.get("tool_call_id"):
                out.add((int(node_obj.get("created_step") or node_obj.get("step") or 0), str(node_obj.get("tool_call_id") or "")))
            return out

        from bcg.construct.unified.graph_builder import belief_text_as_of

        fk = int(self._frozen_recovery_snapshot.get("folded_upto_step") or self._prefix_folded_upto_step or 0)
        for fn in (self._frozen_recovery_snapshot.get("nodes") or ()):
            if not isinstance(fn, dict) or not isinstance(fn.get("id"), int):
                continue
            nid = int(fn["id"])
            ln = live_nodes.get(nid)
            if ln is None:
                return False
            if int(fn.get("created_step") or fn.get("step") or 0) != int(ln.get("created_step") or ln.get("step") or 0):
                return False
            if fn.get("role") != ln.get("role") or fn.get("extraction_method") != ln.get("extraction_method"):
                return False
            f_pairs = _ev_pairs(fn, frozen_ev_map)
            l_pairs = _ev_pairs(ln, live_ev_map)
            if f_pairs and not (f_pairs <= l_pairs):
                return False
            if fk > 0 and belief_text_as_of(fn, fk) != belief_text_as_of(ln, fk):
                return False
        return True

    def _reconnect_preserving_prefix(self, question_digest: str = "") -> None:
        """Allocate a fresh remote `problem_id` and reset V2 ingestion cursors after server restart/loss
        while preserving `_session_epoch` (same logical trajectory!), monotonic folded boundary `k`,
        frozen developer blocks, and `_frozen_recovery_snapshot` (`R5-P0-06`, `R6-P0-05`, `R6-P0-09`).
        """
        self._ensure_frozen_recovery_snapshot()
        if self._frozen_recovery_snapshot:
            # Upgrade checkpoints predating independent frozen identity before resetting ACK cursors.
            self._frozen_recovery_snapshot.setdefault("step_digests", self._step_digests[:self._prefix_folded_upto_step])
            self._frozen_recovery_snapshot.setdefault("user_digests", list(self._user_sequence_digests))
        self._last_catchup_attempt_key = None
        self.problem_id = f"frontier_{self.scope[:12]}_{uuid.uuid4().hex}"
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            with (self.directory / "sessions.jsonl").open("a", encoding="utf-8") as handle:
                os.chmod(handle.fileno(), 0o600)
                handle.write(json.dumps({"problem_id": self.problem_id}) + "\n")
        except OSError:
            logger.warning("BCG session ownership could not be recorded")
        self.acknowledged = []
        if self._prefix_folded_upto_step <= 0:
            self.snapshot = {}
        self.tainted = False
        self.verify_remote = False
        self._ingested_steps = 0
        self._ingested_user_count = 0
        self._user_sequence_digests = []
        self._step_call_sigs = []
        self._step_digests = []
        self._pending_graph_push = None
        if question_digest:
            self._question_digest = question_digest

    def _ensure_hydrated_committed_ts_org(self) -> None:
        """Backfill `_committed_ts_org` ONLY for legacy/unit-test setups where `_committed_ts_org_explicit` is False
        AND `_frozen_prefix_task_state_msg` core Organizer prose EXACTLY equals `snap_org["task_state_markdown"]` (`R5-P1-02`).
        """
        if (
            self._committed_ts_org_explicit
            or self._committed_ts_org
            or self._prefix_folded_upto_step <= 0
            or not isinstance(self._frozen_prefix_task_state_msg, dict)
        ):
            return
        frozen_txt = str(self._frozen_prefix_task_state_msg.get("content") or "")
        if (
            not frozen_txt
            or "## Folded Trajectory Execution State" in frozen_txt
            or "### 1. 已折叠前缀探索轨迹摘要" in frozen_txt
        ):
            return
        snap_org = ((self.snapshot.get("task_state") or {}).get("organized") or {}) if isinstance(self.snapshot.get("task_state"), dict) else {}
        if isinstance(snap_org, dict) and 0 < int(snap_org.get("fold_upto_step") or 0) <= self._prefix_folded_upto_step:
            snap_core = _extract_organizer_core_markdown(str(snap_org.get("task_state_markdown") or ""))
            frozen_core = _extract_organizer_core_markdown(frozen_txt)
            if snap_core and snap_core == frozen_core:
                self._committed_ts_org = copy.deepcopy(snap_org)
                self._committed_ts_org_explicit = True

    def _is_client_committed_write_locked(self, *, expected_user_count: int | None = None) -> bool:
        """Compatibility for callers that still query the former write lock."""
        return False

    def _committed_inputs_ready(self, *, expected_user_count: int) -> bool:
        """Report readiness for the current user constraints as telemetry only."""
        self._ensure_hydrated_committed_ts_org()
        return bool(
            self._prefix_folded_upto_step > 0
            and isinstance(self._committed_ts_org, dict)
            and self._committed_ts_org.get("inputs_all_ready")
            and 0 < int(self._committed_ts_org.get("fold_upto_step") or 0) <= self._prefix_folded_upto_step
            and int(self._committed_ts_org.get("user_turns_count") or 1) >= expected_user_count
        )

    def _snapshot_organizer(self) -> dict[str, Any]:
        ts = self.snapshot.get("task_state")
        org = ts.get("organized") if isinstance(ts, dict) else None
        return org if isinstance(org, dict) else {}

    async def _push_context_locked(
        self, telemetry: dict[str, Any], digests: list[str], *, epoch: int, pid: str,
    ) -> None:
        """Send a step-neutral ping under _bg_ingest_lock and verify its ACK before publication."""
        if epoch != self._session_epoch or pid != self.problem_id:
            raise GraphError("stale_v2_session_epoch")
        steps = self._ingested_steps
        snap = await self.backend.push(pid, [{
            "role": "system", "content": "[bcg_context_state_sync]", "context_state": telemetry,
        }])
        self._verify_graph_ack(
            snap, expected_steps=steps, req_epoch=epoch, req_pid=pid,
            expected_user_digests=digests or None,
        )
        self.snapshot = snap

    @staticmethod
    def _lookahead_for_step(steps: list[Any], active: Any | None, step_1idx: int) -> Any | None:
        if step_1idx < len(steps):
            return steps[step_1idx]
        if step_1idx == len(steps) and active is not None and getattr(active, "calls", None):
            return active
        return None

    @staticmethod
    def _message_semantic_payload(msg: Message | None) -> dict[str, Any]:
        if not isinstance(msg, dict):
            return {}
        return {
            "role": msg.get("role"),
            "content": msg.get("content"),
            "thinking_blocks": msg.get("thinking_blocks"),
            "reasoning_content": msg.get("reasoning_content"),
            "tool_calls": msg.get("tool_calls"),
            "tool_call_id": msg.get("tool_call_id"),
            "is_error": bool(msg.get("is_error", False)),
        }

    @classmethod
    def _lookahead_signature(cls, st: Any | None) -> str:
        if st is None:
            return ""
        return _digest({
            "assistant": cls._message_semantic_payload(getattr(st, "assistant", None)),
            "continuations": [cls._message_semantic_payload(cm) for cm in (getattr(st, "continuations", None) or ())],
            "calls": getattr(st, "calls", None) or {},
        })

    def _step_signature(self, st: Any) -> str:
        results = []
        for msg in getattr(st, "results", None) or ():
            if not isinstance(msg, dict):
                continue
            payload = self._message_semantic_payload(msg)
            if "is_error" not in msg:
                payload["is_error"] = bool(self.raw_tool_errors.get(msg.get("tool_call_id"), False))
            results.append(payload)
        return _digest({
            "lookahead_part": self._lookahead_signature(st),
            "results": results,
        })

    @staticmethod
    def _is_verified_postprocessed_tool_text(
        cur_txt: str,
        prev_raw: str,
        recorded_postproc_digest: str = "",
    ) -> bool:
        """Return True ONLY when `cur_txt` is an exact post-processor output of `prev_raw` (`R6-P0-10`)!"""
        if cur_txt == prev_raw:
            return True
        if recorded_postproc_digest and _digest(cur_txt) == recorded_postproc_digest:
            return True
        # Strip optional AgentCore `_with_recovery_handle` footer line before exact post-processor structure checks
        stripped_cur = re.sub(r"\n+\[Full tool output[^\n]*recover_result[^\n]*\]\s*\Z", "", cur_txt)
        if stripped_cur == prev_raw or (recorded_postproc_digest and _digest(stripped_cur) == recorded_postproc_digest):
            return True
        react_ellipsis = (
            "\n\n[... body truncated for context budget; re-fetch or rerun with "
            "a focused query if you need the rest ...]"
        )
        if stripped_cur.endswith(react_ellipsis):
            head_part = stripped_cur[: -len(react_ellipsis)]
            if head_part and len(prev_raw) > len(head_part) and prev_raw.startswith(head_part):
                return True
        m_default = re.search(r"\n\n\[\.\.\. truncated (\d+) chars past (\d+)-char cap\]\Z", stripped_cur)
        if m_default:
            elided_n = int(m_default.group(1))
            cap_n = int(m_default.group(2))
            head_part = stripped_cur[: m_default.start()]
            if len(head_part) == cap_n and len(prev_raw) == cap_n + elided_n and prev_raw.startswith(head_part):
                return True
        m_bash = re.search(r"\n\[\.\.\. (\d+) stdout chars elided \.\.\.\]\n", stripped_cur)
        if m_bash:
            elided_b = int(m_bash.group(1))
            head_b = stripped_cur[: m_bash.start()]
            tail_b = stripped_cur[m_bash.end() :]
            if head_b and tail_b and len(prev_raw) >= len(head_b) + elided_b + len(tail_b) and prev_raw.startswith(head_b) and prev_raw.endswith(tail_b):
                return True
        return False

    def _backfill_raw_results_from_steps(self, steps: list[Any]) -> None:
        """Populate missing `raw_results` / `raw_tool_errors` from `Step.results` WITHOUT erasing `BCGObserver`'s
        `is_error=True` when AgentCore `tool_msg` omits `"is_error"`, and invalidate stale backfilled outputs on mutation (`R5-P0-08`, `R6-P0-10`).
        """
        for s_idx, st in enumerate(steps):
            is_unacked_step = s_idx >= self._ingested_steps
            for rm in (getattr(st, "results", None) or ()):
                if not isinstance(rm, dict):
                    continue
                cid = str(rm.get("tool_call_id") or "")
                if not cid:
                    continue
                cur_txt = text_content(rm.get("content"))
                has_explicit_err = "is_error" in rm
                explicit_err: bool | None = bool(rm["is_error"]) if has_explicit_err else None
                if cid not in self.raw_results:
                    self.raw_results[cid] = cur_txt
                    if cid not in self.raw_tool_errors or explicit_err is not None:
                        self.raw_tool_errors[cid] = bool(explicit_err) if explicit_err is not None else False
                elif is_unacked_step:
                    if cid not in self._observer_raw_cids:
                        # History-backfilled entry on an unacknowledged step: always reflect latest `rm["content"]` (`R5-P0-08`)!
                        self.raw_results[cid] = cur_txt
                        if explicit_err is not None or cid not in self.raw_tool_errors:
                            self.raw_tool_errors[cid] = bool(explicit_err) if explicit_err is not None else False
                    else:
                        prev_raw = str(self.raw_results.get(cid) or "")
                        rec_pp_dig = self._observer_postproc_digests.get(cid, "")
                        err_conflict = (explicit_err is not None) and (self.raw_tool_errors.get(cid, False) != explicit_err)
                        is_verified_postproc = self._is_verified_postprocessed_tool_text(cur_txt, prev_raw, rec_pp_dig)
                        if err_conflict or not is_verified_postproc:
                            self.raw_results[cid] = cur_txt
                            self.raw_tool_errors[cid] = bool(explicit_err) if explicit_err is not None else False
                            self._observer_raw_cids.discard(cid)
                            self._observer_postproc_digests.pop(cid, None)
                if cid not in self.raw_tool_errors:
                    self.raw_tool_errors[cid] = bool(explicit_err) if explicit_err is not None else False

    def _verify_graph_ack(
        self,
        snap: Any,
        *,
        expected_steps: int,
        req_epoch: int,
        req_pid: str,
        expected_user_digests: list[str] | None = None,
    ) -> dict[str, Any]:
        """Enforce session-epoch isolation, initialized user sequence, and strict integer `ingested_steps` ACK across ALL V2 `push` operations (`R4-P0-05`, `R4-P0-08`, `R6-P0-07`, `R6-P0-08`)."""
        if req_epoch != self._session_epoch or req_pid != self.problem_id:
            raise GraphError("stale_v2_session_epoch")
        if not isinstance(snap, dict):
            self.verify_remote = True
            raise GraphError("invalid_v2_snapshot_type")
        snap_eng = snap.get("engine")
        snap_ing = snap.get("ingested_steps")
        if snap_eng != "belief_v2" or type(snap_ing) is not int or snap_ing != expected_steps:
            self.verify_remote = True
            raise GraphError(
                f"v2_step_ack_mismatch: expected engine='belief_v2' and int ingested_steps={expected_steps}, "
                f"got engine={snap_eng!r}, ingested_steps={snap_ing!r}"
            )
        if "user_sequence_digests" in snap:
            snap_udigs = snap.get("user_sequence_digests")
            if not isinstance(snap_udigs, list) or len(snap_udigs) < 1:
                self.verify_remote = True
                raise GraphError("v2_uninitialized_user_session")
            if expected_user_digests is not None and snap_udigs != expected_user_digests:
                self.verify_remote = True
                raise GraphError("v2_user_sequence_mismatch")
        elif "user_turns_count" in snap:
            snap_ucnt = snap.get("user_turns_count")
            if type(snap_ucnt) is not int or snap_ucnt < 1:
                self.verify_remote = True
                raise GraphError("v2_uninitialized_user_session")
            if expected_user_digests is not None and snap_ucnt != len(expected_user_digests):
                self.verify_remote = True
                raise GraphError("v2_user_count_mismatch")
        return snap

    def _trajectory_identity(
        self, base_msgs: list[Message],
    ) -> tuple[list[Any], Any, list[tuple[int, str]], str, bool]:
        """Compare a trajectory to acknowledged and frozen history without changing the live session."""
        from .messages import _parse_history

        steps, active, users, _reports, _nudges = _parse_history(base_msgs)
        total_steps = len(steps)
        nonempty_u_texts = [ut for _ui, ut in users if str(ut or "").strip()]
        first_user_text = nonempty_u_texts[0] if nonempty_u_texts else (users[0][1] if users else "")
        q_dig = _user_digest(first_user_text) if first_user_text else ""
        cur_u_digs = [_user_digest(ut) for ut in nonempty_u_texts]
        user_seq_diverged = (
            len(cur_u_digs) < self._ingested_user_count
            or cur_u_digs[: len(self._user_sequence_digests)] != self._user_sequence_digests
        )
        cur_sigs = [list(st.calls.keys()) for st in steps]
        checked_n = min(len(self._step_call_sigs), len(cur_sigs))
        forked_prefix = any(self._step_call_sigs[i] != cur_sigs[i] for i in range(checked_n))
        # The remote ACK cursor may be zero during a partial replay. The locally
        # committed prefix still belongs to the original steps and user constraints.
        frozen_users = self._frozen_recovery_snapshot.get("user_digests") or []
        if cur_u_digs[:len(frozen_users)] != frozen_users:
            user_seq_diverged = True
        frozen_steps = self._frozen_recovery_snapshot.get("step_digests") or []
        recorded_steps = max((self._step_digests, frozen_steps), key=len)
        if not forked_prefix and recorded_steps:
            for i, rec_entry in enumerate(recorded_steps[:len(steps)]):
                if rec_entry.get("own") != self._step_signature(steps[i]):
                    forked_prefix = True
                    break
                rec_la = str(rec_entry.get("lookahead") or "")
                if rec_la:
                    cur_la_st = self._lookahead_for_step(steps, active, i + 1)
                    if self._lookahead_signature(cur_la_st) != rec_la:
                        forked_prefix = True
                        break
        has_prior_v2_state = bool(
            self._question_digest
            or self._user_sequence_digests
            or self._prefix_folded_upto_step > 0
            or self._ingested_steps > 0
            or self._frozen_prefix_graph_msg is not None
        )
        diverged = (
            (self._question_digest and q_dig and self._question_digest != q_dig)
            or user_seq_diverged
            or (not nonempty_u_texts and has_prior_v2_state)
            or forked_prefix
            or self._prefix_folded_upto_step > max(0, total_steps - 1)
            or (not self.verify_remote and self._ingested_steps > total_steps)
        )
        return steps, active, users, q_dig, diverged

    def _validate_trajectory(self, base_msgs: list[Message]) -> tuple[list[Any], Any, list[tuple[int, str]]]:
        steps, active, users, q_dig, diverged = self._trajectory_identity(base_msgs)
        if diverged:
            # Clear `raw_results` / `raw_tool_errors` completely on session reset so reused call IDs NEVER leak old outputs (`R4-P0-04`)!
            self.raw_results.clear()
            self.raw_tool_errors.clear()
            self._observer_raw_cids.clear()
            self._observer_postproc_digests.clear()
            self._recorded_finish_reasons.clear()
            self._reset()
        self._backfill_raw_results_from_steps(steps)
        if q_dig and not self._question_digest:
            self._question_digest = q_dig
        return steps, active, users

    def record_wire_budget_envelope(
        self,
        *,
        tools: list[dict[str, Any]] | None,
        limits: WindowLimits | None,
        max_tokens: int | None,
        tools_explicit: bool = False,
    ) -> None:
        """Record actual wire tool-schema token overhead, exact token counter (including clearing to `None`!), and input limit (`P0-R02`, `P0-R3-01`, `P0-05`, `R6-P1-01`)."""
        from agent_core.tokens import estimate_text_tokens

        if tools_explicit or tools is not None:
            self._known_wire_tools_recorded = True
            self._known_wire_tools = copy.deepcopy(tools) if tools else None
            self._known_wire_tools_tokens = estimate_text_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0
        if limits is not None:
            self._known_token_counter = getattr(limits, "counter", None)
            reserve = limits.default_output if max_tokens is None else max_tokens
            w_lim = limits.input_limit(reserve)
            if w_lim is not None and w_lim > 0:
                self._known_effective_input_limit = int(w_lim)

    def _resolve_prefix_wire_budget(
        self,
        *,
        extra_overhead_tokens: int = 0,
        effective_input_limit: int | None = None,
        overhead_explicit: bool = False,
    ) -> tuple[int, int]:
        """Return `(effective_limit, calibration_plus_wire_overhead)` distinguishing explicit `0` overhead (`tools=None`) from unknown (`P0-05`)."""
        eff_lim_cand = (
            effective_input_limit
            if (effective_input_limit is not None and effective_input_limit > 0)
            else self._known_effective_input_limit
        )
        lim = int(
            eff_lim_cand
            if (eff_lim_cand is not None and eff_lim_cand > 0)
            else (self.settings.input_limit_tokens or 0)
        )
        if overhead_explicit or extra_overhead_tokens > 0:
            eff_extra_tok = int(extra_overhead_tokens)
            has_exact_wire_overhead = True
        elif self._known_wire_tools_recorded:
            eff_extra_tok = int(self._known_wire_tools_tokens)
            has_exact_wire_overhead = True
        else:
            eff_extra_tok = 0
            has_exact_wire_overhead = (effective_input_limit is not None) or (self._known_effective_input_limit is not None)
        cal_base = (
            self._token_calibration_offset
            if self._last_prompt_tokens > 0
            else (0 if has_exact_wire_overhead else 1200)
        )
        return lim, (cal_base + eff_extra_tok)

    @property
    def _committed_org_fold(self) -> int:
        return int(self._committed_ts_org.get("fold_upto_step") or 0)

    def _has_catchup_debt(self) -> bool:
        policy = self.snapshot.get("catchup_policy") or {}
        target = min(self._prefix_folded_upto_step, self._ingested_steps)
        return target - self._committed_org_fold >= max(1, int(policy.get("catchup_debt_steps", 6)))

    def _measure_frozen_prefix_tokens(self, token_counter: Any = None, *, token_counter_explicit: bool = False) -> int:
        from .prefix_graph import _estimate_msgs_tokens

        msgs = [m for m in (self._frozen_prefix_graph_msg, self._frozen_prefix_task_state_msg) if m is not None]
        if self._prefix_folded_upto_step <= 0 or not msgs:
            return 0
        counter = token_counter if token_counter_explicit or callable(token_counter) else self._known_token_counter
        if callable(counter):
            # Some chat templates require a user message. Never add one to the frozen-prefix measurement.
            try:
                tokens = counter(msgs, None)
            except Exception:
                tokens = None
            if type(tokens) is int and tokens >= 0:
                return tokens
        return _estimate_msgs_tokens(msgs)

    def _freeze_prefix(self, fold: int) -> None:
        from .prefix_graph import render_merged_prefix_belief_graph, render_prefix_task_state

        if (self._committed_ts_org.get("_committed_problem_id") not in (None, "", self.problem_id)
                and not self._frozen_node_mapping_matches(self.snapshot)):
            self._committed_ts_org = {}
        graph = render_merged_prefix_belief_graph(self.snapshot, fold_upto_step=fold, committed_ts_org=self._committed_ts_org)
        state = render_prefix_task_state(self.snapshot, fold_upto_step=fold, committed_ts_org=self._committed_ts_org)
        self._committed_ts_org_explicit = True
        self._frozen_prefix_graph_msg = {"role": "developer", "content": graph}
        self._frozen_prefix_task_state_msg = {"role": "developer", "content": state} if state else None
        self._update_frozen_recovery_snapshot(fold)
        self._prefix_folded_upto_step = fold

    @staticmethod
    def _snapshot_last_judged(org: dict[str, Any]) -> int:
        last = org.get("last_judge") or {}
        # A stage-two refresh is not a new judgment of the raw steps.
        judged = org.get("last_judged_step", org.get("assistant_turns") if org.get("fold_upto_step") else 0)
        return max(int(last.get("step") or 0) if isinstance(last, dict) else 0, int(judged or 0))

    def _matches_catchup_version(self, org: Any, user_count: int) -> bool:
        if not isinstance(org, dict):
            return False
        action = org.get("memory_action")
        if not isinstance(action, dict) or action.get("decision") != "catchup_organize":
            return False
        prev, target = action.get("prev_fold_upto_step"), action.get("fold_upto_step")
        return (
            type(org.get("user_turns_count")) is int and org["user_turns_count"] == max(1, user_count)
            and type(prev) is int and prev == self._committed_org_fold
            and type(target) is int and prev < target <= min(self._prefix_folded_upto_step, self._ingested_steps)
            and type(org.get("fold_upto_step")) is int and org["fold_upto_step"] == target
            and isinstance(org.get("task_state_markdown"), str) and org["task_state_markdown"].strip()
        )

    def _accept_catchup(self, org: Any, *, user_count: int) -> bool:
        """A refresh replaces a committed version, never the raw/folded boundary."""
        if not self._matches_catchup_version(org, user_count) or not self._frozen_node_mapping_matches(self.snapshot):
            return False
        self._committed_ts_org = {**copy.deepcopy(org), "_committed_problem_id": self.problem_id}
        self._freeze_prefix(self._prefix_folded_upto_step)
        self._prefix_decision_meta = {**self._prefix_decision_meta, "catchup_organized": True}
        return True

    async def _maybe_catchup_organize_folded_prefix(
        self, users: list[tuple[int, str]], *, eff_limit: int, expected_epoch: int,
        token_counter: Any, token_counter_explicit: bool = True,
    ) -> bool:
        """Consume a matching refresh or request just stage two under the ingest lock."""
        if not self._prefix_folded_upto_step or expected_epoch != self._session_epoch:
            return False
        req_pid = self.problem_id
        digests = [_user_digest(u) for _, u in users if u.strip()]
        if not self._has_catchup_debt() and not self._matches_catchup_version(self._snapshot_organizer(), len(digests)):
            return False

        async with self._bg_ingest_lock:
            if expected_epoch != self._session_epoch or req_pid != self.problem_id:
                return False
            if self._user_sequence_digests and digests != self._user_sequence_digests:
                return False
            target = min(self._prefix_folded_upto_step, self._ingested_steps)
            inputs_ready = self._committed_inputs_ready(expected_user_count=max(1, len(digests)))

            def adopt() -> bool:
                return self._accept_catchup(self._snapshot_organizer(), user_count=len(digests))

            if adopt():
                await self._persist()
                return True
            # Preserve the checkpoint key shape without making retries depend on readiness.
            attempt = (req_pid, target, len(digests), False)
            # A normal Judge hold may have already attempted stage two for
            # this version. Do not immediately retry a rejected parse.
            judged = self._snapshot_organizer().get("last_judge")
            if (isinstance(judged, dict) and judged.get("catchup_fold_upto_step") == target
                    and judged.get("user_turns_count") == len(digests)):
                return False
            if (not self._has_catchup_debt() or not req_pid or not self.acknowledged
                    or self.calls < self.retry_at or self._last_catchup_attempt_key == attempt):
                return False
            telemetry = {
                "catchup_only": True, "catchup_fold_upto_step": target,
                "folded_upto_step": self._prefix_folded_upto_step,
                "committed_org_fold": self._committed_org_fold,
                "committed_inputs_ready": inputs_ready,
                "frozen_prefix_tokens": self._measure_frozen_prefix_tokens(
                    token_counter, token_counter_explicit=token_counter_explicit,
                ),
                "input_limit_tokens": eff_limit,
            }
            self._last_catchup_attempt_key = attempt
            await self._persist()
            with contextlib.suppress(GraphError):
                await self._push_context_locked(telemetry, digests, epoch=expected_epoch, pid=req_pid)
                accepted = adopt()
                await self._persist()
                if expected_epoch == self._session_epoch and req_pid == self.problem_id:
                    with contextlib.suppress(OSError):
                        await asyncio.to_thread(self._record_snapshot)
                return accepted
        return False

    def _estimate_prefix_wire_tokens(
        self,
        base_msgs: list[Message],
        cand_k: int,
        *,
        eff_cal_offset: int,
        cont_tail: list[Message] | None = None,
        wire_tail: list[Message] | None = None,
        wire_tools: list[dict[str, Any]] | None = None,
        wire_tools_explicit: bool = False,
        token_counter: Any = None,
        token_counter_explicit: bool = False,
    ) -> int:
        from .messages import partition_prefix
        from .prefix_graph import (
            PREFIX_GRAPH_CONTEXT_GUIDE,
            _estimate_msgs_tokens,
            project_prefix_graph,
            render_merged_prefix_belief_graph,
            render_prefix_task_state,
        )

        if cand_k == self._prefix_folded_upto_step and self._frozen_prefix_graph_msg is not None:
            g_msg: Message | None = self._frozen_prefix_graph_msg
            t_msg: Message | None = self._frozen_prefix_task_state_msg
        elif cand_k > 0:
            g_msg = {
                "role": "developer",
                "content": render_merged_prefix_belief_graph(
                    self.snapshot,
                    fold_upto_step=cand_k,
                    committed_ts_org=self._committed_ts_org,
                ),
            }
            rts = render_prefix_task_state(
                self.snapshot,
                fold_upto_step=cand_k,
                committed_ts_org=self._committed_ts_org,
            )
            t_msg = {"role": "developer", "content": rts} if rts else None
        else:
            g_msg = None
            t_msg = None

        c_plan = partition_prefix(base_msgs, cand_k)
        proj, _ = project_prefix_graph(
            base_msgs,
            c_plan,
            self.snapshot,
            folded_upto_step=cand_k,
            frozen_prefix_msg=g_msg,
            frozen_task_state_msg=t_msg,
            committed_ts_org=self._committed_ts_org,
        )
        wire_proj = _with_system_memory(
            proj,
            PREFIX_GRAPH_CONTEXT_GUIDE,
            replace_legacy_base=True,
            task_contract_placement=self.settings.task_contract_placement,
        )
        if cont_tail:
            wire_proj = [*wire_proj, *_rewrite_report_continuation_tail(cont_tail)]
        # Prefer the exact `WindowLimits.counter` (`local_chat_template`) whenever active, and respect explicit `counter=None` (`P0-05`, `R6-P1-01`)!
        if token_counter_explicit:
            eff_counter = token_counter if callable(token_counter) else None
        else:
            eff_counter = token_counter if callable(token_counter) else (self._known_token_counter if callable(self._known_token_counter) else None)
        if eff_counter is not None:
            eff_tools = wire_tools if wire_tools_explicit else (self._known_wire_tools if self._known_wire_tools_recorded else wire_tools)
            full_msgs = [*wire_proj, *(wire_tail or ())]
            exact_cnt = eff_counter(full_msgs, eff_tools)
            if exact_cnt is not None:
                if getattr(eff_counter, "_bcg_is_calibrated_bpe", False) and self._last_prompt_tokens > 0 and self._token_calibration_offset > 0:
                    return int(exact_cnt) + int(self._token_calibration_offset)
                return int(exact_cnt)
        return _estimate_msgs_tokens(wire_proj) + eff_cal_offset

    def record_prompt_tokens(self, prompt_tokens: int) -> None:
        """Calibrate local message token estimates against provider-reported prompt_tokens."""
        if prompt_tokens <= 0:
            return
        self._last_prompt_tokens = prompt_tokens
        if self._last_estimated_tokens > 0:
            offset = prompt_tokens - self._last_estimated_tokens
            self._token_calibration_offset = max(0, min(16_000, offset))

    def _tag_untracked_loop_nudges(self, messages: list[Message]) -> None:
        if self._human_user_indices is None:
            return
        for idx, msg in enumerate(messages):
            if (
                isinstance(msg, dict)
                and msg.get("role") == "user"
                and not msg.get("transient")
                and idx not in self._human_user_indices
                and "bcg_origin" not in msg
            ):
                msg["bcg_origin"] = "runtime_nudge"

    @property
    def is_prefix_graph_route(self) -> bool:
        return self.settings.retrieval == "compaction" and self.settings.compaction_route == "prefix_graph"

    @property
    def uses_compaction_window(self) -> bool:
        return True

    def _prefix_plan(self, messages: list[Message]) -> Projection:
        from .messages import partition_prefix

        return partition_prefix(messages, self._prefix_folded_upto_step)

    def _project_prefix(self, messages: list[Message], plan: Projection) -> tuple[list[Message], dict[str, Any]]:
        placement = self.settings.task_contract_placement
        from .prefix_graph import PREFIX_GRAPH_CONTEXT_GUIDE, project_prefix_graph

        projected, details = project_prefix_graph(
            messages,
            plan,
            self.snapshot,
            folded_upto_step=self._prefix_folded_upto_step,
            frozen_prefix_msg=self._frozen_prefix_graph_msg,
            frozen_task_state_msg=self._frozen_prefix_task_state_msg,
            committed_ts_org=self._committed_ts_org,
            decision_meta=self._prefix_decision_meta or None,
        )
        details["committed_org_fold"] = self._committed_org_fold
        return _with_system_memory(
            projected,
            PREFIX_GRAPH_CONTEXT_GUIDE,
            replace_legacy_base=True,
            task_contract_placement=placement,
        ), details

    async def finish_window(self, window: WindowRequest) -> None:
        # The observer warmed the graph before the first-token timeout. Record the
        # actual wire selection once, not the preview or the failed size probes.
        clean_base_ev = {k: v for k, v in window.base_event.items() if k != "_bcg_event_seq"}
        event = {**clean_base_ev, **window.details, "messages_after": len(window.messages),
                 "compaction_window": window.audit()}
        stale_session = False
        async with self.lock:
            w_epoch = getattr(window, "_bcg_session_epoch", None)
            if getattr(window, "_bcg_stale_session", False) or (w_epoch is not None and w_epoch != self._session_epoch):
                stale_session = True
            else:
                w_full_key = getattr(window, "_bcg_full_key", "")
                is_current_full_key = bool(not self._cached_key or not w_full_key or w_full_key == self._cached_key)
                w_ev_seq = window.base_event.get("_bcg_event_seq")
                cur_ev_seq = (self._cached_event or {}).get("_bcg_event_seq")
                publish_prefix = (
                    is_current_full_key
                    and (cur_ev_seq is None or w_ev_seq == cur_ev_seq)
                    and (window.details.get("unsupported_history")
                         or (len(window.details.get("compacted_step_nums") or ()) == self._prefix_folded_upto_step
                             and window.details.get("committed_org_fold", 0) == self._committed_org_fold))
                )
                if publish_prefix:
                    self._last_estimated_tokens = int(window.tokens)
                    if w_ev_seq is not None:
                        event["_bcg_event_seq"] = w_ev_seq
                    self.last_event = event
                    if is_current_full_key:
                        self._cached_event = event
        if not stale_session:
            await self._audit_request(event)

    async def prepare_window(
        self, messages: list[Message], tail: list[Message], tools: list[dict[str, Any]] | None,
        limits: WindowLimits, max_tokens: int | None,
    ) -> tuple[list[Message], WindowRequest | None]:
        from agent_core.tokens import estimate_text_tokens

        from .window import _message_cost

        reserve = limits.default_output if max_tokens is None else max_tokens
        w_limit = limits.input_limit(reserve)
        tool_overhead_tok = estimate_text_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0
        tail_overhead_tok = sum(_message_cost(m) for m in tail) if tail else 0
        # Use the same nudge provenance for the request identity and the cache.
        self._tag_untracked_loop_nudges(messages)
        base_msgs, cont_tail, cont_indices = _safe_split_continuation_tail(messages)
        req_full_key = _digest(messages)
        req_base_key = _digest(base_msgs)

        projected, event, raw_cal_offset, prep_epoch, prep_pid = await self._prepare_with_session_ctx(
            messages,
            record=False,
            extra_overhead_tokens=tool_overhead_tok + tail_overhead_tok,
            effective_input_limit=w_limit,
            overhead_explicit=True,
            wire_tools=tools,
            wire_tail=tail,
            wire_tools_explicit=True,
            token_counter=limits.counter,
            token_counter_explicit=True,
            record_envelope_limits=limits,
            record_envelope_max_tokens=max_tokens,
        )
        def _bind_window_retry_ctx(
            w: WindowRequest,
            *,
            ep: int | None = None,
            pid: str | None = None,
        ) -> WindowRequest:
            w._bcg_base_messages = copy.deepcopy(base_msgs)  # type: ignore[attr-defined]
            w._bcg_cont_tail = copy.deepcopy(cont_tail)  # type: ignore[attr-defined]
            w._bcg_full_key = req_full_key  # type: ignore[attr-defined]
            w._bcg_base_key = req_base_key  # type: ignore[attr-defined]
            w._bcg_session_epoch = prep_epoch if ep is None else ep  # type: ignore[attr-defined]
            w._bcg_problem_id = prep_pid if pid is None else pid  # type: ignore[attr-defined]
            return w

        window = _bind_window_retry_ctx(
            await asyncio.to_thread(
                WindowRequest, (projected, event),
                limit=w_limit, reserved=reserve, tools=tools, tail=tail, counter=limits.counter,
                allow_wire_tool_trim=False,
                calibration_offset=raw_cal_offset,
            )
        )
        # Unified 95% -> 92% safety valve on prefix_graph (`P0-R02`, `P0-R03`, `P2-R05`, `R5-P0-10`, `R6-P0-05`):
        # uses `window.effective_tokens` dynamically across estimate/exact switches and enforces strict `prep_epoch` isolation!
        if w_limit is not None:
            safety_ceil_95 = int(w_limit * 0.95)
            safety_stop_92 = int(w_limit * 0.92)
            safety_active = bool(
                event.get("safety_valve_triggered")
                or window.effective_tokens > safety_ceil_95
            )
            org_changed = window.details.get("committed_org_fold", 0) != self._committed_org_fold
            if safety_active or window.effective_tokens > w_limit or w_limit <= 0 or self._has_catchup_debt() or org_changed:
                async with self.lock:
                    if self._session_epoch != prep_epoch:
                        window._bcg_stale_session = True  # type: ignore[attr-defined]
                        return window.messages, window

                    is_unsupported_hist = bool(event.get("unsupported_history") or window.details.get("unsupported_history"))
                    total_base_steps = 0
                    if not is_unsupported_hist:
                        try:
                            steps, _, users, _, diverged = self._trajectory_identity(base_msgs)
                            if diverged or req_base_key != _digest(base_msgs):
                                window._bcg_stale_session = True  # type: ignore[attr-defined]
                                return window.messages, window
                            total_base_steps = len(steps)
                        except UnsupportedHistory:
                            is_unsupported_hist = True
                    self._ensure_hydrated_committed_ts_org()
                    eligible_max_k = self._prefix_folded_upto_step if is_unsupported_hist else max(0, total_base_steps - 1)
                    if safety_active and not is_unsupported_hist and total_base_steps >= 2 and self._ingested_steps < eligible_max_k:
                        await self._wait_background_ingest()
                        if self._session_epoch != prep_epoch:
                            window._bcg_stale_session = True  # type: ignore[attr-defined]
                            return window.messages, window
                        if self._ingested_steps < eligible_max_k:
                            with contextlib.suppress(GraphError):
                                await self._sync_graph_steps(
                                    base_msgs,
                                    up_to_completed_step=eligible_max_k,
                                    force_organize=False,
                                    suppress_organizer=True,
                                    extra_overhead_tokens=tool_overhead_tok + tail_overhead_tok,
                                    effective_input_limit=w_limit,
                                    overhead_explicit=True,
                                    wire_tools=tools,
                                    wire_tail=tail,
                                    wire_tools_explicit=True,
                                    token_counter=limits.counter,
                                    token_counter_explicit=True,
                                    expected_epoch=prep_epoch,
                                    cont_tail_override=cont_tail or None,
                                )
                            if self._session_epoch != prep_epoch:
                                window._bcg_stale_session = True  # type: ignore[attr-defined]
                                return window.messages, window
                    prep_pid = self.problem_id
                    window._bcg_problem_id = prep_pid  # type: ignore[attr-defined]
                    if window.base_event.get("problem_id") != prep_pid:
                        event = window.base_event = window.details = {**window.details, "problem_id": prep_pid}
                    max_safe_k = self._prefix_folded_upto_step if is_unsupported_hist else min(self._ingested_steps, eligible_max_k)
                    prev_outer_k = self._prefix_folded_upto_step
                    request_k = len(window.details.get("compacted_step_nums") or ())
                    catch_up = not is_unsupported_hist and (
                        request_k < prev_outer_k <= eligible_max_k
                        or window.details.get("committed_org_fold", 0) != self._committed_org_fold
                    )
                    # Only the latest prepared request owns the caches. Both requests may
                    # advance k, and an earlier request must still persist any actual fold.
                    owns_cache = (self._cached_event or {}).get("_bcg_event_seq") in (None, event.get("_bcg_event_seq"))
                    reprojected = False
                    advanced_in_window = False
                    raw_cal_offset = (
                        max(0, self._token_calibration_offset)
                        if self._last_prompt_tokens > 0
                        else 0
                    )
                    window.calibration_offset = raw_cal_offset

                    # A sibling may have committed a fold while this request was counting its own draft.
                    # Reprice that prefix first, even if the acknowledged cursor has no more steps.
                    refreshed = False
                    while True:
                        if catch_up:
                            catch_up = False
                        elif safety_active and self._prefix_folded_upto_step < max_safe_k and window.effective_tokens > safety_stop_92:
                            nk = self._prefix_folded_upto_step + 1
                            self._freeze_prefix(nk)
                            advanced_in_window = True
                            self._last_compaction_step = total_base_steps
                            prev_dm = self._prefix_decision_meta if isinstance(self._prefix_decision_meta, dict) else {}
                            self._prefix_decision_meta = {
                                "decision": "advance_fold",
                                "prev_fold_upto_step": int(prev_dm.get("prev_fold_upto_step", prev_outer_k)),
                                "fold_upto_step": nk,
                                "tsg_advanced": bool(prev_dm.get("tsg_advanced", False)),
                                "safety_valve_advanced": True,
                                "decision_source": "outer_window_safety_valve",
                                "reason": str(prev_dm.get("reason") or "95%->92% physical window safety valve"),
                            }

                        else:
                            if is_unsupported_hist:
                                break
                            refreshed = await self._maybe_catchup_organize_folded_prefix(
                                users, eff_limit=w_limit, expected_epoch=prep_epoch, token_counter=limits.counter,
                            )
                            if self._session_epoch != prep_epoch or self.problem_id != prep_pid:
                                window._bcg_stale_session = True  # type: ignore[attr-defined]
                                return window.messages, window
                            if not refreshed:
                                break

                        plan = self._prefix_plan(base_msgs)
                        proj_base, new_details = self._project_prefix(base_msgs, plan)
                        reprojected = True
                        if owns_cache:
                            self._pre_cont_key = req_base_key
                            self._pre_cont_projection = copy.deepcopy(proj_base)
                            self._pre_cont_event = {**new_details, "system_memory": self.context_guide, "problem_id": prep_pid}
                        if cont_tail:
                            projected = [*proj_base, *_rewrite_report_continuation_tail(cont_tail)]
                            new_details = {
                                **new_details,
                                "continuation_frozen": True,
                                "continuation_messages": len(cont_tail),
                                "retained_indices": [*new_details.get("retained_indices", []), *cont_indices],
                            }
                        else:
                            projected = proj_base
                        event = {
                            **window.base_event,
                            **new_details,
                            "safety_valve_triggered": safety_active,
                            **({"catchup_organized": True} if refreshed else {}),
                            "messages_after": len(projected),
                        }
                        window = _bind_window_retry_ctx(
                            await asyncio.to_thread(
                                WindowRequest, (projected, event),
                                limit=w_limit, reserved=reserve, tools=tools, tail=tail, counter=limits.counter,
                                allow_wire_tool_trim=False,
                                calibration_offset=raw_cal_offset,
                            ),
                            ep=prep_epoch,
                            pid=prep_pid,
                        )
                        if self._session_epoch != prep_epoch:
                            window._bcg_stale_session = True  # type: ignore[attr-defined]
                            return window.messages, window
                        if refreshed:
                            break  # Repricing a same-boundary refresh must never fold an extra step.

                    if owns_cache and reprojected:
                        self._cached_key = req_full_key
                        self._cached_eff_limit = w_limit
                        self._cached_extra_overhead = tool_overhead_tok + tail_overhead_tok
                        self._cached_projection = copy.deepcopy(projected)
                        self._cached_event = self.last_event = event
                    if advanced_in_window:
                        await self._persist()
                        if self._session_epoch != prep_epoch:
                            window._bcg_stale_session = True  # type: ignore[attr-defined]
                            return window.messages, window

                    if (window.effective_tokens > w_limit or w_limit <= 0) and self._prefix_folded_upto_step >= max_safe_k:
                        # Distinguish genuine irreducible final step (`k == t-1`) vs degraded Graph server lag (`k == k_ack < t-1`, `P0-R03`),
                        # and let `WindowRequest.effective_tokens` handle calibration directly without mutating `window.limit` (`R5-P0-10`)!
                        graph_sync_lagged = (not is_unsupported_hist) and (self._prefix_folded_upto_step < eligible_max_k)
                        forced_ev = {
                            **event,
                            "has_unfolded_raw_steps": False,
                            **({"degraded_graph_lag_trim": True} if graph_sync_lagged else {}),
                            **({"unsupported_history": True} if is_unsupported_hist else {}),
                        }
                        if w_limit > 0:
                            window = _bind_window_retry_ctx(
                                await asyncio.to_thread(
                                    WindowRequest, (projected, forced_ev),
                                    limit=w_limit, reserved=reserve, tools=tools, tail=tail, counter=limits.counter,
                                    allow_wire_tool_trim=True,
                                    prefer_oldest_wire_trim=graph_sync_lagged,
                                    calibration_offset=raw_cal_offset,
                                ),
                                ep=prep_epoch,
                                pid=prep_pid,
                            )
                            if self._session_epoch != prep_epoch:
                                window._bcg_stale_session = True  # type: ignore[attr-defined]
                                return window.messages, window
                        else:
                            window.details = {**window.details, **forced_ev}
                            window.limit = w_limit
                        new_ev = {
                            **window.base_event,
                            **window.details,
                            "messages_after": len(window.messages),
                            "compaction_window": window.audit(),
                        }
                        if owns_cache:
                            self.last_event = new_ev
                            if not self._cached_key or self._cached_key == req_full_key:
                                self._cached_event = new_ev
                        _bind_window_retry_ctx(window, ep=prep_epoch, pid=prep_pid)

        return window.messages, window

    async def retry_prefix_overflow(self, window: WindowRequest, exc: Exception) -> bool:
        """Async provider-overflow recovery for `prefix_graph` (`P0-R04`, `P0-06`, `R4-P0-02`, `R4-P0-03`, `R6-P0-05`, `R6-P0-06`):
        fold 1 earliest step at a time using 92% hysteresis BEFORE any wire tool/continuation trim!
        """
        from .window import is_provider_overflow_error

        if not is_provider_overflow_error(exc):
            return False
        async with self.lock:
            if getattr(window, "_bcg_stale_session", False):
                return False
            if window.details.get("unsupported_history") or window.base_event.get("unsupported_history"):
                window.details = {**window.details, "has_unfolded_raw_steps": False, "unsupported_history": True}
                return False

            w_epoch = getattr(window, "_bcg_session_epoch", None)
            if w_epoch is not None and w_epoch != self._session_epoch:
                return False
            w_pid = getattr(window, "_bcg_problem_id", None)
            if w_epoch is None and w_pid and self.problem_id and w_pid != self.problem_id:
                return False
            w_base = getattr(window, "_bcg_base_messages", None)
            w_cont = getattr(window, "_bcg_cont_tail", None)
            w_full_key = str(getattr(window, "_bcg_full_key", "") or "")
            base_msgs = copy.deepcopy(w_base) if isinstance(w_base, list) else list(self._last_base_messages)
            bound_cont_tail = copy.deepcopy(w_cont) if isinstance(w_cont, list) else None
            if not base_msgs:
                return False
            base_key = _digest(base_msgs)
            if getattr(window, "_bcg_base_key", base_key) != base_key:
                return False
            is_current_base = base_key == _digest(self._last_base_messages)
            try:
                steps, _, users, _, diverged = self._trajectory_identity(base_msgs)
            except UnsupportedHistory:
                window.details = {**window.details, "has_unfolded_raw_steps": False, "unsupported_history": True}
                return False
            # A changed PID alone is a remote reconnect. Never reset live state for a stale retry.
            if diverged:
                return False

            window.calibration_offset = (
                max(0, self._token_calibration_offset)
                if self._last_prompt_tokens > 0
                else 0
            )
            self._ensure_hydrated_committed_ts_org()
            total_base_steps = len(steps)
            eligible_max_k = max(0, total_base_steps - 1)
            fold_attempts = int(getattr(window, "prefix_fold_retries", 0) or 0)
            if fold_attempts >= max(64, eligible_max_k + 2):
                return False
            if total_base_steps >= 2 and self._ingested_steps < eligible_max_k:
                await self._wait_background_ingest()
                if w_epoch is not None and w_epoch != self._session_epoch:
                    return False
                if self._ingested_steps < eligible_max_k:
                    with contextlib.suppress(GraphError):
                        await self._sync_graph_steps(
                            base_msgs,
                            up_to_completed_step=eligible_max_k,
                            force_organize=False,
                            suppress_organizer=True,
                            effective_input_limit=window.limit,
                            wire_tools=window.tools,
                            wire_tail=window.tail,
                            wire_tools_explicit=True,
                            token_counter=window.counter,
                            token_counter_explicit=True,
                            expected_epoch=w_epoch if type(w_epoch) is int else self._session_epoch,
                            cont_tail_override=bound_cont_tail or None,
                        )
                    if w_epoch is not None and w_epoch != self._session_epoch:
                        return False
            window._bcg_problem_id = self.problem_id  # type: ignore[attr-defined]
            if window.base_event.get("problem_id") != self.problem_id:
                window.base_event = {**window.base_event, "problem_id": self.problem_id}
                window.details = {**window.details, "problem_id": self.problem_id}
            max_safe_k = min(self._ingested_steps, eligible_max_k)
            request_k = len(window.details.get("compacted_step_nums") or ())
            catch_up = (request_k < self._prefix_folded_upto_step <= eligible_max_k
                        or window.details.get("committed_org_fold", 0) != self._committed_org_fold)
            retry_epoch, retry_pid = self._session_epoch, self.problem_id

            start_k = self._prefix_folded_upto_step
            target_stop_92 = int(window.limit * 0.92) if (window.limit is not None and window.limit > 0) else None
            steps_folded_this_retry = 0
            latest_untrimmed_proj: list[Message] | None = None

            refreshed = False
            while True:
                if catch_up:
                    # A sibling may have refreshed the prefix at exactly the same k.
                    steps_folded_this_retry = max(0, self._prefix_folded_upto_step - request_k)
                    catch_up = False
                elif self._prefix_folded_upto_step < max_safe_k and (
                    latest_untrimmed_proj is None or (target_stop_92 is not None and window.effective_tokens > target_stop_92)
                ):
                    nk = self._prefix_folded_upto_step + 1
                    self._freeze_prefix(nk)
                    steps_folded_this_retry += 1
                    self._last_compaction_step = total_base_steps
                    self._prefix_decision_meta = {
                        "decision": "advance_fold",
                        "prev_fold_upto_step": start_k,
                        "fold_upto_step": nk,
                        "tsg_advanced": False,
                        "safety_valve_advanced": True,
                        "decision_source": "provider_overflow_retry",
                        "reason": "Provider context_length_exceeded -> incremental prefix fold to <=92%",
                    }
                else:
                    refreshed = await self._maybe_catchup_organize_folded_prefix(
                        users, eff_limit=window.limit or 0, expected_epoch=retry_epoch, token_counter=window.counter,
                    )
                    if retry_epoch != self._session_epoch or retry_pid != self.problem_id:
                        window._bcg_stale_session = True  # type: ignore[attr-defined]
                        return False
                    if not refreshed:
                        break
                new_plan = self._prefix_plan(base_msgs)
                proj_base, new_details = self._project_prefix(base_msgs, new_plan)
                if is_current_base:
                    self._pre_cont_key = _digest(base_msgs)
                    self._pre_cont_projection = copy.deepcopy(proj_base)
                    self._pre_cont_event = {**new_details, "system_memory": self.context_guide, "problem_id": self.problem_id}

                if window.details.get("continuation_frozen"):
                    old_cont_cnt = int(window.details.get("continuation_messages") or 0)
                    if bound_cont_tail:
                        cont_part = _rewrite_report_continuation_tail(bound_cont_tail)
                    else:
                        tail_cnt = len(window.tail)
                        raw_without_tail = window.messages[:-tail_cnt] if tail_cnt else window.messages
                        cont_part = raw_without_tail[-old_cont_cnt:] if old_cont_cnt > 0 else []
                    prev_ret = list(window.details.get("retained_indices") or [])
                    cont_ret_indices = prev_ret[-old_cont_cnt:] if (old_cont_cnt > 0 and len(prev_ret) >= old_cont_cnt) else []
                    proj_full = [*proj_base, *cont_part]
                    new_details = {
                        **new_details,
                        "continuation_frozen": True,
                        "continuation_messages": len(cont_part),
                        "retained_indices": [*new_details.get("retained_indices", []), *cont_ret_indices],
                    }
                else:
                    proj_full = proj_base
                latest_untrimmed_proj = copy.deepcopy(proj_full)
                merged_ev = {**window.base_event, **new_details, "messages_after": len(proj_full), "safety_valve_triggered": True}
                if refreshed:
                    merged_ev["catchup_organized"] = True
                window.base_event = merged_ev
                window._apply((proj_full, merged_ev))
                if refreshed:
                    break

            if latest_untrimmed_proj is None:
                window.details = {**window.details, "has_unfolded_raw_steps": False}
                window.prefer_oldest_wire_trim = self._prefix_folded_upto_step < eligible_max_k
                return False

            window.prefix_fold_retries = fold_attempts + steps_folded_this_retry  # type: ignore[attr-defined]
            window.retries += 1

            # Cache ONLY when `w_full_key` matches `self._cached_key` so sibling continuation drafts sharing `base` NEVER cross-pollute (`R6-P0-06`, `R5-P1-13`)!
            same_event = (self._cached_event or {}).get("_bcg_event_seq") in (None, window.base_event.get("_bcg_event_seq"))
            is_exact_cached_req = bool(is_current_base and same_event and w_full_key and w_full_key == self._cached_key)
            if is_exact_cached_req and latest_untrimmed_proj is not None:
                self._cached_projection = latest_untrimmed_proj
                self._cached_eff_limit = window.limit
            elif self._prefix_folded_upto_step > start_k or refreshed:
                # Fold boundary advanced: invalidate any sibling full-request projection cached at old `k` so it rebuilds from `_pre_cont_projection`!
                self._cached_key = ""
                self._cached_projection = None

            # If all foldable steps were exhausted and the request STILL exceeds `window.limit`, apply wire-copy trim before re-sending (`R4-P0-03A`, `R5-P0-10`)!
            if (
                window.limit is not None
                and window.limit > 0
                and window.effective_tokens > window.limit
                and self._prefix_folded_upto_step >= max_safe_k
            ):
                window.details = {**window.details, "has_unfolded_raw_steps": False}
                window.prefer_oldest_wire_trim = self._prefix_folded_upto_step < eligible_max_k
                window.retry_overflow(exc)

            final_retry_ev = {
                **window.base_event,
                **window.details,
                "messages_after": len(window.messages),
                "compaction_window": window.audit(),
            }
            if is_current_base and (same_event or self._prefix_folded_upto_step > start_k):
                self.last_event = final_retry_ev
            if is_exact_cached_req:
                self._cached_event = final_retry_ev
            await self._persist()
            return True

    async def _audit_request(self, event: dict[str, Any]) -> None:
        clean_ev = {k: v for k, v in event.items() if k != "_bcg_event_seq"}
        try:
            await asyncio.to_thread(self._record, clean_ev)
        except OSError:
            logger.warning("BCG request audit could not be written")

    def _step_for_graph(self, step: Step) -> Step:
        """Allow a team to expose submitted report text on the graph wire only."""
        return step

    async def _sync_graph_steps(
        self,
        messages: list[Message],
        *,
        up_to_completed_step: int | None = None,
        force_organize: bool = False,
        suppress_organizer: bool = False,
        extra_overhead_tokens: int = 0,
        effective_input_limit: int | None = None,
        overhead_explicit: bool = False,
        wire_tools: list[dict[str, Any]] | None = None,
        wire_tail: list[Message] | None = None,
        wire_tools_explicit: bool = False,
        token_counter: Any = None,
        token_counter_explicit: bool = False,
        expected_epoch: int | None = None,
        cont_tail_override: list[Message] | None = None,
    ) -> int:
        """Push un-ingested lookahead-ready completed steps to BeliefGraphBuilder sequentially."""
        from .prefix_graph import build_step_wire_turns, compute_prefix_context_telemetry

        async with self._bg_ingest_lock:
            if expected_epoch is not None and expected_epoch != self._session_epoch:
                return 0
            base_msgs, _cont_tail, _cont_idx = _safe_split_continuation_tail(messages)
            eff_cont_tail = cont_tail_override if cont_tail_override else (_cont_tail or None)
            # Validate checkpoint consistency and verify remote BEFORE any early return (`P0-03`, `P0-04`, `P1-R11`)!
            steps, active, users = self._validate_trajectory(base_msgs)
            if expected_epoch is not None and expected_epoch != self._session_epoch:
                return 0
            nonempty_users = [(ui, ut) for ui, ut in users if str(ut or "").strip()]
            if not nonempty_users or (not steps and len(nonempty_users) <= max(1, self._ingested_user_count)):
                return 0

            if up_to_completed_step is not None:
                target_max = min(len(steps), max(0, up_to_completed_step))
            elif active is not None and active.calls:
                target_max = len(steps)
            else:
                # Never push Step `len(steps)` before Step `len(steps)+1`'s lookahead assistant turn exists!
                target_max = max(0, len(steps) - 1)

            cur_u_digs = [_user_digest(ut) for _ui, ut in nonempty_users]
            first_q_dig = cur_u_digs[0]
            if not self.problem_id:
                self._reconnect_preserving_prefix(question_digest=first_q_dig)
                target_max = max(target_max, min(len(steps), self._prefix_folded_upto_step))
            elif self.tainted or self.verify_remote:
                req_epoch_get = self._session_epoch
                req_pid_get = self.problem_id
                remote_snap = None
                transient_get_err: Exception | None = None
                try:
                    remote_snap = await self.backend.get(req_pid_get)
                except Exception as exc:
                    transient_get_err = exc
                if req_epoch_get != self._session_epoch or req_pid_get != self.problem_id:
                    return 0
                remote_steps = (
                    remote_snap.get("ingested_steps")
                    if isinstance(remote_snap, dict) and type(remote_snap.get("ingested_steps")) is int
                    else -1
                )
                # Verify remote step AND user-sequence cursors WITHOUT ever accepting server rollbacks (`R5-P0-06`),
                # uninitialized sessions (`R6-P0-08`), or lost-ACK follow-up constraint replacements (`R6-P0-07`)!
                remote_valid = False
                pend = self._pending_graph_push if isinstance(self._pending_graph_push, dict) else None
                remote_users_ok = True
                rem_u_digs: list[str] | None = None
                if isinstance(remote_snap, dict) and "user_sequence_digests" in remote_snap:
                    raw_rud = remote_snap.get("user_sequence_digests")
                    if not isinstance(raw_rud, list):
                        remote_users_ok = False
                    else:
                        rem_u_digs = [str(x) for x in raw_rud]
                        min_req_u = max(self._ingested_user_count, 1)
                        if not (min_req_u <= len(rem_u_digs) <= len(cur_u_digs)) or rem_u_digs != cur_u_digs[: len(rem_u_digs)]:
                            remote_users_ok = False
                elif isinstance(remote_snap, dict) and "user_turns_count" in remote_snap:
                    rem_ucnt = remote_snap.get("user_turns_count")
                    min_req_u = max(self._ingested_user_count, 1)
                    if type(rem_ucnt) is not int or not (min_req_u <= rem_ucnt <= len(cur_u_digs)):
                        remote_users_ok = False
                    elif pend is not None and pend.get("kind") == "users":
                        p_udigs = pend.get("user_digests")
                        if not isinstance(p_udigs, list) or p_udigs != cur_u_digs[: len(p_udigs)]:
                            remote_users_ok = False
                elif pend is not None and pend.get("kind") == "users":
                    p_udigs = pend.get("user_digests")
                    if not isinstance(p_udigs, list) or p_udigs != cur_u_digs[: len(p_udigs)]:
                        remote_users_ok = False

                if (
                    remote_users_ok
                    and isinstance(remote_snap, dict)
                    and remote_snap.get("engine") == "belief_v2"
                    and not remote_snap.get("finalized")
                    and self._ingested_steps <= remote_steps <= len(steps)
                    and self._prefix_folded_upto_step <= min(remote_steps, max(0, len(steps) - 1))
                ):
                    if remote_steps == self._ingested_steps:
                        if remote_steps == 0 and not self.acknowledged:
                            if (
                                pend is not None
                                and pend.get("kind") == "init"
                                and pend.get("user_dig") == first_q_dig
                                and isinstance(pend.get("turns"), list)
                            ):
                                self.acknowledged = [
                                    {"role": str(t["role"]), "content": str(t["content"])}
                                    for t in pend["turns"]
                                    if isinstance(t, dict)
                                ]
                                self._user_sequence_digests = [first_q_dig]
                                self._ingested_user_count = 1
                                remote_valid = True
                        elif len(self._step_digests) == remote_steps:
                            remote_valid = True
                        elif len(self._step_call_sigs) == remote_steps and all(
                            self._step_call_sigs[i] == list(steps[i].calls.keys())
                            for i in range(remote_steps)
                        ):
                            self._step_digests = [
                                {
                                    "own": self._step_signature(steps[idx_r]),
                                    "lookahead": self._lookahead_signature(
                                        self._lookahead_for_step(steps, active, idx_r + 1)
                                    ),
                                }
                                for idx_r in range(remote_steps)
                            ]
                            remote_valid = True
                    elif (
                        remote_steps == self._ingested_steps + 1
                        and pend is not None
                        and pend.get("kind") == "step"
                        and pend.get("step") == remote_steps
                        and pend.get("own") == self._step_signature(steps[remote_steps - 1])
                        and (
                            not pend.get("lookahead")
                            or pend.get("lookahead")
                            == self._lookahead_signature(self._lookahead_for_step(steps, active, remote_steps))
                        )
                    ):
                        if not self.acknowledged:
                            init_bf = [GRAPH_PREAMBLE, {"role": "user", "content": nonempty_users[0][1]}]
                            self.acknowledged.extend([{"role": t["role"], "content": t["content"]} for t in init_bf])
                            self._user_sequence_digests = [first_q_dig]
                            self._ingested_user_count = 1
                        pend_turns = pend.get("turns")
                        if isinstance(pend_turns, list) and pend_turns:
                            self.acknowledged.extend([
                                {"role": str(t["role"]), "content": str(t["content"])}
                                for t in pend_turns
                                if isinstance(t, dict)
                            ])
                        else:
                            bf_la = self._lookahead_for_step(steps, active, remote_steps)
                            bf_turns = build_step_wire_turns(
                                remote_steps,
                                steps[remote_steps - 1],
                                bf_la,
                                raw_results=self.raw_results,
                                raw_tool_errors=self.raw_tool_errors,
                            )
                            self.acknowledged.extend([{"role": t["role"], "content": t["content"]} for t in bf_turns])
                        self._ingested_steps = remote_steps
                        self._step_call_sigs = [list(st.calls.keys()) for st in steps[:remote_steps]]
                        self._step_digests = list(self._step_digests[: remote_steps - 1])
                        while len(self._step_digests) < remote_steps - 1:
                            idx_fill = len(self._step_digests)
                            self._step_digests.append({
                                "own": self._step_signature(steps[idx_fill]),
                                "lookahead": self._lookahead_signature(
                                    self._lookahead_for_step(steps, active, idx_fill + 1)
                                ),
                            })
                        self._step_digests.append({
                            "own": str(pend["own"]),
                            "lookahead": str(pend.get("lookahead") or ""),
                        })
                        remote_valid = True

                if remote_valid and isinstance(remote_snap, dict):
                    if rem_u_digs is not None and len(rem_u_digs) > self._ingested_user_count:
                        prev_uc = max(1, self._ingested_user_count)
                        for _ui_sync, ut_sync in nonempty_users[prev_uc : len(rem_u_digs)]:
                            self.acknowledged.append({"role": "user", "content": ut_sync})
                        self._user_sequence_digests = list(rem_u_digs)
                        self._ingested_user_count = len(rem_u_digs)
                    elif rem_u_digs is not None and not self._user_sequence_digests:
                        self._user_sequence_digests = list(rem_u_digs)
                        self._ingested_user_count = len(rem_u_digs)
                    self.snapshot = remote_snap
                    self._pending_graph_push = None
                    self.tainted = False
                    self.verify_remote = False
                    await self._persist()
                    # Re-check `req_epoch_get`/`req_pid_get` AFTER `await self._persist()` (`R5-P0-05`)!
                    if req_epoch_get != self._session_epoch or req_pid_get != self.problem_id:
                        return 0
                elif transient_get_err is not None and self.snapshot and (
                    self._prefix_folded_upto_step > 0 or self._ingested_steps > 0
                ):
                    # Do NOT wipe monotonic folded boundary `k` OR acknowledged steps at `k == 0` on transient GET timeout (`P0-R3-03A`)!
                    raise GraphError(f"transient_remote_verify_failed: {transient_get_err}") from transient_get_err
                else:
                    self._reconnect_preserving_prefix(question_digest=first_q_dig)
                    target_max = max(target_max, min(len(steps), self._prefix_folded_upto_step))

            # Pin `req_epoch` and `req_pid` strictly once for this invocation and re-verify after EVERY `await` (`R5-P0-05`)!
            req_epoch = self._session_epoch
            req_pid = self.problem_id
            if target_max <= self._ingested_steps and len(nonempty_users) <= max(1, self._ingested_user_count) and not force_organize:
                return 0

            written = 0
            if not self.acknowledged:
                if req_epoch != self._session_epoch or req_pid != self.problem_id:
                    return 0
                init_batch = [GRAPH_PREAMBLE, {"role": "user", "content": nonempty_users[0][1]}]
                wire_preamble = dict(GRAPH_PREAMBLE)
                if self._prefix_folded_upto_step > 0 and self._frozen_recovery_snapshot.get("engine") == "belief_v2":
                    wire_preamble["seed_frozen_snapshot"] = copy.deepcopy(self._frozen_recovery_snapshot)
                    org_fold = self._committed_ts_org.get("fold_upto_step")
                    if type(org_fold) is int and 0 < org_fold <= self._prefix_folded_upto_step:
                        wire_preamble["seed_frozen_snapshot"]["committed_org"] = copy.deepcopy(self._committed_ts_org)
                wire_init_batch: list[dict[str, Any]] = [
                    wire_preamble,
                    {"role": "user", "content": nonempty_users[0][1], "user_turn_index": 0},
                ]
                self._pending_graph_push = {
                    "kind": "init",
                    "user_dig": first_q_dig,
                    "user_digests": [first_q_dig],
                    "turns": [{"role": t["role"], "content": t["content"]} for t in init_batch],
                }
                self.tainted = True
                await self._persist()
                if req_epoch != self._session_epoch or req_pid != self.problem_id:
                    return 0
                snap = await self.backend.push(req_pid, wire_init_batch)
                if req_epoch != self._session_epoch or req_pid != self.problem_id:
                    return 0
                self._verify_graph_ack(
                    snap,
                    expected_steps=0,
                    req_epoch=req_epoch,
                    req_pid=req_pid,
                    expected_user_digests=[first_q_dig],
                )
                self.snapshot = snap
                self.acknowledged.extend([{"role": t["role"], "content": t["content"]} for t in init_batch])
                self._user_sequence_digests = [first_q_dig]
                self._ingested_user_count = 1
                self._pending_graph_push = None
                self.tainted = False
                await self._persist()
                if req_epoch != self._session_epoch or req_pid != self.problem_id:
                    return written
                written += len(init_batch)

            # Push any subsequent human user follow-up constraints (`users[1:]`, `P1-R13`, `R4-P1-02`, `R5-P0-09`, `R5-P1-03`, `R6-P0-07`, `R6-P1-04`)
            if len(nonempty_users) > max(1, self._ingested_user_count):
                start_u_pos = max(1, self._ingested_user_count)
                extra_users = [
                    {"role": "user", "content": u_txt}
                    for _u_idx, u_txt in nonempty_users[start_u_pos:]
                    if str(u_txt or "").strip()
                ]
                if extra_users:
                    if req_epoch != self._session_epoch or req_pid != self.problem_id:
                        return written
                    exp_u_steps = self._ingested_steps
                    wire_extra_users: list[dict[str, Any]] = [
                        {"role": "user", "content": t["content"], "user_turn_index": start_u_pos + idx_u}
                        for idx_u, t in enumerate(extra_users)
                    ]
                    wire_extra_users[-1] = {
                        **wire_extra_users[-1],
                        "context_state": {"suppress_organizer": True},
                    }
                    self._pending_graph_push = {
                        "kind": "users",
                        "step": exp_u_steps,
                        "user_count": len(nonempty_users),
                        "user_digests": list(cur_u_digs),
                    }
                    self.tainted = True
                    await self._persist()
                    if req_epoch != self._session_epoch or req_pid != self.problem_id:
                        return written
                    snap = await self.backend.push(req_pid, wire_extra_users)
                    if req_epoch != self._session_epoch or req_pid != self.problem_id:
                        return written
                    self._verify_graph_ack(
                        snap,
                        expected_steps=exp_u_steps,
                        req_epoch=req_epoch,
                        req_pid=req_pid,
                        expected_user_digests=cur_u_digs,
                    )
                    self.snapshot = snap
                    self.acknowledged.extend(extra_users)
                    self._user_sequence_digests = list(cur_u_digs)
                    self._ingested_user_count = len(nonempty_users)
                    self._pending_graph_push = None
                    self.tainted = False
                    await self._persist()
                    if req_epoch != self._session_epoch or req_pid != self.problem_id:
                        return written
                    written += len(extra_users)

            lim_sync, eff_cal_sync = self._resolve_prefix_wire_budget(
                extra_overhead_tokens=extra_overhead_tokens,
                effective_input_limit=effective_input_limit,
                overhead_explicit=overhead_explicit,
            )
            telemetry = compute_prefix_context_telemetry(
                base_msgs,
                folded_upto_step=self._prefix_folded_upto_step,
                frozen_prefix_msg=self._frozen_prefix_graph_msg,
                frozen_task_state_msg=self._frozen_prefix_task_state_msg,
                last_task_state_tokens=self._last_task_state_tokens,
                input_limit_tokens=lim_sync,
                calibration_offset=eff_cal_sync,
            )
            exact_sync_tok = self._estimate_prefix_wire_tokens(
                base_msgs,
                self._prefix_folded_upto_step,
                eff_cal_offset=eff_cal_sync,
                cont_tail=eff_cont_tail,
                wire_tail=wire_tail,
                wire_tools=wire_tools,
                wire_tools_explicit=wire_tools_explicit,
                token_counter=token_counter,
                token_counter_explicit=token_counter_explicit,
            )
            telemetry["current_tokens"] = int(exact_sync_tok)
            telemetry["frozen_prefix_tokens"] = self._measure_frozen_prefix_tokens(
                token_counter, token_counter_explicit=token_counter_explicit,
            )
            if lim_sync > 0:
                rem_sync = max(0, lim_sync - exact_sync_tok)
                telemetry["remaining_tokens"] = int(rem_sync)
                med_s = int(telemetry.get("median_step_tokens") or 2400)
                rec_s = int(telemetry.get("recent_step_tokens") or 2400)
                pace_s = max(600, round(0.55 * med_s + 0.45 * min(rec_s, round(2.2 * med_s))))
                telemetry["headroom_steps"] = round(rem_sync / pace_s, 1)

            inputs_ready = self._committed_inputs_ready(expected_user_count=len(nonempty_users))
            committed_org_fold = self._committed_org_fold
            telemetry["committed_inputs_ready"] = inputs_ready
            telemetry["committed_org_fold"] = committed_org_fold
            auto_suppress = lim_sync > 0 and telemetry["current_tokens"] * 100 >= lim_sync * 95
            eff_suppress = bool(suppress_organizer or auto_suppress)
            if eff_suppress:
                telemetry["suppress_organizer"] = True
                telemetry.pop("force_organize", None)
            elif force_organize:
                telemetry["force_organize"] = True

            for s in range(self._ingested_steps + 1, target_max + 1):
                if req_epoch != self._session_epoch or req_pid != self.problem_id:
                    return written
                lookahead_step = self._lookahead_for_step(steps, active, s)
                ctx_arg = (
                    telemetry
                    if s == target_max
                    else {
                        "suppress_organizer": True,
                        "committed_inputs_ready": inputs_ready,
                        "committed_org_fold": committed_org_fold,
                    }
                )
                step_turns = build_step_wire_turns(
                    s,
                    self._step_for_graph(steps[s - 1]),
                    lookahead_step,
                    context_state=ctx_arg,
                    raw_results=self.raw_results,
                    raw_tool_errors=self.raw_tool_errors,
                )
                step_own_sig = self._step_signature(steps[s - 1])
                step_la_sig = self._lookahead_signature(lookahead_step)
                self._pending_graph_push = {
                    "kind": "step",
                    "step": s,
                    "own": step_own_sig,
                    "lookahead": step_la_sig,
                    "turns": [{"role": t["role"], "content": t["content"]} for t in step_turns],
                }
                self.tainted = True
                await self._persist()
                if req_epoch != self._session_epoch or req_pid != self.problem_id:
                    return written
                snap = await self.backend.push(req_pid, step_turns)
                # Abort cleanly without polluting the new session if `_reset()` occurred while `backend.push` was in flight (`R4-P0-05`)!
                if req_epoch != self._session_epoch or req_pid != self.problem_id:
                    return written
                self._verify_graph_ack(
                    snap,
                    expected_steps=s,
                    req_epoch=req_epoch,
                    req_pid=req_pid,
                    expected_user_digests=cur_u_digs,
                )
                self.snapshot = snap
                self.acknowledged.extend([{"role": t["role"], "content": t["content"]} for t in step_turns])
                self._ingested_steps = s
                self._step_call_sigs = [list(st.calls.keys()) for st in steps[:s]]
                if len(self._step_digests) >= s:
                    self._step_digests = self._step_digests[: s - 1]
                while len(self._step_digests) < s - 1:
                    idx_fill = len(self._step_digests)
                    self._step_digests.append({
                        "own": self._step_signature(steps[idx_fill]),
                        "lookahead": self._lookahead_signature(self._lookahead_for_step(steps, active, idx_fill + 1)),
                    })
                self._step_digests.append({"own": step_own_sig, "lookahead": step_la_sig})
                self._pending_graph_push = None
                self.tainted = False
                await self._persist()
                if req_epoch != self._session_epoch or req_pid != self.problem_id:
                    return written
                written += len(step_turns)

            if written > 0 and req_epoch == self._session_epoch and req_pid == self.problem_id:
                try:
                    await asyncio.to_thread(self._record_snapshot)
                except OSError:
                    logger.warning("BCG V2 snapshot could not be written")
            return written

    def stage_pending_ingest(self, messages_ref: list[Message], expected_tail: Message | None) -> None:
        """Stage lag-1 background ingest during `BCGObserver.on_llm_response` WITHOUT racing sibling rollback observers (`P1-03`)."""
        if expected_tail is None:
            return
        self._staged_messages = messages_ref
        self._staged_tail_msg = expected_tail

    def cancel_staged_ingest(self) -> None:
        self._staged_messages = None
        self._staged_tail_msg = None

    def confirm_staged_ingest(self, messages_ref: list[Message] | None = None) -> None:
        """Deterministically launch background V2 ingest ONLY after all `on_llm_response` rollback observers accepted the turn (`P1-03`)."""
        staged_msgs = self._staged_messages
        expected_tail = self._staged_tail_msg
        self._staged_messages = None
        self._staged_tail_msg = None
        if staged_msgs is None or expected_tail is None:
            return
        ref = messages_ref if messages_ref is not None else staged_msgs
        if not ref or ref[-1] is not expected_tail:
            return
        self.launch_background_ingest(ref, expected_tail=expected_tail)

    def launch_background_ingest(
        self,
        messages_ref: list[Message],
        *,
        expected_tail: Message | None = None,
        suppress_organizer: bool = False,
    ) -> None:
        """Queue lag-1 extraction + edge linking (+ periodic TSG unless suppressed) asynchronously without blocking fast turns."""
        queued_epoch = self._session_epoch
        self._bg_pending_messages = messages_ref
        self._bg_pending_job = (messages_ref, queued_epoch, bool(suppress_organizer), expected_tail)
        if self._bg_ingest_task is not None and not self._bg_ingest_task.done():
            return

        async def _runner() -> None:
            # Yield once so `agent_loop.notify_observers` completes any final synchronous `if interv.pop_last_message: messages.pop()`
            # right after the commit barrier observer returns (`P1-03`, `R5-P1-04`)!
            await asyncio.sleep(0)
            while self._bg_pending_job is not None or self._bg_pending_messages is not None:
                if self._bg_pending_job is not None:
                    pending_ref, job_epoch, job_suppress, job_expected_tail = self._bg_pending_job
                else:
                    pending_ref, job_epoch, job_suppress, job_expected_tail = self._bg_pending_messages, self._session_epoch, False, None
                self._bg_pending_job = None
                self._bg_pending_messages = None
                if pending_ref is None or job_epoch != self._session_epoch:
                    continue
                if job_expected_tail is not None and not any(m is job_expected_tail for m in pending_ref):
                    continue
                snap_msgs = list(pending_ref)
                await asyncio.sleep(0)
                if job_epoch != self._session_epoch:
                    continue
                if job_expected_tail is not None and not any(m is job_expected_tail for m in pending_ref):
                    continue
                if snap_msgs and (not pending_ref or snap_msgs[-1] not in pending_ref):
                    snap_msgs = list(pending_ref)
                if not snap_msgs:
                    continue
                if self.calls < self.retry_at:
                    self._bg_pending_job = None
                    self._bg_pending_messages = None
                    return
                try:
                    await self._sync_graph_steps(
                        snap_msgs,
                        suppress_organizer=job_suppress,
                        expected_epoch=job_epoch,
                    )
                except Exception as exc:
                    logger.warning("Background BCG V2 lag-1 ingest warning: %s", exc)
                    continue

        self._bg_ingest_task = asyncio.create_task(_runner())

    async def _wait_background_ingest(self) -> None:
        task = self._bg_ingest_task
        if task is not None:
            self._bg_ingest_task = None
            if not task.done():
                try:
                    await task
                except Exception as exc:
                    logger.warning("Background BCG V2 task exception: %s", exc)

    async def prewarm_prefix_graph(self, messages: list[Message]) -> None:
        """Prewarm graph ingestion during `on_before_llm` WITHOUT prematurely committing `k` or waking Judge/Organizer before downstream observers/tools/tail finalize (`P0-R3-01`, `P1-01`, `P1-02`)."""
        from .window import _message_cost

        async with self.lock:
            self.cancel_staged_ingest()
            self._tag_untracked_loop_nudges(messages)
            has_tail = bool(messages and messages[-1].get("transient") and messages[-1].get("role") == "user")
            durable = messages[:-1] if has_tail else messages
            tail_tok = sum(_message_cost(m) for m in messages[-1:]) if has_tail else 0
            base_msgs, _cont_tail, _cont_idx = _safe_split_continuation_tail(durable)
            try:
                # Always validate trajectory identity BEFORE `total_steps < 2` early return so short resumed tasks reset stale checkpoints (`P0-04`)!
                self._validate_trajectory(base_msgs)
                plan = self._prefix_plan(base_msgs)
            except (GraphError, UnsupportedHistory):
                return
            total_steps = plan.total_steps
            if not plan.question.strip() or total_steps < 2 or self.calls < self.retry_at:
                return
            prewarm_extra = self._known_wire_tools_tokens + tail_tok + 512
            lim, eff_cal_offset = self._resolve_prefix_wire_budget(
                extra_overhead_tokens=prewarm_extra,
                effective_input_limit=self._known_effective_input_limit,
            )
            cur_wire_tok = self._estimate_prefix_wire_tokens(
                base_msgs,
                self._prefix_folded_upto_step,
                eff_cal_offset=eff_cal_offset,
                cont_tail=_cont_tail or None,
            )
            backlog_steps = max(0, (total_steps - 1) - self._ingested_steps)
            self._ensure_hydrated_committed_ts_org()
            at_or_above_95 = lim > 0 and cur_wire_tok * 100 >= lim * 95
            b_out_est = min(8_192, max(512, lim // 4)) if lim > 0 else 8_192
            approaching_fold = at_or_above_95 or (lim > 0 and total_steps >= 3 and (lim - cur_wire_tok) <= 2 * b_out_est)
            must_sync = approaching_fold or backlog_steps >= 4 or self.verify_remote or self.tainted
            if must_sync:
                await self._wait_background_ingest()
                if self._ingested_steps < total_steps - 1 or self.verify_remote or self.tainted:
                    # Unconditionally pass `suppress_organizer=True` during prewarm (`P1-01`, `R4-P1-04`); `prepare_window` will wake Judge via `[bcg_context_state_sync]` once exact final budget is known!
                    with contextlib.suppress(GraphError, UnsupportedHistory):
                        self._prewarmed_graph_turns_written += await self._sync_graph_steps(
                            durable,
                            up_to_completed_step=total_steps - 1,
                            force_organize=False,
                            suppress_organizer=True,
                            extra_overhead_tokens=prewarm_extra,
                            effective_input_limit=self._known_effective_input_limit,
                            wire_tail=messages[-1:] if has_tail else None,
                        )
            elif backlog_steps >= 1 and (self._bg_ingest_task is None or self._bg_ingest_task.done()):
                self.launch_background_ingest(durable, suppress_organizer=True)

    async def _prepare_prefix_graph_plan(
        self,
        messages: list[Message],
        plan: Projection,
        event: dict[str, Any],
        *,
        extra_overhead_tokens: int = 0,
        effective_input_limit: int | None = None,
        overhead_explicit: bool = False,
        wire_tools: list[dict[str, Any]] | None = None,
        wire_tail: list[Message] | None = None,
        wire_tools_explicit: bool = False,
        token_counter: Any = None,
        token_counter_explicit: bool = False,
    ) -> Projection:
        """Non-blocking during ample-headroom frozen turns; synchronize only when approaching fold or max backlog."""
        from .prefix_graph import compute_prefix_context_telemetry

        # Harvest already-finished background task immediately (0ms wait)
        if self._bg_ingest_task is not None and self._bg_ingest_task.done():
            await self._wait_background_ingest()

        _steps_chk, _active_chk, users_chk = self._validate_trajectory(messages)
        plan_epoch = self._session_epoch
        nonempty_u_digs_chk = [_user_digest(ut) for _ui, ut in users_chk if str(ut or "").strip()]
        nonempty_user_cnt = len(nonempty_u_digs_chk)
        has_pending_user_constraints = nonempty_user_cnt > max(1, self._ingested_user_count)
        plan = self._prefix_plan(messages)
        total_steps = plan.total_steps
        lim, eff_cal_offset = self._resolve_prefix_wire_budget(
            extra_overhead_tokens=extra_overhead_tokens,
            effective_input_limit=effective_input_limit,
            overhead_explicit=overhead_explicit,
        )

        def _est_for_k(cand_k: int) -> int:
            return self._estimate_prefix_wire_tokens(
                messages,
                cand_k,
                eff_cal_offset=eff_cal_offset,
                wire_tail=wire_tail,
                wire_tools=wire_tools,
                wire_tools_explicit=wire_tools_explicit,
                token_counter=token_counter,
                token_counter_explicit=token_counter_explicit,
            )

        def _sync_telemetry_with_exact_wire(tel: dict[str, Any], cand_k: int) -> dict[str, Any]:
            exact_wire_tok = _est_for_k(cand_k)
            tel["current_tokens"] = int(exact_wire_tok)
            tel["frozen_prefix_tokens"] = self._measure_frozen_prefix_tokens(
                token_counter, token_counter_explicit=token_counter_explicit,
            )
            if lim > 0:
                rem = max(0, lim - exact_wire_tok)
                tel["remaining_tokens"] = int(rem)
                med = int(tel.get("median_step_tokens") or 2400)
                rec = int(tel.get("recent_step_tokens") or 2400)
                pace = max(600, round(0.55 * med + 0.45 * min(rec, round(2.2 * med))))
                tel["headroom_steps"] = round(rem / pace, 1)
            return tel

        telemetry = _sync_telemetry_with_exact_wire(
            compute_prefix_context_telemetry(
                messages,
                folded_upto_step=self._prefix_folded_upto_step,
                frozen_prefix_msg=self._frozen_prefix_graph_msg,
                frozen_task_state_msg=self._frozen_prefix_task_state_msg,
                last_task_state_tokens=self._last_task_state_tokens,
                input_limit_tokens=lim,
                calibration_offset=eff_cal_offset,
            ),
            self._prefix_folded_upto_step,
        )

        headroom = telemetry.get("headroom_steps")
        backlog_steps = max(0, (total_steps - 1) - self._ingested_steps)
        inputs_ready = self._committed_inputs_ready(expected_user_count=max(1, nonempty_user_cnt))
        committed_org_fold = self._committed_org_fold
        telemetry["committed_inputs_ready"] = inputs_ready
        telemetry["committed_org_fold"] = committed_org_fold
        # Pause proactive organization at 95%. The safety valve still folds only above 95%.
        at_or_above_95 = lim > 0 and total_steps >= 2 and telemetry["current_tokens"] * 100 >= lim * 95
        safety_triggered = at_or_above_95 and telemetry["current_tokens"] > int(lim * 0.95)
        b_out_est = min(8_192, max(512, lim // 4)) if lim > 0 else 8_192
        approaching_fold = at_or_above_95 or (lim > 0 and total_steps >= 3 and (
            (lim - telemetry["current_tokens"]) <= 2 * b_out_est
            or (isinstance(headroom, (int, float)) and headroom <= 5.0)
        ))
        must_sync = approaching_fold or backlog_steps >= 4 or has_pending_user_constraints or self.verify_remote or self.tainted

        written = self._prewarmed_graph_turns_written
        self._prewarmed_graph_turns_written = 0
        if must_sync:
            await self._wait_background_ingest()
            nonempty_user_cnt = sum(1 for _ui, ut in users_chk if str(ut or "").strip())
            has_pending_user_constraints = nonempty_user_cnt > max(1, self._ingested_user_count)
            # With no raw step eligible, only the idempotent catch-up path
            # should send a refresh. Otherwise a normal pressure ping can
            # repeat the same failed stage two on every identical request.
            catchup_without_raw = self._has_catchup_debt() and self._prefix_folded_upto_step >= total_steps - 1
            should_suppress_org = at_or_above_95 or not approaching_fold or catchup_without_raw
            if (
                total_steps >= 2 and (self._ingested_steps < total_steps - 1 or self.verify_remote or self.tainted)
            ) or (has_pending_user_constraints and total_steps >= 1):
                written += await self._sync_graph_steps(
                    messages,
                    up_to_completed_step=max(0, total_steps - 1),
                    force_organize=False,
                    suppress_organizer=should_suppress_org,
                    extra_overhead_tokens=extra_overhead_tokens,
                    effective_input_limit=lim if lim > 0 else None,
                    overhead_explicit=overhead_explicit,
                    wire_tools=wire_tools,
                    wire_tail=wire_tail,
                    wire_tools_explicit=wire_tools_explicit,
                    token_counter=token_counter,
                    token_counter_explicit=token_counter_explicit,
                )
            # User-only pushes suppress organization. Send their updated constraints
            # once, unless the normal sync has already supplied the pending refresh.
            if (not should_suppress_org and total_steps >= 3 and self._ingested_steps >= total_steps - 1
                    and self.problem_id and self.acknowledged):
                cur_org = self._snapshot_organizer()
                needs_judge = self._snapshot_last_judged(cur_org) < self._ingested_steps or has_pending_user_constraints
                if needs_judge and not self._matches_catchup_version(cur_org, nonempty_user_cnt):
                    ping_pid = self.problem_id
                    async with self._bg_ingest_lock:
                        await self._push_context_locked(
                            telemetry, nonempty_u_digs_chk, epoch=plan_epoch, pid=ping_pid,
                        )
                        await self._persist()
                        if plan_epoch != self._session_epoch or ping_pid != self.problem_id:
                            raise GraphError("stale_v2_session_epoch")
                        with contextlib.suppress(OSError):
                            await asyncio.to_thread(self._record_snapshot)
            telemetry = _sync_telemetry_with_exact_wire(
                compute_prefix_context_telemetry(
                    messages,
                    folded_upto_step=self._prefix_folded_upto_step,
                    frozen_prefix_msg=self._frozen_prefix_graph_msg,
                    frozen_task_state_msg=self._frozen_prefix_task_state_msg,
                    last_task_state_tokens=self._last_task_state_tokens,
                    input_limit_tokens=lim,
                    calibration_offset=eff_cal_offset,
                ),
                self._prefix_folded_upto_step,
            )
            telemetry["committed_inputs_ready"] = inputs_ready
            telemetry["committed_org_fold"] = committed_org_fold
        else:
            if backlog_steps >= 1 and (self._bg_ingest_task is None or self._bg_ingest_task.done()):
                self.launch_background_ingest(messages)

        event["client_context_state"] = telemetry
        event["graph_turns_written"] = written
        event["bg_async_nonblocking"] = not must_sync

        ts_org = self._snapshot_organizer()
        ma = ts_org.get("memory_action") if isinstance(ts_org.get("memory_action"), dict) else {}
        ma_dec = str(ma.get("decision") or "").strip().lower()
        ma_prev_k = ma.get("prev_fold_upto_step")
        tsg_k = ma.get("fold_upto_step")
        prev_k = self._prefix_folded_upto_step
        max_safe_k = min(self._ingested_steps, max(0, total_steps - 1))

        new_k = prev_k
        tsg_advanced = False
        org_user_cnt = ts_org.get("user_turns_count", 1) if isinstance(ts_org, dict) else 1
        # Strictly verify `ma_dec` is an active fold decision, `ma_prev_k == prev_k`, AND `org_user_cnt == max(1, nonempty_user_cnt)`
        # so stale server `memory_action` proposals generated BEFORE a new user constraint NEVER fold (`P0-R3-02`, `R5-P0-09`)!
        if (
            not at_or_above_95
            and org_user_cnt == max(1, nonempty_user_cnt)
            and (not ma_dec or ma_dec in {"fold", "advance_fold", "compact"})
            and (ma_prev_k is None or (type(ma_prev_k) is int and ma_prev_k == prev_k))
            and type(tsg_k) is int
            and tsg_k > prev_k
        ):
            clamped = min(max_safe_k, tsg_k)
            if clamped > new_k:
                new_k = clamped
                tsg_advanced = True
                if isinstance(ts_org, dict) and 0 < int(ts_org.get("fold_upto_step") or 0) <= new_k:
                    self._committed_ts_org = {**copy.deepcopy(ts_org), "_committed_problem_id": self.problem_id}

        # 95% Physical Safety Valve: fold strictly from the EARLIEST unfolded step (`new_k + 1`)
        # ONE step at a time, recomputing full projected context tokens (including `extra_overhead_tokens`) after each step,
        # and stop immediately once below the 92% safe line (`P0-R02`, `P0-R06`).
        safety_advanced = False
        if lim > 0 and total_steps >= 2:
            cur_est = _est_for_k(new_k)
            safety_ceil = int(lim * 0.95)
            if cur_est > safety_ceil or safety_triggered:
                safety_triggered = True
                if self._ingested_steps < max(0, total_steps - 1):
                    event["graph_turns_written"] += await self._sync_graph_steps(
                        messages,
                        up_to_completed_step=max(0, total_steps - 1),
                        force_organize=False,
                        suppress_organizer=True,
                        extra_overhead_tokens=extra_overhead_tokens,
                        effective_input_limit=lim if lim > 0 else None,
                        overhead_explicit=overhead_explicit,
                        wire_tools=wire_tools,
                        wire_tail=wire_tail,
                        wire_tools_explicit=wire_tools_explicit,
                        token_counter=token_counter,
                        token_counter_explicit=token_counter_explicit,
                    )
                    max_safe_k = min(self._ingested_steps, max(0, total_steps - 1))
                safe_stop_budget = int(lim * 0.92)
                while new_k < max_safe_k and cur_est > safe_stop_budget:
                    new_k += 1
                    safety_advanced = True
                    cur_est = _est_for_k(new_k)

        event["safety_valve_triggered"] = safety_triggered

        if new_k > prev_k or (new_k > 0 and self._frozen_prefix_graph_msg is None):
            self._freeze_prefix(new_k)
            self._last_compaction_step = total_steps
            await self._persist()

        self._prefix_decision_meta = {
            "decision": "advance_fold" if new_k > prev_k else "hold",
            "prev_fold_upto_step": prev_k,
            "fold_upto_step": self._prefix_folded_upto_step,
            "tsg_advanced": tsg_advanced,
            "safety_valve_advanced": safety_advanced,
            "decision_source": (
                "inner_safety_valve"
                if safety_advanced
                else ("tsg_organizer" if tsg_advanced else "hold")
            ),
            "reason": str(ma.get("reason") or ""),
        }
        plan_pid = self.problem_id
        refreshed = await self._maybe_catchup_organize_folded_prefix(
            users_chk, eff_limit=lim, expected_epoch=plan_epoch, token_counter=token_counter,
            token_counter_explicit=token_counter_explicit,
        )
        if plan_epoch != self._session_epoch or plan_pid != self.problem_id:
            raise GraphError("stale_v2_session_epoch")
        if refreshed:
            event["catchup_organized"] = True
        return self._prefix_plan(messages)

    def _raw_prefix_fallback_projection(self, msgs: list[Message]) -> tuple[list[Message], dict[str, Any]]:
        """Safe passthrough projection when `_parse_history` raises `UnsupportedHistory` (`P1-02`, `R5-P0-04B`)."""
        try:
            proj = _with_system_memory(
                list(msgs),
                self.context_guide,
                replace_legacy_base=True,
                task_contract_placement=self.settings.task_contract_placement,
            )
        except UnsupportedHistory:
            fallback_sys = system_msg(self.context_guide)
            fallback_sys["transient"] = True
            proj = [fallback_sys, *list(msgs)]
        details: dict[str, Any] = {
            "context_mode": "bcg_compaction",
            "compaction_route": "prefix_graph",
            "compacted_step_nums": [],
            "evicted_steps": 0,
            "has_unfolded_raw_steps": False,
            "unsupported_history": True,
            "selected_node_ids": [],
            "selected_relation_ids": [],
            "graph_chars": 0,
            "compacted_messages": [],
            "retained_indices": list(range(len(msgs))),
        }
        return proj, details

    async def prepare(
        self,
        messages: list[Message],
        *,
        record: bool = True,
        extra_overhead_tokens: int = 0,
        effective_input_limit: int | None = None,
        overhead_explicit: bool = False,
        wire_tools: list[dict[str, Any]] | None = None,
        wire_tail: list[Message] | None = None,
        wire_tools_explicit: bool = False,
        token_counter: Any = None,
        token_counter_explicit: bool = False,
    ) -> list[Message]:
        projected, _ev, _cal, _ep, _pid = await self._prepare_with_session_ctx(
            messages,
            record=record,
            extra_overhead_tokens=extra_overhead_tokens,
            effective_input_limit=effective_input_limit,
            overhead_explicit=overhead_explicit,
            wire_tools=wire_tools,
            wire_tail=wire_tail,
            wire_tools_explicit=wire_tools_explicit,
            token_counter=token_counter,
            token_counter_explicit=token_counter_explicit,
        )
        return projected

    async def _prepare_with_session_ctx(
        self,
        messages: list[Message],
        *,
        record: bool = True,
        extra_overhead_tokens: int = 0,
        effective_input_limit: int | None = None,
        overhead_explicit: bool = False,
        wire_tools: list[dict[str, Any]] | None = None,
        wire_tail: list[Message] | None = None,
        wire_tools_explicit: bool = False,
        token_counter: Any = None,
        token_counter_explicit: bool = False,
        record_envelope_limits: WindowLimits | None = None,
        record_envelope_max_tokens: int | None = None,
    ) -> tuple[list[Message], dict[str, Any], int, int, str]:
        async with self.lock:
            if record_envelope_limits is not None or wire_tools_explicit:
                self.record_wire_budget_envelope(
                    tools=wire_tools,
                    limits=record_envelope_limits,
                    max_tokens=record_envelope_max_tokens,
                    tools_explicit=wire_tools_explicit,
                )
            self._tag_untracked_loop_nudges(messages)
            base_msgs, cont_tail, cont_indices = _safe_split_continuation_tail(messages)
            self._last_base_messages = list(base_msgs)
            # Validate trajectory identity & prefix call signatures BEFORE any cache or `cont_tail` reuse (`P0-04`)!
            with contextlib.suppress(UnsupportedHistory):
                self._validate_trajectory(base_msgs)
            prepare_epoch, prepare_pid = self._session_epoch, self.problem_id
            key = _digest(messages)
            res_lim_cache = (
                effective_input_limit
                if (effective_input_limit is not None and effective_input_limit > 0)
                else (self._known_effective_input_limit or (self.settings.input_limit_tokens or None))
            )
            res_extra_cache = (
                int(extra_overhead_tokens)
                if (overhead_explicit or extra_overhead_tokens > 0)
                else (int(self._known_wire_tools_tokens) if self._known_wire_tools_recorded else 0)
            )
            has_custom_counter = (
                callable(token_counter)
                if token_counter_explicit
                else (callable(token_counter) or callable(self._known_token_counter))
            )

            def stale_projection(details: dict[str, Any]) -> bool:
                return (
                    bool(details.get("fallback"))
                    or len(details.get("compacted_step_nums") or ()) != self._prefix_folded_upto_step
                    or details.get("problem_id", self.problem_id) != self.problem_id
                    or details.get("committed_org_fold", 0) != self._committed_org_fold
                )

            cache_degraded = (
                stale_projection(self._cached_event or {})
                or self.tainted
                or self.verify_remote
                or self.calls < self.retry_at
            )
            raw_cal_now = (
                max(0, self._token_calibration_offset)
                if self._last_prompt_tokens > 0
                else 0
            )
            if not cache_degraded and key == self._cached_key and self._cached_projection is not None:
                lim_ok = res_lim_cache is None or (
                    self._cached_eff_limit is not None and res_lim_cache >= self._cached_eff_limit
                )
                if (not has_custom_counter and res_extra_cache <= self._cached_extra_overhead and lim_ok
                        and not self._has_catchup_debt()):
                    return copy.deepcopy(self._cached_projection), copy.deepcopy(self._cached_event), raw_cal_now, self._session_epoch, self.problem_id
            prev_same_key_written = (
                int((self._cached_event or {}).get("graph_turns_written") or 0)
                if (key == self._cached_key and not cache_degraded)
                else 0
            )
            self.calls += 1
            self._event_seq += 1
            started = time.monotonic()
            event: dict[str, Any] = {
                "_bcg_event_seq": self._event_seq,
                "call": self.calls,
                "messages_before": len(messages),
                "messages_after": len(messages),
                "retained_indices": list(range(len(messages))),
                "evicted_steps": 0,
                "graph_turns_written": prev_same_key_written,
                "graph_chars": 0,
                "selected_node_ids": [],
                "selected_relation_ids": [],
                "retrieval_strategy": self.settings.retrieval,
                "render_style": self.render_style,
                "fallback": None,
            }
            if cont_tail:
                base_key = _digest(base_msgs)
                pre_cont_degraded = cache_degraded or stale_projection(self._pre_cont_event or {})
                if not pre_cont_degraded and base_key == self._pre_cont_key and self._pre_cont_projection is not None:
                    base_proj = self._pre_cont_projection
                    base_ev = self._pre_cont_event
                else:
                    # Cold-start continuation fallback: use V2 native lookahead-capped sync (`t-1`, `suppress_organizer=True`)
                    # on `prefix_graph` instead of generic XML `_ingest` (`P0-R07`)!
                    base_proj = list(base_msgs)
                    base_ev = {}
                    try:
                        b_plan = self._prefix_plan(base_msgs)
                        if self.calls < self.retry_at:
                            raise GraphError("graph_retry_cooldown")
                        if b_plan.total_steps >= 2 and (not self.snapshot or self._ingested_steps < b_plan.total_steps - 1):
                            await self._wait_background_ingest()
                            event["graph_turns_written"] += await self._sync_graph_steps(
                                base_msgs,
                                up_to_completed_step=max(0, b_plan.total_steps - 1),
                                force_organize=False,
                                suppress_organizer=True,
                                extra_overhead_tokens=extra_overhead_tokens,
                                effective_input_limit=res_lim_cache,
                                overhead_explicit=overhead_explicit,
                                wire_tools=wire_tools,
                                wire_tail=wire_tail,
                                wire_tools_explicit=wire_tools_explicit,
                                token_counter=token_counter,
                                token_counter_explicit=token_counter_explicit,
                                cont_tail_override=cont_tail or None,
                            )
                        if self._prefix_folded_upto_step > 0 and self._frozen_prefix_graph_msg is None and self.snapshot:
                            from .prefix_graph import (
                                render_merged_prefix_belief_graph,
                                render_prefix_task_state,
                            )

                            rg = render_merged_prefix_belief_graph(
                                self.snapshot,
                                fold_upto_step=self._prefix_folded_upto_step,
                                committed_ts_org=self._committed_ts_org,
                            )
                            rts = render_prefix_task_state(
                                self.snapshot,
                                fold_upto_step=self._prefix_folded_upto_step,
                                committed_ts_org=self._committed_ts_org,
                            )
                            self._frozen_prefix_graph_msg = {"role": "developer", "content": rg}
                            self._frozen_prefix_task_state_msg = {"role": "developer", "content": rts} if rts else None
                            self._update_frozen_recovery_snapshot(self._prefix_folded_upto_step)
                        base_proj, b_details = self._project_prefix(base_msgs, b_plan)
                        base_ev = {**b_details, "system_memory": self.context_guide}
                    except (GraphError, UnsupportedHistory) as exc:
                        event["fallback"] = str(exc)
                        if isinstance(exc, GraphError) and str(exc) != "graph_retry_cooldown":
                            self.retry_at = self.calls + 3
                        try:
                            fb_plan_c = self._prefix_plan(base_msgs)
                            base_proj, b_details = self._project_prefix(base_msgs, fb_plan_c)
                        except UnsupportedHistory:
                            base_proj, b_details = self._raw_prefix_fallback_projection(base_msgs)
                        base_ev = {**b_details, "system_memory": self.context_guide}
                    self._pre_cont_key = base_key
                    self._pre_cont_projection = copy.deepcopy(base_proj)
                    self._pre_cont_event = {**copy.deepcopy(base_ev), "fallback": event.get("fallback")}

                result = [*copy.deepcopy(base_proj), *_rewrite_report_continuation_tail(cont_tail)]
                for carry_k in (
                    "context_mode",
                    "compaction_route",
                    "compacted_step_nums",
                    "evicted_steps",
                    "committed_org_fold",
                    "has_unfolded_raw_steps",
                    "unsupported_history",
                    "selected_node_ids",
                    "selected_relation_ids",
                    "graph_chars",
                    "compacted_messages",
                    "task_state_message",
                    "task_state",
                    "memory_decision",
                    "system_memory",
                ):
                    if carry_k in base_ev:
                        event[carry_k] = copy.deepcopy(base_ev[carry_k])
                event.update(
                    problem_id=self.problem_id,
                    graph_n_turns_ingested=self.snapshot.get("n_turns_ingested"),
                    graph_chars_budget=self.settings.graph_budget,
                    continuation_frozen=True,
                    continuation_messages=len(cont_tail),
                    retained_indices=[*base_ev.get("retained_indices", list(range(len(base_msgs)))), *cont_indices],
                    messages_after=len(result),
                )
                self._cached_key, self._cached_projection = key, copy.deepcopy(result)
                self._cached_eff_limit = res_lim_cache
                self._cached_extra_overhead = res_extra_cache
                event["graph_usage_cumulative"] = self.snapshot.get("token_usage", {})
                event["duration_ms"] = round((time.monotonic() - started) * 1_000)
                self.last_event = self._cached_event = event
                if record:
                    await self._audit_request(event)
                cal_c = max(0, self._token_calibration_offset) if self._last_prompt_tokens > 0 else 0
                return result, copy.deepcopy(event), cal_c, self._session_epoch, self.problem_id

            result = messages
            try:
                plan = self._prefix_plan(messages)
                if not plan.question.strip():
                    raise UnsupportedHistory("no_user_task")
                if self.calls < self.retry_at:
                    raise GraphError("graph_retry_cooldown")
                plan = await self._prepare_prefix_graph_plan(
                    messages,
                    plan,
                    event,
                    extra_overhead_tokens=extra_overhead_tokens,
                    effective_input_limit=effective_input_limit,
                    overhead_explicit=overhead_explicit,
                    wire_tools=wire_tools,
                    wire_tail=wire_tail,
                    wire_tools_explicit=wire_tools_explicit,
                    token_counter=token_counter,
                    token_counter_explicit=token_counter_explicit,
                )
                event["problem_id"] = self.problem_id
                event["graph_n_turns_ingested"] = self.snapshot.get("n_turns_ingested")
                event["graph_chars_budget"] = self.settings.graph_budget
                result, details = self._project_prefix(messages, plan)
                event.update(details, system_memory=self.context_guide, messages_after=len(result))
            except (GraphError, UnsupportedHistory) as exc:
                event["fallback"] = str(exc)
                if prepare_epoch != self._session_epoch:
                    # Never put the stale caller's projection or cooldown in the replacement session.
                    fallback, details = self._raw_prefix_fallback_projection(messages)
                    event.update(details, problem_id=prepare_pid, messages_after=len(fallback))
                    return fallback, event, raw_cal_now, prepare_epoch, prepare_pid
                if isinstance(exc, GraphError) and str(exc) != "graph_retry_cooldown":
                    self.retry_at = self.calls + 3
                    logger.warning(
                        "BCG unavailable (%s); keeping last confirmed prefix or original context, retrying after two calls",
                        exc,
                    )
                # Always populate valid `prefix_graph` projection details (`compaction_route`, `compacted_messages`,
                # `has_unfolded_raw_steps`) even at `k == 0` when Graph server fails on first turn (`P0-R01`, `P0-03`)!
                if (
                    self._prefix_folded_upto_step == 0 or self._frozen_prefix_graph_msg is not None
                ):
                    try:
                        fb_plan = self._prefix_plan(messages)
                        result, fb_details = self._project_prefix(messages, fb_plan)
                    except UnsupportedHistory:
                        result, fb_details = self._raw_prefix_fallback_projection(messages)
                    event.update(fb_details, system_memory=self.context_guide, messages_after=len(result))
            self._cached_key, self._cached_projection = key, copy.deepcopy(result)
            self._cached_eff_limit = res_lim_cache
            self._cached_extra_overhead = res_extra_cache
            self._pre_cont_key = key
            self._pre_cont_projection = copy.deepcopy(result)
            self._pre_cont_event = copy.deepcopy(event)
            from .prefix_graph import _estimate_msgs_tokens

            self._last_estimated_tokens = _estimate_msgs_tokens(result) + res_extra_cache
            ts_msg = event.get("task_state_message")
            self._last_task_state_tokens = _estimate_msgs_tokens([ts_msg]) if isinstance(ts_msg, dict) else 0
            event["graph_usage_cumulative"] = self.snapshot.get("token_usage", {})
            event["duration_ms"] = round((time.monotonic() - started) * 1_000)
            self.last_event = self._cached_event = event
            if record:
                await self._audit_request(event)
            cal_f = max(0, self._token_calibration_offset) if self._last_prompt_tokens > 0 else 0
            return result, copy.deepcopy(event), cal_f, self._session_epoch, self.problem_id

    def record_message_finish_reason(self, msg_idx: int, msg: Message, finish_reason: str) -> None:
        fr = str(finish_reason or "").strip().lower()
        if not fr or msg_idx < 0 or not isinstance(msg, dict) or msg.get("role") != "assistant":
            return
        txt = extract_final_content([msg]).strip()
        self._recorded_finish_reasons[msg_idx] = (_digest(txt), fr)

    def recovery_tool(self) -> Tool:
        @tool
        async def bcg_recover(belief_id: int, offset: int = 0, limit: int = 4_000) -> str:
            """Read the recorded source of a compacted belief from this session's graph.

            Verify or quote [B123] with belief_id=123, including cached findings.
            Offset 0 centers verbatim excerpts. Use the returned offsets for pagination.
            For (S1 L9@420), inspect /sources/S1.txt near line 9, column 420 with
            read_source(source_id="S1", start_line=9, start_column=420), find_in_source,
            or run_python_code. Avoid re-reading an inspected source from line 1.
            Never infer an arbitrary filesystem path from a belief.
            """
            return self.recover(belief_id, offset, limit)

        return bcg_recover

    def recover(self, belief_id: int, offset: int = 0, limit: int = 4_000) -> str:
        from .prefix_graph import recover_merged_belief

        # Guarantee `bcg_recover(id)` ALWAYS matches the `[Bn]` printed in the frozen `<belief_graph>` (`R6-P0-09`):
        # whenever a frozen prefix is active and `self.snapshot` comes from a replayed/drifted session, recover strictly from `_frozen_recovery_snapshot`!
        if self._prefix_folded_upto_step > 0 and self._frozen_recovery_snapshot.get("engine") == "belief_v2":
            use_frozen_only = (
                bool(self._frozen_recovery_snapshot.get("problem_id"))
                and bool(self.problem_id)
                and self._frozen_recovery_snapshot.get("problem_id") != self.problem_id
            ) or not self._frozen_node_mapping_matches(self.snapshot)
            if use_frozen_only:
                recovered_frozen = recover_merged_belief(
                    self._frozen_recovery_snapshot,
                    self.raw_results,
                    belief_id,
                    offset=offset,
                    limit=limit,
                    acknowledged=self.acknowledged,
                )
                return recovered_frozen if recovered_frozen is not None else "No recorded source for this belief in the current graph."

        if self.snapshot.get("engine") == "belief_v2":
            recovered_v2 = recover_merged_belief(
                self.snapshot,
                self.raw_results,
                belief_id,
                offset=offset,
                limit=limit,
                acknowledged=self.acknowledged,
            )
            if recovered_v2 is not None:
                return recovered_v2
            if self._prefix_folded_upto_step > 0 and self._frozen_recovery_snapshot.get("engine") == "belief_v2":
                recovered_fb = recover_merged_belief(
                    self._frozen_recovery_snapshot,
                    self.raw_results,
                    belief_id,
                    offset=offset,
                    limit=limit,
                    acknowledged=self.acknowledged,
                )
                if recovered_fb is not None:
                    return recovered_fb
        return "No recorded source for this belief in the current graph."

    async def flush_final(self, messages: list[Message]) -> None:
        """Persist the final prefix after pending ingestion has settled."""
        await self._wait_background_ingest()
        await self._persist()

    async def close(self) -> None:
        await self._wait_background_ingest()
        await self._persist()
        try:
            await self.backend.close()
        except Exception:
            logger.warning("BCG connection could not be closed cleanly")


def stitch_orphaned_truncation_chunks(
    messages: list[Message],
    current_final: str,
    *,
    human_user_indices: set[int] | None = None,
    recorded_finish_reasons: dict[int, tuple[str, str]] | None = None,
) -> str:
    """Recover leading report chunks orphaned when a mid-continuation tool check cleared agent_core's buffer.

    Supports BOTH explicit `finish_reason` fields AND real AgentCore normalizer transcripts (`P0-08`),
    where `finish_reason` is tracked via `recorded_finish_reasons` or proven by an immediately following
    runtime truncation-continuation nudge!
    """
    tail_txt = str(current_final or "")
    if not tail_txt.strip() or len(messages) < 3:
        return tail_txt

    trunc_reasons = ("length", "max_tokens", "max_output_tokens")

    def _attempted_call(msg: Message) -> bool:
        try:
            return _has_any_tool_call_attempt(msg)
        except UnsupportedHistory:
            return True

    def _is_truncated_asst_at(idx: int, msg: Message) -> bool:
        fr = msg.get("finish_reason")
        if not fr and isinstance(msg.get("response_metadata"), dict):
            fr = msg["response_metadata"].get("finish_reason")
        fr_norm = str(fr or "").strip().lower()
        if fr_norm in trunc_reasons:
            return True
        if isinstance(recorded_finish_reasons, dict) and idx in recorded_finish_reasons:
            rec_dig, rec_fr = recorded_finish_reasons[idx]
            cur_txt = extract_final_content([msg]).strip()
            if rec_fr in trunc_reasons and (not rec_dig or rec_dig == _digest(cur_txt)):
                return True
        # Real AgentCore continuation protocol: a length-truncated tool-free assistant turn is immediately followed
        # by a runtime truncation continuation nudge (`is_truncation_continuation_nudge`)!
        return (
            idx + 1 < len(messages) and isinstance(messages[idx + 1], dict)
            and is_truncation_continuation_nudge(messages[idx + 1])
        )

    def _is_human_user(idx: int, msg: Message) -> bool:
        if msg.get("role") != "user":
            return False
        if msg.get("bcg_origin") in ("human", "user"):
            return True
        if msg.get("transient") or msg.get("bcg_origin") == "runtime_nudge":
            return False
        if is_truncation_continuation_nudge(msg) or is_bcg_finalization_audit_nudge(msg):
            return False
        if human_user_indices is not None:
            return idx in human_user_indices
        return True

    # Locate the terminal tool-free assistant message corresponding to tail_txt.
    last_asst_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        m = messages[idx]
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            if _attempted_call(m):
                return tail_txt
            last_asst_idx = idx
            break
        if _is_human_user(idx, m) or is_bcg_finalization_audit_nudge(m):
            return tail_txt
    if last_asst_idx <= 0:
        return tail_txt

    # Find the latest boundary (human user message or finalization audit replacement nudge) before last_asst_idx.
    floor_idx = 0
    for idx in range(last_asst_idx - 1, -1, -1):
        m = messages[idx]
        if not isinstance(m, dict):
            continue
        if _is_human_user(idx, m) or is_bcg_finalization_audit_nudge(m):
            floor_idx = idx + 1
            break

    # Scan forward from floor_idx..last_asst_idx-1 for a length-truncated report prefix separated by intervening tool turns (`P0-R15`, `P0-08`).
    start_trunc_idx = -1
    for idx in range(floor_idx, last_asst_idx):
        m = messages[idx]
        if not isinstance(m, dict) or m.get("role") != "assistant" or _attempted_call(m):
            continue
        if _is_truncated_asst_at(idx, m):
            txt = extract_final_content([m])
            if txt.strip():
                start_trunc_idx = idx
                break
    if start_trunc_idx < 0:
        return tail_txt

    segments: list[tuple[str, bool]] = []  # (chunk_text, preceded_by_tool_since_prev_chunk)
    saw_tool_since_prev_chunk = False
    total_intervening_tool_turns = 0

    for idx in range(start_trunc_idx, last_asst_idx):
        m = messages[idx]
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            if _attempted_call(m):
                total_intervening_tool_turns += 1
                saw_tool_since_prev_chunk = True
                continue
            chunk = extract_final_content([m])
            raw_m_txt = _permissive_text_content(m.get("content"))
            if chunk and raw_m_txt.endswith("\n") and not chunk.endswith("\n"):
                chunk = chunk + "\n"
            if _is_truncated_asst_at(idx, m) and chunk.strip():
                segments.append((chunk, saw_tool_since_prev_chunk))
                saw_tool_since_prev_chunk = False
            elif chunk.strip():
                # An intermediate completed plain-text draft superseded earlier partial chunks.
                segments.clear()
                saw_tool_since_prev_chunk = False
                total_intervening_tool_turns = 0
        elif role == "user":
            if _is_human_user(idx, m) or is_bcg_finalization_audit_nudge(m):
                return tail_txt

    if not segments or total_intervening_tool_turns < 1:
        return tail_txt
    # If NO tool call occurred after the first kept chunk, agent_core's native buffer already stitched it.
    has_tool_after_chunk = saw_tool_since_prev_chunk or any(flag for _, flag in segments[1:])
    if not has_tool_after_chunk:
        return tail_txt

    def _assemble_segments(seg_list: list[tuple[str, bool]]) -> str:
        out_parts = [seg_list[0][0]]
        for chunk_txt, after_tool in seg_list[1:]:
            prev_txt = out_parts[-1]
            sep = ""
            if (
                after_tool
                and prev_txt
                and chunk_txt
                and not prev_txt[-1].isspace()
                and not chunk_txt[0].isspace()
                and prev_txt[-1] not in "-/_"
                and prev_txt[-1].isascii()
                and chunk_txt[0].isascii()
                and (prev_txt[-1].isalnum() or prev_txt[-1] in "*)].,;:")
                and chunk_txt[0].isalnum()
            ):
                sep = " "
            out_parts.append(sep + chunk_txt)
        return "".join(out_parts)

    def _tail_starts_with_segment_chain(chain_txts: list[str], target_tail: str) -> bool:
        rem = target_tail.lstrip()
        for ct in chain_txts:
            ct_s = ct.strip()
            if not ct_s:
                continue
            if rem.startswith(ct_s):
                after_ct = rem[len(ct_s) :]
                if ct.endswith(("\n", "\r")) and after_ct and not after_ct[0].isspace():
                    return False
                rem = after_ct.lstrip()
            else:
                return False
        return True

    # Intrinsic idempotency (`R6-P0-04`): if `tail_txt` ALREADY equals the full assembled result (e.g. `BCGObserver.on_llm_response`
    # stitched it into `_truncation_final_content` and `BCGObserver.on_loop_end` runs on `result.final_content`), return `tail_txt`!
    terminal_msg_txt = extract_final_content([messages[last_asst_idx]])
    if _tail_starts_with_segment_chain([s_txt for s_txt, _ in segments], tail_txt):
        return tail_txt
    if terminal_msg_txt and tail_txt == _assemble_segments([*segments, (terminal_msg_txt, saw_tool_since_prev_chunk)]):
        return tail_txt

    # Strip any trailing suffix `segments[k:]` that AgentCore ALREADY stitched onto the front of `tail_txt`
    # (ONLY possible when NO tool call occurred after `segments[k]` — `R4-P0-06`, `R5-P1-07`)!
    tail_after_tool = saw_tool_since_prev_chunk
    if not saw_tool_since_prev_chunk:
        for k_ov in range(len(segments)):
            if any(flag for _, flag in segments[k_ov + 1 :]):
                continue
            if _tail_starts_with_segment_chain([s_txt for s_txt, _ in segments[k_ov:]], tail_txt):
                tail_after_tool = any(flag for _, flag in segments[k_ov:])
                segments = segments[:k_ov]
                break
    if not segments:
        return tail_txt

    # Reject genuine full-report restarts where BOTH prefix and tail open with top-level `# ` H1 titles sharing the same core title stem,
    # while preserving sequential multi-part H1 sections such as `# Part 1` -> `# Part 2` (`R6-P0-04`)!
    first_lines = [ln.strip() for ln in segments[0][0].lstrip().splitlines() if ln.strip()]
    tail_lines = [ln.strip() for ln in tail_txt.lstrip().splitlines() if ln.strip()]
    if (
        first_lines
        and tail_lines
        and re.match(r"^#\s+\S", first_lines[0])
        and re.match(r"^#\s+\S", tail_lines[0])
    ):
        h1_a = re.sub(r"\s+", " ", re.sub(r"^#\s+", "", first_lines[0])).strip().lower()
        h1_b = re.sub(r"\s+", " ", re.sub(r"^#\s+", "", tail_lines[0])).strip().lower()
        shorter, longer = sorted((h1_a, h1_b), key=len)
        if len(shorter) >= 4 and longer.startswith(shorter) and not longer[len(shorter):len(shorter) + 1].isalnum():
            return tail_txt

    return _assemble_segments([*segments, (tail_txt, tail_after_tool)])


class BCGObserver(BaseObserver):
    """Capture pre-truncation results, isolate loop nudges, and run one-shot epistemic finalization audit."""

    critical = True

    def __init__(self, memory: BCGMemory) -> None:
        self.memory = memory
        self._initialized = False

    def _sync_origins(self, messages: list[Message], metadata: dict[str, Any]) -> None:
        if not self._initialized:
            self._initialized = True
            self.memory._human_user_indices = {
                idx for idx, m in enumerate(messages)
                if valid_message_metadata(m) and m.get("role") == "user"
                and not m.get("transient") and m.get("bcg_origin") not in ("agent_report", "runtime_nudge")
            }
            return
        assert self.memory._human_user_indices is not None
        steers = metadata.get("_bcg_human_steers")
        steer_queue = steers if isinstance(steers, list) else None
        explicit_prov = bool(steer_queue) and has_explicit_user_provenance(messages)
        for idx, msg in enumerate(messages):
            if (
                not valid_message_metadata(msg)
                or msg.get("role") != "user"
                or msg.get("transient")
                or idx in self.memory._human_user_indices
            ):
                continue
            if msg.get("bcg_origin") in ("user", "human"):
                self.memory._human_user_indices.add(idx)
                continue
            if msg.get("bcg_origin") is not None:
                continue
            content = msg.get("content")
            if steer_queue and content in steer_queue:
                steer_queue.remove(content)
                self.memory._human_user_indices.add(idx)
                # Only explicit-provenance histories require a tag for the parser to retain this steer.
                if explicit_prov:
                    msg["bcg_origin"] = "human"
            else:
                msg["bcg_origin"] = "runtime_nudge"

    async def on_before_llm(self, ctx: TurnContext) -> None:
        # Build before the model's first-token watchdog begins. The boundary
        # wrapper reuses the cached projection and remains the final authority
        # if another observer modifies the input after this hook.
        self._sync_origins(ctx.messages, getattr(ctx, "metadata", None) or {})
        if self.memory.uses_compaction_window and self.memory._has_bcg_client:
            await self.memory.prewarm_prefix_graph(ctx.messages)
        elif self.memory.uses_compaction_window:
            await self.memory.prepare(ctx.messages, record=False)
        else:
            await self.memory.prepare(ctx.messages)

    async def on_tool_call(self, ctx: TurnContext, tool_call: dict[str, Any]) -> Any:
        del tool_call
        # Reaching `on_tool_call` proves ALL `on_llm_response` rollback observers accepted `ctx.messages[-1]`,
        # AND fires BEFORE tool execution begins so background V2 lag-1 ingestion runs in parallel (`P1-03`)!
        self.memory.confirm_staged_ingest(ctx.messages)
        return None

    async def on_tool_result(self, ctx: TurnContext, result: ToolResult) -> None:
        if isinstance(result.tool_call_id, str) and result.tool_call_id:
            raw_txt = str(result.result or "")
            self.memory.raw_results[result.tool_call_id] = raw_txt
            self.memory.raw_tool_errors[result.tool_call_id] = bool(getattr(result, "is_error", False))
            self.memory._observer_raw_cids.add(result.tool_call_id)
            with contextlib.suppress(Exception):
                from .._runtime import ReactToolResultPostProcessor

                pp_txt = ReactToolResultPostProcessor().process(result)
                self.memory._observer_postproc_digests[result.tool_call_id] = _digest(pp_txt)
        # Tool execution starting proves `agent_loop` accepted the assistant turn (`P1-03`)!
        self.memory.confirm_staged_ingest(ctx.messages)

    async def on_llm_response(self, ctx: TurnContext) -> Intervention | None:
        meta = getattr(ctx, "metadata", None)
        meta_dict = meta if isinstance(meta, dict) else {}
        self._sync_origins(ctx.messages, meta_dict)
        if ctx.messages and isinstance(ctx.messages[-1], dict) and ctx.messages[-1].get("role") == "assistant":
            self.memory.record_message_finish_reason(
                len(ctx.messages) - 1,
                ctx.messages[-1],
                str(getattr(ctx, "finish_reason", "") or ""),
            )
        usage = getattr(ctx, "usage", None)
        if isinstance(usage, dict):
            pt = usage.get("prompt_tokens")
            if type(pt) is int and pt > 0:
                self.memory.record_prompt_tokens(pt)
        if isinstance(meta, dict):
            meta["bcg"] = copy.deepcopy(self.memory.last_event)

        # Stage lag-1 background belief extraction + edge linking (`P1-03`): fires ONLY after all `on_llm_response`
        # rollback observers accept `ctx.messages[-1]` (via `BCGCommitBarrierObserver` or `on_tool_result`)!
        if ctx.tool_calls and ctx.messages:
            self.memory.stage_pending_ingest(ctx.messages, ctx.messages[-1])

        # Post-hoc orphan-chunk rescue before _finalize_loop / trajectory serialization
        if (
            not ctx.tool_calls
            and not ctx.blocked_tool_calls
            and ctx.finish_reason not in ("length", "max_tokens", "max_output_tokens", "refusal", "content_filter", "safety")
            and isinstance(meta, dict)
            and not meta.get("_truncation_final_content")
        ):
            cur_draft = extract_final_content([{"role": "assistant", "content": ctx.ai_text}])
            stitched = stitch_orphaned_truncation_chunks(
                ctx.messages,
                cur_draft,
                human_user_indices=self.memory._human_user_indices,
                recorded_finish_reasons=self.memory._recorded_finish_reasons,
            )
            if stitched != cur_draft:
                meta["_truncation_final_content"] = stitched
                meta["_bcg_stitched_state"] = {
                    "msg_count": len(ctx.messages),
                    "stitched_digest": _digest(stitched),
                }
        return None

    async def on_turn_end(self, ctx: TurnContext) -> None:
        self._sync_origins(ctx.messages, getattr(ctx, "metadata", None) or {})
        self.memory.confirm_staged_ingest(ctx.messages)

    async def on_loop_end(self, result: AgentLoopResult) -> None:
        meta = getattr(result, "metadata", None)
        meta_dict = meta if isinstance(meta, dict) else {}
        self._sync_origins(result.messages, meta_dict)
        prev_stitch = meta_dict.get("_bcg_stitched_state")
        already_stitched_exact = (
            isinstance(prev_stitch, dict)
            and prev_stitch.get("msg_count") == len(result.messages)
            and isinstance(result.final_content, str)
            and prev_stitch.get("stitched_digest") == _digest(result.final_content)
        )
        if (
            not meta_dict.get("final_answer")
            and not already_stitched_exact
            and isinstance(result.final_content, str)
            and result.final_content.strip()
        ):
            stitched = stitch_orphaned_truncation_chunks(
                result.messages,
                result.final_content,
                human_user_indices=self.memory._human_user_indices,
                recorded_finish_reasons=self.memory._recorded_finish_reasons,
            )
            if stitched != result.final_content:
                result.final_content = stitched
                if isinstance(meta, dict):
                    meta["_bcg_stitched_state"] = {
                        "msg_count": len(result.messages),
                        "stitched_digest": _digest(stitched),
                    }
        if isinstance(meta, dict):
            meta["bcg"] = copy.deepcopy(self.memory.last_event)


class BCGCommitBarrierObserver(BaseObserver):
    """Tail `on_llm_response` barrier placed AFTER all rollback observers (`DuplicateQueryRollbackObserver`, etc.)
    so background V2 lag-1 ingestion fires at 0ms into tool execution and NEVER ingests a rolled-back turn (`P1-03`).
    """

    critical = True

    def __init__(self, memory: BCGMemory) -> None:
        self.memory = memory
        self.memory._has_commit_barrier = True

    async def on_llm_response(self, ctx: TurnContext) -> Intervention | None:
        self.memory.confirm_staged_ingest(ctx.messages)
        return None
