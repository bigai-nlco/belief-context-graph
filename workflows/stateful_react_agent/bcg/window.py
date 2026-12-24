"""Fit acknowledged compaction steps at the wire boundary, never the durable transcript."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from agent_core.runtime.retriable import get_status_code, is_context_length_error
from agent_core.tokens import estimate_message_tokens, estimate_text_tokens

from frontier_agent.core.messages import Message

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

Projection = tuple[list[Message], dict[str, Any]]
TokenCounter = Callable[[list[Message], list[dict[str, Any]] | None], int | None]
logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _tokenizer(path: Path) -> PreTrainedTokenizerBase | None:
    # Load only the tokenizer, never model weights, custom code or network files.
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    except (ImportError, OSError, ValueError):
        return None


def _local_count(
    messages: list[Message], tools: list[dict[str, Any]] | None, *, path: Path, template_kwargs: dict,
) -> int | None:
    # A tokenizer alone cannot price image/audio patches. Keep the multimodal
    # estimator and server-overflow fallback for those requests.
    if any(isinstance(m.get("content"), list) and any(
        isinstance(b, dict) and b.get("type") not in ("text", "input_text", "output_text")
        for b in m["content"]) for m in messages):
        return None
    try:
        tok = _tokenizer(path)
        if tok is None:
            return None
        ids = tok.apply_chat_template(messages, tools=tools or None, tokenize=True, return_dict=False,
                                      add_generation_prompt=True, **template_kwargs)
        return len(ids)
    except Exception as exc:
        # Optional preflight only: a missing tokenizer backend or a template
        # rejecting this input must not itself fail a previously valid task.
        logger.debug("Local compaction counter unavailable (%s); estimating the input", type(exc).__name__)
        return None


@lru_cache(maxsize=1)
def _local_o200k_encoding() -> Any:
    """Load `o200k_base` strictly from local tiktoken cache (never blocking or requiring network)."""
    try:
        import tiktoken

        # get_encoding downloads on a cache miss (and replaces corrupt files).
        # Check the published o200k_base artifact before invoking that loader.
        cache = os.getenv("TIKTOKEN_CACHE_DIR", os.getenv("DATA_GYM_CACHE_DIR"))
        if cache is None:
            cache = os.path.join(tempfile.gettempdir(), "data-gym-cache")
        if not cache:
            return None
        url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
        artifact = Path(cache) / hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d":
            return None
        return tiktoken.get_encoding("o200k_base")
    except Exception:
        return None


def _reasoning_summary_text(block: dict[str, Any]) -> str:
    summary = block.get("summary")
    if not isinstance(summary, list):
        return str(summary or "")
    return " ".join(str(s.get("text") or "") if isinstance(s, dict) else str(s) for s in summary)


def _o200k_bpe_count(
    messages: list[Message],
    tools: list[dict[str, Any]] | None,
) -> int | None:
    """Accurate 200K BPE token estimator for modern OpenAI Responses/Chat models (`gpt-4o`/`gpt-5*`/`gpt-6*`/`o1*`/`o3*`/`o4*`),
    preventing `cl100k_base`'s +25-33% CJK overcount while preserving multimodal image fallback and positive `calibration_offset`!
    """
    from agent_core.messages import text_of
    from agent_core.tool_content import message_image_tokens

    enc = _local_o200k_encoding()
    if enc is None:
        return None
    for m_chk in messages:
        if not isinstance(m_chk, dict):
            continue
        if message_image_tokens(m_chk) > 0:
            return None
        cnt_chk = m_chk.get("content")
        if isinstance(cnt_chk, list) and any(
            isinstance(b, dict) and b.get("type") in ("image", "image_url", "input_image", "audio", "input_audio")
            for b in cnt_chk
        ):
            return None
    try:
        tok = 3
        if tools:
            tok += len(enc.encode(json.dumps(tools, ensure_ascii=False), disallowed_special=()))
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            tok += 4
            vis = text_of(msg.get("content") or "")
            if vis:
                tok += len(enc.encode(vis, disallowed_special=()))
            if msg.get("role") == "tool" and msg.get("tool_call_id"):
                tok += len(enc.encode(str(msg["tool_call_id"]), disallowed_special=()))
            tc = msg.get("tool_calls")
            if tc:
                tok += len(enc.encode(json.dumps(tc, ensure_ascii=False), disallowed_special=()))
            rc = msg.get("reasoning_content")
            if isinstance(rc, str) and rc:
                tok += len(enc.encode(rc, disallowed_special=()))
            if msg.get("role") == "assistant":
                blocks = msg.get("content") if isinstance(msg.get("content"), list) else msg.get("thinking_blocks")
                if isinstance(blocks, list):
                    has_top_tc = bool(tc)
                    for blk in blocks:
                        if not isinstance(blk, dict):
                            continue
                        bt = blk.get("type")
                        if bt == "reasoning":
                            ec = str(blk.get("encrypted_content") or "")
                            s_txt = _reasoning_summary_text(blk)
                            rid_txt = str(blk.get("id") or "")
                            s_tok = len(enc.encode(s_txt, disallowed_special=())) if s_txt else 0
                            id_tok = (len(enc.encode(rid_txt, disallowed_special=())) + 4) if rid_txt else 0
                            tok += max(len(ec) // 6, s_tok) + id_tok
                        elif bt in ("function_call", "tool_use") and not has_top_tc:
                            fc_s = (
                                str(blk.get("name") or "")
                                + str(blk.get("arguments") or blk.get("input") or "")
                                + str(blk.get("call_id") or blk.get("id") or "")
                            )
                            tok += len(enc.encode(fc_s, disallowed_special=())) + 8
        return tok
    except Exception:
        return None


_o200k_bpe_count._bcg_is_calibrated_bpe = True  # type: ignore[attr-defined]


def local_chat_counter(llm: dict[str, Any]) -> TokenCounter | None:
    """Match known local vLLM deployments (`Qwen3.5-9B`) or local `o200k_base` BPE for modern OpenAI Responses/Chat models."""
    route = urlsplit(str(llm.get("base_url") or ""))
    model_leaf = str(llm.get("model") or "").rsplit("/", 1)[-1].lower()
    if route.hostname in {"localhost", "127.0.0.1", "::1"} and route.port == 8001 and model_leaf == "qwen3.5-9b":
        path = Path.home() / "PLM/Qwen3.5-9B"
        if (path / "tokenizer.json").is_file():
            return partial(
                _local_count,
                path=path,
                template_kwargs=(llm.get("extra_body") or {}).get("chat_template_kwargs") or {},
            )
        return None
    proto = str(llm.get("protocol") or "").strip().lower()
    if (
        model_leaf.startswith(("gpt-4o", "gpt-4.1", "gpt-5", "gpt-6", "o1", "o3", "o4"))
        or (proto == "responses" and not model_leaf.startswith(("claude", "gemini", "qwen", "deepseek")))
    ) and _local_o200k_encoding() is not None:
        return _o200k_bpe_count
    return None


@dataclass(frozen=True)
class WindowLimits:
    context: int = 0
    max_input: int = 0
    default_output: int = 0
    counter: TokenCounter | None = None

    def input_limit(self, reserved: int) -> int | None:
        caps = [self.max_input] if self.max_input > 0 else []
        if self.context > 0:
            caps.append(max(0, self.context - reserved))
        return min(caps) if caps else None


def _message_cost(message: Message) -> int:
    # Include wire framing, native Responses API reasoning (encrypted_content / summary),
    # function_call blocks, tool_calls, and unfinished raw reasoning_content.
    tok = estimate_message_tokens(message)
    if message.get("role") == "tool" and message.get("tool_call_id"):
        tok += estimate_text_tokens(str(message["tool_call_id"]))
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        tok += estimate_text_tokens(reasoning)
    if message.get("role") == "assistant":
        blocks = message.get("content") if isinstance(message.get("content"), list) else message.get("thinking_blocks")
        if isinstance(blocks, list):
            has_top_tc = bool(message.get("tool_calls"))
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "reasoning":
                    ec = str(blk.get("encrypted_content") or "")
                    s_txt = _reasoning_summary_text(blk)
                    tok += max(len(ec) // 6, estimate_text_tokens(s_txt))
                    if blk.get("id"):
                        tok += estimate_text_tokens(str(blk["id"])) + 4
                elif bt in ("function_call", "tool_use") and not has_top_tc:
                    fc = (str(blk.get("name") or "") + str(blk.get("arguments") or blk.get("input") or "")
                          + str(blk.get("call_id") or blk.get("id") or ""))
                    tok += estimate_text_tokens(fc) + 8
    return tok


def is_provider_overflow_error(exc: Exception) -> bool:
    """True strictly for provider input/context-length rejection errors (never timeouts, auth, or mid-stream errors)."""
    code = get_status_code(exc)
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    reason = error.get("code") if isinstance(error, dict) else None
    length_codes = ("context_length_exceeded", "context_window_exceeded", "input_too_long", "prompt_too_long")
    return code in (None, 400, 413, 422) and bool(
        is_context_length_error(exc)
        or reason in length_codes
        or getattr(exc, "code", None) in length_codes
        or any(msg in str(exc).lower() for msg in ("prompt is too long", "input is too long"))
    )


def _wire_token_delta(
    messages: list[Message], idx: int, before: Message, after: Message,
    counter: TokenCounter | None, tools: list[dict[str, Any]] | None,
) -> int:
    """Price a replacement in one unit, including any change in template framing."""
    if counter is not None:
        # o200k counts each message independently. A chat template may require
        # the complete tool exchange and schema even to price one replacement.
        if counter is _o200k_bpe_count:
            old, new = counter([before], None), counter([after], None)
        else:
            probe = list(messages)
            probe[idx] = before
            old = counter(probe, tools)
            probe[idx] = after
            new = counter(probe, tools)
        if old is not None and new is not None:
            return old - new
    return _message_cost(before) - _message_cost(after)


def _trim_wire_tool_messages(
    messages: list[Message],
    *,
    excess_tokens: int,
    prefer_oldest: bool = False,
    counter: TokenCounter | None = None,
    tools: list[dict[str, Any]] | None = None,
    min_keep: int = 1_600,
    to_floor: bool = False,
) -> tuple[list[Message], int]:
    """Trim only wire copies of oversized raw tool outputs when protected tail alone exceeds budget."""
    marker = "\n[... trimmed on wire to fit context window; full source remains cached ...]\n"
    candidates: list[tuple[int, int, str]] = []
    min_candidate_len = 2_000 if min_keep == 1_600 and not to_floor else min_keep
    for idx, msg in enumerate(messages):
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if isinstance(content, str) and len(content) > min_candidate_len:
            text = content.replace(marker, "", 1)
            if len(text) > min_keep:
                candidates.append((len(text), idx, text))
    if not candidates or excess_tokens <= 0:
        return messages, 0
    rem_excess_tokens = int(excess_tokens)
    updated = list(messages)
    trimmed = 0
    joint_probe = to_floor and counter is not None and counter is not _o200k_bpe_count
    if prefer_oldest:
        candidates.sort(key=lambda item: (item[1], -item[0]))
    else:
        candidates.sort(reverse=True)
    for length, idx, text in candidates:
        if rem_excess_tokens <= 0:
            break
        msg = updated[idx]
        keep = min_keep
        if not to_floor:
            text_tokens = _wire_token_delta(updated, idx, msg, {**msg, "content": ""}, counter, tools)
            chars_per_tok = max(0.95, min(4.2, length / max(1, text_tokens)))
            chars_needed = int(rem_excess_tokens * chars_per_tok * 1.08) + 256
            keep = max(min_keep, length - chars_needed)
        head = int(keep * 0.65)
        tail = keep - head
        candidate = {**msg, "content": text[:head].rstrip() + marker + text[-tail:].lstrip()}
        saved_tok = _wire_token_delta(updated, idx, msg, candidate, counter, tools)
        # A template can round several replacements into the same token bucket.
        # Stage a zero delta only on the final joint probe. The caller commits
        # this copy only after a strict decrease in the full request count.
        # The ASCII marker can have more characters but fewer tokens than the removed CJK text.
        if saved_tok < 0 or (not saved_tok and not joint_probe):
            continue
        updated[idx] = candidate
        rem_excess_tokens -= saved_tok
        trimmed += 1
    return updated, trimmed


def _extract_draft_text_info(msg: Message) -> tuple[str, list[int] | None]:
    """Return `(combined_visible_text, text_block_indices_or_None)` for a tool-free assistant draft message (`str` OR native Responses `list` blocks — `P0-07`)."""
    if not isinstance(msg, dict) or msg.get("role") != "assistant" or msg.get("tool_calls"):
        return "", None
    content = msg.get("content")
    if isinstance(content, str):
        return content, None
    if isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") in ("function_call", "tool_use") for b in content):
            return "", None
        text_idxs = [i for i, b in enumerate(content) if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)]
        if not text_idxs:
            return "", None
        combined = "\n".join(str(content[i]["text"]) for i in text_idxs)
        return combined, text_idxs
    return "", None


def _trim_wire_continuation_drafts(
    messages: list[Message],
    *,
    excess_tokens: int,
    aggressive: bool = False,
    counter: TokenCounter | None = None,
    tools: list[dict[str, Any]] | None = None,
    to_floor: bool = False,
) -> tuple[list[Message], int]:
    """When zero foldable steps and zero oversized tool messages remain on multi-turn report continuation,
    trim ONLY the middle of wire-copy draft assistant chunks (supporting BOTH `str` and native Responses `list` text blocks
    while preserving `reasoning`/`encrypted_content` and block order — `P0-R04`, `P0-07`).
    """
    if excess_tokens <= 0:
        return messages, 0
    marker = "\n\n[... earlier draft section omitted on wire to fit physical window; continue seamlessly from the active tail below ...]\n\n"
    min_candidate_len = 1_600 if aggressive else 4_000
    if to_floor and aggressive:
        min_candidate_len = 400
    draft_entries: list[tuple[int, str, list[int] | None]] = []
    for idx, m in enumerate(messages):
        txt, blk_idxs = _extract_draft_text_info(m)
        txt = txt.replace(marker, "")
        if len(txt) > min_candidate_len:
            draft_entries.append((idx, txt, blk_idxs))
    if not draft_entries:
        return messages, 0
    rem_excess = int(excess_tokens)
    updated = list(messages)
    trimmed = 0
    joint_probe = to_floor and counter is not None and counter is not _o200k_bpe_count
    for pos, (idx, text, blk_idxs) in enumerate(draft_entries):
        if rem_excess <= 0:
            break
        msg = updated[idx]
        is_latest_draft = pos == len(draft_entries) - 1
        min_keep = (800 if is_latest_draft else 400) if aggressive else (3_200 if is_latest_draft else 1_600)
        reducible = max(0, len(text) - min_keep)
        if reducible <= 0:
            continue
        cut = reducible
        if not to_floor:
            # Keep reasoning, IDs and other non-text costs out of the density estimate.
            empty = {**msg, "content": ""}
            if blk_idxs is not None:
                blocks = list(msg["content"])
                for bi in blk_idxs:
                    blocks[bi] = {**blocks[bi], "text": ""}
                empty["content"] = blocks
            text_tok = _wire_token_delta(updated, idx, msg, empty, counter, tools)
            chars_per_tok = max(0.85, len(text) / max(1, text_tok))
            chars_needed = int(rem_excess * chars_per_tok * 1.10) + len(marker) + 256
            cut = min(reducible, chars_needed)
        if blk_idxs is None:
            keep = max(min_keep, len(text) - cut)
            head = min(1_200, max(240, keep // 4))
            tail_keep = max(240, keep - head)
            if head + tail_keep >= len(text):
                continue
            new_text = text[:head].rstrip() + marker + text[-tail_keep:].lstrip()
            cand_msg = {**msg, "content": new_text}
        else:
            # Coalesce ONLY contiguous `type == "text"` runs (NEVER crossing `reasoning` or other block types — `R4-P0-07`)
            # and apply per-block trim ONLY when it strictly reduces block token count (`R5-P1-06`)!
            orig_blocks = [copy.deepcopy(b) for b in msg["content"]]
            raw_blocks: list[dict[str, Any]] = []
            for b_item in orig_blocks:
                if (
                    isinstance(b_item, dict)
                    and b_item.get("type") == "text"
                    and isinstance(b_item.get("text"), str)
                    and raw_blocks
                    and isinstance(raw_blocks[-1], dict)
                    and raw_blocks[-1].get("type") == "text"
                    and isinstance(raw_blocks[-1].get("text"), str)
                ):
                    raw_blocks[-1] = {
                        **raw_blocks[-1],
                        "text": str(raw_blocks[-1]["text"]) + "\n" + str(b_item["text"]),
                    }
                else:
                    raw_blocks.append(b_item)
            co_blk_idxs = [
                bi for bi, b in enumerate(raw_blocks)
                if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
            ]
            block_texts = {bi: raw_blocks[bi]["text"].replace(marker, "") for bi in co_blk_idxs}
            total_blk_len = max(1, sum(map(len, block_texts.values())))
            per_blk_min = max(160, min_keep // max(1, len(co_blk_idxs)))
            rem_cut_chars = cut
            for bi, b_txt in block_texts.items():
                if rem_cut_chars <= 0 and not to_floor:
                    break
                b_reducible = max(0, len(b_txt) - per_blk_min)
                if not b_reducible or (not to_floor and b_reducible <= len(marker) + 16):
                    continue
                share_cut = min(b_reducible, max(1, round(cut * (len(b_txt) / total_blk_len))))
                actual_b_cut = b_reducible if to_floor else share_cut
                b_keep = max(per_blk_min, len(b_txt) - actual_b_cut)
                b_head = min(900, max(80, b_keep // 3))
                b_tail = max(80, b_keep - b_head)
                cand_b_txt = b_txt[:b_head].rstrip() + marker + b_txt[-b_tail:].lstrip()
                trial = list(raw_blocks)
                trial[bi] = {**raw_blocks[bi], "text": cand_b_txt}
                delta = _wire_token_delta(updated, idx, {**msg, "content": raw_blocks},
                                          {**msg, "content": trial}, counter, tools)
                if delta > 0 or (joint_probe and delta == 0):
                    rem_cut_chars -= len(raw_blocks[bi]["text"]) - len(cand_b_txt)
                    raw_blocks = trial
            cand_msg = {**msg, "content": raw_blocks}
        saved_tok = _wire_token_delta(updated, idx, msg, cand_msg, counter, tools)
        if saved_tok < 0 or (not saved_tok and not joint_probe):
            continue
        updated[idx] = cand_msg
        rem_excess -= saved_tok
        trimmed += 1
    return updated, trimmed


class WindowRequest:
    """One model request after prefix projection. Only the wire copy can be trimmed here."""

    def __init__(
        self, initial: Projection,
        *, limit: int | None, reserved: int, tools: list[dict] | None,
        tail: list[Message], counter: TokenCounter | None = None,
        allow_wire_tool_trim: bool = True,
        prefer_oldest_wire_trim: bool = False,
        calibration_offset: int = 0,
    ) -> None:
        self.limit = limit
        self.base_event = initial[1]
        self.tail, self.reserved = tail, reserved
        self.tools, self.counter = tools, counter
        self.prefer_oldest_wire_trim = prefer_oldest_wire_trim
        self.calibration_offset = max(0, int(calibration_offset or 0))
        self.fixed_cost: int | None = None
        self.retries = 0
        self.wire_trim_retries = 0
        self.wire_tool_trims = 0
        self._apply(initial)
        if (
            allow_wire_tool_trim and limit is not None and limit > 0
            and self.effective_tokens > limit
            and not self.details.get("has_unfolded_raw_steps")
        ):
            self._trim_wire_to_fit()

    def _trim_wire_to_fit(self, *, retry_excess: int = 0) -> bool:
        """Reprice the whole wire copy after every pass, including calibration.

        A provider rejection calls for one reduction even if the local count fits.
        Further reductions are only needed while the physical limit is exceeded.
        """
        trim_tools = partial(_trim_wire_tool_messages, prefer_oldest=self.prefer_oldest_wire_trim)
        passes = [trim_tools]
        if self.details.get("compaction_route") == "prefix_graph":
            if self.wire_trim_retries == 0:
                passes.append(_trim_wire_continuation_drafts)
            passes.append(partial(_trim_wire_continuation_drafts, aggressive=True))
            # Only relax the tool floor after exhausting both ordinary tool and
            # continuation relief on an over-budget parallel tool step.
            if (
                self.limit is not None and self.effective_tokens > self.limit
                and any(a.get("role") == b.get("role") == "tool"
                        for a, b in zip(self.messages, self.messages[1:]))
            ):
                passes.append(partial(trim_tools, min_keep=400))

        initial_trims = self.wire_tool_trims
        committed = self.messages, self.tokens, self.count_method
        pending = 0
        for trim in passes:
            to_floor = False
            while True:
                before = self.effective_tokens
                excess = before - self.limit if self.limit is not None else 0
                trimmed, count = trim(
                    self.messages, excess_tokens=max(excess, retry_excess),
                    counter=self.counter if self.count_method != "estimate" else None,
                    tools=self.tools, to_floor=to_floor,
                )
                if count:
                    self.messages = trimmed
                    self._recompute_current_tokens()
                    if self.effective_tokens < before:
                        committed = self.messages, self.tokens, self.count_method
                        self.wire_tool_trims += pending + count
                        pending = 0
                        retry_excess = 0
                        if self.limit is None or self.effective_tokens <= self.limit:
                            return True
                        # Each repeat consumes at least one token of the remaining excess.
                        if not to_floor:
                            continue
                    elif to_floor and self.effective_tokens == before:
                        # A rounded template may see a saving only after both a
                        # tool and a draft shrink. Never send a zero-gain probe.
                        pending += count
                    else:
                        self.messages, self.tokens, self.count_method = committed
                        pending = 0
                if to_floor:
                    break
                # A cheap middle or template rounding can mask the first cut's
                # savings. Try the permitted minimum once before changing stages.
                to_floor = True
        self.messages, self.tokens, self.count_method = committed
        return self.wire_tool_trims > initial_trims

    @property
    def effective_tokens(self) -> int:
        """Unified dynamic input token count (`R5-P0-10`): adds `calibration_offset` unless exact `local_chat_template` is active."""
        if self.count_method != "local_chat_template" and self.calibration_offset > 0:
            return self.tokens + self.calibration_offset
        return self.tokens

    def _recompute_current_tokens(self) -> None:
        exact = self.counter(self.messages, self.tools) if self.counter else None
        if exact is not None:
            cm = "o200k_estimate" if getattr(self.counter, "_bcg_is_calibrated_bpe", False) else "local_chat_template"
            self.tokens, self.count_method = exact, cm
        else:
            self.count_method = "estimate"
            tool_overhead = (
                estimate_text_tokens(json.dumps(self.tools, ensure_ascii=False))
                if self.tools else 0
            )
            self.tokens = 3 + tool_overhead + sum(map(_message_cost, self.messages))

    def _apply(self, result: Projection) -> None:
        messages, self.details = result
        self.messages = [*messages, *self.tail]
        exact = self.counter(self.messages, self.tools) if self.counter else None
        if exact is not None:
            cm = "o200k_estimate" if getattr(self.counter, "_bcg_is_calibrated_bpe", False) else "local_chat_template"
            self.tokens, self.count_method = exact, cm
            return
        self.count_method = "estimate"
        if self.fixed_cost is None:
            self.fixed_cost = 3 + sum(map(_message_cost, self.tail))  # assistant reply framing
            if self.tools:
                self.fixed_cost += estimate_text_tokens(json.dumps(self.tools, ensure_ascii=False))
        self.tokens = self.fixed_cost + sum(map(_message_cost, messages))

    def retry_overflow(self, exc: Exception) -> bool:
        if not is_provider_overflow_error(exc):
            return False
        # Never trim raw unfolded steps on `prefix_graph` while foldable steps remain (`P0-R04`)!
        if self.details.get("compaction_route") == "prefix_graph" and self.details.get("has_unfolded_raw_steps"):
            return False
        if self.wire_trim_retries < 2:
            excess = max(
                2_048,
                (self.effective_tokens - int(self.limit * 0.90)) if self.limit is not None else int(self.effective_tokens * 0.15),
            )
            if self._trim_wire_to_fit(retry_excess=excess):
                self.wire_trim_retries += 1
                self.retries += 1
                return True
        return False  # Do not remove protected inputs or retry an identical request.

    def audit(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "input_limit_tokens": self.limit, "reserved_output_tokens": self.reserved,
            "token_counter": self.count_method,
            "estimated_input_tokens": self.tokens,
            "provider_overflow_retries": self.retries,
            "protected_over_budget": self.limit is not None and (self.limit <= 0 or self.effective_tokens > self.limit),
        }
        if self.effective_tokens != self.tokens:
            out["effective_input_tokens"] = self.effective_tokens
        if self.wire_tool_trims:
            out["wire_tool_trims"] = self.wire_tool_trims
        return out
