"""Modular multi-subgraph candidate recall, cross-encoder reranking, and sparse edge budgeting.

Designed to work with ``reasoning_summary=auto`` (no forced visible thought prompt):
  - Tool-result turns always run semantic edge building whenever atomic factual
    nodes are extracted, using a 3-in-1 pool (substantive thinking + recent
    active facts + reranked independent cross-host historical anchors).
  - Assistant turns with substantive thinking link across a unified multi-step
    pool (previous tool facts + reranked historical anchors/tasks), lifting the
    legacy single-layer restriction; pure tool-call assistant turns without
    thinking skip semantic edge building to avoid procedural noise.
  - A process-wide singleton GPU cross-encoder reranker (Qwen3-Reranker-0.6B or
    any SentenceTransformers CrossEncoder) cuts off off-topic cross-subgraph
    noise before the relation LLM runs.
  - Hard post-extraction sparsity caps keep every subgraph clean and hub-anchored.
"""

from __future__ import annotations

import math
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import numpy as np

from .confidence import _are_same_source

# ---------------------------------------------------------------------------
# Constants & lightweight lexical helpers
# ---------------------------------------------------------------------------

_DEFAULT_RERANK_INSTRUCTION = (
    "Given a newly extracted research fact or reasoning claim, judge whether "
    "the historical fact addresses the same specific metric, entity, or causal "
    "proposition so they meaningfully corroborate, refine, depend on, or "
    "contradict each other."
)

_NON_FACTUAL_THINKING_ROLES = frozenset({"plan", "progress", "other"})
_SUBSTANTIVE_THINKING_ROLES = frozenset({"conclusion", "evidence", "task", "decision"})
_FACTUAL_ROLES = frozenset({"evidence", "conclusion"})
_SINGLE_SOURCE_READING_TOOLS = frozenset({"web_fetch", "read_source", "find_in_source"})
_RULE_TOOL_PREFIX_RE = re.compile(
    r"^(?:the\s+[a-z0-9_]+\s+tool\s+returned:\s*)?(?:\[S\d+\s+https?://[^\]]+\]\s*)?",
    re.I,
)
_ERROR_TEXT_PREFIXES = (
    "[tool call skipped]",
    "[tool call blocked]",
    "[blocked]",
    "error:",
    "error -",
    "fetch unavailable",
    "fetch failed",
    "traceback (most recent call last)",
    "(no readable text)",
    "no matches found",
    "0 matches",
    "due to aggressive automated scraping",
)
_MAINTENANCE_SNIPPETS = (
    "website and some associated back-office functions are currently unavailable",
    "programmatic access to these sites is",
    "access denied",
    "403 forbidden",
    "checking your browser before accessing",
    "cookies must be enabled",
)

_TOK_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{2,}|[\u4e00-\u9fff]{2,}", re.I)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\]\)\"'>]+", re.I)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "not", "but", "about", "into", "their", "they", "which",
        "when", "what", "where", "assistant", "user", "tool", "returned", "search",
        "source", "results", "report", "study", "paper", "model", "models", "data",
        "based", "using", "used", "also", "such", "more", "than", "between",
        "states", "reports", "notes", "according", "found", "shows",
    }
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ModularEdgePolicy:
    """Configurable knobs for modular multi-subgraph edge building."""

    strategy: str = "legacy"  # "legacy" | "modular_rerank"
    reasoning_effort: str | None = None
    preselect_top_k: int = 30
    tool_max_candidates: int = 20
    tool_max_thinking: int = 4
    tool_max_recent: int = 4
    tool_max_recalled: int = 12
    max_per_host: int = 2
    allow_same_turn_cross_source: bool = True
    assistant_max_candidates: int = 18
    assistant_max_prev_tool: int = 9
    skip_no_thinking_assistant: bool = True
    max_edges_per_new_node: int = 2
    extra_contradicts_per_new_node: int = 1
    reranker_model: str = ""
    reranker_device: str = "cuda"
    reranker_dtype: str = "bfloat16"
    reranker_batch_size: int = 32
    reranker_max_length: int = 1024
    reranker_threshold: float = 0.50
    dense_fallback_threshold: float = 0.55
    dynamic_candidate_caps: bool = True
    preselect_max_cap: int = 96
    tool_dynamic_max_candidates: int = 36
    assistant_dynamic_max_candidates: int = 28
    assistant_dynamic_max_prev_tool: int = 14
    high_conf_guarantee_threshold: float = 0.70

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "ModularEdgePolicy":
        if not isinstance(cfg, dict):
            return cls()
        raw_strategy = str(cfg.get("strategy") or "legacy").strip().lower()
        if raw_strategy not in {"legacy", "modular_rerank"}:
            raw_strategy = "legacy"
        effort = cfg.get("reasoning_effort")
        effort_str = str(effort).strip().lower() if isinstance(effort, str) and effort.strip() else None
        return cls(
            strategy=raw_strategy,
            reasoning_effort=effort_str,
            preselect_top_k=max(4, int(cfg.get("preselect_top_k") or 30)),
            tool_max_candidates=max(4, int(cfg.get("tool_max_candidates") or 20)),
            tool_max_thinking=max(0, int(cfg["tool_max_thinking"]) if cfg.get("tool_max_thinking") is not None else 4),
            tool_max_recent=max(0, int(cfg["tool_max_recent"]) if cfg.get("tool_max_recent") is not None else 4),
            tool_max_recalled=max(0, int(cfg["tool_max_recalled"]) if cfg.get("tool_max_recalled") is not None else 12),
            max_per_host=max(1, int(cfg.get("max_per_host") or 2)),
            allow_same_turn_cross_source=bool(
                cfg["allow_same_turn_cross_source"]
                if cfg.get("allow_same_turn_cross_source") is not None
                else True
            ),
            assistant_max_candidates=max(4, int(cfg.get("assistant_max_candidates") or 18)),
            assistant_max_prev_tool=max(0, int(cfg["assistant_max_prev_tool"]) if cfg.get("assistant_max_prev_tool") is not None else 9),
            skip_no_thinking_assistant=bool(
                cfg["skip_no_thinking_assistant"]
                if cfg.get("skip_no_thinking_assistant") is not None
                else True
            ),
            max_edges_per_new_node=max(1, int(cfg.get("max_edges_per_new_node") or 2)),
            extra_contradicts_per_new_node=max(
                0,
                int(cfg["extra_contradicts_per_new_node"])
                if cfg.get("extra_contradicts_per_new_node") is not None
                else 1,
            ),
            reranker_model=str(cfg.get("reranker_model") or "").strip(),
            reranker_device=str(cfg.get("reranker_device") or "cuda").strip(),
            reranker_dtype=str(cfg.get("reranker_dtype") or "bfloat16").strip(),
            reranker_batch_size=max(1, int(cfg.get("reranker_batch_size") or 32)),
            reranker_max_length=max(128, int(cfg.get("reranker_max_length") or 1024)),
            reranker_threshold=min(
                1.0,
                max(
                    0.0,
                    float(cfg["reranker_threshold"])
                    if cfg.get("reranker_threshold") is not None
                    else 0.50,
                ),
            ),
            dense_fallback_threshold=min(
                1.0,
                max(
                    0.0,
                    float(cfg["dense_fallback_threshold"])
                    if cfg.get("dense_fallback_threshold") is not None
                    else 0.55,
                ),
            ),
            dynamic_candidate_caps=bool(
                cfg["dynamic_candidate_caps"]
                if cfg.get("dynamic_candidate_caps") is not None
                else True
            ),
            preselect_max_cap=max(8, int(cfg.get("preselect_max_cap") or 96)),
            tool_dynamic_max_candidates=max(
                8, int(cfg.get("tool_dynamic_max_candidates") or 36)
            ),
            assistant_dynamic_max_candidates=max(
                8, int(cfg.get("assistant_dynamic_max_candidates") or 28)
            ),
            assistant_dynamic_max_prev_tool=max(
                0,
                int(cfg["assistant_dynamic_max_prev_tool"])
                if cfg.get("assistant_dynamic_max_prev_tool") is not None
                else 14,
            ),
            high_conf_guarantee_threshold=min(
                1.0,
                max(
                    0.0,
                    float(cfg["high_conf_guarantee_threshold"])
                    if cfg.get("high_conf_guarantee_threshold") is not None
                    else 0.70,
                ),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "reasoning_effort": self.reasoning_effort,
            "preselect_top_k": self.preselect_top_k,
            "tool_max_candidates": self.tool_max_candidates,
            "tool_max_thinking": self.tool_max_thinking,
            "tool_max_recent": self.tool_max_recent,
            "tool_max_recalled": self.tool_max_recalled,
            "max_per_host": self.max_per_host,
            "allow_same_turn_cross_source": self.allow_same_turn_cross_source,
            "assistant_max_candidates": self.assistant_max_candidates,
            "assistant_max_prev_tool": self.assistant_max_prev_tool,
            "skip_no_thinking_assistant": self.skip_no_thinking_assistant,
            "max_edges_per_new_node": self.max_edges_per_new_node,
            "extra_contradicts_per_new_node": self.extra_contradicts_per_new_node,
            "reranker_model": self.reranker_model,
            "reranker_device": self.reranker_device,
            "reranker_dtype": self.reranker_dtype,
            "reranker_batch_size": self.reranker_batch_size,
            "reranker_max_length": self.reranker_max_length,
            "reranker_threshold": self.reranker_threshold,
            "dense_fallback_threshold": self.dense_fallback_threshold,
            "dynamic_candidate_caps": self.dynamic_candidate_caps,
            "preselect_max_cap": self.preselect_max_cap,
            "tool_dynamic_max_candidates": self.tool_dynamic_max_candidates,
            "assistant_dynamic_max_candidates": self.assistant_dynamic_max_candidates,
            "assistant_dynamic_max_prev_tool": self.assistant_dynamic_max_prev_tool,
            "high_conf_guarantee_threshold": self.high_conf_guarantee_threshold,
        }


# ---------------------------------------------------------------------------
# Process-wide GPU Cross-Encoder Reranker (Qwen3-Reranker or generic CrossEncoder)
# ---------------------------------------------------------------------------

_RERANKER_CACHE: dict[tuple[str, str, str], "LocalCrossEncoderReranker"] = {}
_RERANKER_CACHE_LOCK = threading.Lock()


def get_local_reranker(
    model_path: str,
    *,
    device: str = "cuda",
    dtype: str = "bfloat16",
    batch_size: int = 32,
    max_length: int = 1024,
) -> "LocalCrossEncoderReranker | None":
    """Return a shared, thread-safe reranker singleton for this process."""
    cleaned = str(model_path or "").strip()
    if not cleaned:
        return None
    key = (cleaned, str(device or "cuda").strip(), str(dtype or "bfloat16").strip())
    with _RERANKER_CACHE_LOCK:
        inst = _RERANKER_CACHE.get(key)
        if inst is None:
            inst = LocalCrossEncoderReranker(
                cleaned,
                device=key[1],
                dtype=key[2],
                batch_size=batch_size,
                max_length=max_length,
            )
            _RERANKER_CACHE[key] = inst
        return inst


class LocalCrossEncoderReranker:
    """Thread-safe local cross-encoder supporting Qwen3-Reranker causal-LM yes/no scoring."""

    _QWEN_PREFIX = (
        '<|im_start|>system\n'
        'Judge whether the Document meets the requirements based on the Query and '
        'the Instruct provided. Note that the answer can only be "yes" or "no".'
        '<|im_end|>\n<|im_start|>user\n'
    )
    _QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
        batch_size: int = 32,
        max_length: int = 1024,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(128, int(max_length))
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._mode: str | None = None  # "qwen_yesno" | "sentence_transformers"
        self._tokenizer: Any = None
        self._model: Any = None
        self._prefix_tokens: list[int] = []
        self._suffix_tokens: list[int] = []
        self._token_yes_id: int = -1
        self._token_no_id: int = -1
        self._pad_id: int = 0
        self._resolved_device: str = device

    def _resolve_torch_dtype(self, torch_mod: Any) -> Any:
        mapping = {
            "bfloat16": torch_mod.bfloat16,
            "bf16": torch_mod.bfloat16,
            "float16": torch_mod.float16,
            "fp16": torch_mod.float16,
            "float32": torch_mod.float32,
            "fp32": torch_mod.float32,
        }
        return mapping.get(self.dtype.lower(), torch_mod.bfloat16)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

            resolved_device = self.device
            if resolved_device.startswith("cuda") and not torch.cuda.is_available():
                resolved_device = "cpu"
            self._resolved_device = resolved_device
            torch_dtype = (
                torch.float32
                if resolved_device == "cpu"
                else self._resolve_torch_dtype(torch)
            )
            t0 = time.perf_counter()
            print(
                f"[info] loading local reranker {self.model_path!r} on {resolved_device} ...",
                file=sys.stderr,
            )
            cfg = AutoConfig.from_pretrained(self.model_path)
            archs = [str(a) for a in (getattr(cfg, "architectures", None) or ())]
            is_qwen_causal = "qwen" in self.model_path.lower() or any(
                a.endswith("ForCausalLM") for a in archs
            )
            if is_qwen_causal:
                tok = AutoTokenizer.from_pretrained(self.model_path, padding_side="left")
                model = (
                    AutoModelForCausalLM.from_pretrained(
                        self.model_path, dtype=torch_dtype
                    )
                    .to(resolved_device)
                    .eval()
                )
                self._tokenizer = tok
                self._model = model
                self._prefix_tokens = tok.encode(
                    self._QWEN_PREFIX, add_special_tokens=False
                )
                self._suffix_tokens = tok.encode(
                    self._QWEN_SUFFIX, add_special_tokens=False
                )
                self._token_yes_id = int(tok.convert_tokens_to_ids("yes"))
                self._token_no_id = int(tok.convert_tokens_to_ids("no"))
                self._pad_id = (
                    int(tok.pad_token_id)
                    if tok.pad_token_id is not None
                    else int(tok.eos_token_id or 0)
                )
                self._mode = "qwen_yesno"
            else:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(
                    self.model_path,
                    device=resolved_device,
                    max_length=self.max_length,
                )
                self._mode = "sentence_transformers"
            print(
                f"[info] local reranker ready ({time.perf_counter() - t0:.2f}s, mode={self._mode})",
                file=sys.stderr,
            )

    def score_pairs(
        self,
        pairs: list[tuple[str, str]],
        *,
        instruction: str = _DEFAULT_RERANK_INSTRUCTION,
    ) -> list[float]:
        """Return relevance probability in ``[0.0, 1.0]`` for each ``(query, doc)`` pair."""
        if not pairs:
            return []
        self._ensure_loaded()
        if self._mode == "qwen_yesno":
            import torch

            out: list[float] = []
            max_body = max(
                64,
                self.max_length - len(self._prefix_tokens) - len(self._suffix_tokens),
            )
            with self._infer_lock:
                for start in range(0, len(pairs), self.batch_size):
                    chunk = pairs[start : start + self.batch_size]
                    seqs: list[list[int]] = []
                    for q, d in chunk:
                        body = f"<Instruct>: {instruction}\n<Query>: {q}\n<Document>: {d}"
                        ids = self._tokenizer.encode(
                            body,
                            add_special_tokens=False,
                            truncation=True,
                            max_length=max_body,
                        )
                        seqs.append(self._prefix_tokens + ids + self._suffix_tokens)
                    max_len = max(len(s) for s in seqs)
                    padded = [
                        [self._pad_id] * (max_len - len(s)) + s for s in seqs
                    ]
                    input_ids = torch.tensor(
                        padded, dtype=torch.long, device=self._resolved_device
                    )
                    attn_mask = (input_ids != self._pad_id).long()
                    with torch.no_grad():
                        logits = self._model(
                            input_ids=input_ids, attention_mask=attn_mask
                        ).logits[:, -1, :]
                        yes_l = logits[:, self._token_yes_id]
                        no_l = logits[:, self._token_no_id]
                        probs = (
                            torch.softmax(torch.stack([no_l, yes_l], dim=1), dim=1)[:, 1]
                            .float()
                            .cpu()
                            .tolist()
                        )
                    out.extend(float(p) for p in probs)
            return out

        with self._infer_lock:
            raw_scores = self._model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False
            )
        scores: list[float] = []
        for val in raw_scores:
            f = float(val)
            if f < 0.0 or f > 1.0:
                f = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, f))))
            scores.append(f)
        return scores


# ---------------------------------------------------------------------------
# Node predicates & source identity
# ---------------------------------------------------------------------------


def node_text(node: dict[str, Any]) -> str:
    if node.get("node_type") == "decision":
        return str(node.get("decision") or node.get("belief") or "").strip()
    return str(node.get("belief") or node.get("decision") or "").strip()


def node_source_host(node: dict[str, Any]) -> str:
    """Canonical external source host/id used for cross-source diversity & filtering."""
    for key in ("source_host", "source_url", "source_id"):
        val = str(node.get(key) or "").strip()
        if not val:
            continue
        if "://" in val:
            host = (urlparse(val).netloc or "").strip().lower()
            if host:
                return host
        else:
            return val.lower()
    sc = node.get("source_cache")
    if isinstance(sc, dict):
        for key in ("url", "source_id"):
            val = str(sc.get(key) or "").strip()
            if not val:
                continue
            if "://" in val:
                host = (urlparse(val).netloc or "").strip().lower()
                if host:
                    return host
            else:
                return val.lower()
    m = _URL_IN_TEXT_RE.search(node_text(node))
    if m:
        host = (urlparse(m.group(0)).netloc or "").strip().lower()
        if host:
            return host
    return ""


_TWO_PART_PUBLIC_SUFFIXES = frozenset(
    {
        "ac.uk", "gov.uk", "co.uk", "org.uk", "nhs.uk",
        "edu.cn", "gov.cn", "org.cn", "com.cn", "ac.cn",
        "ac.jp", "go.jp", "or.jp", "co.jp", "ed.jp",
        "edu.au", "gov.au", "org.au", "com.au",
        "edu.hk", "gov.hk", "org.hk", "com.hk",
        "edu.sg", "gov.sg", "org.sg", "com.sg",
        "edu.tw", "gov.tw", "org.tw", "com.tw",
        "ac.kr", "go.kr", "or.kr", "re.kr",
        "ac.in", "edu.in", "gov.in", "nic.in",
        "gc.ca", "gouv.fr", "gouv.qc.ca", "europa.eu",
        "co.nz", "govt.nz", "ac.nz",
        "ac.za", "gov.za", "edu.br", "gov.br",
    }
)


def registrable_site(host: str) -> str:
    """Collapse subdomains of the same organization (preserving 2-part public suffixes)."""
    h = (host or "").strip().lower().rstrip(".")
    if not h:
        return ""
    if "://" in h:
        h = (urlparse(h).netloc or "").strip().lower().rstrip(".")
    if h.startswith("www."):
        h = h[4:]
    parts = [p for p in h.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    tail2 = ".".join(parts[-2:])
    if tail2 in _TWO_PART_PUBLIC_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return tail2


def _node_canonical_page_id(node: dict[str, Any]) -> tuple[str, str]:
    """Return ``(source_id, source_url)`` identifying the exact fetched page/document."""
    sid = str(node.get("source_id") or "").strip().lower()
    url = str(node.get("source_url") or "").strip().lower()
    sc = node.get("source_cache")
    if isinstance(sc, dict):
        if not sid:
            sid = str(sc.get("source_id") or "").strip().lower()
        if not url:
            url = str(sc.get("url") or "").strip().lower()
    return sid, url


def are_same_cached_page(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when two nodes come from the exact same cached source_id or URL."""
    sid_a, url_a = _node_canonical_page_id(a)
    sid_b, url_b = _node_canonical_page_id(b)
    if sid_a and sid_b and sid_a == sid_b:
        return True
    if url_a and url_b and url_a == url_b:
        return True
    return False


def are_same_external_site(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when two nodes originate from the same external website/organization."""
    if _are_same_source(a, b) or are_same_cached_page(a, b):
        return True
    sa, sb = registrable_site(node_source_host(a)), registrable_site(node_source_host(b))
    return bool(sa and sb and sa == sb)


def are_independent_external_sources(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when both nodes originate from strictly different non-empty external sites."""
    if are_same_external_site(a, b):
        return False
    sa, sb = registrable_site(node_source_host(a)), registrable_site(node_source_host(b))
    if not sa or not sb:
        return False
    return sa != sb


def clean_rule_excerpt_text(text: str) -> str:
    """Strip repetitive ``The <tool> tool returned: [Sn url]`` wrapper from rule excerpts."""
    return _RULE_TOOL_PREFIX_RE.sub("", (text or "").strip(), count=1).strip()


def semantic_node_text(node: dict[str, Any], max_chars: int = 600) -> str:
    """Clean text fed to embedding/reranker/lexical matchers."""
    txt = node_text(node)
    if node.get("extraction_method") == "rule_tool_result":
        txt = clean_rule_excerpt_text(txt)
    if max_chars > 0 and len(txt) > max_chars:
        txt = txt[:max_chars].rstrip()
    return txt


def _is_excluded_rule_dump(node: dict[str, Any]) -> bool:
    """True for procedural calls, multi-snippet search dump blobs, and error/trivial rule results.

    Clean single-source reading-tool excerpts (web_fetch / read_source / find_in_source)
    that fell back to ``rule_tool_result`` are RETAINED so deep-reading turns still
    participate in cross-step modular edge building.
    """
    method = str(node.get("extraction_method") or "")
    if method == "rule_tool_call":
        return True
    if method != "rule_tool_result":
        return False
    tool_name = str(node.get("tool_name") or "").strip().lower()
    if tool_name not in _SINGLE_SOURCE_READING_TOOLS:
        return True
    items = node.get("tool_result_items")
    if isinstance(items, list) and len(items) > 1:
        return True
    if not node_source_host(node):
        return True
    body = clean_rule_excerpt_text(node_text(node))
    if len(body) < 50:
        return True
    low = body.lower()
    if low.startswith(_ERROR_TEXT_PREFIXES):
        return True
    if ("returned" in low[:80] and "result(s)" in low[:100]) or any(
        s in low[:240] for s in _MAINTENANCE_SNIPPETS
    ):
        return True
    return False


def is_atomic_factual_node(node: dict[str, Any]) -> bool:
    """True for substantive atomic facts/conclusions (excluding ROOT and multi-snippet dump blobs)."""
    role = str(node.get("role") or "").strip().lower()
    if role == "user":
        return False
    if _is_excluded_rule_dump(node):
        return False
    if node.get("node_type") == "decision":
        return True
    tr = node.get("task_role")
    if tr in _FACTUAL_ROLES:
        return True
    # When task_state is disabled, compact tool results carry task_role=None.
    if tr is None and role == "tool":
        return True
    return False


def is_substantive_thinking_node(node: dict[str, Any]) -> bool:
    """True for assistant thinking/reasoning nodes that carry substantive epistemic value."""
    role = str(node.get("role") or "").strip().lower()
    if role != "assistant":
        return False
    if node.get("extraction_method") == "rule_tool_call":
        return False
    if node.get("node_type") == "decision":
        return True
    tr = node.get("task_role")
    if tr in _NON_FACTUAL_THINKING_ROLES:
        return False
    return tr in _SUBSTANTIVE_THINKING_ROLES or tr is None


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in _TOK_RE.findall(text or "") if w.lower() not in _STOPWORDS}


def _entities(node: dict[str, Any]) -> set[str]:
    return {
        str(e).strip().lower()
        for e in (node.get("entities") or ())
        if len(str(e).strip()) >= 3
    }


def _numbers(text: str) -> set[str]:
    return set(_NUM_RE.findall(text or ""))


def _lexical_overlap_score(
    q_toks: set[str],
    q_ents: set[str],
    q_nums: set[str],
    h_toks: set[str],
    h_ents: set[str],
    h_nums: set[str],
) -> tuple[float, bool]:
    ov_t = len(q_toks & h_toks)
    ov_e = len(q_ents & h_ents)
    ov_n = len(q_nums & h_nums)
    jacc = ov_t / max(len(q_toks | h_toks), 1)
    lex_hit = (ov_e >= 1) or (ov_n >= 2) or (jacc >= 0.22) or (ov_t >= 4)
    score = 0.08 * min(ov_e, 3) + 0.05 * min(ov_n, 2) + 0.25 * jacc
    return score, lex_hit


def _safe_embed(embedder: Any, texts: list[str], purpose: str) -> np.ndarray | None:
    if embedder is None or not texts:
        return None
    try:
        vecs = embedder.embed(texts, purpose=purpose)
        if not vecs or len(vecs) != len(texts):
            return None
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return arr / norms
    except Exception:
        return None


def _anchor_boost(
    node: dict[str, Any],
    *,
    priority_anchor_ids: set[int],
) -> float:
    boost = 1.0
    if float(node.get("confidence") or 0.0) >= 0.72:
        boost *= 1.08
    if isinstance(node.get("id"), int) and node["id"] in priority_anchor_ids:
        boost *= 1.10
    return boost


def _new_node_priority(
    node: dict[str, Any],
    ents: set[str],
    nums: set[str],
) -> float:
    """Intrinsic epistemic priority of a new node when competing for recall slots."""
    conf = min(
        0.95,
        max(
            0.30,
            float(
                node.get("confidence")
                or node.get("initial_confidence")
                or 0.55
            ),
        ),
    )
    role_w = 1.08 if node.get("task_role") in {"conclusion", "decision"} else 1.0
    quant_w = 1.0 + 0.04 * min(len(nums), 2) + 0.03 * min(len(ents), 2)
    return (0.65 + 0.55 * conf) * role_w * quant_w


def _host_bucket_key(node: dict[str, Any]) -> str:
    h = node_source_host(node)
    return registrable_site(h) or h


# ---------------------------------------------------------------------------
# Candidate Pool Builders
# ---------------------------------------------------------------------------


def build_tool_candidate_pool(
    *,
    new_facts: list[dict[str, Any]],
    active_nodes: list[dict[str, Any]],
    current_turn_idx: int,
    step_thinking_ids: set[int],
    policy: ModularEdgePolicy,
    embedder: Any = None,
    reranker: LocalCrossEncoderReranker | None = None,
    priority_anchor_ids: set[int] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Build the 3-in-1 modular candidate pool for a tool-result turn.

    Slots (deduplicated across buckets, bounded by ``policy.tool_max_candidates``):
      1. Current-step substantive thinking nodes (<= ``tool_max_thinking``).
      2. Recent 1-2 steps active atomic facts (<= ``tool_max_recent``).
      3. Reranked independent cross-host historical anchors (<= ``tool_max_recalled``,
         expanding up to ``tool_max_candidates - len(thinking) - len(recent)``
         capped at ``tool_max_recalled + 4`` when thinking is absent).
    """
    t0 = time.perf_counter()
    priority_ids = set(priority_anchor_ids or ())
    new_ids = {int(n["id"]) for n in new_facts if isinstance(n.get("id"), int)}
    nodes_by_id = {
        int(n["id"]): n for n in active_nodes if isinstance(n.get("id"), int)
    }

    # Pre-compute lexical features for new facts
    q_texts = [semantic_node_text(n) for n in new_facts]
    q_toks = [_tokens(t) for t in q_texts]
    q_ents = [_entities(n) for n in new_facts]
    q_nums = [_numbers(t) for t in q_texts]
    q_hosts = [node_source_host(n) for n in new_facts]
    q_prios = [
        _new_node_priority(new_facts[i], q_ents[i], q_nums[i])
        for i in range(len(new_facts))
    ]
    n_new = len(new_facts)
    if policy.dynamic_candidate_caps:
        eff_preselect = min(
            max(policy.preselect_top_k, policy.preselect_max_cap),
            max(policy.preselect_top_k, 6 * n_new),
        )
        eff_tool_max_cands = min(
            max(policy.tool_max_candidates, policy.tool_dynamic_max_candidates),
            max(policy.tool_max_candidates, 8 + 2 * n_new),
        )
    else:
        eff_preselect = policy.preselect_top_k
        eff_tool_max_cands = policy.tool_max_candidates

    # 1. Current-step substantive thinking bucket (filter out plan/progress/other)
    thinking_candidates = [
        nodes_by_id[nid]
        for nid in sorted(step_thinking_ids)
        if nid in nodes_by_id and is_substantive_thinking_node(nodes_by_id[nid])
    ]
    role_prio = {"conclusion": 3, "evidence": 2, "decision": 2, "task": 1}
    thinking_scored: list[tuple[tuple[int, float, int], int]] = []
    for tn in thinking_candidates:
        tid = int(tn["id"])
        tt, te, tnum = _tokens(node_text(tn)), _entities(tn), _numbers(node_text(tn))
        best_lex = max(
            (
                _lexical_overlap_score(q_toks[i], q_ents[i], q_nums[i], tt, te, tnum)[0]
                for i in range(len(new_facts))
            ),
            default=0.0,
        )
        rp = role_prio.get(str(tn.get("task_role") or ""), 0)
        thinking_scored.append(((rp, best_lex, tid), tid))
    thinking_scored.sort(reverse=True)
    selected_thinking = [
        tid for _key, tid in thinking_scored[: policy.tool_max_thinking]
    ]

    # Historical atomic factual pool (exclude current turn, ROOT, rule dumps)
    hist_facts = [
        n
        for n in active_nodes
        if isinstance(n.get("id"), int)
        and int(n["id"]) not in new_ids
        and int((n.get("source") or {}).get("turn_id") or -1) < current_turn_idx
        and is_atomic_factual_node(n)
    ]

    # 2. Recent 1-2 steps bucket (~last 4 trajectory turns prior to current tool turn)
    recent_turn_floor = max(0, current_turn_idx - 4)
    recent_pool = [
        n
        for n in hist_facts
        if int((n.get("source") or {}).get("turn_id") or -1) >= recent_turn_floor
        and int(n["id"]) not in set(selected_thinking)
    ]

    # Compute dense vectors once for new_facts + hist_facts
    t_emb0 = time.perf_counter()
    h_texts = [semantic_node_text(n) for n in hist_facts]
    all_vecs = _safe_embed(embedder, q_texts + h_texts, purpose="modular_edge_recall")
    embed_ms = (time.perf_counter() - t_emb0) * 1000.0
    if all_vecs is not None:
        q_vecs = all_vecs[: len(new_facts)]
        h_vecs = all_vecs[len(new_facts) :]
        cos_mat = q_vecs @ h_vecs.T if len(hist_facts) > 0 else np.zeros((len(new_facts), 0))
    else:
        cos_mat = None

    hist_idx_by_id = {int(n["id"]): idx for idx, n in enumerate(hist_facts)}
    h_toks = [_tokens(t) for t in h_texts]
    h_ents = [_entities(n) for n in hist_facts]
    h_nums = [_numbers(t) for t in h_texts]
    h_hosts = [node_source_host(n) for n in hist_facts]

    # Rank recent bucket by semantic+lexical relevance to current facts + confidence,
    # keeping independent external sites ahead of same-site echoes and strictly
    # excluding chunks from the exact same cached page/URL.
    indep_recent_scored: list[tuple[float, int]] = []
    same_site_diff_url_scored: list[tuple[float, int]] = []
    for rn in recent_pool:
        rid = int(rn["id"])
        hi = hist_idx_by_id[rid]
        if rn.get("role") == "tool" and all(are_same_cached_page(qn, rn) for qn in new_facts):
            continue
        is_same_site_all = (
            rn.get("role") == "tool"
            and bool(new_facts)
            and all(are_same_external_site(qn, rn) for qn in new_facts)
        )
        best_sim = 0.0
        for qi in range(len(new_facts)):
            lex_s, _ = _lexical_overlap_score(
                q_toks[qi], q_ents[qi], q_nums[qi], h_toks[hi], h_ents[hi], h_nums[hi]
            )
            cos_s = float(cos_mat[qi, hi]) if cos_mat is not None else 0.0
            s = cos_s + lex_s
            if s > best_sim:
                best_sim = s
        conf = float(rn.get("confidence") or 0.5)
        entry = (best_sim + 0.1 * conf, rid)
        if is_same_site_all:
            same_site_diff_url_scored.append(entry)
        else:
            indep_recent_scored.append(entry)
    indep_recent_scored.sort(reverse=True)
    same_site_diff_url_scored.sort(reverse=True)
    selected_recent = [rid for _s, rid in indep_recent_scored[: policy.tool_max_recent]]
    if len(selected_recent) < policy.tool_max_recent and same_site_diff_url_scored:
        # Allow at most 1 different-URL same-site recent anchor only when independent slots remain,
        # so same-org cross-report contradictions can still be spotted without crowding out cross-site anchors.
        selected_recent.append(same_site_diff_url_scored[0][1])

    already_selected = set(selected_thinking) | set(selected_recent)

    # 3. Cross-source historical anchor recall + GPU cross-encoder rerank
    # Stage A: per-fact preselection (excluding same-site echoes), followed by
    # priority-ordered top-1 sub-query coverage + global priority-weighted selection.
    per_fact_pre: list[list[tuple[float, int, float, bool]]] = []
    for qi, qn in enumerate(new_facts):
        qh = q_hosts[qi]
        q_prio = q_prios[qi]
        scored_h: list[tuple[float, int, float, bool]] = []
        for hi, hn in enumerate(hist_facts):
            hid = int(hn["id"])
            if hid in already_selected:
                continue
            # Strictly exclude same-site / same-source echoes from cross-source anchor pool
            if are_same_external_site(qn, hn) or (qh and h_hosts[hi] and qh == h_hosts[hi]):
                continue
            cos_v = float(cos_mat[qi, hi]) if cos_mat is not None else 0.0
            lex_v, lex_hit = _lexical_overlap_score(
                q_toks[qi], q_ents[qi], q_nums[qi], h_toks[hi], h_ents[hi], h_nums[hi]
            )
            if cos_mat is not None:
                # Quick pre-filter so completely orthogonal nodes do not waste rerank slots
                if cos_v < 0.25 and not lex_hit:
                    continue
                pre_score = (cos_v + lex_v) * q_prio * _anchor_boost(
                    hn, priority_anchor_ids=priority_ids
                )
            else:
                if not lex_hit:
                    continue
                pre_score = lex_v * q_prio * _anchor_boost(
                    hn, priority_anchor_ids=priority_ids
                )
            scored_h.append((pre_score, hid, cos_v, lex_hit))
        scored_h.sort(reverse=True)
        per_fact_pre.append(scored_h)

    # Precompute each historical candidate's strongest cross-site query match + multi-query hit count
    best_for_hid: dict[int, tuple[float, int, float, bool]] = {}
    hit_count_for_hid: Counter[int] = Counter()
    for qi, lst in enumerate(per_fact_pre):
        for pre_score, hid, cos_v, lex_hit in lst:
            hit_count_for_hid[hid] += 1
            prev = best_for_hid.get(hid)
            if prev is None or pre_score > prev[0]:
                best_for_hid[hid] = (pre_score, qi, cos_v, lex_hit)

    preselected: list[tuple[int, int, float, bool, float]] = []  # (qi, hid, cos, lex_hit, pre_score)
    seen_pre_hids: set[int] = set()
    # Pass 1: priority-ordered top-1 per active new fact with plausible match so distinct sub-queries
    # reach the reranker, always pairing `hid` with its strongest cross-site query `best_qi`.
    active_qis = sorted(
        [qi for qi, lst in enumerate(per_fact_pre) if lst],
        key=lambda qi: (-per_fact_pre[qi][0][0], qi),
    )
    for qi in active_qis:
        if len(preselected) >= eff_preselect:
            break
        for _pre_score, hid, cos_v, lex_hit in per_fact_pre[qi]:
            if cos_mat is not None and cos_v < 0.38 and not lex_hit:
                continue
            if hid not in seen_pre_hids:
                seen_pre_hids.add(hid)
                b_score, b_qi, b_cos, b_lh = best_for_hid[hid]
                hub_mult = 1.0 + 0.04 * min(hit_count_for_hid[hid] - 1, 3)
                preselected.append((b_qi, hid, b_cos, b_lh, b_score * hub_mult))
                break
    # Pass 2: fill all remaining preselect slots by global joint priority score
    if len(preselected) < eff_preselect:
        global_pre: list[tuple[float, int, int, float, bool]] = []
        for hid, (b_score, b_qi, b_cos, b_lh) in best_for_hid.items():
            if hid not in seen_pre_hids:
                hub_mult = 1.0 + 0.04 * min(hit_count_for_hid[hid] - 1, 3)
                global_pre.append((b_score * hub_mult, b_qi, hid, b_cos, b_lh))
        global_pre.sort(reverse=True)
        for adj_score, b_qi, hid, b_cos, b_lh in global_pre:
            if len(preselected) >= eff_preselect:
                break
            if hid in seen_pre_hids:
                continue
            seen_pre_hids.add(hid)
            preselected.append((b_qi, hid, b_cos, b_lh, adj_score))

    # Stage B: cross-encoder rerank (or dense/lexical fallback gate)
    t_rer0 = time.perf_counter()
    reranked_by_fact: dict[int, list[tuple[float, int, float]]] = defaultdict(list)
    used_reranker = False
    if preselected and reranker is not None:
        try:
            pairs = [
                (q_texts[qi], semantic_node_text(nodes_by_id[hid]))
                for qi, hid, _cos, _lh, _ps in preselected
            ]
            rscores = reranker.score_pairs(pairs)
            used_reranker = True
            for (qi, hid, _cos, _lh, _ps), rscore in zip(preselected, rscores):
                if rscore < policy.reranker_threshold:
                    continue
                hub_mult = 1.0 + 0.04 * min(hit_count_for_hid[hid] - 1, 3)
                final_score = (
                    rscore
                    * hub_mult
                    * _anchor_boost(nodes_by_id[hid], priority_anchor_ids=priority_ids)
                )
                reranked_by_fact[qi].append((final_score, hid, rscore))
        except Exception as exc:
            print(
                f"[warn] local reranker failed ({type(exc).__name__}: {exc}); falling back to hybrid dense/lexical gate",
                file=sys.stderr,
            )

    if preselected and not used_reranker:
        gate = policy.dense_fallback_threshold
        for qi, hid, cos_v, lex_hit, pre_score in preselected:
            if cos_mat is not None:
                if not (cos_v >= gate or (cos_v >= gate - 0.10 and lex_hit)):
                    continue
            elif not lex_hit:
                continue
            base_match = pre_score / max(q_prios[qi], 1e-6)
            reranked_by_fact[qi].append((base_match, hid, cos_v))
    rerank_ms = (time.perf_counter() - t_rer0) * 1000.0

    for qi in reranked_by_fact:
        reranked_by_fact[qi].sort(reverse=True)

    # Stage C: high-confidence top-1 sub-query guarantee + global priority competition
    extra_k_slots = max(0, eff_tool_max_cands - policy.tool_max_candidates)
    remaining_budget = max(0, eff_tool_max_cands - len(already_selected))
    recalled_cap = min(
        remaining_budget,
        policy.tool_max_recalled
        + extra_k_slots
        + (4 if (not selected_thinking and policy.tool_max_thinking > 0) else 0),
    )
    selected_recalled: list[int] = []
    host_counts: Counter[str] = Counter()
    for nid in already_selected:
        h = _host_bucket_key(nodes_by_id[nid])
        if h:
            host_counts[h] += 1

    selected_set = set(already_selected)
    # Pass 1: reserve at most 1 top anchor per new fact ONLY when its match is genuinely
    # strong (raw score >= high_conf_guarantee_threshold, or >= dense_fallback_threshold),
    # ordered by joint priority (match_score * new_node_priority).
    fact_order = sorted(
        reranked_by_fact.keys(),
        key=lambda qi: -(reranked_by_fact[qi][0][0] * q_prios[qi]),
    )
    guar_floor = (
        policy.high_conf_guarantee_threshold
        if used_reranker
        else policy.dense_fallback_threshold
    )
    for qi in fact_order:
        if len(selected_recalled) >= recalled_cap:
            break
        for final_sc, hid, raw_sc in reranked_by_fact[qi]:
            if raw_sc < guar_floor:
                break
            if hid in selected_set:
                continue
            h = _host_bucket_key(nodes_by_id[hid])
            if h and host_counts[h] >= policy.max_per_host:
                continue
            selected_recalled.append(hid)
            selected_set.add(hid)
            if h:
                host_counts[h] += 1
            break

    # Pass 2: allocate all remaining recalled slots globally by joint priority score
    # (final_score * new_node_priority) so high-confidence multi-anchor matches are never
    # crowded out by marginal 0.51 hits from low-priority peripheral snippets.
    if len(selected_recalled) < recalled_cap:
        best_post_by_hid: dict[int, float] = {}
        for qi, lst in reranked_by_fact.items():
            qp = q_prios[qi]
            for final_sc, hid, _raw_sc in lst:
                if hid not in selected_set:
                    joint_sc = final_sc * qp
                    if joint_sc > best_post_by_hid.get(hid, -1.0):
                        best_post_by_hid[hid] = joint_sc
        global_post = sorted(
            ((sc, hid) for hid, sc in best_post_by_hid.items()),
            reverse=True,
        )
        for _joint_sc, hid in global_post:
            if len(selected_recalled) >= recalled_cap:
                break
            if hid in selected_set:
                continue
            h = _host_bucket_key(nodes_by_id[hid])
            if h and host_counts[h] >= policy.max_per_host:
                continue
            selected_recalled.append(hid)
            selected_set.add(hid)
            if h:
                host_counts[h] += 1

    final_ids = (selected_thinking + selected_recent + selected_recalled)[
        :eff_tool_max_cands
    ]
    diagnostics = {
        "thinking_candidates": len(selected_thinking),
        "recent_candidates": len(selected_recent),
        "recalled_candidates": len(selected_recalled),
        "total_candidates": len(final_ids),
        "preselected_count": len(preselected),
        "effective_preselect_cap": eff_preselect,
        "effective_max_candidates": eff_tool_max_cands,
        "used_reranker": used_reranker,
        "embed_ms": round(embed_ms, 2),
        "rerank_ms": round(rerank_ms, 2),
        "total_recall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return final_ids, diagnostics


def build_assistant_candidate_pool(
    *,
    new_thinking: list[dict[str, Any]],
    active_nodes: list[dict[str, Any]],
    current_turn_idx: int,
    previous_tool_turn_idx: int | None,
    policy: ModularEdgePolicy,
    embedder: Any = None,
    reranker: LocalCrossEncoderReranker | None = None,
    priority_anchor_ids: set[int] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Build a unified multi-step candidate pool for assistant turns with thinking.

    Lifts the legacy single-layer constraint so high-level assistant conclusions
    can simultaneously link to previous tool-result facts and distant historical
    anchors or open tasks.
    """
    t0 = time.perf_counter()
    priority_ids = set(priority_anchor_ids or ())
    new_ids = {int(n["id"]) for n in new_thinking if isinstance(n.get("id"), int)}
    nodes_by_id = {
        int(n["id"]): n for n in active_nodes if isinstance(n.get("id"), int)
    }

    hist_non_user = [
        n
        for n in active_nodes
        if isinstance(n.get("id"), int)
        and int(n["id"]) not in new_ids
        and int((n.get("source") or {}).get("turn_id") or -1) < current_turn_idx
        and str(n.get("role") or "").strip().lower() != "user"
        and not _is_excluded_rule_dump(n)
        and (is_atomic_factual_node(n) or n.get("task_role") == "task")
    ]

    # Step 1 (no prior factual/task nodes yet): expose initial user ROOT nodes
    if not hist_non_user:
        root_ids = [
            int(n["id"])
            for n in active_nodes
            if isinstance(n.get("id"), int)
            and str(n.get("role") or "").strip().lower() == "user"
        ][: policy.assistant_max_candidates]
        return root_ids, {
            "prev_tool_candidates": 0,
            "recalled_candidates": len(root_ids),
            "root_fallback": True,
            "total_candidates": len(root_ids),
            "used_reranker": False,
            "total_recall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    q_texts = [semantic_node_text(n) for n in new_thinking]
    q_toks = [_tokens(t) for t in q_texts]
    q_ents = [_entities(n) for n in new_thinking]
    q_nums = [_numbers(t) for t in q_texts]
    q_prios = [
        _new_node_priority(new_thinking[i], q_ents[i], q_nums[i])
        for i in range(len(new_thinking))
    ]

    h_texts = [semantic_node_text(n) for n in hist_non_user]
    t_emb0 = time.perf_counter()
    all_vecs = _safe_embed(
        embedder, q_texts + h_texts, purpose="modular_assistant_edge_recall"
    )
    embed_ms = (time.perf_counter() - t_emb0) * 1000.0
    if all_vecs is not None:
        q_vecs = all_vecs[: len(new_thinking)]
        h_vecs = all_vecs[len(new_thinking) :]
        cos_mat = q_vecs @ h_vecs.T if hist_non_user else np.zeros((len(new_thinking), 0))
    else:
        cos_mat = None

    h_toks = [_tokens(t) for t in h_texts]
    h_ents = [_entities(n) for n in hist_non_user]
    h_nums = [_numbers(t) for t in h_texts]
    hist_idx_by_id = {int(n["id"]): idx for idx, n in enumerate(hist_non_user)}

    # 1. Previous tool-result turn atomic facts
    prev_tool_pool = [
        n
        for n in hist_non_user
        if previous_tool_turn_idx is not None
        and int((n.get("source") or {}).get("turn_id") or -1) == previous_tool_turn_idx
        and is_atomic_factual_node(n)
    ]
    prev_scored: list[tuple[float, int]] = []
    for pn in prev_tool_pool:
        pid = int(pn["id"])
        hi = hist_idx_by_id[pid]
        best_s = 0.0
        for qi in range(len(new_thinking)):
            lex_v, _ = _lexical_overlap_score(
                q_toks[qi], q_ents[qi], q_nums[qi], h_toks[hi], h_ents[hi], h_nums[hi]
            )
            cos_v = float(cos_mat[qi, hi]) if cos_mat is not None else 0.0
            best_s = max(best_s, (cos_v + lex_v) * q_prios[qi])
        prev_scored.append((best_s + 0.1 * float(pn.get("confidence") or 0.5), pid))
    prev_scored.sort(reverse=True)
    if policy.dynamic_candidate_caps and policy.assistant_max_prev_tool > 0:
        eff_prev_cap = min(
            max(policy.assistant_max_prev_tool, policy.assistant_dynamic_max_prev_tool),
            max(policy.assistant_max_prev_tool, len(prev_scored)),
        )
        eff_asst_preselect = min(
            max(policy.preselect_top_k, policy.preselect_max_cap),
            max(policy.preselect_top_k, 6 * len(new_thinking)),
        )
    else:
        eff_prev_cap = policy.assistant_max_prev_tool
        eff_asst_preselect = policy.preselect_top_k
    selected_prev = [pid for _s, pid in prev_scored[:eff_prev_cap]]
    selected_set = set(selected_prev)
    if policy.dynamic_candidate_caps:
        extra_prev = max(0, len(selected_prev) - policy.assistant_max_prev_tool)
        extra_think = max(0, len(new_thinking) - 4)
        eff_asst_max_cands = min(
            max(policy.assistant_max_candidates, policy.assistant_dynamic_max_candidates),
            policy.assistant_max_candidates + extra_prev + extra_think,
        )
    else:
        eff_asst_max_cands = policy.assistant_max_candidates

    # 2. Historical anchors & tasks across all earlier steps (preselect Top-K -> rerank -> gate)
    preselected: list[tuple[int, int, float, bool, float]] = []
    best_per_hist: list[tuple[float, int, int, float, bool]] = []
    for hi, hn in enumerate(hist_non_user):
        hid = int(hn["id"])
        if hid in selected_set:
            continue
        best_qi = 0
        best_pre = -1.0
        best_cos = 0.0
        best_lh = False
        for qi in range(len(new_thinking)):
            cos_v = float(cos_mat[qi, hi]) if cos_mat is not None else 0.0
            lex_v, lex_hit = _lexical_overlap_score(
                q_toks[qi], q_ents[qi], q_nums[qi], h_toks[hi], h_ents[hi], h_nums[hi]
            )
            sc = (
                (cos_v + lex_v)
                * q_prios[qi]
                * _anchor_boost(hn, priority_anchor_ids=priority_ids)
            )
            if sc > best_pre:
                best_pre = sc
                best_qi = qi
                best_cos = cos_v
                best_lh = lex_hit
        if cos_mat is not None:
            if best_cos < 0.25 and not best_lh and hid not in priority_ids:
                continue
        elif not best_lh and hid not in priority_ids:
            continue
        best_per_hist.append((best_pre, best_qi, hid, best_cos, best_lh))

    best_per_hist.sort(reverse=True)
    for pre_sc, qi, hid, cos_v, lh in best_per_hist[:eff_asst_preselect]:
        preselected.append((qi, hid, cos_v, lh, pre_sc))

    t_rer0 = time.perf_counter()
    reranked: list[tuple[float, int]] = []
    used_reranker = False
    if preselected and reranker is not None:
        try:
            pairs = [
                (q_texts[qi], semantic_node_text(nodes_by_id[hid]))
                for qi, hid, _cos, _lh, _ps in preselected
            ]
            rscores = reranker.score_pairs(pairs)
            used_reranker = True
            for (qi, hid, _cos, _lh, _ps), rscore in zip(preselected, rscores):
                # Allow slightly lower threshold (0.40) for explicit priority anchors/open tasks
                eff_thresh = (
                    max(0.35, policy.reranker_threshold - 0.10)
                    if hid in priority_ids or nodes_by_id[hid].get("task_role") == "task"
                    else policy.reranker_threshold
                )
                if rscore < eff_thresh:
                    continue
                reranked.append(
                    (
                        rscore
                        * q_prios[qi]
                        * _anchor_boost(nodes_by_id[hid], priority_anchor_ids=priority_ids),
                        hid,
                    )
                )
        except Exception as exc:
            print(
                f"[warn] local reranker failed on assistant turn ({type(exc).__name__}: {exc}); falling back",
                file=sys.stderr,
            )

    if preselected and not used_reranker:
        gate = policy.dense_fallback_threshold
        for _qi, hid, cos_v, lh, pre_sc in preselected:
            if cos_mat is not None:
                if not (
                    cos_v >= gate
                    or (cos_v >= gate - 0.10 and lh)
                    or (hid in priority_ids and cos_v >= gate - 0.15)
                ):
                    continue
            elif not lh and hid not in priority_ids:
                continue
            reranked.append((pre_sc, hid))
    rerank_ms = (time.perf_counter() - t_rer0) * 1000.0

    reranked.sort(reverse=True)
    rem = max(0, eff_asst_max_cands - len(selected_prev))
    selected_recalled: list[int] = []
    host_counts: Counter[str] = Counter()
    for nid in selected_prev:
        h = _host_bucket_key(nodes_by_id[nid])
        if h:
            host_counts[h] += 1
    for _sc, hid in reranked:
        if len(selected_recalled) >= rem:
            break
        if hid in selected_set:
            continue
        h = _host_bucket_key(nodes_by_id[hid])
        if h and host_counts[h] >= policy.max_per_host:
            continue
        selected_recalled.append(hid)
        selected_set.add(hid)
        if h:
            host_counts[h] += 1

    final_ids = (selected_prev + selected_recalled)[:eff_asst_max_cands]
    return final_ids, {
        "prev_tool_candidates": len(selected_prev),
        "recalled_candidates": len(selected_recalled),
        "root_fallback": False,
        "total_candidates": len(final_ids),
        "preselected_count": len(preselected),
        "effective_preselect_cap": eff_asst_preselect,
        "effective_max_candidates": eff_asst_max_cands,
        "used_reranker": used_reranker,
        "embed_ms": round(embed_ms, 2),
        "rerank_ms": round(rerank_ms, 2),
        "total_recall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Hard Sparsity & Cross-Source Endpoint Pruning
# ---------------------------------------------------------------------------


def enforce_sparse_edge_budget(
    relations: list[dict[str, Any]],
    *,
    new_ids: set[int],
    candidate_ids: set[int],
    nodes_by_id: dict[int, dict[str, Any]],
    policy: ModularEdgePolicy,
    is_tool_turn: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter endpoints and enforce hard per-node hub-sparsity caps.

    Rules enforced:
      - ``from_id`` must be in ``new_ids`` and not equal to ``to_id``.
      - ``to_id`` must be in ``candidate_ids`` (cross-turn), OR (on tool turns when
        ``allow_same_turn_cross_source`` is True) in ``new_ids`` with strictly
        different non-empty external hosts.
      - Per ``from_id`` budget: up to ``max_edges_per_new_node`` edges, plus up to
        ``extra_contradicts_per_new_node`` extra edges reserved exclusively for
        ``contradicts``. Pruning always retains contradictions first, then
        cross-source edges targeting higher-confidence anchors.
    """
    valid: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    dropped_endpoint = 0
    dropped_same_source_intra = 0
    dropped_same_site_supplements = 0
    dropped_budget = 0

    for rel in relations:
        u = rel.get("from_id")
        v = rel.get("to_id")
        rtype = str(rel.get("type") or "").strip().lower()
        if not (isinstance(u, int) and isinstance(v, int)) or u == v:
            dropped_endpoint += 1
            continue
        if u not in new_ids:
            # Normalize reversed cross-turn edges when model put candidate in `from`
            if v in new_ids and u in candidate_ids and rtype in {"supplements", "contradicts"}:
                u, v = v, u
                rel = {**rel, "from_id": u, "to_id": v}
            else:
                dropped_endpoint += 1
                continue
        if v in candidate_ids:
            if is_tool_turn and rtype == "supplements":
                nu, nv = nodes_by_id.get(u), nodes_by_id.get(v)
                if (
                    nu is not None
                    and nv is not None
                    and nu.get("role") == "tool"
                    and nv.get("role") == "tool"
                    and are_same_external_site(nu, nv)
                ):
                    dropped_same_site_supplements += 1
                    continue
        elif is_tool_turn and policy.allow_same_turn_cross_source and v in new_ids:
            nu, nv = nodes_by_id.get(u), nodes_by_id.get(v)
            if nu is None or nv is None or not are_independent_external_sources(nu, nv):
                dropped_same_source_intra += 1
                continue
        else:
            dropped_endpoint += 1
            continue
        key = (u, v, rtype)
        if key in seen:
            continue
        seen.add(key)
        valid.append(rel)

    by_from: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rel in valid:
        by_from[int(rel["from_id"])].append(rel)

    kept: list[dict[str, Any]] = []
    for u in sorted(by_from):
        rels_u = by_from[u]
        nu = nodes_by_id.get(u) or {}

        def _prio(rel: dict[str, Any]) -> tuple[int, int, float, int]:
            rtype = str(rel.get("type") or "")
            v = int(rel["to_id"])
            nv = nodes_by_id.get(v) or {}
            is_contra = 1 if rtype == "contradicts" else 0
            is_cross_src = 1 if (nu and nv and not _are_same_source(nu, nv)) else 0
            target_conf = float(nv.get("confidence") or 0.5)
            # Prefer higher-confidence anchor targets and deterministic tie-break
            return (is_contra, is_cross_src, target_conf, -v)

        rels_u.sort(key=_prio, reverse=True)
        contras = [r for r in rels_u if r.get("type") == "contradicts"]
        others = [r for r in rels_u if r.get("type") != "contradicts"]

        max_total = policy.max_edges_per_new_node + min(
            len(contras), policy.extra_contradicts_per_new_node
        )
        chosen: list[dict[str, Any]] = []
        # Always keep contradictions first up to max_total
        for r in contras:
            if len(chosen) < max_total:
                chosen.append(r)
            else:
                dropped_budget += 1
        # Fill remaining slots with non-contradiction edges up to max_edges_per_new_node
        non_contra_kept = 0
        for r in others:
            if len(chosen) < max_total and non_contra_kept < policy.max_edges_per_new_node:
                chosen.append(r)
                non_contra_kept += 1
            else:
                dropped_budget += 1
        kept.extend(chosen)

    stats = {
        "input_relations": len(relations),
        "kept_relations": len(kept),
        "dropped_endpoint": dropped_endpoint,
        "dropped_same_source_intra": dropped_same_source_intra,
        "dropped_same_site_supplements": dropped_same_site_supplements,
        "dropped_budget": dropped_budget,
    }
    return kept, stats
