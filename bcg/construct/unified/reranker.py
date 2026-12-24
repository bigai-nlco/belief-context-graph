"""Shared local cross-encoder for semantic graph linking."""
from __future__ import annotations

import math
import sys
import threading
import time
from typing import Any

# ---------------------------------------------------------------------------
# Process-wide GPU Cross-Encoder Reranker (Qwen3-Reranker or generic CrossEncoder)
# ---------------------------------------------------------------------------

_RERANKER_CACHE: dict[tuple[str, str, str], "LocalCrossEncoderReranker"] = {}
_RERANKER_CACHE_LOCK = threading.Lock()


_DEFAULT_RERANK_INSTRUCTION = (
    "Given a newly extracted research fact or reasoning claim, judge whether "
    "the historical fact addresses the same specific metric, entity, or causal "
    "proposition so they meaningfully corroborate, refine, depend on, or "
    "contradict each other."
)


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
