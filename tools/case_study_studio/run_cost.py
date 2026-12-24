"""USD for recorded model calls. No network or billing requests on page loads."""
from __future__ import annotations

import math

# Studio's LiteLLM /model/info, standard tier, 2026-12-02.
# USD per million: ordinary input, cached read, cache write, output.
PRICES = {
    "gpt-6-luna": ((.10, .01, .125, .50), (.20, .02, .25, .75)),
    "gpt-6-sol": ((2., .20, 2.50, 10.), (4., .40, 5., 15.)),
}


def amount(reported=0., estimated=0., priced=0, missing=0, estimates=0):
    return dict(reported_usd=reported, estimated_usd=estimated, priced_calls=priced,
                unpriced_calls=missing, estimated_calls=estimates)


def combine(parts):
    out = amount()
    for part in parts:
        if part:
            for k in out:
                out[k] += part[k]
    return out


def _number(d, *keys):
    for key in keys:
        n = d.get(key)
        if type(n) in (int, float) and n >= 0 and math.isfinite(n):
            return n
    return None


def usage_cost(usage, model, calls=1):
    """Grouped token counts are never mistaken for a single long-context call."""
    if calls <= 0:
        return amount()
    usd = _number(usage, "cost", "total_cost", "cost_usd")
    if usd is not None:
        return amount(reported=usd, priced=calls)
    model = str(usage.get("model") or model or "").strip().lower()
    model = model.removesuffix(" (litellm)").removesuffix(" (local vllm)")
    if model == "qwen3.5-9b":  # Studio's local vLLM, no external API charge.
        return amount(priced=calls)
    ins = _number(usage, "input_tokens", "prompt_tokens", "promptTokenCount")
    outs = _number(usage, "output_tokens", "completion_tokens", "candidatesTokenCount")
    if model not in PRICES or ins is None or outs is None or (calls > 1 and ins > 272_000):
        return amount(missing=calls)
    details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    read = _number(usage, "cache_read_tokens", "cached_tokens")
    write = _number(usage, "cache_write_tokens", "cache_creation_tokens")
    read = (_number(details, "cached_tokens") or 0) if read is None else read
    write = (_number(details, "cache_write_tokens", "cache_creation_tokens") or 0) if write is None else write
    if read + write > ins:
        return amount(missing=calls)
    i, r, w, o = PRICES[model][int(ins > 272_000)]
    return amount(estimated=((ins-read-write)*i + read*r + write*w + outs*o)/1e6,
                  priced=calls, estimates=calls)


def graph_cost(snapshot, model, tsg_model=None, classifier=None):
    """One *cumulative* snapshot. by_label can distinguish Graph, TSG and Decisions."""
    data = snapshot.get("cost") or {}
    if data.get("currency", "USD") != "USD":
        return amount(missing=(snapshot.get("llm_totals") or {}).get("n_calls") or 1)
    known = int(data.get("reported_calls") or 0)
    estimated = int(data.get("estimated_calls") or 0)
    if (known or estimated) and (data.get("complete") or estimated):
        return amount(data.get("provider_reported") or 0, data.get("estimated") or 0,
                      known+estimated, int(data.get("unpriced_calls") or 0), estimated)
    parts = []
    for label, usage in (snapshot.get("by_label") or {}).items():
        if label == "embedding" or label.startswith("embedding:"):
            continue
        calls = usage.get("n_calls") or 0
        billed = usage.get("cost_reported_calls") or 0
        if billed:
            # No way to separate the tokens of unpriced calls in this label.
            parts.append(amount(reported=usage.get("total_cost") or 0, priced=billed, missing=calls-billed))
        else:
            target = (tsg_model or model) if "task_state_organizer" in label else (
                classifier if ".decisions:" in label else model)
            # by_label initializes total_cost to 0 even if no call reported a cost.
            parts.append(usage_cost({k: usage.get(k) for k in ("input_tokens", "output_tokens")}, target, calls))
    if parts:
        return combine(parts)
    if known:
        return amount(reported=data.get("provider_reported") or 0, priced=known,
                      missing=int(data.get("unpriced_calls") or 0))
    totals = snapshot.get("llm_totals") or {}
    return usage_cost(totals, model, totals.get("n_calls", 1)) if totals else amount()
