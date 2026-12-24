"""Batch and async SDK drivers for the same graph builder as the HTTP service."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

from bcg.core.contracts import (
    BeliefGraphRunPaths,
    BeliefGraphRunResult,
    RunOptions,
)
from bcg.core.pipeline import BeliefGraphPipelineBase

from .._shared.loaders import iter_items, load_input_file, sanitize_name, select_items
from .llm import (
    USAGE,
    load_belief_graph_config,
    load_config,
    load_embedding_config,
    make_client,
    make_embedder,
    resolve_reasoning_effort,
)
from .._shared.writers import ArtifactWriter
from .graph_builder import BeliefGraphBuilder
from .options import GraphBuildSettings


def run_item(
    item: dict[str, Any],
    *,
    client,
    model: str,
    out_dir: Path,
    options: GraphBuildSettings,
    embedder=None,
    max_tokens: int | None = None,
    pricing: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the belief graph for ONE normalised item."""
    builder = BeliefGraphBuilder(
        client=client,
        model=model,
        item_id=item["item_id"],
        item_meta=item.get("meta"),
        out_dir=out_dir,
        options=options,
        embedder=embedder,
        max_tokens=max_tokens,
    )
    for turn in item["turns"]:
        builder.ingest_turn(
            turn["role"],
            turn["content"],
            date=turn.get("date"),
            has_answer=turn.get("has_answer"),
            turn_meta=turn,
        )
    meta: dict[str, Any] = {"order_sorted": item.get("order_sorted", False)}
    if extra_meta:
        meta.update(extra_meta)
    result = builder.finalize(extra_meta=meta, pricing=pricing)
    ArtifactWriter(out_dir).write_json("result.json", result)
    return result


def run_input(
    input_path: str,
    config_path: str,
    output_dir: Path,
    *,
    model_key: str | None = None,
    embedding_key: str = "embedding",
    options: GraphBuildSettings | None = None,
    item_selector: str | None = None,
    keep_order: bool = False,
) -> None:
    options = options or GraphBuildSettings()
    data = load_input_file(input_path)

    cfg = load_config(config_path, model_key=model_key)
    bg_cfg = load_belief_graph_config(config_path, model_key=model_key)
    if bg_cfg or cfg.get("reasoning_effort") is not None:
        options = copy.deepcopy(options)
    if bg_cfg:
        options.apply_belief_graph_config(bg_cfg)
    if cfg.get("reasoning_effort") is not None:
        options.reasoning_effort = str(cfg["reasoning_effort"])
    client = make_client(cfg)
    model = cfg.get("model") or cfg.get("model_name") or "gpt-4o-mini"
    max_tokens = cfg.get("max_tokens")
    pricing = cfg.get("pricing")

    masked = cfg.get("api_key", "") or ""
    masked = (masked[:6] + "…" + masked[-3:]) if len(masked) > 10 else "***"
    effective_reasoning = resolve_reasoning_effort(model, options.reasoning_effort)
    print(
        f"[info] model={model}  base_url={cfg['base_url']}  api_key={masked}"
        f"  reasoning_effort={effective_reasoning}"
        + (f"  max_tokens={max_tokens}" if max_tokens else "")
    )
    print(f"[info] stance/entities model={model}  metadata_source=graph_model")

    emb_cfg = load_embedding_config(config_path, embedding_key=embedding_key)
    embedder = None
    if emb_cfg is not None:
        embedder = make_embedder(emb_cfg)
        if emb_cfg.get("provider") == "local":
            print(
                f"[info] embedding provider=local  model={emb_cfg['model']}  "
                f"(weights load lazily on first use)"
            )
        else:
            print(
                f"[info] embedding model={emb_cfg['model']}  base_url={emb_cfg['base_url']}"
            )
    else:
        print(
            f"[warn] no {embedding_key!r} entry in {config_path} — historical recall will use lexical scores",
            file=sys.stderr,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    items = select_items(iter_items(data, keep_order=keep_order), item_selector)
    print(f"[info] {len(items)} item(s) to process")
    for item in items:
        sub = output_dir / sanitize_name(item["item_id"])
        print(f"\n=== item {item['item_id']} -> {sub} ===")
        USAGE.reset()
        if embedder is not None:
            embedder.clear_cache()
        run_item(
            item,
            client=client,
            model=model,
            out_dir=sub,
            options=options,
            embedder=embedder,
            max_tokens=max_tokens,
            pricing=pricing,
            extra_meta={"input_path": input_path},
        )

    print("\n[done]")


class BeliefGraphOptions(RunOptions):
    """Public SDK options mapped onto :class:`GraphBuildSettings`."""

    def to_stream_options(self) -> GraphBuildSettings:
        return GraphBuildSettings()

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.to_stream_options().to_dict(),
            "io_context_chars": self.io_context_chars,
        }


class BeliefGraphPipeline(BeliefGraphPipelineBase):
    """Async SDK entry point for the canonical streaming engine."""

    options_type = BeliefGraphOptions


__all__ = [
    "BeliefGraphOptions",
    "BeliefGraphPipeline",
    "BeliefGraphRunPaths",
    "BeliefGraphRunResult",
    "run_input",
    "run_item",
]
