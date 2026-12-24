#!/usr/bin/env python3
"""Build a prefix belief graph from a trajectory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bcg.apps.cli_help import RichArgumentParser
from bcg.config.runtime import RuntimeConfig, resolve_runtime_config
from bcg.construct.dispatch import DEFAULT_BACKEND, split_backend_args


def _bootstrap_env() -> None:
    """Load the project root .env explicitly (import no longer does this)."""
    from bcg.core.env import load_project_env

    load_project_env()


def _add_common_args(p: argparse.ArgumentParser, runtime: RuntimeConfig) -> None:
    settings = runtime.settings
    p.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input JSON/TXT (a trajectory, or multi-session QA items).",
    )
    p.add_argument(
        "--config",
        "-c",
        default=runtime.config_path,
        help="Model config path (nested by model name; reserved key "
        "'embedding' holds the embedding endpoint).",
    )
    p.add_argument(
        "--output-dir",
        "-o",
        default="outputs",
        help="Output root; each item gets its own subdirectory.",
    )
    p.add_argument(
        "--model-key",
        default=settings.model_key,
        help="Which chat-model entry of the config to use "
        f"(default: {settings.model_key}).",
    )
    p.add_argument(
        "--embedding-key",
        default=settings.embedding_key,
        help="Which config entry holds the embedding endpoint.",
    )
    p.add_argument(
        "--item", default=None, help="Process only this item (id or 0-based index)."
    )
    p.add_argument(
        "--keep-order",
        default=False,
        action="store_true",
        help="For multi-session inputs, do NOT sort sessions by date when "
        "flattening; keep the input array order.",
    )


def _run_unified(argv: list[str]) -> None:
    from bcg.construct.unified.pipeline import run_input
    from bcg.construct.unified.options import GraphBuildSettings

    runtime = resolve_runtime_config(argv)
    p = argparse.ArgumentParser(
        prog="bcg/apps/run.py unified",
        description="construct_beliefs v3 streaming pipeline driver (unified backend: "
        "one general-purpose graph LLM).",
    )
    _add_common_args(p, runtime)


    args = p.parse_args(argv)

    options = GraphBuildSettings()

    run_input(
        args.input,
        args.config,
        Path(args.output_dir),
        model_key=args.model_key,
        embedding_key=args.embedding_key,
        options=options,
        item_selector=args.item,
        keep_order=args.keep_order,
    )


_BACKENDS = {"unified": _run_unified}


def main(argv: list[str] | None = None) -> None:
    _bootstrap_env()
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv or argv[0] in ("-h", "--help"):
        parser = RichArgumentParser(
            prog="bcg construct run",
            description="construct_beliefs v3 streaming pipeline driver "
            "(builds belief graphs from a trajectory or dataset).",
            epilog="Run 'bcg construct run <backend> --help' for a backend's "
            "full option list. If omitted, the backend defaults to "
            f"{DEFAULT_BACKEND!r} for compatibility.",
        )
        parser.add_argument(
            "backend",
            choices=list(_BACKENDS),
            nargs="?",
            default=DEFAULT_BACKEND,
            help=f"Which construct backend to use (default: {DEFAULT_BACKEND}).",
        )
        parser.print_help()
        raise SystemExit(0)

    try:
        runtime_argv = argv[1:] if argv and argv[0] in _BACKENDS else argv
        runtime = resolve_runtime_config(runtime_argv)
        backend, rest = split_backend_args(
            argv,
            backends=_BACKENDS,
            default=runtime.settings.backend,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    _BACKENDS[backend](rest)


if __name__ == "__main__":
    main()


__all__ = [
    "main",
]
