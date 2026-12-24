"""Server bind options."""

from __future__ import annotations

import argparse
from typing import Any

from bcg.config import defaults_dict


def _server_defaults() -> dict:
    server = defaults_dict().get("server") or {}
    return {
        "host": server.get("host", "127.0.0.1"),
        "port": server.get("port", 8848),
    }


def add_server_options(
    parser: argparse.ArgumentParser,
    settings: Any | None = None,
) -> None:
    """Add server bind options sourced from the unified defaults."""

    defaults = settings.model_dump() if settings is not None else _server_defaults()
    parser.add_argument(
        "--host",
        default=defaults["host"],
        help=f"Interface to bind to (default: {defaults['host']}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=defaults["port"],
        help=f"TCP port to bind to (default: {defaults['port']}).",
    )


__all__ = ["add_server_options"]
