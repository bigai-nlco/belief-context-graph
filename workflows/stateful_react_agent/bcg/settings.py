"""Monotonic prefix settings and parsing of existing report profiles."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

CompactionTurns = int | Literal["all"]


def parse_bool_flag(value: object, *, name: str) -> bool:
    """Parse boolean config/env values strictly; never coerce integers like 1 or 0."""
    if type(value) is bool:
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


def parse_compaction_task_state_hops(value: object) -> int:
    """Parse Task-State graph expansion hops (0..10) for BCG Compaction."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is int and 0 <= value <= 10:
        return value
    raise ValueError("BCG_COMPACTION_TASK_STATE_HOPS must be an integer between 0 and 10")


def parse_compaction_turns(value: object) -> CompactionTurns:
    """Use the same explicit 'all' or positive count in YAML, env, CLI and run records."""
    if value == "all":
        return "all"
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is int and value > 0:
        return value
    raise ValueError("BCG_COMPACTION_TURNS must be a positive integer or 'all'")


@dataclass(frozen=True)
class BCGSettings:
    url: str = "http://127.0.0.1:8850"
    recent_turns: int = 2
    graph_chars: int = 6_600
    timeout: float = 120.0
    api_key: str = field(default="", repr=False)
    retrieval: str = "compaction"
    compaction_route: str = "prefix_graph"
    task_state_enabled: bool = True
    explicit_step_thought: bool = False
    input_limit_tokens: int = 0
    expose_recover_tool: bool = True
    task_contract_placement: str = "user"
    # Retained in report manifests and checkpoint identities.
    render_style: str = "v1"
    compaction_turns: CompactionTurns = 5
    compaction_task_state_filter: bool = False
    compaction_task_state_hops: int = 2
    graph_budget: None = None
    task_state_budget: None = None

    def __post_init__(self) -> None:
        if self.retrieval != "compaction" or self.compaction_route != "prefix_graph":
            raise ValueError("BCG requires retrieval=compaction and compaction_route=prefix_graph")

    @classmethod
    def from_react_agent(cls, agent: dict[str, Any]) -> BCGSettings:
        cfg = agent.get("bcg") or {}
        if not isinstance(cfg, dict):
            raise ValueError("agent.bcg must be a mapping")
        raw_tail = cfg.get("compaction_recent_turns", os.environ.get("BCG_COMPACTION_RECENT_TURNS", 0))
        return cls.from_agent({**agent, "bcg": {**cfg, "recent_turns": raw_tail}})

    @classmethod
    def from_agent(cls, agent: dict[str, Any]) -> BCGSettings:
        cfg = agent.get("bcg") or {}
        if not isinstance(cfg, dict):
            raise ValueError("agent.bcg must be a mapping")
        raw_route = str(
            cfg.get("compaction_route", os.environ.get("BCG_COMPACTION_ROUTE", "prefix_graph"))
        ).strip().lower()
        raw_expose_recover = cfg.get(
            "expose_recover_tool",
            os.environ.get("BCG_EXPOSE_RECOVER_TOOL", True),
        )
        value = cls(
            url=str(cfg.get("url") or os.environ.get("BCG_GRAPH_URL") or cls.url).rstrip("/"),
            recent_turns=int(cfg.get("recent_turns", os.environ.get("BCG_RECENT_TURNS", 2))),
            graph_chars=int(cfg.get("graph_chars", os.environ.get("BCG_GRAPH_CHARS", 6_600))),
            timeout=float(cfg.get("timeout", os.environ.get("BCG_GRAPH_TIMEOUT", 120))),
            api_key=str(cfg.get("api_key") or os.environ.get("BCG_GRAPH_API_KEY") or ""),
            compaction_turns=parse_compaction_turns(cfg.get("compaction_turns", os.environ.get("BCG_COMPACTION_TURNS", 5))),
            compaction_task_state_filter=parse_bool_flag(
                cfg.get("compaction_task_state_filter", os.environ.get("BCG_COMPACTION_TASK_STATE_FILTER", False)),
                name="BCG_COMPACTION_TASK_STATE_FILTER",
            ),
            compaction_task_state_hops=parse_compaction_task_state_hops(
                cfg.get("compaction_task_state_hops", os.environ.get("BCG_COMPACTION_TASK_STATE_HOPS", 2)),
            ),
            compaction_route=raw_route,
            explicit_step_thought=parse_bool_flag(
                cfg.get("explicit_step_thought", os.environ.get("BCG_EXPLICIT_STEP_THOUGHT", False)),
                name="BCG_EXPLICIT_STEP_THOUGHT",
            ),
            input_limit_tokens=int(cfg.get("input_limit_tokens") or agent.get("max_input_tokens") or 0),
            expose_recover_tool=parse_bool_flag(
                raw_expose_recover,
                name="BCG_EXPOSE_RECOVER_TOOL",
            ),
            task_contract_placement=str(
                cfg.get("task_contract_placement", os.environ.get("BCG_TASK_CONTRACT_PLACEMENT", "user"))
            ).strip().lower(),
        )
        url = urlsplit(value.url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "BCG_GRAPH_URL must be an http(s) server URL without credentials/query"
            )
        if value.recent_turns < 0:
            raise ValueError("BCG_RECENT_TURNS must be non-negative")
        if not math.isfinite(value.timeout) or value.timeout <= 0:
            raise ValueError("BCG_GRAPH_TIMEOUT must be positive")
        if value.task_contract_placement not in {"system", "user"}:
            raise ValueError("BCG_TASK_CONTRACT_PLACEMENT must be system or user")
        return value
