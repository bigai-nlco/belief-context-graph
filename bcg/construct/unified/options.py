"""Configuration of the prefix graph builder and its task organizer."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from . import llm

DEFAULT_ORGANIZER_CONFIG: dict[str, Any] = {
    "enabled": True,
    "min_turns": 4,
    "interval_turns": 4,
    "max_output_tokens": 12288,
    "reasoning_effort": None,
    "wakeup_mode": "budget_zone",
    "agent_max_output_tokens": 8192,
    "proactive_recheck_turns": 2,
    "catchup_debt_steps": 6,
    "memory_control": True,
    "context_limit_tokens": 0,
}

def normalize_organizer_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULT_ORGANIZER_CONFIG)
    if not isinstance(raw, dict):
        return cfg
    if "enabled" in raw:
        if type(raw["enabled"]) is not bool:
            raise ValueError("pipeline.task_state.organizer.enabled must be a boolean")
        cfg["enabled"] = raw["enabled"]
    if raw.get("min_turns") is not None:
        cfg["min_turns"] = max(1, int(raw["min_turns"]))
    if raw.get("interval_turns") is not None:
        cfg["interval_turns"] = max(1, int(raw["interval_turns"]))
    if raw.get("max_output_tokens") is not None:
        cfg["max_output_tokens"] = max(256, int(raw["max_output_tokens"]))
    if raw.get("reasoning_effort") is not None:
        cfg["reasoning_effort"] = llm.resolve_reasoning_effort("", str(raw["reasoning_effort"]))
    if "memory_control" in raw:
        if type(raw["memory_control"]) is not bool:
            raise ValueError("pipeline.task_state.organizer.memory_control must be a boolean")
        cfg["memory_control"] = raw["memory_control"]
    if raw.get("context_limit_tokens") is not None:
        cfg["context_limit_tokens"] = max(0, int(raw["context_limit_tokens"]))
    if raw.get("wakeup_mode") is not None:
        wmode = str(raw["wakeup_mode"]).strip().lower()
        if wmode not in {"budget_zone", "periodic"}:
            raise ValueError("pipeline.task_state.organizer.wakeup_mode must be 'budget_zone' or 'periodic'")
        cfg["wakeup_mode"] = wmode
    if raw.get("agent_max_output_tokens") is not None:
        cfg["agent_max_output_tokens"] = max(256, int(raw["agent_max_output_tokens"]))
    if raw.get("proactive_recheck_turns") is not None:
        cfg["proactive_recheck_turns"] = max(1, int(raw["proactive_recheck_turns"]))
    if raw.get("catchup_debt_steps") is not None:
        cfg["catchup_debt_steps"] = max(1, int(raw["catchup_debt_steps"]))
    # Existing checkpoints retain this diagnostic even though readiness never locks folding.
    if raw.get("write_lock_catchup_prefix_ratio") is not None:
        cfg["write_lock_catchup_prefix_ratio"] = float(raw["write_lock_catchup_prefix_ratio"])
    for key in ("model", "base_url", "api_key_env"):
        if isinstance(raw.get(key), str) and raw[key].strip():
            cfg[key] = raw[key].strip()
    if raw.get("max_tokens") is not None:
        cfg["max_tokens"] = max(1, int(raw["max_tokens"]))
    if raw.get("temperature") is not None:
        cfg["temperature"] = float(raw["temperature"])
    return cfg


def resolve_organizer_endpoint(
    organizer_cfg: dict[str, Any],
    *,
    fallback_client: Any,
    fallback_model: str,
    fallback_max_tokens: int | None,
    cached_client: Any = None,
) -> tuple[Any, str, int | None, Any]:
    """Return `(client, model, max_tokens, client_to_cache)` for the TSG organizer."""
    custom_url = organizer_cfg.get("base_url")
    custom_model = organizer_cfg.get("model")
    if not custom_url or not custom_model:
        return (
            fallback_client,
            custom_model or fallback_model,
            organizer_cfg.get("max_tokens", fallback_max_tokens),
            cached_client,
        )
    if cached_client is None and fallback_client is not None:
        route_cfg: dict[str, Any] = {
            "base_url": custom_url,
            "model": custom_model,
        }
        if organizer_cfg.get("api_key_env"):
            route_cfg["api_key_env"] = organizer_cfg["api_key_env"]
        if organizer_cfg.get("temperature") is not None:
            route_cfg["temperature"] = organizer_cfg["temperature"]
        llm._resolve_config_api_key(
            route_cfg,
            default_env="OPENAI_API_KEY",
            config_path="pipeline.task_state.organizer",
        )
        cached_client = llm.make_client(route_cfg)
    return (
        cached_client if cached_client is not None else fallback_client,
        custom_model,
        organizer_cfg.get("max_tokens", fallback_max_tokens),
        cached_client,
    )


@dataclass
class GraphBuildSettings:
    """Builder settings. The engine name is also part of the snapshot protocol."""

    engine: str = "belief_v2"
    task_state_enabled: bool = True
    task_state_organizer: dict[str, Any] = field(default_factory=lambda: normalize_organizer_config(None))
    edge_generation: dict[str, Any] = field(default_factory=dict)
    tool_result_reasoning_effort: str | None = None
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        self._check_engine(self.engine)

    @staticmethod
    def _check_engine(engine: str) -> None:
        if engine != "belief_v2":
            raise ValueError(f"Unsupported BCG engine {engine!r}, expected 'belief_v2'")

    def apply_belief_graph_config(self, cfg: dict[str, Any] | None) -> None:
        if not isinstance(cfg, dict):
            return
        self._check_engine(cfg.get("engine") or self.engine)
        task_cfg = cfg.get("task_state") or {}
        if "enabled" in task_cfg:
            if type(task_cfg["enabled"]) is not bool:
                raise ValueError("pipeline.task_state.enabled must be a boolean")
            self.task_state_enabled = task_cfg["enabled"]
        if task_cfg.get("organizer") is not None:
            self.task_state_organizer = normalize_organizer_config(task_cfg["organizer"])
        for key, value in (cfg.get("edge_generation") or {}).items():
            if key.startswith("reranker_") and value is not None:
                self.edge_generation[key] = value
        effort = (cfg.get("tool_results") or {}).get("reasoning_effort")
        if effort:
            self.tool_result_reasoning_effort = str(effort)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
