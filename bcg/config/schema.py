"""Pydantic schema for the unified BCG YAML configuration.

The schema validates YAML-parsed dictionaries; defaults live exclusively in
``bcg/config/defaults.yaml``, so the schema itself must not re-declare
behavioral defaults (Pydantic fields here carry no default except where a
value is structurally required).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

SCHEMA_VERSION = 1
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class _ForbidExtra(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServerSettings(_ForbidExtra):
    host: str
    port: int = Field(ge=1, le=65535)


class PricingSettings(_ForbidExtra):
    input_per_1k: float
    output_per_1k: float


class ModelEntry(_ForbidExtra):
    """One model routing entry (chat model or embedding backend).

    ``api_key_env`` names an environment variable that holds the secret;
    inline secrets must never be written to configuration files.
    """

    api_key_env: str | None = None
    base_url: str | None = None
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    reasoning_effort: ReasoningEffort | None = None
    temperature: float | None = None
    top_p: float | None = None
    pricing: PricingSettings | None = None
    provider: str | None = None
    device: str | None = None
    dtype: str | None = None
    batch_size: int | None = Field(default=None, ge=1)
    max_length: int | None = Field(default=None, ge=1)
    trust_remote_code: bool | None = None
    input_prefix: str | None = None
    model_kwargs: dict[str, Any] | None = None


class EdgeGenerationSettings(_ForbidExtra):
    reranker_model: str | None = None
    reranker_device: str | None = None
    reranker_dtype: str | None = None
    reranker_batch_size: int | None = Field(default=None, ge=1)


class ToolResultSettings(_ForbidExtra):
    reasoning_effort: ReasoningEffort | None = None


class RelationPropagationSettings(_ForbidExtra):
    default_relation_weight: float | None = None
    input_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    min_confidence_delta: float | None = Field(default=None, ge=0.0)
    max_iterations: int | None = Field(default=None, ge=1)
    supplements_weight_factor: float | None = Field(default=None, ge=0.0, le=3.0)
    contradicts_weight_factor: float | None = Field(default=None, ge=0.0, le=3.0)
    independent_supplements_cap: int | None = Field(default=None, ge=1, le=5)
    corroboration_mode: Literal["legacy", "bayesian_multisource"] | None = None


class ConfidenceSettings(_ForbidExtra):
    initial_method: str | None = None
    evidence_method: str | None = None
    source_weight: float | None = None
    stance_weight: float | None = None
    default_source_reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    default_stance_quality: float | None = Field(default=None, ge=0.0, le=1.0)
    source_reliability: dict[str, float] | None = None
    stance_quality: dict[str, float] | None = None
    evidence_log_odds_weight: float | None = Field(default=None, ge=0.0)
    source_coefficients: dict[str, float] | None = None
    source_domains: dict[str, list[str]] | None = None
    relation_propagation: RelationPropagationSettings | None = None

    @model_validator(mode="after")
    def _check_unified_policy(self) -> ConfidenceSettings:
        for field in ("stance_quality", "source_reliability", "source_coefficients"):
            values = getattr(self, field) or {}
            if any(not 0.0 <= value <= 1.0 for value in values.values()):
                raise ValueError(f"confidence.{field} values must be between 0 and 1")
        return self


class TaskStateOrganizerSettings(_ForbidExtra):
    enabled: StrictBool = True
    min_turns: int = Field(default=4, ge=1)
    interval_turns: int = Field(default=4, ge=1)
    max_output_tokens: int = Field(default=12288, ge=256)
    reasoning_effort: ReasoningEffort | None = None
    wakeup_mode: Literal["budget_zone", "periodic"] = "budget_zone"
    agent_max_output_tokens: int = Field(default=8192, ge=256)
    proactive_recheck_turns: int = Field(default=2, ge=1)
    catchup_debt_steps: int = Field(default=6, ge=1)
    write_lock_catchup_prefix_ratio: float = Field(default=0.70, ge=0, le=1)
    memory_control: StrictBool = True
    context_limit_tokens: int = Field(default=0, ge=0)
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = None


class TaskStateSettings(_ForbidExtra):
    enabled: StrictBool
    organizer: TaskStateOrganizerSettings | None = None


class PipelineSettings(_ForbidExtra):
    engine: Literal["belief_v2"] = "belief_v2"
    edge_generation: EdgeGenerationSettings | None = None
    tool_results: ToolResultSettings | None = None
    confidence: ConfidenceSettings | None = None
    task_state: TaskStateSettings | None = None


class RunnerSettings(_ForbidExtra):
    """SDK-side run defaults (BCGRunner/RunOptions)."""

    evidence_mode: Literal["sentence", "excerpt", "chunk"]
    incremental_merge: bool
    incremental_merge_threshold: float = Field(ge=0.0, le=1.0)
    verify_merge: bool
    context_chars: int = Field(ge=0)
    io_context_chars: int = Field(ge=0)
    min_content_len: int = Field(ge=0)


class BCGSettings(_ForbidExtra):
    """Top-level unified configuration."""

    schema_version: int
    backend: Literal["unified"]
    model_key: str = Field(min_length=1)
    embedding_key: str = Field(min_length=1)
    server: ServerSettings
    models: dict[str, ModelEntry]
    pipeline: PipelineSettings
    runner: RunnerSettings

    @model_validator(mode="after")
    def _check_version(self) -> BCGSettings:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {self.schema_version}; "
                f"this version of BCG expects {SCHEMA_VERSION}"
            )
        return self


__all__ = [
    "SCHEMA_VERSION",
    "BCGSettings",
]
