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


class ExtractorSettings(_ForbidExtra):
    enabled: bool | None = None
    provider: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_concurrency: int | None = Field(default=None, ge=1)
    request_timeout: float | None = Field(default=None, ge=0)
    retries: int | None = Field(default=None, ge=0)
    context_scope: str | None = None
    reasoning_effort: ReasoningEffort | None = None
    include_turn_content: bool | None = None
    require_excerpt: bool | None = None
    dynamic_node_cap: bool | None = None
    node_cap_unit: str | None = None
    node_cap_ratio: float | None = None
    node_cap_min: int | None = None
    node_cap_max: int | None = None


class StanceLabel(_ForbidExtra):
    description: str


class StanceSettings(_ForbidExtra):
    enabled: bool | None = None
    model_path: str | None = None
    device: str | None = None
    dtype: str | None = None
    batch_size: int | None = Field(default=None, ge=1)
    max_length: int | None = Field(default=None, ge=1)
    dynamic_batching: bool | None = None
    dynamic_batch_wait_ms: int | None = Field(default=None, ge=0)
    dynamic_batch_max_texts: int | None = Field(default=None, ge=1)
    local_files_only: bool | None = None
    hypothesis_template: str | None = None
    labels: dict[str, StanceLabel] | None = None


class EdgeGenerationSettings(_ForbidExtra):
    enabled: bool | None = None
    provider: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    retries: int | None = Field(default=None, ge=0)
    reasoning_effort: ReasoningEffort | None = None
    fail_on_error: bool | None = None
    search_previous_turns: bool | None = None
    max_previous_windows: int | None = Field(default=None, ge=0)
    # Modular multi-subgraph cross-source anchor edge building settings.
    strategy: Literal["legacy", "modular_rerank"] | None = None
    preselect_top_k: int | None = Field(default=None, ge=4)
    tool_max_candidates: int | None = Field(default=None, ge=4)
    tool_max_thinking: int | None = Field(default=None, ge=0)
    tool_max_recent: int | None = Field(default=None, ge=0)
    tool_max_recalled: int | None = Field(default=None, ge=0)
    max_per_host: int | None = Field(default=None, ge=1)
    allow_same_turn_cross_source: bool | None = None
    assistant_max_candidates: int | None = Field(default=None, ge=4)
    assistant_max_prev_tool: int | None = Field(default=None, ge=0)
    skip_no_thinking_assistant: bool | None = None
    max_edges_per_new_node: int | None = Field(default=None, ge=1)
    extra_contradicts_per_new_node: int | None = Field(default=None, ge=0)
    reranker_model: str | None = None
    reranker_device: str | None = None
    reranker_dtype: str | None = None
    reranker_batch_size: int | None = Field(default=None, ge=1)
    reranker_max_length: int | None = Field(default=None, ge=128)
    reranker_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    dense_fallback_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    dynamic_candidate_caps: bool | None = None
    preselect_max_cap: int | None = Field(default=None, ge=8)
    tool_dynamic_max_candidates: int | None = Field(default=None, ge=8)
    assistant_dynamic_max_candidates: int | None = Field(default=None, ge=8)
    assistant_dynamic_max_prev_tool: int | None = Field(default=None, ge=0)
    high_conf_guarantee_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class RuntimeSettings(_ForbidExtra):
    evidence_mode: Literal["sentence", "excerpt", "chunk"]
    context_chars: int = Field(ge=0)
    extraction_history_turns: int = Field(ge=0)
    min_content_len: int = Field(ge=0)


class ToolResultSettings(_ForbidExtra):
    max_search_results: int = Field(default=10, ge=1)
    max_snippet_chars: int = Field(default=240, ge=40)
    semantic_extraction: bool = True
    max_facts: int = Field(default=5, ge=1)
    max_semantic_calls: int = Field(default=250, ge=0)
    # Reading-tool bodies (default web_fetch / read_source / find_in_source;
    # override with body_tools) have their own quota; 0 keeps the rule node.
    max_body_calls: int = Field(default=0, ge=0)
    body_chars: int = Field(default=20000, ge=1000)
    body_max_facts: int = Field(default=10, ge=1)
    body_tools: list[str] | None = None
    reasoning_effort: ReasoningEffort | None = None


class IncrementalMergeSettings(_ForbidExtra):
    enabled: bool
    threshold: float = Field(ge=0.0, le=1.0)
    keep_newest_text: bool


class EntitySettings(_ForbidExtra):
    method: str | None = None
    spacy_model: str | None = None
    huggingface_model: str | None = None
    device: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    merge_overlapping: bool | None = None
    include_standard_types: bool | None = None
    fallback_methods: list[str] | None = None
    patterns: list[Any] | None = None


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


class ChunkingSettings(_ForbidExtra):
    enabled: bool | None = None
    breakpoint_percentile_threshold: float | None = Field(
        default=None, ge=0.0, le=100.0
    )
    buffer_size: int | None = Field(default=None, ge=0)
    min_chunk_sentences: int | None = Field(default=None, ge=1)
    isolate_tool_calls: bool | None = None


class TaskStateOrganizerSettings(_ForbidExtra):
    enabled: StrictBool = False
    min_turns: int = Field(default=4, ge=1)
    interval_turns: int = Field(default=4, ge=1)
    max_output_tokens: int = Field(default=1200, ge=256)
    reasoning_effort: ReasoningEffort | None = None
    trigger_mode: Literal["periodic", "event"] = "periodic"
    memory_control: StrictBool = False
    context_limit_tokens: int = Field(default=0, ge=0)
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = None


class TaskStateSettings(_ForbidExtra):
    enabled: StrictBool
    organizer: TaskStateOrganizerSettings | None = None


class ClassificationSettings(_ForbidExtra):
    mode: Literal["graph_model", "decision_model"]
    model: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    api_key_env: str = Field(min_length=1)


class PipelineSettings(_ForbidExtra):
    extractor: ExtractorSettings | None = None
    stance: StanceSettings | None = None
    edge_generation: EdgeGenerationSettings | None = None
    runtime: RuntimeSettings | None = None
    tool_results: ToolResultSettings | None = None
    incremental_merge: IncrementalMergeSettings | None = None
    entities: EntitySettings | None = None
    confidence: ConfidenceSettings | None = None
    chunking: ChunkingSettings | None = None
    task_state: TaskStateSettings | None = None
    classification: ClassificationSettings | None = None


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
    backend: Literal["unified", "hybrid"]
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
        if self.backend != "unified" and self.pipeline.task_state and self.pipeline.task_state.enabled:
            raise ValueError("task_state currently requires the unified backend")
        if self.backend != "unified" and self.pipeline.classification and self.pipeline.classification.mode == "decision_model":
            raise ValueError("decision_model classification requires the unified backend")
        return self


__all__ = [
    "SCHEMA_VERSION",
    "BCGSettings",
]
