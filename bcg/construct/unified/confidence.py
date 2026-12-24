"""Graph confidence configuration."""
from __future__ import annotations

from typing import Any

from bcg.core.confidence import (
    _as_float,
)

# =============================================================
# Stage A — initial confidence rules
# =============================================================


def normalize_confidence_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge caller overrides with the configured YAML confidence policy."""
    from bcg.config.loader import defaults_dict, load_settings

    defaults = defaults_dict()["pipeline"]["confidence"]
    raw = config if isinstance(config, dict) and config else (
        load_settings()[0].pipeline.confidence.model_dump(exclude_none=True)
    )
    merged = dict(defaults)
    for key in ("source_reliability", "stance_quality", "source_coefficients", "source_domains"):
        merged[key] = {**defaults[key], **(raw.get(key) or {})}
    for key in ("default_source_reliability", "evidence_log_odds_weight"):
        merged[key] = raw.get(key, defaults[key])
    rel_defaults = defaults["relation_propagation"]
    rel_raw = raw.get("relation_propagation") or {}
    if not isinstance(rel_raw, dict):
        rel_raw = {}
    merged["relation_propagation"] = {
            "default_relation_weight": min(
                1.0,
                max(
                    0.0,
                    _as_float(
                        rel_raw.get("default_relation_weight"),
                        rel_defaults["default_relation_weight"],
                    ),
                ),
            ),
            "input_confidence_threshold": min(
                1.0,
                max(
                    0.0,
                    _as_float(
                        rel_raw.get("input_confidence_threshold"),
                        rel_defaults["input_confidence_threshold"],
                    ),
                ),
            ),
            "min_confidence_delta": max(
                0.0,
                _as_float(
                    rel_raw.get("min_confidence_delta"),
                    rel_defaults["min_confidence_delta"],
                ),
            ),
            "max_iterations": max(
                0,
                int(
                    _as_float(
                        rel_raw.get("max_iterations"), rel_defaults["max_iterations"]
                    )
                ),
            ),
            "supplements_weight_factor": min(
                3.0,
                max(
                    0.0,
                    _as_float(
                        rel_raw.get("supplements_weight_factor"),
                        rel_defaults.get(
                            "supplements_weight_factor", _SUPPLEMENTS_WEIGHT_FACTOR
                        ),
                    ),
                ),
            ),
            "contradicts_weight_factor": min(
                3.0,
                max(
                    0.0,
                    _as_float(
                        rel_raw.get("contradicts_weight_factor"),
                        rel_defaults.get("contradicts_weight_factor", 1.0),
                    ),
                ),
            ),
            "independent_supplements_cap": min(
                5,
                max(
                    1,
                    int(
                        _as_float(
                            rel_raw.get("independent_supplements_cap"),
                            rel_defaults.get("independent_supplements_cap", 1),
                        )
                    ),
                ),
            ),
            "corroboration_mode": (
                "bayesian_multisource"
                if str(
                    rel_raw.get(
                        "corroboration_mode",
                        rel_defaults.get("corroboration_mode", "legacy"),
                    )
                    or "legacy"
                )
                .strip()
                .lower()
                == "bayesian_multisource"
                else "legacy"
            ),
        }
    return merged


_NORMALIZED_PROP_KEYS = frozenset(
    {
        "default_relation_weight",
        "input_confidence_threshold",
        "min_confidence_delta",
        "max_iterations",
        "supplements_weight_factor",
        "contradicts_weight_factor",
        "independent_supplements_cap",
        "corroboration_mode",
    }
)


def relation_propagation_config(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return normalized relation-propagation settings."""
    if isinstance(config, dict):
        rel = config.get("relation_propagation")
        if isinstance(rel, dict) and _NORMALIZED_PROP_KEYS.issubset(rel.keys()):
            return dict(rel)
    return dict(normalize_confidence_config(config).get("relation_propagation") or {})


_SUPPLEMENTS_WEIGHT_FACTOR = 0.6
