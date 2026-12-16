"""
confidence.py
=============
Confidence assignment and posterior recomputation for belief / decision nodes.

The confidence module follows the current confidence design:

    L_posterior = logit(P_prior) + sum(w_i * evidence_i)
    P_posterior = sigmoid(L_posterior)

Code fields:
    initial_confidence  == P_prior
    evidence_confidence == sum(w_i * evidence_i) for ADDITIONAL evidence only
    factor_confidence   == strongest support + strongest contradiction
    confidence          == P_posterior

Important implementation detail:
    Evidence created together with a new belief/decision is provenance for that
    node, but it is NOT added to evidence_confidence. When another duplicate
    node is later merged into the canonical node, that absorbed node's evidence
    becomes ADDITIONAL evidence for the canonical node and is included in the
    posterior recomputation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from bcg.core.confidence import (
    CONF_CEIL,
    CONF_FLOOR,
    VALID_STANCES,
    _as_float,
    _norm_role,
    _norm_stance,
    _role_from_record,
    init_belief_confidence,
    initial_confidence,
    logit,
    posterior_confidence,
    _canonical_evidence_urls,
    _normalized_evidence_content,
    select_independent_evidence,
    sigmoid,
    source_reliability,
    stance_quality,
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


def evidence_contribution(evidence: dict[str, Any], config: dict[str, Any] | None = None) -> float:
    """Use the same role × stance × source policy as the initial prior.

    The independent observation's log-odds is discounted to avoid treating a
    repeated web claim as a full independent verification. A low-quality
    duplicate is not counterevidence: it contributes zero rather than reducing
    the canonical belief. Explicit counterevidence uses a contradiction edge.
    """
    # Computation and graph recall can transform or repeat observations, but
    # cannot independently corroborate a factual claim about the outside world.
    if evidence.get("tool_name") in {"run_python_code", "bcg_recover"}:
        return 0.0
    role = _role_from_record(evidence)
    stance = evidence.get("stance") or "unknown"
    policy = normalize_confidence_config(config)
    q = initial_confidence(role, stance, evidence.get("source_coefficient"), policy)
    return max(0.0, policy["evidence_log_odds_weight"] * logit(q))

# =============================================================
# Posterior helpers
# =============================================================


def recompute_node_confidence(node: dict[str, Any]) -> dict[str, Any]:
    """Recompute confidence from current scalar components in-place."""
    initial = float(node.get("initial_confidence") or 0.55)
    evidence_score = float(node.get("evidence_confidence") or 0.0)
    factor_score = float(node.get("factor_confidence") or 0.0)
    node["confidence"] = posterior_confidence(initial, evidence_score, factor_score)
    return node


def sum_evidence_contributions(evidence_records: Iterable[dict[str, Any]],
                               config: dict[str, Any] | None = None) -> float:
    return sum(
        evidence_contribution(ev, config) for ev in evidence_records if isinstance(ev, dict)
    )


def additional_evidence_from_node(
    node: dict[str, Any],
    evidence_by_id: dict[int, dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Return independently sourced evidence added after node creation.

    Every excerpt/sentence attached from the node's own source turn is
    provenance for that single observation, not an independent corroboration.
    Excluding only ``evidence_ids[0]`` made a multi-line search response count
    as dozens of supporting observations and drove unverified snippets to
    confidence 1.0.  Evidence from a different item/turn (normally introduced
    when a later duplicate is merged) remains scoreable.

    Old in-memory nodes may lack a usable source identity.  For those, retain
    the historical first-id exclusion as a conservative compatibility fallback.
    """
    evidence_ids = node.get("evidence_ids") or []
    if not evidence_ids:
        return [], []

    node_source = node.get("source") or {}
    node_item_id = node_source.get("item_id")
    node_turn_id = node_source.get("turn_id")
    has_source_identity = node_item_id is not None and node_turn_id is not None

    out_ids: list[int] = []
    out_records: list[dict[str, Any]] = []
    original: list[dict[str, Any]] = []
    if has_source_identity:
        for raw_eid in evidence_ids:
            try:
                record = evidence_by_id.get(int(raw_eid))
            except (TypeError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            source = record.get("source") or {}
            if (source.get("item_id"), source.get("turn_id")) == (node_item_id, node_turn_id):
                original.append(record)
    original_urls = {_canonical_evidence_urls(ev) for ev in original}
    original_content = {_normalized_evidence_content(ev) for ev in original}
    for index, raw_eid in enumerate(evidence_ids):
        try:
            eid = int(raw_eid)
        except (TypeError, ValueError):
            continue
        ev = evidence_by_id.get(eid)
        if not isinstance(ev, dict):
            continue

        if has_source_identity:
            evidence_source = ev.get("source") or {}
            if (
                evidence_source.get("item_id") == node_item_id
                and evidence_source.get("turn_id") == node_turn_id
            ):
                continue
        elif index == 0:
            continue

        # A subsequent read of the same cached page (or a repeated search)
        # is additional context, not independent support for this belief.
        urls = _canonical_evidence_urls(ev)
        content = _normalized_evidence_content(ev)
        if (urls and urls in original_urls) or (content and content in original_content):
            continue

        out_ids.append(eid)
        out_records.append(ev)
    return select_independent_evidence(
        zip(out_ids, out_records, strict=False),
        contribution=lambda record: evidence_contribution(record, config),
    )


def recompute_evidence_confidence_from_node(
    node: dict[str, Any],
    evidence_by_id: dict[int, dict[str, Any]],
    *,
    record_history: bool = False,
    step: str = "evidence_recompute",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synchronise evidence_confidence and confidence from evidence_ids.

    This is intentionally a full recomputation, not an incremental addition.
    It prevents stale zero values after evidence_ids grow through initial
    multi-evidence extraction or later merges, and avoids double counting when a
    node is merged more than once.
    """
    old_conf = float(node.get("confidence") or 0.0)
    old_ev_score = float(node.get("evidence_confidence") or 0.0)
    scored_ids, records = additional_evidence_from_node(node, evidence_by_id, config)
    new_ev_score = round(sum_evidence_contributions(records, config), 6)
    node["evidence_confidence"] = new_ev_score
    recompute_node_confidence(node)

    if record_history and scored_ids:
        node.setdefault("confidence_history", []).append(
            {
                "step": step,
                "value": node["confidence"],
                "delta": round(float(node.get("confidence") or 0.0) - old_conf, 3),
                "evidence_confidence": new_ev_score,
                "evidence_delta": round(new_ev_score - old_ev_score, 6),
                "scored_evidence_ids": list(scored_ids),
            }
        )
    return node


def record_evidence_merge_confidence(
    canonical: dict[str, Any],
    *,
    added_evidence_ids: list[int],
    added_evidence_records: list[dict[str, Any]],
    absorbed_ids: list[int],
    newest_id: int,
    evidence_by_id: dict[int, dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Record posterior update caused by additional evidence during a merge.

    The canonical node keeps its own initial_confidence as P_prior. After a
    merge, evidence_confidence is recomputed from evidence whose source turn
    differs from the canonical node's creation turn, so all creation-time
    provenance is excluded and later independent evidence is included once.
    """
    old = float(canonical.get("confidence") or 0.0)
    old_ev_score = float(canonical.get("evidence_confidence") or 0.0)

    if evidence_by_id is not None:
        scored_evidence_ids, scored_records = additional_evidence_from_node(
            canonical, evidence_by_id, config
        )
        new_ev_score = round(sum_evidence_contributions(scored_records, config), 6)
    else:
        # Backward-compatible fallback for older callers. New merge code passes
        # evidence_by_id so this branch should rarely be used.
        scored_evidence_ids, scored_records = select_independent_evidence(
            zip(added_evidence_ids, added_evidence_records, strict=False),
            contribution=lambda record: evidence_contribution(record, config),
        )
        new_ev_score = round(
            old_ev_score + sum_evidence_contributions(scored_records, config), 6
        )

    canonical["evidence_confidence"] = new_ev_score
    recompute_node_confidence(canonical)

    evidence_delta = round(new_ev_score - old_ev_score, 6)
    canonical.setdefault("confidence_history", []).append(
        {
            "step": "merge_evidence",
            "value": canonical["confidence"],
            "delta": round(canonical["confidence"] - old, 3),
            "evidence_confidence": new_ev_score,
            "evidence_delta": evidence_delta,
            "scored_evidence_ids": list(scored_evidence_ids),
            "added_evidence_ids": list(added_evidence_ids),
            "from_belief_id": newest_id,
            "absorbed_belief_ids": list(absorbed_ids),
        }
    )


_SAME_SOURCE_NOTE_RE = re.compile(r"^\[same_source:", re.I)
_NON_FACTUAL_ROLES = frozenset({"task", "plan", "progress"})
_SUPPLEMENTS_WEIGHT_FACTOR = 0.6


def _are_same_source(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True when two nodes clearly originate from the same external page/source/site."""
    for key in ("source_url", "source_id", "source_host"):
        va, vb = a.get(key), b.get(key)
        if isinstance(va, str) and isinstance(vb, str) and va.strip() and va.strip().lower() == vb.strip().lower():
            return True
    ha = str(a.get("source_host") or a.get("source_url") or "").strip()
    hb = str(b.get("source_host") or b.get("source_url") or "").strip()
    if ha and hb:
        sa, sb = _registrable_site_key(ha), _registrable_site_key(hb)
        if sa and sb and sa == sb:
            return True
    sca, scb = a.get("source_cache"), b.get("source_cache")
    if isinstance(sca, dict) and isinstance(scb, dict):
        sa = str(sca.get("source_id") or "").strip().lower()
        sb = str(scb.get("source_id") or "").strip().lower()
        if sa and sa == sb:
            return True
        ua = str(sca.get("url") or "").strip().lower()
        ub = str(scb.get("url") or "").strip().lower()
        if ua and ua == ub:
            return True
    return False


def _relation_signal(relation: dict[str, Any]) -> tuple[int, int, float] | None:
    """Return ``(output_id, input_id, direction)`` for propagating relations."""
    relation_type = relation.get("type")
    try:
        from_id = int(relation.get("from_id"))
        to_id = int(relation.get("to_id"))
    except (TypeError, ValueError):
        return None
    if relation_type == "depends_on":
        return from_id, to_id, 1.0
    if relation_type == "contradicts":
        return to_id, from_id, -1.0
    if relation_type == "supplements":
        note = str(relation.get("note") or "").strip()
        if _SAME_SOURCE_NOTE_RE.match(note):
            return None
        return to_id, from_id, 1.0
    return None


def relation_output_node_id(relation: dict[str, Any]) -> int | None:
    signal = _relation_signal(relation)
    return None if signal is None else signal[0]


def relation_affected_node_ids(
    relation: dict[str, Any],
    config: dict[str, Any] | None = None,
    *,
    _prop_cfg: dict[str, Any] | None = None,
) -> list[int]:
    """Return node IDs whose factor_confidence can be directly changed by ``relation``."""
    del config, _prop_cfg
    out = relation_output_node_id(relation)
    return [] if out is None else [out]


def _relation_input_threshold(
    relation: dict[str, Any],
    config: dict[str, Any],
) -> float:
    condition = relation.get("activated_condition")
    if not isinstance(condition, dict):
        condition = {}
    return min(
        1.0,
        max(
            0.0,
            _as_float(
                condition.get("input_conf_threshold"),
                config["input_confidence_threshold"],
            ),
        ),
    )


def _relation_weight(relation: dict[str, Any], config: dict[str, Any]) -> float:
    weight = relation.get("weight")
    try:
        value = float(weight)
    except (TypeError, ValueError):
        value = float(config["default_relation_weight"])
    if not math.isfinite(value):
        value = float(config["default_relation_weight"])
    return min(1.0, max(0.0, value))


def _is_procedural_output(node: dict[str, Any]) -> bool:
    """Return whether a node records an action/query rather than its truth."""
    if node.get("extraction_method") == "rule_tool_call":
        return True
    if node.get("query"):
        return True
    return bool(node.get("tool_arguments")) and not bool(node.get("tool_result_items"))


def relation_factor_contribution(
    relation: dict[str, Any],
    nodes_by_id: dict[int, dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    confidence_by_id: dict[int, float] | None = None,
    _prop_cfg: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    signal = _relation_signal(relation)
    if signal is None:
        return None
    output_id, input_id, direction = signal
    output = nodes_by_id.get(output_id)
    input_node = nodes_by_id.get(input_id)
    if output is None or input_node is None:
        return None
    if direction > 0 and (_is_procedural_output(output) or _is_procedural_output(input_node)):
        return None
    if direction > 0 and output.get("task_role") in _NON_FACTUAL_ROLES:
        # Procedural/planning/progress nodes have no factual truth probability;
        # neither supplements nor depends_on should inflate them into high-confidence facts.
        return None
    if relation.get("type") == "supplements":
        # Non-same-source supplements only boost factual belief targets (never task/plan/progress)
        # and never inflate confidence when both endpoints come from the same external host/source.
        if input_node.get("task_role") in _NON_FACTUAL_ROLES:
            return None
        if _are_same_source(output, input_node):
            return None
        if output.get("role") == "assistant" and input_node.get("role") == "assistant":
            return None

    prop_cfg = _prop_cfg if _prop_cfg is not None else relation_propagation_config(config)
    if confidence_by_id is None:
        input_confidence = float(input_node.get("confidence") or 0.0)
    else:
        input_confidence = float(confidence_by_id.get(input_id, 0.0))
    threshold = _relation_input_threshold(relation, prop_cfg)
    if input_confidence <= threshold:
        return None

    weight = _relation_weight(relation, prop_cfg)
    if relation.get("type") == "supplements":
        sup_factor = float(
            prop_cfg.get("supplements_weight_factor", _SUPPLEMENTS_WEIGHT_FACTOR)
        )
        weight = round(weight * sup_factor, 6)
    elif relation.get("type") == "contradicts":
        con_factor = float(prop_cfg.get("contradicts_weight_factor", 1.0))
        weight = round(weight * con_factor, 6)
    available_range = 1.0 - threshold
    if available_range <= 0.0:
        return None
    activation_strength = min(
        1.0,
        max(0.0, (input_confidence - threshold) / available_range),
    )
    contribution = direction * weight * activation_strength
    return {
        "relation_id": relation.get("id"),
        "relation_type": relation.get("type"),
        "input_id": input_id,
        "output_id": output_id,
        "direction": direction,
        "weight": weight,
        "input_confidence": round(input_confidence, 6),
        "input_conf_threshold": threshold,
        "activation_strength": round(activation_strength, 6),
        "contribution": round(contribution, 6),
    }


_INDEPENDENT_SUPPLEMENTS_DECAY = (1.0, 0.7, 0.5, 0.35, 0.25)
_OPEN_WORLD_CORROBORATION_LOG_BF = math.log(1.43)
_BAYESIAN_CORROBORATION_LOG_ODDS_WEIGHT = 0.19
_OPEN_WORLD_CHALLENGE_LOG_BF = math.log(1.5)
_BAYESIAN_CHALLENGE_LOG_ODDS_WEIGHT = 0.5
_BAYESIAN_MAX_CORROBORATING_SITES = 3
_BAYESIAN_MAX_CONTRADICTING_SOURCES = 2
_TWO_PART_PUBLIC_SUFFIXES = frozenset(
    {
        "ac.uk", "gov.uk", "co.uk", "org.uk", "nhs.uk",
        "edu.cn", "gov.cn", "org.cn", "com.cn", "ac.cn",
        "ac.jp", "go.jp", "or.jp", "co.jp", "ed.jp",
        "edu.au", "gov.au", "org.au", "com.au",
        "edu.hk", "gov.hk", "org.hk", "com.hk",
        "edu.sg", "gov.sg", "org.sg", "com.sg",
        "edu.tw", "gov.tw", "org.tw", "com.tw",
        "ac.kr", "go.kr", "or.kr", "re.kr",
        "ac.in", "edu.in", "gov.in", "nic.in",
        "gc.ca", "gouv.fr", "gouv.qc.ca", "europa.eu",
        "co.nz", "govt.nz", "ac.nz",
        "ac.za", "gov.za", "edu.br", "gov.br",
    }
)


def _registrable_site_key(raw: str) -> str:
    val = (raw or "").strip().lower().rstrip(".")
    if not val:
        return ""
    if "://" in val:
        val = val.split("://", 1)[1].split("/", 1)[0]
    if val.startswith("www."):
        val = val[4:]
    parts = [p for p in val.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    tail2 = ".".join(parts[-2:])
    if tail2 in _TWO_PART_PUBLIC_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return tail2


def _independent_source_key(node: dict[str, Any] | None, fallback_id: int) -> str:
    if isinstance(node, dict):
        for key in ("source_host", "source_url", "source_id"):
            val = str(node.get(key) or "").strip().lower()
            if val:
                site = _registrable_site_key(val)
                return f"src:{site or val}"
        sc = node.get("source_cache")
        if isinstance(sc, dict):
            for key in ("url", "source_id"):
                val = str(sc.get(key) or "").strip().lower()
                if val:
                    site = _registrable_site_key(val)
                    return f"src:{site or val}"
    return f"node:{fallback_id}"


def _verified_external_site_key(node: dict[str, Any] | None) -> str:
    """Return canonical registrable site when a tool node has verified web attribution, else ''."""
    if not isinstance(node, dict) or node.get("role") != "tool":
        return ""
    for key in ("source_host", "source_url"):
        val = str(node.get(key) or "").strip().lower()
        if val:
            site = _registrable_site_key(val)
            if site:
                return site
    sc = node.get("source_cache")
    if isinstance(sc, dict):
        val = str(sc.get("url") or "").strip().lower()
        if val:
            site = _registrable_site_key(val)
            if site:
                return site
    return ""


def _intrinsic_node_confidence(node: dict[str, Any]) -> float:
    initial = float(node.get("initial_confidence") or 0.55)
    ev_score = float(node.get("evidence_confidence") or 0.0)
    return posterior_confidence(initial, ev_score, 0.0)


def _open_world_corroboration_log_bf(prob: float) -> float:
    """Directed proposition-entailment log-Bayes factor for an incoming corroborating site.

    Calibrated by the 3-site triangulation principle: no single corroborating neighbor
    (k = 2) can promote a general-web observation (0.545) into high (>= 0.70), preventing
    unread search snippets from prematurely saturating task state, whereas two or more
    independent external websites converging on the same target anchor (k >= 3) cross 0.70.
    """
    return _OPEN_WORLD_CORROBORATION_LOG_BF + _BAYESIAN_CORROBORATION_LOG_ODDS_WEIGHT * logit(prob)


def _open_world_challenge_log_bf(prob: float) -> float:
    """Open-world falsification/challenge log-Bayes factor for an incoming contradiction."""
    return _OPEN_WORLD_CHALLENGE_LOG_BF + _BAYESIAN_CHALLENGE_LOG_ODDS_WEIGHT * logit(prob)


def _compute_bayesian_multisource_factor(
    output_node_id: int,
    nodes_by_id: dict[int, dict[str, Any]],
    relations: Iterable[dict[str, Any]],
    *,
    config: dict[str, Any] | None,
    prop_cfg: dict[str, Any],
    confidence_by_id: dict[int, float] | None,
) -> tuple[float, list[dict[str, Any]]]:
    output = nodes_by_id.get(output_node_id)
    if output is None:
        return 0.0, []

    relation_list = list(relations)
    is_factual_output = (not _is_procedural_output(output)) and (
        output.get("task_role") not in _NON_FACTUAL_ROLES
    )
    selected: list[dict[str, Any]] = []

    # 1. Positive corroboration (directed logical entailment: from_id --supplements--> to_id):
    #    - If A supplements B (A = B & delta_A), observing A corroborates B, whereas B does
    #      not verify A's extra claims delta_A (preventing authority back-wash onto blogs).
    #    - External tool anchors pool incoming cross-site tool->tool supplements by distinct
    #      registrable site with 1/sqrt(j) correlated-sample decay, requiring k >= 3 total
    #      sites (m >= 2 corroborators) for general-web claims to cross >= 0.70.
    #    - Non-tool factual nodes (e.g. assistant syntheses) retain conservative
    #      single-strongest premise grounding so internal conjectures never self-inflate.
    if is_factual_output:
        if output.get("role") == "tool":
            out_site = _verified_external_site_key(output)
            best_sup_by_src: dict[str, dict[str, Any]] = {}
            for relation in relation_list:
                if not out_site or relation.get("type") != "supplements":
                    continue
                note = str(relation.get("note") or "").strip()
                if _SAME_SOURCE_NOTE_RE.match(note):
                    continue
                if (
                    relation.get("weight") is not None
                    and _as_float(relation.get("weight"), 1.0) <= 0.0
                ):
                    continue
                try:
                    fid = int(relation.get("from_id"))
                    tid = int(relation.get("to_id"))
                except (TypeError, ValueError):
                    continue
                if fid == tid or tid != output_node_id:
                    continue
                neighbor_id = fid
                neighbor = nodes_by_id.get(neighbor_id)
                if (
                    neighbor is None
                    or neighbor.get("role") != "tool"
                    or _is_procedural_output(neighbor)
                    or neighbor.get("task_role") in _NON_FACTUAL_ROLES
                    or _are_same_source(output, neighbor)
                ):
                    continue
                nbr_site = _verified_external_site_key(neighbor)
                if not nbr_site or nbr_site == out_site:
                    continue
                nbr_src_key = f"src:{nbr_site}"
                p_intr = _intrinsic_node_confidence(neighbor)
                p_curr = (
                    float(neighbor.get("confidence") or 0.0)
                    if confidence_by_id is None
                    else float(confidence_by_id.get(neighbor_id, p_intr))
                )
                # Cap by intrinsic prior to prevent positive feedback loops while
                # allowing contested/debunked neighbors to lose corroborating force.
                p_eff = min(p_intr, p_curr)
                threshold = _relation_input_threshold(relation, prop_cfg)
                if p_eff <= threshold:
                    continue
                raw_bf = _open_world_corroboration_log_bf(p_eff)
                if raw_bf <= 0.0:
                    continue
                candidate = {
                    "relation_id": relation.get("id"),
                    "relation_type": "supplements",
                    "input_id": neighbor_id,
                    "output_id": output_node_id,
                    "direction": 1.0,
                    "source_key": nbr_src_key,
                    "input_confidence": round(p_eff, 6),
                    "input_conf_threshold": threshold,
                    "raw_bf": raw_bf,
                }
                prev = best_sup_by_src.get(nbr_src_key)
                if prev is None or raw_bf > float(prev["raw_bf"]):
                    best_sup_by_src[nbr_src_key] = candidate
            ranked_sup = sorted(
                best_sup_by_src.values(),
                key=lambda item: (
                    -float(item["raw_bf"]),
                    str(item.get("relation_id")),
                ),
            )[:_BAYESIAN_MAX_CORROBORATING_SITES]
            for idx, item in enumerate(ranked_sup):
                eff = round(float(item["raw_bf"]) / math.sqrt(idx + 1), 6)
                clean = {k: v for k, v in item.items() if k != "raw_bf"}
                clean["contribution"] = eff
                selected.append(clean)
        else:
            pos_items: list[dict[str, Any]] = []
            for relation in relation_list:
                signal = _relation_signal(relation)
                if signal is None or signal[0] != output_node_id or signal[2] <= 0:
                    continue
                contrib = relation_factor_contribution(
                    relation,
                    nodes_by_id,
                    config=config,
                    confidence_by_id=confidence_by_id,
                    _prop_cfg=prop_cfg,
                )
                if contrib is not None and float(contrib.get("contribution") or 0.0) > 0:
                    pos_items.append(contrib)
            if pos_items:
                selected.append(
                    max(pos_items, key=lambda item: float(item["contribution"]))
                )

    def _has_external_backing(nid: int, node: dict[str, Any], *, distinct_from: dict[str, Any] | None = None) -> bool:
        if node.get("role") == "tool":
            return True
        if (
            node.get("source_host")
            or node.get("source_url")
            or (isinstance(node.get("source_cache"), dict) and node["source_cache"].get("url"))
        ):
            return True
        return any(
            rel.get("type") == "depends_on"
            and rel.get("from_id") == nid
            and (dep := nodes_by_id.get(rel.get("to_id"))) is not None
            and dep.get("role") == "tool"
            and not _is_procedural_output(dep)
            and (distinct_from is None or not _are_same_source(distinct_from, dep))
            for rel in relation_list
        )

    output_is_unbacked_assistant = (
        output.get("role") == "assistant"
        and not _has_external_backing(output_node_id, output)
    )
    has_tool_challenger = False

    # 2. Negative challenges (contradicts): symmetric open-world log-Bayes factor
    #    deduplicated by challenging source site (up to 2 distinct challengers).
    best_con_by_src: dict[str, dict[str, Any]] = {}
    for relation in relation_list:
        if relation.get("type") != "contradicts":
            continue
        if (
            relation.get("weight") is not None
            and _as_float(relation.get("weight"), 0.5) <= 0.0
        ):
            continue
        try:
            challenger_id = int(relation.get("from_id"))
            target_id = int(relation.get("to_id"))
        except (TypeError, ValueError):
            continue
        if target_id != output_node_id or challenger_id == target_id:
            continue
        challenger = nodes_by_id.get(challenger_id)
        if challenger is None or _is_procedural_output(challenger):
            continue
        if output.get("role") == "tool" and challenger.get("role") != "tool":
            # Internal assistant conjectures without independent external tool backing
            # must never reverse-penalize an external tool observation.
            if not _has_external_backing(challenger_id, challenger, distinct_from=output):
                continue
        if challenger.get("role") == "tool":
            p_chal = _intrinsic_node_confidence(challenger)
        elif confidence_by_id is None:
            p_chal = float(challenger.get("confidence") or 0.0)
        else:
            p_chal = float(confidence_by_id.get(challenger_id, 0.0))
        threshold = _relation_input_threshold(relation, prop_cfg)
        if p_chal <= threshold:
            continue
        raw_bf = _open_world_challenge_log_bf(p_chal)
        if raw_bf <= 0.0:
            continue
        if challenger.get("role") == "tool":
            has_tool_challenger = True
        chal_src_key = _independent_source_key(challenger, challenger_id)
        candidate = {
            "relation_id": relation.get("id"),
            "relation_type": "contradicts",
            "input_id": challenger_id,
            "output_id": output_node_id,
            "direction": -1.0,
            "source_key": chal_src_key,
            "input_confidence": round(p_chal, 6),
            "input_conf_threshold": threshold,
            "raw_bf": raw_bf,
        }
        prev = best_con_by_src.get(chal_src_key)
        if prev is None or raw_bf > float(prev["raw_bf"]):
            best_con_by_src[chal_src_key] = candidate

    ranked_con = sorted(
        best_con_by_src.values(),
        key=lambda item: (-float(item["raw_bf"]), str(item.get("relation_id"))),
    )[:_BAYESIAN_MAX_CONTRADICTING_SOURCES]
    prior_rebate = (
        max(0.0, logit(float(output.get("initial_confidence") or 0.55)))
        if output_is_unbacked_assistant and has_tool_challenger
        else 0.0
    )
    for idx, item in enumerate(ranked_con):
        eff = -float(item["raw_bf"]) / math.sqrt(idx + 1)
        if idx == 0 and prior_rebate > 0.0:
            eff -= prior_rebate
        clean = {k: v for k, v in item.items() if k != "raw_bf"}
        clean["contribution"] = round(eff, 6)
        selected.append(clean)

    selected.sort(
        key=lambda item: (float(item["contribution"]), str(item.get("relation_id")))
    )
    total = sum(float(item["contribution"]) for item in selected)
    return round(total, 6), selected


def compute_factor_confidence(
    output_node_id: int,
    nodes_by_id: dict[int, dict[str, Any]],
    relations: Iterable[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    confidence_by_id: dict[int, float] | None = None,
    _prop_cfg: dict[str, Any] | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    prop_cfg = _prop_cfg if _prop_cfg is not None else relation_propagation_config(config)
    if prop_cfg.get("corroboration_mode") == "bayesian_multisource":
        return _compute_bayesian_multisource_factor(
            output_node_id,
            nodes_by_id,
            relations,
            config=config,
            prop_cfg=prop_cfg,
            confidence_by_id=confidence_by_id,
        )
    sup_cap = int(prop_cfg.get("independent_supplements_cap") or 1)
    contributions: list[dict[str, Any]] = []
    for relation in relations:
        signal = _relation_signal(relation)
        if signal is None or signal[0] != output_node_id:
            continue
        contribution = relation_factor_contribution(
            relation,
            nodes_by_id,
            config=config,
            confidence_by_id=confidence_by_id,
            _prop_cfg=prop_cfg,
        )
        if contribution is None:
            continue
        contributions.append(contribution)

    positive = [
        item for item in contributions if float(item.get("contribution") or 0.0) > 0
    ]
    negative = [
        item for item in contributions if float(item.get("contribution") or 0.0) < 0
    ]
    selected: list[dict[str, Any]] = []
    if positive:
        if sup_cap <= 1:
            selected.append(max(positive, key=lambda item: float(item["contribution"])))
        else:
            sup_pos = [item for item in positive if item.get("relation_type") == "supplements"]
            other_pos = [item for item in positive if item.get("relation_type") != "supplements"]
            # Keep strongest corroborator per distinct external source host
            best_by_src: dict[str, dict[str, Any]] = {}
            for item in sup_pos:
                src_key = _independent_source_key(
                    nodes_by_id.get(int(item["input_id"])), int(item["input_id"])
                )
                prev = best_by_src.get(src_key)
                if prev is None or float(item["contribution"]) > float(prev["contribution"]):
                    best_by_src[src_key] = item
            ranked_sup = sorted(
                best_by_src.values(),
                key=lambda item: (-float(item["contribution"]), str(item.get("relation_id"))),
            )[:sup_cap]
            scaled_sup: list[dict[str, Any]] = []
            sup_total = 0.0
            for idx, item in enumerate(ranked_sup):
                decay = _INDEPENDENT_SUPPLEMENTS_DECAY[
                    min(idx, len(_INDEPENDENT_SUPPLEMENTS_DECAY) - 1)
                ]
                eff = round(float(item["contribution"]) * decay, 6)
                scaled_sup.append({**item, "contribution": eff})
                sup_total += eff
            best_other = (
                max(other_pos, key=lambda item: float(item["contribution"]))
                if other_pos
                else None
            )
            if best_other is not None and float(best_other["contribution"]) >= sup_total:
                selected.append(best_other)
            else:
                selected.extend(scaled_sup)
    if negative:
        selected.append(min(negative, key=lambda item: float(item["contribution"])))
    selected.sort(
        key=lambda item: (float(item["contribution"]), str(item.get("relation_id")))
    )
    total = sum(float(item["contribution"]) for item in selected)
    return round(total, 6), selected


def propagate_relation_confidences(
    nodes_by_id: dict[int, dict[str, Any]],
    relations: Iterable[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    seed_output_node_ids: Iterable[int] | None = None,
    record_history: bool = True,
    step: str = "relation_propagation",
) -> dict[str, Any]:
    prop_cfg = relation_propagation_config(config)
    max_iterations = int(prop_cfg["max_iterations"])
    min_delta = float(prop_cfg["min_confidence_delta"])
    relation_list = [relation for relation in relations if isinstance(relation, dict)]

    if seed_output_node_ids is None:
        frontier = set(nodes_by_id)
    else:
        frontier = {
            int(node_id)
            for node_id in seed_output_node_ids
            if isinstance(node_id, (int, float)) or str(node_id).lstrip("-").isdigit()
        } & set(nodes_by_id)

    report: dict[str, Any] = {
        "iterations": 0,
        "updated_node_ids": [],
        "min_confidence_delta": min_delta,
        "max_iterations": max_iterations,
    }
    updated_ids: set[int] = set()
    if max_iterations <= 0 or not frontier:
        return report

    for iteration in range(1, max_iterations + 1):
        if not frontier:
            break
        current = sorted(frontier & set(nodes_by_id))
        frontier = set()
        changed_this_round: list[int] = []
        confidence_snapshot = {
            node_id: float(node.get("confidence") or 0.0)
            for node_id, node in nodes_by_id.items()
        }
        pending_updates: dict[int, dict[str, Any]] = {}
        for node_id in current:
            node = nodes_by_id.get(node_id)
            if node is None:
                continue
            old_confidence = float(node.get("confidence") or 0.0)
            old_factor = float(node.get("factor_confidence") or 0.0)
            factor_score, contributions = compute_factor_confidence(
                node_id,
                nodes_by_id,
                relation_list,
                config=config,
                confidence_by_id=confidence_snapshot,
                _prop_cfg=prop_cfg,
            )
            new_confidence = posterior_confidence(
                float(node.get("initial_confidence") or 0.55),
                float(node.get("evidence_confidence") or 0.0),
                factor_score,
            )
            confidence_delta = new_confidence - old_confidence
            factor_delta = factor_score - old_factor
            if abs(confidence_delta) <= min_delta and abs(factor_delta) <= min_delta:
                continue
            pending_updates[node_id] = {
                "factor_score": factor_score,
                "new_confidence": new_confidence,
                "confidence_delta": confidence_delta,
                "factor_delta": factor_delta,
                "contributions": contributions,
            }

        for node_id in current:
            update = pending_updates.get(node_id)
            if update is None:
                continue
            node = nodes_by_id[node_id]
            factor_score = float(update["factor_score"])
            confidence_delta = float(update["confidence_delta"])
            factor_delta = float(update["factor_delta"])
            contributions = list(update["contributions"])
            node["factor_confidence"] = factor_score
            node["confidence"] = float(update["new_confidence"])
            updated_ids.add(node_id)
            changed_this_round.append(node_id)
            if record_history:
                node.setdefault("confidence_history", []).append(
                    {
                        "step": step,
                        "value": node["confidence"],
                        "delta": round(confidence_delta, 3),
                        "factor_confidence": factor_score,
                        "factor_delta": round(factor_delta, 6),
                        "iteration": iteration,
                        "relation_contributions": contributions,
                    }
                )
            if abs(confidence_delta) > min_delta:
                for relation in relation_list:
                    output_id = relation_output_node_id(relation)
                    if output_id is None or output_id not in nodes_by_id:
                        continue
                    signal = _relation_signal(relation)
                    if signal is not None and signal[1] == node_id:
                        frontier.add(output_id)
        report["iterations"] = iteration
        if not changed_this_round:
            break
    report["updated_node_ids"] = sorted(updated_ids)
    return report
