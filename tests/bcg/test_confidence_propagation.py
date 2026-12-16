from __future__ import annotations

import math
from typing import Any

import pytest

from bcg.construct.hybrid import confidence as hybrid_confidence
from bcg.construct.unified import confidence as unified_confidence
from bcg.core.confidence import initial_confidence, select_independent_evidence

BACKENDS = [unified_confidence, hybrid_confidence]


def _node(confidence: float, **overrides: Any) -> dict[str, Any]:
    node = {
        "initial_confidence": confidence,
        "evidence_confidence": 0.0,
        "factor_confidence": 0.0,
        "confidence": confidence,
    }
    node.update(overrides)
    return node


def _config(*, threshold: float = 0.8, max_iterations: int = 3) -> dict[str, Any]:
    return {
        "relation_propagation": {
            "default_relation_weight": 0.5,
            "input_confidence_threshold": threshold,
            "min_confidence_delta": 0.0,
            "max_iterations": max_iterations,
        }
    }


@pytest.mark.parametrize("backend", BACKENDS)
def test_relation_activation_is_continuous_above_threshold(backend: Any) -> None:
    nodes = {1: _node(0.5), 2: _node(0.81)}
    relation = {
        "id": 1,
        "from_id": 1,
        "to_id": 2,
        "type": "depends_on",
        "weight": 0.5,
    }

    contribution = backend.relation_factor_contribution(
        relation,
        nodes,
        config=_config(),
    )

    assert contribution is not None
    assert contribution["activation_strength"] == pytest.approx(0.05)
    assert contribution["contribution"] == pytest.approx(0.025)


@pytest.mark.parametrize("backend", BACKENDS)
def test_relation_weight_is_capped_at_one(backend: Any) -> None:
    nodes = {1: _node(0.5), 2: _node(0.9)}
    relation = {
        "id": 1,
        "from_id": 1,
        "to_id": 2,
        "type": "depends_on",
        "weight": 8.0,
    }

    contribution = backend.relation_factor_contribution(
        relation,
        nodes,
        config=_config(threshold=0.0),
    )

    assert contribution is not None
    assert contribution["weight"] == 1.0
    assert contribution["contribution"] == pytest.approx(0.9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_factor_uses_only_strongest_relation_per_direction(backend: Any) -> None:
    nodes = {
        1: _node(0.5),
        2: _node(0.9),
        3: _node(0.85),
        4: _node(0.95),
    }
    relations = [
        {"id": 1, "from_id": 1, "to_id": 2, "type": "depends_on", "weight": 1},
        {"id": 2, "from_id": 1, "to_id": 3, "type": "depends_on", "weight": 1},
        {"id": 3, "from_id": 4, "to_id": 1, "type": "contradicts", "weight": 1},
    ]

    score, contributions = backend.compute_factor_confidence(
        1,
        nodes,
        relations,
        config=_config(threshold=0.0),
    )

    assert score == pytest.approx(-0.05)
    assert {item["relation_id"] for item in contributions} == {1, 3}


@pytest.mark.parametrize("backend", BACKENDS)
def test_depends_on_does_not_inflate_procedural_tool_call(backend: Any) -> None:
    nodes = {
        1: _node(
            0.45,
            role="assistant",
            extraction_method="rule_tool_call",
            query="find the answer",
        ),
        2: _node(0.9, role="user"),
    }
    relation = {
        "id": 1,
        "from_id": 1,
        "to_id": 2,
        "type": "depends_on",
        "weight": 1.0,
    }

    assert (
        backend.relation_factor_contribution(
            relation,
            nodes,
            config=_config(threshold=0.0),
        )
        is None
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_relation_iteration_reads_one_synchronous_snapshot(backend: Any) -> None:
    nodes = {0: _node(0.5), 1: _node(0.5), 2: _node(0.5)}
    relations = [
        {"id": 1, "from_id": 1, "to_id": 0, "type": "depends_on", "weight": 1},
        {"id": 2, "from_id": 2, "to_id": 1, "type": "depends_on", "weight": 1},
    ]

    backend.propagate_relation_confidences(
        nodes,
        relations,
        config=_config(threshold=0.0, max_iterations=1),
        record_history=False,
    )

    assert nodes[1]["confidence"] == 0.622
    assert nodes[2]["confidence"] == 0.622


def test_repeated_url_across_turns_is_one_independent_observation() -> None:
    records = [
        (
            1,
            {
                "text": "Result from https://example.test/report: value is 42.",
                "source": {"item_id": "task", "turn_id": 1},
            },
        ),
        (
            2,
            {
                "text": "Revisited https://example.test/report: value is 42.",
                "source": {"item_id": "task", "turn_id": 3},
            },
        ),
    ]

    evidence_ids, _ = select_independent_evidence(
        records,
        contribution=lambda _: 1.0,
    )

    assert evidence_ids == [1]


def test_repeated_normalized_content_across_turns_is_one_observation() -> None:
    records = [
        (
            1,
            {
                "text": "tool_call_id=call-a The reported value is 42.",
                "tool_call_id": "call-a",
                "source": {"item_id": "task", "turn_id": 1},
            },
        ),
        (
            2,
            {
                "text": "tool_call_id=call-b The reported value is 42.",
                "tool_call_id": "call-b",
                "source": {"item_id": "task", "turn_id": 3},
            },
        ),
    ]

    evidence_ids, _ = select_independent_evidence(
        records,
        contribution=lambda _: 1.0,
    )

    assert evidence_ids == [1]


def test_hybrid_source_type_takes_precedence_over_flat_role() -> None:
    config = {
        "source_reliability": {
            "assistant": 0.1,
            "llm_reasoning": 0.9,
        },
        "stance_quality": {"asserted": 1.0},
    }
    node = {
        "role": "assistant",
        "source_type": "llm_reasoning",
        "stance": "asserted",
    }

    hybrid_confidence.init_belief_confidence(node, config=config)

    assert node["confidence_history"][0]["confidence_config"]["source"] == (
        "llm_reasoning"
    )
    assert node["confidence"] == pytest.approx(0.95)


def test_unified_prior_uses_distinct_role_and_stance_components() -> None:
    from bcg.config.loader import defaults_dict

    # Provisional BCG anchors; the paper's verbal labels are not calibrated here.
    # Pin packaged defaults instead of inheriting local user/project overrides.
    config = defaults_dict()["pipeline"]["confidence"]
    assert initial_confidence("user", "confirmed", config=config) == pytest.approx(0.893)
    assert initial_confidence("tool", "probable", config=config) == pytest.approx(0.444)
    assert initial_confidence("assistant", "possible", config=config) == pytest.approx(0.432)
    assert initial_confidence("tool", "confirmed", 0.42, config=config) == pytest.approx(0.395)
    assert initial_confidence("user", "unknown", config=config) == pytest.approx(0.500)
    assert initial_confidence("tool", "asserted", config=config) == initial_confidence("tool", "unknown", config=config)


def test_unified_independent_support_uses_discounted_log_likelihood_ratio() -> None:
    evidence = {"role": "tool", "stance": "confirmed", "source_coefficient": 0.88}
    expected_quality = 0.827

    assert unified_confidence.evidence_contribution(evidence) == pytest.approx(
        unified_confidence.normalize_confidence_config()["evidence_log_odds_weight"]
        * math.log(expected_quality / (1 - expected_quality))
    )


def test_authoritative_source_suffix_and_expanded_domain_rules() -> None:
    from bcg.construct.unified.source_policy import classify_url

    assert classify_url("https://www.stats.gov.cn/tjsj/zxfb/202202/t20220227.html")[0] == "primary_official"
    assert classify_url("https://www.gov.uk/government/news/ai-bus")[0] == "primary_official"
    assert classify_url("https://www.oecd.org/publications/report.pdf")[0] == "primary_official"
    assert classify_url("https://digital-strategy.ec.europa.eu/en/policies/ai")[0] == "primary_official"
    assert classify_url("https://www.nature.com/articles/s41467-020-19597-w")[0] == "scholarly_publisher"
    assert classify_url("https://faculty.wcas.northwestern.edu/paper.pdf")[0] == "scholarly_publisher"
    assert classify_url("https://www.ox.ac.uk/research/paper")[0] == "scholarly_publisher"
    assert classify_url("https://some-random-blog.example/post")[0] == "general_web"


def test_default_threshold_and_cross_source_supplements_guardrails() -> None:
    cfg = unified_confidence.normalize_confidence_config()
    assert cfg["relation_propagation"]["input_confidence_threshold"] == pytest.approx(0.50)

    nodes = {
        1: _node(0.827, role="tool", task_role="evidence", source_host="oecd.org", source_id="S1"),
        2: _node(0.827, role="tool", task_role="evidence", source_host="oecd.org", source_id="S1"),
        3: _node(0.733, role="tool", task_role="evidence", source_host="nature.com", source_id="S2"),
        4: _node(0.481, role="assistant", task_role="conclusion"),
        5: _node(0.481, role="assistant", task_role="task"),
        6: _node(0.545, role="tool", task_role="evidence", source_host="blog.example", source_id="S3"),
    }
    relations = [
        # Cross-source tool supplements assistant conclusion -> positive boost
        {"id": 1, "from_id": 1, "to_id": 4, "type": "supplements", "note": "OECD confirms claim"},
        # Same-source deterministic edge -> MUST NOT boost
        {"id": 2, "from_id": 2, "to_id": 1, "type": "supplements", "note": "[same_source:S1] Same PDF"},
        # Same-host without tag -> MUST NOT boost
        {"id": 3, "from_id": 2, "to_id": 1, "type": "supplements", "note": "Another chunk from same host"},
        # Procedural task target -> MUST NOT boost
        {"id": 4, "from_id": 1, "to_id": 5, "type": "supplements", "note": "Addresses task"},
        # Distinct external host supplements tool evidence -> positive boost
        {"id": 5, "from_id": 3, "to_id": 6, "type": "supplements", "note": "Nature corroborates"},
        # Authoritative contradiction lowers confidence at default threshold 0.50
        {"id": 6, "from_id": 1, "to_id": 3, "type": "contradicts", "note": "OECD disagrees with Nature"},
    ]
    unified_confidence.propagate_relation_confidences(nodes, relations, config=cfg, record_history=False)

    assert nodes[4]["confidence"] > 0.481 and nodes[4]["factor_confidence"] > 0.0
    assert nodes[1]["factor_confidence"] == 0.0  # Same-source / same-host did not inflate S1
    assert nodes[5]["factor_confidence"] == 0.0  # Procedural task target did not inflate
    assert nodes[6]["confidence"] > 0.545 and nodes[6]["factor_confidence"] > 0.0
    assert nodes[3]["confidence"] < 0.733 and nodes[3]["factor_confidence"] < 0.0


def test_amplified_multi_source_supplements_and_contradicts_tier_crossings() -> None:
    cfg = unified_confidence.normalize_confidence_config(
        {
            "relation_propagation": {
                "supplements_weight_factor": 1.2,
                "contradicts_weight_factor": 1.6,
                "independent_supplements_cap": 3,
            }
        }
    )
    assert cfg["relation_propagation"]["supplements_weight_factor"] == pytest.approx(1.2)
    assert cfg["relation_propagation"]["contradicts_weight_factor"] == pytest.approx(1.6)
    assert cfg["relation_propagation"]["independent_supplements_cap"] == 3

    nodes = {
        # Authoritative independent corroborators & challenger
        1: _node(0.827, role="tool", task_role="evidence", source_host="oecd.org", source_id="S1"),
        2: _node(0.827, role="tool", task_role="evidence", source_host="worldbank.org", source_id="S2"),
        3: _node(0.827, role="tool", task_role="evidence", source_host="oecd.org", source_id="S1b"),
        4: _node(0.880, role="tool", task_role="evidence", source_host="stats.gov.cn", source_id="S3"),
        # Target A: medium general-web node (0.545) corroborated by TWO distinct hosts -> crosses >= 0.70!
        10: _node(0.545, role="tool", task_role="evidence", source_host="blog.example", source_id="S10"),
        # Target B: medium general-web node (0.545) corroborated by TWO nodes from SAME host (oecd.org) -> deduplicated!
        11: _node(0.545, role="tool", task_role="evidence", source_host="news.example", source_id="S11"),
        # Target C: scholarly high-conf node (0.733) contradicted by official stats.gov.cn -> demoted below 0.70!
        12: _node(0.733, role="tool", task_role="evidence", source_host="nature.com", source_id="S12"),
    }
    relations = [
        {"id": 1, "from_id": 1, "to_id": 10, "type": "supplements", "note": "OECD confirms"},
        {"id": 2, "from_id": 2, "to_id": 10, "type": "supplements", "note": "World Bank confirms"},
        {"id": 3, "from_id": 1, "to_id": 11, "type": "supplements", "note": "OECD excerpt 1"},
        {"id": 4, "from_id": 3, "to_id": 11, "type": "supplements", "note": "OECD excerpt 2 same host"},
        {"id": 5, "from_id": 4, "to_id": 12, "type": "contradicts", "note": "Official data contradicts"},
    ]
    unified_confidence.propagate_relation_confidences(
        nodes, relations, config=cfg, record_history=False
    )

    # 2 distinct independent hosts promote medium 0.545 across the 0.70 high-confidence tier
    assert nodes[10]["confidence"] >= 0.70
    # Same-host corroborators are deduplicated (strictly weaker than 2 distinct hosts)
    assert nodes[11]["confidence"] < nodes[10]["confidence"]
    assert nodes[11]["confidence"] < 0.70
    # Substantive authoritative contradiction demotes 0.733 below 0.70
    assert nodes[12]["confidence"] < 0.70


def test_calibrated_v3_supplements_promotes_two_scholarly_and_dedups_subdomains() -> None:
    cfg = unified_confidence.normalize_confidence_config(
        {
            "relation_propagation": {
                "supplements_weight_factor": 1.70,
                "contradicts_weight_factor": 1.80,
                "independent_supplements_cap": 3,
            }
        }
    )
    nodes = {
        1: _node(0.733, role="tool", task_role="evidence", source_host="nature.com"),
        2: _node(0.733, role="tool", task_role="evidence", source_host="sciencedirect.com"),
        3: _node(0.733, role="tool", task_role="evidence", source_host="docs.nature.com"),
        4: _node(0.545, role="tool", task_role="evidence", source_host="blog1.example"),
        5: _node(0.545, role="tool", task_role="evidence", source_host="blog2.example"),
        # Target A: general web (0.545) corroborated by TWO distinct scholarly hosts -> crosses >= 0.70
        10: _node(0.545, role="tool", task_role="evidence", source_host="target-a.example"),
        # Target B: general web (0.545) corroborated by two subdomains of SAME site (nature.com & docs.nature.com) -> deduplicated (< 0.70)
        11: _node(0.545, role="tool", task_role="evidence", source_host="target-b.example"),
        # Target C: general web (0.545) corroborated by TWO weak general-web hosts -> stays < 0.70 (no echo chamber)
        12: _node(0.545, role="tool", task_role="evidence", source_host="target-c.example"),
        # Target D: scholarly (0.733) contradicted by another scholarly (0.733) -> demoted below 0.70
        13: _node(0.733, role="tool", task_role="evidence", source_host="springer.com"),
    }
    relations = [
        {"id": 1, "from_id": 1, "to_id": 10, "type": "supplements"},
        {"id": 2, "from_id": 2, "to_id": 10, "type": "supplements"},
        {"id": 3, "from_id": 1, "to_id": 11, "type": "supplements"},
        {"id": 4, "from_id": 3, "to_id": 11, "type": "supplements"},
        {"id": 5, "from_id": 4, "to_id": 12, "type": "supplements"},
        {"id": 6, "from_id": 5, "to_id": 12, "type": "supplements"},
        {"id": 7, "from_id": 1, "to_id": 13, "type": "contradicts"},
    ]
    unified_confidence.propagate_relation_confidences(
        nodes, relations, config=cfg, record_history=False
    )
    assert nodes[10]["confidence"] >= 0.70
    assert nodes[11]["confidence"] < 0.70
    assert nodes[12]["confidence"] < 0.60
    assert nodes[13]["confidence"] < 0.70


def test_depends_on_does_not_boost_non_factual_task_or_plan_nodes() -> None:
    cfg = unified_confidence.normalize_confidence_config()
    nodes = {
        1: _node(0.827, role="tool", task_role="evidence", source_host="oecd.org"),
        2: _node(0.677, role="assistant", task_role="task"),
        3: _node(0.677, role="assistant", task_role="plan"),
        4: _node(0.677, role="assistant", task_role="progress"),
        5: _node(0.481, role="assistant", task_role="conclusion"),
    }
    relations = [
        {"id": 1, "from_id": 2, "to_id": 1, "type": "depends_on"},
        {"id": 2, "from_id": 3, "to_id": 1, "type": "depends_on"},
        {"id": 3, "from_id": 4, "to_id": 1, "type": "depends_on"},
        {"id": 4, "from_id": 5, "to_id": 1, "type": "depends_on"},
    ]
    unified_confidence.propagate_relation_confidences(
        nodes, relations, config=cfg, record_history=False
    )
    assert nodes[2]["factor_confidence"] == 0.0 and nodes[2]["confidence"] == pytest.approx(0.677)
    assert nodes[3]["factor_confidence"] == 0.0 and nodes[3]["confidence"] == pytest.approx(0.677)
    assert nodes[4]["factor_confidence"] == 0.0 and nodes[4]["confidence"] == pytest.approx(0.677)
    # Substantive assistant conclusion still gets boosted normally!
    assert nodes[5]["factor_confidence"] > 0.0 and nodes[5]["confidence"] > 0.481


def test_bayesian_multisource_directed_triangulation_and_guardrails() -> None:
    cfg = unified_confidence.normalize_confidence_config(
        {"relation_propagation": {"corroboration_mode": "bayesian_multisource"}}
    )
    assert cfg["relation_propagation"]["corroboration_mode"] == "bayesian_multisource"

    nodes = {
        # k=1 uncorroborated general-web node stays strictly at 0.545 (zero single-source inflation)
        0: _node(0.545, role="tool", task_role="evidence", source_host="solo.example"),
        # k=2 (m=1 single corroborator): directed entailment lifts target 1 within medium (< 0.70),
        # while corroborator 2 (from_id) does NOT receive reverse authority back-wash
        1: _node(0.545, role="tool", task_role="evidence", source_host="site-a.org"),
        2: _node(0.545, role="tool", task_role="evidence", source_host="site-b.net"),
        # k=3 (m=2 distinct external general-web corroborators): star hub 10 crosses >= 0.70 via 3-site triangulation!
        10: _node(0.545, role="tool", task_role="evidence", source_host="hub.org"),
        11: _node(0.545, role="tool", task_role="evidence", source_host="spoke1.net"),
        12: _node(0.545, role="tool", task_role="evidence", source_host="spoke2.com"),
        # k=2 (m=1 single scholarly/official corroborator on 0.545): target 20 rises in medium (< 0.70),
        # preventing a single search-snippet pair from saturating high-tier early-stop!
        20: _node(0.545, role="tool", task_role="evidence", source_host="report.org"),
        21: _node(0.733, role="tool", task_role="evidence", source_host="nature.com"),
        # Subdomain deduplication: nature.com + docs.nature.com count as 1 site (stays < 0.70, identical to single site)
        30: _node(0.545, role="tool", task_role="evidence", source_host="target-sub.org"),
        31: _node(0.733, role="tool", task_role="evidence", source_host="docs.nature.com"),
        # Open-domain general-web contradiction (0.545 vs 0.545): target drops < 0.50 into low tier
        40: _node(0.545, role="tool", task_role="evidence", source_host="sete.gr"),
        41: _node(0.545, role="tool", task_role="evidence", source_host="statistics.gr"),
        # Debunked neighbor guardrail: 51 (0.545) debunked by official 52 (0.827) (< 0.50) must NOT boost 50
        50: _node(0.545, role="tool", task_role="evidence", source_host="echo.org"),
        51: _node(0.545, role="tool", task_role="evidence", source_host="debunked.net"),
        52: _node(0.827, role="tool", task_role="evidence", source_host="oecd.org"),
        # Assistant internal conjecture (0.432) supplemented by official tool (0.827) stays conservative (< 0.55),
        # while confirmed assistant synthesis (0.677) grounded on 3-site corroborated hub 10 crosses >= 0.70.
        60: _node(0.432, role="assistant", task_role="conclusion"),
        61: _node(0.677, role="assistant", task_role="conclusion"),
        # Unattributed mixed batch tool node (no verified source_host/url) cannot falsely claim cross-site boost
        70: _node(0.470, role="tool", task_role="evidence", source_category="mixed_or_unattributed"),
    }
    relations = [
        {"id": 1, "from_id": 2, "to_id": 1, "type": "supplements"},
        {"id": 2, "from_id": 11, "to_id": 10, "type": "supplements"},
        {"id": 3, "from_id": 12, "to_id": 10, "type": "supplements"},
        {"id": 4, "from_id": 21, "to_id": 20, "type": "supplements"},
        {"id": 5, "from_id": 21, "to_id": 30, "type": "supplements"},
        {"id": 6, "from_id": 31, "to_id": 30, "type": "supplements"},
        {"id": 7, "from_id": 41, "to_id": 40, "type": "contradicts", "weight": 0.5},
        {"id": 8, "from_id": 51, "to_id": 50, "type": "supplements"},
        {"id": 9, "from_id": 52, "to_id": 51, "type": "contradicts", "weight": 0.5},
        {"id": 10, "from_id": 52, "to_id": 60, "type": "supplements"},
        {"id": 11, "from_id": 61, "to_id": 10, "type": "depends_on", "weight": 0.5},
        {"id": 12, "from_id": 52, "to_id": 70, "type": "supplements"},
    ]

    assert unified_confidence.relation_affected_node_ids(relations[0], config=cfg) == [1]
    unified_confidence.propagate_relation_confidences(
        nodes, relations, config=cfg, record_history=False
    )

    assert nodes[0]["confidence"] == pytest.approx(0.545)
    assert 0.62 < nodes[1]["confidence"] < 0.70
    assert nodes[2]["confidence"] == pytest.approx(0.545)
    assert nodes[10]["confidence"] >= 0.70
    assert 0.65 < nodes[20]["confidence"] < 0.70
    assert nodes[30]["confidence"] == pytest.approx(nodes[20]["confidence"])
    assert nodes[40]["confidence"] < 0.50
    assert nodes[51]["confidence"] < 0.50
    assert nodes[50]["confidence"] == pytest.approx(0.545)
    assert 0.432 < nodes[60]["confidence"] < 0.55
    assert nodes[61]["confidence"] >= 0.70
    assert nodes[70]["confidence"] == pytest.approx(0.470)


def test_unbacked_assistant_conjecture_cannot_reverse_penalize_external_tool_observation() -> None:
    cfg = unified_confidence.normalize_confidence_config(
        {"relation_propagation": {"corroboration_mode": "bayesian_multisource"}}
    )
    nodes = {
        # Step 1 unbacked assistant guess (prior ~0.677) vs Step 12 external Wikipedia observation (0.545)
        2: _node(0.677, role="assistant", task_role="evidence"),
        10: _node(0.545, role="tool", task_role="evidence", source_host="en.wikipedia.org"),
        # Externally grounded assistant synthesis (depends_on official tool 21) challenging general-web tool 22
        20: _node(0.677, role="assistant", task_role="conclusion"),
        21: _node(0.827, role="tool", task_role="evidence", source_host="elections.ny.gov"),
        22: _node(0.545, role="tool", task_role="evidence", source_host="blog.example"),
    }
    relations = [
        {"id": 1, "from_id": 2, "to_id": 10, "type": "contradicts", "weight": 0.5},
        {"id": 2, "from_id": 10, "to_id": 2, "type": "contradicts", "weight": 0.5},
        {"id": 3, "from_id": 20, "to_id": 21, "type": "depends_on", "weight": 0.5},
        {"id": 4, "from_id": 20, "to_id": 22, "type": "contradicts", "weight": 0.5},
    ]
    unified_confidence.propagate_relation_confidences(
        nodes, relations, config=cfg, record_history=False
    )
    # External tool observation 10 is NOT penalized by unbacked assistant conjecture 2,
    # whereas unbacked assistant conjecture 2 IS debunked by external tool observation 10!
    assert nodes[10]["confidence"] == pytest.approx(0.545)
    assert nodes[2]["confidence"] < 0.50
    # Assistant synthesis 20 backed by external official tool 21 legitimately challenges tool 22
    assert nodes[22]["confidence"] < 0.50
