"""Semantic extraction for reading-tool bodies (web_fetch / read_source / ...)."""

from __future__ import annotations

import json

from bcg.construct._shared.tool_results import (
    compact_tool_result,
    parse_source_body,
    parse_tool_result,
)
from bcg.construct.unified import extract, stream

PAGE = "\n".join(
    [
        "Source: https://example.org/study",
        "Source ID: S6",
        "Title: Online learning outcomes in Spain",
        "120 lines, 9000 characters; cached source.",
        "Read-only Python file: /sources/S6.txt",
        "Cached text (1-based lines; 0-based column offsets):",
        "L21: Garcia et al. (2021) surveyed 1,245 undergraduates at the University of Madrid.",
        "L22: Mean exam scores rose from 6.8 to 7.3 (95% CI 0.2-0.8, p = 0.01) after the move online.",
        "L23: Students reported lower satisfaction (42% satisfied versus 61% before the pandemic).",
        'Continue: read_source(source_id="S6", start_line=24, start_column=0).',
        "Access record: 230 newly returned characters; returned text is recorded across turns.",
    ]
)


def _wire(name: str, call_id: str, content: str) -> str:
    return (
        "<tool_result>"
        + json.dumps({"name": name, "tool_call_id": call_id, "content": content})
        + "</tool_result>"
    )


def _search_body() -> str:
    return (
        "## Search Results\n[1] **Museum opens**\nThe museum opened in 2024.\n"
        "URL: https://example.org/museum\n"
    )


def test_parse_source_body_strips_header_and_scaffolding():
    source = parse_source_body(PAGE)
    assert (source.source_id, source.url, source.title) == (
        "S6",
        "https://example.org/study",
        "Online learning outcomes in Spain",
    )
    assert source.has_header and not source.partial
    assert source.text.startswith("L21: Garcia et al. (2021)")
    for noise in ("Read-only Python", "Cached text", "Continue:", "Access record", "Source ID"):
        assert noise not in source.text

    find = (
        "Source: https://example.org/a\nSource ID: S2\nTitle: https://example.org/a\n"
        "10 lines, 900 characters; partial source (upstream/cache limit).\n"
        "Read-only Python file: /sources/S2.txt\n"
        "Search mode: any; 1 matching lines; offset=0; newly returned characters=50.\n"
        "L7 column 3 [2/2 terms match the full line]: The ratio was 3:1 in 2022."
    )
    parsed = parse_source_body(find)
    assert parsed.partial and parsed.title is None
    assert parsed.text == "L7: The ratio was 3:1 in 2022."

    plain = parse_source_body("mean = 4.2\nn = 30")
    assert not plain.has_header and plain.text == "mean = 4.2\nn = 30"


def test_rule_node_spends_budget_on_body_with_source_tag():
    parsed = parse_tool_result(_wire("read_source", "c1", PAGE))
    belief, _items, _entities = compact_tool_result(parsed, max_results=1, max_snippet_chars=120)
    assert belief.startswith("The read_source tool returned: [S6 https://example.org/study] L21: Garcia")
    assert "Read-only Python file" not in belief and "Source ID" not in belief
    assert len(belief) < 120 + 100


def test_body_candidates_exclude_lists_errors_skips_and_short_output():
    assert extract.body_tool_result_candidate(_wire("read_source", "c", PAGE)) is not None
    assert extract.body_tool_result_candidate(_wire("web_search", "c", _search_body())) is None
    assert extract.body_tool_result_candidate(_wire("bcg_recover", "c", PAGE)) is None
    skipped = "[tool call skipped] exceeded the per-turn tool-call cap of 5; " * 10
    assert extract.body_tool_result_candidate(_wire("web_fetch", "c", skipped)) is None
    assert extract.body_tool_result_candidate(_wire("run_python_code", "c", "42")) is None
    table = "\n".join(f"2020-01-{d:02d},{d * 1.5:.2f},{d * 0.7:.2f}" for d in range(1, 31))
    # Code output keeps its verbatim rule node unless explicitly opted in.
    assert extract.body_tool_result_candidate(_wire("run_python_code", "c", table)) is None
    assert extract.body_tool_result_candidate(_wire("run_python_code", "c", table), ["run_python_code"]) is not None
    error = (
        "<tool_result>"
        + json.dumps({"name": "web_fetch", "tool_call_id": "c", "content": PAGE, "is_error": True})
        + "</tool_result>"
    )
    assert extract.body_tool_result_candidate(error) is None
    assert extract.body_tool_result_candidate(_wire("read_source", "c", PAGE), ["web_fetch"]) is None


def test_body_batch_preserves_numbers_and_appends_provenance(monkeypatch):
    prompts: list[str] = []

    def respond(_client, _model, prompt, **_kw):
        prompts.append(prompt)
        return json.dumps(
            {
                "items": [
                    {
                        "item_index": 0,
                        "beliefs": [
                            {
                                "belief": "Garcia et al. (2021) found mean exam scores rose from 6.8 to 7.3 (95% CI 0.2-0.8) among 1,245 undergraduates.",
                                "stance": "confirmed",
                                "entities": ["Garcia et al."],
                            }
                        ],
                    },
                    {"item_index": 1, "beliefs": [{"belief": "ignored: not a candidate"}]},
                ]
            }
        )

    monkeypatch.setattr(extract.llm, "call_model", respond)
    items = [
        {"content": _wire("read_source", "c1", PAGE)},
        {"content": _wire("web_search", "c2", _search_body())},
    ]
    results = extract.extract_body_tool_result_nodes_batch(
        None, "graph", items=items, mode="excerpt", task="Review online learning", max_facts=5
    )
    assert results[1] is None
    node = results[0]["nodes"][0]
    assert node["extraction_method"] == "compact_llm_body_result"
    assert node["belief"].endswith("[S6 https://example.org/study]")
    assert "6.8 to 7.3" in node["belief"] and node["tool_call_id"] == "c1"
    assert node["tool_name"] == "read_source" and node["stance"] == "confirmed"
    (prompt,) = prompts
    assert "Review online learning" in prompt and "Read-only Python file" not in prompt
    assert "Museum opens" not in prompt


def test_body_batch_failure_returns_none(monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("down")

    monkeypatch.setattr(extract.llm, "call_model", boom)
    items = [{"content": _wire("read_source", "c1", PAGE)}]
    assert extract.extract_body_tool_result_nodes_batch(None, "g", items=items, mode="excerpt") == [None]
    monkeypatch.setattr(extract.llm, "call_model", lambda *a, **k: '{"items":[{"item_index":0,"beliefs":[]}]}')
    assert extract.extract_body_tool_result_nodes_batch(None, "g", items=items, mode="excerpt") == [None]


def test_body_text_is_clipped_to_budget(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(
        extract.llm, "call_model", lambda _c, _m, prompt, **_k: seen.append(prompt) or "{}"
    )
    long_page = PAGE + "\n" + "\n".join(f"L{n}: filler sentence number {n}." for n in range(30, 900))
    extract.extract_body_tool_result_nodes_batch(
        None, "g", items=[{"content": _wire("web_fetch", "c", long_page)}], mode="excerpt", body_chars=1000
    )
    assert "text clipped for extraction" in seen[0] and "filler sentence number 800" not in seen[0]


def _builder(tmp_path, **options):
    opts = stream.StreamOptions(incremental_merge=False, evidence_mode="excerpt")
    opts.apply_belief_graph_config({"tool_results": options})
    return stream.StreamingBeliefBuilder(
        client=None, model="graph", options=opts, item_id="body", out_dir=tmp_path
    )


def _respond_factory(prompts: list[str]):
    def respond(_client, _model, prompt, **_kw):
        prompts.append(prompt)
        if prompt.startswith("You distill tool outputs"):
            return json.dumps(
                {
                    "items": [
                        {
                            "item_index": 0,
                            "beliefs": [
                                {"belief": "Garcia et al. (2021) surveyed 1,245 undergraduates.", "stance": "confirmed", "entities": ["Garcia et al."]},
                                {"belief": "42% of students were satisfied online versus 61% before.", "stance": "confirmed", "entities": []},
                            ],
                        }
                    ]
                }
            )
        if "self-contained facts for EACH item" in prompt:
            fact = {"belief": "The museum opened in 2024.", "stance": "confirmed", "entities": ["museum"], "source_rank": 1}
            return json.dumps({"items": [{"item_index": i, "beliefs": [fact]} for i in (0, 1)]})
        if "current USER turn" in prompt:
            return json.dumps({"beliefs": [{"belief": "Review online learning.", "stance": "confirmed", "entities": [], "supporting_sentence_indices": [0]}]})
        return '{"relations":[]}'

    return respond


def _assistant() -> str:
    return (
        '<tool_call>{"name":"read_source","arguments":{"source_id":"S6","start_line":21},"id":"c1"}</tool_call>'
        '<tool_call>{"name":"web_search","arguments":{"query":"museum"},"id":"c2"}</tool_call>'
    )


def test_assistant_batch_routes_bodies_to_body_quota(tmp_path, monkeypatch):
    prompts: list[str] = []
    monkeypatch.setattr(extract.llm, "call_model", _respond_factory(prompts))
    builder = _builder(tmp_path, max_body_calls=5, max_semantic_calls=5)
    builder.ingest_turn("user", "Review online learning.")
    tools = [_wire("read_source", "c1", PAGE), _wire("web_search", "c2", _search_body())]
    assert builder.prepare_assistant_tool_result_batch(_assistant(), tools) == 3
    builder.ingest_turn("assistant", _assistant())
    for content in tools:
        builder.ingest_turn("tool", content)

    nodes = builder.graph.active()
    body = [n for n in nodes if n.get("extraction_method") == "compact_llm_body_result"]
    assert [n["tool_result_fact_index"] for n in body] == [0, 1]
    assert all(n["tool_call_id"] == "c1" and n["tool_name"] == "read_source" for n in body)
    assert body[0]["belief"].endswith("[S6 https://example.org/study]")
    assert body[0].get("source_id") == "S6"
    assert any(n.get("extraction_method") == "compact_llm_tool_result" for n in nodes)
    assert builder._body_tool_result_calls == 1 and builder._semantic_tool_result_calls == 1
    body_prompt = next(p for p in prompts if p.startswith("You distill tool outputs"))
    assert "Review online learning." in body_prompt
    # The deterministic Tool Call -> Tool Result pairing covers body facts.
    call_ids = {n["id"] for n in nodes if n.get("extraction_method") == "rule_tool_call" and n.get("tool_call_id") == "c1"}
    body_ids = {n["id"] for n in body}
    relations = builder.graph.snapshot()["relations"]
    paired = {r["from_id"] for r in relations if r["type"] == "depends_on" and r["to_id"] in call_ids}
    assert body_ids <= paired


def test_body_quota_zero_keeps_rule_nodes_and_quota_exhausts(tmp_path, monkeypatch):
    prompts: list[str] = []
    monkeypatch.setattr(extract.llm, "call_model", _respond_factory(prompts))
    builder = _builder(tmp_path, max_semantic_calls=0)
    builder.ingest_turn("user", "Review online learning.")
    builder.ingest_turn("tool", _wire("read_source", "c1", PAGE))
    assert not any(p.startswith("You distill tool outputs") for p in prompts)
    rule = [n for n in builder.graph.active() if n.get("extraction_method") == "rule_tool_result"]
    assert rule and "[S6 https://example.org/study]" in rule[0]["belief"]

    builder2 = _builder(tmp_path / "b2", max_body_calls=1, max_semantic_calls=0)
    builder2.ingest_turn("user", "Review online learning.")
    builder2.ingest_turn("tool", _wire("read_source", "c1", PAGE))
    builder2.ingest_turn("tool", _wire("read_source", "c3", PAGE.replace("S6", "S7")))
    methods = [n.get("extraction_method") for n in builder2.graph.active() if n.get("role") == "tool"]
    assert methods.count("compact_llm_body_result") == 2 and methods.count("rule_tool_result") == 1
    assert builder2._body_tool_result_calls == 1


def test_options_round_trip_body_settings():
    opts = stream.StreamOptions()
    assert opts.tool_result_max_body_calls == 0
    opts.apply_belief_graph_config(
        {"tool_results": {"max_body_calls": 80, "body_chars": 500, "body_max_facts": 6, "body_tools": ["web_fetch"]}}
    )
    data = opts.to_dict()
    assert data["tool_result_max_body_calls"] == 80
    assert data["tool_result_body_chars"] == 1000
    assert data["tool_result_body_max_facts"] == 6
    assert data["tool_result_body_tools"] == ["web_fetch"]
