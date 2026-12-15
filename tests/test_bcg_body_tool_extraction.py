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
    assert opts.tool_result_body_chars == 20000
    assert opts.tool_result_body_max_facts == 10
    opts.apply_belief_graph_config(
        {"tool_results": {"max_body_calls": 80, "body_chars": 500, "body_max_facts": 6, "body_tools": ["web_fetch"]}}
    )
    data = opts.to_dict()
    assert data["tool_result_max_body_calls"] == 80
    assert data["tool_result_body_chars"] == 1000
    assert data["tool_result_body_max_facts"] == 6
    assert data["tool_result_body_tools"] == ["web_fetch"]


def test_non_search_tools_with_numbered_brackets_are_not_misrouted_to_serp():
    from bcg.construct._shared.tool_results import extract_tool_results

    paper_with_refs = (
        "Source: https://jstor.org/stable/40608220\n"
        "Source ID: S4\n"
        "Title: Collective Memory\n"
        "80 lines, 5400 characters; cached source.\n"
        "Read-only Python file: /sources/S4.txt\n\n"
        "Source: International Journal of Politics, Culture, and Society, June 2009.\n"
        "Findings show collective recall rose 34% across 240 participants in repeated trials.\n"
        "[1] Bartlett, F. C. (1932). Remembering. Cambridge University Press.\n"
        "[2] Hirst, W. (2009). Social contagion of memory.\n"
    )
    parsed_fetch = extract_tool_results(_wire("web_fetch", "cf1", paper_with_refs))
    assert len(parsed_fetch) == 1  # JSTOR 'Source: Journal...' inside body MUST NOT split!
    assert parsed_fetch[0].results == ()  # [1] reference MUST NOT misparse as web_search SERP!
    assert extract.body_tool_result_candidate(_wire("web_fetch", "cf1", paper_with_refs)) is not None

    py_out = "[1] 2019: 6736.2 km\n[2] 2020: 7969.7 km\n[3] 2023: 11224.54 km\n"
    parsed_py = extract_tool_results(_wire("run_python_code", "cp1", py_out))
    assert len(parsed_py) == 1 and parsed_py[0].results == ()


def test_multi_query_web_search_and_multi_url_web_fetch_split_and_retry(tmp_path, monkeypatch):
    prompts: list[str] = []

    def respond(_client, _model, prompt, **_kw):
        prompts.append(prompt)
        if prompt.startswith("You distill tool outputs"):
            payload = json.loads(prompt.split("Items:\n", 1)[1])
            # Simulate a multi-item batch hiccup on first 2-item call (omits item_index=1)
            # to verify per-item isolation retry recovers the second fetched URL!
            if len(payload) == 2:
                return json.dumps({
                    "items": [{
                        "item_index": 0,
                        "beliefs": [{"belief": "CAMET 2023 operating mileage: 11,224.54 km across 59 cities.", "stance": "confirmed", "entities": ["CAMET"]}],
                    }]
                })
            it = payload[0]
            return json.dumps({
                "items": [{
                    "item_index": it["item_index"],
                    "beliefs": [{"belief": "NBS 2023 passenger trips reached 29.47 billion.", "stance": "confirmed", "entities": ["NBS"]}],
                }]
            })
        if "self-contained facts for EACH item" in prompt:
            payload = json.loads(prompt.split("Items:\n", 1)[1])
            return json.dumps({
                "items": [
                    {
                        "item_index": it["item_index"],
                        "beliefs": [{"belief": f"Query ({it['query']}) hit exact stat.", "stance": "confirmed", "entities": ["StVG"], "source_rank": 1}],
                    }
                    for it in payload
                ]
            })
        if "current USER turn" in prompt:
            return json.dumps({"beliefs": [{"belief": "Audit rail and liability.", "stance": "confirmed", "entities": [], "supporting_sentence_indices": [0]}]})
        return '{"relations":[]}'

    monkeypatch.setattr(extract.llm, "call_model", respond)
    builder = _builder(tmp_path, max_body_calls=20, max_semantic_calls=20)
    builder.ingest_turn("user", "Audit rail and liability.")

    asst = (
        '<tool_call>{"name":"web_search","arguments":{"q":["stvg section 7","prodhaftg section 3"]},"id":"cs_multi"}</tool_call>'
        '<tool_call>{"name":"web_fetch","arguments":{"url":["https://camet.org.cn/2023","https://stats.gov.cn/2023"]},"id":"cf_multi"}</tool_call>'
    )
    multi_search_wire = _wire(
        "web_search",
        "cs_multi",
        (
            "## Search Results\n[1] **StVG 7**\nStrict keeper liability.\nURL: https://gesetze.de/stvg\n\n"
            "## Search Results\n[1] **ProdHaftG 3**\nDefect definition.\nURL: https://gesetze.de/prodhaftg\n"
        ),
    )
    page1 = PAGE.replace("S6", "S1").replace("https://example.org/study", "https://camet.org.cn/2023")
    page2 = PAGE.replace("S6", "S2").replace("https://example.org/study", "https://stats.gov.cn/2023")
    multi_fetch_wire = _wire("web_fetch", "cf_multi", page1 + "\n\n" + page2)

    assert builder.prepare_assistant_tool_result_batch(asst, [multi_search_wire, multi_fetch_wire]) == 3
    builder.ingest_turn("assistant", asst)
    builder.ingest_turn("tool", multi_search_wire)
    builder.ingest_turn("tool", multi_fetch_wire)

    active = builder.graph.active()
    search_beliefs = [n["belief"] for n in active if n.get("extraction_method") == "compact_llm_tool_result"]
    assert any("stvg section 7" in b for b in search_beliefs)
    assert any("prodhaftg section 3" in b for b in search_beliefs)

    body_nodes = [n for n in active if n.get("extraction_method") == "compact_llm_body_result"]
    assert len(body_nodes) == 2
    assert {n.get("source_id") for n in body_nodes} == {"S1", "S2"}
    assert {n.get("source_host") for n in body_nodes} == {"camet.org.cn", "stats.gov.cn"}
    nbs_node = next(n for n in body_nodes if n.get("source_id") == "S2")
    assert nbs_node.get("source_category") == "primary_official"
    assert all(n.get("tool_call_id") == "cf_multi" for n in body_nodes)
