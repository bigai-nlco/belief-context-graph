import json

import pytest

from tools.case_study_studio.run_cost import graph_cost, usage_cost
from tools.case_study_studio.tests.test_control import build_fixture, write


def test_cache_long_context_actual_zero_and_missing_are_distinct():
    u = {"input_tokens": 1000, "output_tokens": 100, "reasoning_tokens": 80,
         "input_tokens_details": {"cached_tokens": 700, "cache_write_tokens": 100}}
    assert usage_cost(u, "gpt-6-luna")["estimated_usd"] == pytest.approx((20+7+12.5+50)/1e6)
    assert usage_cost({"input_tokens": 272001, "output_tokens": 1}, "gpt-6-sol")["estimated_usd"] == pytest.approx((272001*4+15)/1e6)
    assert usage_cost({"cost": 0}, "unknown")["priced_calls"] == 1
    assert usage_cost(u, "unknown")["unpriced_calls"] == 1
    assert usage_cost(u, "Qwen3.5-9B")["estimated_calls"] == 0


def test_graph_cost_routes_organizer_and_excludes_embeddings():
    label = {"input_tokens": 1000, "output_tokens": 0, "total_cost": 0., "n_calls": 1}
    g = {"by_label": {"t1.extract:user": label, "t2.task_state_organizer": label,
                      "embedding:t2": label, "t3.decisions:role": label,
                      "t4.extract": dict(label, n_calls=2, cost_reported_calls=1, total_cost=.2)}}
    c = graph_cost(g, "gpt-6-luna", "gpt-6-sol")
    assert c["reported_usd"] == .2 and c["estimated_usd"] == pytest.approx(.0021)
    assert (c["priced_calls"], c["unpriced_calls"]) == (3, 2)


def test_live_and_final_cost_include_only_agent_and_graph(tmp_path):
    studio = build_fixture(tmp_path)
    trial = studio.results / "offline-smoke/drb2/trials/5"
    def lines(*items):
        return "".join(json.dumps(i)+"\n" for i in items)
    def snapshot(cost):
        return {"cost":{"currency":"USD","reported_calls":1,"complete":True,"provider_reported":cost}}
    write(trial, "agent/trajectories/react_agent.jsonl", lines({"t":"llm","usage":{"cost":.04}}))
    write(trial, "agent/bcg/requests.jsonl", lines(*({"graph_usage_cumulative":snapshot(n)} for n in (.01,.03))))
    write(trial, "judge/attempts/a.jsonl", lines({"usage":{"cost":.02}},{"usage":{"cost":.03}}))
    def cost():
        return next(t for t in studio.detail(1)["tasks"] if t["id"]=="5")["cost"]
    live = cost()
    assert cost() == live
    assert set(live) == {"agent", "graph"}
    assert [live[k]["reported_usd"] for k in ("agent","graph")] == pytest.approx([.04,.03])
    write(trial, "result.json", {"status":"completed","usage":{"graphs":[{"usage":snapshot(.07)}]}})
    assert cost()["graph"]["reported_usd"] == .07
    assert set(studio.detail(1)["cost"]) == {"agent", "graph"}


def test_scoring_and_regrading_do_not_change_run_cost(tmp_path):
    studio = build_fixture(tmp_path)
    run = studio.results / "offline-smoke"
    before = studio.detail(1)["cost"]
    usage = {"promptTokenCount": 1000, "candidatesTokenCount": 100}
    write(run, "drb2/trials/5/judge/drb2_rubric.json", {"result": {"usage_metadata_per_batch": [usage]}})
    assert studio.detail(1)["cost"] == before
    records = [{"usage": usage}, {"judge_model": "gpt-5.5", "usage": {**usage, "cost": 0.04}}]
    write(run, "drb2/trials/5/judge/attempts/example.jsonl",
          "".join(json.dumps(row) + "\n" for row in records))
    assert studio.detail(1)["cost"] == before
