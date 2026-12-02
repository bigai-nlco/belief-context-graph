import json
from types import SimpleNamespace

import pytest

from benchmarks.public.runner.run_reports import collect_usage
from workflows.stateful_react_agent.quest import HEADER, QuestCondenser, threshold_for


@pytest.mark.parametrize(("budget", "expected"), [(57344, 45875), (229376, 80000)])
def test_model_window(budget, expected):
    assert threshold_for({"agent": {"max_input_tokens": budget}}) == expected
    with pytest.raises(ValueError):
        threshold_for({"agent": {"max_input_tokens": budget, "quest_threshold_tokens": budget + 1}})


@pytest.mark.asyncio
async def test_roundtrip_failure_and_usage(tmp_path):
    responses = iter(["\x60\x60\x60json\n" + json.dumps({
        "version": "dr_state", "search_queries": [], "visited_sources": [],
        "information_state": {"trusted": [], "untrusted": [], "uncertain": [
            {"id": "C1", "claim": "test", "sources": ["S1"], "reason": "needs checking", "need": "open source"}
        ]}}) + "\n\x60\x60\x60", '{"version":"dr_state"}'])
    requests = []

    class Model:
        async def chat(self, messages, *, tools, timeout):
            assert tools is None and timeout == 5
            requests.append(messages[1]["content"])
            return SimpleNamespace(content=next(responses), usage={"input_tokens": 100, "output_tokens": 10})

    p = QuestCondenser(Model(), tmp_path / "agent/trajectories", {"agent": {"max_input_tokens": 2000}},
                       SimpleNamespace(tokens=300, real_to_estimate_scale=lambda: 1), 5)
    assert not p.should_compact(14, [], 1599) and p.should_compact(1, [], 1600)
    orig = [{"role": "system", "content": "system-only"}, {"role": "user", "content": "task" + HEADER + "user text"}]
    m = orig + [{"role": "assistant", "content": [{"type":"reasoning", "encrypted_content":"opaque-fixture"}],
                 "tool_calls": [{"id":"call1", "function":{"name":"web_search","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"call1","content":"A tool result"}]
    compacted = await p.compact(m, 15)
    assert compacted[0] == orig[0] and len(compacted) == 2
    assert compacted[1]["content"].startswith(orig[1]["content"] + HEADER)
    assert "open source" in compacted[1]["content"] and m[-1]["role"] == "tool"
    assert "system-only" not in requests[0] and "opaque-fixture" not in requests[0]
    next_input = compacted + [{"role":"assistant","content":"More work"}]
    assert await p.compact(next_input, 15) is next_input
    assert requests[1].count("open source") == 1
    usage = collect_usage(tmp_path, mode="quest")
    assert usage["quest_condenser_calls"] == 2 and usage["quest_state_updates"] == 1
    assert usage["combined"]["total_tokens"] == usage["quest_condenser_usage"]["total_tokens"] == 220
