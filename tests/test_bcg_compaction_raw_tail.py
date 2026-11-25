"""BCG Compaction with an opt-in raw tail: last N complete steps stay verbatim. Offline."""
from __future__ import annotations

import copy

import pytest

from tests.test_bcg_recent_steps import TaskGraph
from tests.test_react_bcg import history
from workflows.stateful_react_agent.bcg.runtime import BCGMemory, BCGSettings


def settings(**overrides):
    return BCGSettings.from_react_agent({"context_mode": "bcg_compaction", "bcg": {
        "url": "http://unused", **overrides,
    }})


def test_shared_recent_turns_does_not_leak_into_compaction(monkeypatch):
    monkeypatch.delenv("BCG_COMPACTION_RECENT_TURNS", raising=False)
    # Profiles set recent_turns=2 for recent_steps mode; compaction keeps its own default.
    assert settings(recent_turns=2).recent_turns == 0
    assert settings(compaction_recent_turns=2).recent_turns == 2
    monkeypatch.setenv("BCG_COMPACTION_RECENT_TURNS", "1")
    assert settings().recent_turns == 1
    with pytest.raises(ValueError):
        settings(compaction_recent_turns=-1)


@pytest.mark.asyncio
@pytest.mark.parametrize("retention", [3, "all"])
async def test_raw_tail_is_verbatim_after_graph_blocks(tmp_path, retention):
    backend = TaskGraph()
    memory = BCGMemory(settings(compaction_turns=retention, compaction_recent_turns=2),
                       tmp_path, "raw-tail", backend=backend, render_style="v1")
    original = history(10)
    before = copy.deepcopy(original)
    result = await memory.prepare(original)
    event = memory.last_event
    assert not event["fallback"] and original == before
    guide = result[0]["content"]
    assert "The last 2 complete interactions remain verbatim" in guide
    assert "No completed raw Assistant/Tool interactions are retained" not in guide
    # Ten steps: eight are graph-compacted (window applies), the last two stay raw.
    assert event["evicted_steps"] == 8
    steps = event["selector_result"]["agent_step_numbers"]
    assert steps == ([6, 7, 8] if retention == 3 else list(range(1, 9)))
    raw_tail = original[-4:]  # two (assistant, tool) pairs
    assert result[-4:] == raw_tail
    blocks = [m for m in result if str(m.get("content", "")).startswith("<belief_graph>")]
    assert len(blocks) == len(steps)
    # Graph blocks precede the verbatim tail; task state follows the initial user input.
    first_raw = result.index(raw_tail[0])
    assert all(result.index(b) < first_raw for b in blocks)
    assert result[2] == event["task_state_message"]
    # The raw tail has not been written to the graph yet.
    assert len(memory.acknowledged) == 2 + 2 * 8
