"""Offline DSQA recovery checks for partial responses and stale grades."""
import asyncio
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.public.runner import run_deepsearchqa as runner


@pytest.fixture
def scoped_suite(tmp_path):
    data = tmp_path / "dataset.jsonl"
    data.write_text('{"task_id":"3"}\n{"task_id":"1"}\n{"task_id":"2"}\n')
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    order = {"data_sha256": digest, "task_ids": ["3", "1", "2"]}
    runner.write_json(tmp_path / "dsqa_task_order.json", order)
    runner.write_json(tmp_path / "dsqa_scope.json", {**order, "task_ids": ["3", "1"], "limit": 2})
    return tmp_path / "lane" / "dsqa", data, order


def test_scope_checks_original_prefix_and_existing_manifest(scoped_suite):
    output, data, order = scoped_suite
    rows = runner.load_dsqa_rows(data)
    assert runner.verify_order(output, data, rows[:2]) == ["3", "1"]
    for bad in (rows, rows[:1], rows[1:], rows[1::-1]):
        with pytest.raises(ValueError):
            runner.verify_order(output, data, bad)
    runner.write_json(output / "run.json", order)
    with pytest.raises(ValueError, match="Existing"):
        runner.verify_order(output, data, rows[:2])


@pytest.mark.parametrize("limit,ids", [(0, []), (4, ["3", "1", "2"]), (True, ["3"]), (2, ["1", "2"])])
def test_invalid_scope_fails_closed(scoped_suite, limit, ids):
    output, data, order = scoped_suite
    runner.write_json(data.parent / "dsqa_scope.json", {**order, "limit": limit, "task_ids": ids})
    with pytest.raises(ValueError):
        runner.suite_task_ids(output, data)


def test_scope_rejects_outside_worker_and_judge(scoped_suite, monkeypatch):
    output, data, order = scoped_suite
    runner.write_json(output / "run.json", {**order, "data_file": str(data), "task_ids": ["3", "1"]})
    with pytest.raises(ValueError, match="outside"):
        runner._worker(output, "2")
    judge = AsyncMock()
    monkeypatch.setattr(runner, "grade_trial", judge)
    args = SimpleNamespace(out=output, data_file=data, task_ids="2", workers=1, force=False)
    with pytest.raises(ValueError, match="outside"):
        asyncio.run(runner.run_judge_only(args))
    judge.assert_not_awaited()


@pytest.mark.parametrize("status", ["timeout", "worker_error", "agent_error", "graph_fallback", "empty_answer"])
@pytest.mark.parametrize("force", [False, True])
def test_failed_attempt_is_never_sent_to_judge(tmp_path, monkeypatch, status, force):
    judge = AsyncMock()
    monkeypatch.setattr(runner, "score_deepsearchqa_full", judge)
    trial = tmp_path / "trials" / "1"
    trial.mkdir(parents=True)
    path = trial / "result.json"
    runner.write_json(path, {"task_id": "1", "status": status, "predicted_answer": "partial",
                             "scoring_status": "pending_judge"})
    prior = path.read_bytes()
    rec = asyncio.run(runner.grade_trial(tmp_path, {"task_id": "1"}, force=force))
    assert rec["scoring_status"] == "not_judged"
    assert path.read_bytes() == prior
    assert not (trial / "judge").exists()
    judge.assert_not_awaited()


def test_summary_excludes_legacy_positive_grade_on_failed_attempt(tmp_path):
    rows = [{"task_id": "1"}, {"task_id": "2"}]
    for row, status, score in zip(rows, ["agent_error", "completed"], [1, 0]):
        t = tmp_path / "trials" / row["task_id"]
        t.mkdir(parents=True)
        runner.write_json(t / "result.json", {
            **row, "status": status, "scoring_status": "scored", "is_correct": bool(score),
            "dsqa_metrics": {"f1": score, "precision": score, "recall": score, "category": "test"},
        })
    summary = runner.summarize(tmp_path, rows)
    assert summary["finished"] == 2
    assert summary["scored"] == 1
    assert summary["scoring_counts"] == {"not_judged": 1, "scored": 1}
    assert summary["overall"]["f1"] == summary["overall"]["fully_correct"] == 0
