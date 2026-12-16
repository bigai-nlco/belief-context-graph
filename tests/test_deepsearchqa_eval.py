"""Tests for DeepSearchQA set-answer judging pass-through, anti-leakage policy, and 3-way runner contract."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.public.judges import score_answer, verify_answer
from benchmarks.public.reports.clm.worker import instruction as clm_worker_instruction
from benchmarks.public.reports.models import BenchmarkTask
from benchmarks.public.reports.runtime import DEEPSEARCHQA_NAME, ReportPolicy, report_filesystem_note, report_policy


@pytest.mark.asyncio
async def test_deepsearchqa_answer_type_passthrough_to_judge(monkeypatch: Any) -> None:
    from benchmarks.public.judges import deepsearchqa as dsqa_mod

    captured_prompts: list[str] = []

    async def fake_judge_once(prompt: str) -> tuple[str, dict[str, Any]]:
        captured_prompts.append(prompt)
        return "INCORRECT", {"correctness": {"Belgium": True, "France": False}, "excessive": ["Italy"]}

    monkeypatch.setattr(dsqa_mod, "_call_deepsearchqa_judge_once", fake_judge_once)

    verdict, f1 = await score_answer(
        "deepsearchqa",
        "Which countries qualify?",
        "Belgium, France",
        "Belgium, Italy",
        answer_type="Set Answer",
    )
    assert verdict == "INCORRECT"
    assert f1 == pytest.approx(0.5)
    assert "Prompt Type: Set Answer" in captured_prompts[-1]

    v2 = await verify_answer(
        "deepsearchqa",
        "Which single country qualifies?",
        "New Zealand",
        "New Zealand",
        answer_type="Single Answer",
    )
    assert v2 == "INCORRECT"  # fake_judge_once returns INCORRECT
    assert "Prompt Type: Single Answer" in captured_prompts[-1]


def test_deepsearchqa_report_policy_tools_anti_leakage_and_clm_contract(tmp_path: Path) -> None:
    task = BenchmarkTask(
        benchmark=DEEPSEARCHQA_NAME,
        task_id="6",
        question="List all matching items.",
        metadata={},
    )
    policy = ReportPolicy(
        task,
        tmp_path / "worktree",
        tmp_path / "tools.jsonl",
        search_calls=80,
        fetch_calls=80,
    )
    assert policy.web is True
    assert policy.sources is not None
    assert policy.python is not None
    bound_names = [t.name for t in policy.bind([])]
    assert bound_names == ["web_search", "web_fetch", "read_source", "find_in_source", "run_python_code"]

    # Anti-leakage blocklist blocks direct searches or fetches targeting DeepSearchQA dataset/answer keys
    assert policy.blocked("https://huggingface.co/datasets/google/deepsearchqa/resolve/main/DSQA-full.csv") is True
    assert policy.blocked("site:kaggle.com DeepSearchQA answer") is True
    assert policy.blocked("OECD migration foreign-born population 2023") is False

    # QA prompt contract (not long-report Markdown References contract)
    assert "Open-web QA benchmark contract:" in policy.prompt
    assert "finish with References" not in policy.prompt
    with report_policy(policy):
        fs_note = report_filesystem_note()
    assert "Return your complete, direct final answer in your final response" in fs_note

    # CLM worker instruction uses identical 80/80 research tools + /workspace/answer.txt deliverable
    clm_prompt = clm_worker_instruction({
        "benchmark": "deepsearchqa",
        "question": "List all matching items.",
        "search_remaining": 80,
        "fetch_remaining": 80,
    })
    assert "limits of 80 searches and 80 page fetches" in clm_prompt
    assert "/workspace/answer.txt" in clm_prompt
    assert "final References section" not in clm_prompt

    # DRB2 CLM worker instruction remains 100% unchanged
    drb2_prompt = clm_worker_instruction({
        "benchmark": "deepresearch_bench_ii",
        "question": "Write a report.",
        "search_remaining": 50,
        "fetch_remaining": 50,
    })
    assert "/workspace/report.md" in drb2_prompt
    assert "final References section" in drb2_prompt


def test_stratified_100_dataset_integrity_if_present() -> None:
    ds_dir = Path("/home/yofuria/Desktop/BCG/belief-context-graph-deep-research/benchmarks/public/datasets/DeepSearchQA")
    manifest_file = ds_dir / "stratified_100_seed42.json"
    split_file = ds_dir / "stratified_100_seed42.jsonl"
    if not manifest_file.is_file():
        pytest.skip("DeepSearchQA dataset not downloaded in this checkout")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 100
    assert len({r["category"] for r in rows}) == 17
    assert sum(1 for r in rows if r["answer_type"] == "Set Answer") == 65
    assert sum(1 for r in rows if r["answer_type"] == "Single Answer") == 35
    assert [r["task_id"] for r in rows] == manifest["task_ids"]
