"""Run DRB2 / DRBench through FrontierAgent's Default/BCG ReAct or Agent Team.

One process per task isolates runtime registries, task workspaces and Graphs.
`run` collects reports and deterministic diagnostics (`--judge` also grades DRB2 reports). `judge` applies the
official DRB2 rubric protocol to a finished run's saved reports afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
import random
import re
import signal
import sys
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from benchmarks.public.reports import drb2, drb2_judge, drbench
from benchmarks.public.reports.models import BenchmarkTask
from benchmarks.public.reports.prepare import prepare
from benchmarks.public.reports.report_scoring import ReportScoringContext, score_report_task
from benchmarks.public.reports.runtime import ReportPolicy, report_policy
from benchmarks.public.reports.selection import parse_task_ids, select_tasks
from workflows._shared.context_modes import GRAPH_FREE_REACT_MODES, GRAPH_MODES, REACT_MODES

_ROOT = Path(__file__).resolve().parents[3]
_PIPELINES = ("stateful-react-agent", "agent_team", "clm")
_ADAPTER_REVISION = 1


def canonicalize(name: str) -> str:
    if name == "drb2":
        return drb2.NAME
    if name not in {drb2.NAME, drbench.NAME}:
        raise ValueError(f"Unsupported report benchmark: {name}")
    return name


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.chmod(0o600)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_tasks(args: argparse.Namespace) -> list[BenchmarkTask]:
    if args.benchmark == drb2.NAME:
        tasks = drb2.load_tasks(
            args.data_root, data_file=args.data_file, language=args.language, theme=args.theme
        )
    else:
        tasks = drbench.load_tasks(
            args.data_root, data_file=args.data_file, subset=args.subset, difficulty=args.difficulty
        )
    ids = [task.task_id for task in tasks]
    if len(ids) != len(set(ids)) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in ids
    ):
        raise ValueError("Task IDs must be unique and safe directory names.")
    selection = parse_task_ids(args.task_ids, canonicalize=canonicalize)
    unexpected = set(selection.scoped) - {args.benchmark}
    if unexpected:
        raise ValueError(f"Task IDs were scoped to a different benchmark: {sorted(unexpected)}")
    if requested := selection.ids_for(args.benchmark):
        tasks, missing = select_tasks(tasks, requested)
        if missing:
            raise ValueError(f"Unknown or filtered task IDs: {missing}")
    elif args.seed is not None:
        random.Random(args.seed).shuffle(tasks)
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise ValueError("No tasks selected.")
    return tasks


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str, ensure_ascii=False).encode()
    ).hexdigest()


def _token_usage(raw: dict[str, Any]) -> dict[str, int | None]:
    def number(*names: str) -> int | None:
        return next(
            (int(raw[name]) for name in names if isinstance(raw.get(name), (int, float))), None
        )

    inputs = number("input_tokens", "prompt_tokens")
    outputs = number("output_tokens", "completion_tokens")
    total = number("total_tokens")
    if total is None and inputs is not None and outputs is not None:
        total = inputs + outputs
    return {"input_tokens": inputs, "output_tokens": outputs, "total_tokens": total}


def _sum_usage(items: list[dict[str, int | None]]) -> dict[str, int | None]:
    return {
        key: (
            sum(item[key] or 0 for item in items)
            if items and all(item[key] is not None for item in items)
            else None
        )
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }


def collect_usage(trial: Path, *, mode: str = "bcg") -> dict[str, Any]:
    from bcg.core.billing import response_cost

    # Only JSONL llm events, never the duplicate JSON trajectory envelope.
    agent_calls: list[dict[str, int | None]] = []
    summary_calls: list[dict[str, int | None]] = []
    quest_calls: list[dict[str, int | None]] = []
    quest_updates = 0
    charges = []
    fallback_count = 0
    for path in (trial / "agent").rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # abrupt worker termination can leave a partial last line
            if event.get("t") in {"llm", "benchmark_summary", "quest_condenser"}:
                charge = response_cost(None, event.get("usage"))
                if charge is not None:
                    charges.append(charge)
            if event.get("t") == "llm":
                agent_calls.append(_token_usage(event.get("usage") or {}))
            elif event.get("t") == "benchmark_summary":
                summary_calls.append(_token_usage(event.get("usage") or {}))
            elif event.get("t") == "quest_condenser":
                quest_calls.append(_token_usage(event.get("usage") or {}))
                quest_updates += event.get("status") == "applied"
            if path.name == "requests.jsonl" and event.get("fallback"):
                fallback_count += 1
    graphs = []
    for path in (trial / "agent").rglob("state.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if "snapshot" in value and "problem_id" in value:
            raw = (value.get("snapshot") or {}).get("token_usage") or {}
            graphs.append(
                {
                    "path": str(path.relative_to(trial)),
                    "problem_id": value["problem_id"],
                    "usage": raw,
                }
            )
    # Keep total construction usage (including handoff/tail flushes) explicit;
    # online-only counters remain in the native Graph records for separate audit.
    # Current servers nest counts under llm_totals; totals also includes local
    # embedding tokens. Keep legacy flat counters readable without treating
    # embedding work as Graph-model tokens or replacing missing usage with zero.
    graph_usage: dict[str, int | None] = _sum_usage([
        _token_usage(g["usage"].get("llm_totals", g["usage"].get("totals", g["usage"])))
        for g in graphs
    ])
    if mode in (*GRAPH_FREE_REACT_MODES, "clm") and not graphs:
        # No construction is performed in these modes; this is known zero, not
        # missing provider usage. Never hide unexpected Graph records.
        graph_usage = {key: 0 for key in ("input_tokens", "output_tokens", "total_tokens")}
    agent_usage = _sum_usage([*agent_calls, *summary_calls, *quest_calls])
    auxiliary = {}
    if mode == "benchmark_default" or summary_calls:
        auxiliary = {
            "compaction_summary_calls": len(summary_calls),
            "compaction_summary_usage": (
                _sum_usage(summary_calls) if summary_calls else dict.fromkeys(agent_usage, 0)
            ),
        }
    if mode == "quest" or quest_calls:
        auxiliary.update(quest_condenser_calls=len(quest_calls), quest_state_updates=quest_updates,
                         quest_condenser_usage=_sum_usage(quest_calls) if quest_calls else dict.fromkeys(agent_usage, 0),
                         research_agent_usage=_sum_usage(agent_calls))
    return {
        "agent_model_calls": len(agent_calls),
        "agent_cost": {"currency": "USD", "reported_usd": sum(charges) if charges else None,
                       "reported_calls": len(charges),
                       "unpriced_calls": len(agent_calls) + len(summary_calls) + len(quest_calls) - len(charges)},
        **auxiliary,
        "agent": agent_usage,
        "graph": graph_usage,
        "combined": _sum_usage([agent_usage, graph_usage]),
        "graph_fallback_calls": fallback_count,
        "graphs": graphs,
        "accounting": "Observed LLM response usage; missing usage is null, never estimated. Input includes cache. Output includes reasoning. Graph uses llm_totals when available (excluding local embedding tokens) and includes final/handoff flushes.",
    }


async def execute_task(
    task: BenchmarkTask,
    config: dict[str, Any],
    trial: Path,
    *,
    session_factory: Any = None,
) -> dict[str, Any]:
    """Shared worker body; the injectable session seam supports offline tests."""
    from benchmarks.public.core.kernel_adapter import BenchmarkSession

    started = time.monotonic()
    trial.mkdir(parents=True, exist_ok=True)
    policy = ReportPolicy(
        task,
        trial / "sandbox" / "worktree",
        trial / "tools.jsonl",
        search_calls=config["search_calls"],
        fetch_calls=config["fetch_calls"],
        fetch_chars=config["fetch_chars"],
        fetch_provider=config.get("fetch_provider", "direct"),
    )
    meta = {
        "_trial_dir": str(trial),
        "_case_study_defer_export": True,  # package after result.json and the final report
        "profile": config["profile"],
        "pipeline_id": config["pipeline"],
        "benchmark": task.benchmark,
        "question_id": task.task_id,
        "answer_type": "report",
        "_sys_prompt_addendum": policy.prompt,
        # Keep report delivery inside the research agent; no separate writer
        # can accidentally fall back to short-answer extraction.
        "profile_overrides": {"agent": {"reporter": False, "context_mode": config.get("mode", "bcg")}},
    }
    if config.get("mode") == "bcg_compaction":
        bcg_override: dict[str, Any] = {"compaction_turns": config["compaction_turns"]}
        if "compaction_task_state_filter" in config:
            bcg_override["compaction_task_state_filter"] = bool(config["compaction_task_state_filter"])
        if config.get("compaction_task_state_hops") is not None:
            bcg_override["compaction_task_state_hops"] = int(config["compaction_task_state_hops"])
        meta["profile_overrides"]["agent"]["bcg"] = bcg_override
    if config.get("max_turns"):
        meta["profile_overrides"]["agent"].update(
            main_max_turns=config["max_turns"],
            sub_max_turns=config["max_turns"],
        )
    if Path(config["profile"]).is_file():
        import yaml

        meta["profile_inline"] = yaml.safe_load(Path(config["profile"]).read_text())
    status = "completed"
    error = None
    state: dict[str, Any] = {}
    try:
        with report_policy(policy):
            if config["pipeline"] == "clm":
                from benchmarks.public.reports.clm import run_clm

                state = await run_clm(policy, resolve_profile("clm", config["profile"]), config, trial)
            else:
                async with (session_factory or BenchmarkSession)() as session:
                    state = await session.run(
                        policy.instruction(),
                        meta=meta,
                        pipeline_id=config["pipeline"],
                        extra_input={"language": task.metadata.get("language", "auto")},
                    )
    except Exception as exc:
        status, error = "agent_error", type(exc).__name__
    report = str(state.get("final_answer") or state.get("final_content") or "").strip()
    if state.get("stopped_by") == "no_visible_answer":
        # Never export or grade a tool preamble recovered from an earlier turn.
        status, error, report = "empty_report", "no_visible_answer", ""
    elif state.get("llm_error") or state.get("stopped_by") in {
        "llm_error",
        "user_rejected",
        "aborted",
    }:
        status = "agent_error"
        # The workflow returns provider failures in state instead of raising.
        # Keep that cause even when finalization salvaged a partial report.
        error = str(state.get("llm_error") or state.get("llm_error_reason") or state.get("stopped_by"))
    elif not report and status == "completed":
        status = "empty_report"
    (trial / "report.md").write_text(report, encoding="utf-8")
    metrics, scoring_errors = score_report_task(
        task,
        report,
        ReportScoringContext(
            tool_trace=policy.trace,
            blocklist=policy.blocklist,
            citation_keys=policy.citation_keys,
        ),
    )
    if scoring_errors and status == "completed":
        status = "score_error"
    usage = collect_usage(trial, mode=config.get("mode", "bcg"))
    if usage["graph_fallback_calls"] and status == "completed":
        status = "graph_fallback"
    result = {
        "benchmark": task.benchmark,
        "task_id": task.task_id,
        "pipeline": config["pipeline"],
        "mode": config.get("mode", "bcg"),
        "status": status,
        "error": error,
        "duration_seconds": round(time.monotonic() - started, 3),
        "official_score": None,
        "scoring_status": _RUBRIC_NOT_JUDGED if status == "empty_report" else "official_pending",
        "metrics": metrics,
        "scoring_errors": scoring_errors,
        "usage": usage,
        "stopped_by": state.get("stopped_by"),
        "llm_error_reason": state.get("llm_error_reason") or None,
        "answer_status": state.get("answer_status"),
        "report": "report.md",
        "tool_trace": "tools.jsonl",
        "graph_records": "agent/" if config.get("mode", "bcg") in {"bcg", "bcg_compaction"} else None,
        **({"clm_records": "clm/"} if config["pipeline"] == "clm" else {}),
    }
    write_json(trial / "result.json", result)
    from workflows._shared.case_study import try_export_case

    await asyncio.to_thread(
        try_export_case, trial,
        metadata={"question": task.question, "final_response": report},
    )
    return result


def _worker(output: Path, task_id: str) -> None:
    config = json.loads((output / "run.json").read_text())
    raw = json.loads((output / "_cases" / f"{task_id}.json").read_text())
    task = BenchmarkTask(**raw)
    trial = output / "trials" / task_id
    # Native deployment mode still receives this task's paths, never repo cwd.
    os.environ["FRONTIER_AGENT_WORKSPACE_DIR"] = str(trial / "sandbox" / "worktree")
    os.environ["FRONTIER_AGENT_OUTPUTS_DIR"] = str(trial / "sandbox" / "outputs")
    os.environ["FRONTIER_AGENT_INPUTS_DIR"] = str(trial / "sandbox" / "inputs")
    os.environ["AGENT_CORE_TRAJECTORY_FORMATS"] = "json,jsonl"
    for name in ("outputs", "inputs"):
        (trial / "sandbox" / name).mkdir(parents=True, exist_ok=True)
    asyncio.run(execute_task(task, config, trial))


def summarize(output: Path, task_ids: list[str]) -> dict[str, Any]:
    # Reports and remote scores now arrive from independent processes. Serialize
    # the read + publish, not just the rename, so an older snapshot cannot win.
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _summarize(output, task_ids)


def _summarize(output: Path, task_ids: list[str]) -> dict[str, Any]:
    results = []
    by_id: dict[str, dict[str, Any]] = {}
    for task_id in task_ids:
        path = output / "trials" / task_id / "result.json"
        if path.is_file():
            results.append(json.loads(path.read_text()))
            by_id[task_id] = results[-1]
    metrics = {}
    for key in {k for result in results for k in result.get("metrics", {})}:
        values = [
            r["metrics"][key]
            for r in results
            if isinstance(r.get("metrics", {}).get(key), (int, float))
        ]
        if values:
            metrics[key] = sum(values) / len(values)
    sums = {}
    means = {}
    kinds = ["agent", "graph", "combined"]
    if any("quest_condenser_usage" in r.get("usage", {}) for r in results):
        kinds += ["research_agent_usage", "quest_condenser_usage"]
    for kind in kinds:
        totals = _sum_usage([r.get("usage", {}).get(kind, _token_usage({})) for r in results])
        sums[kind] = totals
        means[kind] = {
            k: value / len(results) if value is not None else None for k, value in totals.items()
        }
    summary = {
        "selected": len(task_ids),
        "finished": len(results),
        "status_counts": dict(Counter(r["status"] for r in results)),
        "official_score": None,
        "scoring_status": "official_pending",
        "mean_diagnostic_metrics": metrics,
        "total_tokens": sums,
        "mean_tokens_per_task": means,
        "mean_duration_seconds": sum(r["duration_seconds"] for r in results) / len(results)
        if results
        else None,
        "note": "Deterministic diagnostics are not accuracy or official rubric/insight recall scores.",
    }
    if rubric := rubric_summary(by_id, task_ids):
        summary["rubric"] = rubric
        if rubric["counts"]["scored"]:
            summary["official_score"] = rubric["valid_only_leaderboard"]["total"]
            summary["scoring_status"] = (
                "official_protocol_scored" if rubric["complete"] else "official_protocol_partial"
            )
    write_json(output / "summary.json", summary)
    return summary


_RUBRIC_SCORED = "official_protocol_scored"
_RUBRIC_ERROR = "judge_error"
_RUBRIC_NOT_JUDGED = "not_judged"
_JUDGE_RECORD = Path("judge") / "drb2_rubric.json"


def rubric_summary(by_id: dict[str, dict[str, Any]], task_ids: list[str]) -> dict[str, Any] | None:
    """Official aggregation (per-task fractions, then the mean over tasks) in four views.

    ``valid_only`` averages judged reports, as the official leaderboard does;
    ``zero_filled`` also counts tasks without a usable report as 0. The
    ``_leaderboard`` variants drop the tasks upstream currently excludes.
    """
    judged = {
        task_id: record
        for task_id, record in by_id.items()
        if record.get("scoring_status") == _RUBRIC_SCORED and isinstance(record.get("rubric_scores"), dict)
    }
    statuses = Counter(record.get("scoring_status") for record in by_id.values())
    if not judged and not statuses[_RUBRIC_ERROR] and not statuses[_RUBRIC_NOT_JUDGED]:
        return None

    def excluded(task_id: str) -> bool:
        return task_id.isdigit() and int(task_id) in drb2_judge.LEADERBOARD_EXCLUDED_IDX

    def view(*, zero_filled: bool, leaderboard: bool) -> dict[str, Any]:
        rows = []
        for task_id in task_ids:
            if leaderboard and excluded(task_id):
                continue
            if task_id in judged:
                rows.append(judged[task_id]["rubric_scores"])
            elif zero_filled and by_id.get(task_id, {}).get("scoring_status") == _RUBRIC_NOT_JUDGED:
                rows.append(dict.fromkeys(drb2_judge.SCORE_KEYS, 0.0))
        return {
            "tasks": len(rows),
            **{key: drb2_judge.mean_or_none([row.get(key) for row in rows]) for key in drb2_judge.SCORE_KEYS},
        }

    counts = {
        "selected": len(task_ids),
        "scored": len(judged),
        "judge_errors": statuses[_RUBRIC_ERROR],
        "not_judged_no_valid_report": statuses[_RUBRIC_NOT_JUDGED],
        "awaiting_judge": sum(
            record.get("scoring_status") not in {_RUBRIC_SCORED, _RUBRIC_ERROR, _RUBRIC_NOT_JUDGED}
            for record in by_id.values()
        ),
        "awaiting_run": len(task_ids) - len(by_id),
    }
    models = sorted({str((record.get("judge") or {}).get("model")) for record in judged.values()})
    result = {
        "protocol": f"{drb2_judge.UPSTREAM_REPOSITORY}@{drb2_judge.UPSTREAM_COMMIT}",
        "judge_models": models,
        "counts": counts,
        "complete": not counts["judge_errors"] and not counts["awaiting_judge"] and not counts["awaiting_run"],
        "valid_only": view(zero_filled=False, leaderboard=False),
        "valid_only_leaderboard": view(zero_filled=False, leaderboard=True),
        "zero_filled": view(zero_filled=True, leaderboard=False),
        "zero_filled_leaderboard": view(zero_filled=True, leaderboard=True),
        "leaderboard_excluded_idx": sorted(drb2_judge.LEADERBOARD_EXCLUDED_IDX),
        "note": "official_score is valid_only_leaderboard.total, computed with the official "
        "protocol by this repository; official leaderboard scores are recomputed by its maintainers.",
    }
    if len(models) > 1:
        result["warning"] = "Reports were graded by different judge models; use judge --force to regrade."
    return result


def _judge_source(args: argparse.Namespace) -> Path:
    if args.data_file is not None:
        source = args.data_file.expanduser().resolve()
        return source / drb2.TASKS_FILENAME if source.is_dir() else source
    return drb2.find_tasks_file(args.data_root)


def _update_result(trial: Path, **fields: Any) -> None:
    path = trial / "result.json"
    record = json.loads(path.read_text())
    record.update(fields)
    write_json(path, record)


_JUDGE_POLL_SECONDS = 0.5


@asynccontextmanager
async def _judge_writer(output: Path) -> AsyncIterator[None]:
    # A live follower, a legacy batch's final judge, and a manual retry may
    # target the same directory. Recheck persisted scores after taking the lock.
    directory = output / "judge"
    directory.mkdir(exist_ok=True)
    with (directory / ".writer.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(_JUDGE_POLL_SECONDS)
        yield


async def _await_publication(path: Path, producer_done: Callable[[], bool] | None) -> bool:
    while not path.is_file():
        if producer_done is None or producer_done():
            return path.is_file()  # Producer may have published while we checked its lifetime.
        await asyncio.sleep(_JUDGE_POLL_SECONDS)
    return True


def _report_disposition(trial: Path, force: bool) -> tuple[str, str]:
    if not (trial / "result.json").is_file():
        return "awaiting_run", ""
    record = json.loads((trial / "result.json").read_text())
    if record.get("status") != "completed":
        return "not_judged", f"agent status {record.get('status')}"
    report = trial / "report.md"
    if not report.is_file() or not report.read_text(encoding="utf-8", errors="ignore").strip():
        return "not_judged", "empty report"
    if record.get("scoring_status") == _RUBRIC_SCORED and not force:
        return "already_scored", ""
    return "to_judge", ""


async def judge_run(
    args: argparse.Namespace, *, client_factory: Any = None, producer_done: Callable[[], bool] | None = None,
) -> dict[str, Any] | None:
    """Grade committed results, optionally following a live producer, never running the Agent."""
    output = args.out.resolve()
    producer_pid = getattr(args, "follow_pid", None)
    if producer_pid is not None:
        if producer_pid <= 0:
            raise ValueError("--follow-pid must be a positive report-generator PID")

        def producer_exited() -> bool:
            try:
                os.kill(producer_pid, 0)
            except ProcessLookupError:
                return True
            return False

        producer_done = producer_exited
    if not await _await_publication(output / "run.json", None if args.dry_run else producer_done):
        raise ValueError(f"{output} has no run.json; pass the --out of a `run`.")
    async with nullcontext() if args.dry_run else _judge_writer(output):
        return await _judge_saved(args, output, client_factory, producer_done)


async def _judge_saved(args: argparse.Namespace, output: Path, client_factory: Any,
                       producer_done: Callable[[], bool] | None) -> dict[str, Any] | None:
    config = json.loads((output / "run.json").read_text())
    if config.get("benchmark") != drb2.NAME:
        raise ValueError("LLM judging is implemented only for DeepResearch Bench II (drb2).")
    source = _judge_source(args)
    tasks = {task.task_id: task for task in drb2.load_tasks(source.parent, data_file=source)}
    task_ids = list(config["task_ids"])
    if missing := [task_id for task_id in task_ids if task_id not in tasks]:
        raise ValueError(f"{source} lacks tasks used by this run: {missing}")
    # Same digest as build_config: the rubrics graded now are the ones the run used.
    if _digest([[asdict(tasks[task_id]) for task_id in task_ids], {}]) != config.get("dataset_sha256"):
        raise ValueError(
            f"{source} differs from the data this run used (dataset_sha256 mismatch). "
            "Pass the run's --data-root/--data-file."
        )
    contents = drb2_judge.load_official_contents(source)
    selected = task_ids
    if args.task_ids:
        selection = parse_task_ids(args.task_ids, canonicalize=canonicalize)
        if unexpected := set(selection.scoped) - {drb2.NAME}:
            raise ValueError(f"Task IDs were scoped to a different benchmark: {sorted(unexpected)}")
        selected_ids = selection.ids_for(drb2.NAME)
        assert selected_ids is not None
        chosen, missing = select_tasks([tasks[task_id] for task_id in task_ids], selected_ids)
        if missing:
            raise ValueError(f"Task IDs are not part of this run: {missing}")
        selected = [task.task_id for task in chosen]

    judge_config = drb2_judge.JudgeConfig.from_env()
    if args.dry_run:
        plan = {"out": str(output), "data": str(source), "judge": judge_config.public(),
                "to_judge": [], "already_scored": [], "not_judged": {}, "awaiting_run": []}
        for task_id in selected:
            kind, reason = _report_disposition(output / "trials" / task_id, args.force)
            if kind == "not_judged":
                plan[kind][task_id] = reason
            else:
                plan[kind].append(task_id)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return None

    log_path = output / "judge" / "judge.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    judge_logger = logging.getLogger(drb2_judge.__name__)
    judge_logger.addHandler(handler)
    judge_logger.setLevel(logging.INFO)
    async def connect() -> Any:
        client = (client_factory or drb2_judge.OpenAIChatClient)(judge_config)
        try:
            await client.probe()
        except Exception as exc:
            raise RuntimeError(
                f"judge model {judge_config.model!r} is not usable: "
                f"{type(exc).__name__}: {str(exc)[:300]}"
            ) from exc
        return client

    semaphore = asyncio.Semaphore(args.workers)
    connection: asyncio.Task[Any] | None = None

    async def grade_when_published(task_id: str) -> None:
        nonlocal connection
        trial = output / "trials" / task_id
        # report.md can already exist while generation/diagnostics are incomplete.
        # Waiting tasks never claim a Judge worker or a local inference slot.
        if not await _await_publication(trial / "result.json", producer_done):
            return
        kind, reason = _report_disposition(trial, args.force)
        if kind == "not_judged":
            _update_result(trial, official_score=None, scoring_status=_RUBRIC_NOT_JUDGED,
                           rubric_scores=None, judge={"reason": reason})
        elif kind == "to_judge":
            async with semaphore, _report_permit():
                if connection is None:
                    connection = asyncio.create_task(connect())
                client = await connection
                print(f"Judging idx={task_id} with {judge_config.model} "
                      f"(reasoning_effort={judge_config.reasoning_effort})", flush=True)
                await _grade_report(task_id, trial, contents.get(int(task_id)), client, judge_config)
        else:
            return
        if producer_done is not None:
            summarize(output, task_ids)

    jobs = [asyncio.create_task(grade_when_published(task_id)) for task_id in selected]
    try:
        await asyncio.gather(*jobs)
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        judge_logger.removeHandler(handler)
        handler.close()

    export_judge_results(output, config)
    summary = summarize(output, task_ids)
    if args.task_ids:
        # Publish the complete manifest's summary on disk. The CLI exit code
        # for a targeted judge pass only concerns the requested reports.
        records = {}
        for task_id in selected:
            path = output / "trials" / task_id / "result.json"
            if path.is_file():
                records[task_id] = json.loads(path.read_text(encoding="utf-8"))
        summary["judge_selection"] = rubric_summary(records, selected) or {"complete": False}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


async def _grade_report(task_id: str, trial: Path, rubric: dict | None, client: Any,
                        judge_config: drb2_judge.JudgeConfig) -> None:
    report = (trial / "report.md").read_text(encoding="utf-8", errors="ignore")
    attempt_record = Path("judge/attempts") / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + f"-{uuid4().hex}.jsonl"
    )
    started = time.monotonic()
    try:
        result = await drb2_judge.judge_report(
            rubric, report, client, judge_config,
            label=f"idx={task_id}", attempts_path=trial / attempt_record,
        )
    except Exception as exc:  # A transport bug must not lose other tasks.
        result = {"error": f"{type(exc).__name__}: {exc}"}
    error = result.get("error")
    scores = None if error else drb2_judge.compute_dimension_averages(result)
    write_json(
        trial / _JUDGE_RECORD,
        {
            "benchmark": drb2.NAME,
            "task_id": task_id,
            "idx": int(task_id),
            "status": "judge_error" if error else "scored",
            "error": error,
            "scores": scores,
            "judge": judge_config.public(),
            "duration_seconds": round(time.monotonic() - started, 3),
            "judged_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "attempts": str(attempt_record),
            "result": result,
        },
    )
    public = judge_config.public()
    _update_result(
        trial,
        official_score=None if scores is None else scores["total"],
        scoring_status=_RUBRIC_ERROR if error else _RUBRIC_SCORED,
        rubric_scores=scores,
        judge={
            key: public[key]
            for key in (
                "model",
                "model_overridden",
                "upstream_model",
                "reasoning_effort",
                "upstream_commit",
            )
        }
        | {"record": str(_JUDGE_RECORD), "error": error},
    )
    outcome = f"error: {error}" if scores is None else f"total={scores['total']}"
    print(f"Graded idx={task_id} {outcome}", flush=True)


def export_judge_results(output: Path, config: dict[str, Any]) -> None:
    """Rebuild the upstream-format export from the currently published task scores."""
    lines = []
    for task_id in config["task_ids"]:
        path = output / "trials" / task_id / _JUDGE_RECORD
        if path.is_file() and (record := json.loads(path.read_text()))["status"] == "scored":
            lines.append(
                json.dumps(
                    {"model": f"{config.get('mode', 'bcg')}-{config['pipeline']}", "idx": record["idx"], "result": record["result"]},
                    ensure_ascii=False,
                )
            )
    export = output / "judge" / "drb2_result.jsonl"
    export.parent.mkdir(parents=True, exist_ok=True)
    export.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def _report_permit() -> AbstractAsyncContextManager[tuple[int, ...]]:
    if "BCG_STUDIO_TASK_SLOT_DB" in os.environ:
        from tools.case_study_studio.task_slots import task_permit

        return task_permit()
    return nullcontext(())  # Standalone CLI and remote Studio grading do not use report slots.


async def run_worker(
    task_id: str, config: dict[str, Any], output: Path, sem: asyncio.Semaphore
) -> None:
    trial = output / "trials" / task_id
    if (trial / "result.json").exists():
        return  # completed/error attempts are all terminal; no silent selective reruns
    async with sem, _report_permit() as slot_fds:
        if trial.exists() and any(trial.iterdir()):
            raise ValueError(
                f"Interrupted trial {task_id} has artifacts. Use a new output directory; do not mix attempts."
            )
        trial.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        with (trial / "agent.log").open("w", encoding="utf-8") as log:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "benchmarks.public.runner.run_reports",
                "_worker",
                "--out",
                str(output),
                "--task-id",
                task_id,
                cwd=_ROOT,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
                **({"pass_fds": slot_fds} if slot_fds else {}),
            )
            failure = "worker_error"
            try:
                await asyncio.wait_for(proc.wait(), timeout=config["timeout"] or None)
            except TimeoutError:
                failure = "timeout"
            finally:
                if proc.returncode is None:
                    # Also terminate descendants/sandboxes created by this task.
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(proc.wait(), 5)
                    except TimeoutError:
                        os.killpg(proc.pid, signal.SIGKILL)
                        await proc.wait()
            if not (trial / "result.json").exists():
                write_json(
                    trial / "result.json",
                    {
                        "task_id": task_id,
                        "benchmark": config["benchmark"],
                        "pipeline": config["pipeline"],
                        "mode": config.get("mode", "bcg"),
                        "status": failure,
                        "duration_seconds": time.monotonic() - start,
                        "official_score": None,
                        "scoring_status": "official_pending",
                        "usage": collect_usage(trial, mode=config.get("mode", "bcg")),
                    },
                )
        # Also package terminal failures that never reached execute_task's tail.
        from workflows._shared.case_study import CASE_NAME, try_export_case

        if not (trial / CASE_NAME).is_file():
            task = json.loads((output / "_cases" / f"{task_id}.json").read_text())
            await asyncio.to_thread(
                try_export_case, trial, metadata={"question": task["question"]},
            )
        # Official input layout. Never write into the downloaded evaluator tree.
        if config["benchmark"] == drb2.NAME and (trial / "report.md").is_file():
            target = (
                output
                / "export"
                / drb2.NAME
                / "report"
                / f"{config.get('mode', 'bcg')}-{config['pipeline']}"
                / f"idx-{task_id}.md"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text((trial / "report.md").read_text(), encoding="utf-8")
        summary = summarize(output, config["task_ids"])
        print(
            f"Finished {summary['finished']}/{summary['selected']}: {summary['status_counts']}",
            flush=True,
        )


def build_config(args: argparse.Namespace, tasks: list[BenchmarkTask]) -> dict[str, Any]:
    from workflows.stateful_react_agent.bcg.settings import (
        parse_bool_flag,
        parse_compaction_task_state_hops,
        parse_compaction_turns,
    )
    from workflows.stateful_react_agent.bcg.runtime import BCGSettings
    from workflows.stateful_react_agent.profile import resolve_context_mode

    resolved = resolve_profile(args.pipeline, args.profile)
    if getattr(args, "context_mode", None):
        if args.pipeline != "stateful-react-agent":
            raise ValueError("--context-mode requires --pipeline stateful-react-agent")
        resolved = {**resolved, "agent": {**resolved.get("agent", {}), "context_mode": args.context_mode}}
    agent = resolved.get("agent") or {}
    mode = "clm" if args.pipeline == "clm" else resolve_context_mode(agent)
    if mode != "bcg" and args.pipeline not in {"stateful-react-agent", "clm"}:
        raise ValueError("Alternative context modes are supported only by stateful-react-agent or the CLM pipeline")
    if getattr(args, "compaction_turns", None) is not None:
        if mode != "bcg_compaction":
            raise ValueError("--compaction-turns requires BCG Compaction mode")
        turns = parse_compaction_turns(args.compaction_turns)
        agent = {**agent, "bcg": {**(agent.get("bcg") or {}), "compaction_turns": turns}}
        resolved = {**resolved, "agent": agent}
    if getattr(args, "compaction_task_state_filter", None) is not None:
        if mode != "bcg_compaction":
            raise ValueError("--compaction-task-state-filter requires BCG Compaction mode")
        enabled = parse_bool_flag(args.compaction_task_state_filter, name="--compaction-task-state-filter")
        agent = {**agent, "bcg": {**(agent.get("bcg") or {}), "compaction_task_state_filter": enabled}}
        resolved = {**resolved, "agent": agent}
    if getattr(args, "compaction_task_state_hops", None) is not None:
        if mode != "bcg_compaction":
            raise ValueError("--compaction-task-state-hops requires BCG Compaction mode")
        hops = parse_compaction_task_state_hops(args.compaction_task_state_hops)
        agent = {**agent, "bcg": {**(agent.get("bcg") or {}), "compaction_task_state_hops": hops}}
        resolved = {**resolved, "agent": agent}
    settings_factory = BCGSettings.from_react_agent if args.pipeline == "stateful-react-agent" else BCGSettings.from_agent
    settings = settings_factory(agent) if mode in GRAPH_MODES else None
    clm_config = {}
    if mode == "clm":
        from benchmarks.public.reports.clm import provenance
        from benchmarks.public.reports.clm import settings as clm_settings

        if args.benchmark != drb2.NAME:
            raise ValueError("CLM currently supports DeepResearch Bench II (drb2)")
        clm_config = {"clm_runtime": provenance(), "clm_settings": clm_settings(resolved, args.max_turns)}
        if resolved["llm"].get("protocol") == "responses":
            from benchmarks.public.reports.clm.responses import REPLAY_POLICY
            clm_config["clm_response_replay"] = REPLAY_POLICY
    profile = Path(args.profile)
    # Only non-secret model identifiers are persisted; never keys or full env.
    model = (resolved.get("llm") or {}).get("model", "")
    serialized = [asdict(task) for task in tasks]
    source_hashes = {
        item["source"]: hashlib.sha256(Path(item["source"]).read_bytes()).hexdigest()
        for task in tasks
        for item in task.metadata.get("workspace_files", [])
    }
    return {
        **clm_config,
        **(quest_manifest(resolved) if mode == "quest" else {}),
        **({"compaction_turns": settings.compaction_turns,
            "compaction_task_state_filter": settings.compaction_task_state_filter,
            "compaction_task_state_hops": settings.compaction_task_state_hops}
           if mode == "bcg_compaction" and settings else {}),
        "adapter_revision": _ADAPTER_REVISION,
        "benchmark": args.benchmark,
        "pipeline": args.pipeline,
        "mode": mode,
        "profile": str(profile.resolve()) if profile.is_file() else args.profile,
        "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest()
        if profile.is_file()
        else None,
        "effective_profile_sha256": _digest(public_profile(resolved)),
        "agent_model": model,
        "graph_url": settings.url if settings else None,
        "recent_turns": settings.recent_turns if settings else None,
        "graph_selection": settings.retrieval if settings else None,
        "graph_recent_turns": None,  # Kept for existing result readers.
        "task_state_enabled": settings.task_state_enabled if settings else False,
        "task_state_chars": settings.task_state_budget if settings and settings.task_state_enabled else None,
        "graph_chars": settings.graph_budget if settings else 0,
        "cross_graph_chars": (resolved.get("agent", {}).get("bcg") or {}).get(
            "cross_graph_chars", 2000
        ),
        "timeout": args.timeout
        if args.timeout is not None
        else (3600 if args.benchmark == drb2.NAME else 2400),
        "max_turns": args.max_turns,
        "search_calls": args.search_calls,
        "fetch_calls": args.fetch_calls,
        "fetch_chars": args.fetch_chars,
        "fetch_provider": args.fetch_provider,
        "task_ids": [task.task_id for task in tasks],
        "dataset_sha256": _digest([serialized, source_hashes]),
        "seed": args.seed,
        "official_judge": "not_implemented_upstream",
    }


def public_profile(value: Any) -> Any:
    """Hash reproducibility settings without depending on secrets/key rotation."""
    if isinstance(value, dict):
        return {
            key: public_profile(item)
            for key, item in value.items()
            if not any(
                word in key.casefold()
                for word in ("api_key", "secret", "password", "headers", "credential")
            )
        }
    if isinstance(value, list):
        return [public_profile(item) for item in value]
    return value


def quest_manifest(profile: dict) -> dict:
    from workflows.stateful_react_agent.quest import UPSTREAM, threshold_for

    return {"quest": {"upstream_revision": UPSTREAM, "policy": "condenser",
                      "threshold_tokens": threshold_for(profile), "condenser_uses_agent_profile": True}}


def resolve_profile(pipeline: str, name: str) -> dict[str, Any]:
    import yaml

    from workflows.agent_team.profile import load_swarm_profile
    from workflows.stateful_react_agent.profile import load_react_profile

    inline = yaml.safe_load(Path(name).read_text()) if Path(name).is_file() else None
    loader = load_swarm_profile if pipeline == "agent_team" else load_react_profile
    return loader(name, inline=inline)


async def run(args: argparse.Namespace, tasks: list[BenchmarkTask], *, manifest_ready: asyncio.Event | None = None) -> None:
    config = build_config(args, tasks)
    if args.dry_run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return
    output = args.out.resolve()
    config["fingerprint"] = _digest(config)
    if (output / "run.json").exists():
        previous = json.loads((output / "run.json").read_text())
        if previous.get("fingerprint") != config["fingerprint"]:
            raise ValueError(
                "Output directory belongs to different settings/data/tasks. Use a new --out."
            )
        if manifest_ready is not None:
            manifest_ready.set()
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is nonempty and has no matching run.json.")
    if all((output / "trials" / task.task_id / "result.json").exists() for task in tasks):
        from workflows._shared.case_study import try_export_case

        for task in tasks:
            await asyncio.to_thread(
                try_export_case, output / "trials" / task.task_id,
                metadata={"question": task.question},
            )
        print(json.dumps(summarize(output, config["task_ids"]), ensure_ascii=False, indent=2))
        return
    if config["mode"] in GRAPH_MODES:
        # Health only: Default does not depend on any Graph service.
        import httpx

        from workflows.stateful_react_agent.bcg.runtime import BCGSettings

        settings_factory = BCGSettings.from_react_agent if args.pipeline == "stateful-react-agent" else BCGSettings.from_agent
        settings = settings_factory(
            resolve_profile(args.pipeline, args.profile).get("agent") or {}
        )
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            response = await client.get(config["graph_url"].rstrip("/") + "/health", headers=headers)
            response.raise_for_status()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run.json", config)
    if manifest_ready is not None:
        manifest_ready.set()
    cases = output / "_cases"
    cases.mkdir(exist_ok=True, mode=0o700)
    for task in tasks:
        write_json(cases / f"{task.task_id}.json", asdict(task))
    sem = asyncio.Semaphore(args.workers)
    await asyncio.gather(*(run_worker(task.task_id, config, output, sem) for task in tasks))
    print(json.dumps(summarize(output, config["task_ids"]), ensure_ascii=False, indent=2))


async def run_with_judge(args: argparse.Namespace, tasks: list[BenchmarkTask]) -> None:
    """Orchestrate the existing runner and judge; do not change the scoring protocol."""
    if args.judge and args.benchmark != drb2.NAME:
        raise ValueError("--judge is supported only for DeepResearch Bench II (drb2).")
    if not args.judge or args.dry_run:
        await run(args, tasks)
        return
    ready = asyncio.Event()
    producer = asyncio.create_task(run(args, tasks, manifest_ready=ready))
    producer.add_done_callback(lambda _: ready.set())  # wake up on preflight failure, too
    grader = None
    try:
        await ready.wait()
        if producer.done():
            await producer  # Never grade an old output if this invocation failed validation.
        grader = asyncio.create_task(judge_run(argparse.Namespace(
            out=args.out, data_root=args.data_root, data_file=args.data_file,
            task_ids=None, workers=args.judge_workers, force=False, dry_run=False,
        ), producer_done=producer.done))
        await producer  # A Judge outage does not abort the Agent's remaining reports.
        summary = await grader
    finally:
        handles = [producer] if grader is None else [producer, grader]
        for handle in handles:
            handle.cancel()
        await asyncio.gather(*handles, return_exceptions=True)
    if not summary or not (summary.get("rubric") or {}).get("complete"):
        raise RuntimeError(
            "Report generation finished, but LLM judging is incomplete. Reports are preserved; "
            "retry with `run_reports judge --out <same-output>` and the same dataset arguments."
        )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    default_root = Path(
        os.environ.get("FRONTIER_AGENT_DATASETS_DIR") or _ROOT / "benchmarks/public/datasets"
    )
    prep = commands.add_parser(
        "prepare", help="Download/import and validate datasets; no model calls."
    )
    prep.add_argument("benchmarks", nargs="+", type=canonicalize)
    prep.add_argument("--data-root", type=Path, default=default_root)
    prep.add_argument("--from", dest="source", type=Path)
    prep.add_argument("--revision")
    prep.add_argument("--no-download", action="store_true")
    prep.add_argument("--skip-render", action="store_true")
    for name in ("list", "run"):
        child = commands.add_parser(name)
        child.add_argument("benchmark", type=canonicalize)
        child.add_argument("--data-root", type=Path, default=default_root)
        child.add_argument(
            "--data-file", type=Path, help="DRB2 JSONL file or DRBench repository/data directory."
        )
        child.add_argument("--language", choices=("zh", "en"))
        child.add_argument("--theme")
        child.add_argument("--subset", choices=drbench.SUBSETS, default="val")
        child.add_argument("--difficulty", choices=drbench.DIFFICULTIES)
        child.add_argument("--task-ids")
        child.add_argument("--limit", type=int)
        child.add_argument(
            "--seed",
            type=int,
            help="Deterministic shuffle before --limit; explicit IDs retain order.",
        )
        if name == "run":
            child.add_argument("--pipeline", choices=_PIPELINES, default="agent_team")
            child.add_argument("--profile", default="benchmark")
            child.add_argument("--context-mode", choices=REACT_MODES, help="Override only the single-agent context policy")
            child.add_argument("--workers", type=int, default=1)
            child.add_argument(
                "--timeout",
                type=float,
                help="Outer per-task seconds; 0 disables only this outer limit.",
            )
            child.add_argument("--max-turns", type=int)
            child.add_argument("--compaction-turns", metavar="N|all",
                               help="BCG Compaction only: keep the last N graph-compacted interactions, or all that fit the model window (oldest first to be evicted; default: profile or 5).")
            child.add_argument("--compaction-task-state-filter", action="store_true", default=None,
                               help="BCG Compaction only: retain only nodes connected within k relation hops of active <task_state> items.")
            child.add_argument("--compaction-task-state-hops", type=int, default=None, metavar="HOPS",
                               help="BCG Compaction only: real-relation hop depth for --compaction-task-state-filter (0-10, default: 2).")
            child.add_argument(
                "--search-calls", type=int, default=20,
                help="Search query budget per task, shared by all agents (default: 20; 0: unlimited).",
            )
            child.add_argument(
                "--fetch-calls", type=int, default=30,
                help="URL fetch budget per task, shared by all agents (default: 30; 0: unlimited).",
            )
            child.add_argument("--fetch-chars", type=int, default=20_000)
            child.add_argument(
                "--fetch-provider", choices=("direct", "serper"), default="direct",
                help="Web fetch backend (default: direct); serper uses SERPER_SCRAPE_ENDPOINT or SERPER_BASE_URL/scrape.",
            )
            child.add_argument("--out", type=Path, required=True)
            child.add_argument("--dry-run", action="store_true")
            child.add_argument(
                "--judge", action="store_true",
                help="Grade each DRB2 report as it finishes, without blocking report generation.",
            )
            child.add_argument("--judge-workers", type=int, default=drb2_judge.DEFAULT_MAX_WORKERS, help="Concurrent report evaluations with --judge.")
    grader = commands.add_parser(
        "judge",
        help="Grade a finished DRB2 run with the official rubric protocol; no Agent calls.",
    )
    grader.add_argument("--out", type=Path, required=True, help="The --out of a finished run.")
    grader.add_argument("--data-root", type=Path, default=default_root)
    grader.add_argument("--data-file", type=Path, help="DRB2 JSONL file used by the run.")
    grader.add_argument("--task-ids", help="Grade only these tasks of the run.")
    grader.add_argument("--workers", type=int, default=drb2_judge.DEFAULT_MAX_WORKERS, help="Concurrent reports.")
    grader.add_argument(
        "--follow-pid", type=int, metavar="REPORT_PID",
        help="Watch this producer's output and grade each terminal report as soon as it is published.",
    )
    grader.add_argument(
        "--force", action="store_true", help="Regrade reports that are already scored."
    )
    grader.add_argument(
        "--dry-run", action="store_true", help="Show the plan and judge settings; call no model."
    )
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--out", type=Path, required=True)
    worker.add_argument("--task-id", required=True)
    return result


def main() -> None:
    # Use FrontierAgent's normal .env loader, not credentials from the old BCG CLI.
    import frontier_agent.infra.config  # noqa: F401

    cli = parser()
    args = cli.parse_args()
    try:
        if args.command == "_worker":
            _worker(args.out.resolve(), args.task_id)
            return
        if args.command == "judge":
            if args.workers <= 0:
                raise ValueError("--workers must be positive.")
            logging.basicConfig(level=logging.WARNING, format="%(message)s")
            summary = asyncio.run(judge_run(args))
            scope = "judge_selection" if args.task_ids else "rubric"
            if not args.dry_run and not (summary or {}).get(scope, {}).get("complete"):
                raise RuntimeError("LLM Judge did not finish all selected reports; inspect judge/judge.log and retry `judge`.")
            return
        if args.command == "prepare":
            if args.source and len(args.benchmarks) != 1:
                raise ValueError("--from requires exactly one benchmark.")
            for name in args.benchmarks:
                prepared = prepare(
                    name,
                    args.data_root,
                    source=args.source,
                    revision=args.revision,
                    download=not args.no_download,
                    render=not args.skip_render,
                )
                print(f"{name}: {prepared.tasks} tasks, {prepared.action}: {prepared.directory}")
            return
        if args.limit is not None and args.limit <= 0:
            raise ValueError("--limit must be positive.")
        tasks = load_tasks(args)
        if args.command == "list":
            for task in tasks:
                print(
                    f"{task.task_id}\t{task.metadata.get('language') or task.metadata.get('difficulty', '')}\t{task.question[:120]}"
                )
            print(f"Total: {len(tasks)}")
            return
        for key in ("workers", "max_turns", "fetch_chars", "judge_workers"):
            if getattr(args, key) is not None and getattr(args, key) <= 0:
                raise ValueError(f"--{key.replace('_', '-')} must be positive.")
        for key in ("search_calls", "fetch_calls"):
            if getattr(args, key) < 0:
                raise ValueError(f"--{key.replace('_', '-')} must be nonnegative (0: unlimited).")
        if args.timeout is not None and args.timeout < 0:
            raise ValueError("--timeout must be nonnegative.")
        asyncio.run(run_with_judge(args, tasks))
    except (ValueError, OSError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
