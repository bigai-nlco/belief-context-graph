"""Standalone DRB2 runner for native Codex CLI 64K baseline.

Produces output artifacts (`run.json`, `_cases/`, `trials/<id>/result.json`,
`report.md`, `tools.jsonl`, `judge/drb2_rubric.json`, and `summary.json`)
100% schema-compatible with `run_reports.py` (RUN-0068 Default 64K, RUN-0069
CLM 64K, and BCG 64K) without touching `run_reports.py`.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from benchmarks.public.reports import drb2, drb2_judge
from benchmarks.public.reports.codex_cli import provenance as codex_provenance
from benchmarks.public.reports.codex_cli import run_codex_cli
from benchmarks.public.reports.codex_cli import settings as codex_settings
from benchmarks.public.reports.models import BenchmarkTask
from benchmarks.public.reports.report_scoring import ReportScoringContext, score_report_task
from benchmarks.public.reports.runtime import ReportPolicy, report_policy
from benchmarks.public.reports.selection import parse_task_ids, select_tasks
from benchmarks.public.runner.trial_resume import prepare_trial

_ROOT = Path(__file__).resolve().parents[3]
_RUBRIC_SCORED = "official_protocol_scored"
_RUBRIC_ERROR = "judge_error"
_RUBRIC_NOT_JUDGED = "not_judged"
_JUDGE_RECORD = Path("judge") / "drb2_rubric.json"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str, ensure_ascii=False).encode()
    ).hexdigest()


def _public_profile(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _public_profile(v)
            for k, v in value.items()
            if not any(w in k.casefold() for w in ("api_key", "secret", "password", "headers", "credential"))
        }
    if isinstance(value, list):
        return [_public_profile(x) for x in value]
    return value


def resolve_profile(name: str) -> dict[str, Any]:
    import yaml

    from workflows.stateful_react_agent.profile import load_react_profile

    inline = yaml.safe_load(Path(name).read_text(encoding="utf-8")) if Path(name).is_file() else None
    return load_react_profile(name, inline=inline)


def _token_usage(raw: dict[str, Any]) -> dict[str, int | None]:
    def number(*names: str) -> int | None:
        return next((int(raw[n]) for n in names if isinstance(raw.get(n), (int, float))), None)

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


def collect_usage(trial: Path) -> dict[str, Any]:
    from bcg.core.billing import response_cost

    agent_calls: list[dict[str, int | None]] = []
    summary_calls: list[dict[str, int | None]] = []
    charges: list[float] = []
    if (trial / "agent").is_dir():
        for path in (trial / "agent").rglob("*.jsonl"):
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("t") in ("llm", "benchmark_summary"):
                    charge = response_cost(None, ev.get("usage"))
                    if charge is not None:
                        charges.append(charge)
                if ev.get("t") == "llm":
                    agent_calls.append(_token_usage(ev.get("usage") or {}))
                elif ev.get("t") == "benchmark_summary":
                    summary_calls.append(_token_usage(ev.get("usage") or {}))
    zero = {k: 0 for k in ("input_tokens", "output_tokens", "total_tokens")}
    agent_usage = _sum_usage([*agent_calls, *summary_calls])
    return {
        "agent_model_calls": len(agent_calls),
        "agent_cost": {
            "currency": "USD",
            "reported_usd": sum(charges) if charges else None,
            "reported_calls": len(charges),
            "unpriced_calls": len(agent_calls) + len(summary_calls) - len(charges),
        },
        "compaction_summary_calls": len(summary_calls),
        "compaction_summary_usage": _sum_usage(summary_calls) if summary_calls else dict(zero),
        "agent": agent_usage,
        "graph": dict(zero),
        "combined": _sum_usage([agent_usage, zero]),
        "graph_fallback_calls": 0,
        "graphs": [],
        "accounting": "Observed LLM response usage; missing usage is null, never estimated. Input includes cache. Output includes reasoning.",
    }


def load_drb2_tasks(args: argparse.Namespace) -> list[BenchmarkTask]:
    tasks = drb2.load_tasks(
        args.data_root,
        data_file=args.data_file,
        language=args.language,
        theme=args.theme,
    )
    ids = [t.task_id for t in tasks]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in ids):
        raise ValueError("Task IDs must be unique and safe directory names.")
    if args.task_ids:
        sel = parse_task_ids(args.task_ids, canonicalize=lambda n: drb2.NAME if n in {"drb2", drb2.NAME} else n)
        if requested := sel.ids_for(drb2.NAME):
            tasks, missing = select_tasks(tasks, requested)
            if missing:
                raise ValueError(f"Unknown task IDs: {missing}")
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise ValueError("No DRB2 tasks selected.")
    return tasks


async def execute_drb2_task(task: BenchmarkTask, config: dict[str, Any], trial: Path) -> dict[str, Any]:
    started = time.monotonic()
    trial.mkdir(parents=True, exist_ok=True)
    # Strict zero-leakage sandbox workspace: never pass task rubrics into workspace
    clean_task = BenchmarkTask(
        benchmark=task.benchmark,
        task_id=task.task_id,
        question=task.question,
        metadata={k: v for k, v in (task.metadata or {}).items() if k != "rubrics"},
    )
    policy = ReportPolicy(
        clean_task,
        trial / "sandbox" / "worktree",
        trial / "tools.jsonl",
        search_calls=config["search_calls"],
        fetch_calls=config["fetch_calls"],
        fetch_chars=config["fetch_chars"],
        fetch_provider=config.get("fetch_provider", "direct"),
    )
    status = "completed"
    error = None
    state: dict[str, Any] = {}
    try:
        with report_policy(policy):
            state = await run_codex_cli(policy, resolve_profile(config["profile"]), config, trial)
    except Exception as exc:
        status, error = "agent_error", f"{type(exc).__name__}: {exc}"

    report = str(state.get("final_answer") or "").strip()
    if state.get("stopped_by") == "no_visible_answer":
        status, error, report = "empty_report", "no_visible_answer", ""
    elif state.get("llm_error") or state.get("stopped_by") in {"llm_error", "user_rejected", "aborted"}:
        status = "agent_error"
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
    usage = collect_usage(trial)
    result = {
        "benchmark": task.benchmark,
        "task_id": task.task_id,
        "pipeline": "codex-cli",
        "mode": "codex_cli",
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
        "graph_records": None,
        "codex_records": "codex/",
    }
    write_json(trial / "result.json", result)
    return result


def _worker(output: Path, task_id: str) -> None:
    config = json.loads((output / "run.json").read_text(encoding="utf-8"))
    raw = json.loads((output / "_cases" / f"{task_id}.json").read_text(encoding="utf-8"))
    task = BenchmarkTask(**raw)
    trial = output / "trials" / task_id
    os.environ["FRONTIER_AGENT_WORKSPACE_DIR"] = str(trial / "sandbox" / "worktree")
    os.environ["FRONTIER_AGENT_OUTPUTS_DIR"] = str(trial / "sandbox" / "outputs")
    os.environ["FRONTIER_AGENT_INPUTS_DIR"] = str(trial / "sandbox" / "inputs")
    os.environ["AGENT_CORE_TRAJECTORY_FORMATS"] = "json,jsonl"
    for name in ("outputs", "inputs"):
        (trial / "sandbox" / name).mkdir(parents=True, exist_ok=True)
    asyncio.run(execute_drb2_task(task, config, trial))


def rubric_summary(by_id: dict[str, dict[str, Any]], task_ids: list[str]) -> dict[str, Any] | None:
    judged = {
        tid: rec
        for tid, rec in by_id.items()
        if rec.get("scoring_status") == _RUBRIC_SCORED and isinstance(rec.get("rubric_scores"), dict)
    }
    statuses = Counter(rec.get("scoring_status") for rec in by_id.values())
    if not judged and not statuses[_RUBRIC_ERROR] and not statuses[_RUBRIC_NOT_JUDGED]:
        return None

    def excluded(tid: str) -> bool:
        return tid.isdigit() and int(tid) in drb2_judge.LEADERBOARD_EXCLUDED_IDX

    def view(*, zero_filled: bool, leaderboard: bool) -> dict[str, Any]:
        rows = []
        for tid in task_ids:
            if leaderboard and excluded(tid):
                continue
            if tid in judged:
                rows.append(judged[tid]["rubric_scores"])
            elif zero_filled and by_id.get(tid, {}).get("scoring_status") == _RUBRIC_NOT_JUDGED:
                rows.append(dict.fromkeys(drb2_judge.SCORE_KEYS, 0.0))
        return {
            "tasks": len(rows),
            **{k: drb2_judge.mean_or_none([r.get(k) for r in rows]) for k in drb2_judge.SCORE_KEYS},
        }

    counts = {
        "selected": len(task_ids),
        "scored": len(judged),
        "judge_errors": statuses[_RUBRIC_ERROR],
        "not_judged_no_valid_report": statuses[_RUBRIC_NOT_JUDGED],
        "awaiting_judge": sum(
            rec.get("scoring_status") not in {_RUBRIC_SCORED, _RUBRIC_ERROR, _RUBRIC_NOT_JUDGED}
            for rec in by_id.values()
        ),
        "awaiting_run": len(task_ids) - len(by_id),
    }
    models = sorted({str((rec.get("judge") or {}).get("model")) for rec in judged.values()})
    return {
        "protocol": f"{drb2_judge.UPSTREAM_REPOSITORY}@{drb2_judge.UPSTREAM_COMMIT}",
        "judge_models": models,
        "counts": counts,
        "complete": not counts["judge_errors"] and not counts["awaiting_judge"] and not counts["awaiting_run"],
        "valid_only": view(zero_filled=False, leaderboard=False),
        "valid_only_leaderboard": view(zero_filled=False, leaderboard=True),
        "zero_filled": view(zero_filled=True, leaderboard=False),
        "zero_filled_leaderboard": view(zero_filled=True, leaderboard=True),
        "leaderboard_excluded_idx": sorted(drb2_judge.LEADERBOARD_EXCLUDED_IDX),
        "note": "official_score is valid_only_leaderboard.total, computed with the official protocol.",
    }


def summarize(output: Path, task_ids: list[str]) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".summary.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = []
        by_id: dict[str, dict[str, Any]] = {}
        for tid in task_ids:
            p = output / "trials" / tid / "result.json"
            if p.is_file():
                rec = json.loads(p.read_text(encoding="utf-8"))
                results.append(rec)
                by_id[tid] = rec
        metrics = {}
        for key in {k for r in results for k in (r.get("metrics") or {})}:
            vals = [r["metrics"][key] for r in results if isinstance((r.get("metrics") or {}).get(key), (int, float))]
            if vals:
                metrics[key] = sum(vals) / len(vals)
        sums = {}
        means = {}
        for kind in ("agent", "graph", "combined"):
            totals = _sum_usage([r.get("usage", {}).get(kind, _token_usage({})) for r in results])
            sums[kind] = totals
            means[kind] = {k: (v / len(results) if v is not None and results else None) for k, v in totals.items()}
        summary: dict[str, Any] = {
            "selected": len(task_ids),
            "finished": len(results),
            "status_counts": dict(Counter(r["status"] for r in results)),
            "official_score": None,
            "scoring_status": "official_pending",
            "mean_diagnostic_metrics": metrics,
            "total_tokens": sums,
            "mean_tokens_per_task": means,
            "mean_duration_seconds": (sum(r["duration_seconds"] for r in results) / len(results)) if results else None,
        }
        if rub := rubric_summary(by_id, task_ids):
            summary["rubric"] = rub
            if rub["counts"]["scored"]:
                summary["official_score"] = rub["valid_only_leaderboard"]["total"]
                summary["scoring_status"] = (
                    "official_protocol_scored" if rub["complete"] else "official_protocol_partial"
                )
        write_json(output / "summary.json", summary)
        return summary


def export_judge_results(output: Path, task_ids: list[str]) -> None:
    lines = []
    for tid in task_ids:
        p = output / "trials" / tid / _JUDGE_RECORD
        if p.is_file():
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("status") == "scored":
                lines.append(
                    json.dumps(
                        {"model": "codex_cli-codex-cli", "idx": rec["idx"], "result": rec["result"]},
                        ensure_ascii=False,
                    )
                )
    export = output / "judge" / "drb2_result.jsonl"
    export.parent.mkdir(parents=True, exist_ok=True)
    export.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


async def grade_one_drb2(
    task_id: str,
    trial: Path,
    rubric: dict[str, Any] | None,
    client: Any,
    judge_config: drb2_judge.JudgeConfig,
    *,
    force: bool = False,
) -> None:
    res_path = trial / "result.json"
    if not res_path.is_file():
        return
    rec = json.loads(res_path.read_text(encoding="utf-8"))
    if rec.get("status") != "completed":
        rec.update(
            official_score=None,
            scoring_status=_RUBRIC_NOT_JUDGED,
            rubric_scores=None,
            judge={"reason": f"agent status {rec.get('status')}"},
        )
        write_json(res_path, rec)
        return
    report_path = trial / "report.md"
    report = report_path.read_text(encoding="utf-8", errors="ignore") if report_path.is_file() else ""
    if not report.strip():
        rec.update(
            official_score=None,
            scoring_status=_RUBRIC_NOT_JUDGED,
            rubric_scores=None,
            judge={"reason": "empty report"},
        )
        write_json(res_path, rec)
        return
    if rec.get("scoring_status") == _RUBRIC_SCORED and not force:
        return

    attempt_record = Path("judge/attempts") / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + f"-{uuid4().hex}.jsonl"
    )
    started = time.monotonic()
    try:
        result = await drb2_judge.judge_report(
            rubric,
            report,
            client,
            judge_config,
            label=f"idx={task_id}",
            attempts_path=trial / attempt_record,
        )
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    error = result.get("error")
    scores = None if error else drb2_judge.compute_dimension_averages(result)
    public = judge_config.public()
    write_json(
        trial / _JUDGE_RECORD,
        {
            "benchmark": drb2.NAME,
            "task_id": task_id,
            "idx": int(task_id),
            "status": "judge_error" if error else "scored",
            "error": error,
            "scores": scores,
            "judge": public,
            "duration_seconds": round(time.monotonic() - started, 3),
            "judged_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "attempts": str(attempt_record),
            "result": result,
        },
    )
    rec = json.loads(res_path.read_text(encoding="utf-8"))
    rec.update(
        official_score=None if scores is None else scores["total"],
        scoring_status=_RUBRIC_ERROR if error else _RUBRIC_SCORED,
        rubric_scores=scores,
        judge={
            k: public[k]
            for k in ("model", "model_overridden", "upstream_model", "reasoning_effort", "upstream_commit")
        }
        | {"record": str(_JUDGE_RECORD), "error": error},
    )
    write_json(res_path, rec)
    outcome = f"error: {error}" if scores is None else f"total={scores['total']}"
    print(f"Graded idx={task_id} {outcome}", flush=True)


def _judge_source(data_root: Path, data_file: Path | None) -> Path:
    if data_file is not None:
        src = data_file.expanduser().resolve()
        return src / drb2.TASKS_FILENAME if src.is_dir() else src
    return drb2.find_tasks_file(data_root)


async def run_batch(args: argparse.Namespace) -> int:
    tasks = load_drb2_tasks(args)
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)

    resolved = resolve_profile(args.profile)
    profile_path = Path(args.profile)
    serialized = [asdict(t) for t in tasks]
    source_hashes = {
        item["source"]: hashlib.sha256(Path(item["source"]).read_bytes()).hexdigest()
        for t in tasks
        for item in t.metadata.get("workspace_files", [])
    }
    task_ids = [t.task_id for t in tasks]
    config = {
        "codex_runtime": codex_provenance(),
        "codex_settings": codex_settings(resolved, args.max_turns),
        "adapter_revision": 1,
        "benchmark": drb2.NAME,
        "pipeline": "codex-cli",
        "mode": "codex_cli",
        "profile": str(profile_path.resolve()) if profile_path.is_file() else args.profile,
        "profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest() if profile_path.is_file() else None,
        "effective_profile_sha256": _digest(_public_profile(resolved)),
        "agent_model": (resolved.get("llm") or {}).get("model", ""),
        "graph_url": None,
        "recent_turns": None,
        "graph_selection": None,
        "graph_recent_turns": None,
        "task_state_enabled": False,
        "task_state_chars": None,
        "graph_chars": 0,
        "cross_graph_chars": 0,
        "timeout": args.timeout,
        "max_turns": args.max_turns,
        "search_calls": args.search_calls,
        "fetch_calls": args.fetch_calls,
        "fetch_chars": args.fetch_chars,
        "fetch_provider": args.fetch_provider,
        "task_ids": task_ids,
        "dataset_sha256": _digest([serialized, source_hashes]),
        "seed": None,
    }
    write_json(output / "run.json", config)

    cases = output / "_cases"
    cases.mkdir(exist_ok=True, mode=0o700)
    for t in tasks:
        write_json(cases / f"{t.task_id}.json", asdict(t))

    judge_client: Any = None
    judge_cfg: drb2_judge.JudgeConfig | None = None
    contents: dict[int, dict[str, Any]] = {}
    judge_sem = asyncio.Semaphore(max(1, args.judge_workers))
    if not args.no_judge:
        src = _judge_source(args.data_root, args.data_file)
        contents = drb2_judge.load_official_contents(src)
        judge_cfg = drb2_judge.JudgeConfig.from_env()
        judge_client = drb2_judge.OpenAIChatClient(judge_cfg)
        await judge_client.probe()

    worker_sem = asyncio.Semaphore(max(1, args.workers))

    async def _one(t: BenchmarkTask) -> None:
        tid = t.task_id
        trial = output / "trials" / tid
        res_file = trial / "result.json"
        async with worker_sem:
            if prepare_trial(trial, force=args.force_rerun):
                trial.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                failure = "worker_error"
                with (trial / "agent.log").open("a", encoding="utf-8") as log_fp:
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-u",
                        "-m",
                        "benchmarks.public.runner.run_codex_drb2",
                        "_worker",
                        "--out",
                        str(output),
                        "--task-id",
                        tid,
                        cwd=str(_ROOT),
                        stdout=log_fp,
                        stderr=asyncio.subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=args.timeout or None)
                    except TimeoutError:
                        failure = "timeout"
                    finally:
                        if proc.returncode is None:
                            try:
                                os.killpg(proc.pid, 15)
                                await asyncio.wait_for(proc.wait(), 5)
                            except Exception:
                                with contextlib.suppress(Exception):
                                    os.killpg(proc.pid, 9)
                                await proc.wait()
                if not res_file.is_file():
                    write_json(
                        res_file,
                        {
                            "benchmark": drb2.NAME,
                            "task_id": tid,
                            "pipeline": "codex-cli",
                            "mode": "codex_cli",
                            "status": failure,
                            "error": failure,
                            "duration_seconds": round(time.monotonic() - t0, 3),
                            "official_score": None,
                            "scoring_status": _RUBRIC_NOT_JUDGED,
                            "metrics": {},
                            "scoring_errors": [],
                            "usage": collect_usage(trial),
                        },
                    )

        if not args.no_judge and judge_client is not None and judge_cfg is not None:
            async with judge_sem:
                await grade_one_drb2(
                    tid,
                    trial,
                    contents.get(int(tid)),
                    judge_client,
                    judge_cfg,
                    force=args.force_rejudge,
                )

        s = summarize(output, task_ids)
        score_s = f"{s['official_score']:.2f}" if isinstance(s.get("official_score"), (int, float)) else "n/a"
        scored_n = ((s.get("rubric") or {}).get("counts") or {}).get("scored", 0)
        print(
            f"[codex_cli] {s['finished']}/{s['selected']} done (scored={scored_n}) | official_score={score_s}",
            flush=True,
        )

    await asyncio.gather(*(_one(t) for t in tasks))
    if not args.no_judge:
        export_judge_results(output, task_ids)
    final_s = summarize(output, task_ids)
    print(json.dumps(final_s, ensure_ascii=False, indent=2), flush=True)
    rub_complete = bool((final_s.get("rubric") or {}).get("complete")) if not args.no_judge else True
    return 0 if final_s["finished"] == len(tasks) and rub_complete else 1


async def run_judge_only(args: argparse.Namespace) -> int:
    output = Path(args.out).resolve()
    cfg = json.loads((output / "run.json").read_text(encoding="utf-8"))
    task_ids = list(cfg["task_ids"])
    selected = task_ids
    if args.task_ids:
        wanted = [x.strip() for x in args.task_ids.split(",") if x.strip()]
        selected = [tid for tid in task_ids if tid in wanted]
    src = _judge_source(args.data_root, args.data_file)
    contents = drb2_judge.load_official_contents(src)
    judge_cfg = drb2_judge.JudgeConfig.from_env()
    judge_client = drb2_judge.OpenAIChatClient(judge_cfg)
    await judge_client.probe()
    sem = asyncio.Semaphore(max(1, args.workers))

    async def _g(tid: str) -> None:
        async with sem:
            await grade_one_drb2(
                tid,
                output / "trials" / tid,
                contents.get(int(tid)),
                judge_client,
                judge_cfg,
                force=args.force,
            )

    await asyncio.gather(*(_g(tid) for tid in selected))
    export_judge_results(output, task_ids)
    final_s = summarize(output, task_ids)
    print(json.dumps(final_s, ensure_ascii=False, indent=2), flush=True)
    return 0 if bool((final_s.get("rubric") or {}).get("complete")) else 1


def main() -> None:
    import frontier_agent.infra.config  # noqa: F401

    default_root = Path(os.environ.get("FRONTIER_AGENT_DATASETS_DIR") or _ROOT / "benchmarks/public/datasets")
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run")
    pr.add_argument("--out", type=Path, required=True)
    pr.add_argument("--profile", required=True)
    pr.add_argument("--data-root", type=Path, default=default_root)
    pr.add_argument("--data-file", type=Path, default=None)
    pr.add_argument("--language", choices=("zh", "en"), default=None)
    pr.add_argument("--theme", default=None)
    pr.add_argument("--task-ids", default="")
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--workers", type=int, default=6)
    pr.add_argument("--judge-workers", type=int, default=8)
    pr.add_argument("--timeout", type=float, default=3600.0)
    pr.add_argument("--max-turns", type=int, default=200)
    pr.add_argument("--search-calls", type=int, default=50)
    pr.add_argument("--fetch-calls", type=int, default=50)
    pr.add_argument("--fetch-chars", type=int, default=20000)
    pr.add_argument("--fetch-provider", choices=("direct", "serper"), default="direct")
    pr.add_argument("--no-judge", action="store_true", default=False)
    pr.add_argument("--force-rerun", action="store_true", default=False)
    pr.add_argument("--force-rejudge", action="store_true", default=False)

    pj = sub.add_parser("judge")
    pj.add_argument("--out", type=Path, required=True)
    pj.add_argument("--data-root", type=Path, default=default_root)
    pj.add_argument("--data-file", type=Path, default=None)
    pj.add_argument("--task-ids", default="")
    pj.add_argument("--workers", type=int, default=8)
    pj.add_argument("--force", action="store_true", default=False)

    pw = sub.add_parser("_worker")
    pw.add_argument("--out", type=Path, required=True)
    pw.add_argument("--task-id", required=True)

    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "_worker":
        _worker(args.out.resolve(), args.task_id)
        return
    if args.cmd == "judge":
        raise SystemExit(asyncio.run(run_judge_only(args)))
    raise SystemExit(asyncio.run(run_batch(args)))


if __name__ == "__main__":
    main()
