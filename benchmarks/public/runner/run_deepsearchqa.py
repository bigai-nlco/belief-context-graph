"""Unified 3-way DeepSearchQA runner (Default 64K / CLM 64K / BCG 64K).

Guarantees strict control-variable alignment across Default ReAct, CLM, and BCG:
- Identical open-web Sx cached research tools (web_search, web_fetch, read_source, find_in_source, run_python_code/bash)
- Strict zero-leakage official DSQA contract: agent workers receive ONLY raw task_id + natural-language question (ground_truth, answer_type, and problem_category are withheld from _cases/ and agent sandboxes)
- Subprocess-per-task isolation, resumable trials/<id>/result.json, and official DSQA set-aware F1 + Fully Correct grading.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from benchmarks.public.judges.deepsearchqa import score_deepsearchqa_full
from benchmarks.public.reports.models import BenchmarkTask
from benchmarks.public.reports.runtime import DEEPSEARCHQA_NAME, ReportPolicy, report_policy
from benchmarks.public.runner.trial_resume import prepare_trial
from workflows._shared.context_modes import GRAPH_FREE_REACT_MODES

_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DSQA_DIR = _ROOT / "benchmarks" / "public" / "datasets" / "DeepSearchQA"
_PIPELINES = ("stateful-react-agent", "clm", "codex-cli")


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


def collect_usage(trial: Path, *, mode: str = "bcg_compaction") -> dict[str, Any]:
    from bcg.core.billing import response_cost

    agent_calls: list[dict[str, int | None]] = []
    summary_calls: list[dict[str, int | None]] = []
    charges: list[float] = []
    fallback_count = 0
    if (trial / "agent").is_dir():
        for path in (trial / "agent").rglob("*.jsonl"):
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if mode == "codex_cli" and event.get("t") in ("llm", "benchmark_summary"):
                    charge = response_cost(None, event.get("usage"))
                    if charge is not None:
                        charges.append(charge)
                if event.get("t") == "llm":
                    agent_calls.append(_token_usage(event.get("usage") or {}))
                elif event.get("t") == "benchmark_summary":
                    summary_calls.append(_token_usage(event.get("usage") or {}))
                if path.name == "requests.jsonl" and event.get("fallback"):
                    fallback_count += 1
    graphs = []
    if (trial / "agent").is_dir():
        for path in (trial / "agent").rglob("state.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if "snapshot" in value and "problem_id" in value:
                raw = (value.get("snapshot") or {}).get("token_usage") or {}
                graphs.append({
                    "path": str(path.relative_to(trial)),
                    "problem_id": value["problem_id"],
                    "usage": raw,
                })
    graph_usage: dict[str, int | None] = _sum_usage([
        _token_usage(g["usage"].get("llm_totals", g["usage"].get("totals", g["usage"])))
        for g in graphs
    ])
    if mode in (*GRAPH_FREE_REACT_MODES, "clm", "codex_cli") and not graphs:
        graph_usage = {key: 0 for key in ("input_tokens", "output_tokens", "total_tokens")}
    agent_usage = _sum_usage([*agent_calls, *summary_calls])
    result = {
        "agent_model_calls": len(agent_calls),
        "compaction_summary_calls": len(summary_calls),
        "agent": agent_usage,
        "graph": graph_usage,
        "combined": _sum_usage([agent_usage, graph_usage]),
        "graph_fallback_calls": fallback_count,
    }
    if mode == "codex_cli":
        result["agent_cost"] = {
            "currency": "USD",
            "reported_usd": sum(charges) if charges else None,
            "reported_calls": len(charges),
            "unpriced_calls": len(agent_calls) + len(summary_calls) - len(charges),
        }
    return result


def resolve_profile(pipeline: str, name: str) -> dict[str, Any]:
    import yaml

    from workflows.stateful_react_agent.profile import load_react_profile

    inline = yaml.safe_load(Path(name).read_text(encoding="utf-8")) if Path(name).is_file() else None
    return load_react_profile(name, inline=inline)


def load_dsqa_rows(data_file: Path, task_ids: str = "", limit: int = 0) -> list[dict[str, str]]:
    if not data_file.is_file():
        raise FileNotFoundError(f"DeepSearchQA data file not found: {data_file}")
    rows = [
        json.loads(line)
        for line in data_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {str(r["task_id"]): r for r in rows}
    if task_ids.strip():
        wanted = [
            tok.removeprefix("deepsearchqa:").removeprefix("dsqa:").strip()
            for tok in task_ids.split(",")
            if tok.strip()
        ]
        missing = [tid for tid in wanted if tid not in by_id]
        if missing:
            raise ValueError(f"Unknown DeepSearchQA task_ids in {data_file}: {missing}")
        rows = [by_id[tid] for tid in wanted]
    if limit > 0:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No DeepSearchQA tasks selected.")
    for r in rows:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(r["task_id"])):
            raise ValueError(f"Unsafe task_id: {r['task_id']!r}")
    return rows


async def execute_dsqa_task(
    task: BenchmarkTask,
    config: dict[str, Any],
    trial: Path,
    *,
    session_factory: Any = None,
) -> dict[str, Any]:
    """Run a single DeepSearchQA task with zero ground-truth or answer_type metadata in worker state."""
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
    meta: dict[str, Any] = {
        "_trial_dir": str(trial),
        "_case_study_defer_export": True,
        "profile": config["profile"],
        "pipeline_id": config["pipeline"],
        "benchmark": DEEPSEARCHQA_NAME,
        "question_id": task.task_id,
        "answer_type": "report",  # Keep verbatim final response without short-line stripping
        "_sys_prompt_addendum": policy.prompt,
        "profile_overrides": {"agent": {"reporter": False, "context_mode": config["mode"]}},
    }
    if config.get("max_turns"):
        meta["profile_overrides"]["agent"].update(
            main_max_turns=config["max_turns"],
            sub_max_turns=config["max_turns"],
        )
    if Path(config["profile"]).is_file():
        import yaml

        meta["profile_inline"] = yaml.safe_load(Path(config["profile"]).read_text(encoding="utf-8"))

    status = "completed"
    error = None
    state: dict[str, Any] = {}
    try:
        with report_policy(policy):
            if config["pipeline"] == "clm":
                from benchmarks.public.reports.clm import run_clm

                state = await run_clm(policy, resolve_profile("clm", config["profile"]), config, trial)
            elif config["pipeline"] == "codex-cli":
                from benchmarks.public.reports.codex_cli import run_codex_cli

                state = await run_codex_cli(
                    policy,
                    resolve_profile("codex-cli", config["profile"]),
                    config,
                    trial,
                )
            else:
                async with (session_factory or BenchmarkSession)() as session:
                    state = await session.run(
                        policy.instruction(),
                        meta=meta,
                        pipeline_id=config["pipeline"],
                        extra_input={"language": "auto"},
                    )
    except Exception as exc:
        status, error = "agent_error", f"{type(exc).__name__}: {exc}"

    answer = str(state.get("final_answer") or state.get("final_content") or "").strip()
    if state.get("stopped_by") == "no_visible_answer":
        status, error, answer = "empty_answer", "no_visible_answer", ""
    elif state.get("llm_error") or state.get("stopped_by") in {"llm_error", "user_rejected", "aborted"}:
        status = "agent_error"
        error = str(state.get("llm_error") or state.get("llm_error_reason") or state.get("stopped_by"))
    elif not answer and status == "completed":
        status = "empty_answer"

    (trial / "answer.txt").write_text(answer, encoding="utf-8")
    usage = collect_usage(trial, mode=config["mode"])
    if usage["graph_fallback_calls"] and status == "completed":
        status = "graph_fallback"

    tool_counts = Counter(ev.get("tool") for ev in policy.trace if isinstance(ev, dict))
    result = {
        "benchmark": DEEPSEARCHQA_NAME,
        "task_id": task.task_id,
        "pipeline": config["pipeline"],
        "mode": config["mode"],
        "status": status,
        "error": error,
        "duration_seconds": round(time.monotonic() - started, 3),
        "predicted_answer": answer,
        "answer_chars": len(answer),
        "tool_calls_total": len(policy.trace),
        "tool_calls_by_name": dict(tool_counts),
        "scoring_status": "pending_judge" if status == "completed" else "not_judged",
        "is_correct": False if status == "empty_answer" else None,
        "f1": 0.0 if status == "empty_answer" else None,
        "dsqa_metrics": (
            {"precision": 0.0, "recall": 0.0, "f1": 0.0, "category": "fully_incorrect", "tp": 0, "fp": 0, "fn": 0}
            if status == "empty_answer"
            else None
        ),
        "usage": usage,
        "stopped_by": state.get("stopped_by"),
        "llm_error_reason": state.get("llm_error_reason") or None,
    }
    write_json(trial / "result.json", result)
    return result


def _worker(output: Path, task_id: str) -> None:
    config = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if (output.parent.parent / "dsqa_scope.json").exists():
        allowed = suite_task_ids(output, Path(config["data_file"]))
        if config.get("task_ids") != allowed or task_id not in (allowed or []):
            raise ValueError("Cannot start a worker outside the current DSQA scope.")
    raw = json.loads((output / "_cases" / f"{task_id}.json").read_text(encoding="utf-8"))
    # Strict zero-leakage assertion: worker case JSON never carries ground_truth or answer_type
    assert "ground_truth" not in raw and "answer_type" not in raw
    task = BenchmarkTask(**raw)
    trial = output / "trials" / task_id
    os.environ["FRONTIER_AGENT_WORKSPACE_DIR"] = str(trial / "sandbox" / "worktree")
    os.environ["FRONTIER_AGENT_OUTPUTS_DIR"] = str(trial / "sandbox" / "outputs")
    os.environ["FRONTIER_AGENT_INPUTS_DIR"] = str(trial / "sandbox" / "inputs")
    os.environ["AGENT_CORE_TRAJECTORY_FORMATS"] = "json,jsonl"
    for sub in ("outputs", "inputs"):
        (trial / "sandbox" / sub).mkdir(parents=True, exist_ok=True)
    asyncio.run(execute_dsqa_task(task, config, trial))


async def grade_trial(
    output: Path,
    row: dict[str, str],
    *,
    force: bool = False,
) -> dict[str, Any]:
    tid = str(row["task_id"])
    trial = output / "trials" / tid
    res_path = trial / "result.json"
    if not res_path.is_file():
        return {"task_id": tid, "scoring_status": "awaiting_run"}
    rec = json.loads(res_path.read_text(encoding="utf-8"))
    # A provider or worker failure can leave a plausible partial answer.
    # Preserve the attempt for recovery, even on a forced judge pass.
    if rec.get("status") != "completed":
        return {**rec, "scoring_status": "not_judged"}
    if rec.get("scoring_status") == "scored" and not force:
        return rec

    predicted = str(rec.get("predicted_answer") or "")
    if not predicted and (trial / "answer.txt").is_file():
        predicted = (trial / "answer.txt").read_text(encoding="utf-8").strip()

    atype = row["answer_type"]
    gt = row["ground_truth"]
    cat = row.get("category", "")
    judge_model = os.environ.get("JUDGE_MODEL") or "google/gemini-2.5-flash"

    if not predicted.strip():
        verdict = "INCORRECT"
        metrics: dict[str, Any] | None = {
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "category": "fully_incorrect", "tp": 0, "fp": 0, "fn": 0,
        }
    else:
        verdict, metrics = await score_deepsearchqa_full(
            row["task_question"],
            gt,
            predicted,
            prompt_type=atype,
        )

    scoring_status = "scored" if (verdict != "NOT_ATTEMPTED" and metrics is not None) else "judge_error"
    rec.update({
        "answer_type": atype,
        "category": cat,
        "ground_truth": gt,
        "judge_model": judge_model,
        "verdict": verdict,
        "is_correct": (verdict == "CORRECT") if scoring_status == "scored" else None,
        "f1": metrics["f1"] if metrics is not None else None,
        "dsqa_metrics": metrics,
        "scoring_status": scoring_status,
    })
    write_json(trial / "judge" / "dsqa_eval.json", {
        "task_id": tid,
        "judge_model": judge_model,
        "answer_type": atype,
        "category": cat,
        "verdict": verdict,
        "metrics": metrics,
        "graded_at": datetime.now(UTC).isoformat(),
    })
    write_json(res_path, rec)
    return rec


def summarize(output: Path, rows: list[dict[str, str]]) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".summary.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _summarize_unlocked(output, rows)


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 6) if vals else None


def _summarize_unlocked(output: Path, rows: list[dict[str, str]]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for r in rows:
        p = output / "trials" / str(r["task_id"]) / "result.json"
        if p.is_file():
            records.append(json.loads(p.read_text(encoding="utf-8")))

    status_counts = dict(Counter(rec.get("status", "unknown") for rec in records))
    scoring_counts = dict(Counter(
        rec.get("scoring_status", "unknown") if rec.get("status") == "completed" else "not_judged"
        for rec in records
    ))
    scored = [
        rec for rec in records
        if rec.get("status") == "completed" and rec.get("scoring_status") == "scored"
        and isinstance(rec.get("dsqa_metrics"), dict)
    ]

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"tasks": 0, "f1": None, "fully_correct": None, "precision": None, "recall": None, "buckets": {}}
        buckets = Counter(rec["dsqa_metrics"]["category"] for rec in subset)
        return {
            "tasks": len(subset),
            "f1": _mean([float(rec["dsqa_metrics"]["f1"]) for rec in subset]),
            "fully_correct": _mean([1.0 if rec.get("is_correct") else 0.0 for rec in subset]),
            "precision": _mean([float(rec["dsqa_metrics"]["precision"]) for rec in subset]),
            "recall": _mean([float(rec["dsqa_metrics"]["recall"]) for rec in subset]),
            "buckets": dict(buckets),
        }

    by_atype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in scored:
        by_atype[str(rec.get("answer_type") or "unknown")].append(rec)
        by_dom[str(rec.get("category") or "unknown")].append(rec)

    usages = [rec["usage"] for rec in records if isinstance(rec.get("usage"), dict)]
    total_tokens = {
        k: _sum_usage([u.get(k) or {} for u in usages])
        for k in ("agent", "graph", "combined")
    }
    n_u = len(usages)
    mean_tokens = {
        k: {
            tk: (round(tv / n_u, 1) if isinstance(tv, int) and n_u > 0 else None)
            for tk, tv in total_tokens[k].items()
        }
        for k in ("agent", "graph", "combined")
    }

    summary = {
        "benchmark": DEEPSEARCHQA_NAME,
        "selected": len(rows),
        "finished": len(records),
        "scored": len(scored),
        "status_counts": status_counts,
        "scoring_counts": scoring_counts,
        "overall": _agg(scored),
        "by_answer_type": {k: _agg(v) for k, v in sorted(by_atype.items())},
        "by_domain": {k: _agg(v) for k, v in sorted(by_dom.items())},
        "mean_duration_seconds": _mean([float(rec["duration_seconds"]) for rec in records if isinstance(rec.get("duration_seconds"), (int, float))]),
        "mean_agent_model_calls": _mean([float(u.get("agent_model_calls", 0)) for u in usages]),
        "graph_fallback_calls": sum(int(u.get("graph_fallback_calls") or 0) for u in usages),
        "total_tokens": total_tokens,
        "mean_tokens_per_task": mean_tokens,
    }
    write_json(output / "summary.json", summary)
    return summary


def suite_task_ids(output: Path, data_file: Path) -> list[str] | None:
    """An optional suite scope is always a prefix of the original shared order."""
    root = output.parent.parent
    order_path = root / "dsqa_task_order.json"
    scope_path = root / "dsqa_scope.json"
    if not order_path.is_file() and not scope_path.is_file():
        return None
    order = json.loads(order_path.read_text(encoding="utf-8"))
    ids = order["task_ids"]
    if not ids or len(set(ids)) != len(ids) or order.get("data_sha256") != hashlib.sha256(data_file.read_bytes()).hexdigest():
        raise ValueError("Invalid DSQA suite order or dataset digest.")
    if scope_path.is_file():
        scope = json.loads(scope_path.read_text(encoding="utf-8"))
        limit = scope.get("limit")
        if (type(limit) is not int or not 0 < limit <= len(ids)
                or scope.get("data_sha256") != order["data_sha256"]
                or scope.get("task_ids") != ids[:limit]):
            raise ValueError("DSQA scope must be an exact, nonempty prefix of the suite.")
        return ids[:limit]
    return ids


def verify_order(output: Path, data_file: Path, rows: list[dict[str, str]]) -> list[str]:
    """Check the shared suite order before writing a manifest or launching workers."""
    ids = [str(row["task_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate DSQA task IDs.")
    fixed = suite_task_ids(output, data_file)
    if fixed is not None:
        if fixed != ids:
            raise ValueError("DSQA dataset or task order differs from the suite manifest.")
        previous = output / "run.json"
        if previous.exists() and json.loads(previous.read_text(encoding="utf-8")).get("task_ids") != ids:
            raise ValueError("Existing DSQA run used a different task order.")
    return ids


async def run_batch(
    args: argparse.Namespace, *, before_worker: Callable[[], Awaitable[None]] | None = None
) -> int:
    data_file = Path(args.data_file).resolve()
    output = Path(args.out).resolve()
    limit = args.limit
    if not limit and not args.task_ids and (output.parent.parent / "dsqa_scope.json").exists():
        limit = len(suite_task_ids(output, data_file) or [])
    rows = load_dsqa_rows(data_file, task_ids=args.task_ids, limit=limit)
    task_ids = verify_order(output, data_file, rows)
    workers = max(1, args.workers)
    limit_file = output.parent.parent / ".dsqa_worker_ceiling"
    if limit_file.is_file():
        ceiling = int(limit_file.read_text(encoding="utf-8"))
        if ceiling < 1:
            raise ValueError("The DSQA worker ceiling must be positive.")
        workers = min(workers, ceiling)
    output.mkdir(parents=True, exist_ok=True)

    resolved = resolve_profile(args.pipeline, args.profile)
    if args.context_mode:
        resolved = {**resolved, "agent": {**(resolved.get("agent") or {}), "context_mode": args.context_mode}}
    from workflows.stateful_react_agent.profile import resolve_context_mode

    if args.pipeline == "clm":
        mode = "clm"
    elif args.pipeline == "codex-cli":
        mode = "codex_cli"
    else:
        mode = resolve_context_mode(resolved.get("agent") or {})
    clm_extra: dict[str, Any] = {}
    if mode == "clm":
        from benchmarks.public.reports.clm import provenance
        from benchmarks.public.reports.clm import settings as clm_settings

        clm_extra = {"clm_runtime": provenance(), "clm_settings": clm_settings(resolved, args.max_turns)}
    elif mode == "codex_cli":
        from benchmarks.public.reports.codex_cli import provenance as codex_provenance
        from benchmarks.public.reports.codex_cli import settings as codex_settings

        clm_extra = {"codex_runtime": codex_provenance(), "codex_settings": codex_settings(resolved, args.max_turns)}

    config = {
        **clm_extra,
        "benchmark": DEEPSEARCHQA_NAME,
        "pipeline": args.pipeline,
        "mode": mode,
        "profile": str(Path(args.profile).resolve()) if Path(args.profile).is_file() else args.profile,
        "data_file": str(data_file),
        "task_ids": task_ids,
        "workers": workers,
        "max_turns": args.max_turns,
        "timeout": args.timeout,
        "search_calls": args.search_calls,
        "fetch_calls": args.fetch_calls,
        "fetch_chars": args.fetch_chars,
        "fetch_provider": args.fetch_provider,
    }
    write_json(output / "run.json", config)

    # Write zero-leakage _cases/<id>.json (ONLY question & task_id; no ground_truth / answer_type / category!)
    for r in rows:
        tid = str(r["task_id"])
        write_json(output / "_cases" / f"{tid}.json", {
            "benchmark": DEEPSEARCHQA_NAME,
            "task_id": tid,
            "question": r["task_question"],
            "metadata": {},
        })

    sem = asyncio.Semaphore(workers)

    # Assign the next row and start its child in one critical section. Waiting
    # for generation and judging stay parallel, regardless of the lane width.
    dispatch_lock = asyncio.Lock()
    ordered = iter(enumerate(rows, 1))
    batch_id = uuid4().hex

    async def _one() -> None:
        async with sem:
            async with dispatch_lock:
                position, row = next(ordered)
                tid = str(row["task_id"])
                trial = output / "trials" / tid
                res_file = trial / "result.json"
                proc = None
                if prepare_trial(trial, force=args.force_rerun):
                    if before_worker is not None:
                        # Hold the dispatch lock so concurrent batches share slots
                        # without reordering the first launches or creating empty trials.
                        await before_worker()
                    trial.mkdir(parents=True, exist_ok=True)
                    with (trial / "worker.log").open("a", encoding="utf-8") as wlog:
                        proc = await asyncio.create_subprocess_exec(
                            os.sys.executable,
                            "-u",
                            "-m",
                            "benchmarks.public.runner.run_deepsearchqa",
                            "_worker",
                            "--out",
                            str(output),
                            "--task-id",
                            tid,
                            cwd=str(_ROOT),
                            stdout=wlog,
                            stderr=asyncio.subprocess.STDOUT,
                            start_new_session=True,
                        )
                    with (output / "dispatch.jsonl").open("a", encoding="utf-8") as audit:
                        audit.write(json.dumps({
                            "batch": batch_id, "position": position, "task_id": tid, "pid": proc.pid,
                            "started_at": datetime.now(UTC).isoformat(),
                        }) + "\n")
            if proc is not None:
                failure = "worker_error"
                t0 = time.monotonic()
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
                    write_json(res_file, {
                        "benchmark": DEEPSEARCHQA_NAME,
                        "task_id": tid,
                        "pipeline": args.pipeline,
                        "mode": mode,
                        "status": failure,
                        "duration_seconds": round(time.monotonic() - t0, 3),
                        "predicted_answer": "",
                        "scoring_status": "not_judged",
                        "usage": collect_usage(trial, mode=mode),
                    })

        if not args.no_judge:
            await grade_trial(output, row, force=args.force_rejudge)

        s = summarize(output, rows)
        ov = s["overall"]
        f1_s = f"{ov['f1'] * 100:.2f}%" if ov["f1"] is not None else "n/a"
        acc_s = f"{ov['fully_correct'] * 100:.2f}%" if ov["fully_correct"] is not None else "n/a"
        print(
            f"[{mode}] {s['finished']}/{s['selected']} done (scored={s['scored']}) | "
            f"F1={f1_s} | FullyCorrect={acc_s}",
            flush=True,
        )

    await asyncio.gather(*(_one() for _ in rows))
    final_s = summarize(output, rows)
    print(json.dumps(final_s, ensure_ascii=False, indent=2), flush=True)
    return 0 if final_s["scored"] == len(rows) and final_s["graph_fallback_calls"] == 0 else 1


async def run_judge_only(args: argparse.Namespace) -> int:
    output = Path(args.out).resolve()
    run_cfg = json.loads((output / "run.json").read_text(encoding="utf-8"))
    data_file = Path(args.data_file or run_cfg["data_file"]).resolve()
    task_ids = args.task_ids or ",".join(run_cfg["task_ids"])
    rows = load_dsqa_rows(data_file, task_ids=task_ids)
    if (output.parent.parent / "dsqa_scope.json").is_file():
        permitted = set(suite_task_ids(output, data_file) or [])
        if any(str(row["task_id"]) not in permitted for row in rows):
            raise ValueError("Cannot judge tasks outside the current DSQA scope.")
    sem = asyncio.Semaphore(max(1, args.workers))

    async def _g(r: dict[str, str]) -> None:
        async with sem:
            await grade_trial(output, r, force=args.force)

    await asyncio.gather(*(_g(r) for r in rows))
    final_s = summarize(output, rows)
    print(json.dumps(final_s, ensure_ascii=False, indent=2), flush=True)
    return 0 if final_s["scored"] == len(rows) else 1


def main() -> None:
    import frontier_agent.infra.config  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run")
    pr.add_argument("--out", required=True)
    pr.add_argument("--pipeline", default="stateful-react-agent", choices=_PIPELINES)
    pr.add_argument("--profile", required=True)
    pr.add_argument("--context-mode", default="", help="Optional context_mode override (e.g. default, bcg_compaction)")
    pr.add_argument("--data-file", default=str(_DEFAULT_DSQA_DIR / "stratified_100_seed42.jsonl"))
    pr.add_argument("--task-ids", default="")
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--workers", type=int, default=8)
    pr.add_argument("--timeout", type=int, default=3600)
    pr.add_argument("--max-turns", type=int, default=200)
    pr.add_argument("--search-calls", type=int, default=80)
    pr.add_argument("--fetch-calls", type=int, default=80)
    pr.add_argument("--fetch-chars", type=int, default=20000)
    pr.add_argument("--fetch-provider", default="direct", choices=("direct", "serper"))
    pr.add_argument("--no-judge", action="store_true", default=False)
    pr.add_argument("--force-rerun", action="store_true", default=False)
    pr.add_argument("--force-rejudge", action="store_true", default=False)

    pj = sub.add_parser("judge")
    pj.add_argument("--out", required=True)
    pj.add_argument("--data-file", default="")
    pj.add_argument("--task-ids", default="")
    pj.add_argument("--workers", type=int, default=8)
    pj.add_argument("--force", action="store_true", default=False)

    pw = sub.add_parser("_worker")
    pw.add_argument("--out", required=True)
    pw.add_argument("--task-id", required=True)

    args = p.parse_args()
    if args.cmd == "_worker":
        _worker(Path(args.out).resolve(), args.task_id)
        return
    if args.cmd == "judge":
        raise SystemExit(asyncio.run(run_judge_only(args)))
    raise SystemExit(asyncio.run(run_batch(args)))


if __name__ == "__main__":
    main()
