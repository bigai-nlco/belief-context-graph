"""Retry failed Studio tasks in isolation, then replace their published records in place."""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from tools.case_study_studio.control import TERMINAL, APIError, alive, now, read_json
from tools.case_study_studio.run_deletion import ACTIVE
from workflows._shared.context_modes import GRAPH_MODES

if TYPE_CHECKING:
    import sqlite3

    from tools.case_study_studio.control import Control

FAILED = (TERMINAL | {"failed"}) - {"completed"}
STOPPED = {"finished", "finished_with_task_errors", "finished_with_judge_errors", "failed", "interrupted", "cancelled"}
_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_BUNDLE = re.compile(r"case-studies(?:-\d{3,})?\.json\.gz")
Pair = tuple[str, str, str | None]
Journal = list[tuple[str, str, str | None, bool]]


def eligibility(managed: bool, status: str, tasks: list[dict], busy: bool = False) -> tuple[list[str], bool]:
    ids = [t["id"] for t in tasks if t["status"] in FAILED]
    return ids, bool(managed and status in STOPPED and ids and not busy)


def active_seconds(batch: dict, attempt: dict) -> float | None:
    """Batch wall time excludes idle days between the initial run and a retry."""
    def duration(record: dict, end: str | None) -> float:
        return max(0.0, (datetime.fromisoformat(end or record["finished_at"])
                         - datetime.fromisoformat(record["started_at"])).total_seconds())
    try:
        previous = batch.get("active_seconds")
        elapsed = duration(batch, None) if previous is None else float(previous)
        return elapsed + (duration(attempt, attempt.get("finished_at") or now()) if attempt.get("started_at") else 0)
    except (KeyError, TypeError, ValueError):
        return None


def _owned(base: Path, relative: str) -> Path:
    rel = Path(relative)
    if base.is_symlink() or rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise APIError(409, "记录路径异常，未执行替换")
    path = base
    for part in rel.parts:
        path /= part
        if path.is_symlink():
            raise APIError(409, "记录路径含软链接，未执行替换")
    return path


def stage(root: Path, token: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{24}", token):
        raise ValueError("Invalid retry token")
    return _owned(root, ".retry-" + token)


def get(db: sqlite3.Connection, run_id: int) -> dict | None:
    row = db.execute("SELECT * FROM run_retries WHERE run_id=?", (run_id,)).fetchone()
    return {**dict(row), "ids": json.loads(row["ids"])} if row else None


def enqueue(control: Control, run_id: int, user: dict, data: dict) -> dict:
    number = control.label(run_id)
    if set(data) != {"confirmation", "task_ids", "revision"} or data["confirmation"] != number:
        raise APIError(400, "请确认运行编号及要替换的失败题目")
    with control.lock, control.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM users WHERE id=?", (user.get("id"),)).fetchone():
            raise APIError(401, "请先登录")
        row = control.row(run_id)
        if not row["managed"] or row["source"] != f"studio/{number}":
            raise APIError(409, "仅支持重跑由运行中心启动的测试")
        root = _owned(control.results, row["source"])
        if (row["status"] not in STOPPED or get(db, run_id)
                or alive(row["pid"], "case_study_studio/run_job.py")
                or alive(read_json(root / "batch.json").get("runner_pid"), str(root))):
            raise APIError(409, "请等待运行结束后再重跑")
        detail = control.detail(run_id)
        ids = detail["retry_task_ids"]
        if not detail["can_retry_failed"]:
            raise APIError(409, "没有可重跑的失败题目，或仍有标注、总结正在执行")
        if ids != data["task_ids"] or data["revision"] != detail["finished_at"]:
            raise APIError(409, "运行结果已变化，请刷新后重新确认")
        config = json.loads(row["config"])
        configured = config.get("tasks", {}).get("drb2", [])
        if not set(ids).issubset(configured) or any(not _ID.fullmatch(i) for i in configured):
            raise APIError(409, "题号与原始运行配置不一致")
        local_judge = control.local_judge()
        config["generation_pool"] = control.generation_pool(config, local_judge)
        control.check_queue_room(db, config["generation_pool"], local_judge)
        db.execute("INSERT INTO run_retries(run_id,token,ids) VALUES (?,?,?)",
                   (run_id, secrets.token_hex(12), json.dumps(ids)))
        db.execute("UPDATE runs SET status='queued',cancel=0,pid=NULL,finished_at=NULL,error=NULL,config=? WHERE id=?",
                   (json.dumps(config), run_id))
    return {"id": run_id, "number": number, "task_ids": ids, "status": "queued"}


def _graph_ids(trial: Path) -> set[str]:
    """Use the trace's explicit session IDs, never a substring of a task ID."""
    memory = _owned(trial, "agent/bcg")
    ids = set()
    state = _owned(memory, "state.json")
    if state.is_file():
        # The first fields are version, scope and problem_id; snapshots can be huge.
        with state.open("rb") as f:
            match = re.search(rb'"problem_id"\s*:\s*"([A-Za-z0-9_-]{1,150})"', f.read(4096))
        if match:
            ids.add(match[1].decode("ascii"))
    for name in ("requests.jsonl", "sessions.jsonl"):
        path = _owned(memory, name)
        if path.is_file():
            with path.open("rb") as f:
                for line in f:
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue  # interrupted final line
                    value = event.get("problem_id") if isinstance(event, dict) else None
                    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,150}", value):
                        ids.add(value)
    return ids


def _unindexed_graphs(base: Path, bench: Path, targets: set[str], all_ids: list[str],
                      known: set[str]) -> set[str]:
    """An older interrupted worker may have died before saving its new session ID."""
    questions: dict[str, set[str]] = {}
    for i in all_ids:
        question = read_json(_owned(bench, f"_cases/{i}.json")).get("question")
        if isinstance(question, str) and question:
            questions.setdefault(question, set()).add(i)
    found = set()
    for directory in _owned(base, "graphs").glob("*"):
        if directory.name in known or not directory.is_dir() or directory.is_symlink():
            continue
        stream = _owned(directory, "trajectory_stream.jsonl")
        if not stream.is_file():
            continue
        with stream.open("rb") as f:
            for _ in range(2):  # graph preamble, then the original user input
                try:
                    turn = json.loads(f.readline(256 * 1024)).get("turn", {})
                except (ValueError, UnicodeError):
                    break
                if isinstance(turn, dict) and turn.get("role") == "user" and isinstance(turn.get("content"), str):
                    owners = questions.get(turn["content"])
                    if owners and owners <= targets:
                        found.add(directory.name)
                    break
    return found


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _paths(control: Control, root: Path, work: Path, scope: str, rel: str, src: str | None,
           run_id: int) -> tuple[Path, Path | None, Path]:
    if scope == "run":
        dest = _owned(root, rel)
    elif scope == "private" and (rel.startswith(f"evidence/{run_id}/drb2/")
            or re.fullmatch(r"(?:ai-reviews|run-summaries)/\d+", rel)):
        dest = _owned(control.state, rel)
    else:
        raise ValueError("Invalid retry artifact")
    new = _owned(work, src) if src else None
    backup = dest.with_name(f"{work.name}-old-{dest.name}")
    return dest, new, backup


def _rollback(control: Control, root: Path, work: Path, run_id: int, journal: Journal) -> None:
    for scope, rel, src, existed in reversed(journal):
        dest, new, backup = _paths(control, root, work, scope, rel, src, run_id)
        if backup.exists() or (not existed and new is not None and not new.exists()):
            if new is not None and dest.exists() and not new.exists():
                dest.rename(new)
            if backup.exists():
                backup.rename(dest)


def _cleanup(control: Control, root: Path, work: Path, run_id: int, journal: Journal) -> None:
    for scope, rel, src, _ in journal:
        _, _, backup = _paths(control, root, work, scope, rel, src, run_id)
        if backup.exists():
            _remove(backup)
    _remove(work)


def _prepare(root: Path, work: Path, ids: list[str], full_ids: list[str],
             config: dict, meta: dict) -> tuple[list[str], list[Pair], dict]:
    """Build whole-run aggregates offline using hardlinks, without copying successful trials."""
    from benchmarks.public.reports import drb2
    from benchmarks.public.runner.run_reports import export_judge_results, summarize
    from tools.case_study_studio.run_version import public_version
    from workflows._shared.case_study import CASE_NAME, export_batch

    canonical = _owned(root, "drb2")
    subset = _owned(work, "drb2")
    manifest = read_json(_owned(canonical, "run.json"))
    all_ids = manifest.get("task_ids", full_ids)
    if (not isinstance(all_ids, list) or any(not isinstance(i, str) or not _ID.fullmatch(i) for i in all_ids)
            or set(all_ids) != set(full_ids) or not set(ids).issubset(all_ids)):
        raise RuntimeError("原运行的题号清单不一致")
    ready = []
    for i in ids:
        previous = read_json(_owned(canonical, f"trials/{i}/result.json"))
        record = read_json(_owned(subset, f"trials/{i}/result.json"))
        if previous.get("status") == "completed":
            raise RuntimeError("原题已完成，不覆盖")
        if record.get("status") in (FAILED | {"completed"}) and str(record.get("task_id")) == i:
            report = _owned(subset, f"trials/{i}/report.md")
            if record["status"] == "completed" and (not report.is_file() or not report.stat().st_size):
                raise RuntimeError("重跑标为完成但没有报告，保留原记录")
            a, b = (_owned(base, f"_cases/{i}.json") for base in (canonical, subset))
            if a.is_file() and (not b.is_file() or json.loads(a.read_bytes()) != json.loads(b.read_bytes())):
                raise RuntimeError("重跑使用的题目内容已变更，保留原记录")
            ready.append(i)
    if not ready:
        return [], [], {}
    joined = _owned(work, ".combined")
    joined.mkdir()
    pairs = []
    def target(rel: str, source: Path | None = None) -> None:
        pairs.append(("run", rel, str(source.relative_to(work)) if source is not None else None))

    # Reuse the official reducer/exports; neither the Agent nor Judge runs for kept tasks.
    for i in all_ids:
        base = subset if i in ready else canonical
        for name in ("result.json", "judge/drb2_rubric.json", CASE_NAME):
            origin = _owned(base, f"trials/{i}/{name}")
            if origin.is_file():
                dest = joined / "trials" / i / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(origin, dest)
    totals = summarize(joined, all_ids)
    export_judge_results(joined, {**config, **manifest, "task_ids": all_ids})
    bundles = {p.name: p for p in export_batch(joined, task_ids=all_ids)}
    for name in sorted(bundles.keys() | {p.name for p in canonical.glob("case-studies*.json.gz") if _BUNDLE.fullmatch(p.name)}):
        target(f"drb2/{name}", bundles.get(name))
    target("drb2/summary.json", joined / "summary.json")
    target("drb2/judge/drb2_result.jsonl", joined / "judge/drb2_result.jsonl")

    for i in ready:
        target(f"drb2/trials/{i}", subset / "trials" / i)
        folder = f"export/{drb2.NAME}/report/{config['mode']}-{config.get('pipeline','stateful-react-agent')}"
        source = _owned(subset, f"{folder}/idx-{i}.md")
        target(f"drb2/{folder}/idx-{i}.md", source if source.is_file() else None)
    if config["mode"] in GRAPH_MODES:
        kept_graphs = set().union(*(_graph_ids(canonical / "trials" / i) for i in all_ids if i not in ready))
        old_graphs = set().union(*(_graph_ids(canonical / "trials" / i) for i in ready)) - kept_graphs
        if set(ready) == set(all_ids):
            old_graphs.update(p.name for p in _owned(root, "graphs").glob("*") if p.is_dir())
        else:
            old_graphs |= _unindexed_graphs(root, canonical, set(ready), all_ids, kept_graphs | old_graphs)
        new_graphs = (set(p.name for p in _owned(work, "graphs").glob("*") if p.is_dir()) if len(ready) == len(ids)
                      else set().union(*(_graph_ids(subset / "trials" / i) for i in ready)))
        for graph_id in sorted(old_graphs | new_graphs):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", graph_id):
                raise RuntimeError("Graph 记录标识异常")
            source = _owned(work, f"graphs/{graph_id}")
            dest = _owned(root, f"graphs/{graph_id}")
            if graph_id in new_graphs and dest.exists() and graph_id not in old_graphs:
                raise RuntimeError("Graph 记录与保留的题目冲突")
            target(f"graphs/{graph_id}", source if graph_id in new_graphs and source.is_dir() else None)

    batch = read_json(_owned(root, "batch.json"))
    versions = batch.setdefault("task_code_versions", {})
    for i in ready:
        versions[i] = meta.get("code_version", {})
    batch["last_retry"] = {"task_ids": ready, "started_at": meta["started_at"], "finished_at": meta["finished_at"],
                          "code_version": public_version(meta.get("code_version"))}
    return ready, pairs, {"batch": batch, "summary": totals}


def finish(control: Control, run_id: int, job: dict, config: dict, meta: dict, status: str, error: str | None) -> None:
    from benchmarks.public.runner.run_reports import write_json
    root = _owned(control.results, f"studio/{control.label(run_id)}")
    work = stage(root, job["token"])
    ready, pairs, aggregate = _prepare(root, work, job["ids"], config["tasks"]["drb2"], config, meta)
    if ready:
        summary, batch = aggregate["summary"], aggregate["batch"]
        if status in {"finished", "finished_with_task_errors", "finished_with_judge_errors"}:
            if config.get("judge_reports") and not (summary.get("rubric") or {}).get("complete"):
                status = "finished_with_judge_errors"
            elif summary["finished"] != summary["selected"] or set(summary["status_counts"]) - {"completed"}:
                status = "finished_with_task_errors"
            else:
                status = "finished"
        if (seconds := active_seconds(batch, meta)) is not None:
            batch["active_seconds"] = seconds
        batch.update(status=status, finished_at=meta["finished_at"], graph_stopped=meta.get("graph_stopped", True))
        batch.pop("runner_pid", None)
        batch["exit_codes"] = {**batch.get("exit_codes", {}), **meta.get("exit_codes", {})}
        write_json(work / ".combined/batch.json", batch)
        pairs.append(("run", "batch.json", ".combined/batch.json"))
    elif not error:
        error = "重跑没有产生新的单题结果，原记录已保留"
    if not ready and status == "finished":
        status = "failed"
    evidence = _owned(control.state, f"evidence/{run_id}/drb2")
    for i in ready:
        for path in evidence.glob(f"{i}.json.*"):
            pairs.append(("private", str(path.relative_to(control.state)), None))
    with control.connect() as db:
        reviews = [r for r in db.execute("SELECT * FROM ai_reviews WHERE run_id=?", (run_id,))
                   if r["task_id"] in ready and r["benchmark"] == "drb2"]
        human_ids = {r[0] for r in db.execute("SELECT task_id FROM reviews WHERE run_id=? AND benchmark='drb2'", (run_id,))}
        # Run summaries depend on annotation inputs and task statuses, not raw
        # Agent traces. An unchanged failure with no annotations leaves them valid.
        invalidate_summaries = bool(reviews or human_ids.intersection(ready) or any(
            read_json(root / "drb2/trials" / i / "result.json").get("status")
            != read_json(work / "drb2/trials" / i / "result.json").get("status") for i in ready))
        summaries = db.execute("SELECT * FROM run_summaries WHERE run_id=?", (run_id,)).fetchall() if invalidate_summaries else []
        if any(r["status"] in ACTIVE for r in [*reviews, *summaries]):
            raise RuntimeError("标注或总结仍在写入，未替换原记录")
        pairs += [("private", f"ai-reviews/{r['id']}", None) for r in reviews]
        pairs += [("private", f"run-summaries/{r['id']}", None) for r in summaries]
        journal = []
        for scope, rel, src in pairs:
            dest, new, backup = _paths(control, root, work, scope, rel, src, run_id)
            if backup.exists() or backup.is_symlink() or (new is not None and not new.exists()):
                raise RuntimeError("重跑产物不完整，未替换原记录")
            if new is not None or dest.exists():
                journal.append((scope, rel, src, dest.exists()))
        db.execute("UPDATE run_retries SET journal=? WHERE run_id=?", (json.dumps(journal), run_id))
    # Persist the rename journal first. Recovery can undo a killed publisher or
    # finish reclaiming old files after a successful SQLite commit.
    with control.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for scope, rel, src, existed in journal:
            dest, new, backup = _paths(control, root, work, scope, rel, src, run_id)
            if existed:
                dest.rename(backup)
            if new is not None:
                dest.parent.mkdir(parents=True, exist_ok=True)
                new.rename(dest)
        for i in ready:
            for table in ("ai_reviews", "reviews"):
                db.execute(f"DELETE FROM {table} WHERE run_id=? AND benchmark='drb2' AND task_id=?", (run_id, i))
        if invalidate_summaries:
            db.execute("DELETE FROM run_summaries WHERE run_id=?", (run_id,))
        db.execute("UPDATE runs SET status=?,error=?,finished_at=? WHERE id=?", (status, error, meta["finished_at"], run_id))
        db.execute("UPDATE run_retries SET committed=1 WHERE run_id=?", (run_id,))
    recover(control, run_id, job["token"])


def recover(control: Control, run_id: int, token: str, *, message: str = "重跑中断，未替换的原记录已保留") -> None:
    """Called after normal publication or once the owning worker is known to have exited."""
    with control.connect() as db:
        job = get(db, run_id)
    if not job or job["token"] != token:
        return
    root = _owned(control.results, f"studio/{control.label(run_id)}")
    work = stage(root, job["token"])
    journal = json.loads(job["journal"])
    if not job["committed"]:
        _rollback(control, root, work, run_id, journal)
    _cleanup(control, root, work, run_id, journal)
    with control.connect() as db:
        if not job["committed"]:
            db.execute("UPDATE runs SET status='interrupted',finished_at=?,error=? WHERE id=?", (now(), message, run_id))
        db.execute("DELETE FROM run_retries WHERE run_id=? AND token=?", (run_id, job["token"]))
