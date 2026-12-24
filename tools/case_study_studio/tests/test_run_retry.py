"""Offline replacement tests: real on-disk Studio artifacts, no model calls."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.case_study_studio import run_job, run_retry, run_version
from tools.case_study_studio.control import APIError, Control, read_json
from tools.case_study_studio.tests.test_control import build_fixture, request_config, write
from workflows._shared.case_study import export_batch, export_case, read_bundle

Sample = tuple[Control, int, dict, Path]


def record(root: Path, i: str, status: str, label: str, *, scored: bool = False) -> Path:
    trial = root / "drb2/trials" / i
    write(trial, "result.json", {"benchmark": "deepresearch_bench_ii", "task_id": i, "status": status,
          "duration_seconds": 1, "official_score": 0.5 if scored else None,
          "scoring_status": "official_protocol_scored" if scored else "judge_error" if status == "completed" else "not_judged",
          "rubric_scores": {"total": .5} if scored else None, "usage": {}})
    write(trial, "report.md", label)
    write(trial, "agent/trajectories/react_agent.jsonl", '{"t":"llm","turn":1,"content":"test"}\n')
    if scored:
        write(trial, "judge/drb2_rubric.json", {"idx": int(i), "status": "scored", "result": {"answer": label}})
    write(root, f"drb2/_cases/{i}.json", {"question": f"unique question {i}"})
    export_case(trial, metadata={"question": f"unique question {i}"})
    return trial


@pytest.fixture
def sample(tmp_path: Path) -> Sample:
    c = build_fixture(tmp_path / "repo")
    u = c.register("reviewer")["user"]
    run = c.create_run(request_config(mode="bcg", tasks={"drb2": ["2", "5", "8"]}), u)
    rid = run["id"]
    folder = c.directory(c.row(rid))
    record(folder, "2", "completed", "successful record", scored=True)
    record(folder, "5", "timeout", "obsolete failed record")
    record(folder, "8", "completed", "judge alone failed")
    write(folder, "drb2/run.json", {"task_ids": ["2", "5", "8"], "mode": "bcg", "pipeline": "stateful-react-agent"})
    write(folder, "batch.json", {"status": "finished_with_task_errors", "requested_ids": {"drb2": ["2", "5", "8"]},
                                "code_version": {"commit": "original"}, "agent": {"model": "Qwen3.5-9B"}})
    for i in ("2", "5"):
        write(folder, f"drb2/trials/{i}/agent/bcg/state.json", {"problem_id": f"graph-{i}"})
        write(folder, f"graphs/graph-{i}/marker", i)
    write(folder, "graphs/lost-old/trajectory_stream.jsonl", '{"turn":{"role":"user","content":"unique question 5"}}\n')
    write(folder, "graphs/unknown/marker", "not attributable")
    write(folder, "drb2/export/deepresearch_bench_ii/report/bcg-stateful-react-agent/idx-5.md", "obsolete export")
    for i in ("2", "5", "50"):
        for suffix in ("gz", "sha256", "preview-v3-digest.json.gz"):
            write(c.state, f"evidence/{rid}/drb2/{i}.json.{suffix}", "frozen evidence " + i)
    now = "2026-11-01T00:00:00+00:00"
    with c.connect() as db:
        db.execute("UPDATE runs SET status='finished_with_task_errors',started_at=?,finished_at=? WHERE id=?", (now, now, rid))
        for i in ("2", "5"):
            db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?)", (rid, "drb2", i, u["id"], 2,
                       '{"status":"reviewed"}', "digest", now))
            j = db.execute("INSERT INTO ai_reviews(run_id,benchmark,task_id,requested_by,status,created_at) "
                           "VALUES (?,'drb2',?,?,'completed',?)", (rid, i, u["id"], now)).lastrowid
            write(c.ai_reviews.output(j), "marker", i)
    export_batch(folder / "drb2")
    return c, rid, u, folder


def body(c: Control, rid: int) -> dict:
    detail = c.detail(rid)
    return {"confirmation": detail["number"], "task_ids": detail["retry_task_ids"], "revision": detail["finished_at"]}


def start(sample: Sample) -> tuple[dict, Path]:
    c, rid, u, root = sample
    request = body(c, rid)
    assert request["task_ids"] == ["5"]
    reply = run_retry.enqueue(c, rid, u, request)
    assert reply["id"] == rid and reply["task_ids"] == ["5"]
    with c.connect() as db:
        job = run_retry.get(db, rid)
    return job, run_retry.stage(root, job["token"])


def finish(sample: Sample, job: dict, status: str = "finished", error: str | None = None) -> None:
    c, rid, _, _ = sample
    meta = {"started_at": "retry-start", "finished_at": "retry-end", "code_version": {"commit": "new"}}
    run_retry.finish(c, rid, job, json.loads(c.row(rid)["config"]), meta, status, error)


def test_retry_handoff_reads_only_staged_attempt(sample: Sample, monkeypatch: pytest.MonkeyPatch) -> None:
    c, rid, user, original = sample
    _, work = start(sample)
    other = c.create_run(request_config(workers=2, tasks={"drb2": ["2", "5"]}), user)["id"]
    with c.connect() as db:
        db.execute("UPDATE runs SET status='running',pid=42424 WHERE id=?", (rid,))
    handoff = {"studio_run_number": c.label(rid), "status": "running", "phase": "judging",
               "judge": {"enabled": True, "started_at": "now"}, "graph_stopped": True, "report_slot_released": True}
    write(original, "batch.json", handoff)
    monkeypatch.setattr("tools.case_study_studio.control.alive", lambda *_: True)
    monkeypatch.setattr("tools.case_study_studio.control.subprocess.Popen", lambda *a, **kw: SimpleNamespace(pid=54321))
    c.tick()
    assert c.row(rid)["status"] == "running" and c.detail(other)["allocated_workers"] == 1
    write(work, "batch.json", handoff)
    c.tick()
    assert c.row(rid)["status"] == "judging" and c.row(other)["status"] == "starting"
    assert c.detail(other)["allocated_workers"] == 2
    assert c.detail(rid)["retrying_ids"] == ["5"] and not c.detail(rid)["can_retry_failed"]


def test_scoped_publication_and_reclaim(sample: Sample) -> None:
    c, rid, _, root = sample
    saved = root / "drb2/trials/2/result.json"
    before = (saved.stat().st_ino, saved.read_bytes())
    manifest = (root / "drb2/run.json").read_bytes()
    job, work = start(sample)
    assert [t["status"] for t in c.detail(rid)["tasks"]] == ["completed", "queued", "completed"]
    trial = record(work, "5", "completed", "new report", scored=True)
    write(trial, "agent/bcg/state.json", {"problem_id": "replacement"})
    write(work, "graphs/replacement/marker", "new")
    write(work, "drb2/export/deepresearch_bench_ii/report/bcg-stateful-react-agent/idx-5.md", "new report")
    assert not c.detail(rid)["tasks"][1]["annotatable"]
    finish(sample, job)
    assert before == (saved.stat().st_ino, saved.read_bytes())
    assert (root / "drb2/run.json").read_bytes() == manifest
    assert (root / "drb2/trials/5/report.md").read_text() == "new report"
    assert (root / "drb2/export/deepresearch_bench_ii/report/bcg-stateful-react-agent/idx-5.md").read_text() == "new report"
    assert {p.name for p in (root / "graphs").iterdir()} == {"graph-2", "unknown", "replacement"}
    assert not (c.state / f"evidence/{rid}/drb2/5.json.gz").exists()
    assert len(list((c.state / f"evidence/{rid}/drb2").iterdir())) == 6  # not task 2 or 50
    assert [p.read_text() for p in (c.state / "ai-reviews").glob("*/marker")] == ["2"]
    assert [t["reviews"] != [] for t in c.detail(rid)["tasks"]] == [True, False, False]
    assert not work.exists() and not list(root.rglob(".retry-*-old-*"))
    assert read_json(root / "drb2/summary.json")["status_counts"] == {"completed": 3}
    assert c.detail(rid)["status"] == "finished_with_judge_errors"  # another completed task wasn't graded
    assert {json.loads(line)["idx"] for line in (root / "drb2/judge/drb2_result.jsonl").read_text().splitlines()} == {2, 5}
    assert not (root / "drb2/case-studies.json.gz").exists()
    combined = read_bundle(export_batch(root / "drb2")[0])["cases"]
    assert {i["task_id"] for i in combined} == {"2", "5", "8"}
    assert "obsolete failed record" not in json.dumps(combined)
    assert read_json(root / "batch.json")["code_version"] == {"commit": "original"}
    assert read_json(root / "batch.json")["task_code_versions"] == {"5": {"commit": "new"}}
    assert c.detail(rid)["retry_task_ids"] == []


def test_confirm_staleness_active_and_cancel(sample: Sample) -> None:
    c, rid, user, root = sample
    request = body(c, rid)
    for change in ({"task_ids": ["2", "5"]}, {"revision": "stale"}, {"path": "../"}, {"confirmation": "wrong"}):
        with pytest.raises(APIError):
            run_retry.enqueue(c, rid, user, {**request, **change})
    with pytest.raises(APIError):
        run_retry.enqueue(c, 1, user, body(c, 1))  # imported run
    _, work = start(sample)
    with pytest.raises(APIError):
        run_retry.enqueue(c, rid, user, request)
    with pytest.raises(APIError):
        c.delete_run(rid, user, c.label(rid))
    c.cancel_run(rid, user)
    assert not work.exists() and not c.detail(rid)["retrying_ids"]
    assert (root / "drb2/trials/5/report.md").read_text() == "obsolete failed record"
    assert c.detail(rid)["can_retry_failed"]


def test_failed_preflight_and_interrupted_artifacts(sample: Sample) -> None:
    c, rid, _, root = sample
    job, work = start(sample)
    write(work, "drb2/trials/5/agent.log", "no terminal result")
    finish(sample, job, "failed", "preflight failed")
    assert c.detail(rid)["tasks"][1]["status"] == "timeout"
    assert (root / "graphs/graph-5/marker").is_file() and not work.exists()
    job, work = start(sample)
    write(work, "partial.log", "interrupted")
    with c.connect() as db:
        db.execute("UPDATE runs SET status='running',pid=NULL WHERE id=?", (rid,))
    c.tick()
    assert c.row(rid)["status"] == "interrupted" and not work.exists()
    assert (root / "drb2/trials/5/report.md").read_text() == "obsolete failed record"


def test_again_failed_is_new_record_and_removes_old_export(sample: Sample) -> None:
    c, rid, _, root = sample
    job, work = start(sample)
    record(work, "5", "worker_error", "new failure")
    finish(sample, job, "finished_with_task_errors")
    assert c.detail(rid)["tasks"][1]["status"] == "worker_error"
    assert (root / "drb2/trials/5/report.md").read_text() == "new failure"
    assert not (root / "drb2/export/deepresearch_bench_ii/report/bcg-stateful-react-agent/idx-5.md").exists()
    assert not (root / "graphs/graph-5").exists()


def test_partial_retry_keeps_the_unfinished_original_and_full_denominator(sample: Sample) -> None:
    c, rid, u, root = sample
    record(root, "8", "agent_error", "original eight")
    assert body(c, rid)["task_ids"] == ["5", "8"]
    run_retry.enqueue(c, rid, u, body(c, rid))
    with c.connect() as db:
        job = run_retry.get(db, rid)
    assert job
    work = run_retry.stage(root, job["token"])
    record(work, "5", "completed", "new five", scored=True)
    write(work, "drb2/trials/8/agent.log", "unfinished")
    finish(sample, job, "cancelled")
    assert (root / "drb2/trials/5/report.md").read_text() == "new five"
    assert (root / "drb2/trials/8/report.md").read_text() == "original eight"
    assert read_json(root / "drb2/summary.json")["selected"] == 3
    assert c.detail(rid)["retry_task_ids"] == ["8"]


def test_active_jobs_block_replacement_and_idle_time_is_excluded(sample: Sample) -> None:
    c, rid, u, _ = sample
    request = body(c, rid)
    with c.connect() as db:
        db.execute("UPDATE ai_reviews SET status='queued' WHERE run_id=? AND task_id='2'", (rid,))
    assert not c.detail(rid)["can_retry_failed"]
    with pytest.raises(APIError, match="正在执行"):
        run_retry.enqueue(c, rid, u, request)
    assert run_retry.active_seconds(
        {"started_at": "2026-01-01T10:00Z", "finished_at": "2026-01-01T10:10Z"},
        {"started_at": "2026-03-01T10:00Z", "finished_at": "2026-03-01T10:05Z"}) == 900


def test_publication_failure_rolls_back_already_moved_files(sample: Sample) -> None:
    c, rid, _, root = sample
    job, work = start(sample)
    record(work, "5", "completed", "new report")
    with c.connect() as db:
        db.execute("CREATE TRIGGER reject_commit BEFORE UPDATE OF committed ON run_retries "
                   "BEGIN SELECT RAISE(ABORT,'simulate failed commit'); END")
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        finish(sample, job)
    run_retry.recover(c, rid, job["token"])
    assert (root / "drb2/trials/5/report.md").read_text() == "obsolete failed record"
    assert (root / "graphs/graph-5/marker").exists()
    assert (c.state / f"evidence/{rid}/drb2/5.json.gz").exists()
    assert c.detail(rid)["tasks"][1]["reviews"] and not work.exists()


def test_refuses_symlink_or_changed_task(sample: Sample) -> None:
    c, rid, _, root = sample
    job, work = start(sample)
    record(work, "5", "completed", "new report")
    write(work, "drb2/_cases/5.json", {"question": "changed!"})
    with pytest.raises(RuntimeError, match="题目内容"):
        finish(sample, job)
    write(work, "drb2/_cases/5.json", {"question": "unique question 5"})
    (work / "graphs").symlink_to(root / "graphs", target_is_directory=True)
    with pytest.raises(APIError, match="软链接"):
        finish(sample, job)
    run_retry.recover(c, rid, job["token"])
    assert (root / "graphs/graph-5/marker").exists()


def test_worker_runs_and_grades_only_the_failed_subset(sample: Sample, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import dotenv
    import httpx
    import yaml

    c, rid, _, root = sample
    _, work = start(sample)
    profiles = c.root / "tools/case_study_studio/profiles"
    # Use the original resolved Agent and Graph files, not a fresh model choice.
    # This historical snapshot differs from today's default. The retry must
    # use the actual saved request dialect, not reconstruct it from the preset.
    archived = yaml.safe_load((profiles / "qwen35-9b.yaml").read_text())
    archived["llm"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] = False
    write(root, "agent.yaml", yaml.safe_dump(archived))
    (root / "graph.yaml").write_bytes((profiles / "graph.yaml").read_bytes())
    monkeypatch.setattr(sys, "argv", ["run_job", "--root", str(c.root), "--state", str(c.state), "--run-id", str(rid)])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.chdir(c.root)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(run_job.signal, "signal", lambda *_: None)
    monkeypatch.setattr(run_job, "local_graph_port", lambda: 18765)
    monkeypatch.setattr(run_version, "capture_version", lambda *_: ({"commit": "fixture"}, {}))
    monkeypatch.setattr(dotenv, "dotenv_values", lambda *_: {"LITELLM_OPENAI_API_KEY": "fixture", "SERPER_API_KEY": "fixture"})
    monkeypatch.setattr(httpx, "get", lambda *_a, **_k: SimpleNamespace(status_code=200, raise_for_status=lambda: None,
        json=lambda: {"data": [{"id": "Qwen3.5-9B", "max_model_len": 65536}]}))
    def preflight(cmd: list[str], **_: object) -> SimpleNamespace:
        assert cmd[cmd.index("--task-ids")+1] == "drb2:5" and "--dry-run" in cmd
        return SimpleNamespace(returncode=0)
    seen = []
    def spawn(cmd: list[str], **_: object) -> SimpleNamespace:
        if "bcg.apps.online_server" in cmd:
            seen.append("graph")
            assert Path(cmd[cmd.index("--output-dir")+1]) == work / "graphs"
        else:
            assert Path(cmd[cmd.index("--out")+1]) == work / "drb2"
            if "judge" in cmd:
                seen.append("judge")
                assert read_json(work / "drb2/run.json")["task_ids"] == ["5"]
                record(work, "5", "completed", "new report", scored=True)
                write(work, "drb2/summary.json", {"rubric": {"complete": True}})
            else:
                seen.append("agent")
                assert cmd[cmd.index("--task-ids")+1] == "drb2:5"
                staged = yaml.safe_load((work / "agent.yaml").read_text())
                assert staged["agent"]["context_mode"] == "bcg"
                assert staged["llm"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
                write(work, "drb2/run.json", {"task_ids": ["5"]})
                record(work, "5", "completed", "new report")
        return SimpleNamespace(pid=999999, returncode=0, poll=lambda: None if "bcg.apps.online_server" in cmd else 0)
    monkeypatch.setattr(run_job.subprocess, "run", preflight)
    monkeypatch.setattr(run_job.subprocess, "Popen", spawn)
    monkeypatch.setattr(run_job, "stop_tree", lambda *_: None)
    run_job.main()
    assert seen == ["graph", "agent", "judge"]
    assert (root / "drb2/trials/5/report.md").read_text() == "new report" and not work.exists()
    assert read_json(root / "batch.json")["task_code_versions"] == {"5": {"commit": "fixture"}}
