"""Test real file permits and synthetic run admission; never call a model."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.case_study_studio import task_slots as slots
from tools.case_study_studio.control import Control
from tools.case_study_studio.tests.test_control import build_fixture, request_config, write


@pytest.mark.parametrize("legacy", [False, True])
def test_backfill_tail_and_expand_without_restarting(tmp_path: Path, legacy: bool) -> None:
    c = build_fixture(tmp_path)
    user = c.register("allocator")["user"]
    req = request_config(workers=2, tasks={"drb2": ["2", "5", "30"]})
    old, waiting, next_run = [c.create_run(req, user)["id"] for _ in range(3)]
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=12345)) as spawn, \
         patch("tools.case_study_studio.control.alive", return_value=True):
        c.tick()
        with c.connect() as db:
            db.execute("UPDATE runs SET status='running' WHERE id=?", (old,))
            if legacy:
                db.execute("DELETE FROM run_task_grants WHERE run_id=?", (old,))
        root = c.directory(c.row(old))
        write(root, "batch.json", {"status": "running", "phase": "reports", "runner_pid": os.getpid(),
              "studio_run_number": c.label(old), "workers": 2})
        c.prefer_next_run(next_run)
        c.tick()
        assert spawn.call_count == 1
        for tid in ("2", "5"):
            write(root, f"drb2/trials/{tid}/result.json", {"task_id": tid, "status": "completed"})
        c.tick()
        assert spawn.call_count == 2 and c.detail(next_run)["allocated_workers"] == 1
        assert c.row(old)["status"] == "running" and c.row(waiting)["status"] == "queued"
        first = slots.Gate(c.database, next_run, 12345).acquire_now(2)
        assert len(first) == 1
        try:
            with c.connect() as db:
                db.execute("UPDATE runs SET status='judging' WHERE id=?", (old,))
            Control(c.root, c.state).tick()
            assert spawn.call_count == 2 and c.detail(next_run)["allocated_workers"] == 2
            extra = slots.Gate(c.database, next_run, 12345).acquire_now(2)
            try:
                assert len(extra) == 1 and slots.busy_mask(c.state) == slots.MASKS[slots.LOCAL]
            finally:
                for fd in extra:
                    os.close(fd)
        finally:
            for fd in first:
                os.close(fd)


def test_two_one_worker_runs_hold_independent_slots_and_cancel_isolated(tmp_path: Path) -> None:
    c = build_fixture(tmp_path)
    user = c.register("pair")["user"]
    a, b, queued = [c.create_run(request_config(), user)["id"] for _ in range(3)]
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=54321)) as spawn, \
         patch("tools.case_study_studio.control.alive", return_value=True):
        for _ in range(3):
            c.tick()
        assert spawn.call_count == 2 and c.row(queued)["status"] == "queued"
        ga, gb = (slots.Gate(c.database, rid, 54321) for rid in (a, b))
        one, two = ga.acquire_now(2), gb.acquire_now(2)
        try:
            assert len(one) == len(two) == 1
            assert not ga.acquire_now() and not gb.acquire_now()
            c.cancel_run(a, user)
            with pytest.raises(RuntimeError):
                ga.acquire_now()
            with pytest.raises(RuntimeError):
                slots.Gate(c.database, b, 1).acquire_now()  # stale owner of a previous attempt
            assert not c.row(b)["cancel"]
        finally:
            for fd in one + two:
                os.close(fd)


def test_worker_inherits_permit_and_waiter_cannot_start_a_third_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = build_fixture(tmp_path)
    user = c.register("kernel-permit")["user"]
    rid = c.create_run(request_config(workers=2, tasks={"drb2": ["2", "5"]}), user)["id"]
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=12345)):
        c.tick()
    for key, value in [(slots.DB_ENV, str(c.database)), (slots.RUN_ENV, str(rid)), (slots.OWNER_ENV, "12345")]:
        monkeypatch.setenv(key, value)

    async def simulate() -> None:
        async with slots.task_permit() as fds:
            child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                     stdin=subprocess.PIPE, pass_fds=fds)
        try:
            # Only the real child now owns that permit, as when its original launcher exits.
            async with slots.task_permit():
                async def another() -> bool:
                    async with slots.task_permit():
                        return True
                waiter = asyncio.create_task(another())
                await asyncio.sleep(0.1)
                assert not waiter.done() and slots.busy_mask(c.state).bit_count() == 2
                child.communicate(timeout=3)
                assert await asyncio.wait_for(waiter, 2)
        finally:
            child.kill()
            child.wait()
    asyncio.run(simulate())
    assert slots.busy_mask(c.state) == 0


def test_tail_does_not_give_away_a_busy_slot() -> None:
    assert slots.allocate(slots.LOCAL, [(1, 1, 3), (2, 2, 0)], 2) == ({1: 2, 2: 1}, 0)
    assert slots.allocate(slots.LOCAL, [(1, 0, 1), (2, 1, 2)], 1) == ({1: 1, 2: 2}, 0)
    assert slots.allocate(slots.LOCAL, [], 2) == ({}, 1)  # orphan lock remains unavailable
    assert slots.allocate(slots.LOCAL, [(1, 1, None), (2, 2, 1)], 1) == ({2: 1}, 0)
    assert slots.allocate(slots.REMOTE, [], slots.MASKS[slots.LOCAL]) == ({}, slots.MASKS[slots.REMOTE])


@pytest.mark.parametrize("full,other", [("local", "remote"), ("remote", "local")])
def test_saturated_pool_does_not_block_another_even_with_priority(tmp_path: Path, full: str, other: str) -> None:
    c = build_fixture(tmp_path)
    user = c.register("two-pools")["user"]
    def submit(pool, workers):
        return c.create_run(request_config(profile="gpt6-luna" if pool == "remote" else "qwen35-9b",
                            mode="default", workers=workers, tasks={"drb2": ["2", "5", "8", "9", "23", "27"]}), user)["id"]
    cap, other_cap = slots.LIMITS[full], slots.LIMITS[other]
    first, waiting = submit(full, cap), submit(full, 1)
    left, right, tail = submit(other, other_cap - 1), submit(other, 2), submit(other, 1)
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=12345)) as spawn, \
         patch("tools.case_study_studio.control.alive", return_value=True):
        c.tick()
        c.prefer_next_run(waiting)
        for _ in range(4):
            c.tick()
        assert spawn.call_count == 3
        assert c.row(waiting)["status"] == c.row(tail)["status"] == "queued"
        assert c.detail(first)["generation_pool"] == full and c.detail(left)["generation_pool"] == other
        gates = [slots.Gate(c.database, rid, 12345) for rid in (first, left, right)]
        held = []
        try:
            for gate, size in zip(gates, [cap, other_cap - 1, 1], strict=True):
                fds = gate.acquire_now(slots.TOTAL)
                held.extend(fds)
                assert len(fds) == size and not gate.acquire_now()
            assert slots.busy_mask(c.state) == slots.MASKS[full] | slots.MASKS[other]
        finally:
            for fd in held:
                os.close(fd)
        with c.connect() as db:
            db.execute("UPDATE runs SET status='judging' WHERE id=?", (first,))
        c.tick()
        assert c.detail(waiting)["allocated_workers"] == 1 and c.row(tail)["status"] == "queued"


def test_live_pre_split_cloud_run_keeps_its_old_permits(tmp_path: Path) -> None:
    c = build_fixture(tmp_path)
    user = c.register("legacy-cloud")["user"]
    tasks = {"drb2": ["2", "5", "8", "9", "23", "27"]}
    old, new = [c.create_run(request_config(mode="default", profile="gpt6-luna", workers=n, tasks=tasks), user)["id"]
                for n in (2, 6)]
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=12345)), \
         patch("tools.case_study_studio.control.alive", return_value=True):
        c.tick()
        cfg = json.loads(c.row(old)["config"])
        cfg.pop("generation_pool")
        with c.connect() as db:
            db.execute("UPDATE runs SET config=? WHERE id=?", (json.dumps(cfg), old))
            db.execute("UPDATE run_task_grants SET mask=? WHERE run_id=?", (slots.MASKS[slots.LOCAL], old))
        c.tick()
        assert slots.Gate(c.database, old, 12345).mask() == slots.MASKS[slots.LOCAL]
        assert c.detail(new)["allocated_workers"] == 4
        with c.connect() as db:
            db.execute("UPDATE runs SET status='judging' WHERE id=?", (old,))
        c.tick()
        assert slots.Gate(c.database, new, 12345).mask() == slots.MASKS[slots.REMOTE]
