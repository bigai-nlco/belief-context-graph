"""Per-resource report-task permits for the shared Studio. Standalone CLI runs are unaffected."""
from __future__ import annotations

import asyncio
import fcntl
import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from pathlib import Path

LOCAL = "local"
REMOTE = "remote"
LIMITS = {LOCAL: 2, REMOTE: 6}
TOTAL = sum(LIMITS.values())
# Never renumber 0/1: existing workers and their children can still hold those file locks.
_LOCAL_BITS = (1 << LIMITS[LOCAL]) - 1
MASKS = {LOCAL: _LOCAL_BITS, REMOTE: ((1 << TOTAL) - 1) ^ _LOCAL_BITS}
DB_ENV = "BCG_STUDIO_TASK_SLOT_DB"
RUN_ENV = "BCG_STUDIO_TASK_SLOT_RUN"
OWNER_ENV = "BCG_STUDIO_TASK_SLOT_OWNER"


def pool_for(*models: dict, local_judge: bool = False) -> str:
    """Only a known, entirely remote route may bypass the local vLLM limit."""
    return REMOTE if models and not local_judge and all(m.get("provider") == "litellm" for m in models) else LOCAL


def take(mask: int, count: int) -> int:
    chosen = 0
    for i in range(TOTAL):
        if count > 0 and mask & (1 << i):
            chosen |= 1 << i
            count -= 1
    return chosen


def try_lock(state: Path, index: int) -> int | None:
    fd = os.open(state / f"generation-slot-{index}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd


def busy_mask(state: Path) -> int:
    mask = 0
    for i in range(TOTAL):
        fd = try_lock(state, i)
        if fd is None:
            mask |= 1 << i
        else:
            os.close(fd)
    return mask


def allocate(pool: str, active: list[tuple[int, int, int | None]], busy: int) -> tuple[dict[int, int], int]:
    """Allocate only this pool's bits, preserving locks held by surviving children."""
    allowed = MASKS[pool]
    legacy = sum(demand for _, demand, mask in active if mask is None)
    free = allowed & ~busy
    free &= ~take(free, legacy)  # Older un-gated workers consume capacity in addition to real locks.
    grants = {rid: mask & busy & allowed for rid, _, mask in active if mask is not None}
    # Keep existing slots stable, especially a still-running last task. Only then grow older runs.
    for keep_existing in (True, False):
        for rid, demand, old in active:
            if old is None:
                continue
            bits = take(free & old if keep_existing else free, demand - grants[rid].bit_count())
            grants[rid] |= bits
            free &= ~bits
    return grants, free


class Gate:
    def __init__(self, database: Path, run_id: int, owner: int) -> None:
        self.database, self.run_id, self.owner = database, run_id, owner

    @classmethod
    def from_env(cls) -> Gate | None:
        if DB_ENV not in os.environ:
            return None
        return cls(Path(os.environ[DB_ENV]), int(os.environ[RUN_ENV]), int(os.environ[OWNER_ENV]))

    def mask(self) -> int:
        with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            row = db.execute("""SELECT g.mask FROM run_task_grants g JOIN runs r ON r.id=g.run_id
                WHERE r.id=? AND r.pid=? AND r.cancel=0 AND r.status IN ('starting','running')""",
                             (self.run_id, self.owner)).fetchone()
        if row is None:
            raise RuntimeError("Studio run is no longer scheduled for report generation")
        return row[0]

    def acquire_now(self, limit: int = 1) -> list[int]:
        fds: list[int] = []
        try:
            mask = self.mask()
            for i in range(TOTAL):
                bit = 1 << i
                if mask & bit:
                    fd = try_lock(self.database.parent, i)
                    if fd is not None:
                        fds.append(fd)
                        if not self.mask() & bit:  # reassigned between the read and flock
                            os.close(fds.pop())
                        elif len(fds) == limit:
                            break
            return fds
        except BaseException:
            for fd in fds:
                os.close(fd)
            raise


@asynccontextmanager
async def task_permit() -> AsyncIterator[tuple[int, ...]]:
    gate = Gate.from_env()
    if gate is None:
        yield ()
        return
    while not (fds := gate.acquire_now()):
        await asyncio.sleep(0.25)
    try:
        # The child inherits the lock too: killing just its parent cannot free a live task's slot.
        yield tuple(fds)
    finally:
        for fd in fds:
            os.close(fd)
