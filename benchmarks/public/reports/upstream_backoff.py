"""Space out a single baseline worker's native retries without replaying calls."""
from __future__ import annotations

import asyncio
import fcntl
import random
import time
from pathlib import Path


def reserve_start(trial: Path) -> float:
    """Reserve a request start on this suite's optional shared upstream clock."""
    if trial.parent.name != "trials":
        return 0
    suite = trial.parent.parent.parent.parent
    try:
        gap = float((suite / ".upstream_interval_s").read_text())
    except (FileNotFoundError, ValueError):
        return 0
    if not 0 < gap <= 10:
        return 0
    # Reserve only a timestamp. The lock never spans network I/O or sleep.
    with (suite / ".upstream_next").open("a+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        fp.seek(0)
        now = time.monotonic()
        try:
            start = float(fp.read())
        except ValueError:
            start = now
        if not now <= start <= now + 300:
            start = now
        fp.seek(0)
        fp.truncate()
        fp.write(str(start + gap))
        fp.flush()
        return start - now


class UpstreamBackoff:
    def __init__(self, trial: Path | None = None) -> None:
        self.trial = trial
        self.failures = 0
        self.retry_at = 0.0

    def observe(self, transient: bool, retry_after: str | None = None) -> None:
        if not transient:
            self.failures = 0
            self.retry_at = 0.0
            return
        self.failures = min(self.failures + 1, 3)
        base = 20 * 2 ** (self.failures - 1)
        try:
            seconds = float(retry_after or 0)
        except ValueError:
            seconds = 0
        # Keep time for a response inside the client's request timeout.
        delay = max(base, min(120, seconds)) + random.uniform(0, base / 2)
        self.retry_at = time.monotonic() + delay

    async def wait(self) -> None:
        # The harness may already have slept between attempts.
        remaining = self.retry_at - time.monotonic()
        if remaining > 0:
            await asyncio.sleep(remaining)
        if self.trial is not None:
            delay = reserve_start(self.trial)
            if delay > 0:
                await asyncio.sleep(delay)
