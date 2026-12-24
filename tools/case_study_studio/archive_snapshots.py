"""Lossless, opt-in maintenance for finished, Studio-owned BCG runs."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import stat
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, closing, contextmanager
from pathlib import Path
from typing import BinaryIO

from workflows._shared.snapshot_files import packed, receipt

TERMINAL = {
    "finished",
    "finished_with_task_errors",
    "finished_with_judge_errors",
    "cancelled",
    "interrupted",
    "failed",
}
PATTERNS = ("graphs/*/belief_graph.jsonl", "drb2/trials/*/agent/bcg/graph_snapshots.jsonl")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inflate(src: Path | str, output: BinaryIO | None = None) -> str:
    h = hashlib.sha256()
    with subprocess.Popen(["zstd", "-dq", "-c", "--", str(src)], stdout=subprocess.PIPE) as p:
        assert p.stdout is not None
        with p.stdout as stream:
            while block := stream.read(1 << 20):
                h.update(block)
                if output is not None:
                    output.write(block)
        if p.wait():
            raise ValueError(f"invalid archive: {src}")
    return h.hexdigest()


def stamp(p: Path) -> tuple[int, int, int, int, int]:
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError(f"not a regular file: {p}")
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def convert(
    path: Path, restore: bool, guard: Callable[[], AbstractContextManager]
) -> tuple[int, int]:
    dest, meta = packed(path), receipt(path)
    if any(p.is_symlink() for p in (path, dest, meta)):
        raise ValueError(f"unexpected symlink: {path}")
    if not restore and not path.exists():
        # Already archived; never touch an orphan/corrupt receipt silently.
        if not dest.is_file() or not isinstance(json.loads(meta.read_bytes())["sha256"], str):
            raise ValueError(f"incomplete archive: {path}")
        return 0, 0
    if restore and not dest.exists():
        return 0, 0
    original = dest if restore else path
    before = stamp(original)
    with ExitStack() as stack:
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, directory_fd)

        def temp() -> tempfile._TemporaryFileWrapper:
            f = stack.enter_context(
                tempfile.NamedTemporaryFile(dir=path.parent, prefix=".snapshot-", delete=False)
            )
            stack.callback(Path(f.name).unlink, missing_ok=True)
            return f

        tmp = temp()
        if restore:
            record = json.loads(meta.read_bytes())
            digest = inflate(dest, tmp)
            tmp.flush()
            if digest != record["sha256"] or tmp.tell() != record["size"]:
                raise ValueError(f"restore checksum mismatch: {path}")
            os.fchmod(tmp.fileno(), record["mode"] & 0o777)
            os.utime(tmp.fileno(), ns=(record["mtime_ns"], record["mtime_ns"]))
        else:
            subprocess.run(
                ["zstd", "-q", "-3", "-T1", "-c", "--", str(path)], stdout=tmp, check=True
            )
            digest = sha(path)
            if inflate(tmp.name) != digest:
                raise ValueError(f"archive checksum mismatch: {path}")
            if dest.exists() and inflate(dest) != digest:
                raise ValueError(f"existing archive differs; leaving both copies intact: {path}")
            manifest = temp()
            manifest.write(
                json.dumps(
                    {
                        "sha256": digest,
                        "size": before[2],
                        "mtime_ns": before[3],
                        "mode": stat.S_IMODE(path.stat().st_mode),
                    }
                ).encode()
            )
            manifest.flush()
            os.fsync(manifest.fileno())
        os.fsync(tmp.fileno())
        with guard():
            if stamp(original) != before:
                raise ValueError(f"source changed: {original}")
            if restore:
                if path.exists() and sha(path) != digest:
                    raise ValueError(f"refusing to overwrite different raw file: {path}")
                os.replace(tmp.name, path)
            else:
                os.replace(tmp.name, dest)
                os.replace(manifest.name, meta)
            os.fsync(directory_fd)  # durable replacement before retiring the source
            original.unlink()
            if restore:
                meta.unlink()
            os.fsync(directory_fd)
        return before[2], (path if restore else dest).stat().st_size


def check(db: sqlite3.Connection, root: Path) -> bool:
    if not (root/"batch.json").is_file():
        return False
    row = db.execute(
        "SELECT status,source,managed FROM runs WHERE id=?", (int(root.name[4:]),)
    ).fetchone()
    batch = json.loads((root / "batch.json").read_bytes())
    return (
        row is not None
        and row[2]
        and row[0] in TERMINAL
        and row[1] == "studio/" + root.name
        and batch.get("studio_run_number") == root.name
        and batch.get("status") in TERMINAL
        and batch.get("graph_stopped") is True
        and bool(batch.get("finished_at"))
        and batch.get("graph", {}).get("enabled") is not False
        and (root / "graphs").is_dir()
        and not db.execute(
            "SELECT 1 FROM run_retries WHERE run_id=?", (int(root.name[4:]),)
        ).fetchone()
    )


def process(root: Path, db: sqlite3.Connection, action: str) -> tuple[int, int, int] | None:
    if root.is_symlink() or not re.fullmatch(r"RUN-\d{4,}", root.name) or not check(db, root):
        return None

    @contextmanager
    def guard() -> Iterator[None]:
        # Same short transaction boundary as enqueue/delete; never lock while compressing.
        with db:
            db.execute("BEGIN IMMEDIATE")
            if not check(db, root):
                raise RuntimeError(f"{root.name} is no longer eligible")
            yield

    files = set()
    for pattern in PATTERNS:
        files.update(root.glob(pattern))
        files.update(p.with_suffix("") for p in root.glob(pattern + ".zst"))
    src = dst = count = 0
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for p in sorted(files):
            if p.resolve() != p or not p.is_relative_to(root):
                raise ValueError(f"unsafe snapshot path: {p}")
            if action == "list":
                a, b = (p.stat().st_size, 0) if p.exists() else (0, packed(p).stat().st_size)
            else:
                a, b = convert(p, action == "restore", guard)
            src += a
            dst += b
            count += int(bool(a or b))
    finally:
        os.close(fd)
    return count, src, dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "archive", "restore"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=int)
    group.add_argument("--all-finished", action="store_true")
    a = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    base = repo / "results/studio"
    roots = sorted(base.glob("RUN-*")) if a.all_finished else [base / f"RUN-{a.run:04d}"]
    totals = [0, 0, 0]
    runs = 0
    with closing(
        sqlite3.connect(
            f"file:{repo}/runtime/case-study-studio/studio.sqlite3?mode=rw", uri=True, timeout=20
        )
    ) as db:
        for root in roots:
            stats = process(root, db, a.action)
            if stats is None:
                if not a.all_finished:
                    parser.error("not a stopped Studio BCG run")
                continue
            runs += 1
            totals = [x + y for x, y in zip(totals, stats, strict=True)]
            print(root.name, *stats, flush=True)
    print("TOTAL runs/files/source_bytes/destination_bytes:", runs, *totals, flush=True)


if __name__ == "__main__":
    main()
