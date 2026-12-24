"""A transient ZIP of existing, already sanitized, individually importable cases."""

from __future__ import annotations

import json
import re
import tempfile
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from tools.case_study_studio.control import APIError, Control, read_json
from workflows._shared.case_study import CASE_NAME

_slots = threading.BoundedSemaphore(2)


@contextmanager
def download(control: Control, run_id: int) -> Iterator[tuple[BinaryIO, int]]:
    if not _slots.acquire(blocking=False):
        raise APIError(429, "已有两份整批导出在进行，请稍后重试")
    try:
        row = control.row(run_id)
        base = control.directory(row)

        def check_status() -> None:
            status = control.row(run_id)["status"]
            if status == "external":
                status = read_json(base / "batch.json").get("status")
            if status not in {
                "finished",
                "finished_with_judge_errors",
                "finished_with_task_errors",
                "interrupted",
                "failed",
                "cancelled",
            }:
                raise APIError(409, "请在运行结束后导出整批标注包")

        check_status()
        run = control.label(run_id)
        manifest = read_json(base / "drb2/run.json")
        ids = manifest.get("task_ids", [])
        if not isinstance(ids, list) or not all(
            isinstance(i, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", i) for i in ids
        ):
            raise APIError(409, "该运行的题目清单无效")
        kept, missing, stamps = [], [], {}

        def stamp(p: Path) -> tuple[int, int, int, int]:
            s = p.stat()
            return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)

        # TemporaryFile is unlinked automatically even on failed downloads. Native
        # browser download streams to disk; neither browser nor server buffers the ZIP.
        with tempfile.TemporaryFile(dir=control.state) as stream:
            with zipfile.ZipFile(
                stream, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as archive:
                for i in dict.fromkeys(ids):
                    p = base / "drb2/trials" / i / CASE_NAME
                    if p.resolve() != p:
                        raise APIError(409, "标注包路径异常")
                    if not p.is_file():
                        missing.append(i)
                        continue
                    stamps[p] = stamp(p)
                    archive.write(p, f"drb2-{i}/{CASE_NAME}")
                    kept.append(i)
                if not kept:
                    raise APIError(409, "该运行还没有可导出的单题标注包")
                archive.writestr(
                    "manifest.json",
                    json.dumps(
                        {"run": run, "benchmark": "drb2", "included": kept, "missing": missing},
                        ensure_ascii=False,
                    ),
                )
            check_status()
            if any(not p.is_file() or stamp(p) != s for p, s in stamps.items()):
                raise APIError(409, "导出期间有题目被替换，请重新导出")
            size = stream.tell()
            stream.seek(0)
            yield stream, size
    finally:
        _slots.release()
