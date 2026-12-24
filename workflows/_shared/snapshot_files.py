"""Read the same logical snapshot stream before and after offline archiving."""

from __future__ import annotations

import io
import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, TextIO

NAMES = {"belief_graph.jsonl", "graph_snapshots.jsonl"}


def packed(path: Path) -> Path:
    return path.with_name(path.name + ".zst")


def receipt(path: Path) -> Path:
    return path.with_name(path.name + ".zst.meta.json")


def available(path: Path) -> bool:
    return path.is_file() or (path.name in NAMES and packed(path).is_file())


def originals(root: Path, name: str) -> list[Path]:
    return sorted(set(root.rglob(name)) | {p.with_suffix("") for p in root.rglob(name + ".zst")})


def original_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return int(json.loads(receipt(path).read_bytes())["size"])


@contextmanager
def open_bytes(path: Path) -> Iterator[BinaryIO]:
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        if path.name not in NAMES:
            raise
    else:
        with stream:
            yield stream
        return
    with subprocess.Popen(
        ["zstd", "-dq", "-c", "--", str(packed(path))], stdout=subprocess.PIPE
    ) as proc:
        assert proc.stdout is not None
        try:
            yield proc.stdout
        except BaseException:
            proc.kill()
            raise
        finally:
            proc.stdout.close()
        if proc.wait():
            raise OSError(f"Cannot decompress {packed(path)}")


@contextmanager
def open_text(path: Path, *, errors: str = "strict") -> Iterator[TextIO]:
    with (
        open_bytes(path) as stream,
        io.TextIOWrapper(stream, encoding="utf-8", errors=errors) as text,
    ):
        yield text
