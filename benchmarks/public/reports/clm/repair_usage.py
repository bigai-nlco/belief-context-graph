"""Reconcile finished CLM records with saved provider responses, without model calls.

python -m benchmarks.public.reports.clm.repair_usage results/studio/RUN-0060 [--apply]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from .worker import reasoning_count


def _replace(path: Path, value: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
            os.fchmod(f.fileno(), path.stat().st_mode & 0o777)
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def reconcile(trial: Path, apply: bool = False) -> tuple[bool, int]:
    """Use one final response per logical turn; refuse partial or mismatched records."""
    if not (trial / "result.json").is_file():
        raise ValueError("trial not finished")
    root = trial / "clm"
    summary_path, usage_path = root / "summary.json", root / "agent/usage.json"
    summary, usage = (json.loads(p.read_bytes()) for p in (summary_path, usage_path))
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    total = dict.fromkeys(keys, 0)
    count = 0
    files = sorted((root / "turns").glob("*/output.json"))
    if not files or len(files) != summary.get("model_calls"):
        raise ValueError("incomplete response recordings")
    for path in files:
        raw = json.loads(path.read_bytes()).get("usage") or {}
        rt = reasoning_count(raw)
        values = [raw.get("input_tokens", raw.get("prompt_tokens")),
                  raw.get("output_tokens", raw.get("completion_tokens")), raw.get("total_tokens")]
        if rt is None or any(type(v) is not int or v < 0 for v in values) or rt > values[1]:
            raise ValueError(f"missing or inconsistent provider usage at {path.parent.name}")
        count += rt
        for key, v in zip(keys, values, strict=True):
            total[key] += v
    saved = [(usage_path, usage, usage), (summary_path, summary, summary.get("usage") or {})]
    if any(any(item.get(k) != total[k] for k in keys) for _, _, item in saved):
        raise ValueError("recorded input/output/total do not match provider responses")
    changed = False
    for path, document, item in saved:
        if item.get("reasoning_tokens") != count:
            changed = True
            item["reasoning_tokens"] = count
            if apply:
                _replace(path, document)
    return changed, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--wait-seconds", type=int, default=0,
                        help="Also reconcile pending tasks as they finish, for at most this duration")
    args = parser.parse_args()
    root = args.run / "drb2/trials"
    if not root.is_dir():
        parser.error("expected a Studio run directory with drb2/trials")
    changed, errors, tokens, seen = [], {}, 0, set()
    deadline = time.monotonic() + args.wait_seconds
    expected = set(json.loads((root.parent / "run.json").read_bytes())["task_ids"]) if args.wait_seconds else set()
    while True:
        for result in sorted(root.glob("*/result.json")):
            trial = result.parent
            if trial.name in seen or not (trial / "clm").is_dir():
                continue
            seen.add(trial.name)
            try:
                modify, n = reconcile(trial, args.apply)
            except (OSError, ValueError) as e:
                errors[trial.name] = str(e)
                continue
            tokens += n
            if modify:
                changed.append(trial.name)
        pending = expected - seen
        if not pending or time.monotonic() >= deadline:
            break
        batch = json.loads((args.run / "batch.json").read_bytes())
        if batch.get("finished_at"):
            break
        time.sleep(min(10, max(0, deadline - time.monotonic())))
    print(json.dumps(dict(applied=args.apply, checked=len(seen) - len(errors), changed=changed,
                          reasoning_tokens=tokens, errors=errors, pending=sorted(pending))))
    return int(bool(errors or pending))


if __name__ == "__main__":
    raise SystemExit(main())
