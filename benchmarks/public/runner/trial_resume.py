"""Resume checks shared by the Codex DRB2 and DeepSearchQA runners."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4


def reached_output_limit(trial: Path, result: dict) -> bool:
    """Codex exits 1 for both truncated tool calls and transport failures."""
    if result.get("pipeline") != "codex-cli" or result.get("status") != "agent_error":
        return False
    # Inspect only the last request. A later stream failure can lack output.json.
    turns = trial / "codex" / "turns"
    latest = max((p for p in turns.glob("*") if p.name.isdigit()),
                 key=lambda p: int(p.name), default=None)
    if latest is None:
        return False
    try:
        response = json.loads((latest / "output.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    if not isinstance(response, dict) or response.get("status") != "incomplete":
        return False
    details = response.get("incomplete_details")
    usage = response.get("usage")
    limit = response.get("max_output_tokens")
    return (
        isinstance(details, dict) and details.get("reason") == "max_output_tokens"
        and isinstance(limit, int) and limit > 0
        and isinstance(usage, dict) and usage.get("output_tokens") == limit
    )


def prepare_trial(trial: Path, *, force: bool) -> bool:
    """Keep terminal results and move old attempts aside before starting a worker."""
    if not trial.is_dir() or not any(trial.iterdir()):
        return True
    if not force:
        try:
            result = json.loads((trial / "result.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            result = None
        if isinstance(result, dict) and (
            result.get("status") == "completed" or reached_output_limit(trial, result)
        ):
            return False
    archive = trial.parent.parent / f"trials_archive_resume_{uuid4().hex}"
    archive.mkdir()
    trial.rename(archive / trial.name)
    return True
