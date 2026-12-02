"""Usage telemetry for FrontierAgent's auxiliary, tool-free summary calls."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
SUMMARY_USAGE_FILE = "benchmark_summary.jsonl"


class SummaryUsageRecorder:
    """Forward the native request unchanged, recording usage outside the Agent loop."""

    def __init__(self, agent_llm: Any, directory: Path) -> None:
        self.agent_llm = agent_llm
        self.path = directory / SUMMARY_USAGE_FILE

    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        response = await self.agent_llm.chat(*args, **kwargs)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"t": "benchmark_summary", "usage": getattr(response, "usage", None)}) + "\n")
        except (OSError, TypeError, ValueError):
            # A failed telemetry write must never retry a successful paid call.
            logger.warning("Could not record benchmark compaction usage", exc_info=True)
        return response
