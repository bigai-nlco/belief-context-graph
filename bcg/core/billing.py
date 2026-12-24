"""Read one completed request's USD charge, not its component breakdown."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def response_cost(headers: Mapping[str, str] | None, usage: Any = None) -> float | None:
    body = usage.get("cost") if isinstance(usage, Mapping) else getattr(usage, "cost", None)
    for candidate in ((headers or {}).get("x-litellm-response-cost"), body):
        if isinstance(candidate, bool) or not isinstance(candidate, (int, float, str)):
            continue
        try:
            value = float(candidate)
        except (ValueError, OverflowError):
            continue
        if math.isfinite(value) and value >= 0:
            return value
    return None
