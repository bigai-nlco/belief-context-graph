"""Locate authentic excerpts in raw tool output."""
from __future__ import annotations

import difflib
import re

from .._shared.spans import trim_span

# Fuzzy-match acceptance knobs.
FUZZY_MIN_RATIO = 0.6  # matched chars must cover >= 60% of the excerpt
FUZZY_MAX_SPAN_FACTOR = 2.0  # located span must stay near the excerpt length
FUZZY_MAX_SPAN_SLACK = 80

def locate_excerpt(excerpt: str, content: str) -> tuple[int | None, int | None, str]:
    """
    Locate `excerpt` inside `content` and return (start, end, match_kind).
    match_kind in {"exact", "normalized", "fuzzy", "not_found"};
    start/end are None when not found.
    """
    if not excerpt or not content:
        return None, None, "not_found"
    excerpt = excerpt.strip()
    if len(excerpt) < 2:
        return None, None, "not_found"

    # 1) exact
    idx = content.find(excerpt)
    if idx >= 0:
        return idx, idx + len(excerpt), "exact"

    # 2) whitespace-normalized (case-insensitive, any whitespace run matches)
    tokens = excerpt.split()
    if tokens:
        pattern = r"\s+".join(re.escape(t) for t in tokens)
        try:
            m = re.search(pattern, content, flags=re.IGNORECASE)
        except re.error:
            m = None
        if m:
            s, e = trim_span(content, m.start(), m.end())
            if e > s:
                return s, e, "normalized"

    # 3) fuzzy — best-aligned region via difflib matching blocks.
    sm = difflib.SequenceMatcher(None, content, excerpt, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
    if blocks:
        matched = sum(b.size for b in blocks)
        s = blocks[0].a
        e = blocks[-1].a + blocks[-1].size
        span = e - s
        max_span = max(
            len(excerpt) * FUZZY_MAX_SPAN_FACTOR, len(excerpt) + FUZZY_MAX_SPAN_SLACK
        )
        if matched >= FUZZY_MIN_RATIO * len(excerpt) and span <= max_span:
            s, e = trim_span(content, s, e)
            if e > s:
                return s, e, "fuzzy"

    return None, None, "not_found"
