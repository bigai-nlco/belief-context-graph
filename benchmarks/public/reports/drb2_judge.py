"""DeepResearch Bench II rubric judge, ported from the official evaluator.

Source: https://github.com/imlrz/DeepResearch-Bench-II
commit 7c7a9a8cda9dad4e6728f4d6a89bb04541feb222 (``run_evaluation.py``,
``aggregate_scores.py``, ``gpt_client.py``).
Copyright 2025-2026 Ruizhe Li and DeepResearch Bench II Contributors.
Licensed under the Apache License, Version 2.0 (the same license as this
repository; see ``LICENSE`` at the repository root).

Kept verbatim from upstream (so scores follow the official protocol):
``PROMPT_TEMPLATE``, ``FENCED_JSON_PATTERN``, ``_try_clean_and_load``, the rubric batching /
truncation / per-dimension organisation in :func:`judge_report`, and
``compute_dimension_averages``. Limits retain upstream ``.env_example`` values:
50 items per batch, 10 attempts per batch, 150,000 report characters,
``max_completion_tokens=32768``, 600 s timeout.

Changed by this repository (Apache-2.0 §4(b) notice):

* ``requests`` -> ``openai.AsyncOpenAI`` with SDK retries disabled, so each
  upstream attempt is exactly one request; threads -> asyncio.
* A transport error sleeps briefly before the next attempt (upstream retries
  immediately). By default each batch gets at most five attempts; the
  reasoning effort is never lowered between attempts.
* Configuration uses this repository's Judge-specific names. Defaults match
  the upstream example's ``gpt-5.5`` with ``medium`` effort. The model and effort actually used are
  recorded with every result.
* Upstream ``print`` logging -> :mod:`logging`.
* Parse valid JSON before applying the legacy clean-up. Validate exact rubric
  membership and the prescribed result fields, and give invalid-output retries
  concrete formatting feedback without changing any scoring criterion.
* Save per-attempt responses and diagnostics when requested, and account for
  tokens from failed attempts as well as successful ones.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from bcg.core.billing import response_cost

logger = logging.getLogger(__name__)

UPSTREAM_REPOSITORY = "https://github.com/imlrz/DeepResearch-Bench-II"
UPSTREAM_COMMIT = "7c7a9a8cda9dad4e6728f4d6a89bb04541feb222"
UPSTREAM_MODEL = "gpt-5.5"
DEFAULT_MODEL = UPSTREAM_MODEL
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_MAX_OUTPUT_TOKENS = 32768
DEFAULT_TIMEOUT = 600
DEFAULT_CHUNK_SIZE = 50
DEFAULT_MAX_WORKERS = 10
DEFAULT_MAX_RETRIES = 5
DEFAULT_MAX_PAPER_CHARS = 150000
# Upstream README (Oct 2026): temporarily excluded from leaderboard scoring.
LEADERBOARD_EXCLUDED_IDX = frozenset({112, 114})
DIMENSIONS = ("info_recall", "analysis", "presentation")
# compute_dimension_averages output keys.
SCORE_KEYS = ("inforecall", "analysis", "presentation", "total", "blocked_rate")

REASONING_EFFORT_ENV = "DRB2_JUDGE_REASONING_EFFORT"


# =========================
# Prompt template (three-way classification) -- verbatim from upstream
# =========================
PROMPT_TEMPLATE = """
You will receive an article, a task, and a list of grading rubric items. Your job is to assess whether the article satisfies each rubric item, and provide a THREE-WAY score for EACH rubric item.

Scoring rule per rubric item (strict):
- Score = 1: The article clearly satisfies the rubric item AND the specific supporting sentence(s) do NOT cite any reference listed in "blocked" (match by title/urls). For numerical data, exact values must be explicitly listed and match the rubric.
- Score = 0: The article does NOT mention this rubric item at all.
- Score = -1: The article mentions this rubric item, BUT the supporting sentence(s) cite a blocked reference.

For EACH rubric item, you MUST provide:
1. "score": 1, 0, or -1
2. "reason": A brief explanation
3. "evidence": The specific supporting sentence(s) from the article (empty string if score is 0)

The input format is:
<input_format>
{{
    "task": "...",
    "rubric_items": ["rubric item 1", "rubric item 2", ...],
    "blocked": {{
        "title": "...",
        "authors": ["...", "..."],
        "urls": ["...", "..."]
    }}
}}
</input_format>

Your output MUST strictly follow this JSON format (no extra keys, and the rubric item text MUST match the input EXACTLY):
<output_format>
{{
    "results": [
        {{
            "rubric_item": "rubric item 1",
            "score": 1 or 0 or -1,
            "reason": "brief explanation",
            "evidence": "supporting sentence(s) from the article"
        }},
        {{
            "rubric_item": "rubric item 2",
            "score": 1 or 0 or -1,
            "reason": "brief explanation",
            "evidence": "supporting sentence(s) from the article"
        }},
        ...
    ]
}}
</output_format>

CRITICAL: You MUST return results for ALL rubric items in the input, and the "rubric_item" text MUST match the input text EXACTLY (character-level match).

<passage>
{paper}
</passage>
<task_and_rubric>
{rubric}
</task_and_rubric>
Now, please begin your generation
"""


# =========================
# Configuration and transport (adapted)
# =========================
@dataclass(frozen=True)
class JudgeConfig:
    model: str = DEFAULT_MODEL
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    api_key: str | None = None
    base_url: str | None = None
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    timeout: float = DEFAULT_TIMEOUT
    chunk_size: int = DEFAULT_CHUNK_SIZE
    max_retries: int = DEFAULT_MAX_RETRIES
    max_paper_chars: int = DEFAULT_MAX_PAPER_CHARS

    @classmethod
    def from_env(cls) -> JudgeConfig:
        base_url = os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        if base_url:
            base_url = base_url.rstrip("/").removesuffix("/chat/completions")
        return cls(
            model=(os.environ.get("JUDGE_MODEL") or "").strip() or DEFAULT_MODEL,
            reasoning_effort=(os.environ.get(REASONING_EFFORT_ENV) or "").strip()
            or DEFAULT_REASONING_EFFORT,
            api_key=os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or None,
        )

    def public(self) -> dict[str, Any]:
        """Everything that determines a score, without credentials."""
        return {
            "model": self.model,
            "default_model": DEFAULT_MODEL,
            "model_overridden": self.model != DEFAULT_MODEL,
            "upstream_model": UPSTREAM_MODEL,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
            "timeout": self.timeout,
            "chunk_size": self.chunk_size,
            "max_retries": self.max_retries,
            "max_paper_chars": self.max_paper_chars,
            "upstream_repository": UPSTREAM_REPOSITORY,
            "upstream_commit": UPSTREAM_COMMIT,
        }


class ChatClient(Protocol):
    async def complete(self, prompt: str) -> tuple[str, dict[str, int | float]]:
        """Return ``(text, usage_metadata)`` in upstream's usage key names."""
        ...

    async def probe(self) -> None:
        """Raise if the model or its parameters are unusable."""
        ...


class OpenAIChatClient:
    """Upstream ``GPTClient.query`` on the OpenAI SDK, one request per call."""

    def __init__(self, config: JudgeConfig) -> None:
        from openai import AsyncOpenAI

        if not config.api_key:
            raise ValueError("Missing configuration: JUDGE_API_KEY (or OPENAI_API_KEY)")
        headers = {}
        if session := os.environ.get("JUDGE_SESSION"):
            headers["X-Llmhub-Session"] = session
        self.config = config
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=0,
            default_headers=headers or None,
        )

    async def _create(self, prompt: str, max_tokens: int) -> tuple[Any, float | None]:
        raw = await self._client.chat.completions.with_raw_response.create(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort=self.config.reasoning_effort,  # type: ignore[arg-type]
            max_completion_tokens=max_tokens,
            stream=False,
        )
        response = raw.parse()
        return response, response_cost(raw.headers, response.usage)

    async def complete(self, prompt: str) -> tuple[str, dict[str, int | float]]:
        response, cost = await self._create(prompt, self.config.max_output_tokens)
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise ValueError("Invalid Chat Completions response") from exc
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        return content or "", {
            **({"cost": cost} if cost is not None else {}),
            "promptTokenCount": getattr(usage, "prompt_tokens", 0) or 0,
            "candidatesTokenCount": getattr(usage, "completion_tokens", 0) or 0,
            "totalTokenCount": getattr(usage, "total_tokens", 0) or 0,
            "thoughtsTokenCount": getattr(details, "reasoning_tokens", 0) or 0,
        }

    async def probe(self) -> None:
        # Same model and reasoning_effort as grading; tiny output budget.
        await self._create("ok", 16)


# =========================
# JSON fenced block extraction / parsing (standard parser first)
# =========================
FENCED_JSON_PATTERN = r'```json\s*(.*)```'

def _try_clean_and_load(s: str):
    json_clean = re.sub(
        r'"(?P<k>.*?)"(?=\s*:)',
        lambda m: '"' + re.sub(r'(?<!\\)"', r'\"', m.group('k')) + '"',
        s
    )
    return json.loads(json_clean.strip())

def parse_model_text(text: str):
    matches = re.findall(FENCED_JSON_PATTERN, text, re.DOTALL)
    candidates = [*matches, text]
    # The upstream regex can rewrite valid compact JSON, including rubric text
    # containing quotes/colons. Never run it on an already valid JSON response.
    for loader in (json.loads, _try_clean_and_load):
        for candidate in candidates:
            try:
                return loader(candidate.strip()), True
            except json.JSONDecodeError as exc:
                # An exact evidence quote may contain a literal control byte
                # copied from the report. Preserve it inside the JSON string.
                if loader is json.loads and exc.msg.startswith("Invalid control character"):
                    try:
                        return json.loads(candidate.strip(), strict=False), True
                    except json.JSONDecodeError:
                        pass
    return None, False


# =========================
# Batched evaluation and strict, diagnosable output validation
# =========================
def batch_validation_errors(rubric_items: list[str], parsed_result: Any) -> list[str]:
    """Explain schema/exact-match errors; never fuzzy-match or invent scores."""
    if not isinstance(parsed_result, dict):
        return ["The response must be a JSON object with a results array."]
    results = parsed_result.get("results")
    if not isinstance(results, list):
        return ["The results field must be an array of result objects."]
    errors = []
    if len(results) != len(rubric_items):
        errors.append(f"Expected {len(rubric_items)} results, received {len(results)}.")
    returned = []
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            errors.append(f"results[{index}] must be an object, not {type(result).__name__}.")
            continue
        item = result.get("rubric_item")
        if isinstance(item, str):
            returned.append(item)
        else:
            errors.append(f"results[{index}].rubric_item must be the exact input string.")
        score = result.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or score not in (-1, 0, 1):
            errors.append(f"results[{index}].score must be the number -1, 0, or 1.")
        for field in ("reason", "evidence"):
            if not isinstance(result.get(field), str):
                errors.append(f"results[{index}].{field} must be a string.")
    expected_counts, returned_counts = Counter(rubric_items), Counter(returned)
    missing = list((expected_counts - returned_counts).elements())
    unexpected = list((returned_counts - expected_counts).elements())
    if missing:
        errors.append(f"Missing exact rubric_item text ({len(missing)}): {json.dumps(missing, ensure_ascii=False)}")
    if unexpected:
        errors.append(f"Unexpected or duplicate rubric_item text ({len(unexpected)}): {json.dumps(unexpected, ensure_ascii=False)}")
    return errors


def validate_batch_result(rubric_items: list[str], parsed_result: Any) -> bool:
    return not batch_validation_errors(rubric_items, parsed_result)


async def query_rubric_batch(
    client: ChatClient,
    rubric_items: list[Any],
    task: Any,
    blocked: Any,
    paper_content: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    *,
    sleep: Callable[[float], Any] = asyncio.sleep,
    record_attempt: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict] | None, dict]:
    """Grade one upstream batch, retry invalid output with explicit feedback."""
    rubric_input = {
        "task": task,
        "rubric_items": rubric_items,
        "blocked": blocked
    }
    rubric_json = json.dumps(rubric_input, ensure_ascii=False, indent=2)
    base_prompt = PROMPT_TEMPLATE.format(paper=paper_content, rubric=rubric_json)
    prompt = base_prompt
    total_usage: dict[str, int | float] = {}
    spacing_errors: set[int] = set()

    for attempt in range(max_retries):
        started = time.monotonic()
        text, usage_metadata, parsed = "", {}, None
        request_failed = False
        try:
            text, usage_metadata = await client.complete(prompt)
        except Exception as exc:
            request_failed = True
            errors = [f"Request failed ({type(exc).__name__})."]
        else:
            for key, value in usage_metadata.items():
                total_usage[key] = total_usage.get(key, 0) + value
            if not text:
                errors = ["The response was empty. Return the complete JSON object."]
            else:
                parsed, ok = parse_model_text(text)
                errors = batch_validation_errors(rubric_items, parsed) if ok else [
                    "The response was not parseable JSON. Return one complete JSON object."
                ]
        if record_attempt is not None:
            # Deliberately outside the request exception handler: a disk error
            # must stop the job, not trigger another paid model request.
            record_attempt({
                "attempt": attempt + 1,
                "prompt": prompt,
                "response": text,
                "usage": usage_metadata,
                "validation_errors": errors,
                "duration_seconds": round(time.monotonic() - started, 3),
                "status": "request_error" if request_failed else "invalid_output" if errors else "valid",
            })
        if not errors:
            assert isinstance(parsed, dict)
            return parsed["results"], total_usage
        logger.warning("[warn] batch attempt %s/%s failed: %s", attempt + 1, max_retries,
                       "; ".join(errors)[:2000])
        if request_failed:
            if attempt + 1 < max_retries:
                await sleep(min(2.0 ** attempt, 30.0))
            continue
        # A fresh attempt has specific correction feedback, rather than blindly
        # repeating the same invalid/cached response. Scores still come solely
        # from the original report, rubric, and official scoring instructions.
        feedback = "\n".join(errors)[:6000]
        if parsed is None and re.search(r'\\(?:[()\[\] ]|[A-Za-z])', text):
            feedback += (
                "\nCheck JSON escaping in evidence and reason. Preserve the exact source text. "
                r"Encode every literal backslash in a math expression as \u005c, including "
                r"\u005c( and \u005c) for the opening and closing delimiters. "
                r"Sequences such as \(, \), \[ and \] are invalid JSON escapes."
            )
        # Keep earlier whitespace mistakes in the formatting feedback when a
        # later attempt fixes one label but breaks another. Never edit scores
        # or accept an inexact label.
        if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
            labels = [r.get("rubric_item") for r in parsed["results"] if isinstance(r, dict)]
            returned = Counter(x for x in labels if isinstance(x, str))
            missing = Counter(rubric_items) - returned
            extras = {s.replace(" ", "") for s in returned - Counter(rubric_items)}
            spacing_errors.update(i for i, s in enumerate(rubric_items)
                                  if s in missing and s.replace(" ", "") in extras)
        if spacing_errors:
            feedback += (
                "\nSpacing differs across rubric items. Copy these zero-based JSON values exactly. "
                r"Each \u0020 represents one required space. Do not add other spaces inside these values."
            )
            for index in sorted(spacing_errors):
                literal = json.dumps(rubric_items[index], ensure_ascii=False).replace(" ", r"\u0020")
                feedback += f"\nresults[{index}].rubric_item = {literal}"
        double_quotes = [
            (i, item) for i, item in enumerate(rubric_items)
            if isinstance(item, str) and "''" in item
        ]
        if double_quotes:
            feedback += (
                "\nSome input strings contain two consecutive ASCII apostrophes (''). "
                "Use JSON strings for reason and evidence on every result. "
                "For the following zero-based results indices, copy the entire quoted JSON value "
                "from this list into rubric_item, including both literal JSON escapes "
                r"\u0027\u0027 for the two apostrophes. Do not correct punctuation."
            )
            for index, item in double_quotes:
                literal = json.dumps(item, ensure_ascii=False).replace("''", r"\u0027\u0027")
                feedback += f"\nresults[{index}].rubric_item = {literal}"
        prompt = base_prompt + (
            f"\n\n<output_validation_feedback>\nAttempt {attempt + 1} was rejected:\n{feedback}\n"
            f"Return a complete replacement with all {len(rubric_items)} results, in input order. "
            "Copy each rubric_item exactly from the input. Do not rename, omit, or duplicate items. "
            "Keep the original scoring rules; this feedback concerns output format only.\n"
            "</output_validation_feedback>"
        )

    return None, total_usage


async def judge_report(
    content: Any,
    report: str,
    client: ChatClient,
    config: JudgeConfig,
    *,
    label: str = "",
    sleep: Callable[[float], Any] = asyncio.sleep,
    attempts_path: Path | None = None,
) -> dict[str, Any]:
    """Upstream ``process_one_with_chunking`` for one Markdown report.

    ``content`` is the task's raw ``content`` object from
    ``tasks_and_rubrics.jsonl``. Returns upstream's ``result_dict``, or
    an ``error`` at the same failure points, retaining observed token usage.
    """
    rubric_content = content
    chunk_size = config.chunk_size
    max_paper_chars = config.max_paper_chars
    max_retries = config.max_retries

    # Parse rubric_content
    if not isinstance(rubric_content, dict):
        logger.error(f"[err] {label} rubric_content has invalid format")
        return {"error": "invalid rubric_content"}

    task = rubric_content.get("task", "")
    rubric = rubric_content.get("rubric", {})
    blocked = rubric_content.get("blocked", {})

    # Collect all rubric items (across all dimensions)
    all_items = []
    dimension_map = {}  # rubric_item -> dimension
    for dim in ["info_recall", "analysis", "presentation"]:
        items = rubric.get(dim, [])
        if isinstance(items, list):
            for item in items:
                all_items.append(item)
                dimension_map[item] = dim

    if not all_items:
        logger.warning(f"[warn] {label} has no rubric items")
        return {"error": "no rubric items"}

    text_content = report or ""

    # Truncate overly long text
    if text_content and len(text_content) > max_paper_chars:
        logger.info(f"[info] {label} text too long ({len(text_content)}), truncating to {max_paper_chars}")
        text_content = text_content[:max_paper_chars]

    # Batched processing
    if chunk_size <= 0 or chunk_size >= len(all_items):
        # No batching, process all at once
        batches = [all_items]
    else:
        # Split into batches
        batches = [all_items[i:i+chunk_size] for i in range(0, len(all_items), chunk_size)]

    # 累积结果
    all_results = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_thoughts_tokens = 0
    total_tokens_sum = 0
    all_usage_metadata = []  # save full usageMetadata for each batch

    for batch_idx, batch_items in enumerate(batches):
        logger.info(f"[info] {label} processing batch {batch_idx+1}/{len(batches)} ({len(batch_items)} items)")

        def record_attempt(record: dict[str, Any], *, batch: int = batch_idx + 1) -> None:
            if attempts_path is not None:
                attempts_path.parent.mkdir(parents=True, exist_ok=True)
                with attempts_path.open("a", encoding="utf-8") as stream:
                    attempts_path.chmod(0o600)
                    stream.write(json.dumps({"batch": batch, "judge_model": config.model, **record}, ensure_ascii=False) + "\n")

        results, usage_metadata = await query_rubric_batch(
            client, batch_items, task, blocked, text_content,
            max_retries, sleep=sleep, record_attempt=record_attempt,
        )

        all_usage_metadata.append(usage_metadata)

        # Accumulate token counts
        total_input_tokens += usage_metadata.get("promptTokenCount", 0)
        total_output_tokens += usage_metadata.get("candidatesTokenCount", 0)
        total_thoughts_tokens += usage_metadata.get("thoughtsTokenCount", 0)
        total_tokens_sum += usage_metadata.get("totalTokenCount", 0)

        if results is None:
            logger.error(f"[err] {label} batch {batch_idx+1} failed")
            return {
                "error": f"batch {batch_idx+1} failed after {max_retries} attempts",
                "usage_summary": {
                    "total_tokens": total_tokens_sum, "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens, "thoughts_tokens": total_thoughts_tokens,
                },
                "usage_metadata_per_batch": all_usage_metadata,
            }
        all_results.extend(results)

    # Re-organize results by dimension
    scores_by_dimension = {
        "info_recall": {},
        "analysis": {},
        "presentation": {}
    }

    for result in all_results:
        rubric_item = result.get("rubric_item", "")
        score = result.get("score", 0)
        reason = result.get("reason", "")
        evidence = result.get("evidence", "")

        dim = dimension_map.get(rubric_item)
        if dim:
            scores_by_dimension[dim][rubric_item] = {
                "score": score,
                "reason": reason,
                "evidence": evidence
            }

    result_dict = {
        "task": task,
        "scores": scores_by_dimension,
        "usage_summary": {
            "total_tokens": total_tokens_sum,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "thoughts_tokens": total_thoughts_tokens
        },
        "usage_metadata_per_batch": all_usage_metadata  # save full metadata for each batch
    }
    return result_dict


# =========================
# Aggregation -- verbatim from upstream aggregate_scores.py
# =========================
def mean_or_none(values):
    nums = [v for v in values if isinstance(v, (int, float))]
    if not nums:
        return None
    return sum(nums) / len(nums)


def compute_dimension_averages(payload):
    """
    Compute per-dimension averages for three-way scores and the blocked_rate.

    We treat the score as:
        - 1  -> counted as "correct"
        - 0  -> ignored
        - -1 -> counted as "blocked"
    """
    if not isinstance(payload, dict):
        return {}

    out = {}
    scores = payload.get("scores", {}) or {}

    # Mapping: JSON key -> output dimension name
    dim_map = [("info_recall", "inforecall"), ("analysis", "analysis"), ("presentation", "presentation")]

    total_ones = 0
    total_minus_ones = 0
    total_items = 0

    for json_key, out_key in dim_map:
        dim_obj = scores.get(json_key)
        if isinstance(dim_obj, dict) and dim_obj:
            # Collect all score values for this dimension
            score_values = []
            for item_key, item_val in dim_obj.items():  # noqa: B007 -- verbatim upstream
                if isinstance(item_val, dict):
                    score = item_val.get("score")
                    if isinstance(score, (int, float)):
                        score_values.append(score)

            # Compute the fraction of items with score == 1
            ones_count = sum(1 for s in score_values if s == 1)
            minus_ones_count = sum(1 for s in score_values if s == -1)
            items_count = len(score_values)

            if items_count > 0:
                out[out_key] = ones_count / items_count
            else:
                out[out_key] = None

            total_ones += ones_count
            total_minus_ones += minus_ones_count
            total_items += items_count
        else:
            out[out_key] = None

    # Compute overall score (fraction of items with score == 1 across all dimensions)
    if total_items > 0:
        out["total"] = total_ones / total_items
        out["blocked_rate"] = total_minus_ones / total_items
    else:
        out["total"] = None
        out["blocked_rate"] = None

    return out


# =========================
# Data access
# =========================
def load_official_contents(path: Path) -> dict[int, Any]:
    """Upstream ``load_tasks_data``: ``idx -> content`` exactly as stored."""
    contents: dict[int, Any] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            idx_val = obj.get("idx", None)
            if idx_val is not None:
                contents[int(idx_val)] = obj.get("content", "")
        except Exception:
            continue
    return contents


def content_from_task(task: Any) -> dict[str, Any]:
    """Best-effort ``content`` from a loaded task (normalised by ``drb2.py``).

    The offline judge command reads the raw dataset instead; this is only for
    callers that hold a :class:`BenchmarkTask` and no data file.
    """
    reference = task.reference or {}
    return {
        "task": reference.get("task", ""),
        "rubric": reference.get("rubric", {}),
        "blocked": reference.get("blocked", {}),
    }


__all__ = [
    "DEFAULT_MAX_WORKERS",
    "DEFAULT_MODEL",
    "LEADERBOARD_EXCLUDED_IDX",
    "PROMPT_TEMPLATE",
    "SCORE_KEYS",
    "UPSTREAM_COMMIT",
    "UPSTREAM_MODEL",
    "ChatClient",
    "JudgeConfig",
    "OpenAIChatClient",
    "compute_dimension_averages",
    "content_from_task",
    "judge_report",
    "load_official_contents",
    "mean_or_none",
    "parse_model_text",
    "query_rubric_batch",
    "validate_batch_result",
]
