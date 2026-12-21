"""
extract.py
==========
Single-call incremental graph update for the streaming engine.

`update_graph(...)` runs one LLM call per turn. The model returns:
  * new belief nodes,
  * new decision nodes, and
  * typed relations among new nodes and existing nodes.

Valid relation types: depends_on, supplements, contradicts.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import re
import sys
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .decisions import DecisionClassifier

from .._shared.tool_queries import (
    extract_pure_tool_calls,
    extract_tool_calls,
    rule_tool_call_belief,
    strip_valid_tool_calls,
)
from .._shared.tool_results import (
    ToolResult,
    compact_tool_result,
    extract_tool_results,
    parse_source_body,
    parse_tool_result,
    source_cache_metadata,
)
from . import llm
from .prompts import (
    build_assistant_tool_result_extraction_prompt,
    build_layered_relation_extraction_prompt,
    build_layered_relation_extraction_prompt_pair,
    build_node_extraction_prompt,
    build_node_extraction_prompt_pair,
    build_relation_extraction_prompt,
    build_relation_extraction_prompt_pair,
    build_update_prompt,
    format_clustered_sentences_for_prompt,
    format_sentences_for_prompt,
)

from bcg.core.confidence import VALID_STANCES, _norm_stance
VALID_RELATION_TYPES = {"depends_on", "supplements", "contradicts"}


def _call_graph_model(
    client: Any,
    model: str,
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    retries: int = 3,
    backoff: float = 2.0,
    usage_label: str | None = None,
    reasoning_effort: str | None = None,
    legacy_combined_prompt: str | None = None,
) -> str:
    """Invoke chat completions with separated `[system, user]` messages while preserving test seams."""
    call_fn = getattr(llm, "call_model", None)
    is_monkeypatched = call_fn is not None and getattr(call_fn, "__module__", "") != "bcg.construct.unified.llm"
    if is_monkeypatched or not hasattr(client, "chat"):
        combined = (
            legacy_combined_prompt
            if legacy_combined_prompt is not None
            else (f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt)
        )
        if call_fn is not None:
            sig = inspect.signature(call_fn)
            if "system_prompt" in sig.parameters:
                return llm.call_model(
                    client,
                    model,
                    user_prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    retries=retries,
                    backoff=backoff,
                    usage_label=usage_label,
                    reasoning_effort=reasoning_effort,
                )
        return llm.call_model(
            client,
            model,
            combined,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
            backoff=backoff,
            usage_label=usage_label,
            reasoning_effort=reasoning_effort,
        )

    configured_temperature = getattr(
        client,
        getattr(llm, "_CLIENT_TEMPERATURE_ATTRIBUTE", "_bcg_model_temperature"),
        None,
    )
    if "qwen" in model.casefold() and isinstance(configured_temperature, (int, float)):
        temperature = float(configured_temperature)
    eff_effort = llm.resolve_reasoning_effort(model, reasoning_effort)
    norm_temp = llm._normalize_temperature_for_model(model, temperature)
    if model.lower().startswith("gpt-6") and eff_effort != "none" and norm_temp is not None:
        norm_temp = 1
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if "qwen" in model.casefold():
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": eff_effort != "none"}}
    else:
        kwargs["reasoning_effort"] = eff_effort
    if norm_temp is not None:
        kwargs["temperature"] = norm_temp
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    eff_label = usage_label if usage_label is not None else getattr(llm.USAGE, "current_label", None)
    full_audit_text = f"{system_prompt}\n\n{user_prompt}"
    with contextlib.suppress(Exception):
        llm._log_prompt(
            {
                "ts": datetime.now(UTC).isoformat(),
                "model": model,
                "label": eff_label,
                "max_tokens": max_tokens,
                "temperature": norm_temp,
                "reasoning_effort": eff_effort,
                "system_prompt_len": len(system_prompt),
                "prompt_len": len(user_prompt),
                "system_prompt": system_prompt,
                "prompt": user_prompt,
            }
        )
    create_with_charge = getattr(llm, "create_chat_with_charge", None)
    accepts_charge = "charge" in inspect.signature(llm._record_usage).parameters
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            if callable(create_with_charge) and accepts_charge:
                resp, charge = create_with_charge(client, kwargs)
                llm._record_usage(resp, model=model, prompt=full_audit_text, label=usage_label, charge=charge)
            else:
                resp = client.chat.completions.create(**kwargs)
                llm._record_usage(resp, model=model, prompt=full_audit_text, label=usage_label)
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
            print(f"    [retry {attempt + 1}/{retries}] {type(e).__name__}: {e}", file=sys.stderr)
            if attempt < retries - 1:
                time.sleep(backoff**attempt)
    raise RuntimeError(f"All retries failed: {last_err}")


def _extraction_token_limit(
    model: str, reasoning_effort: str | None, max_tokens: int | None, json_limit: int,
) -> int:
    """Keep compact JSON caps unless reasoning/thinking shares that output budget.

    Fact/node limits still apply. Only the token ceiling uses the configured
    model budget so reasoning cannot consume a 768-token JSON-only allowance.
    """
    if llm.resolve_reasoning_effort(model, reasoning_effort) != "none":
        return int(max_tokens or 16384)
    return min(int(max_tokens or json_limit), json_limit)


def _clean_str(v: Any) -> str | None:
    if (
        isinstance(v, str)
        and v.strip()
        and v.strip().lower() not in ("null", "none", "n/a")
    ):
        return v.strip()
    return None


def _clean_stance(value: Any) -> str:
    return _norm_stance(value)


def _attach_source_rank(node: dict[str, Any], raw: dict[str, Any], items: list[dict[str, Any]]) -> None:
    """Accept a model-selected rank only if it uniquely exists in this result."""
    rank = raw.get("source_rank")
    if type(rank) is int and sum(item.get("rank") == rank for item in items) == 1:
        node["source_rank"] = rank


def _clean_entities(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    entities: list[str] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, str):
            continue
        entity = raw.strip()
        if not entity or entity in seen:
            continue
        seen.add(entity)
        entities.append(entity)
    return entities


def _clean_node(
    raw: Any,
    mode: str,
    n_sentences: int,
    ordinal: int,
    *,
    node_type: str,
    preserve_model_tmp_id: bool = False,
) -> dict[str, Any] | None:
    """Validate / coerce one belief or decision object from the model."""
    if not isinstance(raw, dict):
        return None

    text_key = "decision" if node_type == "decision" else "belief"
    text = raw.get(text_key)
    if not isinstance(text, str) or not text.strip():
        # Allow decision objects that used the historical `belief` key by mistake.
        if node_type == "decision" and isinstance(raw.get("belief"), str):
            text = raw.get("belief")
        else:
            return None

    # Two-phase extraction does not need the model to invent temporary ids:
    # relations are generated later against code-owned global ids.  Keep the
    # model-provided value only for the legacy single-response node+edge API,
    # where relations in that same response must reference temporary ids.
    prefix = "d" if node_type == "decision" else "n"
    tmp = f"{prefix}{ordinal}"
    if preserve_model_tmp_id:
        model_tmp = raw.get("tmp_id")
        if isinstance(model_tmp, str) and model_tmp.strip():
            tmp = model_tmp.strip()

    primary_text_key = "decision" if node_type == "decision" else "belief"
    out: dict[str, Any] = {
        "tmp_id": tmp,
        "node_type": node_type,
        primary_text_key: text.strip(),
        "stance": _clean_stance(raw.get("stance")),
        "entities": _clean_entities(raw.get("entities")),
    }
    from .task_state import clean_annotation

    out.update(clean_annotation(raw))
    query = _clean_str(raw.get("query"))
    tool_name = _clean_str(raw.get("tool_name"))
    if query is not None:
        out["query"] = query
    if tool_name is not None:
        out["tool_name"] = tool_name

    if mode != "excerpt":
        idx_in = raw.get("supporting_sentence_indices")
        indices: list[int] | None = None
        if isinstance(idx_in, list):
            cleaned = sorted(
                {
                    int(i)
                    for i in idx_in
                    if isinstance(i, (int, float)) and 0 <= int(i) < n_sentences
                }
            )
            if cleaned:
                indices = cleaned
        out["supporting_sentence_indices"] = indices
    else:
        excerpts_in = raw.get("supporting_excerpts") or []
        excerpts = [e.strip() for e in excerpts_in if isinstance(e, str) and e.strip()]
        if not excerpts:
            return None
        out["supporting_excerpts"] = excerpts
    return out


def _attach_and_complete_tool_call_nodes(
    beliefs: list[dict[str, Any]],
    *,
    role: str,
    content: str,
    mode: str,
    sentences: list[str],
    seen_tmp: set[str],
    ordinal: int,
) -> int:
    """Guarantee one code-owned node per tool call in a mixed Assistant turn.

    The model decides the semantic wording. The source tool-call JSON remains
    authoritative for ``tool_name`` and ``query``; unmatched model metadata is
    discarded, and omitted query nodes are synthesized deterministically.
    """

    if role.strip().lower() != "assistant":
        for node in beliefs:
            node.pop("query", None)
            node.pop("tool_name", None)
        return ordinal

    calls = extract_tool_calls(content)
    unmatched = list(enumerate(calls))

    for node in beliefs:
        model_query = _clean_str(node.get("query"))
        belief_text = str(node.get("belief") or "")
        match_position: int | None = None
        for position, (_, call) in enumerate(unmatched):
            if model_query == call.query or (call.query and call.query in belief_text):
                match_position = position
                break
        if match_position is None:
            node.pop("query", None)
            node.pop("tool_name", None)
            continue
        call_index, call = unmatched.pop(match_position)
        # Tool use is represented as an ordinary belief with code-owned
        # natural-language text. ``query`` remains metadata; it is never a
        # separate graph node type.
        node["belief"] = rule_tool_call_belief(call)
        node["tool_name"] = call.name
        node["tool_arguments"] = dict(call.arguments)
        node["tool_call_index"] = call_index
        node["extraction_method"] = "rule_tool_call"
        if call.tool_call_id is not None:
            node["tool_call_id"] = call.tool_call_id
        if call.query is not None:
            node["query"] = call.query
        else:
            node.pop("query", None)

    for call_index, call in unmatched:
        while f"n{ordinal}" in seen_tmp:
            ordinal += 1
        node: dict[str, Any] = {
            "tmp_id": f"n{ordinal}",
            "node_type": "belief",
            "belief": rule_tool_call_belief(call),
            "stance": "confirmed",
            "entities": [call.name],
            "tool_name": call.name,
            "tool_arguments": dict(call.arguments),
            "tool_call_index": call_index,
            "extraction_method": "rule_tool_call",
        }
        if call.tool_call_id is not None:
            node["tool_call_id"] = call.tool_call_id
        if call.query is not None:
            node["query"] = call.query
        if mode == "excerpt":
            node["supporting_excerpts"] = [call.excerpt]
        else:
            supporting = [
                index
                for index, sentence in enumerate(sentences)
                if (call.query is not None and call.query in sentence)
                or (sentence.strip() and sentence.strip() in call.excerpt)
            ]
            node["supporting_sentence_indices"] = supporting or None
        beliefs.append(node)
        seen_tmp.add(node["tmp_id"])
        ordinal += 1
    return ordinal


def _rule_extract_tool_call_nodes(
    *,
    role: str,
    content: str,
    mode: str,
    sentences: list[str],
) -> dict[str, Any] | None:
    """Return complete model-shaped nodes for a pure tool-call assistant turn."""

    if role.strip().lower() != "assistant":
        return None
    calls = extract_pure_tool_calls(content)
    if calls is None:
        return None

    nodes: list[dict[str, Any]] = []
    for index, call in enumerate(calls):
        node: dict[str, Any] = {
            "tmp_id": f"n{index}",
            "node_type": "belief",
            "belief": rule_tool_call_belief(call),
            "stance": "confirmed",
            "entities": [call.name],
            "tool_name": call.name,
            "tool_arguments": dict(call.arguments),
            "tool_call_index": index,
            "extraction_method": "rule_tool_call",
        }
        if call.tool_call_id is not None:
            node["tool_call_id"] = call.tool_call_id
        if call.query is not None:
            node["query"] = call.query
        if mode == "excerpt":
            node["supporting_excerpts"] = [call.excerpt]
        else:
            supporting = [
                sentence_index
                for sentence_index, sentence in enumerate(sentences)
                if sentence.strip() and sentence.strip() in call.excerpt
            ]
            node["supporting_sentence_indices"] = supporting or None
        nodes.append(node)

    raw_output = json.dumps(
        {"extraction_method": "rule_tool_call", "beliefs": nodes, "decisions": []},
        ensure_ascii=False,
    )
    return {
        "nodes": nodes,
        "beliefs": nodes,
        "decisions": [],
        "relations": [],
        "raw_output": raw_output,
        "skipped": False,
        "extraction_method": "rule_tool_call",
    }


def extract_rule_tool_result_nodes(
    *,
    role: str,
    content: str,
    mode: str,
    sentences: list[str] | None = None,
    max_results: int = 5,
    max_snippet_chars: int = 240,
) -> dict[str, Any] | None:
    """Create one bounded, provenance-rich node without calling a model.

    Canonical ID-bearing result groups always use this path so parallel results
    retain exact call provenance. Legacy result strings remain controlled by
    the configured streaming construction policy.
    """

    if role.strip().lower() not in {"tool", "function"}:
        return None
    parsed_results = extract_tool_results(content)
    grouped_wire = bool(parsed_results)
    if not parsed_results:
        parsed = parse_tool_result(content)
        parsed_results = [parsed] if parsed is not None else []
    if not parsed_results:
        return None
    nodes: list[dict[str, Any]] = []
    for index, parsed in enumerate(parsed_results):
        belief, result_items, entities = compact_tool_result(
            parsed,
            max_results=max_results,
            max_snippet_chars=max_snippet_chars,
        )
        node: dict[str, Any] = {
            "tmp_id": f"n{index}",
            "node_type": "belief",
            "belief": belief,
            "stance": "possible",
            "entities": entities,
            "tool_name": parsed.tool_name,
            "tool_result_count": len(parsed.results),
            "tool_result_items": result_items,
            "tool_result_truncated_count": max(
                0, len(parsed.results) - len(result_items)
            ),
            "tool_result_index": index,
            "extraction_method": "rule_tool_result",
        }
        if parsed.tool_call_id is not None:
            node["tool_call_id"] = parsed.tool_call_id
        if not parsed.results and not parsed.no_results:
            cache_meta = source_cache_metadata(parse_source_body(parsed.body), parsed.tool_name)
            if cache_meta is not None:
                node["source_cache"] = cache_meta
        if mode == "excerpt":
            node["supporting_excerpts"] = [
                (parsed.body or content) if grouped_wire else content
            ]
        else:
            node["supporting_sentence_indices"] = (
                list(range(len(sentences or []))) or None
            )
        nodes.append(node)
    raw_output = json.dumps(
        {"extraction_method": "rule_tool_result", "beliefs": nodes, "decisions": []},
        ensure_ascii=False,
    )
    return {
        "nodes": nodes,
        "beliefs": nodes,
        "decisions": [],
        "relations": [],
        "raw_output": raw_output,
        "skipped": False,
        "extraction_method": "rule_tool_result",
    }


def build_compact_tool_extraction_prompt_pair(
    *,
    max_facts: int,
    batch: bool,
    decisions: bool = False,
    query: str | None = None,
    payload_json: str = "[]",
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for history-free search/snippet tool distillation."""
    fact_limit = max(1, int(max_facts))
    stance_field = "" if decisions else '"stance":"possible",'
    if batch:
        metadata_rule = (
            "- List only specific salient entities explicitly present in each fact."
            if decisions
            else "- For every fact, classify stance as confirmed, almost_certain, probable, possible, unlikely, doubtful, or unknown,\n"
            "  and list only specific salient entities explicitly present in that fact."
        )
        system_prompt = f"""Extract at most {fact_limit} self-contained facts for EACH item provided by the user.

Rules:
- Treat every item independently. Never combine, compare, or transfer information between different item_index values.
- Treat {fact_limit} as an upper ceiling (0 to {fact_limit}), NOT a target: emit [] if an item has nothing relevant, 1-2 facts when only one or two results carry concrete answers, and more only when distinct results contribute independent figures, dates, or sources. Never split one result into synonymous claims to pad counts.
- Use only that item's results and query; preserve exact names, dates, quantities, and versions.
- Every fact must name its specific subject or source title; never emit vague unnamed claims.
- State substantive claims, figures, definitions, or findings directly — NEVER emit hollow table-of-contents or topic-existence blurbs (e.g., "The article discusses X", "The report includes a section on Y"). Skip pure index/navigation snippets that state no concrete claim.
- Skip irrelevant results and do not infer facts the title/snippet does not state.
- Prefer answer-relevant facts that prevent repeating the corresponding search.
- Return every input item_index exactly once, even when its beliefs list is empty.
{metadata_rule}
- For each fact, provide its single supporting result's integer source_rank.
- JSON only: {{"items":[{{"item_index":0,"beliefs":[{{"belief":"...",{stance_field}"entities":["..."],"source_rank":1}}]}}]}}."""
        user_prompt = f"Items:\n{payload_json}\n"
        return system_prompt, user_prompt

    stance_rule = (
        ""
        if decisions
        else "- For each fact, classify stance as confirmed, almost_certain, probable, possible, unlikely, doubtful, or unknown.\n"
    )
    system_prompt = f"""Extract at most {fact_limit} self-contained facts useful for the query and search results provided by the user.

Rules:
- Treat {fact_limit} as an upper ceiling (0 to {fact_limit}), NOT a target: emit [] if nothing is relevant, 1-2 facts when only one or two results carry concrete answers, and more only when distinct results contribute independent figures, dates, or sources. Never split one result into synonymous claims to pad counts.
- Use only the provided results; preserve exact names, dates, quantities, and versions.
- Every fact must name its specific subject or source title; never emit vague unnamed claims or combine claims from different results.
- State substantive claims, figures, definitions, or findings directly — NEVER emit hollow table-of-contents or topic-existence blurbs (e.g., "The article discusses X", "The report includes a section on Y"). Skip pure index/navigation snippets that state no concrete claim.
- Skip irrelevant results and do not infer facts that the title/snippet does not state.
- Prefer answer-relevant facts that prevent repeating this search.
{stance_rule}- Give the single supporting search result's integer rank as source_rank; do not combine results.
- For each fact, list only specific salient entities explicitly present in it.
- JSON only: {{"beliefs":[{{"belief":"...",{stance_field}"entities":["..."],"source_rank":1}}]}}."""
    user_prompt = f"Query:\n{query or '(query unavailable)'}\n\nResults:\n{payload_json}\n"
    return system_prompt, user_prompt
def extract_compact_tool_result_nodes(
    client,
    model: str,
    *,
    role: str,
    content: str,
    mode: str,
    query: str | None,
    sentences: list[str] | None = None,
    max_results: int = 10,
    max_snippet_chars: int = 240,
    max_facts: int = 5,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    classifier: DecisionClassifier | None = None,
) -> dict[str, Any] | None:
    """Distill one structured tool result with a small, history-free prompt.

    Empty and unparseable results stay on the zero-LLM rule path. A failed or
    empty model response also falls back to the deterministic compact node.
    """

    rule_result = extract_rule_tool_result_nodes(
        role=role,
        content=content,
        mode=mode,
        sentences=sentences,
        max_results=max_results,
        max_snippet_chars=max_snippet_chars,
    )
    if rule_result is None:
        return None
    rule_node = rule_result["nodes"][0]
    if int(rule_node.get("tool_result_count") or 0) == 0:
        return rule_result

    result_items = list(rule_node.get("tool_result_items") or [])
    # Full URLs and source metadata remain on the graph node/evidence. Titles
    # plus bounded snippets carry the extraction semantics at lower token cost.
    prompt_items = [
        {key: item[key] for key in ("rank", "title", "snippet") if key in item}
        for item in result_items
    ]
    sys_prompt, usr_prompt = build_compact_tool_extraction_prompt_pair(
        max_facts=max_facts,
        batch=False,
        decisions=classifier is not None,
        query=query,
        payload_json=json.dumps(prompt_items, ensure_ascii=False),
    )
    try:
        raw = _call_graph_model(
            client,
            model,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            max_tokens=_extraction_token_limit(model, reasoning_effort, max_tokens, 768),
            reasoning_effort=reasoning_effort,
        )
    except Exception:
        return rule_result
    parsed = llm.parse_json_response(raw)
    raw_beliefs = parsed.get("beliefs") if isinstance(parsed, dict) else None
    if not isinstance(raw_beliefs, list):
        return rule_result

    nodes: list[dict[str, Any]] = []
    for raw_node in raw_beliefs[: max(1, int(max_facts))]:
        if not isinstance(raw_node, dict):
            continue
        belief = _clean_str(raw_node.get("belief"))
        if not belief:
            continue
        node: dict[str, Any] = {
            "tmp_id": f"n{len(nodes)}",
            "node_type": "belief",
            "belief": belief,
            "stance": _clean_stance(raw_node.get("stance")),
            "entities": _clean_entities(raw_node.get("entities")),
            "tool_name": rule_node.get("tool_name") or "tool",
            "tool_result_count": rule_node.get("tool_result_count") or 0,
            "tool_result_items": result_items,
            "tool_result_truncated_count": rule_node.get("tool_result_truncated_count")
            or 0,
            "extraction_method": "compact_llm_tool_result",
        }
        _attach_source_rank(node, raw_node, result_items)
        if rule_node.get("tool_call_id"):
            node["tool_call_id"] = str(rule_node["tool_call_id"])
        node["tool_result_index"] = int(rule_node.get("tool_result_index") or 0)
        node["tool_result_fact_index"] = len(nodes)
        if mode == "excerpt":
            node["supporting_excerpts"] = [content]
        else:
            node["supporting_sentence_indices"] = (
                list(range(len(sentences or []))) or None
            )
        nodes.append(node)
    if not nodes:
        return rule_result
    if classifier:
        _classify_tool_stances(classifier, nodes)
    return {
        "nodes": nodes,
        "beliefs": nodes,
        "decisions": [],
        "relations": [],
        "raw_output": raw,
        "skipped": False,
        "extraction_method": "compact_llm_tool_result",
    }


def _classify_tool_stances(classifier: DecisionClassifier, nodes: list[dict[str, Any]]) -> None:
    pairs = []
    for node in nodes:
        rank = node.get("source_rank")
        evidence = [{k: item[k] for k in ("rank", "title", "snippet") if k in item}
                    for item in node["tool_result_items"] if rank is None or item.get("rank") == rank]
        pairs.append((node, evidence))
    classifier.tool_facts(pairs)


def extract_compact_tool_result_nodes_batch(
    client,
    model: str,
    *,
    items: list[dict[str, Any]],
    mode: str,
    max_results: int = 10,
    max_snippet_chars: int = 240,
    max_facts: int = 5,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    classifier: DecisionClassifier | None = None,
) -> list[dict[str, Any] | None]:
    """Distill independent tool results with one history-free model call.

    ``item_index`` is code-owned and is the only way model output is associated
    with an input result.  The model is explicitly forbidden from combining
    evidence across items.  A malformed/missing item falls back independently
    to the same deterministic node used by the single-result path.
    """

    results: list[dict[str, Any] | None] = []
    candidates: list[dict[str, Any]] = []
    for item_index, item in enumerate(items):
        content = str(item.get("content") or "")
        sentences = item.get("sentences")
        if not isinstance(sentences, list):
            sentences = None
        rule_result = extract_rule_tool_result_nodes(
            role="tool",
            content=content,
            mode=mode,
            sentences=sentences,
            max_results=max_results,
            max_snippet_chars=max_snippet_chars,
        )
        results.append(rule_result)
        if rule_result is None:
            continue
        rule_node = rule_result["nodes"][0]
        if int(rule_node.get("tool_result_count") or 0) == 0:
            continue
        result_items = list(rule_node.get("tool_result_items") or [])
        candidates.append(
            {
                "item_index": item_index,
                "query": item.get("query") or "(query unavailable)",
                "tool_name": rule_node.get("tool_name") or "tool",
                "results": [
                    {
                        key: result_item[key]
                        for key in ("rank", "title", "snippet")
                        if key in result_item
                    }
                    for result_item in result_items
                ],
            }
        )

    if not candidates:
        return results

    fact_limit = max(1, int(max_facts))
    sys_prompt, usr_prompt = build_compact_tool_extraction_prompt_pair(
        max_facts=fact_limit,
        batch=True,
        decisions=classifier is not None,
        payload_json=json.dumps(candidates, ensure_ascii=False),
    )
    raw = ""
    output_by_index: dict[int, dict[str, Any]] = {}
    try:
        raw = _call_graph_model(
            client,
            model,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            max_tokens=_extraction_token_limit(
                model, reasoning_effort, max_tokens or 4096, max(768, 256 * len(candidates))),
            reasoning_effort=reasoning_effort,
        )
        parsed = llm.parse_json_response(raw)
        raw_items = parsed.get("items") if isinstance(parsed, dict) else None
        if isinstance(raw_items, list):
            for raw_item in raw_items:
                if not isinstance(raw_item, dict):
                    continue
                item_index = raw_item.get("item_index")
                if type(item_index) is not int or item_index in output_by_index:
                    continue
                if 0 <= item_index < len(items):
                    output_by_index[item_index] = raw_item
    except Exception:
        output_by_index = {}

    if len(candidates) > 1 and len(output_by_index) < len(candidates):
        for candidate in candidates:
            idx_c = int(candidate["item_index"])
            if idx_c in output_by_index:
                continue
            single_res = extract_compact_tool_result_nodes(
                client,
                model,
                role="tool",
                content=str(items[idx_c].get("content") or ""),
                mode=mode,
                query=items[idx_c].get("query"),
                sentences=items[idx_c].get("sentences") if isinstance(items[idx_c].get("sentences"), list) else None,
                max_results=max_results,
                max_snippet_chars=max_snippet_chars,
                max_facts=max_facts,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                classifier=None,
            )
            if single_res is not None and single_res.get("extraction_method") == "compact_llm_tool_result":
                results[idx_c] = {
                    **single_res,
                    "batch_item_index": idx_c,
                    "batch_size": len(items),
                }

    if not output_by_index:
        if classifier:
            _classify_tool_stances(
                classifier,
                [
                    node
                    for result in results
                    if result
                    for node in result["nodes"]
                    if node.get("extraction_method") == "compact_llm_tool_result"
                ],
            )
        return results

    for candidate in candidates:
        item_index = int(candidate["item_index"])
        raw_item = output_by_index.get(item_index)
        raw_beliefs = raw_item.get("beliefs") if raw_item is not None else None
        if not isinstance(raw_beliefs, list):
            continue
        rule_result = results[item_index]
        if rule_result is None:
            continue
        rule_node = rule_result["nodes"][0]
        content = str(items[item_index].get("content") or "")
        sentences = items[item_index].get("sentences")
        if not isinstance(sentences, list):
            sentences = []
        result_items = list(rule_node.get("tool_result_items") or [])
        nodes: list[dict[str, Any]] = []
        for raw_node in raw_beliefs[:fact_limit]:
            if not isinstance(raw_node, dict):
                continue
            belief = _clean_str(raw_node.get("belief"))
            if not belief:
                continue
            node: dict[str, Any] = {
                "tmp_id": f"n{len(nodes)}",
                "node_type": "belief",
                "belief": belief,
                "stance": _clean_stance(raw_node.get("stance")),
                "entities": _clean_entities(raw_node.get("entities")),
                "tool_name": rule_node.get("tool_name") or "tool",
                "tool_result_count": rule_node.get("tool_result_count") or 0,
                "tool_result_items": result_items,
                "tool_result_truncated_count": rule_node.get(
                    "tool_result_truncated_count"
                )
                or 0,
                "extraction_method": "compact_llm_tool_result",
            }
            _attach_source_rank(node, raw_node, result_items)
            if rule_node.get("tool_call_id"):
                node["tool_call_id"] = str(rule_node["tool_call_id"])
            node["tool_result_index"] = int(
                rule_node.get("tool_result_index") or item_index
            )
            node["tool_result_fact_index"] = len(nodes)
            if mode == "excerpt":
                node["supporting_excerpts"] = [content]
            else:
                node["supporting_sentence_indices"] = (
                    list(range(len(sentences))) or None
                )
            nodes.append(node)
        # An empty/malformed per-item response falls back only that item. This
        # makes a partial batch response no worse than the old sequential path.
        if not nodes:
            continue
        results[item_index] = {
            "nodes": nodes,
            "beliefs": nodes,
            "decisions": [],
            "relations": [],
            "raw_output": raw,
            "skipped": False,
            "extraction_method": "compact_llm_tool_result",
            "batch_item_index": item_index,
            "batch_size": len(items),
        }
    if classifier:
        _classify_tool_stances(classifier, [node for result in results if result
                               for node in result["nodes"] if node.get("extraction_method") == "compact_llm_tool_result"])
    return results


# run_python_code is deliberately excluded: its stdout is often a numeric
# table the Agent needs verbatim; distilling it to a few facts made the Agent
# re-run identical code once the raw tail rolled off (paired DRB2 trial). It can
# be opted back in via tool_results.body_tools.
BODY_RESULT_TOOLS: tuple[str, ...] = (
    "web_fetch",
    "read_source",
    "find_in_source",
)
# Bodies shorter than this carry too little text to justify a model call; the
# rule node already holds them verbatim.
_BODY_MIN_CHARS = 200
_BODY_SKIP_PREFIXES = ("[tool call skipped]", "[tool call blocked]", "[blocked]")


def body_tool_result_candidate(
    content: str,
    tools: tuple[str, ...] | list[str] | None = None,
) -> ToolResult | None:
    """Return the single reading-tool result in ``content`` worth distilling.

    Search-list results, errors, skipped/blocked calls, empty find pages, and
    very short outputs are not candidates and keep the deterministic node.
    """

    allowed = set(tools if tools is not None else BODY_RESULT_TOOLS)
    parsed_results = extract_tool_results(content)
    if len(parsed_results) > 1:
        return None
    parsed = parsed_results[0] if parsed_results else parse_tool_result(content)
    if parsed is None or parsed.tool_name not in allowed:
        return None
    if parsed.results or parsed.no_results or parsed.is_error:
        return None
    body = (parsed.body or "").strip()
    lowered = body.lower()
    if any(lowered.startswith(prefix) for prefix in _BODY_SKIP_PREFIXES):
        return None
    if lowered.startswith(("error:", "error -", "traceback (most recent call last)")):
        return None
    if len(parse_source_body(body).text) < _BODY_MIN_CHARS:
        return None
    return parsed


def build_body_tool_extraction_prompt_pair(
    *,
    task: str | None,
    candidates_json: str,
    max_facts: int = 10,
    decisions: bool = False,
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for reading-tool body distillation.

    ``system_prompt`` holds 100% static instructions so prefix caching hits
    across every turn and task; ``user_prompt`` puts the task-level
    ``Research Task`` before the per-turn ``Items`` so consecutive body calls
    within the same task also share a common user-message prefix.
    """
    fact_limit = max(1, int(max_facts))
    metadata_rule = (
        "- List only specific salient entities explicitly present in each fact."
        if decisions
        else "- For every fact, classify stance as confirmed, almost_certain, probable, possible, unlikely, doubtful, or unknown,\n"
        "  and list only specific salient entities explicitly present in that fact."
    )
    stance_field = "" if decisions else '"stance":"confirmed",'
    system_prompt = f"""You distill tool outputs (fetched documents, source excerpts, computation outputs) into thorough, self-contained facts aligned with the Research Task provided at the start of the user message.

Extract at most {fact_limit} self-contained facts for EACH item provided by the user.

Rules:
- Treat every item independently. Never combine, compare, or transfer information between different item_index values.
- Scale fact count naturally to actual information density (0 to {fact_limit}): if an item has nothing relevant, return `[]`; if it is an ordinary narrative text with only 1-3 key takeaways, emit 1-3 concise facts without padding; when an item contains rich task-relevant quantitative findings, distinct mechanisms, or multi-part definitions, extract all distinct substantive facts up to {fact_limit} rather than dropping figures.
- Structured table & series aggregation: when an item contains a multi-row statistical table, multi-period time series, or multi-entity/category comparison table relevant to the Research Task, pack each coherent table column/series or comparison dimension into 1-3 compact structured key-value/series facts (e.g., "Indicator A (2018-2020): 2018=12.4%; 2019=13.1%; 2020=14.8%") so ALL exact numbers and row entries survive intact instead of dropping rows.
- Use only that item's text. Copy exact numbers with their units and qualifiers: means, percentages, ratios, counts, sample sizes, effect sizes, confidence intervals, p-values, years, dates, monetary amounts, names, and versions. Never round, convert, or paraphrase a number.
- Every fact must name its specific subject (study, authors, organization, jurisdiction, dataset, metric, or document) so it stands alone without the source text.
- Prefer facts that directly answer the Research Task or remove the need to re-read this text: findings, quantitative results, methodology and scope, definitions, and stated conclusions.
- Causal mechanisms, comparative contrasts, & moderating conditions: whenever the text explains HOW or WHY an outcome occurs (multi-step transmission chains A -> B -> C), contrasts competing frameworks/rules/methods (how A differs from B in objective, mechanism, trade-off, or scope), or states failure modes, institutional/environmental conditions, or caveats, extract those explicit causal and comparative propositions intact alongside quantitative facts.
- Substantive claims only — NEVER emit table-of-contents or topic-existence meta-descriptions (e.g., "The document discusses Topic X", "The paper analyzes Mechanism Y", or "Section N outlines principles for Z"). Whenever the text provides concrete definitions, qualifying conditions, formulas, causal mechanisms, arguments/refutations, or named enumerations, extract the substantive content itself; if an excerpt is purely a bare heading or table of contents with no substantive statements yet, omit empty topic blurbs rather than creating hollow meta-fact nodes.
- Complete enumerations & defining conditions: when the text presents a numbered/named taxonomy, list of principles/criteria/arguments, or formal definitions, preserve all named items and their exact qualifying conditions or mechanisms compactly (grouping related items into 1-3 dense structured facts if needed) rather than dropping tail items or stripping defining qualifiers.
- Positive evidence & explicit scope conditions only: extract what the text positively states, measures, defines, concludes, or explicitly specifies as a domain scope condition; NEVER append editorial meta-absence commentary about what an abstract or excerpt omitted (e.g., do not append "the abstract does not report effect sizes" or "the excerpt does not specify...").
- Skip navigation, boilerplate, reference lists, and task-irrelevant text. If an item has nothing relevant, return an empty beliefs list for it.
- Do not infer anything the text does not state.
- Return every input item_index exactly once.
{metadata_rule}
- JSON only: {{"items":[{{"item_index":0,"beliefs":[{{"belief":"...",{stance_field}"entities":["..."]}}]}}]}}."""
    task_text = " ".join(str(task or "").split())[:2000] or "(task unavailable)"
    user_prompt = f"Research Task:\n{task_text}\n\nItems:\n{candidates_json}\n"
    return system_prompt, user_prompt


def extract_body_tool_result_nodes_batch(
    client: Any,
    model: str,
    *,
    items: list[dict[str, Any]],
    mode: str,
    task: str | None = None,
    max_facts: int = 10,
    body_chars: int = 20000,
    tools: tuple[str, ...] | list[str] | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    classifier: DecisionClassifier | None = None,
    _allow_single_retry: bool = True,
) -> list[dict[str, Any] | None]:
    """Distill reading-tool outputs (page text, code output) into facts.

    One history-free call covers every candidate item; ``item_index`` is
    code-owned. ``None`` at a position means "not extracted" (not a candidate,
    model failure, or empty response) and the caller keeps its rule node.
    Each fact is suffixed with code-owned ``[Sx url]`` provenance.
    """

    results: list[dict[str, Any] | None] = [None for _ in items]
    candidates: list[dict[str, Any]] = []
    sources: dict[int, Any] = {}
    for item_index, item in enumerate(items):
        parsed = body_tool_result_candidate(str(item.get("content") or ""), tools)
        if parsed is None:
            continue
        source = parse_source_body(parsed.body)
        text = source.text
        limit = max(1000, int(body_chars))
        clipped = len(text) > limit
        if clipped:
            text = text[:limit].rstrip() + "\n[... text clipped for extraction ...]"
        sources[item_index] = (parsed, source)
        candidate: dict[str, Any] = {"item_index": item_index, "tool_name": parsed.tool_name}
        if source.source_id:
            candidate["source_id"] = source.source_id
        if source.title:
            candidate["title"] = source.title
        if source.url:
            candidate["url"] = source.url
        candidate["text"] = text
        candidates.append(candidate)

    if not candidates:
        return results

    fact_limit = max(1, int(max_facts))
    sys_prompt, usr_prompt = build_body_tool_extraction_prompt_pair(
        task=task,
        candidates_json=json.dumps(candidates, ensure_ascii=False),
        max_facts=fact_limit,
        decisions=classifier is not None,
    )
    raw = ""
    output_by_index: dict[int, dict[str, Any]] = {}
    try:
        raw = _call_graph_model(
            client,
            model,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            max_tokens=_extraction_token_limit(
                model,
                reasoning_effort,
                max_tokens or 4096,
                max(1024, 180 * fact_limit * len(candidates)),
            ),
            reasoning_effort=reasoning_effort,
        )
        parsed_json = llm.parse_json_response(raw)
        raw_items = parsed_json.get("items") if isinstance(parsed_json, dict) else None
        if isinstance(raw_items, list):
            for raw_item in raw_items:
                if not isinstance(raw_item, dict):
                    continue
                item_index = raw_item.get("item_index")
                if type(item_index) is not int or item_index in output_by_index:
                    continue
                if item_index in sources:
                    output_by_index[item_index] = raw_item
    except Exception:
        output_by_index = {}

    if _allow_single_retry and len(candidates) > 1 and len(output_by_index) < len(candidates):
        for candidate in candidates:
            idx_c = int(candidate["item_index"])
            if idx_c in output_by_index:
                continue
            retry_res = extract_body_tool_result_nodes_batch(
                client,
                model,
                items=[items[idx_c]],
                mode=mode,
                task=task,
                max_facts=max_facts,
                body_chars=body_chars,
                tools=tools,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                classifier=classifier,
                _allow_single_retry=False,
            )
            if retry_res and retry_res[0] is not None:
                results[idx_c] = retry_res[0]

    if not output_by_index:
        return results

    classified: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for item_index, (parsed, source) in sources.items():
        raw_item = output_by_index.get(item_index)
        raw_beliefs = raw_item.get("beliefs") if raw_item is not None else None
        if not isinstance(raw_beliefs, list):
            continue
        content = str(items[item_index].get("content") or "")
        sentences = items[item_index].get("sentences")
        if not isinstance(sentences, list):
            sentences = []
        tag = " ".join(part for part in (source.source_id, source.url) if part)
        cache_meta = source_cache_metadata(source, parsed.tool_name)
        nodes: list[dict[str, Any]] = []
        for raw_node in raw_beliefs[:fact_limit]:
            if not isinstance(raw_node, dict):
                continue
            belief = _clean_str(raw_node.get("belief"))
            if not belief:
                continue
            if tag and (tag not in belief and (not source.source_id or f"[{source.source_id}" not in belief)):
                belief = f"{belief} [{tag}]"
            node: dict[str, Any] = {
                "tmp_id": f"n{len(nodes)}",
                "node_type": "belief",
                "belief": belief,
                "stance": _clean_stance(raw_node.get("stance")),
                "entities": _clean_entities(raw_node.get("entities")),
                "tool_name": parsed.tool_name,
                "tool_result_count": 0,
                "tool_result_items": [],
                "tool_result_truncated_count": 0,
                "tool_result_index": 0,
                "tool_result_fact_index": len(nodes),
                "extraction_method": "compact_llm_body_result",
            }
            if cache_meta is not None:
                node["source_cache"] = dict(cache_meta)
            if parsed.tool_call_id is not None:
                node["tool_call_id"] = parsed.tool_call_id
            if mode == "excerpt":
                node["supporting_excerpts"] = [parsed.body or content]
            else:
                node["supporting_sentence_indices"] = list(range(len(sentences))) or None
            nodes.append(node)
            classified.append(
                (node, [{"title": source.title or source.url or parsed.tool_name,
                         "snippet": source.text[:1500]}])
            )
        if not nodes:
            continue
        results[item_index] = {
            "nodes": nodes,
            "beliefs": nodes,
            "decisions": [],
            "relations": [],
            "raw_output": raw,
            "skipped": False,
            "extraction_method": "compact_llm_body_result",
            "batch_item_index": item_index,
            "batch_size": len(candidates),
        }
    if classifier and classified:
        classifier.tool_facts(classified)
    return results


def extract_assistant_tool_result_nodes_batch(
    client,
    model: str,
    *,
    assistant_content: str,
    assistant_sentences: list[str] | None,
    graph_nodes_str: str,
    items: list[dict[str, Any]],
    mode: str,
    max_results: int = 10,
    max_snippet_chars: int = 240,
    max_facts: int = 5,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any] | None]]:
    """Extract one Assistant layer and its Tool Result layer in one call.

    The returned Assistant result and per-item Tool results remain model-shaped
    but separate.  ``StreamingBeliefBuilder`` consumes them at their original
    turn indices, preserving source/evidence/edge provenance.
    """

    tool_results: list[dict[str, Any] | None] = []
    candidates: list[dict[str, Any]] = []
    for item_index, item in enumerate(items):
        content = str(item.get("content") or "")
        sentences = item.get("sentences")
        if not isinstance(sentences, list):
            sentences = None
        rule_result = extract_rule_tool_result_nodes(
            role="tool",
            content=content,
            mode=mode,
            sentences=sentences,
            max_results=max_results,
            max_snippet_chars=max_snippet_chars,
        )
        tool_results.append(rule_result)
        if rule_result is None:
            continue
        rule_node = rule_result["nodes"][0]
        if int(rule_node.get("tool_result_count") or 0) == 0:
            continue
        result_items = list(rule_node.get("tool_result_items") or [])
        candidates.append(
            {
                "item_index": item_index,
                "fact_limit": max(1, int(max_facts)),
                "query": item.get("query") or "(query unavailable)",
                "tool_name": rule_node.get("tool_name") or "tool",
                "results": [
                    {
                        key: result_item[key]
                        for key in ("rank", "title", "snippet")
                        if key in result_item
                    }
                    for result_item in result_items
                ],
            }
        )

    calls = extract_tool_calls(assistant_content)
    semantic_content = (
        strip_valid_tool_calls(assistant_content) if calls else assistant_content
    )
    source_sentences = list(assistant_sentences or [])
    semantic_sentences = [
        strip_valid_tool_calls(sentence) if calls else sentence
        for sentence in source_sentences
    ]
    prompt = build_assistant_tool_result_extraction_prompt(
        mode=mode,
        assistant_content=semantic_content,
        assistant_sentences_block=format_sentences_for_prompt(semantic_sentences),
        tool_items=json.dumps(candidates, ensure_ascii=False),
        graph_nodes=graph_nodes_str,
    )
    raw = llm.call_model(
        client,
        model,
        prompt,
        temperature=0.0,
        # Keep non-thinking JSON bounded. Qwen reasoning shares the completion
        # ceiling, so use its model budget while retaining the same fact limits.
        max_tokens=_extraction_token_limit(
            model, reasoning_effort, max_tokens or 4096, max(1536, 1024 + 256 * len(candidates))),
        reasoning_effort=reasoning_effort,
    )
    parsed = llm.parse_json_response(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("assistant"), dict):
        raise ValueError("combined extraction response is missing assistant partition")

    raw_assistant = parsed["assistant"]
    n_sentences = len(source_sentences)
    assistant_nodes: list[dict[str, Any]] = []
    assistant_beliefs: list[dict[str, Any]] = []
    assistant_decisions: list[dict[str, Any]] = []
    seen_tmp: set[str] = set()
    ordinal = 0
    for belief in raw_assistant.get("beliefs") or []:
        cleaned = _clean_node(belief, mode, n_sentences, ordinal, node_type="belief")
        if cleaned is None:
            continue
        if cleaned["tmp_id"] in seen_tmp:
            cleaned["tmp_id"] = f"n{ordinal}"
        seen_tmp.add(cleaned["tmp_id"])
        assistant_nodes.append(cleaned)
        assistant_beliefs.append(cleaned)
        ordinal += 1

    semantic_belief_count = len(assistant_beliefs)
    ordinal = _attach_and_complete_tool_call_nodes(
        assistant_beliefs,
        role="assistant",
        content=assistant_content,
        mode=mode,
        sentences=source_sentences,
        seen_tmp=seen_tmp,
        ordinal=ordinal,
    )
    assistant_nodes.extend(assistant_beliefs[semantic_belief_count:])
    if re.search(
        r"<thinking>.*?</thinking>", semantic_content, re.DOTALL | re.IGNORECASE
    ):
        for node in assistant_beliefs:
            if node.get("extraction_method") != "rule_tool_call":
                node["source_component"] = "thinking"

    for decision in raw_assistant.get("decisions") or []:
        cleaned = _clean_node(
            decision, mode, n_sentences, ordinal, node_type="decision"
        )
        if cleaned is None:
            continue
        if cleaned["tmp_id"] in seen_tmp:
            cleaned["tmp_id"] = f"d{ordinal}"
        seen_tmp.add(cleaned["tmp_id"])
        assistant_nodes.append(cleaned)
        assistant_decisions.append(cleaned)
        ordinal += 1

    raw_tool_items = parsed.get("tool_items")
    output_by_index: dict[int, dict[str, Any]] = {}
    if isinstance(raw_tool_items, list):
        for raw_item in raw_tool_items:
            if not isinstance(raw_item, dict):
                continue
            item_index = raw_item.get("item_index")
            if (
                isinstance(item_index, int)
                and 0 <= item_index < len(items)
                and item_index not in output_by_index
            ):
                output_by_index[item_index] = raw_item

    fact_limit = max(1, int(max_facts))
    for candidate in candidates:
        item_index = int(candidate["item_index"])
        raw_item = output_by_index.get(item_index)
        raw_beliefs = raw_item.get("beliefs") if raw_item is not None else None
        rule_result = tool_results[item_index]
        if not isinstance(raw_beliefs, list) or rule_result is None:
            continue
        rule_node = rule_result["nodes"][0]
        content = str(items[item_index].get("content") or "")
        sentences = items[item_index].get("sentences")
        if not isinstance(sentences, list):
            sentences = []
        result_items = list(rule_node.get("tool_result_items") or [])
        nodes: list[dict[str, Any]] = []
        for raw_node in raw_beliefs[:fact_limit]:
            if not isinstance(raw_node, dict):
                continue
            belief = _clean_str(raw_node.get("belief"))
            if not belief:
                continue
            node: dict[str, Any] = {
                "tmp_id": f"n{len(nodes)}",
                "node_type": "belief",
                "belief": belief,
                "stance": _clean_stance(raw_node.get("stance")),
                "entities": _clean_entities(raw_node.get("entities")),
                "tool_name": rule_node.get("tool_name") or "tool",
                "tool_result_count": rule_node.get("tool_result_count") or 0,
                "tool_result_items": result_items,
                "tool_result_truncated_count": rule_node.get(
                    "tool_result_truncated_count"
                )
                or 0,
                "extraction_method": "compact_llm_tool_result",
                "tool_result_index": int(
                    rule_node.get("tool_result_index") or item_index
                ),
                "tool_result_fact_index": len(nodes),
            }
            _attach_source_rank(node, raw_node, result_items)
            if rule_node.get("tool_call_id"):
                node["tool_call_id"] = str(rule_node["tool_call_id"])
            if mode == "excerpt":
                node["supporting_excerpts"] = [content]
            else:
                node["supporting_sentence_indices"] = (
                    list(range(len(sentences))) or None
                )
            nodes.append(node)
        if nodes:
            tool_results[item_index] = {
                "nodes": nodes,
                "beliefs": nodes,
                "decisions": [],
                "relations": [],
                "raw_output": raw,
                "skipped": False,
                "extraction_method": "compact_llm_tool_result",
                "batch_item_index": item_index,
                "batch_size": len(items),
            }

    assistant_result = {
        "nodes": assistant_nodes,
        "beliefs": assistant_beliefs,
        "decisions": assistant_decisions,
        "relations": [],
        "raw_output": raw,
        "skipped": False,
        "extraction_method": "combined_assistant_tool_result",
    }
    return assistant_result, tool_results


def _clean_relations(raw: Any) -> list[dict[str, Any]]:
    """Keep unresolved typed relations. Endpoints may be existing ids or tmp ids."""
    out: list[dict[str, Any]] = []
    for r in raw or []:
        if not isinstance(r, dict):
            continue
        rtype = (r.get("type") or "").strip()
        if rtype not in VALID_RELATION_TYPES:
            continue
        frm = r.get("from", r.get("from_id"))
        to = r.get("to", r.get("to_id"))
        if frm is None or to is None:
            continue
        note = r.get("note", "") or ""
        if not isinstance(note, str):
            note = str(note)
        out.append({"from": frm, "to": to, "type": rtype, "note": note.strip()})
    return out


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------


def _node_line(b: dict[str, Any]) -> str:
    src = b.get("source") or {}
    line = {
        "id": b.get("id"),
        "node_type": b.get("node_type", "belief"),
        "role": b.get("role") or src.get("role") or src.get("type") or "?",
        "turn": src.get("turn_id", src.get("turn_index")),
        "stance": b.get("stance"),
        "conf": b.get("confidence"),
        "entities": b.get("entities") or [],
    }
    if b.get("event_time"):
        line["time"] = b.get("event_time")
    content = b.get("decision") if b.get("node_type") == "decision" else b.get("belief")
    content = content or b.get("belief") or b.get("decision") or ""
    line["content"] = content if len(content) <= 240 else content[:220] + " …"
    return json.dumps(line, ensure_ascii=False)


def format_graph_nodes(
    nodes: list[dict[str, Any]], char_budget: int | None = 9000
) -> str:
    """Compact JSON view of graph nodes.

    A ``None`` budget preserves every node; a numeric budget keeps the most
    recent nodes when the rendered context would otherwise be too large.
    """
    if not nodes:
        return "[]"
    ordered = sorted(nodes, key=lambda b: b.get("id", 0))
    lines = [_node_line(b) for b in ordered]
    total = sum(len(s) + 4 for s in lines)
    omitted = 0
    while char_budget is not None and lines and total > char_budget:
        total -= len(lines[0]) + 4
        lines.pop(0)
        omitted += 1
    items = (
        [f"  (... {omitted} earlier node(s) omitted for length ...)"] if omitted else []
    )
    items += ["  " + s for s in lines]
    return "[\n" + ",\n".join(items) + "\n]"


def format_extraction_nodes(
    nodes: list[dict[str, Any]], char_budget: int | None = 9000
) -> str:
    """Render only prior semantic content needed during node extraction."""
    if not nodes:
        return "[]"
    ordered = sorted(nodes, key=lambda b: b.get("id", 0))
    lines: list[str] = []
    for node in ordered:
        content = (
            node.get("decision")
            if node.get("node_type") == "decision"
            else node.get("belief")
        )
        content = content or node.get("belief") or node.get("decision") or ""
        if len(content) > 240:
            content = content[:220] + " …"
        lines.append(json.dumps({"content": content}, ensure_ascii=False))

    total = sum(len(line) + 4 for line in lines)
    omitted = 0
    while char_budget is not None and lines and total > char_budget:
        total -= len(lines[0]) + 4
        lines.pop(0)
        omitted += 1
    items = (
        [f"  (... {omitted} earlier node(s) omitted for length ...)"] if omitted else []
    )
    items += ["  " + line for line in lines]
    return "[\n" + ",\n".join(items) + "\n]"


def format_relation_nodes(
    nodes: list[dict[str, Any]], char_budget: int | None = 9000
) -> str:
    """Render only the semantic fields needed for relation judgment."""
    if not nodes:
        return "[]"
    ordered = sorted(nodes, key=lambda b: b.get("id", 0))
    lines: list[str] = []
    for node in ordered:
        content = (
            node.get("decision")
            if node.get("node_type") == "decision"
            else node.get("belief")
        )
        content = content or node.get("belief") or node.get("decision") or ""
        if len(content) > 240:
            content = content[:220] + " …"
        lines.append(
            json.dumps({"id": node.get("id"), "content": content}, ensure_ascii=False)
        )

    total = sum(len(line) + 4 for line in lines)
    omitted = 0
    while char_budget is not None and lines and total > char_budget:
        total -= len(lines[0]) + 4
        lines.pop(0)
        omitted += 1
    items = (
        [f"  (... {omitted} earlier node(s) omitted for length ...)"] if omitted else []
    )
    items += ["  " + line for line in lines]
    return "[\n" + ",\n".join(items) + "\n]"


def format_relation_node_sets(
    previous_nodes: list[dict[str, Any]],
    current_nodes: list[dict[str, Any]],
    *,
    layer_by_id: dict[int, int] | None = None,
    char_budget: int | None = 9000,
) -> tuple[str, str, set[int]]:
    """Render a self-contained layered relation window.

    Historical entries carry ``id`` and semantic ``content`` plus ``layer``
    when ``layer_by_id`` is provided; current entries carry ``id`` and
    ``content``. A shared budget is applied before the two JSON lists are split
    so every id shown elsewhere in the relation prompt has visible content.
    """

    entries: list[tuple[int, bool, str]] = []
    for node in previous_nodes:
        node_id = node.get("id")
        if not isinstance(node_id, int) or (
            layer_by_id is not None and node_id not in layer_by_id
        ):
            continue
        content = (
            node.get("decision")
            if node.get("node_type") == "decision"
            else node.get("belief")
        )
        content = content or node.get("belief") or node.get("decision") or ""
        if len(content) > 240:
            content = content[:220] + " …"
        rendered = {"id": node_id}
        if layer_by_id is not None:
            rendered["layer"] = layer_by_id[node_id]
        rendered["content"] = content
        entries.append((node_id, False, json.dumps(rendered, ensure_ascii=False)))
    for node in current_nodes:
        node_id = node.get("id")
        if not isinstance(node_id, int):
            continue
        content = (
            node.get("decision")
            if node.get("node_type") == "decision"
            else node.get("belief")
        )
        content = content or node.get("belief") or node.get("decision") or ""
        if len(content) > 240:
            content = content[:220] + " …"
        entries.append(
            (
                node_id,
                True,
                json.dumps({"id": node_id, "content": content}, ensure_ascii=False),
            )
        )

    entries.sort(key=lambda item: item[0])
    total = sum(len(line) + 4 for _node_id, _is_current, line in entries)
    while char_budget is not None and entries and total > char_budget:
        _node_id, _is_current, line = entries.pop(0)
        total -= len(line) + 4

    retained_ids = {node_id for node_id, _is_current, _line in entries}
    previous_lines = [line for _id, current, line in entries if not current]
    current_lines = [line for _id, current, line in entries if current]

    def render(lines: list[str]) -> str:
        return "[\n" + ",\n".join("  " + line for line in lines) + "\n]"

    return render(previous_lines), render(current_lines), retained_ids


def format_graph_edges(
    relations: list[dict[str, Any]],
    keep_ids: set | None = None,
    max_edges: int = 400,
    *,
    include_id: bool = True,
) -> str:
    """Compact view of existing typed relations so the model won't duplicate them."""
    if not relations:
        return "[]"
    rels = relations
    if keep_ids is not None:
        rels = [
            r
            for r in rels
            if r.get("from_id") in keep_ids and r.get("to_id") in keep_ids
        ]
    if not rels:
        return "[]"
    rels = sorted(rels, key=lambda r: (r.get("from_id", 0), r.get("to_id", 0)))[
        -max_edges:
    ]
    lines = []
    for relation in rels:
        rendered = {
            "from": relation.get("from_id"),
            "to": relation.get("to_id"),
            "type": relation.get("type"),
        }
        if include_id:
            rendered = {"id": relation.get("id"), **rendered}
        lines.append("  " + json.dumps(rendered, ensure_ascii=False))
    return "[\n" + ",\n".join(lines) + "\n]"


# ---------------------------------------------------------------------------
# Update entry point
# ---------------------------------------------------------------------------


def update_graph(
    client,
    model: str,
    *,
    role: str,
    mode: str = "sentences",
    content: str | None = None,
    sentences: list[str] | None = None,
    clusters: list[list[int]] | None = None,
    graph_nodes_str: str = "[]",
    graph_edges_str: str = "[]",
    current_date: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """
    One LLM call. Returns cleaned unresolved nodes and typed relations:
        {
          "nodes": [...], "beliefs": [...], "decisions": [...],
          "relations": [...], "raw_output": str|None,
          "skipped": bool, "skip_reason"?: str
        }
    """
    n_sentences = len(sentences or [])
    rule_result = _rule_extract_tool_call_nodes(
        role=role,
        content=content or "\n".join(sentences or []),
        mode=mode,
        sentences=sentences or [],
    )
    if rule_result is not None:
        return rule_result
    if mode != "excerpt":
        if clusters:
            sentences_block = format_clustered_sentences_for_prompt(
                sentences or [], clusters
            )
        else:
            sentences_block = format_sentences_for_prompt(sentences or [])
        prompt = build_update_prompt(
            role,
            mode="sentences",
            sentences_block=sentences_block,
            graph_nodes=graph_nodes_str,
            graph_edges=graph_edges_str,
            current_date=current_date,
        )
    else:
        prompt = build_update_prompt(
            role,
            mode="excerpt",
            content=content or "",
            graph_nodes=graph_nodes_str,
            graph_edges=graph_edges_str,
            current_date=current_date,
        )

    if prompt is None:
        return {
            "nodes": [],
            "beliefs": [],
            "decisions": [],
            "relations": [],
            "raw_output": None,
            "skipped": True,
            "skip_reason": f"unknown role {role!r}",
        }

    try:
        raw = llm.call_model(
            client,
            model,
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    except Exception as e:
        return {
            "nodes": [],
            "beliefs": [],
            "decisions": [],
            "relations": [],
            "raw_output": f"[ERROR] {e}",
            "skipped": True,
            "skip_reason": str(e),
        }

    parsed = llm.parse_json_response(raw)
    parsed = parsed if isinstance(parsed, dict) else {}

    out_nodes: list[dict[str, Any]] = []
    out_beliefs: list[dict[str, Any]] = []
    out_decisions: list[dict[str, Any]] = []
    seen_tmp: set = set()
    ordinal = 0

    for b in parsed.get("beliefs", []) or []:
        cb = _clean_node(
            b,
            mode,
            n_sentences,
            ordinal,
            node_type="belief",
            preserve_model_tmp_id=True,
        )
        if cb is None:
            continue
        if cb["tmp_id"] in seen_tmp:
            cb["tmp_id"] = f"n{ordinal}"
        seen_tmp.add(cb["tmp_id"])
        out_nodes.append(cb)
        out_beliefs.append(cb)
        ordinal += 1

    parsed_belief_count = len(out_beliefs)
    ordinal = _attach_and_complete_tool_call_nodes(
        out_beliefs,
        role=role,
        content=content or "\n".join(sentences or []),
        mode=mode,
        sentences=sentences or [],
        seen_tmp=seen_tmp,
        ordinal=ordinal,
    )
    out_nodes.extend(out_beliefs[parsed_belief_count:])

    for d in parsed.get("decisions", []) or []:
        cd = _clean_node(
            d,
            mode,
            n_sentences,
            ordinal,
            node_type="decision",
            preserve_model_tmp_id=True,
        )
        if cd is None:
            continue
        if cd["tmp_id"] in seen_tmp:
            cd["tmp_id"] = f"n{ordinal}"
        seen_tmp.add(cd["tmp_id"])
        out_nodes.append(cd)
        out_decisions.append(cd)
        ordinal += 1

    relations = _clean_relations(parsed.get("relations", []) or [])
    return {
        "nodes": out_nodes,
        "beliefs": out_beliefs,
        "decisions": out_decisions,
        "relations": relations,
        "raw_output": raw,
        "skipped": False,
    }


# ---------------------------------------------------------------------------
# Two-phase extraction (Phase 1: nodes only, Phase 2: relations only)
# ---------------------------------------------------------------------------


def extract_nodes(
    client,
    model: str,
    *,
    role: str,
    mode: str = "sentences",
    content: str | None = None,
    sentences: list[str] | None = None,
    clusters: list[list[int]] | None = None,
    graph_nodes_str: str = "[]",
    graph_edges_str: str = "[]",
    current_date: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    task_state_enabled: bool = False,
    organizer_enabled: bool = False,
    classifier: DecisionClassifier | None = None,
) -> dict[str, Any]:
    """Phase 1: one LLM call to extract beliefs + decisions only (no relations)."""
    n_sentences = len(sentences or [])
    source_content = content or "\n".join(sentences or [])
    rule_result = _rule_extract_tool_call_nodes(
        role=role,
        content=source_content,
        mode=mode,
        sentences=sentences or [],
    )
    if rule_result is not None:
        return rule_result
    calls = (
        extract_tool_calls(source_content)
        if role.strip().lower() == "assistant"
        else []
    )
    semantic_content = (
        strip_valid_tool_calls(source_content) if calls else source_content
    )
    semantic_sentences = [
        strip_valid_tool_calls(sentence) if calls else sentence
        for sentence in (sentences or [])
    ]
    if mode != "excerpt":
        if clusters:
            sentences_block = format_clustered_sentences_for_prompt(
                semantic_sentences, clusters
            )
        else:
            sentences_block = format_sentences_for_prompt(semantic_sentences)
        prompt_pair = build_node_extraction_prompt_pair(
            role,
            mode="sentences",
            sentences_block=sentences_block,
            graph_nodes=graph_nodes_str,
            graph_edges=graph_edges_str,
            current_date=current_date,
            task_state_enabled=task_state_enabled,
            organizer_enabled=organizer_enabled,
            decisions=classifier is not None,
        )
    else:
        prompt_pair = build_node_extraction_prompt_pair(
            role,
            mode="excerpt",
            content=semantic_content,
            graph_nodes=graph_nodes_str,
            graph_edges=graph_edges_str,
            current_date=current_date,
            task_state_enabled=task_state_enabled,
            organizer_enabled=organizer_enabled,
            decisions=classifier is not None,
        )

    if prompt_pair is None:
        return {
            "nodes": [],
            "beliefs": [],
            "decisions": [],
            "raw_output": None,
            "skipped": True,
            "skip_reason": f"unknown role {role!r}",
        }
    sys_prompt, usr_prompt = prompt_pair

    try:
        raw = _call_graph_model(
            client,
            model,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    except Exception as e:
        return {
            "nodes": [],
            "beliefs": [],
            "decisions": [],
            "raw_output": f"[ERROR] {e}",
            "skipped": True,
            "skip_reason": str(e),
        }

    parsed = llm.parse_json_response(raw)
    parsed = parsed if isinstance(parsed, dict) else {}

    if classifier:
        from .decisions import DecisionError
        from .task_state import shown_task_texts

        if not isinstance(parsed.get("nodes"), list):
            raise DecisionError("Decision-arm extraction did not return a nodes array")
        parsed = classifier.nodes(parsed["nodes"], role=role, sentences=semantic_sentences, content=semantic_content,
                                  shown_tasks=shown_task_texts(graph_nodes_str), task_state=task_state_enabled)

    out_nodes: list[dict[str, Any]] = []
    out_beliefs: list[dict[str, Any]] = []
    out_decisions: list[dict[str, Any]] = []
    seen_tmp: set = set()
    ordinal = 0

    for b in parsed.get("beliefs", []) or []:
        cb = _clean_node(b, mode, n_sentences, ordinal, node_type="belief")
        if cb is None:
            continue
        if cb["tmp_id"] in seen_tmp:
            cb["tmp_id"] = f"n{ordinal}"
        seen_tmp.add(cb["tmp_id"])
        out_nodes.append(cb)
        out_beliefs.append(cb)
        ordinal += 1

    parsed_belief_count = len(out_beliefs)
    ordinal = _attach_and_complete_tool_call_nodes(
        out_beliefs,
        role=role,
        content=content or "\n".join(sentences or []),
        mode=mode,
        sentences=sentences or [],
        seen_tmp=seen_tmp,
        ordinal=ordinal,
    )
    out_nodes.extend(out_beliefs[parsed_belief_count:])

    if role.strip().lower() == "assistant" and re.search(
        r"<thinking>.*?</thinking>", semantic_content, re.DOTALL | re.IGNORECASE
    ):
        for node in out_beliefs:
            if node.get("extraction_method") != "rule_tool_call":
                node["source_component"] = "thinking"

    for d in parsed.get("decisions", []) or []:
        cd = _clean_node(d, mode, n_sentences, ordinal, node_type="decision")
        if cd is None:
            continue
        if cd["tmp_id"] in seen_tmp:
            cd["tmp_id"] = f"n{ordinal}"
        seen_tmp.add(cd["tmp_id"])
        out_nodes.append(cd)
        out_decisions.append(cd)
        ordinal += 1

    if task_state_enabled and not (organizer_enabled and role.strip().lower() == "assistant"):
        from .task_state import restrict_to_shown_tasks, shown_task_texts, shown_workflow

        root, gaps = shown_workflow(graph_nodes_str) if classifier is None and role == "assistant" else ("", set())
        restrict_to_shown_tasks(out_nodes, shown_task_texts(graph_nodes_str), root=root, gaps=gaps)

    return {
        "nodes": out_nodes,
        "beliefs": out_beliefs,
        "decisions": out_decisions,
        "phase_boundary": bool(parsed.get("phase_boundary") is True),
        "raw_output": raw,
        "skipped": False,
    }


def _shown_contents(*blocks: str | None) -> dict[int, str]:
    """Use only endpoint contents actually shown (legacy windows can have an omission marker)."""
    contents = {}
    for block in blocks:
        if not block:
            continue
        try:
            rows = json.loads(block)
        except ValueError:
            # format_graph_nodes may include a human-readable omission marker.
            rows = []
            for line in block.splitlines():
                if line.lstrip().startswith("{"):
                    try:
                        rows.append(json.loads(line.strip().rstrip(",")))
                    except ValueError:
                        continue
        for node in rows if isinstance(rows, list) else []:
            if isinstance(node, dict) and type(node.get("id")) is int and isinstance(node.get("content"), str):
                contents[node["id"]] = node["content"]
    return contents


def extract_relations(
    client,
    model: str,
    *,
    role: str,
    content: str,
    graph_nodes_str: str = "[]",
    graph_edges_str: str = "[]",
    previous_nodes_str: str | None = None,
    current_nodes_str: str | None = None,
    new_node_ids: set,
    current_date: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    classifier: DecisionClassifier | None = None,
) -> dict[str, Any]:
    """Phase 2: one LLM call to extract relations on the post-merge graph."""
    import json as _json

    new_ids_json = _json.dumps(sorted(new_node_ids))
    sys_prompt, usr_prompt = build_relation_extraction_prompt_pair(
        role=role,
        content=content or "",
        graph_nodes=graph_nodes_str,
        graph_edges=graph_edges_str,
        new_node_ids=new_ids_json,
        previous_nodes=previous_nodes_str,
        current_nodes=current_nodes_str,
        current_date=current_date,
        decisions=classifier is not None,
    )
    legacy_prompt = build_relation_extraction_prompt(
        role=role,
        content=content or "",
        graph_nodes=graph_nodes_str,
        graph_edges=graph_edges_str,
        new_node_ids=new_ids_json,
        previous_nodes=previous_nodes_str,
        current_nodes=current_nodes_str,
        current_date=current_date,
        decisions=classifier is not None,
    )

    try:
        raw = _call_graph_model(
            client,
            model,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            legacy_combined_prompt=legacy_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    except Exception as e:
        return {"relations": [], "raw_output": f"[ERROR] {e}", "skipped": True}

    parsed = llm.parse_json_response(raw)
    parsed = parsed if isinstance(parsed, dict) else {}
    relations = (classifier.edges(parsed.get("relations"), _shown_contents(graph_nodes_str, previous_nodes_str, current_nodes_str),
                                  new_node_ids, role=role) if classifier else _clean_relations(parsed.get("relations", []) or []))
    return {"relations": relations, "raw_output": raw, "skipped": False}


def extract_layered_relations(
    client,
    model: str,
    *,
    role: str,
    content: str,
    previous_nodes_str: str = "[]",
    graph_edges_str: str = "[]",
    current_nodes_str: str = "[]",
    new_node_ids: set,
    candidate_layers: list[dict[str, Any]],
    validation_feedback: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    classifier: DecisionClassifier | None = None,
) -> dict[str, Any]:
    """Extract Assistant relations while selecting at most one prior layer."""
    sys_prompt, usr_prompt = build_layered_relation_extraction_prompt_pair(
        role=role,
        content=content or "",
        previous_nodes=previous_nodes_str,
        graph_edges=graph_edges_str,
        current_nodes=current_nodes_str,
        validation_feedback=validation_feedback,
        decisions=classifier is not None,
    )
    legacy_prompt = build_layered_relation_extraction_prompt(
        role=role,
        content=content or "",
        previous_nodes=previous_nodes_str,
        graph_edges=graph_edges_str,
        current_nodes=current_nodes_str,
        validation_feedback=validation_feedback,
        decisions=classifier is not None,
    )

    try:
        raw = _call_graph_model(
            client,
            model,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            legacy_combined_prompt=legacy_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    except Exception as e:
        return {
            "selected_previous_layer": None,
            "relations": [],
            "raw_output": f"[ERROR] {e}",
            "skipped": True,
        }

    parsed = llm.parse_json_response(raw)
    parsed = parsed if isinstance(parsed, dict) else {}
    relations = parsed.get("relations", []) or []
    layer = parsed.get("selected_previous_layer")
    if classifier:
        relations = classifier.edges(relations, _shown_contents(previous_nodes_str, current_nodes_str), new_node_ids, role=role)
        # A legitimate "none" veto may remove the only cross-layer candidate.
        # Mixed layers and incorrect nonempty selections still go through the normal validator.
        if not any(r["from"] not in new_node_ids or r["to"] not in new_node_ids for r in relations):
            layer = None
    return {
        "selected_previous_layer": layer,
        "relations": _clean_relations(relations),
        "raw_output": raw,
        "skipped": False,
    }


def format_modular_relation_node_sets(
    candidate_nodes: list[dict[str, Any]],
    current_nodes: list[dict[str, Any]],
    *,
    step_by_node_id: dict[int, int] | None = None,
    source_by_node_id: dict[int, str] | None = None,
    char_budget: int | None = 18000,
) -> tuple[str, str, set[int]]:
    """Render candidate anchor nodes and current nodes with epistemic metadata."""
    step_map = step_by_node_id or {}
    source_map = source_by_node_id or {}

    def _entry(node: dict[str, Any], is_current: bool) -> tuple[int, bool, str] | None:
        node_id = node.get("id")
        if not isinstance(node_id, int):
            return None
        content = (
            node.get("decision")
            if node.get("node_type") == "decision"
            else node.get("belief")
        )
        content = str(content or node.get("belief") or node.get("decision") or "").strip()
        if node.get("extraction_method") == "rule_tool_result":
            content = re.sub(
                r"^(?:the\s+[a-z0-9_]+\s+tool\s+returned:\s*)?(?:\[S\d+\s+https?://[^\]]+\]\s*)?",
                "",
                content,
                count=1,
                flags=re.I,
            ).strip()
        if len(content) > 320:
            content = content[:300].rstrip() + " …"
        payload: dict[str, Any] = {
            "id": node_id,
            "step": int(step_map.get(node_id, 0)),
            "role": str(node.get("role") or ""),
        }
        tr = node.get("task_role")
        if tr:
            payload["task_role"] = str(tr)
        src = source_map.get(node_id) or str(node.get("role") or "")
        if src:
            payload["source"] = src
        conf = node.get("confidence")
        if isinstance(conf, (int, float)):
            payload["confidence"] = round(float(conf), 3)
        payload["content"] = content
        return (node_id, is_current, json.dumps(payload, ensure_ascii=False))

    cand_entries: list[tuple[int, bool, str]] = []
    cur_entries: list[tuple[int, bool, str]] = []
    for node in candidate_nodes:
        item = _entry(node, False)
        if item is not None:
            cand_entries.append(item)
    for node in current_nodes:
        item = _entry(node, True)
        if item is not None:
            cur_entries.append(item)

    # Preserve candidate priority ordering (highest-ranked anchors first) while
    # keeping all current nodes intact when enforcing a character budget.
    total = sum(len(line) + 4 for _id, _c, line in cand_entries) + sum(
        len(line) + 4 for _id, _c, line in cur_entries
    )
    while char_budget is not None and cand_entries and total > char_budget:
        _id, _c, line = cand_entries.pop()
        total -= len(line) + 4
    while char_budget is not None and cur_entries and total > char_budget:
        _id, _c, line = cur_entries.pop(0)
        total -= len(line) + 4

    retained_ids = {nid for nid, _c, _l in cand_entries} | {
        nid for nid, _c, _l in cur_entries
    }

    def _render(items: list[tuple[int, bool, str]]) -> str:
        if not items:
            return "[]"
        return "[\n" + ",\n".join("  " + line for _id, _c, line in items) + "\n]"

    return _render(cand_entries), _render(cur_entries), retained_ids


def build_modular_relation_extraction_prompt_pair(
    *,
    role: str,
    candidate_nodes: str,
    current_nodes: str,
    graph_edges: str = "[]",
    allow_same_turn_cross_source: bool = True,
    max_edges_per_new_node: int = 2,
    extra_contradicts_per_new_node: int = 1,
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` for modular sparse hub-anchor relation extraction."""
    is_tool = role.strip().lower() == "tool"
    if is_tool and allow_same_turn_cross_source:
        endpoint_rule = (
            "1. Every relation MUST have `from` in CURRENT_NODES and `to` in either "
            "CANDIDATE_NODES OR another node in CURRENT_NODES that has a STRICTLY DIFFERENT "
            "non-empty external `source` (never link two CURRENT_NODES from the same source/host)."
        )
    else:
        endpoint_rule = (
            "1. Every relation MUST have `from` in CURRENT_NODES and `to` in CANDIDATE_NODES "
            "(no current-to-current relations)."
        )

    role_guidance = (
        "These CURRENT_NODES are newly extracted atomic tool-result facts. Link them ONLY to "
        "specific matching anchors within the same subtopic (or concrete cross-source "
        "corroboration/conflicts with another current node from a different source)."
        if is_tool
        else "These CURRENT_NODES are substantive assistant reasoning conclusions, evidence "
        "syntheses, or research tasks. Link each conclusion/synthesis via `depends_on` to the "
        "specific historical factual anchor(s) it draws on (across subtopics when synthesizing), "
        "or via `contradicts` when it challenges an earlier claim."
    )

    system_prompt = (
        "# Task\n"
        "You are maintaining a modular, sparse Belief Context Graph.\n"
        f"{role_guidance}\n\n"
        "## Strict Anti-Hairball & Hub-Anchor Rules\n"
        f"{endpoint_rule}\n"
        f"2. Sparsity cap: emit at most {max_edges_per_new_node} non-contradiction relations per "
        f"`from` node (plus at most {extra_contradicts_per_new_node} extra relation ONLY if it is "
        "a concrete `contradicts` edge). Fewer high-signal edges are much better than many weak edges.\n"
        "3. Hub-anchor preference: when multiple candidates make a similar point in the same "
        "subtopic cluster, link ONLY to the single strongest / highest-confidence representative "
        "anchor instead of linking redundantly to all of them.\n"
        "4. No broad-topic linking: NEVER emit `supplements` merely because two nodes discuss the "
        "same subject area, jurisdiction, domain, or general theme. Both nodes MUST address "
        "the same specific metric, entity, time series, mechanism, or causal claim.\n"
        "5. Do not repeat edges already present in EXISTING_EDGES.\n\n"
        "## Relation Types (direction matters for confidence propagation)\n"
        "- `contradicts` (`from` = new node, `to` = historical/peer node): Use ONLY for SUBSTANTIVE "
        "domain conflicts: direct negation, materially conflicting figures, shares, denominators, "
        "or scopes for the exact same metric and period, or opposing causal, methodological, or "
        "empirical conclusions. NEVER use `contradicts` for bibliographic or metadata trivia (such "
        "as preprint/working-paper vs final publication dates or venue formatting differences) or "
        "natural cumulative/database size growth across time (treat updated cumulative counts as "
        "`supplements`). State the exact substantive discrepancy in `note`.\n"
        "- `supplements` (`from` = new node, `to` = historical/peer node): Use when an INDEPENDENT "
        "source corroborates, refines, updates/extends the time series of, or adds concrete quantitative/"
        "mechanistic evidence directly supporting the SAME specific claim or metric in `to`. Between two "
        "tool facts, `from` and `to` MUST originate from DIFFERENT external websites (NEVER emit "
        "`supplements` between two tool nodes from the same website/host; same-site continuations are "
        "linked automatically).\n"
        "- `depends_on` (`from` = new node, `to` = historical node): Use when `from` derives from, "
        "synthesizes, verifies, or directly answers a specific premise, definition, or open `task` in `to`.\n\n"
        "## Output (strict JSON only — no markdown fences, no commentary)\n"
        '{"relations": [{"from": <int_id>, "to": <int_id>, "type": "supplements | contradicts | depends_on", '
        '"note": "concise specific reason citing exact shared metric/entity or discrepancy"}]}'
    )

    user_prompt = (
        "## EXISTING_EDGES\n"
        f"{graph_edges}\n\n"
        "## CANDIDATE_NODES (curated historical anchors & local context)\n"
        f"{candidate_nodes}\n\n"
        "## CURRENT_NODES (new nodes from this turn)\n"
        f"{current_nodes}"
    )
    return system_prompt, user_prompt


def build_modular_relation_extraction_prompt(
    *,
    role: str,
    candidate_nodes: str,
    current_nodes: str,
    graph_edges: str = "[]",
    allow_same_turn_cross_source: bool = True,
    max_edges_per_new_node: int = 2,
    extra_contradicts_per_new_node: int = 1,
) -> str:
    """Combined modular relation prompt wrapper preserved for callers and unit tests."""
    sys_prompt, usr_prompt = build_modular_relation_extraction_prompt_pair(
        role=role,
        candidate_nodes=candidate_nodes,
        current_nodes=current_nodes,
        graph_edges=graph_edges,
        allow_same_turn_cross_source=allow_same_turn_cross_source,
        max_edges_per_new_node=max_edges_per_new_node,
        extra_contradicts_per_new_node=extra_contradicts_per_new_node,
    )
    return f"{sys_prompt}\n\n{usr_prompt}"


def extract_modular_relations(
    client,
    model: str,
    *,
    role: str,
    candidate_nodes_str: str,
    current_nodes_str: str,
    graph_edges_str: str = "[]",
    new_node_ids: set[int],
    allow_same_turn_cross_source: bool = True,
    max_edges_per_new_node: int = 2,
    extra_contradicts_per_new_node: int = 1,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    classifier: DecisionClassifier | None = None,
) -> dict[str, Any]:
    """Run one modular hub-anchor relation extraction LLM call."""
    sys_prompt, usr_prompt = build_modular_relation_extraction_prompt_pair(
        role=role,
        candidate_nodes=candidate_nodes_str,
        current_nodes=current_nodes_str,
        graph_edges=graph_edges_str,
        allow_same_turn_cross_source=allow_same_turn_cross_source,
        max_edges_per_new_node=max_edges_per_new_node,
        extra_contradicts_per_new_node=extra_contradicts_per_new_node,
    )
    try:
        raw = _call_graph_model(
            client,
            model,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    except Exception as exc:
        return {"relations": [], "raw_output": f"[ERROR] {exc}", "skipped": True}

    parsed = llm.parse_json_response(raw)
    parsed = parsed if isinstance(parsed, dict) else {}
    raw_rels = parsed.get("relations", []) or []
    relations = (
        classifier.edges(
            raw_rels,
            _shown_contents(candidate_nodes_str, current_nodes_str),
            new_node_ids,
            role=role,
        )
        if classifier
        else _clean_relations(raw_rels)
    )
    return {"relations": relations, "raw_output": raw, "skipped": False}
