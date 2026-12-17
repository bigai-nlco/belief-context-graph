from __future__ import annotations

import asyncio
import json
import os
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import httpx
import pytest

from benchmarks.public.reports.codex_cli import instruction, run_codex_cli, settings
from benchmarks.public.reports.codex_cli.bridge import (
    CodexBridge,
    _extract_response_from_sse,
    _is_native_compaction_request,
)
from benchmarks.public.reports.codex_cli.sandbox_entry import build_codex_config_toml
from benchmarks.public.reports.models import BenchmarkTask
from benchmarks.public.reports.runtime import DEEPSEARCHQA_NAME, ReportPolicy, report_policy
from benchmarks.public.runner.run_codex_drb2 import collect_usage as collect_drb2_usage
from benchmarks.public.runner.run_deepsearchqa import collect_usage as collect_dsqa_usage


def _profile_64k() -> dict[str, Any]:
    return {
        "llm": {
            "protocol": "responses",
            "model": "gpt-6-luna",
            "base_url": "http://127.0.0.1:9/v1",
            "api_key": "upstream-secret-key",
            "temperature": 1.0,
            "max_tokens": 8192,
            "effort": "high",
            "reasoning_summary": "auto",
        },
        "agent": {
            "max_len": 65536,
            "max_input_tokens": 57344,
            "main_max_turns": 200,
        },
    }


def test_codex_cli_settings_64k_alignment() -> None:
    eff = settings(_profile_64k(), max_turns=200)
    assert eff == {
        "model": "gpt-6-luna",
        "protocol": "responses",
        "reasoning_effort": "high",
        "reasoning_summary": "auto",
        "max_output_tokens": 8192,
        "context_window_total": 65536,
        "model_context_window": 57344,
        "model_auto_compact_token_limit": None,
        "lm_call_cap": 200,
        "web_search": "disabled",
    }
    toml_str = build_codex_config_toml(eff, port=43210)
    parsed = tomllib.loads(toml_str)
    assert parsed["model"] == "gpt-6-luna"
    assert parsed["model_context_window"] == 57344
    assert parsed["web_search"] == "disabled"
    assert parsed["features"]["enable_request_compression"] is False
    assert parsed["agents"]["enabled"] is False
    assert parsed["model_providers"]["bench_proxy"]["wire_api"] == "responses"
    assert parsed["model_providers"]["bench_proxy"]["base_url"] == "http://127.0.0.1:43210/v1"


def test_codex_cli_settings_rejects_invalid_budget() -> None:
    bad = _profile_64k()
    bad["agent"]["max_len"] = 10000
    bad["agent"]["max_input_tokens"] = 4000
    with pytest.raises(ValueError, match="4096"):
        settings(bad)


def test_codex_cli_instruction_parity() -> None:
    dsqa_prompt = instruction(
        {
            "question": "List all countries matching X.",
            "benchmark": DEEPSEARCHQA_NAME,
            "search_remaining": 80,
            "fetch_remaining": 80,
        }
    )
    assert "/tools/research.py web_search" in dsqa_prompt
    assert "80 searches and 80 page fetches" in dsqa_prompt
    assert "/workspace/answer.txt" in dsqa_prompt

    drb2_prompt = instruction(
        {
            "question": "Write a comprehensive analysis of Y.",
            "benchmark": "deepresearch_bench_ii",
            "search_remaining": 50,
            "fetch_remaining": 50,
        }
    )
    assert "50 searches and 50 page fetches" in drb2_prompt
    assert "/workspace/report.md" in drb2_prompt


def test_compaction_detection_and_sse_extraction() -> None:
    normal_req = {
        "model": "gpt-6-luna",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Solve task"}]}],
    }
    compact_req = {
        "model": "gpt-6-luna",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Solve task"}]},
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary...",
                    }
                ],
            },
        ],
    }
    assert not _is_native_compaction_request(normal_req)
    assert _is_native_compaction_request(compact_req)

    sse = (
        'event: response.created\ndata: {"type":"response.created","response":{"id":"r1","status":"in_progress"}}\n\n'
        'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1","status":"completed","output":[],"usage":{"input_tokens":1234,"output_tokens":56,"total_tokens":1290}}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")
    extracted = _extract_response_from_sse(sse)
    assert extracted is not None
    assert extracted["usage"]["total_tokens"] == 1290


@pytest.mark.asyncio
async def test_codex_bridge_proxy_streaming_and_usage_accounting(tmp_path: Path) -> None:
    seen_upstream: list[dict[str, Any]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer upstream-secret-key"
        body = json.loads(request.content.decode("utf-8"))
        seen_upstream.append(body)
        idx = len(seen_upstream)
        resp_obj = {
            "id": f"resp_{idx}",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": f"reply_{idx}"}],
                }
            ],
            "usage": {
                "input_tokens": 1000 * idx,
                "output_tokens": 50 * idx,
                "total_tokens": 1050 * idx,
            },
        }
        sse_bytes = (
            f'event: response.completed\ndata: {json.dumps({"type": "response.completed", "response": resp_obj})}\n\ndata: [DONE]\n\n'
        ).encode("utf-8")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_bytes,
        )

    trial = tmp_path / "trial"
    out = trial / "codex"
    task = BenchmarkTask(benchmark=DEEPSEARCHQA_NAME, task_id="58", question="What is X?", metadata={})
    policy = ReportPolicy(task, trial / "sandbox" / "worktree", trial / "tools.jsonl", search_calls=80, fetch_calls=80)
    prof = _profile_64k()
    eff = settings(prof, max_turns=5)

    with report_policy(policy):
        async with CodexBridge(
            policy,
            prof["llm"],
            eff,
            {"binary": "/bin/true", "bin_dir": "/bin"},
            out,
            trial,
        ) as bridge:
            await bridge.http_client.aclose()
            bridge.http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
            assert bridge.rpc_root is not None
            llm_sock = str(bridge.rpc_root / "public" / "llm.sock")

            # 1. Unauthorized call -> 401
            r_unauth, w_unauth = await asyncio.open_unix_connection(llm_sock)
            w_unauth.write(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\n\r\n")
            await w_unauth.drain()
            raw_401 = await r_unauth.read()
            w_unauth.close()
            assert b"401 Unauthorized" in raw_401

            async def _post_responses(payload: dict[str, Any]) -> bytes:
                raw = json.dumps(payload).encode("utf-8")
                r, w = await asyncio.open_unix_connection(llm_sock)
                req_head = (
                    f"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                    f"Authorization: Bearer {bridge.token}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n"
                ).encode("latin1")
                w.write(req_head + raw)
                await w.drain()
                resp_bytes = await r.read()
                w.close()
                return resp_bytes

            # 2. Normal turn (with stray web_search tool that proxy must strip, and missing max_output_tokens)
            res1 = await _post_responses(
                {
                    "model": "gpt-6-luna",
                    "stream": True,
                    "tools": [{"type": "web_search"}, {"type": "function", "name": "shell"}],
                    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "step 1"}]}],
                }
            )
            assert b"200 OK" in res1
            assert seen_upstream[0]["max_output_tokens"] == 8192
            assert seen_upstream[0]["temperature"] == 1.0
            assert seen_upstream[0]["reasoning"]["effort"] == "high"
            assert [t.get("name") for t in seen_upstream[0]["tools"]] == ["shell"]

            # 3. Native Codex compaction turn
            res2 = await _post_responses(
                {
                    "model": "gpt-6-luna",
                    "stream": True,
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "You are performing a CONTEXT CHECKPOINT COMPACTION."}],
                        }
                    ],
                }
            )
            assert b"200 OK" in res2

    dsqa_u = collect_dsqa_usage(trial, mode="codex_cli")
    assert dsqa_u["agent_model_calls"] == 1
    assert dsqa_u["compaction_summary_calls"] == 1
    assert dsqa_u["agent"] == {"input_tokens": 3000, "output_tokens": 150, "total_tokens": 3150}
    assert dsqa_u["graph"] == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    assert dsqa_u["combined"] == {"input_tokens": 3000, "output_tokens": 150, "total_tokens": 3150}

    drb2_u = collect_drb2_usage(trial)
    assert drb2_u["agent_model_calls"] == 1
    assert drb2_u["compaction_summary_calls"] == 1
    assert drb2_u["compaction_summary_usage"] == {"input_tokens": 2000, "output_tokens": 100, "total_tokens": 2100}
    assert drb2_u["combined"] == {"input_tokens": 3000, "output_tokens": 150, "total_tokens": 3150}


@pytest.mark.asyncio
async def test_run_codex_cli_blocks_symlink_escape_and_reads_deliverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keep Unix socket directory short even if pytest tmp_path is deep
    short_tmp = Path(tempfile.mkdtemp(prefix="codex-ut-"))
    try:
        outside_secret = short_tmp / "secret.txt"
        outside_secret.write_text("TOP_SECRET", encoding="utf-8")

        trial = short_tmp / "trial"
        ws = trial / "sandbox" / "worktree"
        ws.mkdir(parents=True)
        fake_bin = short_tmp / "codex_fake"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(fake_bin, 0o755)

        async def fake_run_sandboxed(self: CodexBridge, prompt: str, *, timeout_s: int = 3570) -> dict[str, Any]:
            # Attempt symlink escape first; adapter must reject it and fall back cleanly
            (ws / "answer.txt").symlink_to(outside_secret)
            home = self.out / "home"
            home.mkdir(parents=True, exist_ok=True)
            (home / "last_message.txt").write_text("Fallback Verified Answer", encoding="utf-8")
            return {"status": "completed", "error": None, "return_code": 0}

        monkeypatch.setattr(CodexBridge, "run_sandboxed_codex", fake_run_sandboxed)

        task = BenchmarkTask(benchmark=DEEPSEARCHQA_NAME, task_id="1", question="Q?", metadata={})
        policy = ReportPolicy(task, ws, trial / "tools.jsonl", search_calls=80, fetch_calls=80)
        prof = _profile_64k()
        cfg = {
            "codex_runtime": {
                "available": True,
                "binary": str(fake_bin),
                "bin_dir": str(short_tmp),
                "version": "codex-cli 0.177.4",
                "binary_sha256": "abc",
            },
            "codex_settings": settings(prof, max_turns=10),
            "max_turns": 10,
            "search_calls": 80,
            "fetch_calls": 80,
            "timeout": 120,
        }
        with report_policy(policy):
            res = await run_codex_cli(policy, prof, cfg, trial)
        assert res["final_answer"] == "Fallback Verified Answer"
        assert "TOP_SECRET" not in res["final_answer"]
        assert res["stopped_by"] == "completed"
    finally:
        import shutil

        shutil.rmtree(short_tmp, ignore_errors=True)
