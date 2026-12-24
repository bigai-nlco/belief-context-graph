from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from benchmarks.public.reports import codex_cli, drb2
from benchmarks.public.reports.codex_cli import bridge as bridge_module
from benchmarks.public.reports.codex_cli import instruction, run_codex_cli, settings
from benchmarks.public.reports.codex_cli.bridge import (
    CodexBridge,
    _extract_response_from_sse,
    _is_native_compaction_request,
)
from benchmarks.public.reports.codex_cli.sandbox_entry import build_codex_config_toml
from benchmarks.public.reports.models import BenchmarkTask
from benchmarks.public.reports.runtime import DEEPSEARCHQA_NAME, ReportPolicy, report_policy
from benchmarks.public.runner import run_codex_drb2, run_deepsearchqa, run_reports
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
        b'event: response.created\ndata: {"type":"response.created","response":{"id":"r1","status":"in_progress"}}\n\n'
        b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1","status":"completed","output":[],"usage":{"input_tokens":1234,"output_tokens":56,"total_tokens":1290}}}\n\n'
        b"data: [DONE]\n\n"
    )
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
        ).encode()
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


def _offline_bridge(trial: Path) -> CodexBridge:
    task = BenchmarkTask(drb2.NAME, "1", "Offline test")
    policy = ReportPolicy(task, trial / "sandbox" / "worktree", trial / "tools.jsonl")
    profile = _profile_64k()
    out = trial / "codex"
    out.mkdir()
    bridge = CodexBridge(policy, profile["llm"], settings(profile), {}, out, trial)
    bridge.rpc_root = trial / "rpc"
    return bridge


@pytest.mark.asyncio
async def test_codex_subprocess_drains_large_events_and_keeps_next_command(tmp_path, monkeypatch):
    bridge = _offline_bridge(tmp_path)
    # Only replace the sandbox command. Use a real child, stdout pipe and process wait.
    script = r"""
import json, sys
from pathlib import Path

def emit(name, output):
    print(json.dumps({"type": "item.completed", "item": {"type": "command_execution",
          "command": name, "aggregated_output": output, "exit_code": 0}}))

for name in ("web_fetch", "read_source", "web_fetch"):
    emit(name, "x" * (220 * 1024))
sys.stdout.write('{"type":"item.completed","item":{"aggregated_output":"')
for _ in range(33):
    sys.stdout.write("z" * (1024 * 1024))
sys.stdout.write('"}}\n')
emit("last", "after oversized event")
Path(sys.argv[1], "report.md").write_text("finished", encoding="utf-8")
"""
    argv = [sys.executable, "-c", script, str(bridge.policy.workspace)]
    monkeypatch.setattr(bridge, "_build_bwrap_command", lambda: argv)
    summary = await bridge.run_sandboxed_codex("offline", timeout_s=10)
    assert (summary["status"], summary["return_code"], summary["error"]) == ("completed", 0, None)
    assert summary["command_executions"] == 4
    assert (bridge.policy.workspace / "report.md").read_text() == "finished"
    events = [json.loads(line) for line in (bridge.out / "events.jsonl").read_text().splitlines()]
    assert [len(e["item"]["aggregated_output"]) for e in events[:3]] == [220 * 1024] * 3
    assert events[3]["type"] == "bridge.event_truncated" and events[3]["bytes"] > 32 * 1024 * 1024
    assert events[4]["item"]["command"] == "last"
    tools = [json.loads(line) for line in bridge.trace.read_text().splitlines()]
    assert [t["args"]["command"] for t in tools] == ["web_fetch", "read_source", "web_fetch", "last"]
    assert tools[-1]["result"] == "after oversized event"


@pytest.mark.asyncio
async def test_codex_trace_failure_drains_stdout_before_propagating(tmp_path, monkeypatch):
    bridge = _offline_bridge(tmp_path)
    script = r"""
import sys
from pathlib import Path
print('{"type":"item.completed","item":{"type":"command_execution"}}')
for _ in range(256):
    print("x" * 8192)
Path(sys.argv[1], "report.md").write_text("done")
"""
    argv = [sys.executable, "-c", script, str(bridge.policy.workspace)]
    monkeypatch.setattr(bridge, "_build_bwrap_command", lambda: argv)
    monkeypatch.setattr(bridge_module, "_EVENT_LINE_LIMIT", 16 * 1024)
    monkeypatch.setattr(bridge, "event", Mock(side_effect=OSError("trace unavailable")))
    with pytest.raises(OSError, match="trace unavailable"):
        await bridge.run_sandboxed_codex("offline", timeout_s=10)
    assert (bridge.policy.workspace / "report.md").read_text() == "done"


@pytest.mark.asyncio
async def test_codex_event_reader_multiple_overruns_and_eof():
    reader = asyncio.StreamReader(limit=16)
    read = asyncio.create_task(bridge_module._read_event_line(reader))
    for _ in range(3):
        reader.feed_data(b"x" * 100)
        await asyncio.sleep(0)
    reader.feed_data(b"y" * 25 + b"\n" + b'{"ok":1}\n' + b"z" * 90)
    reader.feed_eof()
    assert json.loads(await read) == {"type": "bridge.event_truncated", "bytes": 326}
    assert await bridge_module._read_event_line(reader) == b'{"ok":1}\n'
    assert json.loads(await bridge_module._read_event_line(reader))["bytes"] == 90
    assert await bridge_module._read_event_line(reader) == b""


@pytest.mark.asyncio
@pytest.mark.parametrize("stream,header,body,expected", [
    (True, "0", 123, 0.0),
    (False, "0.125", 123, 0.125),
    (True, "nan", "0.25", 0.25),
    (False, "-1", False, None),
])
async def test_codex_proxy_gateway_key_and_charge(tmp_path, monkeypatch, stream, header, body, expected):
    bridge = _offline_bridge(tmp_path)
    bridge.llm.pop("api_key")
    monkeypatch.setenv("GREATROUTER_OPENAI_API_KEY", "router-test-key")
    monkeypatch.setenv("LITELLM_OPENAI_API_KEY", "litellm-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")

    def upstream(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer router-test-key"
        resp = {"status": "completed", "output": [], "usage": {"input_tokens": 7, "output_tokens": 1, "cost": body}}
        headers = {"x-litellm-response-cost": header, "x-litellm-response-cost-output": "99"}
        if stream:
            headers["content-type"] = "text/event-stream"
            event = json.dumps({"type": "response.completed", "response": resp})
            return httpx.Response(200, headers=headers, content=f"data: {event}\n\n".encode())
        return httpx.Response(200, headers=headers, json=resp)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        bridge.http_client = client
        for prompt in ("ordinary", "CONTEXT CHECKPOINT COMPACTION"):
            payload = json.dumps({"model": bridge.settings["model"], "stream": stream,
                                  "input": [{"role": "user", "content": prompt}]}).encode()
            reader = asyncio.StreamReader()
            reader.feed_data(
                f"POST /v1/responses HTTP/1.1\r\nAuthorization: Bearer {bridge.token}\r\n"
                f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload
            )
            reader.feed_eof()
            writer = Mock(drain=AsyncMock())
            await bridge._llm_proxy(reader, writer)
            assert writer.write.call_args_list[0].args[0].startswith(b"HTTP/1.1 200")
    rows = [json.loads(line) for line in bridge.trace.read_text().splitlines()]
    assert [e["t"] for e in rows] == ["start", "llm", "benchmark_summary"]
    assert [e["usage"].get("cost") for e in rows[1:]] == [expected, expected]
    for usage in (collect_drb2_usage(tmp_path), collect_dsqa_usage(tmp_path, mode="codex_cli")):
        assert usage["agent_cost"] == {
            "currency": "USD", "reported_usd": None if expected is None else expected * 2,
            "reported_calls": 0 if expected is None else 2, "unpriced_calls": 2 if expected is None else 0,
        }
        assert usage["combined"] == {"input_tokens": 14, "output_tokens": 2, "total_tokens": 16}
    assert all(b"router-test-key" not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


@pytest.mark.asyncio
@pytest.mark.parametrize("runner", ["drb2", "reports", "dsqa"])
@pytest.mark.parametrize("stop,reason,llm_error,answer,status,error", [
    ("aborted", "codex_exit_1", "", "", "agent_error", "codex_exit_1"),
    ("aborted", "timeout", "", "", "agent_error", "timeout"),
    ("aborted", "timeout", "", "partial", "agent_error", "timeout"),
    ("user_rejected", "", "", "", "agent_error", "user_rejected"),
    ("llm_error", "non_transient", "", "", "agent_error", "non_transient"),
    ("completed", "non_transient", "provider failed", "", "agent_error", "provider failed"),
    ("no_visible_answer", "", "other", "old preamble", "empty", "no_visible_answer"),
    ("completed", "", "", "", "empty", None),
    ("completed", "", "", "finished", "completed", None),
])
async def test_runner_preserves_error_before_empty_result(
    tmp_path, monkeypatch, runner, stop, reason, llm_error, answer, status, error,
):
    async def fake_run(*args, **kwargs):
        return {"final_answer": answer, "stopped_by": stop, "llm_error": llm_error, "llm_error_reason": reason}

    dsqa = runner == "dsqa"
    task = BenchmarkTask(DEEPSEARCHQA_NAME if dsqa else drb2.NAME, "1", "Offline test")
    config = {"profile": "offline", "pipeline": "codex-cli", "mode": "codex_cli",
              "search_calls": 2, "fetch_calls": 2, "fetch_chars": 20000}
    if runner == "drb2":
        monkeypatch.setattr(run_codex_drb2, "resolve_profile", lambda name: {})
        monkeypatch.setattr(run_codex_drb2, "run_codex_cli", fake_run)
        result = await run_codex_drb2.execute_drb2_task(task, config, tmp_path)
    elif dsqa:
        monkeypatch.setattr(run_deepsearchqa, "resolve_profile", lambda pipeline, name: {})
        monkeypatch.setattr(codex_cli, "run_codex_cli", fake_run)
        result = await run_deepsearchqa.execute_dsqa_task(task, config, tmp_path)
    else:
        config.update(pipeline="stateful-react-agent", mode="benchmark_default")
        session = AsyncMock()
        session.__aenter__.return_value.run = fake_run
        result = await run_reports.execute_task(task, config, tmp_path, session_factory=lambda: session)
    if status == "empty":
        status = "empty_answer" if dsqa else "empty_report"
    saved = json.loads((tmp_path / "result.json").read_text())
    assert (result["status"], result["error"]) == (saved["status"], saved["error"]) == (status, error)
    assert saved["llm_error_reason"] == (reason or None)
    path = tmp_path / ("answer.txt" if dsqa else "report.md")
    assert path.read_text() == ("" if stop == "no_visible_answer" else answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("status,report,stop,error", [
    ("completed", "", "completed", None),
    ("timeout", "partial", "aborted", "timeout"),
])
async def test_codex_exit_zero_does_not_mask_timeout_or_invent_an_error(
    tmp_path, monkeypatch, status, report, stop, error,
):
    task = BenchmarkTask(drb2.NAME, "1", "Offline test")
    policy = ReportPolicy(task, tmp_path / "workspace", tmp_path / "tools.jsonl")

    class FakeBridge(CodexBridge):
        async def __aenter__(self):
            return self

        async def run_sandboxed_codex(self, *args, **kwargs):
            (self.policy.workspace / "report.md").write_text(report)
            return {"status": status, "return_code": 0, "error": error}

    monkeypatch.setattr(bridge_module, "CodexBridge", FakeBridge)
    config = {"codex_runtime": {"binary": sys.executable}, "search_calls": 1, "fetch_calls": 1}
    result = await run_codex_cli(policy, _profile_64k(), config, tmp_path)
    assert result == {"final_answer": report, "stopped_by": stop, "llm_error_reason": error, "answer_status": "draft"}
