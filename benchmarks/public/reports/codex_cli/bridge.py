"""Host-side strict bubblewrap sandbox, Unix RPC tool bridge, and Responses recorder for Codex CLI."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from ..upstream_backoff import UpstreamBackoff

_EVENT_LINE_LIMIT = 32 * 1024 * 1024


async def _read_event_line(reader: asyncio.StreamReader) -> bytes:
    """Read one NDJSON event, replacing an oversized record with a single diagnostic."""
    discarded = 0
    while True:
        try:
            line = await reader.readuntil(b"\n")
        except asyncio.LimitOverrunError as exc:
            # Unlike readline(), readuntil() leaves the buffer intact. Only
            # discard the known delimiter-free bytes, never the next event.
            remaining = exc.consumed
            discarded += remaining
            while remaining:
                size = min(remaining, 64 * 1024)
                await reader.readexactly(size)
                remaining -= size
            continue
        except asyncio.IncompleteReadError as exc:
            line = exc.partial  # Also accept a final record without a newline.
        if discarded:
            summary = {"type": "bridge.event_truncated", "bytes": discarded + len(line)}
            return json.dumps(summary).encode("ascii") + b"\n"
        return line


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(value)
    tmp.replace(path)


def _is_native_compaction_request(payload: dict[str, Any]) -> bool:
    items = payload.get("input")
    if not isinstance(items, list) or not items:
        return False
    for item in reversed(items[-3:]):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        content = item.get("content")
        if isinstance(content, str) and "CONTEXT CHECKPOINT COMPACTION" in content:
            return True
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and "CONTEXT CHECKPOINT COMPACTION" in str(part.get("text") or ""):
                    return True
    return False


def _extract_response_from_sse(raw_sse: bytes) -> dict[str, Any] | None:
    text = raw_sse.decode("utf-8", errors="replace")
    terminal: dict[str, Any] | None = None
    for line in text.split("\n"):
        s = line.strip()
        if not s.startswith("data:"):
            continue
        data_str = s[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            ev = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict) and ev.get("type") in {
            "response.completed",
            "response.incomplete",
            "response.failed",
        }:
            resp = ev.get("response")
            if isinstance(resp, dict):
                terminal = resp
    return terminal


def _summarize_response_output(resp_obj: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]], str]:
    texts: list[str] = []
    thoughts: list[str] = []
    calls: list[dict[str, Any]] = []
    for item in resp_obj.get("output") or []:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        elif itype == "reasoning":
            for part in (item.get("content") or []) + (item.get("summary") or []):
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    thoughts.append(part["text"])
        elif itype in {"function_call", "custom_tool_call"}:
            raw_args = item.get("arguments", item.get("input", "{}"))
            parsed_args: Any = raw_args
            if isinstance(raw_args, str):
                with contextlib.suppress(json.JSONDecodeError):
                    parsed_args = json.loads(raw_args)
            calls.append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "name": item.get("name"),
                    "args": parsed_args,
                }
            )
    status = str(resp_obj.get("status") or "completed")
    return "\n".join(texts), "\n".join(thoughts), calls, status


class CodexBridge:
    def __init__(
        self,
        policy: Any,
        llm: dict[str, Any],
        effective_settings: dict[str, Any],
        runtime_info: dict[str, Any],
        out: Path,
        trial: Path,
    ) -> None:
        self.policy = policy
        self.llm = llm
        self.settings = effective_settings
        self.runtime_info = runtime_info
        self.out = out
        self.trial = trial
        self.token = secrets.token_urlsafe(32)
        self.call_count = 0
        self.backoff = UpstreamBackoff(trial)
        self.compaction_calls = 0
        self.servers: list[asyncio.AbstractServer] = []
        self.connections: set[asyncio.Task[Any]] = set()
        self.rpc_root: Path | None = None
        self.http_client: httpx.AsyncClient | None = None
        self.started = False
        self.closing = False
        self.trace = trial / "agent" / "trajectories" / "react_agent.jsonl"
        self._call_lock = asyncio.Lock()

    def event(self, payload: dict[str, Any]) -> None:
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        with self.trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**payload, "ts": time.time()}, ensure_ascii=False) + "\n")

    def status(self) -> dict[str, Any]:
        return {
            "model_calls": self.call_count,
            "compaction_calls": self.compaction_calls,
            "search_remaining": self.policy.search_remaining,
            "fetch_remaining": self.policy.fetch_remaining,
            "tool_events": len(self.policy.trace),
        }

    async def __aenter__(self) -> CodexBridge:
        allow = {"web_search", "web_fetch", "read_source", "find_in_source"}
        self.tools = {t.name: t for t in self.policy.bind([]) if t.name in allow}
        if set(self.tools) != allow:
            raise RuntimeError("Codex CLI baseline requires the four report research tools")
        self.schemas = [t.to_openai_schema() for t in self.tools.values()]

        self.rpc_root = Path(tempfile.mkdtemp(prefix="codex-rpc-"))
        public = self.rpc_root / "public"
        cli = self.rpc_root / "cli"
        runner = self.rpc_root / "runner"
        public.mkdir(mode=0o700)
        cli.mkdir(mode=0o755)
        runner.mkdir(mode=0o755)

        research_client = Path(__file__).resolve().parents[1] / "clm" / "research.py"
        shutil.copy2(research_client, cli / "research.py")
        shutil.copy2(Path(__file__).with_name("sandbox_entry.py"), runner / "sandbox_entry.py")

        try:
            self.http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=30.0, read=610.0, write=60.0, pool=30.0),
                trust_env=False,
            )
            self.servers.append(
                await asyncio.start_unix_server(
                    lambda r, w: self._rpc_client(r, w, self.tool_request),
                    path=str(public / "tools.sock"),
                    limit=16 * 1024 * 1024,
                )
            )
            self.servers.append(
                await asyncio.start_unix_server(
                    self._llm_proxy,
                    path=str(public / "llm.sock"),
                    limit=256 * 1024,
                )
            )
            return self
        except BaseException:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, *_: Any) -> None:
        self.closing = True
        for server in self.servers:
            server.close()
        for task in tuple(self.connections):
            task.cancel()
        if self.connections:
            await asyncio.gather(*tuple(self.connections), return_exceptions=True)
        for server in self.servers:
            await server.wait_closed()
        if self.http_client is not None:
            await self.http_client.aclose()
            self.http_client = None
        if self.rpc_root is not None:
            shutil.rmtree(self.rpc_root, ignore_errors=True)
            self.rpc_root = None

    async def tool_request(self, request: dict[str, Any]) -> Any:
        name = request.get("name")
        if name == "help":
            return self.schemas
        if name not in self.tools or not isinstance(request.get("args", {}), dict):
            raise ValueError("Only the four documented research tools are available")
        result = await self.tools[name].ainvoke(request.get("args", {}))
        save(self.out / "tool_status.json", self.status())
        return result

    async def _rpc_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        handler: Any,
    ) -> None:
        if self.closing:
            writer.close()
            return
        task = asyncio.current_task()
        assert task is not None
        self.connections.add(task)
        try:
            try:
                raw_line = await asyncio.wait_for(reader.readline(), 180)
                request = json.loads(raw_line)
                reply = {"ok": True, "result": await handler(request)}
            except Exception as exc:
                reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            writer.write(json.dumps(reply, ensure_ascii=False, default=str).encode("utf-8") + b"\n")
            with contextlib.suppress(ConnectionError):
                await writer.drain()
        finally:
            writer.close()
            self.connections.discard(task)

    def _prepare_payload(self, incoming: dict[str, Any]) -> dict[str, Any]:
        expected_model = self.settings["model"]
        if incoming.get("model") != expected_model:
            raise ValueError(f"Unexpected model {incoming.get('model')!r} (expected {expected_model!r})")
        payload = dict(incoming)
        payload["max_output_tokens"] = int(self.settings["max_output_tokens"])
        if self.llm.get("temperature") is not None:
            payload["temperature"] = self.llm["temperature"]
        if self.llm.get("top_p") is not None:
            payload["top_p"] = self.llm["top_p"]

        reasoning = dict(payload.get("reasoning") or {})
        reasoning["effort"] = self.settings["reasoning_effort"]
        if self.settings.get("reasoning_summary"):
            reasoning.setdefault("summary", self.settings["reasoning_summary"])
        payload["reasoning"] = reasoning

        if isinstance(payload.get("tools"), list):
            payload["tools"] = [
                t
                for t in payload["tools"]
                if not (isinstance(t, dict) and t.get("type") in {"web_search", "web_search_preview"})
            ]
        return payload

    def _upstream_responses_url(self) -> str:
        base = str(self.llm["base_url"]).rstrip("/")
        for suffix in ("/chat/completions", "/responses", "/v1"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
        return base + "/v1/responses"

    async def _read_http_body(self, reader: asyncio.StreamReader, fields: dict[str, str]) -> bytes:
        if "chunked" in fields.get("transfer-encoding", "").lower():
            buf = bytearray()
            while True:
                line = await asyncio.wait_for(reader.readuntil(b"\r\n"), 30)
                size = int(line.split(b";", 1)[0].strip(), 16)
                if size == 0:
                    await asyncio.wait_for(reader.readuntil(b"\r\n"), 30)
                    break
                if len(buf) + size > 32 * 1024 * 1024:
                    raise ValueError("Chunked request body exceeds 32MB limit")
                buf.extend(await asyncio.wait_for(reader.readexactly(size), 60))
                await asyncio.wait_for(reader.readexactly(2), 30)
            return bytes(buf)
        length = int(fields.get("content-length", "0"))
        if not 0 < length <= 32 * 1024 * 1024:
            raise ValueError(f"Invalid request Content-Length: {length}")
        return await asyncio.wait_for(reader.readexactly(length), 60)

    async def _llm_proxy(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.closing:
            writer.close()
            return
        task = asyncio.current_task()
        assert task is not None
        self.connections.add(task)
        headers_sent = False
        turn_dir: Path | None = None
        started = time.time()
        try:
            raw_headers = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)).decode("latin1")
            first, *rest = raw_headers.rstrip("\r\n").split("\r\n")
            parts = first.split()
            if len(parts) < 2:
                raise ValueError("Malformed HTTP request line")
            method, path = parts[0].upper(), parts[1].split("?", 1)[0]
            fields = {
                k.strip().lower(): v.strip()
                for k, v in (line.split(":", 1) for line in rest if ":" in line)
            }
            if not secrets.compare_digest(fields.get("authorization", ""), "Bearer " + self.token):
                err = json.dumps({"error": {"message": "Unauthorized", "type": "auth_error"}}).encode()
                writer.write(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(err)}\r\nConnection: close\r\n\r\n".encode()
                    + err
                )
                await writer.drain()
                return

            if method == "GET" and path in {"/v1/models", "/models"}:
                body = json.dumps(
                    {"object": "list", "data": [{"id": self.settings["model"], "object": "model"}]}
                ).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return

            if method != "POST" or path not in {"/v1/responses", "/responses"}:
                err = json.dumps(
                    {"error": {"message": f"Unsupported route: {method} {path}", "type": "unsupported_route"}}
                ).encode()
                writer.write(
                    b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(err)}\r\nConnection: close\r\n\r\n".encode()
                    + err
                )
                await writer.drain()
                return

            raw_req = await self._read_http_body(reader, fields)
            incoming = json.loads(raw_req)
            is_compaction = _is_native_compaction_request(incoming)

            async with self._call_lock:
                if not is_compaction and self.call_count >= int(self.settings["lm_call_cap"]):
                    err = json.dumps(
                        {"error": {"message": "Configured model call cap exhausted", "type": "call_cap_exceeded"}}
                    ).encode()
                    writer.write(
                        b"HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\n"
                        + f"Content-Length: {len(err)}\r\nConnection: close\r\n\r\n".encode()
                        + err
                    )
                    await writer.drain()
                    return
                if is_compaction:
                    self.compaction_calls += 1
                    seq_idx = self.call_count + self.compaction_calls
                else:
                    self.call_count += 1
                    seq_idx = self.call_count + self.compaction_calls
                call_idx = self.call_count

            payload = self._prepare_payload(incoming)
            out_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

            turn_dir = self.out / "turns" / f"{seq_idx:04d}"
            turn_dir.mkdir(parents=True, exist_ok=True)
            save_bytes(turn_dir / "input.json", out_body)
            if not self.started:
                self.started = True
                self.event(
                    {
                        "t": "start",
                        "task_id": self.policy.task.task_id,
                        "role_id": "codex_cli",
                        "model_name": self.settings["model"],
                        "user_message": self.policy.task.question,
                        "tool_names": ["bash"],
                    }
                )

            upstream_headers = {
                "Content-Type": "application/json",
                "Accept-Encoding": "identity",
                "Accept": "text/event-stream" if payload.get("stream") else "application/json",
            }
            api_key = (
                self.llm.get("api_key")
                or os.getenv("GREATROUTER_OPENAI_API_KEY")
                or os.getenv("LITELLM_OPENAI_API_KEY")
                or os.getenv("OPENAI_API_KEY")
            )
            if api_key:
                upstream_headers["Authorization"] = f"Bearer {api_key}"

            assert self.http_client is not None
            url = self._upstream_responses_url()
            await self.backoff.wait()
            async with self.http_client.stream("POST", url, content=out_body, headers=upstream_headers) as resp:
                status_code = resp.status_code
                ct = resp.headers.get("content-type", "application/json")
                is_sse = status_code == 200 and ("text/event-stream" in ct.lower() or bool(payload.get("stream")))
                if not is_sse:
                    self.backoff.observe(status_code == 429, resp.headers.get("retry-after"))
                    raw_resp = await resp.aread()
                    save_bytes(turn_dir / "output.json", raw_resp)
                    save(
                        turn_dir / "timing.json",
                        {
                            "seconds": round(time.time() - started, 3),
                            "http_status": status_code,
                            "is_compaction": is_compaction,
                        },
                    )
                    if status_code == 200:
                        with contextlib.suppress(json.JSONDecodeError):
                            resp_obj = json.loads(raw_resp)
                            self._record_turn_event(
                                resp_obj, call_idx=call_idx, is_compaction=is_compaction, headers=resp.headers
                            )
                    writer.write(
                        f"HTTP/1.1 {status_code} Response\r\nContent-Type: {ct}\r\n"
                        f"Content-Length: {len(raw_resp)}\r\nConnection: close\r\n\r\n".encode("latin1")
                        + raw_resp
                    )
                    headers_sent = True
                    await writer.drain()
                    return

                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\nCache-Control: no-store\r\n"
                    b"Connection: close\r\n\r\n"
                )
                headers_sent = True
                await writer.drain()

                captured = bytearray()
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if len(captured) + len(chunk) <= 32 * 1024 * 1024:
                        captured.extend(chunk)
                    frame = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                    writer.write(frame)
                    await writer.drain()
                writer.write(b"0\r\n\r\n")
                await writer.drain()

                raw_sse = bytes(captured)
                save_bytes(turn_dir / "output.sse", raw_sse)
                resp_obj = _extract_response_from_sse(raw_sse)
                # GreatRouter can end an HTTP 200 stream with an error event.
                # Leave reconnects and the model call cap under CLI control.
                self.backoff.observe(
                    resp_obj is None and b"GR_UPSTREAM_STREAM_ERROR" in raw_sse,
                    resp.headers.get("retry-after"),
                )
                if resp_obj is not None:
                    save(turn_dir / "output.json", resp_obj)
                    self._record_turn_event(
                        resp_obj, call_idx=call_idx, is_compaction=is_compaction, headers=resp.headers
                    )
                save(
                    turn_dir / "timing.json",
                    {
                        "seconds": round(time.time() - started, 3),
                        "http_status": 200,
                        "is_compaction": is_compaction,
                    },
                )
        except Exception as exc:
            if turn_dir is not None:
                save(turn_dir / "proxy_error.json", {"error": f"{type(exc).__name__}: {exc}"})
            if not headers_sent:
                err_payload = json.dumps(
                    {"error": {"message": type(exc).__name__, "type": "codex_proxy_error"}}
                ).encode()
                with contextlib.suppress(ConnectionError):
                    writer.write(
                        b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\n"
                        + f"Content-Length: {len(err_payload)}\r\nConnection: close\r\n\r\n".encode()
                        + err_payload
                    )
                    await writer.drain()
        finally:
            writer.close()
            self.connections.discard(task)

    def _record_turn_event(
        self, resp_obj: dict[str, Any], *, call_idx: int, is_compaction: bool,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        from bcg.core.billing import response_cost

        raw_usage = resp_obj.get("usage")
        usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
        charge = response_cost(headers, usage)
        if charge is not None:
            usage["cost"] = charge
        else:
            usage.pop("cost", None)
        if is_compaction:
            self.event(
                {
                    "t": "benchmark_summary",
                    "turn": call_idx,
                    "kind": "codex_native_compaction",
                    "usage": usage,
                }
            )
            return
        content, thinking, calls, status = _summarize_response_output(resp_obj)
        self.event(
            {
                "t": "llm",
                "turn": call_idx,
                "content": content,
                "thinking": thinking,
                "tool_calls": calls,
                "usage": usage,
                "finish_reason": status,
            }
        )

    def _build_bwrap_command(self) -> list[str]:
        from plugins.tools._sandbox import _BWRAP_PATH, _bwrap_base_args, bwrap_available

        if not bwrap_available() or _BWRAP_PATH is None:
            raise RuntimeError("bubblewrap (bwrap) with user namespaces is required for Codex CLI sandbox")
        assert self.rpc_root is not None

        workspace = self.policy.workspace.resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        sources_root = self.policy.sources.root.resolve()
        sources_root.mkdir(parents=True, exist_ok=True)
        codex_home = (self.out / "home").resolve()
        codex_home.mkdir(parents=True, exist_ok=True)
        bin_dir = Path(self.runtime_info["bin_dir"]).resolve()

        base_args = _bwrap_base_args(strict_isolation=True)
        return [
            _BWRAP_PATH,
            *base_args,
            "--dir",
            "/workspace",
            "--bind",
            str(workspace),
            "/workspace",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/codex-home",
            "--bind",
            str(codex_home),
            "/codex-home",
            "--dir",
            "/opt/codex",
            "--ro-bind",
            str(bin_dir),
            "/opt/codex",
            "--dir",
            "/tools",
            "--ro-bind",
            str(self.rpc_root / "cli"),
            "/tools",
            "--dir",
            "/sources",
            "--ro-bind",
            str(sources_root),
            "/sources",
            "--dir",
            "/codex-runner",
            "--ro-bind",
            str(self.rpc_root / "runner"),
            "/codex-runner",
            "--dir",
            "/research-rpc",
            "--bind",
            str(self.rpc_root / "public"),
            "/research-rpc",
            "--chdir",
            "/workspace",
            "--",
            sys.executable,
            "/codex-runner/sandbox_entry.py",
        ]

    async def run_sandboxed_codex(self, prompt: str, *, timeout_s: int = 3570) -> dict[str, Any]:
        assert self.rpc_root is not None
        runner_dir = self.rpc_root / "runner"
        save(
            runner_dir / "boot.json",
            {
                "token": self.token,
                "model": self.settings["model"],
                "reasoning_effort": self.settings["reasoning_effort"],
                "reasoning_summary": self.settings["reasoning_summary"],
                "model_context_window": self.settings["model_context_window"],
                "model_auto_compact_token_limit": self.settings["model_auto_compact_token_limit"],
            },
        )
        (runner_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        argv = self._build_bwrap_command()
        py_bin = str(Path(sys.executable).resolve().parent)
        clean_env = {
            "PATH": f"{py_bin}:/opt/codex:/usr/local/bin:/usr/bin:/bin",
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
            "TERM": "dumb",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }

        events_path = self.out / "events.jsonl"
        log_path = self.out / "run.log"
        started_wall = time.monotonic()
        timed_out = False
        command_exec_count = 0

        with events_path.open("w", encoding="utf-8") as events_fp, log_path.open("w", encoding="utf-8") as log_fp:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                limit=_EVENT_LINE_LIMIT,
                stderr=log_fp,
                env=clean_env,
                start_new_session=True,
            )

            def _record_event(line: bytes) -> None:
                nonlocal command_exec_count
                decoded = line.decode("utf-8", errors="replace")
                events_fp.write(decoded)
                events_fp.flush()
                try:
                    ev = json.loads(decoded)
                except (ValueError, RecursionError):
                    return
                if not isinstance(ev, dict) or ev.get("type") != "item.completed":
                    return
                item = ev.get("item")
                if not isinstance(item, dict) or item.get("type") != "command_execution":
                    return
                command_exec_count += 1
                self.event(
                    {
                        "t": "tool",
                        "turn": self.call_count,
                        "name": "bash",
                        "args": {"command": item.get("command", "")},
                        "result": str(item.get("aggregated_output") or "")[:20000],
                        "exit_code": item.get("exit_code"),
                    }
                )

            async def _drain_events() -> None:
                assert proc.stdout is not None
                while line := await _read_event_line(proc.stdout):
                    try:
                        _record_event(line)
                    except Exception:
                        # A recorder failure must not leave the child blocked on stdout.
                        while await proc.stdout.read(64 * 1024):
                            pass
                        raise

            drain_task = asyncio.create_task(_drain_events())
            loop, parent = asyncio.get_running_loop(), asyncio.current_task()
            old_sig = signal.getsignal(signal.SIGTERM)
            if parent is not None:
                with contextlib.suppress(NotImplementedError, RuntimeError):
                    loop.add_signal_handler(signal.SIGTERM, parent.cancel)
            try:
                await asyncio.wait_for(proc.wait(), timeout=timeout_s)
            except TimeoutError:
                timed_out = True
            finally:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(proc.wait(), 3)
                    except TimeoutError:
                        with contextlib.suppress(ProcessLookupError, PermissionError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        await proc.wait()
                try:
                    await asyncio.wait_for(drain_task, 2)
                finally:
                    with contextlib.suppress(NotImplementedError, RuntimeError):
                        loop.remove_signal_handler(signal.SIGTERM)
                        signal.signal(signal.SIGTERM, old_sig)

        return {
            "status": "timeout" if timed_out else ("completed" if proc.returncode == 0 else "codex_error"),
            "error": "timeout" if timed_out else (None if proc.returncode == 0 else f"codex_exit_{proc.returncode}"),
            "return_code": proc.returncode,
            "duration_seconds": round(time.monotonic() - started_wall, 3),
            "model_calls": self.call_count,
            "compaction_calls": self.compaction_calls,
            "command_executions": command_exec_count,
            **self.status(),
        }
