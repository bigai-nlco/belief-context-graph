"""Credential-free launcher mounted read-only inside the strict Codex CLI bwrap sandbox."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
from pathlib import Path


def _pump(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            chunk = src.recv(65536)
            if not chunk:
                break
            dst.sendall(chunk)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _serve(listener: socket.socket, sock_path: str) -> None:
    while True:
        try:
            client, _ = listener.accept()
        except OSError:
            break
        try:
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            upstream.connect(sock_path)
        except OSError:
            client.close()
            continue
        threading.Thread(target=_pump, args=(client, upstream), daemon=True).start()
        threading.Thread(target=_pump, args=(upstream, client), daemon=True).start()


def build_codex_config_toml(cfg: dict, port: int) -> str:
    lines = [
        f'model = {json.dumps(cfg["model"])}',
        'model_provider = "bench_proxy"',
        f'model_reasoning_effort = {json.dumps(cfg["reasoning_effort"])}',
        f'model_reasoning_summary = {json.dumps(cfg["reasoning_summary"])}',
        f'model_context_window = {int(cfg["model_context_window"])}',
    ]
    if cfg.get("model_auto_compact_token_limit") is not None:
        lines.append(f'model_auto_compact_token_limit = {int(cfg["model_auto_compact_token_limit"])}')
    lines.extend(
        [
            'web_search = "disabled"',
            "",
            "[features]",
            "enable_request_compression = false",
            "",
            "[agents]",
            "enabled = false",
            "",
            "[model_providers.bench_proxy]",
            'name = "Benchmark Proxy"',
            f'base_url = "http://127.0.0.1:{port}/v1"',
            'wire_api = "responses"',
            "requires_openai_auth = true",
            "supports_websockets = false",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    cfg = json.loads(Path("/codex-runner/boot.json").read_text(encoding="utf-8"))
    codex_home = Path("/codex-home")
    codex_home.mkdir(parents=True, exist_ok=True)

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.listen(128)
    threading.Thread(target=_serve, args=(listener, "/research-rpc/llm.sock"), daemon=True).start()

    token = cfg["token"]
    (codex_home / "auth.json").write_text(
        json.dumps({"OPENAI_API_KEY": token}) + "\n",
        encoding="utf-8",
    )
    (codex_home / "config.toml").write_text(
        build_codex_config_toml(cfg, port),
        encoding="utf-8",
    )

    prompt = Path("/codex-runner/prompt.txt").read_text(encoding="utf-8")
    env = dict(os.environ)
    env["HOME"] = "/workspace"
    env["CODEX_HOME"] = "/codex-home"
    env["OPENAI_API_KEY"] = token
    proc = subprocess.run(
        [
            "/opt/codex/codex",
            "exec",
            "--strict-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--dangerously-bypass-approvals-and-sandbox",
            "--json",
            "-C",
            "/workspace",
            "-o",
            "/codex-home/last_message.txt",
            prompt,
        ],
        env=env,
        stdin=subprocess.DEVNULL,
    )
    listener.close()
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
