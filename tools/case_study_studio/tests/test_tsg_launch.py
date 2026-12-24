"""Studio launch & worker tests for TSG organizer option and independent TSG model selection."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import dotenv
import httpx
import pytest
import yaml

from tools.case_study_studio import run_job, run_version
from tools.case_study_studio.control import APIError
from tools.case_study_studio.tests.test_control import build_fixture, request_config, write


def test_tsg_model_selection_and_concurrency_limits(tmp_path: Path) -> None:
    control = build_fixture(tmp_path)
    user = control.register("tsg-tester")["user"]
    settings = control.settings()
    assert settings["default_context_mode"] == "bcg_compaction"
    assert settings["task_state_organizer_supported"] is True
    assert settings["default_tsg_profile"] == "gpt6-luna"
    assert [p["id"] for p in settings["tsg_profiles"]] == ["gpt6-luna", "gpt6-sol", "qwen35-9b"]
    assert all("api_key_env" not in p and "base_url" not in p for p in settings["tsg_profiles"])

    # Prefix runs share the graph model unless a dedicated organizer is selected.
    base = control.create_run(request_config(profile="gpt6-luna", graph_profile="gpt6-luna", workers=2), user)
    assert base["compaction_route"] == "prefix_graph"
    assert base["task_state_organizer"] is True and base["tsg"] == base["graph"]
    assert base["tsg_interval_turns"] is None
    assert base["max_turns"] == 200 and base["timeout"] == 3600

    # External CLI run with organizer enabled in graph.yaml is detected automatically.
    cli_dir = control.results / "cli-tsg-organized"
    write(cli_dir, "batch.json", {"agent": "Qwen3.5-9B", "graph": "gpt-6-luna", "mode": "bcg_compaction", "started_at": "2026-11-24T06:00:00Z"})
    write(cli_dir, "drb2/run.json", {"task_ids": ["2"], "task_state_enabled": True})
    write(
        cli_dir,
        "graph.yaml",
        yaml.safe_dump({
            "pipeline": {"task_state": {"enabled": True, "organizer": {"enabled": True, "interval_turns": 4, "model": "Qwen3.5-9B"}}},
            "models": {"graph": {"model": "gpt-6-luna"}},
        }),
    )
    cli_runs = control.list_runs(user)
    cli_item = next(r for r in cli_runs if r["title"].startswith("Qwen3.5-9B · Deep Research"))
    assert cli_item["task_state_organizer"] is True
    assert cli_item["tsg"] == "Qwen3.5-9B"
    assert cli_item["tsg_interval_turns"] == 4

    # Remote Agent + Remote BCG + Remote TSG can use both global task slots.
    remote_tsg = control.create_run(
        request_config(
            profile="gpt6-luna",
            graph_profile="gpt6-luna",
            task_state_organizer=True,
            tsg_profile="gpt6-luna",
            workers=2,
        ),
        user,
    )
    assert remote_tsg["task_state_organizer"] is True
    assert remote_tsg["tsg"] == "gpt-6-luna" and remote_tsg["graph"] == "gpt-6-luna"

    # Remote Agent + Remote BCG + Local Qwen TSG clamps max_workers to 1!
    with pytest.raises(APIError, match="1–1"):
        control.create_run(
            request_config(
                profile="gpt6-luna",
                graph_profile="gpt6-luna",
                task_state_organizer=True,
                tsg_profile="qwen35-9b",
                workers=2,
            ),
            user,
        )
    local_tsg = control.create_run(
        request_config(
            profile="gpt6-luna",
            graph_profile="gpt6-luna",
            task_state_organizer=True,
            tsg_profile="qwen35-9b",
            workers=1,
            mode="bcg_compaction",
        ),
        user,
    )
    assert local_tsg["task_state_organizer"] is True
    assert local_tsg["tsg"] == "Qwen3.5-9B" and local_tsg["graph"] == "gpt-6-luna"

    # Invalid combinations rejected cleanly.
    for bad in (
        {"mode": "default", "task_state_organizer": True},
        {"graph_classification": "decision_model", "task_state_organizer": True},
        {"task_state_organizer": True, "tsg_profile": "unknown-model"},
        {"task_state_organizer": "yes"},
    ):
        with pytest.raises(APIError):
            control.create_run(request_config(**bad), user)


@pytest.mark.parametrize("tsg_profile", ["gpt6-luna", "gpt6-sol", "qwen35-9b"])
def test_run_job_writes_tsg_organizer_config_and_probes_vllm_when_local_tsg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tsg_profile: str,
) -> None:
    root = tmp_path / "agent"
    control = build_fixture(root)
    user = control.register("tsg-worker")["user"]
    write(root, "bcg/construct/unified/graph_builder.py", "# offline Graph source fixture\n")
    agent_profile = "gpt6-sol" if tsg_profile == "gpt6-sol" else "gpt6-luna"
    run = control.create_run(
        request_config(
            profile=agent_profile,
            graph_profile=agent_profile,
            mode="bcg_compaction",
            task_state_organizer=True,
            tsg_profile=tsg_profile,
            workers=1,
        ),
        user,
    )
    directory = control.directory(control.row(run["id"]))
    directory.mkdir(parents=True)

    monkeypatch.setattr(sys, "argv", ["run_job.py", "--root", str(root), "--state", str(control.state), "--run-id", str(run["id"])])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.chdir(root)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(run_job.signal, "signal", lambda *_: None)
    monkeypatch.setattr(run_job, "local_graph_port", lambda: 18765)
    monkeypatch.setattr(run_version, "git_metadata", lambda *_: {
        "commit": "a" * 40, "branch": "offline-fixture", "dirty": False, "repository_url": None,
    })
    monkeypatch.setattr(dotenv, "dotenv_values", lambda p: (
        {} if p == root / ".env" else {"LITELLM_OPENAI_API_KEY": "test-key", "SERPER_API_KEY": "test-serper"}
    ))

    model_checks: list[str] = []

    def spawn(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        is_graph = "bcg.apps.online_server" in cmd
        proc = SimpleNamespace(pid=91000, stopped=False, returncode=None if is_graph else 0)
        proc.poll = lambda: 0 if proc.stopped or not is_graph else None
        if not is_graph:
            write(directory, "drb2/summary.json", {"status_counts": {"completed": 1}, "rubric": {"complete": True}})
        return proc

    def health(*args: object, **kwargs: object) -> SimpleNamespace:
        url = str(args[0])
        if url.endswith("/models"):
            model_checks.append(url)
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {"data": [{"id": "Qwen3.5-9B", "max_model_len": 65536}]},
            )
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(run_job, "stop_tree", lambda proc: setattr(proc, "stopped", True) if proc else None)
    monkeypatch.setattr(httpx, "get", health)

    run_job.main()
    row = control.row(run["id"])
    assert row["status"] == "finished"
    graph_yaml = yaml.safe_load((directory / "graph.yaml").read_text())
    org = graph_yaml["pipeline"]["task_state"]["organizer"]
    assert org["enabled"] is True and org["min_turns"] == 4 and org["interval_turns"] == 4
    expected_model = control.graph_profiles()[tsg_profile]["model"]
    agent_model = "gpt-6-sol" if agent_profile == "gpt6-sol" else "gpt-6-luna"
    agent_llm = yaml.safe_load((directory / "agent.yaml").read_text())["llm"]
    assert agent_llm["model"] == graph_yaml["models"]["graph"]["model"] == agent_model
    assert agent_llm["protocol"] == "responses" and agent_llm["effort"] == "low"
    assert graph_yaml["models"]["graph"]["reasoning_effort"] == "none"
    assert control.detail(run["id"])["judge"]["model"] == "gpt-5.5"
    assert org["model"] == expected_model
    assert control.detail(run["id"])["tsg"] == expected_model
    assert control.detail(run["id"])["task_state_organizer"] is True
    if tsg_profile == "qwen35-9b":
        assert model_checks == ["http://127.0.0.1:8001/v1/models"]
        assert os.environ["BCG_LOCAL_GRAPH_API_KEY"] == "EMPTY"
    else:
        assert model_checks == []
