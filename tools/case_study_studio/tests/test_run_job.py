"""Worker integration with fake processes/network; never starts a model."""
from __future__ import annotations

import json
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
from tools.case_study_studio.tests.test_control import build_fixture, request_config, write


@pytest.mark.parametrize("mode", ["success", "bad_preflight", "cancel", "missing_key", "legacy_benchmark",
                                 "judge_error", "judge_partial", "judge_cancel", "legacy_no_judge", "default", "simple_default", "benchmark_default", "quest", "task_state",
                                 "qwen_graph", "both_qwen", "qwen_agent_remote_graph_two", "qwen_default_two", "qwen_unavailable", "qwen_old_context",
                                 "legacy_graph_profile", "legacy_qwen_workers", "clm", "bcg_compaction", "compaction_all",
                                 "compaction_ts_filter", "compaction_all_ts_filter"])
def test_worker_launch_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    root = tmp_path / "agent"
    control = build_fixture(root)
    user = control.register("operator")["user"]
    context_mode = mode if mode in ("default", "simple_default", "benchmark_default", "quest", "bcg_compaction", "clm") else "bcg"
    if mode == "qwen_default_two":
        context_mode = "default"
    if mode in {"compaction_all", "compaction_ts_filter", "compaction_all_ts_filter"}:
        context_mode = "bcg_compaction"
    compaction_turns = "all" if mode in {"compaction_all", "compaction_all_ts_filter"} else 5
    compaction_ts_filter = mode in {"compaction_ts_filter", "compaction_all_ts_filter"}
    if mode == "clm":
        from benchmarks.public.reports import clm

        monkeypatch.delenv("AGENT_COMPACTION_TRIGGER_RATIO", raising=False)
        monkeypatch.setattr(clm, "installation", lambda: {"available": True, "reason": ""})
        monkeypatch.setattr(clm, "provenance", lambda: {"commit": "b" * 40, "harness_sha256": "c" * 64})
    local_graph = mode in {"qwen_graph", "both_qwen", "qwen_unavailable", "qwen_old_context", "legacy_qwen_workers"}
    local_agent = mode in {"both_qwen", "qwen_agent_remote_graph_two", "qwen_default_two"}
    workers = 2 if mode in {"qwen_agent_remote_graph_two", "qwen_default_two"} else 1
    if mode in {"benchmark_default", "bcg_compaction"}:
        workers = 6
    task_ids = ["2", "5", "8", "9", "23", "27"][:workers]
    effort = {"benchmark_default": "high", "bcg_compaction": "medium", "clm": "none", "both_qwen": "off"}.get(mode)
    expected_effort = effort or ("on" if local_agent else "low")
    custom_judge = mode == "qwen_default_two"
    judge_model, judge_effort = ("gpt-6-luna", "high") if custom_judge else ("gpt-5.5", "medium")
    run = control.create_run(request_config(profile="qwen35-9b" if local_agent else "gpt6-luna",
        **({"judge_profile": judge_model} if custom_judge else {}),
        **({"agent_reasoning_effort": effort} if effort else {}),
        **({"context_window": 65536} if mode in {"clm", "quest", "benchmark_default", "compaction_all"} else {}),
        workers=workers, tasks={"drb2": task_ids},
        graph_profile="qwen35-9b" if local_graph or context_mode == "default" else "gpt6-luna",
        mode=context_mode, task_state=mode == "task_state", compaction_turns=compaction_turns,
        **({"compaction_task_state_filter": True, "compaction_task_state_hops": 3} if compaction_ts_filter else {}),
        graph_classification="graph_model"), user)
    if context_mode in {"default", "simple_default", "benchmark_default", "quest", "clm"}:
        # Default must work without the construction profile or Graph dependencies.
        (root / "tools/case_study_studio/profiles/graph.yaml").unlink()
    else:
        write(root, "bcg/construct/unified/graph_builder.py", "# offline Graph source fixture\n")
    directory = control.directory(control.row(run["id"]))
    directory.mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", ["run_job.py", "--root", str(root), "--state", str(control.state), "--run-id", str(run["id"])])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.chdir(root)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(run_job.signal, "signal", lambda *_: None)
    monkeypatch.setattr(run_job, "local_graph_port", lambda: 18765)
    monkeypatch.setattr(run_version, "git_metadata", lambda *_: {
        "commit": "a" * 40, "branch": "offline-fixture", "dirty": True, "repository_url": None})
    def dotenv_fixture(path: Path) -> dict:
        if mode == "missing_key":
            return {}
        if path == root / ".env":
            return {"LITELLM_OPENAI_API_KEY": None, "JUDGE_API_KEY": ""}
        return {"LITELLM_OPENAI_API_KEY": "test-key-not-real", "SERPER_API_KEY": "test-serper-not-real"}

    monkeypatch.setattr(dotenv, "dotenv_values", dotenv_fixture)
    preflights, children, stopped, model_checks = [], [], [], []

    def preflight(cmd: list, **kwargs: object) -> SimpleNamespace:
        assert json.loads((directory / "batch.json").read_text())["code_version"]["commit"] == "a" * 40
        preflights.append(cmd)
        assert cmd[-1] == "--dry-run"
        assert cmd[cmd.index("--task-ids") + 1] == "drb2:" + ",".join(task_ids)
        assert cmd[cmd.index("--search-calls") + 1] == "50"
        assert cmd[cmd.index("--fetch-calls") + 1] == "50"
        assert cmd[cmd.index("--pipeline") + 1] == ("clm" if mode == "clm" else "stateful-react-agent")
        return SimpleNamespace(returncode=1 if mode == "bad_preflight" else 0)

    def spawn(cmd: list, **kwargs: object) -> SimpleNamespace:
        graph = "bcg.apps.online_server" in cmd
        judge = "judge" in cmd
        if graph:
            assert cmd[:4] == [sys.executable, "-u", "-m", "bcg.apps.online_server"]
            assert kwargs["cwd"] == root
            assert "belief-context-graph-gpt56-luna" not in " ".join(cmd)
        proc = SimpleNamespace(pid=90000 + len(children), stopped=False, returncode=None if graph else 0)
        proc.poll = lambda: 0 if proc.stopped or not graph else None
        children.append((cmd, proc))
        if judge:
            handoff = json.loads((directory / "batch.json").read_text())
            assert handoff["phase"] == "reports"
            assert cmd[cmd.index("--follow-pid") + 1] == str(children[-2][1].pid)
            assert "BCG_STUDIO_TASK_SLOT_DB" not in kwargs["env"]  # remote Judge
            if context_mode not in {"default", "simple_default", "benchmark_default", "quest", "clm"}:
                assert not children[0][1].stopped  # Generation hasn't handed off its graph yet.
            assert cmd[cmd.index("--out") + 1] == str(directory / "drb2")
            assert "--force" not in cmd
            assert cmd[cmd.index("--workers") + 1] == "10"
            assert kwargs["env"]["JUDGE_MODEL"] == judge_model
            assert kwargs["env"]["DRB2_JUDGE_REASONING_EFFORT"] == judge_effort
            assert os.environ["JUDGE_API_KEY"] == "test-key-not-real"
            assert os.environ["JUDGE_BASE_URL"] == "https://litellm.mybigai.ac.cn/"
            if mode == "judge_error":
                proc.returncode = 2
            elif mode == "judge_cancel":
                proc.returncode = None
                def cancel_during_drain() -> int | None:
                    if not proc.stopped:
                        control.cancel_run(run["id"], user)
                    return 0 if proc.stopped else None
                proc.poll = cancel_during_drain
            else:
                write(directory, "drb2/summary.json", {"status_counts": {"completed": len(task_ids)},
                    "rubric": {"complete": mode != "judge_partial"}})
        elif not graph:
            assert cmd[cmd.index("--workers") + 1] == str(workers)
            write(directory, "drb2/summary.json", {"status_counts": {"completed": len(task_ids)}})
        return proc

    def stop(proc: SimpleNamespace | None) -> None:
        if proc:
            proc.stopped = True
            stopped.append(proc)

    monkeypatch.setattr(subprocess, "run", preflight)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(run_job, "stop_tree", stop)
    def health(*args: object, **kwargs: object) -> SimpleNamespace:
        if str(args[0]).endswith("/models"):
            assert args[0] == "http://127.0.0.1:8001/v1/models"
            model_checks.append(args[0])
            models = [] if mode == "qwen_unavailable" else [{"id": "Qwen3.5-9B",
                "max_model_len": 49152 if mode == "qwen_old_context" else 65536}]
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"data": models})
        assert context_mode not in {"default", "simple_default", "benchmark_default", "quest", "clm"}, "Non-Graph modes must not query a Graph service"
        return SimpleNamespace(status_code=200)
    monkeypatch.setattr(httpx, "get", health)
    if mode == "cancel":
        control.cancel_run(run["id"], user)
    if mode in {"legacy_benchmark", "legacy_no_judge", "legacy_graph_profile", "legacy_qwen_workers"}:
        config = json.loads(control.row(run["id"])["config"])
        if mode == "legacy_benchmark":
            config["tasks"] = {"drbench": ["DR0001"]}
        elif mode == "legacy_no_judge":
            config.pop("judge_reports")
        elif mode == "legacy_graph_profile":
            config.pop("graph_profile")
            config.pop("graph_model")
        else:
            config["workers"] = 2
        with control.connect() as db:
            db.execute("UPDATE runs SET config=? WHERE id=?", (json.dumps(config), run["id"]))
    run_job.main()
    row = control.row(run["id"])
    batch = json.loads((directory / "batch.json").read_text())
    assert batch["code_version"]["commit"] == "a" * 40
    assert batch["code_version"]["branch"] == "offline-fixture"
    assert batch["code_version"]["dirty"] is True
    assert control.detail(run["id"])["code_version"] == run_version.public_version(batch["code_version"])
    assert row["finished_at"] and batch["graph_stopped"]
    assert "test-key-not-real" not in (directory / "batch.json").read_text()
    if (directory / "agent.yaml").exists():
        assert batch["generation_pool"] == batch["config"]["generation_pool"] == (
            "local" if local_agent or local_graph else "remote")
        assert batch["config"]["agent_reasoning_effort"] == expected_effort
        assert control.detail(run["id"])["agent_reasoning_effort"] == expected_effort
        window = batch["config"]["context_window"]
        saved = yaml.safe_load((directory / "agent.yaml").read_text())
        assert control.detail(run["id"])["context_window"] == batch["agent"]["context_window"] == saved["agent"]["max_len"] == window
        expected_output = 12288 if window == 65536 and not local_agent else window // 8
        assert batch["agent"]["max_input_tokens"] == saved["agent"]["max_input_tokens"] == window - expected_output
        assert batch["agent"]["max_output_tokens"] == saved["llm"]["max_tokens"] == expected_output
        if local_agent:
            assert batch["agent"]["thinking"] is (expected_effort == "on")
        else:
            assert batch["agent"]["reasoning_effort"] == expected_effort
    if context_mode in {"default", "simple_default", "benchmark_default", "quest", "clm"}:
        assert row["status"] == "finished" and batch["mode"] == context_mode
        assert len(children) == 2 and len(preflights) == 1
        assert not any("bcg.apps.online_server" in cmd for cmd, _ in children), "no Graph subprocess"
        assert batch["graph"] == {"enabled": False}
        assert batch["judge"]["model"] == judge_model and batch["judge"]["reasoning_effort"] == judge_effort
        assert not (directory / "graph.yaml").exists() and not (directory / "graph-server.log").exists()
        agent = yaml.safe_load((directory / "agent.yaml").read_text())
        assert agent["agent"]["context_mode"] == context_mode and "bcg" not in agent["agent"]
        assert batch["workers"] == batch["config"]["workers"] == workers and "requested_workers" not in batch
        if local_agent:
            assert model_checks == ["http://127.0.0.1:8001/v1/models"]
            assert agent["llm"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
        else:
            assert not model_checks
            assert agent["llm"]["protocol"] == "responses" and agent["llm"]["effort"] == expected_effort
        if mode == "clm":
            assert batch["clm"]["runtime"]["commit"] == "b" * 40
            assert batch["clm"]["settings"]["context_budget_tokens"] == agent["agent"]["max_input_tokens"] == 53248
            assert agent["agent"]["clm"] == {"context_budget_tokens": 53248,
                                             "context_budget_reserve_tokens": 2048}
            assert batch["config"]["pipeline"] == "clm" and not batch["config"]["task_state"]
    elif mode in {"success", "legacy_no_judge", "bcg_compaction", "compaction_all",
                  "compaction_ts_filter", "compaction_all_ts_filter", "task_state", "qwen_graph",
                  "both_qwen", "qwen_agent_remote_graph_two", "legacy_graph_profile", "legacy_qwen_workers"}:
        assert row["status"] == "finished"
        assert len(preflights) == 1
        assert len(children) == (2 if mode == "legacy_no_judge" else 3)
        assert all(child.stopped or child.returncode is not None for _, child in children)
        if mode != "legacy_no_judge":
            assert batch["judge"]["finished_at"] and batch["exit_codes"]["drb2_judge"] == 0
            assert batch["judge"]["model"] == "gpt-5.5"
            assert batch["judge"]["reasoning_effort"] == "medium"
        graph = yaml.safe_load((directory / "graph.yaml").read_text())
        agent = yaml.safe_load((directory / "agent.yaml").read_text())
        assert graph["pipeline"]["engine"] == "belief_v2"
        assert "classification" not in graph["pipeline"]
        assert control.detail(run["id"])["graph_classification"] == "graph_model"
        assert graph["models"]["graph"]["reasoning_effort"] == ("low" if local_graph else "none")
        assert batch["graph"]["thinking"] is local_graph
        assert batch["graph"]["provider"] == ("vllm" if local_graph else "litellm")
        assert batch["graph"]["model"] == ("Qwen3.5-9B" if local_graph else "gpt-6-luna")
        assert control.detail(run["id"])["graph"] == batch["graph"]["model"]
        assert graph["models"]["graph"]["model"] == batch["graph"]["model"]
        assert batch["config"]["graph_model"] == batch["graph"]["model"]
        if local_graph:
            assert graph["models"]["graph"]["base_url"] == "http://127.0.0.1:8001/v1"
            assert graph["models"]["graph"]["max_tokens"] == 16384
            assert agent["agent"]["bcg"]["timeout"] == 600
            assert batch["graph"]["max_tokens"] == 16384
            assert batch["graph"]["request_timeout"] == 600
            assert batch["local_vllm"]["max_model_len"] == 65536
            assert batch["workers"] == batch["config"]["workers"] == 1
            assert os.environ["BCG_LOCAL_GRAPH_API_KEY"] == "EMPTY"
        else:
            assert graph["models"]["graph"]["base_url"] == "https://litellm.mybigai.ac.cn/"
            assert graph["models"]["graph"]["max_tokens"] == 8192
            assert agent["agent"]["bcg"]["timeout"] == 180
        assert model_checks == (["http://127.0.0.1:8001/v1/models"] if local_agent or local_graph else [])
        assert bool((graph.get("pipeline", {}).get("task_state") or {}).get("enabled")) == (context_mode in {"bcg", "bcg_compaction"})
        assert agent["agent"]["bcg"].get("task_state_enabled", False) == (context_mode in {"bcg", "bcg_compaction"})
        assert agent["agent"]["context_mode"] == context_mode and batch["mode"] == context_mode
        assert agent["agent"]["bcg"]["retrieval"] == "compaction"
        assert agent["agent"]["bcg"]["compaction_route"] == "prefix_graph"
        if context_mode == "bcg_compaction":
            assert agent["agent"]["bcg"]["compaction_turns"] == batch["config"]["compaction_turns"] == compaction_turns
            assert control.detail(run["id"])["compaction_turns"] == compaction_turns
            assert control.detail(run["id"])["compaction_task_state_filter"] is compaction_ts_filter
            assert control.detail(run["id"])["compaction_task_state_hops"] == (3 if compaction_ts_filter else None)
            assert batch["config"]["task_state"] is True
        else:
            assert batch["config"]["task_state"] is True
        assert agent["agent"]["bcg"]["recent_turns"] == 2
        if context_mode == "bcg_compaction":
            assert agent["agent"]["bcg"]["compaction_recent_turns"] == 2
        assert graph["models"]["graph"]["api_key_env"] == ("BCG_LOCAL_GRAPH_API_KEY" if local_graph else "LITELLM_OPENAI_API_KEY")
        assert "bcg/construct/unified/graph_builder.py" in batch["source_sha256"]
        if mode == "qwen_agent_remote_graph_two":
            assert batch["workers"] == batch["config"]["workers"] == 2
            assert "requested_workers" not in batch
        if local_agent:
            assert agent["llm"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is (expected_effort == "on")
            assert agent["llm"]["max_tokens"] == 8192, "Agent output budget is unchanged"
            assert agent["agent"]["max_len"] == 65536
            assert agent["agent"]["max_input_tokens"] == 57344
        else:
            assert agent["llm"]["protocol"] == "responses" and agent["llm"]["effort"] == expected_effort
        assert agent["agent"]["bcg"]["url"] == batch["graph"]["url"]
        assert "test-key-not-real" not in (directory / "agent.yaml").read_text()
        if mode == "legacy_qwen_workers":
            assert batch["requested_workers"] == 2
    elif mode.startswith("judge_"):
        assert row["status"] == ("cancelled" if mode == "judge_cancel" else "finished_with_judge_errors")
        assert batch["phase"] == "judging"
        assert (directory / "drb2/summary.json").is_file()
        assert children[-1][1].stopped
        if mode != "judge_cancel":
            assert "报告已保留" in row["error"]
    else:
        assert row["status"] == ("cancelled" if mode == "cancel" else "failed")
        assert not children
        if mode == "legacy_benchmark":
            assert not preflights
        if mode == "qwen_unavailable":
            assert len(model_checks) == 1 and "Qwen" in row["error"]
        if mode == "qwen_old_context":
            assert len(model_checks) == 1 and "65536" in row["error"]


@pytest.mark.parametrize(("endpoint", "independent"), [
    ("https://litellm.example/v1", True), ("http://127.0.0.1:4000/v1", True),
    ("http://127.0.0.1:8001/v1", False), ("http://[::1]:8001/v1", False),
    ("", False), ("http://localhost:bad", False),
])
def test_shared_model_port_holds_generation_slot(endpoint: str, independent: bool) -> None:
    assert run_job.judge_off_report_service(endpoint) is independent


def test_only_local_report_judge_inherits_generation_permits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.case_study_studio import task_slots

    slots = {task_slots.DB_ENV: "/state/db", task_slots.OWNER_ENV: "42", task_slots.RUN_ENV: "9"}
    for name in slots:
        monkeypatch.setenv(name, "inherited-by-accident")
    envs = []
    def spawn(argv: list, **kwargs: object) -> SimpleNamespace:
        assert argv[-2:] == ["--follow-pid", "123"]
        envs.append(kwargs["env"])
        return SimpleNamespace(pid=456)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    run_job.launch_report_judge(tmp_path, tmp_path / "drb2", 2, 123)
    run_job.launch_report_judge(tmp_path, tmp_path / "drb2", 2, 123, slots)
    assert not set(slots).intersection(envs[0])
    assert {key: envs[1][key] for key in slots} == slots


def test_judge_configuration_does_not_inherit_local_agent_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "environ", {"OPENAI_API_KEY": "EMPTY", "OPENAI_BASE_URL": "http://localhost:8001/v1"})
    public = run_job.configure_judge({"LITELLM_OPENAI_API_KEY": "private-judge-key"})
    assert os.environ["JUDGE_API_KEY"] == "private-judge-key"
    assert os.environ["JUDGE_BASE_URL"] == "https://litellm.mybigai.ac.cn/"
    assert public["model"] == "gpt-5.5" and public["reasoning_effort"] == "medium"
    assert "private-judge-key" not in json.dumps(public)
    public = run_job.configure_judge({"JUDGE_API_KEY": "explicit-key", "JUDGE_BASE_URL": "https://judge.example/v1",
        "JUDGE_MODEL": "custom-judge", "DRB2_JUDGE_REASONING_EFFORT": "low"})
    assert os.environ["JUDGE_API_KEY"] == "explicit-key"
    assert os.environ["JUDGE_BASE_URL"] == "https://judge.example/v1"
    assert public["model"] == "custom-judge" and public["reasoning_effort"] == "low"


def test_published_judge_wins_on_retry_and_over_environment(tmp_path, monkeypatch):
    from tools.case_study_studio.judge_profiles import worker_selection

    monkeypatch.setattr(os, "environ", {"JUDGE_MODEL": "from-environment", "DRB2_JUDGE_REASONING_EFFORT": "none"})
    config = {"judge_profile": "gpt-6-luna"}
    recorded = {"model": "gpt-5.5", "reasoning_effort": "medium", "workers": 10}
    assert worker_selection(config) == {"model": "gpt-6-luna", "reasoning_effort": "high"}
    assert worker_selection({}) == {}
    selected = run_job.studio_judge(tmp_path, {}, selection=worker_selection(config, recorded))
    assert (selected["model"], selected["reasoning_effort"]) == ("gpt-5.5", "medium")
