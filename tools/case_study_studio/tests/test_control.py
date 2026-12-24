"""Offline coverage for shared runs, identity isolation and immutable evidence."""
from __future__ import annotations

import http.client
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.case_study_studio.control import DEFAULT_IDS, ROOT, APIError, Control, safe_child
from tools.case_study_studio.serve import Handler, StudioHTTPServer
from workflows._shared.case_study import export_case


def write(root: Path, name: str, data: object) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False))
    return path


def build_fixture(root: Path) -> Control:
    shutil.copytree(ROOT / "tools/case_study_studio/profiles", root / "tools/case_study_studio/profiles")
    batch = root / "results/offline-smoke"
    write(batch, "batch.json", {"status": "finished", "started_at": "2026-10-21T00:00:00Z",
        "finished_at": "2026-10-21T00:01:00Z", "workers": 1, "agent": {"model": "offline-fixture"}})
    write(batch, "drb2/run.json", {"task_ids": ["2", "5"]})
    trial = batch / "drb2/trials/2"
    write(trial, "result.json", {"task_id": "2", "benchmark": "deepresearch_bench_ii", "mode": "bcg",
        "question": "比较两个研究方案的适用场景", "status": "completed", "duration_seconds": 60,
        "usage": {"agent": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                  "graph": {"input_tokens": 30, "output_tokens": 10, "total_tokens": 40}}})
    write(trial, "report.md", "# 研究结果\n\n方案一适合较小样本。方案二适合长期观察。\n")
    write(trial, "agent/trajectories/react_agent.jsonl",
          '{"t":"start","user_message":"比较两个研究方案的适用场景"}\n'
          '{"t":"llm","turn":1,"content":"检索到的证据支持方案一。",'
          '"usage":{"prompt_tokens":100,"completion_tokens":20}}\n')
    write(trial, "tools.jsonl", '{"tool":"web_search","args":{"q":["方案一","方案二"]}}\n')
    write(trial, "agent/bcg/state.json", {"problem_id": "fixture-2", "snapshot": {
        "nodes": [{"id": 1, "belief": "方案一适合较小样本。", "confidence": .8}], "relations": []}})
    write(trial, "agent/bcg/requests.jsonl",
          '{"call":1,"system_memory":"<belief_graph>\\nB1: 方案一适合较小样本。\\n</belief_graph>",'
          '"selected_node_ids":[1],"graph_usage_cumulative":{"llm_totals":{"total_tokens":40}}}\n')
    export_case(trial)
    return Control(root, root / "private-state")


@pytest.fixture
def control(tmp_path: Path) -> Control:
    return build_fixture(tmp_path)


def request_config(**changes: object) -> dict:
    return {"title": "Offline UI test", "profile": "qwen35-9b", "workers": 1,
            "tasks": {"drb2": ["2"]}, **changes}


def test_context_window_selection(control, monkeypatch):
    from benchmarks.public.reports import clm

    monkeypatch.setattr(clm, "installation", lambda: {"available": True, "reason": ""})
    monkeypatch.delenv("AGENT_COMPACTION_TRIGGER_RATIO", raising=False)
    profiles = {p["id"]: p["context_windows"] for p in control.settings()["profiles"]}
    assert [w["tokens"] for w in profiles["qwen35-9b"]] == [65536]
    qwen = profiles["qwen35-9b"][0]
    assert (qwen["max_input_tokens"], qwen["max_output_tokens"]) == (57344, 8192)
    for key in ("gpt6-luna", "gpt6-sol"):
        assert [(w["tokens"], w["max_input_tokens"], w["max_output_tokens"], w["clm_threshold_tokens"],
                 w["frontier_threshold_tokens"], w["quest_threshold_tokens"]) for w in profiles[key]] == [
            (262144, 229376, 32768, 227328, 209715, 80000),
            (65536, 53248, 12288, 51200, 52428, 42598)]
    user = control.register("window")["user"]
    for preset, value in [("qwen35-9b", 262144), ("gpt6-luna", 128000), ("gpt6-luna", "65536"),
                          ("gpt6-sol", True), ("gpt6-sol", 65536.0)]:
        with pytest.raises(APIError, match="窗口"):
            control.create_run(request_config(profile=preset, context_window=value), user)
    for preset, window in [("qwen35-9b", 65536), ("gpt6-luna", 262144)]:
        assert control.create_run(request_config(profile=preset), user)["context_window"] == window


@pytest.mark.parametrize(("preset", "selection", "expected"), [
    ("gpt6-luna", {}, "low"), ("gpt6-luna", {"agent_reasoning_effort": "high"}, "high"),
    ("gpt6-sol", {}, "low"), ("gpt6-sol", {"agent_reasoning_effort": "medium"}, "medium"),
    ("qwen35-9b", {}, "on"), ("qwen35-9b", {"agent_reasoning_effort": "off"}, "off"),
])
def test_agent_effort_is_validated_and_saved_at_launch(control, preset, selection, expected):
    user = control.register("effort-operator")["user"]
    options = {p["id"]: p for p in control.settings()["profiles"]}
    assert options["gpt6-luna"]["effort_options"] == ["none", "low", "medium", "high"]
    assert options["qwen35-9b"]["effort_options"] == ["on", "off"]
    for invalid in (None, True, [], "high" if preset == "qwen35-9b" else "off"):
        with pytest.raises(APIError, match="思考强度"):
            control.create_run(request_config(profile=preset, agent_reasoning_effort=invalid), user)
    run = control.create_run(request_config(profile=preset, **selection), user)
    assert run["agent_reasoning_effort"] == expected
    assert json.loads(control.row(run["id"])["config"])["agent_reasoning_effort"] == expected


def test_graph_classification_selection(control: Control) -> None:
    user = control.register("ablation")["user"]
    assert control.settings()["graph_classifications"] == ["graph_model"]
    assert control.create_run(request_config(), user)["graph_classification"] == "graph_model"
    for mode in ("bcg", "bcg_compaction"):
        with pytest.raises(APIError):
            control.create_run(request_config(mode=mode, graph_classification="decision_model"), user)
    for changes in ({"graph_classification": "other"}, {"mode": "default", "graph_classification": "decision_model"}):
        with pytest.raises(APIError):
            control.create_run(request_config(**changes), user)


@pytest.mark.parametrize("agent", ["gpt6-luna", "gpt6-sol", "qwen35-9b"])
@pytest.mark.parametrize("graph, model", [("gpt6-luna", "gpt-6-luna"), ("gpt6-sol", "gpt-6-sol"), ("qwen35-9b", "Qwen3.5-9B")])
def test_graph_model_is_selected_independently(control: Control, agent: str, graph: str, model: str) -> None:
    user = control.register("model-selector")["user"]
    run = control.create_run(request_config(profile=agent, graph_profile=graph), user)
    saved = json.loads(control.row(run["id"])["config"])
    assert saved["graph_profile"] == graph and saved["graph_model"] == model
    assert run["graph"] == model and run["agent"] == control.profiles()[agent]["agent"]
    reopened = Control(control.root, control.state)
    assert reopened.detail(run["id"])["graph"] == model


def test_graph_model_choices_default_limits_and_no_graph_mode(control: Control) -> None:
    user = control.register("graph-settings")["user"]
    settings = control.settings()
    assert settings["default_graph_profile"] == "gpt6-luna"
    choices = {p["id"]: p for p in settings["graph_profiles"]}
    assert set(choices) == {"gpt6-luna", "gpt6-sol", "qwen35-9b"}
    assert set(choices) == {p["id"] for p in settings["profiles"]} == {p["id"] for p in settings["tsg_profiles"]}
    assert choices["qwen35-9b"]["thinking"] is True
    assert choices["qwen35-9b"]["max_workers"] == 1
    agent = next(p for p in settings["profiles"] if p["id"] == "qwen35-9b")
    assert agent["max_workers"] == 2 and agent["max_workers_by_mode"] == {"clm": 1}
    assert choices["gpt6-luna"]["reasoning_effort"] == "none"
    assert all("api_key_env" not in p and "base_url" not in p for p in choices.values())
    assert settings["global_task_limit"] == 8
    assert settings["task_pool_limits"] == {"local": 2, "remote": 6}
    with pytest.raises(APIError, match="并发"):
        control.create_run(request_config(profile="gpt6-luna", workers=7), user)
    run = control.create_run(request_config(profile="gpt6-luna", workers=6), user)
    assert run["graph"] == "gpt-6-luna" and run["generation_pool"] == "remote"
    assert json.loads(control.row(run["id"])["config"])["graph_profile"] == "gpt6-luna"
    with pytest.raises(APIError, match="并发"):
        control.create_run(request_config(profile="gpt6-luna", graph_profile="qwen35-9b", workers=2), user)
    run = control.create_run(request_config(profile="gpt6-luna", graph_profile="qwen35-9b", workers=6, mode="default"), user)
    assert run["graph"] is None and run["generation_pool"] == "remote"
    assert "graph_profile" not in json.loads(control.row(run["id"])["config"])
    request = request_config()
    request.pop("workers")
    assert control.create_run(request, user)["workers"] == 1


def test_explicit_local_judge_routes_whole_run_to_local_pool(control: Control, monkeypatch) -> None:
    monkeypatch.setenv("JUDGE_BASE_URL", "http://127.0.0.1:8001/v1")
    user = control.register("local-judge")["user"]
    assert control.settings()["judge_uses_local_vllm"] is True
    req = request_config(profile="gpt6-luna", mode="benchmark_default", generation_pool="remote")
    with pytest.raises(APIError, match="1–2"):
        control.create_run({**req, "workers": 3}, user)
    assert control.create_run({**req, "workers": 2}, user)["generation_pool"] == "local"


def test_full_local_queue_does_not_block_cloud_submissions(control: Control) -> None:
    user = control.register("queues")["user"]
    for _ in range(5):
        control.create_run(request_config(), user)
    with pytest.raises(APIError, match="队列已满"):
        control.create_run(request_config(), user)
    for _ in range(6):
        assert control.create_run(request_config(profile="gpt6-luna"), user)["generation_pool"] == "remote"


@pytest.mark.parametrize("mode", ["bcg", "bcg_compaction"])
def test_local_agent_remote_graph_allows_two_tasks(control: Control, mode: str) -> None:
    user = control.register("two-workers")["user"]
    request = request_config(mode=mode, graph_profile="gpt6-luna", workers=2, tasks={"drb2": ["2", "5"]})
    run = control.create_run(request, user)
    assert run["workers"] == json.loads(control.row(run["id"])["config"])["workers"] == 2
    with pytest.raises(APIError, match="1–2"):
        control.create_run({**request, "workers": 3}, user)
    with pytest.raises(APIError, match="1–1"):
        control.create_run({**request, "graph_profile": "qwen35-9b"}, user)


@pytest.mark.parametrize(("mode", "limit"), [("default", 2), ("clm", 1)])
def test_local_agent_without_graph_worker_limits(control: Control, mode: str, limit: int, monkeypatch) -> None:
    from benchmarks.public.reports import clm

    monkeypatch.setattr(clm, "installation", lambda: {"available": True})
    user = control.register("no-graph")["user"]
    request = request_config(mode=mode, graph_profile="qwen35-9b", tasks={"drb2": ["2", "5"]})
    request.pop("workers")
    assert control.create_run(request, user)["workers"] == 1
    run = control.create_run({**request, "workers": limit}, user)
    assert run["workers"] == limit and run["graph"] is None
    with pytest.raises(APIError, match=f"1–{limit}"):
        control.create_run({**request, "workers": limit + 1}, user)


@pytest.mark.parametrize("graph", ["invalid", "../graph.yaml", "", None, {}, ["qwen35-9b"]])
def test_invalid_graph_model_is_rejected(control: Control, graph: object) -> None:
    user = control.register("invalid-graph")["user"]
    with pytest.raises(APIError, match="建图模型"):
        control.create_run(request_config(graph_profile=graph), user)


def test_run_judge_settings_and_queue_selection(control: Control) -> None:
    user = control.register("judge-picker")["user"]
    settings = control.settings()
    assert settings["default_judge_profile"] == "gpt-5.5"
    assert [(p["id"], p["reasoning_effort"]) for p in settings["judge_profiles"]] == [
        ("gpt-5.5", "medium"), ("gpt-6-luna", "high")]
    for selection, model, effort in [({}, "gpt-5.5", "medium"),
                                     ({"judge_profile": "gpt-6-luna"}, "gpt-6-luna", "high")]:
        run = control.create_run(request_config(**selection), user)
        assert run["judge"] == {"enabled": True, "model": model, "reasoning_effort": effort}
        assert json.loads(control.row(run["id"])["config"])["judge_profile"] == model
    for invalid in (None, "", [], "gpt-6-sol"):
        with pytest.raises(APIError, match="Judge"):
            control.create_run(request_config(judge_profile=invalid), user)


def test_catalog_and_progress_are_stable(control: Control) -> None:
    user = control.register("甲")["user"]
    first = control.list_runs(user)
    assert len(first) == 1 and first[0]["number"] == "RUN-0001"
    assert control.list_runs(user) == first
    item = control.detail(1, user)
    assert (item["total"], item["ended"], item["reports"]) == (2, 1, 1)
    task = item["tasks"][0]
    assert (task["calls"], task["turn"], task["searches"]) == (1, 1, 2)
    assert (task["agent_tokens"], task["graph_tokens"]) == (120, 40)
    assert (task["agent_input"], task["agent_output"]) == (100, 20)
    assert (task["graph_input"], task["graph_output"]) == (30, 10)
    assert task["annotatable"]
    assert not item["tasks"][1]["annotatable"]
    assert "source" not in json.dumps(first)
    # Reading the run list must not consume any future launch numbers.
    assert control.create_run(request_config(), user)["number"] == "RUN-0002"


@pytest.mark.parametrize(("agent", "graph", "agent_name", "graph_name"), [
    ("Qwen3.5-9B (local vLLM)", "gpt-6-luna (LiteLLM)", "Qwen3.5-9B (local vLLM)", "gpt-6-luna (LiteLLM)"),
    ({"model": "agent"}, {"model": "graph", "classification": "graph_model"}, "agent", "graph"),
    ("agent", {"model": "graph"}, "agent", "graph"),
    (None, [], "", "gpt-6-luna"),
])
def test_external_model_formats_do_not_break_catalog(control: Control, agent, graph, agent_name, graph_name) -> None:
    folder = control.results / "external-cli"
    manifest = write(folder, "batch.json", {"agent": agent, "graph": graph, "mode": "bcg_compaction",
                                           "started_at": "2026-11-23T14:16:24+0800", "compaction_turns": "all"})
    write(folder, "drb2/run.json", {"task_ids": ["2"], "task_state_enabled": True})
    before = manifest.read_bytes()
    # Exercise the same discovery as server startup, followed by the polling and detail endpoints.
    studio = Control(control.root, control.state)
    viewer = {"id": "test-viewer"}
    runs = studio.list_runs(viewer)
    assert [r["id"] for r in runs] == [2, 1]
    assert runs[1]["agent"] == "offline-fixture"
    external = studio.detail(2, viewer)
    assert external["title"].startswith((agent_name or "历史实验") + " · ")
    assert (external["agent"], external["graph"]) == (agent_name, graph_name)
    assert external["compaction_turns"] == "all" and external["task_state"] is True
    assert studio.list_runs(viewer) == runs
    assert manifest.read_bytes() == before


@pytest.mark.parametrize("usage, expected", [
    ({"input_tokens": 30, "output_tokens": 6, "total_tokens": 36}, (30, 6, 36)),
    ({"total_tokens": 36}, (None, None, 36)),
    ({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}, (0, 0, 0)),
    ({}, (None, None, None)),
])
def test_live_graph_token_breakdown_uses_latest_observed_counts(
    control: Control, usage: dict, expected: tuple,
) -> None:
    trial = control.results / "offline-smoke/drb2/trials/5"
    events = [{"graph_usage_cumulative": {"llm_totals": value}} for value in (
        {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}, usage,
    )]
    write(trial, "agent/bcg/requests.jsonl", "".join(json.dumps(event) + "\n" for event in events))
    task = next(task for task in control.detail(1)["tasks"] if task["id"] == "5")
    assert (task["graph_input"], task["graph_output"], task["graph_tokens"]) == expected


def test_deepresearch_only_preserves_archived_files_and_reviews(control: Control) -> None:
    user = control.register("archive-reviewer")["user"]
    mixed = control.results / "offline-smoke"
    archived = control.results / "legacy-drbench"
    for root in (mixed, archived):
        write(root, "drbench/run.json", {"task_ids": ["DR0001"]})
        write(root, "drbench/trials/DR0001/result.json", {
            "status": "completed", "usage": {"agent": {"total_tokens": 9999}}})
        write(root, "drbench/trials/DR0001/report.md", "Original DRBench report")
    write(archived, "batch.json", {"status": "finished"})
    report = archived / "drbench/trials/DR0001/report.md"
    before = report.read_bytes()
    with control.connect() as db:
        # Simulate a DRBench-only run cataloged before the filter was introduced.
        db.execute("INSERT INTO runs(source,title,created_at,status) VALUES (?,?,?,?)",
                   ("legacy-drbench", "Original run", "2026-10-21", "external"))
        for run_id in (1, 2):
            db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?)",
                       (run_id, "drbench", "DR0001", user["id"], 1,
                        '{"status":"draft","goal":"Original annotation"}', "original-digest", "2026-10-21"))
    settings = control.settings()
    assert settings["default_tasks"] == DEFAULT_IDS
    runs = control.list_runs(user)
    assert [r["id"] for r in runs] == [1]
    item = control.detail(1, user)
    assert (item["total"], item["reports"], item["annotation_count"]) == (2, 1, 0)
    assert all(t["benchmark"] == "drb2" for t in item["tasks"])
    assert sum(t["agent_tokens"] or 0 for t in item["tasks"]) == 120
    assert report.read_bytes() == before
    with control.connect() as db:
        assert db.execute("SELECT count(*) FROM reviews WHERE benchmark='drbench'").fetchone()[0] == 2
        assert db.execute("SELECT title FROM runs WHERE id=2").fetchone()[0] == "Original run"
    with pytest.raises(APIError) as error:
        control.task(1, "drbench", "DR0001")
    assert error.value.status == 404
    # A new DRBench-only folder is ignored rather than consuming a run number.
    write(control.results / "new-drbench", "batch.json", {"status": "finished"})
    write(control.results / "new-drbench", "drbench/run.json", {"task_ids": ["DR0001"]})
    control.scan()
    with control.connect() as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 2


def test_incremental_counters_ignore_incomplete_line(control: Control) -> None:
    path = control.results / "offline-smoke/drb2/trials/2/tools.jsonl"
    assert control._read_progress(path, "tools")["searches"] == 2
    with path.open("a") as f:
        f.write('{"tool":"web_search",')
    assert control._read_progress(path, "tools")["searches"] == 2
    with path.open("a") as f:
        f.write('"args":{"q":["第三条"]}}\n')
    assert control._read_progress(path, "tools")["searches"] == 3
    assert control._read_progress(path, "tools")["searches"] == 3


def test_identity_token_is_private_and_recoverable(control: Control) -> None:
    result = control.register("独立用户")
    assert control.authenticate(result["token"]) == result["user"]
    with control.connect() as db:
        row = dict(db.execute("SELECT * FROM users").fetchone())
    assert result["token"] not in str(row)
    assert set(control.authenticate(result["token"])) == {"id", "name"}
    with pytest.raises(APIError) as error:
        control.register("独立用户")
    assert error.value.status == 409
    with pytest.raises(APIError) as error:
        control.authenticate("invalid")
    assert error.value.status == 401
    assert control.database.stat().st_mode & 0o077 == 0
    assert not (control.state / "admin-code").exists()


def test_annotations_are_per_user_revisioned_and_evidence_bound(control: Control) -> None:
    a = control.register("甲")["user"]
    b = control.register("乙")["user"]
    path, digest = control.evidence(1, "drb2", "2")
    before = path.read_bytes()
    body = {"revision": 0, "evidence_sha": digest, "annotation": {
        "reviewer": "forged", "status": "draft", "events": [], "dimensions": {}, "conclusion": {}, "goal": "甲的分析"}}
    saved = control.save_review(1, "drb2", "2", a, body)
    assert saved["revision"] == 1
    assert control.review(1, "drb2", "2", a)["annotation"]["reviewer"] == "甲"
    assert control.review(1, "drb2", "2", b)["annotation"] is None
    body["annotation"]["goal"] = "乙的分析"
    control.save_review(1, "drb2", "2", b, body)
    assert control.review(1, "drb2", "2", a)["annotation"]["goal"] == "甲的分析"
    with pytest.raises(APIError) as error:
        control.save_review(1, "drb2", "2", a, body)
    assert error.value.status == 409
    body.update(revision=1, evidence_sha="wrong")
    with pytest.raises(APIError) as error:
        control.save_review(1, "drb2", "2", a, body)
    assert error.value.status == 409
    write(control.results / "offline-smoke/drb2/trials/2", "report.md", "Changed after annotation")
    assert control.evidence(1, "drb2", "2")[0].read_bytes() == before
    reviews = control.detail(1, a)["tasks"][0]["reviews"]
    assert len(reviews) == 2 and sum(r["mine"] for r in reviews) == 1


def test_concurrent_edit_has_one_winner(control: Control) -> None:
    user = control.register("same-user")["user"]
    digest = control.evidence(1, "drb2", "2")[1]
    body = {"revision": 0, "evidence_sha": digest, "annotation": {
        "status": "draft", "events": [], "dimensions": {}, "conclusion": {}}}
    def save(_: int) -> int:
        try:
            return control.save_review(1, "drb2", "2", user, body)["revision"]
        except APIError as error:
            return error.status
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(save, [0, 1])) == [1, 409]


@pytest.mark.parametrize("changes", [
    {"profile": {}}, {"profile": "arbitrary.py"}, {"workers": 0}, {"workers": 3}, {"workers": True},
    {"tasks": {"drb2": ["../.env"]}}, {"tasks": {"drb2": [{}]}}, {"tasks": {"drb2": ["2", "2"]}},
    {"tasks": {"unknown": ["2"]}}, {"tasks": {"drb2": [str(i) for i in range(1, 132)]}},
    {"tasks": {"drbench": ["DR0001"]}}, {"tasks": {"drb2": ["2"], "drbench": ["DR0001"]}},
    {"timeout": 0}, {"max_turns": 301}, {"search_calls": -1},
])
def test_launch_bounds(control: Control, changes: dict) -> None:
    user = control.register("operator")["user"]
    with pytest.raises(APIError) as error:
        control.create_run(request_config(**changes), user)
    assert error.value.status == 400
    assert len(control.list_runs(user)) == 1


def test_task_catalog_uses_real_ids_without_exposing_judge_material(control: Control, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.public.reports import drb2

    monkeypatch.delenv("FRONTIER_AGENT_DATASETS_DIR", raising=False)
    assert control.settings()["task_catalog"]["drb2"] == {"available": False, "tasks": []}

    def row(idx: int) -> dict:
        return {"idx": idx, "prompt": f"Question {idx}", "language": "en", "theme": "science",
                "content": {"rubric": {"info_recall": ["judge-secret"]}, "blocked": {"title": "blocked-secret"}}}

    source = write(control.root, "benchmarks/public/datasets/drb2/tasks_and_rubrics.jsonl",
                   "\n".join(json.dumps(row(i)) for i in [5, 2]))
    with patch.object(drb2, "load_tasks", wraps=drb2.load_tasks) as load:
        catalog = control.settings()["task_catalog"]["drb2"]
        assert catalog["available"] and [task["id"] for task in catalog["tasks"]] == ["2", "5"]
        assert catalog["tasks"][0] == {"id": "2", "preview": "Question 2", "language": "en", "theme": "science"}
        assert "secret" not in json.dumps(catalog)
        assert control.task_catalog() == catalog and load.call_count == 1
        write(source.parent, source.name, "\n".join(json.dumps(row(i)) for i in [5, 2, 30]))
        assert [task["id"] for task in control.task_catalog()["tasks"]] == ["2", "5", "30"]
        assert load.call_count == 2
    user = control.register("catalog-test")["user"]
    with pytest.raises(APIError, match="999") as error:
        control.create_run(request_config(tasks={"drb2": ["999"]}), user)
    assert error.value.status == 400 and len(control.list_runs(user)) == 1
    assert control.create_run(request_config(tasks={"drb2": ["2", "30"]}), user)["total"] == 2


def test_task_catalog_honors_configured_dataset_directory(control: Control, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FRONTIER_AGENT_DATASETS_DIR", raising=False)
    write(control.root, ".env", "FRONTIER_AGENT_DATASETS_DIR=custom-data\n")
    row = {"idx": 77, "prompt": "Custom dataset task", "content": {"rubric": {}}}
    source = write(control.root, "custom-data/drb2/tasks_and_rubrics.jsonl", json.dumps(row))
    assert [task["id"] for task in control.task_catalog()["tasks"]] == ["77"]
    monkeypatch.setenv("FRONTIER_AGENT_DATASETS_DIR", str(control.root / "missing"))
    assert not control.task_catalog()["available"]
    monkeypatch.delenv("FRONTIER_AGENT_DATASETS_DIR")
    write(source.parent, source.name, "not json")
    assert not control.task_catalog()["available"]


def test_default_32_tasks_fit_the_launch_limit(control: Control) -> None:
    expected = ["2", "5", "8", "9", "23", "27", "30", "37", "38", "49", "52", "58", "63", "64",
                "76", "77", "81", "87", "88", "93", "96", "98", "100", "101", "103", "105", "108",
                "110", "119", "120", "121", "128"]
    settings = control.settings()
    assert settings["default_tasks"] == {"drb2": expected}
    assert len(expected) == 32 and settings["max_tasks"] == 130
    user = control.register("default-tasks-reviewer")["user"]
    result = control.create_run(request_config(tasks=settings["default_tasks"]), user)
    assert result["total"] == 32 and result["status"] == "queued"
    assert result["judge"] == {"enabled": True, "model": "gpt-5.5", "reasoning_effort": "medium"}
    assert [task["id"] for task in result["tasks"]] == expected
    assert control.row(result["id"])["pid"] is None


def test_full_leaderboard_selection_queues_130_real_ids(control: Control, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FRONTIER_AGENT_DATASETS_DIR", raising=False)
    write(control.root, "benchmarks/public/datasets/drb2/tasks_and_rubrics.jsonl",
          "\n".join(json.dumps({"idx": i, "prompt": f"Task {i}", "content": {"rubric": {}}}) for i in range(1, 133)))
    catalog = control.settings()["task_catalog"]["drb2"]
    assert len(catalog["tasks"]) == 132 and catalog["leaderboard_excluded_ids"] == ["112", "114"]
    eligible = [t["id"] for t in catalog["tasks"] if t["id"] not in catalog["leaderboard_excluded_ids"]]
    run = control.create_run(request_config(tasks={"drb2": eligible}), control.register("full-selection")["user"])
    assert run["status"] == "queued" and run["total"] == 130
    assert [t["id"] for t in run["tasks"]] == [str(i) for i in range(1, 133) if i not in (112, 114)]


def test_context_mode_is_validated_saved_and_displayed(control: Control) -> None:
    user = control.register("mode-operator")["user"]
    assert control.detail(1)["mode"] == "bcg", "legacy runs stay BCG"
    result = control.create_run(request_config(mode="default"), user)
    config = json.loads(control.row(result["id"])["config"])
    assert config["mode"] == result["mode"] == "default"
    assert config["judge_reports"] is True
    assert result["graph"] is None
    assert all(t["graph_tokens"] == t["graph_input"] == t["graph_output"] == 0 for t in result["tasks"])
    for mode in ("summary", None, [], True):
        with pytest.raises(APIError, match="模式"):
            control.create_run(request_config(mode=mode), user)
    assert control.create_run(request_config(), user)["mode"] == "bcg"
    with pytest.raises(APIError):
        control.create_run(request_config(mode="bcg_no_retrieval"), user)
    assert control.settings()["context_modes"] == ["bcg", "bcg_compaction", "default", "simple_default", "benchmark_default", "quest", "clm"]


@pytest.mark.parametrize("mode", ["simple_default", "benchmark_default"])
def test_frontier_baselines_have_no_graph_or_task_state(control: Control, mode: str) -> None:
    user = control.register("simple-operator")["user"]
    for option in ({"task_state": True}, {"task_state_organizer": True},
                   {"graph_classification": "decision_model"}, {"compaction_task_state_filter": True}):
        with pytest.raises(APIError):
            control.create_run(request_config(mode=mode, **option), user)
    run = control.create_run(request_config(mode=mode, workers=2), user)
    saved = json.loads(control.row(run["id"])["config"])
    assert run["mode"] == saved["mode"] == mode
    assert run["graph"] is None and not run["task_state"] and saved["judge_reports"]
    assert all(t["graph_input"] == t["graph_output"] == t["graph_tokens"] == 0 for t in run["tasks"])


def test_compaction_launch_saves_window_and_forces_global_state(control: Control) -> None:
    user = control.register("compaction-operator")["user"]
    assert control.settings()["default_compaction_turns"] == 5
    assert control.settings()["compaction_retention_modes"] == ["recent", "all"]
    assert control.settings()["compaction_task_state_filter_supported"] is True
    assert control.settings()["default_compaction_task_state_hops"] == 2
    for count in (1, 3, 5, "all"):
        for ts_filter in (False, True):
            run = control.create_run(request_config(
                mode="bcg_compaction", compaction_turns=count,
                compaction_task_state_filter=ts_filter,
                **({"compaction_task_state_hops": 3} if ts_filter else {}),
            ), user)
            assert run["mode"] == "bcg_compaction" and run["task_state"]
            assert run["compaction_turns"] == count and run["graph"] == "gpt-6-luna"
            assert run["compaction_task_state_filter"] is ts_filter
            assert run["compaction_task_state_hops"] == (3 if ts_filter else None)
            assert run["graph_classification"] == "graph_model"
            saved = json.loads(control.row(run["id"])["config"])
            assert saved["compaction_turns"] == count and saved["compaction_task_state_filter"] is ts_filter
            control.cancel_run(run["id"], user)
    for value in (0, -1, 301, True, "3", 1.5, "unlimited", None):
        with pytest.raises(APIError, match="保留轮数"):
            control.create_run(request_config(mode="bcg_compaction", compaction_turns=value), user)
    for bad_bool in ("true", 1, None):
        with pytest.raises(APIError, match="布尔值"):
            control.create_run(request_config(mode="bcg_compaction", compaction_task_state_filter=bad_bool), user)
    with pytest.raises(APIError, match="仅适用于 BCG Compaction"):
        control.create_run(request_config(mode="bcg", compaction_task_state_filter=True), user)
    for bad_hops in (-1, 11, True, "2"):
        with pytest.raises(APIError, match="跳数"):
            control.create_run(request_config(mode="bcg_compaction", compaction_task_state_hops=bad_hops), user)
    run = control.create_run(request_config(mode="bcg_compaction"), user)
    assert run["compaction_turns"] == 5 and run["compaction_task_state_filter"] is False
    assert run["compaction_task_state_hops"] is None


def test_report_scores_do_not_change_annotation_status(control: Control) -> None:
    trial = control.results / "offline-smoke/drb2/trials/2"
    record = json.loads((trial / "result.json").read_text())
    record.update(official_score=0.5, rubric_scores={"total": 0.5, "inforecall": 0.4},
                  scoring_status="official_protocol_scored")
    write(trial, "result.json", record)
    task = control.detail(1)["tasks"][0]
    assert task["official_score"] == 0.5 and task["rubric_scores"]["inforecall"] == 0.4
    assert task["scoring_status"] == "official_protocol_scored" and task["annotatable"]
    assert task["reviews"] == [] and task["ai_review"]["status"] == "not_started"
    record.update(official_score=None, rubric_scores=None, scoring_status="judge_error")
    write(trial, "result.json", record)
    assert control.detail(1)["tasks"][0]["annotatable"]  # Judge failure is not Agent failure.


def test_bcg_task_state_default_and_full_graph_opt_in_are_saved(control: Control) -> None:
    user = control.register("task-operator")["user"]
    assert control.settings()["task_state_supported"]
    assert not control.detail(1)["task_state"]
    run = control.create_run(request_config(mode="bcg"), user)
    assert run["task_state"] is True
    for mode in ("bcg", "bcg_compaction"):
        run = control.create_run(request_config(mode=mode, task_state=True), user)
        assert run["task_state"]
        assert json.loads(control.row(run["id"])["config"])["task_state"] is True
    for mode, flag in (("default", True), ("bcg", "true"), ("bcg", 1)):
        with pytest.raises(APIError):
            control.create_run(request_config(mode=mode, task_state=flag), user)


@pytest.mark.parametrize("overrides, expected", [
    ({}, (50, 50)),
    ({"search_calls": 0, "fetch_calls": 0}, (0, 0)),
    ({"search_calls": 25, "fetch_calls": 75}, (25, 75)),
])
def test_search_fetch_defaults_and_explicit_overrides(control: Control, overrides: dict, expected: tuple) -> None:
    user = control.register("budget-operator")["user"]
    run = control.create_run(request_config(**overrides), user)
    before = control.row(run["id"])["config"]
    saved = json.loads(before)
    assert (saved["search_calls"], saved["fetch_calls"]) == expected
    # Restarting the Studio must not rewrite existing launch settings.
    reopened = Control(control.root, control.state)
    assert reopened.row(run["id"])["config"] == before


def test_signed_in_reviewers_can_start_and_cancel(control: Control) -> None:
    user = control.register("operator")["user"]
    assert control.settings()["launch_requires_admin"] is False
    assert not (control.state / "admin-code").exists()
    result = control.create_run(request_config(), user)
    assert result["number"] == "RUN-0002" and result["status"] == "queued"
    other = control.register("another-operator")["user"]
    assert control.cancel_run(2, other)["status"] == "cancelled"
    with patch("tools.case_study_studio.control.subprocess.Popen") as spawn:
        control.tick()
        spawn.assert_not_called()


def test_obsolete_admin_file_does_not_gate_operations(control: Control) -> None:
    write(control.state, "admin-code", "obsolete")
    reopened = Control(control.root, control.state)
    user = reopened.register("returning-operator")["user"]
    result = reopened.create_run(request_config(), user)
    assert reopened.cancel_run(result["id"], user)["status"] == "cancelled"


def test_queue_serializes_runs_and_does_not_retry_dead_job(control: Control) -> None:
    user = control.register("operator")["user"]
    for _ in range(2):
        control.create_run(request_config(workers=2, tasks={"drb2": ["2", "5"]}), user)
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=12345)) as spawn:
        control.tick()
        assert control.row(2)["status"] == "starting"
        assert control.row(3)["status"] == "queued"
        with patch("tools.case_study_studio.control.alive", return_value=True):
            control.tick()
        assert spawn.call_count == 1
        with patch("tools.case_study_studio.control.alive", return_value=False):
            control.tick()
        assert control.row(2)["status"] == "interrupted"
        assert control.row(3)["status"] == "starting"
        assert spawn.call_count == 2
        args = spawn.call_args.args[0]
        assert isinstance(args, list) and args[-1] == "3"
        assert spawn.call_args.kwargs.get("shell") is None


def test_prefer_next_run_preserves_active_worker_and_remaining_fifo(control: Control) -> None:
    user = control.register("queue-operator")["user"]
    config = request_config(workers=2, tasks={"drb2": ["2", "5"]})
    active, first, second, preferred = [control.create_run(config, user)["id"] for _ in range(4)]
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=54321)) as spawn:
        control.tick()
        control.prefer_next_run(preferred)
        reopened = Control(control.root, control.state)
        with patch("tools.case_study_studio.control.alive", return_value=True):
            reopened.tick()
        assert spawn.call_count == 1 and reopened.row(active)["status"] == "starting"
        for done, expected in [(active, preferred), (preferred, first), (first, second)]:
            with reopened.connect() as db:
                db.execute("UPDATE runs SET status='finished',pid=NULL WHERE id=?", (done,))
            reopened.tick()
            assert spawn.call_args.args[0][-1] == str(expected)
            with reopened.connect() as db:
                assert not db.execute("SELECT 1 FROM run_queue_next").fetchone()


@pytest.mark.parametrize("legacy", [False, True])
def test_remote_scoring_releases_slot_only_for_next_generator(control: Control, legacy: bool) -> None:
    user = control.register("grading-queue")["user"]
    config = request_config(workers=2, tasks={"drb2": ["2", "5"]})
    grading, waiting, preferred = [control.create_run(config, user)["id"] for _ in range(3)]
    directory = control.directory(control.row(grading))
    metadata = {"studio_run_number": control.label(grading), "status": "running", "phase": "judging",
                "judge": {"enabled": True, "started_at": "now", "model": "gpt-6-luna", "model_overridden": False}}
    if not legacy:
        metadata.update(report_slot_released=True, graph_stopped=True)
    with control.connect() as db:
        db.execute("UPDATE runs SET status='running',pid=12345 WHERE id=?", (grading,))
    control.prefer_next_run(preferred)
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=54321)) as spawn:
        with patch("tools.case_study_studio.control.alive", return_value=True):
            for blocked in ({"phase": "reports"}, {"report_slot_released": False}, {"graph_stopped": False, "report_slot_released": True}):
                write(directory, "batch.json", {**metadata, **blocked})
                control.tick()
                spawn.assert_not_called()
            write(directory, "batch.json", metadata)
            control.tick()
            assert control.row(grading)["status"] == "judging"
            assert control.row(preferred)["status"] == "starting"
            assert not control.detail(grading)["can_delete"]
            assert control.row(waiting)["status"] == "queued"
            Control(control.root, control.state).tick()
            assert spawn.call_count == 1  # Restart does not duplicate the judge or the report worker.
        # A dead judge is reaped even when a different report worker is alive.
        with patch("tools.case_study_studio.control.alive", side_effect=lambda pid, _: pid == 54321):
            control.tick()
        assert control.row(grading)["status"] == "finished_with_judge_errors"
        assert control.row(preferred)["status"] == "starting"
        assert control.row(waiting)["status"] == "queued"
        assert spawn.call_count == 1


def test_cancelling_judge_does_not_stop_other_generator(control: Control) -> None:
    user = control.register("grading-cancel")["user"]
    judging, generating = [control.create_run(request_config(), user)["id"] for _ in range(2)]
    with control.connect() as db:
        db.execute("UPDATE runs SET status='judging' WHERE id=?", (judging,))
        db.execute("UPDATE runs SET status='running' WHERE id=?", (generating,))
    assert control.cancel_run(judging, user)["cancel_requested"]
    assert not control.row(generating)["cancel"]
    assert control.row(generating)["status"] == "running"


def test_multiple_judges_do_not_consume_generation_queue_capacity(control: Control) -> None:
    user = control.register("parallel-grading")["user"]
    first, second, *waiting = [control.create_run(request_config(), user)["id"] for _ in range(5)]
    with control.connect() as db:
        db.execute("UPDATE runs SET status='judging',pid=42424 WHERE id IN (?,?)", (first, second))
    for _ in range(2):
        control.create_run(request_config(), user)
    with pytest.raises(APIError):
        control.create_run(request_config(), user)  # Five generation slots queued, irrespective of the judges.
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=54321)) as spawn, \
         patch("tools.case_study_studio.control.alive", return_value=True):
        control.tick()
        control.tick()
        control.tick()
        assert [int(call.args[0][-1]) for call in spawn.call_args_list] == waiting[:2]
        assert [control.row(i)["status"] for i in (first, second)] == ["judging", "judging"]


def test_cancelling_preferred_run_clears_reservation(control: Control) -> None:
    user = control.register("queue-operator")["user"]
    first, preferred = [control.create_run(request_config(), user)["id"] for _ in range(2)]
    control.prefer_next_run(preferred)
    control.cancel_run(preferred, user)
    with pytest.raises(APIError):
        control.prefer_next_run(preferred)
    with control.connect() as db:
        assert not db.execute("SELECT 1 FROM run_queue_next").fetchone()
    with patch("tools.case_study_studio.control.subprocess.Popen", return_value=SimpleNamespace(pid=54321)) as spawn:
        control.tick()
        assert spawn.call_args.args[0][-1] == str(first)


def test_path_boundary_and_unfinished_evidence(control: Control, tmp_path: Path) -> None:
    with pytest.raises(APIError):
        safe_child(control.results, "../private-state/admin-code")
    (control.results / "symlink").symlink_to(tmp_path / "private-state")
    with pytest.raises(APIError):
        safe_child(control.results, "symlink/admin-code")
    with pytest.raises(APIError) as error:
        control.evidence(1, "drb2", "5")
    assert error.value.status == 409
    with pytest.raises(APIError) as error:
        control.task(1, "drb2", "../2")
    assert error.value.status == 404


def test_http_permissions_and_static_boundary(control: Control) -> None:
    server = StudioHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(ROOT / "tools/case_study_studio")))
    server.control = control
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def call(path: str, *, method: str = "GET", body: object = None, headers: dict | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        h = headers or {}
        if body is not None:
            h = {"Content-Type": "application/json", **h}
        conn.request(method, path, json.dumps(body) if body is not None else None, h)
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, data
    try:
        assert call("/api/runs")[0] == 401
        assert call("/api/runs", method="POST", body=request_config())[0] == 401
        assert call("/api/runs/1/cancel", method="POST", body={})[0] == 401
        assert call("/api/runs/1/tasks/drb2/2/ai-review")[0] == 401
        assert call("/api/runs/1/tasks/drb2/2/score")[0] == 401
        assert call("/api/runs/1/tasks/drb2/2/evidence-preview")[0] == 401
        assert call("/api/runs/1/tasks/drb2/2/records")[0] == 401
        assert call("/api/runs/1/tasks/drb2/2/records-preview")[0] == 401
        assert call("/api/runs/1/tasks/drb2/2/ai-review", method="POST", body={})[0] == 401
        assert call("/api/settings")[0] == 200
        assert b"runs.mjs" in call("/")[1]
        for name in ("/.env", "/control.py", "/evidence_preview.py", "/profiles/graph.yaml", "/runtime/case-study-studio/admin-code"):
            assert call(name)[0] == 404
        for name in ("evidence-loader.mjs", "evidence-worker.mjs", "evidence-cache.mjs"):
            assert call("/" + name)[0] == 200
        assert call("/api/settings", headers={"Host": "evil.example"})[0] == 403
        assert call("/api/settings", headers={"Origin": "http://evil.example"})[0] == 403
        status, raw = call("/api/session", method="POST", body={"name": "HTTP user"})
        assert status == 201
        identity = json.loads(raw)
        auth = {"Authorization": "Bearer " + identity["token"]}
        assert call("/api/runs", headers=auth)[0] == 200
        score_path = "/api/runs/1/tasks/drb2/2/score"
        assert call(score_path, headers=auth)[0] == 404
        from tools.case_study_studio.tests.test_score_details import save_score
        save_score(control)
        score_status, score_raw = call(score_path, headers=auth)
        assert score_status == 200 and json.loads(score_raw)["dimensions"][0]["items"][0]["reason"] == "Reason A"
        assert b"private-key" not in score_raw
        assert call(score_path, method="POST", body={}, headers=auth)[0] == 404
        assert call("/api/runs", method="POST", body=request_config(), headers={**auth, "Origin": "http://evil.example"})[0] == 403
        status, raw = call("/api/runs", method="POST", body=request_config(), headers=auth)
        assert status == 201
        run_id = json.loads(raw)["id"]
        status, raw = call(f"/api/runs/{run_id}/cancel", method="POST", body={}, headers=auth)
        assert status == 200 and json.loads(raw)["status"] == "cancelled"
        assert call("/api/runs/1/tasks/drb2/2/evidence", headers=auth)[1][:2] == b"\x1f\x8b"
        assert call("/api/runs/1/tasks/drb2/2/evidence-preview", headers=auth)[1][:2] == b"\x1f\x8b"
        assert call("/api/session", method="POST", body=[], headers=auth)[0] == 400
        ai_path = "/api/runs/1/tasks/drb2/2/ai-review"
        assert json.loads(call(ai_path, headers=auth)[1])["status"] == "not_started"
        assert call(ai_path, method="POST", body={"retry": "yes"}, headers=auth)[0] == 400
        assert call(ai_path, method="POST", body={"input": "/etc/passwd"}, headers=auth)[0] == 400
        from tools.ai_review.client import ReviewConfig
        with patch("tools.case_study_studio.review_queue.ReviewConfig.from_env", return_value=ReviewConfig(api_key="fake")):
            assert call(ai_path, method="POST", body={}, headers=auth)[0] == 202
        assert json.loads(call(ai_path, headers=auth)[1])["status"] == "queued"
        assert call(ai_path, method="PUT", body={"annotation": {}}, headers=auth)[0] == 404
        trial = control.task(1, "drb2", "2")[0]
        write(trial, "result.json", {"status": "agent_error"})
        for action in ("records", "records-preview"):
            status, raw = call("/api/runs/1/tasks/drb2/2/" + action, headers=auth)
            assert status == 200 and raw[:2] == b"\x1f\x8b"
        assert call("/api/runs/1/tasks/drb2/2/records", method="PUT", body={}, headers=auth)[0] == 404
        annotation_path = "/api/runs/1/tasks/drb2/2/annotation"
        body = {"revision": 0, "evidence_sha": "old-evidence", "annotation": {
            "status": "draft", "events": [], "dimensions": {}, "conclusion": {}}}
        for path, method, payload in (
            ("/api/runs/1/tasks/drb2/2/evidence", "GET", None),
            ("/api/runs/1/tasks/drb2/2/evidence-preview", "GET", None),
            (annotation_path, "GET", None), (annotation_path, "PUT", body),
            (ai_path, "GET", None), (ai_path, "POST", {"retry": True}),
        ):
            status, raw = call(path, method=method, body=payload, headers=auth)
            assert status == 409 and "正常完成" in json.loads(raw)["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
