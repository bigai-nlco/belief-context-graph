"""Offline coverage for report adapters, data boundaries, native BCG wiring and metrics."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from benchmarks.public.reports import drb2, drbench
from benchmarks.public.reports.prepare import prepare
from benchmarks.public.reports.report_scoring import ReportScoringContext, score_report_task
from benchmarks.public.reports.runtime import ReportPolicy, bind_report_tools, report_policy
from benchmarks.public.runner import run_reports
from frontier_agent.core.llm import LLMResponse
from frontier_agent.core.tool import tool

BLOCKED_URL = "https://www.mdpi.com/2073-445X/11/9/1529"
BLOCKED_TITLE = "The Local Land Finance Transformation with the Synergy of Increment"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _jsonl(path: Path, rows: list[dict]) -> Path:
    return _write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def make_drb2(root: Path) -> Path:
    rubric = {"info_recall": ["a", "b"], "analysis": ["c"], "presentation": ["d"]}
    return _jsonl(
        root / "deepresearch_bench_ii" / "tasks_and_rubrics.jsonl",
        [
            {
                "id": "task7",
                "idx": 1,
                "language": "zh",
                "theme": "Finance & Business",
                "description": "Land finance",
                "prompt": "请撰写关于土地财政的研究报告。",
                "content": {
                    "task": "请撰写关于土地财政的研究报告。",
                    "rubric": rubric,
                    "blocked": {
                        "title": BLOCKED_TITLE,
                        "authors": ["A"],
                        "urls": [BLOCKED_URL],
                    },
                },
                "license": "CC BY 4.0",
            },
            {
                "id": "task1+",
                "idx": 2,
                "language": "en",
                "theme": "Health",
                "description": "Health systems",
                "prompt": "Write a report on health systems.",
                "content": {"task": "x", "rubric": rubric, "blocked": {}},
                "license": "CC BY 4.0",
            },
        ],
    )


def make_drbench(root: Path) -> Path:
    data = root / "drbench"
    files = data / "tasks" / "DR0001" / "files"
    _write(
        files / "IN001_md" / "insight-report.md",
        "# Food safety\n\nLee's Market tracks 250 high-risk food products.\n",
    )
    _write(files / "IN001_md" / "qa_dict.json", '{"answer": "SECRET ANSWER"}')
    _write(files / "IN001_md" / "file_dict.json", "{}")
    # The env.json below names this file `budget.csv` (case mismatch, as in DR0038).
    _write(files / "DI001_csv" / "Budget.csv", "quarter,budget\nQ3,100\n")
    _jsonl(
        files / "IN002_email" / "roundcube_email_1.jsonl",
        [
            {
                "type": "user",
                "username": "ann",
                "first_name": "Ann",
                "last_name": "Lee",
                "email": "ann@lees.com",
                "password": "hunter2",
            },
            {
                "type": "email",
                "subject": "Quarterly Supplier Audit Results",
                "from": "ann@lees.com",
                "from_name": "Ann Lee",
                "to": ["bob@lees.com"],
                "date": "2025-01-02 10:00:00",
                "body": "Audit passed for 12 suppliers.",
            },
        ],
    )
    _jsonl(
        files / "IN003_mm" / "mattermost_chat_1.jsonl",
        [
            {"type": "team", "team": {"name": "ops-team", "display_name": "Ops"}},
            {
                "type": "channel",
                "channel": {
                    "team": "ops-team",
                    "name": "cold-chain",
                    "display_name": "Cold Chain",
                },
            },
            {
                "type": "user",
                "user": {"username": "bob", "first_name": "Bob", "password": "pw"},
            },
            {
                "type": "post",
                "post": {
                    "team": "ops-team",
                    "channel": "cold-chain",
                    "user": "bob",
                    "message": "Freezer outage fixed.",
                    "create_at": 1700000000000,
                },
            },
        ],
    )
    prefix = "drbench/data/tasks/DR0001/files"
    _write(
        data / "tasks" / "DR0001" / "config" / "env.json",
        json.dumps(
            {
                "env_files": [
                    {
                        "source": f"{prefix}/IN001_md/insight-report.md",
                        "destination": "shared/insight-report.md",
                        "app": "nextcloud",
                        "qa_type": "insight",
                    },
                    {
                        "source": f"{prefix}/DI001_csv/budget.csv",
                        "destination": "shared/Budget.csv",
                        "app": "file_system",
                        "qa_type": "distractor",
                    },
                    {
                        "source": f"{prefix}/IN002_email/roundcube_email_1.jsonl",
                        "destination": "shared/roundcube_email_1.jsonl",
                        "app": "email",
                        "qa_type": "insight",
                    },
                    {
                        "source": f"{prefix}/IN003_mm/mattermost_chat_1.jsonl",
                        "destination": "shared/mattermost_chat_1.jsonl",
                        "app": "mattermost",
                        "qa_type": "insight",
                    },
                ]
            }
        ),
    )
    _write(
        data / "tasks" / "DR0001" / "config" / "task.json",
        json.dumps(
            {
                "task_id": "DR0001",
                "dr_question": "How can Lee's Market improve food safety?",
                "date": "2025-08-27",
                "company_info": {"name": "Lee's Market", "industry": "Retail"},
                "persona": {
                    "name": "Emily",
                    "role": "Manager",
                    "password": "never-show-me",
                },
            }
        ),
    )
    _write(
        data / "tasks" / "DR0001" / "config" / "eval.json",
        json.dumps(
            {
                "dr_report_evaluation_qa": [
                    {
                        "id": "IN001",
                        "type": "enterprise_fact",
                        "qa_type": "insight",
                        "answer": "250 products",
                        "supporting_file_paths": ["shared/insight-report.md"],
                    },
                    {
                        "id": "EX0000",
                        "type": "external_fact",
                        "qa_type": "insight",
                        "answer": "FSMA 204",
                        "supporting_urls": ["https://example.com"],
                    },
                    {
                        "id": "DI001",
                        "type": "enterprise_fact",
                        "qa_type": "distractor",
                        "answer": "Q3 100",
                        "supporting_file_paths": ["shared/Budget.csv"],
                    },
                ]
            }
        ),
    )
    _write(
        data / "tasks" / "DR0001" / "info.json",
        json.dumps({"difficulty": "easy", "industry": "retail"}),
    )
    _write(data / "tasks" / "DR0000" / "info.json", json.dumps({"difficulty": "easy"}))
    subset = [{"task_id": "DR0000"}, {"task_id": "DR0001"}]
    _jsonl(data / "subsets" / "val.jsonl", subset)
    _jsonl(data / "subsets" / "minival.jsonl", subset)
    _write(data / "subsets" / "sanity.jsonl", "")
    return data


@pytest.fixture
def datasets(tmp_path: Path) -> Path:
    root = tmp_path / "datasets"
    make_drb2(root)
    make_drbench(root)
    return root


def test_adapters_load_original_branch_schemas(datasets):
    tasks = drb2.load_tasks(datasets)
    assert [task.task_id for task in tasks] == ["1", "2"]
    assert tasks[0].aliases == ("task7", "idx-1")
    assert "rubric" in tasks[0].reference and "rubric" not in tasks[0].metadata
    assert [task.task_id for task in drb2.load_tasks(datasets, language="en")] == ["2"]
    enterprise = drbench.load_tasks(datasets)
    assert [task.task_id for task in enterprise] == ["DR0001"]
    assert Path(enterprise[0].reference["files"][1]["source"]).name == "Budget.csv"
    assert "password" not in enterprise[0].metadata["context"]["persona"]


def test_staging_excludes_grading_material_and_credentials(datasets, tmp_path):
    task = drbench.load_tasks(datasets)[0]
    policy = ReportPolicy(task, tmp_path / "workspace", tmp_path / "tools.jsonl")
    text = "\n".join(file.read_text() for file in policy.allowed_files)
    for secret in (
        "SECRET ANSWER",
        "hunter2",
        "never-show-me",
        "qa_type",
        "distractor",
        "FSMA 204",
    ):
        assert secret not in text
        assert secret not in policy.instruction()
        assert secret not in policy.prompt
    assert "From: Ann Lee <ann@lees.com>" in text
    assert "(User: bob, Team: ops-team, Channel: cold-chain)" in text
    assert len(policy.mapping) == 4
    assert drbench.ensure_rendered(task) == drbench.ensure_rendered(task)


@pytest.mark.parametrize(
    "source,destination",
    [
        ("/etc/passwd", "shared/passwd"),
        ("tasks/DR0001/files/IN001_md/qa_dict.json", "shared/public.json"),
        ("tasks/DR0001/files/IN001_md/insight-report.md", "../escaped.md"),
        ("tasks/DR0001/files/IN001_md/insight-report.md", "shared/eval.json"),
    ],
)
def test_bad_file_manifests_fail_closed(datasets, source, destination):
    env = datasets / "drbench/tasks/DR0001/config/env.json"
    _write(env, json.dumps({"env_files": [{"source": source, "destination": destination}]}))
    with pytest.raises(drbench.DRBenchDataError):
        drbench.load_tasks(datasets)


@pytest.mark.asyncio
async def test_file_tools_are_confined_and_failed_reads_do_not_count(datasets, tmp_path):
    task = drbench.load_tasks(datasets)[0]
    policy = ReportPolicy(task, tmp_path / "workspace", tmp_path / "trace.jsonl")
    tools = {entry.name: entry for entry in policy.bind([])}
    read = tools["read_file"]
    assert "Error" in await read.ainvoke({"path": "../eval.json"})
    assert "Error" in await read.ainvoke({"path": "/etc/passwd"})
    assert "Error" in await read.ainvoke(
        {"path": str(datasets / "drbench/tasks/DR0001/config/eval.json")}
    )
    assert "250" in await read.ainvoke({"path": "/workspace/shared/insight-report.md.md"})
    result = await tools["grep_search"].ainvoke({"pattern": "audit"})
    assert "roundcube_email_1.jsonl.md" in result
    metrics, errors = score_report_task(
        task,
        "250 products [insight-report.md].",
        ReportScoringContext(
            tool_trace=policy.trace,
            citation_keys=policy.citation_keys,
        ),
    )
    assert not errors
    assert metrics["file_read_recall"] == pytest.approx(1 / 3)
    assert metrics["file_surfaced_recall"] == pytest.approx(2 / 3)
    assert metrics["citation_recall"] == pytest.approx(1 / 3)
    assert not any("correct" in key or key == "accuracy" for key in metrics)


@pytest.mark.asyncio
async def test_policy_inherits_to_children_but_does_not_leak_to_other_tasks(datasets, tmp_path):
    @tool
    async def bash(command: str) -> str:
        """An unsafe tool that must never be exposed in report runs."""
        raise AssertionError(command)

    file_policy = ReportPolicy(
        drbench.load_tasks(datasets)[0], tmp_path / "a", tmp_path / "a.jsonl"
    )
    web_policy = ReportPolicy(drb2.load_tasks(datasets)[0], tmp_path / "b", tmp_path / "b.jsonl")

    async def child():
        await asyncio.sleep(0)
        return {entry.name for entry in bind_report_tools([bash])}

    async def parent(policy):
        with report_policy(policy):
            return await asyncio.create_task(child())

    files, web = await asyncio.gather(parent(file_policy), parent(web_policy))
    assert files == {"read_file", "grep_search", "glob_search"}
    assert web == {"web_search", "web_fetch", "read_source", "find_in_source", "run_python_code"}
    assert bind_report_tools([bash]) == [bash]


@pytest.mark.asyncio
async def test_drb2_blocks_search_and_redirect_without_disclosing_reference(
    datasets, tmp_path, monkeypatch
):
    from plugins.tools.web_search import web_search

    policy = ReportPolicy(drb2.load_tasks(datasets)[0], tmp_path / "ws", tmp_path / "trace")
    calls = []

    async def search(**kwargs):
        calls.append(kwargs)
        return f"Secret snippet\n{BLOCKED_URL}\n{BLOCKED_TITLE}"

    monkeypatch.setattr(web_search, "func", search)
    tools = {entry.name: entry for entry in policy.bind([])}
    refused = await tools["web_search"].ainvoke({"q": "land finance"})
    assert "BLOCKED" in refused and "Secret snippet" not in refused
    assert BLOCKED_TITLE not in refused and BLOCKED_URL not in refused
    await tools["web_search"].ainvoke({"q": BLOCKED_TITLE})
    assert len(calls) == 1

    from benchmarks.public.reports import runtime

    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": BLOCKED_URL})

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        runtime.httpx,
        "AsyncClient",
        lambda **kw: original_client(transport=httpx.MockTransport(handler), **kw),
    )

    async def vetted(url):
        return "", ()

    monkeypatch.setattr(runtime, "vet_public_url", vetted)
    assert "BLOCKED" in await policy.fetch_one("https://example.org/redirect")
    assert seen == ["https://example.org/redirect"]
    assert BLOCKED_TITLE not in policy.prompt
    assert BLOCKED_URL not in policy.instruction()


@pytest.mark.asyncio
async def test_budgets_shared_across_tool_bindings(datasets, tmp_path, monkeypatch):
    from plugins.tools.web_search import web_search

    calls = []

    async def search(**kwargs):
        calls.append(kwargs)
        await asyncio.sleep(0)
        return "Public information: https://example.org/public"

    monkeypatch.setattr(web_search, "func", search)
    policy = ReportPolicy(
        drb2.load_tasks(datasets)[0], tmp_path / "ws", tmp_path / "trace", search_calls=2
    )
    main, sub = policy.bind([])[0], policy.bind([])[0]
    results = await asyncio.gather(main.ainvoke({"q": ["a", "b"]}), sub.ainvoke({"q": "c"}))
    assert len(calls) == 2 and any("budget exhausted" in result for result in results)


@pytest.mark.asyncio
async def test_zero_search_budget_is_unlimited_across_bindings(datasets, tmp_path, monkeypatch):
    from plugins.tools.web_search import web_search

    calls = []

    async def search(**kwargs):
        calls.append(kwargs)
        await asyncio.sleep(0)
        return "Public information: https://example.org/public"

    monkeypatch.setattr(web_search, "func", search)
    policy = ReportPolicy(
        drb2.load_tasks(datasets)[0], tmp_path / "ws", tmp_path / "trace", search_calls=0
    )
    bindings = [{entry.name: entry for entry in policy.bind([])} for _ in range(3)]
    results = await asyncio.gather(*(
        binding["web_search"].ainvoke({"q": [f"query-{i}-{j}" for j in range(10)]})
        for i, binding in enumerate(bindings)
    ))
    assert len(calls) == 30
    assert policy.search_remaining is None
    assert all("budget exhausted" not in result for result in results)
    # Unlimited requests do not bypass benchmark source restrictions.
    refused = await bindings[0]["web_search"].ainvoke({"q": BLOCKED_TITLE})
    assert "BLOCKED" in refused and len(calls) == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("budget,expected", [(0, 35), (2, 2)])
async def test_fetch_budget_unlimited_and_finite_across_bindings(
    datasets, tmp_path, monkeypatch, budget, expected
):
    from benchmarks.public.reports import runtime

    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, text="Public evidence.")

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        runtime.httpx, "AsyncClient",
        lambda **kw: original_client(transport=httpx.MockTransport(handler), **kw),
    )

    async def vetted(url):
        return "", ()

    monkeypatch.setattr(runtime, "vet_public_url", vetted)
    policy = ReportPolicy(
        drb2.load_tasks(datasets)[0], tmp_path / "ws", tmp_path / "trace", fetch_calls=budget
    )
    bindings = [{entry.name: entry for entry in policy.bind([])} for _ in range(2)]
    results = await asyncio.gather(
        bindings[0]["web_fetch"].ainvoke({"url": [f"https://example.org/{i}" for i in range(20)]}),
        bindings[1]["web_fetch"].ainvoke({"url": [f"https://example.org/{i}" for i in range(20, 35)]}),
    )
    assert len(calls) == expected
    assert "\n\n".join(results).count("Fetch budget exhausted.") == 35 - expected
    assert policy.fetch_remaining == (None if budget == 0 else 0)
    assert "BLOCKED" in await policy.fetch_one(BLOCKED_URL)
    assert len(calls) == expected


@pytest.mark.parametrize("option", ["search_calls", "fetch_calls"])
def test_report_policy_rejects_negative_budgets(datasets, tmp_path, option):
    with pytest.raises(ValueError, match="nonnegative"):
        ReportPolicy(
            drb2.load_tasks(datasets)[0], tmp_path / "ws", tmp_path / "trace", **{option: -1}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("budget,expected", [(0, 3), (1, 1)])
async def test_serper_fetch_uses_proxy_and_shared_budget(
    datasets, tmp_path, monkeypatch, budget, expected,
):
    from benchmarks.public.reports import runtime
    from frontier_agent.infra import config

    monkeypatch.setattr(config, "get_config", lambda: SimpleNamespace(
        serper_api_key="test-key", serper_base_url="http://search.internal:9999",
    ))
    monkeypatch.delenv("SERPER_SCRAPE_ENDPOINT", raising=False)
    seen = []

    def handler(request):
        seen.append(request)
        assert str(request.url) == "http://search.internal:9999/scrape"
        assert request.method == "POST" and request.headers["X-API-KEY"] == "test-key"
        assert json.loads(request.content)["includeMarkdown"] is True
        return httpx.Response(200, json={"markdown": "# Evidence\n" + "a" * 100})

    original_client = httpx.AsyncClient
    monkeypatch.setattr(runtime.httpx, "AsyncClient", lambda **kw: original_client(
        transport=httpx.MockTransport(handler), **kw,
    ))

    async def vetted(url):
        return "", ()

    monkeypatch.setattr(runtime, "vet_public_url", vetted)
    policy = ReportPolicy(
        drb2.load_tasks(datasets)[0], tmp_path / "ws", tmp_path / "trace",
        fetch_provider="serper", fetch_calls=budget, fetch_chars=20,
    )
    bindings = [{t.name: t for t in policy.bind([])} for _ in range(2)]
    results = await asyncio.gather(
        bindings[0]["web_fetch"].ainvoke({"url": ["https://example.org/a", "https://example.org/b"]}),
        bindings[1]["web_fetch"].ainvoke({"url": "https://example.org/c"}),
    )
    assert len(seen) == expected
    assert "\n".join(results).count("Fetch budget exhausted") == 3 - expected
    fetched = [e for e in policy.trace if e["ok"]]
    refused = [e for e in policy.trace if not e["ok"]]
    assert len(fetched) == expected and len(refused) == 3 - expected
    assert all(e["provider"] == "serper" and e["http_status"] == 200 for e in fetched)
    assert all("# Evidence\n" in e["result"] and "truncated" in e["result"] for e in fetched)
    assert all(e["outcome"] == "budget_exhausted" and "http_status" not in e for e in refused)
    assert "test-key" not in (tmp_path / "trace").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", [
    "blocked_request", "private_request", "blocked_metadata", "blocked_text",
    "private_metadata", "empty", "http_error", "invalid_json", "service_redirect",
])
async def test_serper_fetch_rejects_unsafe_or_failed_responses(
    datasets, tmp_path, monkeypatch, scenario,
):
    from benchmarks.public.reports import runtime
    from frontier_agent.infra import config

    monkeypatch.setattr(config, "get_config", lambda: SimpleNamespace(
        serper_api_key="test-key", serper_base_url="http://unused.internal",
    ))
    monkeypatch.setenv("SERPER_SCRAPE_ENDPOINT", "http://scrape.internal/read")
    seen = []

    def handler(request):
        seen.append(request)
        assert str(request.url) == "http://scrape.internal/read"
        if scenario == "http_error":
            return httpx.Response(429, text=BLOCKED_TITLE + " test-key")
        if scenario == "invalid_json":
            return httpx.Response(200, text="not-json")
        if scenario == "service_redirect":
            return httpx.Response(302, headers={"location": "http://elsewhere.internal"})
        payload = {"markdown": "Public evidence", "metadata": {}}
        if scenario == "blocked_metadata":
            payload["metadata"] = {"title": BLOCKED_TITLE, "url": BLOCKED_URL}
        elif scenario == "private_metadata":
            payload["metadata"] = {"url": "http://127.0.0.1/admin"}
        elif scenario == "blocked_text":
            payload["text"] = BLOCKED_TITLE
        elif scenario == "empty":
            payload = {"message": "Unable to fetch"}
        return httpx.Response(200, json=payload)

    original_client = httpx.AsyncClient
    monkeypatch.setattr(runtime.httpx, "AsyncClient", lambda **kw: original_client(
        transport=httpx.MockTransport(handler), **kw,
    ))

    async def vetted(url):
        return ("private" if "127.0.0.1" in url else ""), ()

    monkeypatch.setattr(runtime, "vet_public_url", vetted)
    policy = ReportPolicy(
        drb2.load_tasks(datasets)[0], tmp_path / "ws", tmp_path / "trace",
        fetch_provider="serper",
    )
    url = {"blocked_request": BLOCKED_URL, "private_request": "http://127.0.0.1/admin"}.get(
        scenario, "https://example.org/article",
    )
    result = await policy.fetch_one(url)
    assert not policy.trace[-1]["ok"]
    assert "test-key" not in result and BLOCKED_TITLE not in result
    assert "Public evidence" not in result
    assert len(seen) == (0 if scenario in {"blocked_request", "private_request"} else 1)
    if scenario == "http_error":
        assert "HTTP 429" in result and policy.trace[-1]["http_status"] == 429


@pytest.mark.parametrize("search,fetch", [(0, 0), (0, 30), (20, 0)])
def test_report_cli_accepts_unlimited_budgets(datasets, tmp_path, monkeypatch, search, fetch):
    observed = []

    async def run(args, tasks):
        observed.append((args.search_calls, args.fetch_calls, len(tasks)))

    monkeypatch.setattr(run_reports, "run", run)
    monkeypatch.setattr(sys, "argv", [
        "run_reports", "run", "drb2", "--data-root", str(datasets),
        "--out", str(tmp_path / "out"), "--dry-run",
        "--search-calls", str(search), "--fetch-calls", str(fetch),
    ])
    run_reports.main()
    assert observed == [(search, fetch, 2)]


@pytest.mark.parametrize("option", ["--search-calls", "--fetch-calls"])
def test_report_cli_rejects_negative_budgets(datasets, tmp_path, monkeypatch, capsys, option):
    monkeypatch.setattr(sys, "argv", [
        "run_reports", "run", "drb2", "--data-root", str(datasets),
        "--out", str(tmp_path / "out"), "--dry-run", option, "-1",
    ])
    with pytest.raises(SystemExit) as exc:
        run_reports.main()
    assert exc.value.code == 2
    assert f"{option} must be nonnegative" in capsys.readouterr().err


def test_selection_dry_run_and_prepare_do_not_call_models(datasets, tmp_path, monkeypatch, capsys):
    parsed = run_reports.parser().parse_args(
        [
            "run",
            "drb2",
            "--data-root",
            str(datasets),
            "--task-ids",
            "drb2:2,1",
            "--seed",
            "42",
            "--limit",
            "1",
            "--out",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    tasks = run_reports.load_tasks(parsed)
    assert [task.task_id for task in tasks] == ["2"]
    asyncio.run(run_reports.run(parsed, tasks))
    assert not (tmp_path / "out").exists()
    assert "official_judge" in capsys.readouterr().out
    parsed.task_ids = "drbench:DR0001"
    with pytest.raises(ValueError, match="different benchmark"):
        run_reports.load_tasks(parsed)
    verified = prepare(drb2.NAME, datasets, download=False)
    assert verified.tasks == 2
    assert (datasets / drb2.NAME / "MANIFEST.json").exists()


def test_reimporting_prepared_data_never_removes_its_own_source(datasets):
    first = prepare(drb2.NAME, datasets, source=datasets / drb2.NAME, download=False)
    second = prepare(drbench.NAME, datasets, source=datasets / drbench.NAME, download=False)
    assert first.tasks == 2 and second.tasks == 1
    assert len(drbench.load_tasks(datasets)) == 1
    assert (datasets / "drbench/tasks/DR0001/config/eval.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["default", "simple_default", "benchmark_default", "quest"])
async def test_default_report_mode_needs_no_graph_and_records_zero_graph_usage(datasets, tmp_path, monkeypatch, mode):
    profile = _write(tmp_path / "default.yaml", f"llm:\n  model: offline-fixture\nagent:\n  context_mode: {mode}\n  max_input_tokens: 57344\n  bcg:\n    url: invalid-unused-url\n")
    args = run_reports.parser().parse_args([
        "run", "drb2", "--data-root", str(datasets), "--pipeline", "stateful-react-agent",
        "--profile", str(profile), "--out", str(tmp_path / "default-out"),
    ])
    tasks = run_reports.load_tasks(args)
    config = run_reports.build_config(args, tasks)
    assert config["mode"] == mode and config["graph_url"] is None
    assert config["recent_turns"] is None and config["graph_chars"] == 0

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def run(self, instruction, **kwargs):
            assert kwargs["meta"]["profile_overrides"]["agent"]["context_mode"] == mode
            return {"final_answer": "# Report\nEvidence-based answer.\n## References\nhttps://example.org/source"}

    async def worker(task_id, actual, output, sem):
        task = next(task for task in tasks if task.task_id == task_id)
        trial = output / "trials" / task_id
        _jsonl(trial / "agent/trajectories/react_agent.jsonl", [
            {"t": "llm", "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
        ])
        await run_reports.execute_task(task, actual, trial, session_factory=Session)

    def no_http(*args, **kwargs):
        raise AssertionError("Default must skip the Graph health check")
    monkeypatch.setattr(httpx, "AsyncClient", no_http)
    monkeypatch.setattr(run_reports, "run_worker", worker)
    await run_reports.run(args, tasks)
    from workflows._shared.case_study import CASE_NAME, read_bundle
    for task in tasks:
        trial = args.out / "trials" / task.task_id
        result = json.loads((trial / "result.json").read_text())
        assert result["mode"] == mode and result["graph_records"] is None
        assert result["usage"]["graph"] == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        assert result["usage"]["combined"] == result["usage"]["agent"]
        bundle = read_bundle(trial / CASE_NAME)["cases"][0]
        assert bundle["mode"] == mode
        assert not any("Graph" in warning for warning in bundle["warnings"])
    args.pipeline = "agent_team"
    with pytest.raises(ValueError, match="only by stateful-react-agent"):
        run_reports.build_config(args, tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "window"), [("bcg_compaction", 3),
                                              ("bcg_compaction", "all")])
async def test_full_graph_report_mode_keeps_health_usage_and_export(datasets, tmp_path, monkeypatch, mode, window):
    profile = _write(tmp_path / "full-graph.yaml", "llm:\n  model: offline-fixture\nagent:\n  context_mode: bcg_compaction\n  bcg:\n    url: http://graph.test\n    retrieval: compaction\n    graph_chars: 6600\n")
    args = run_reports.parser().parse_args([
        "run", "drb2", "--data-root", str(datasets), "--pipeline", "stateful-react-agent",
        "--profile", str(profile), "--out", str(tmp_path / "full-graph-out"),
        *(["--compaction-turns", str(window)] if mode == "bcg_compaction" else []),
    ])
    tasks = run_reports.load_tasks(args)
    config = run_reports.build_config(args, tasks)
    assert config["mode"] == mode and config["graph_url"] == "http://graph.test"
    assert config["recent_turns"] == (0 if mode == "bcg_compaction" else 2) and config["graph_chars"] is None
    if mode == "bcg_compaction":
        assert config["compaction_turns"] == window and config["task_state_enabled"]
    requests = []
    client = httpx.AsyncClient

    def health(request):
        requests.append(str(request.url))
        return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(health), **kwargs))

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def run(self, instruction, **kwargs):
            assert kwargs["meta"]["profile_overrides"]["agent"]["context_mode"] == mode
            if mode == "bcg_compaction":
                assert kwargs["meta"]["profile_overrides"]["agent"]["bcg"]["compaction_turns"] == window
            return {"final_answer": "# Report\nEvidence-based answer.\n## References\nhttps://example.org/source"}

    async def worker(task_id, actual, output, sem):
        task = next(task for task in tasks if task.task_id == task_id)
        trial = output / "trials" / task_id
        _jsonl(trial / "agent/trajectories/react_agent.jsonl", [
            {"t": "llm", "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
        ])
        _write(trial / "agent/bcg/state.json", json.dumps({"problem_id": task_id, "snapshot": {
            "nodes": [{"id": 1, "belief": "Recorded fact"}], "relations": [],
            "token_usage": {"llm_totals": {"input_tokens": 30, "output_tokens": 10, "total_tokens": 40}},
        }}))
        await run_reports.execute_task(task, actual, trial, session_factory=Session)

    monkeypatch.setattr(run_reports, "run_worker", worker)
    await run_reports.run(args, tasks)
    assert requests == ["http://graph.test/health"]
    from workflows._shared.case_study import CASE_NAME, read_bundle

    for task in tasks:
        trial = args.out / "trials" / task.task_id
        result = json.loads((trial / "result.json").read_text())
        assert result["mode"] == mode and result["graph_records"] == "agent/"
        assert result["usage"]["graph"]["total_tokens"] == 40
        assert result["usage"]["combined"]["total_tokens"] == 160
        assert read_bundle(trial / CASE_NAME)["cases"][0]["mode"] == mode
    args.pipeline = "agent_team"
    with pytest.raises(ValueError, match="only by stateful-react-agent"):
        run_reports.build_config(args, tasks)


@pytest.mark.parametrize("window", [3, "all"])
def test_compaction_task_state_filter_cli_and_profile_preservation(datasets, tmp_path, window):
    profile = _write(
        tmp_path / "compact.yaml",
        "llm:\n  model: offline-fixture\nagent:\n  context_mode: bcg_compaction\n  bcg:\n    url: http://graph.test\n    compaction_task_state_filter: true\n    compaction_task_state_hops: 3\n",
    )
    # Omitting --compaction-task-state-filter must NOT reset the profile's true setting to False.
    args_profile = run_reports.parser().parse_args([
        "run", "drb2", "--data-root", str(datasets), "--pipeline", "stateful-react-agent",
        "--profile", str(profile), "--compaction-turns", str(window), "--out", str(tmp_path / "out1"),
    ])
    tasks = run_reports.load_tasks(args_profile)
    cfg_profile = run_reports.build_config(args_profile, tasks)
    assert cfg_profile["compaction_turns"] == window
    assert cfg_profile["compaction_task_state_filter"] is True
    assert cfg_profile["compaction_task_state_hops"] == 3

    # Explicit CLI flags also work and reject non-compaction modes.
    args_cli = run_reports.parser().parse_args([
        "run", "drb2", "--data-root", str(datasets), "--pipeline", "stateful-react-agent",
        "--profile", str(profile), "--compaction-turns", str(window),
        "--compaction-task-state-filter", "--compaction-task-state-hops", "1",
        "--out", str(tmp_path / "out2"),
    ])
    cfg_cli = run_reports.build_config(args_cli, tasks)
    assert cfg_cli["compaction_task_state_filter"] is True and cfg_cli["compaction_task_state_hops"] == 1

    non_compaction = _write(tmp_path / "bcg.yaml", profile.read_text().replace("bcg_compaction", "bcg"))
    bad_args = run_reports.parser().parse_args([
        "run", "drb2", "--data-root", str(datasets), "--pipeline", "stateful-react-agent",
        "--profile", str(non_compaction), "--compaction-task-state-filter",
        "--out", str(tmp_path / "out3"),
    ])
    with pytest.raises(ValueError, match="requires BCG Compaction mode"):
        run_reports.build_config(bad_args, tasks)


@pytest.mark.parametrize("graph_usage", [
    {"input_tokens": 30, "output_tokens": 10},
    {"totals": {"input_tokens": 30, "output_tokens": 10}},
    {
        "totals": {"input_tokens": 530, "output_tokens": 10, "total_tokens": 540},
        "llm_totals": {"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
    },
])
def test_usage_counts_llm_events_once_and_keeps_missing_values_unknown(tmp_path, graph_usage):
    root = tmp_path / "agent/trajectories"
    _jsonl(
        root / "main.jsonl",
        [
            {"t": "llm", "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
            {"t": "tool_result", "usage": {"total_tokens": 9999}},
        ],
    )
    _write(root / "main.json", json.dumps({"messages": [{"usage": {"total_tokens": 9999}}]}))
    _write(
        root / "bcg_team/g_a/state.json",
        json.dumps(
            {
                "problem_id": "one",
                "snapshot": {"token_usage": graph_usage},
            }
        ),
    )
    usage = run_reports.collect_usage(tmp_path)
    assert usage["agent"]["total_tokens"] == 120
    assert usage["graph"]["total_tokens"] == 40
    assert usage["combined"]["total_tokens"] == 160
    _jsonl(root / "sub.jsonl", [{"t": "llm"}])
    assert run_reports.collect_usage(tmp_path)["combined"]["total_tokens"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["no_tool", "context_limit_reached", "llm_error", "aborted"])
async def test_worker_preserves_whole_report_and_never_passes_reference(datasets, tmp_path, stop):
    task = drb2.load_tasks(datasets)[0]
    report = "# 完整报告\n正文\n## References\nhttps://example.org/source"

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def run(self, instruction, **kwargs):
            assert "rubric" not in kwargs["meta"]
            assert BLOCKED_TITLE not in json.dumps(kwargs, ensure_ascii=False)
            assert instruction == task.question
            assert "COMPLETE research report" in kwargs["meta"]["_sys_prompt_addendum"]
            return {"final_answer": report, "stopped_by": stop,
                    "llm_error": "Maximum context length exceeded" if stop == "llm_error" else "",
                    "llm_error_reason": "non_transient" if stop == "llm_error" else ""}

    config = {
        "pipeline": "agent_team",
        "profile": "benchmark",
        "search_calls": 20,
        "fetch_calls": 30,
        "fetch_chars": 20000,
    }
    result = await run_reports.execute_task(
        task, config, tmp_path / "trial", session_factory=Session
    )
    assert (tmp_path / "trial/report.md").read_text() == report
    expected_status = "agent_error" if stop in {"llm_error", "aborted"} else "completed"
    assert result["status"] == expected_status
    if stop == "llm_error":
        assert result["error"] == "Maximum context length exceeded"
        assert result["llm_error_reason"] == "non_transient"
    elif stop == "aborted":
        assert result["error"] == "aborted"
    else:
        assert result["error"] is None
    assert result["official_score"] is None and result["scoring_status"] == "official_pending"
    assert "reference" not in result and "ground_truth" not in result
    from workflows._shared.case_study import CASE_NAME, read_bundle

    bundle = read_bundle(tmp_path / "trial" / CASE_NAME)
    imported = json.loads(bundle["cases"][0]["files"][0]["text"])
    assert imported["final_response"] == report
    assert imported["question"] == task.question
    assert imported["status"] == expected_status
    assert "reference" not in imported and "ground_truth" not in imported


@pytest.mark.asyncio
async def test_no_visible_answer_cannot_publish_or_grade_an_old_tool_preamble(datasets, tmp_path):
    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def run(self, *args, **kwargs):
            return {"stopped_by": "no_visible_answer", "final_content": "I will search for more sources."}

    task = drb2.load_tasks(datasets)[0]
    config = {"pipeline": "stateful-react-agent", "profile": "benchmark",
              "search_calls": 20, "fetch_calls": 30, "fetch_chars": 20000}
    trial = tmp_path / "trial"
    result = await run_reports.execute_task(task, config, trial, session_factory=Session)
    assert result["status"] == "empty_report" and result["error"] == "no_visible_answer"
    assert result["scoring_status"] == "not_judged"
    assert result["official_score"] is None and (trial / "report.md").read_text() == ""


@pytest.mark.parametrize("pipeline", ["stateful-react-agent", "agent_team"])
@pytest.mark.asyncio
async def test_report_reaches_real_bcg_nodes_and_team_specialists(
    datasets, tmp_path, monkeypatch, pipeline
):
    from test_team_bcg import Graph, call

    from frontier_agent.components.agent_bus import AgentBus
    from frontier_agent.core.runtime import registry
    from frontier_agent.core.runtime.registries.agents import AgentRegistry
    from frontier_agent.core.runtime.registries.workflows import WorkflowContext
    from frontier_agent.core.runtime.resources.manager import ResourceManager
    from frontier_agent.scheduling.pipeline_registry import PipelineRegistry
    from plugins.tools import get_builtin_tools
    from workflows.agent_team import register
    from workflows.agent_team.nodes import main_agent as team_node
    from workflows.stateful_react_agent.bcg import runtime
    from workflows.stateful_react_agent.nodes import main_agent as react_node

    class Provider:
        model = "offline"

        def __init__(self):
            self.calls = Counter()
            self.inputs = []

        async def chat(self, messages, **kwargs):
            names = [t["function"]["name"] for t in kwargs.get("tools", [])]
            self.inputs.append((names, copy.deepcopy(messages)))
            assert not set(names) & {
                "bash",
                "run_python_code",
                "web_search",
                "web_fetch",
                "download_file",
            }
            assert "read_file" in names and "glob_search" in names
            assert "Report benchmark contract" in str(messages[:3])
            assert "SECRET ANSWER" not in str(messages)
            role = (
                "main"
                if "create_subagent" in names
                else "sub"
                if "submit_report" in names
                else "react"
            )
            self.calls[role] += 1
            n = self.calls[role]
            if role == "main":
                if n == 1:
                    return LLMResponse(
                        content="Delegate file review",
                        tool_calls=[
                            call(
                                "c",
                                "create_subagent",
                                {"agents": [{"name": "reader", "system_prompt": "Review files"}]},
                            )
                        ],
                    )
                if n == 2:
                    return LLMResponse(
                        content="Assign research",
                        tool_calls=[
                            call(
                                "a",
                                "assign_task",
                                {
                                    "tasks": [
                                        {
                                            "agent": "reader",
                                            "prompt": "Read enterprise files and report",
                                        }
                                    ]
                                },
                            )
                        ],
                    )
                if n in (3, 4):
                    return LLMResponse(
                        content="Collect evidence",
                        tool_calls=[call(f"wait{n}", "collect_reports", {"timeout": 1})],
                    )
                return LLMResponse(
                    content="# Research report\n250 products [insight-report.md].\n## References\ninsight-report.md"
                )
            if n <= 4:
                return LLMResponse(
                    content=f"Inspect evidence {n}",
                    tool_calls=[
                        call(f"read{n}", "read_file", {"path": "shared/insight-report.md.md"})
                    ],
                )
            report = "Scope: food safety\nFinding: 250 products.\nEvidence: [insight-report.md].\nConfidence: 0.8"
            return (
                LLMResponse(content=report)
                if role == "react"
                else LLMResponse(
                    content="Report ready",
                    tool_calls=[call("report", "submit_report", {"content": report})],
                )
            )

    from collections import Counter

    provider, graph = Provider(), Graph(task_state=True)
    monkeypatch.setenv("SANDBOX_BACKEND", "native")
    for directory in ("workspace", "outputs", "inputs"):
        (tmp_path / directory).mkdir()
        monkeypatch.setenv(f"FRONTIER_AGENT_{directory.upper()}_DIR", str(tmp_path / directory))
    profile = {
        "llm": {"max_tokens": 2048},
        "agent": {
            "bcg": {"retrieval": "compaction"},
            "planning_mode": False,
            "reporter": False,
            "main_max_turns": 20,
            "sub_max_turns": 20,
            "main_agent_tools": ["create_subagent", "assign_task", "collect_reports"],
            "sub_agent_tools": ["submit_report", "bash"],
            "sub_stuck_target_hint_after": 0,
            "reasoning_only_timeout_s": 0,
            "reasoning_only_max_tokens": 0,
            "logical_call_timeout_s": 0,
            "salvage_infra_errors": False,
        },
    }
    monkeypatch.setattr(
        team_node, "_resolve_llm_and_profile", lambda *a, **kw: (provider, profile, None)
    )
    monkeypatch.setattr(
        react_node, "_resolve_llm_and_profile", lambda *a, **kw: (provider, profile, None)
    )
    monkeypatch.setattr(runtime, "HttpGraphBackend", lambda *a: graph)
    task = drbench.load_tasks(datasets)[0]
    policy = ReportPolicy(task, tmp_path / "corpus", tmp_path / "tools.jsonl")
    saved = registry.snapshot()
    try:
        registry.clear()
        agents = AgentRegistry()
        register(WorkflowContext(PipelineRegistry(), agents))
        registry.register(AgentRegistry, agents)
        resources = ResourceManager(provider, get_builtin_tools())
        registry.register(ResourceManager, resources)
        registry.register(AgentBus, AgentBus(agent_registry=agents, resource_manager=resources))
        with report_policy(policy):
            node = (
                team_node.main_agent_node
                if pipeline == "agent_team"
                else react_node.react_agent_node
            )
            result = await asyncio.wait_for(
                node(
                    {
                        "original_question": policy.instruction(),
                        "language": "en",
                        "metadata": {
                            "_trial_dir": str(tmp_path / "trial"),
                            "_sys_prompt_addendum": policy.prompt,
                        },
                    },
                    SimpleNamespace(task_id="offline-report-bcg"),
                ),
                30,
            )
    finally:
        registry.restore(saved)
    assert "250" in result["final_answer"]
    assert policy.trace and any("250" in event["result"] for event in policy.trace)
    assert graph.turns and graph.closed
    if pipeline == "agent_team":
        assert provider.calls["sub"] == 5
        assert len(result["bcg_team"]["graphs"]) == 2
    assert any("<belief_graph>" in str(messages) for _, messages in provider.inputs)


def test_cli_subprocess_end_to_end_without_paid_apis(datasets, tmp_path):
    """Actual CLI -> subprocess -> BenchmarkSession -> BCG ReAct -> local HTTP doubles."""
    from test_team_bcg import Graph, call

    graph = Graph(task_state=True)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, value, status=200):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply({"status": "ok"})
            else:
                self.reply({"error": "not found"}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.split("?", 1)[0] == "/v1/chat/completions":
                calls.append(body)
                names = [item["function"]["name"] for item in body.get("tools", [])]
                assert "read_file" in names and "bash" not in names
                assert "SECRET ANSWER" not in str(body)
                number = len(calls)
                message = {"role": "assistant", "content": f"Inspecting the evidence {number}."}
                if number <= 4:
                    message["tool_calls"] = [
                        call(f"read{number}", "read_file", {"path": "shared/insight-report.md.md"})
                    ]
                else:
                    message["content"] = (
                        "# Research report\nLee's Market tracks 250 high-risk products [insight-report.md].\n## References\ninsight-report.md"
                    )
                self.reply(
                    {
                        "id": f"chatcmpl-{number}",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "offline-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": "tool_calls" if number <= 4 else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "total_tokens": 120,
                        },
                    }
                )
            elif self.path == "/turns":
                pid = body[0]["problem_id"]
                snapshot = asyncio.run(graph.push(pid, body))
                self.reply({"pushed": len(body), "latest": {pid: snapshot}})
            else:
                self.reply({"error": "not found"}, 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    profile = _write(
        tmp_path / "offline.yaml",
        f"""
llm:
  provider: openai
  model: offline-model
  api_key: offline-placeholder
  base_url: {base}/v1
  max_tokens: 2048
agent:
  main_max_turns: 10
  reporter: false
  salvage_infra_errors: false
  reasoning_only_timeout_s: 0
  reasoning_only_max_tokens: 0
  logical_call_timeout_s: 0
  bcg:
    retrieval: compaction
    url: {base}
    timeout: 5
    recent_turns: 2
""",
    )
    output = tmp_path / "out"
    env = {
        **os.environ,
        "SANDBOX_BACKEND": "native",
        "OPENAI_API_KEY": "offline-placeholder",
        "OPENAI_BASE_URL": base + "/v1",
        "OPENAI_MODEL": "offline-model",
        "BCG_GRAPH_URL": base,
    }
    command = [
        sys.executable,
        "-m",
        "benchmarks.public.runner.run_reports",
        "run",
        "drbench",
        "--data-root",
        str(datasets),
        "--pipeline",
        "stateful-react-agent",
        "--profile",
        str(profile),
        "--workers",
        "1",
        "--limit",
        "1",
        "--out",
        str(output),
    ]
    try:
        completed = subprocess.run(command, env=env, text=True, capture_output=True, timeout=45)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        config = json.loads((output / "run.json").read_text())
        assert config["graph_selection"] == "compaction" and config["graph_recent_turns"] is None
        assert config["task_state_enabled"] is True and config["recent_turns"] == 0
        record = json.loads((output / "trials/DR0001/result.json").read_text())
        log = (output / "trials/DR0001/agent.log").read_text()
        assert record["status"] == "completed", log
        assert record["metrics"]["file_read_recall"] == pytest.approx(1 / 3)
        assert record["usage"]["agent"]["total_tokens"] == 600
        assert record["usage"]["graph"]["total_tokens"] > 0
        assert "250" in (output / "trials/DR0001/report.md").read_text()
        assert (output / "trials/DR0001/case-study.json.gz").is_file()
        assert not list(output.glob("case-studies*.json.gz"))
        assert graph.turns
        assert any("<belief_graph>" in str(body["messages"]) for body in calls)
        before = len(calls)
        resumed = subprocess.run(command, env=env, text=True, capture_output=True, timeout=15)
        assert resumed.returncode == 0, resumed.stderr
        assert len(calls) == before
        changed = subprocess.run(
            [*command, "--search-calls", "19"], env=env, text=True, capture_output=True, timeout=15
        )
        assert changed.returncode != 0 and "different settings" in changed.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# DRB2 rubric judge (official protocol port)
# ---------------------------------------------------------------------------

_SCRIPTED_SCORES = {"a": 1, "b": -1, "c": 1, "d": 0}


def _rubric_items(prompt: str) -> list[str]:
    block = prompt.split("<task_and_rubric>\n", 1)[1].split("\n</task_and_rubric>", 1)[0]
    return json.loads(block)["rubric_items"]


class ScriptedJudge:
    """Pretty-printed replies, as the official prompt's output format shows."""

    def __init__(self, config=None, *, failures=(), probe_error=None):
        self.prompts: list[str] = []
        self.failures = list(failures)
        self.probe_error = probe_error
        self.probes = 0

    async def probe(self):
        self.probes += 1
        if self.probe_error:
            raise self.probe_error

    async def complete(self, prompt):
        self.prompts.append(prompt)
        usage = {"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12,
                 "thoughtsTokenCount": 1}
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure, usage
        results = [
            {"rubric_item": item, "score": _SCRIPTED_SCORES[item], "reason": "r", "evidence": "e"}
            for item in _rubric_items(prompt)
        ]
        return "```json\n" + json.dumps({"results": results}, indent=4) + "\n```", usage


def test_drb2_judge_follows_official_batching_retries_and_aggregation():
    from benchmarks.public.reports import drb2_judge

    content = {
        "task": "T",
        "rubric": {"info_recall": ["a", "b"], "analysis": ["c"], "presentation": ["d"]},
        "blocked": {"title": BLOCKED_TITLE, "urls": [BLOCKED_URL]},
    }
    client = ScriptedJudge(
        failures=[
            "not json",
            '```json\n{"results": []}\n```',
            # Valid compact JSON, but incomplete for this three-item batch.
            '{"results": [{"rubric_item": "a", "score": 1, "reason": "r", "evidence": "e"}]}',
            ConnectionError("down"),
        ]
    )
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    config = drb2_judge.JudgeConfig(chunk_size=3, max_paper_chars=10, max_retries=10)
    result = asyncio.run(
        drb2_judge.judge_report(content, "0123456789TRUNCATED", client, config, sleep=sleep)
    )
    # 4 failed attempts, then 2 batches ([a, b, c], [d]).
    assert len(client.prompts) == 6 and sleeps == [8.0]
    assert all("TRUNCATED" not in prompt and "0123456789" in prompt for prompt in client.prompts)
    assert BLOCKED_URL in client.prompts[0] and '"rubric_items": [\n    "d"\n  ]' in client.prompts[-1]
    assert result["scores"]["info_recall"]["b"]["score"] == -1
    # Count the three invalid responses as well as the two valid batches.
    assert result["usage_summary"]["total_tokens"] == 60
    assert drb2_judge.compute_dimension_averages(result) == {
        "inforecall": 0.5, "analysis": 1.0, "presentation": 0.0, "total": 0.5, "blocked_rate": 0.25,
    }
    exhausted = drb2_judge.JudgeConfig(max_retries=2)
    failed = asyncio.run(
        drb2_judge.judge_report(content, "r", ScriptedJudge(failures=["x", "y"]), exhausted, sleep=sleep)
    )
    assert failed["error"] == "batch 1 failed after 2 attempts"
    assert failed["usage_summary"]["total_tokens"] == 24


def test_drb2_judge_config_records_the_model_actually_used(monkeypatch):
    from benchmarks.public.reports import drb2_judge

    for name in ("JUDGE_MODEL", "DRB2_JUDGE_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    default = drb2_judge.JudgeConfig.from_env().public()
    assert default["model"] == default["upstream_model"] == "gpt-5.5" and not default["model_overridden"]
    assert default["reasoning_effort"] == "medium"
    assert (default["max_output_tokens"], default["timeout"], default["chunk_size"],
            default["max_retries"], default["max_paper_chars"]) == (32768, 600, 50, 5, 150000)
    monkeypatch.setenv("JUDGE_MODEL", "other-judge")
    monkeypatch.setenv("DRB2_JUDGE_REASONING_EFFORT", "low")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://judge.example/v1/chat/completions")
    config = drb2_judge.JudgeConfig.from_env()
    assert config.public()["model"] == "other-judge" and config.public()["model_overridden"]
    assert config.reasoning_effort == "low" and config.base_url == "https://judge.example/v1"
    assert "api_key" not in config.public()


def _finished_drb2_run(datasets, tmp_path):
    parsed = run_reports.parser().parse_args(
        ["run", "drb2", "--data-root", str(datasets), "--pipeline", "stateful-react-agent",
         "--out", str(tmp_path / "out")]
    )
    tasks = run_reports.load_tasks(parsed)
    output = tmp_path / "out"
    config = run_reports.build_config(parsed, tasks)
    config["fingerprint"] = run_reports._digest(config)
    run_reports.write_json(output / "run.json", config)

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def run(self, instruction, **kwargs):
            return {"final_answer": "# Report\nBody\n## References\nhttps://example.org/a"}

    asyncio.run(run_reports.execute_task(tasks[0], config, output / "trials/1", session_factory=Session))
    run_reports.write_json(
        output / "trials/2/result.json",
        {"task_id": "2", "benchmark": drb2.NAME, "status": "agent_error", "duration_seconds": 1,
         "official_score": None, "scoring_status": "official_pending"},
    )
    return output


def _judge_args(datasets, output, *extra):
    return run_reports.parser().parse_args(
        ["judge", "--out", str(output), "--data-root", str(datasets), *extra]
    )


@pytest.mark.parametrize("complete,dry_run", [(False, False), (True, False), (False, True)])
def test_judge_cli_does_not_exit_success_on_incomplete_scoring(monkeypatch, tmp_path, capsys, complete, dry_run):
    async def judge(args):
        return None if args.dry_run else {"rubric": {"complete": complete}}

    monkeypatch.setattr(run_reports, "judge_run", judge)
    monkeypatch.setattr(sys, "argv", [
        "run_reports", "judge", "--out", str(tmp_path), *(["--dry-run"] if dry_run else []),
    ])
    if complete or dry_run:
        run_reports.main()
    else:
        with pytest.raises(SystemExit) as exc:
            run_reports.main()
        assert exc.value.code == 2
        assert "LLM Judge did not finish" in capsys.readouterr().err


def test_subset_judge_exit_uses_selected_ids_only(datasets, tmp_path, monkeypatch, capsys):
    output = _finished_drb2_run(datasets, tmp_path)
    (output / "trials/2/result.json").unlink()
    monkeypatch.setattr(run_reports.drb2_judge, "OpenAIChatClient", ScriptedJudge)
    argv = ["run_reports", "judge", "--data-root", str(datasets), "--out", str(output), "--task-ids"]
    monkeypatch.setattr(sys, "argv", [*argv, "drb2:1"])
    run_reports.main()
    saved = json.loads((output / "summary.json").read_text())
    assert not saved["rubric"]["complete"]
    assert saved["rubric"]["counts"]["awaiting_run"] == 1
    assert "judge_selection" not in saved
    monkeypatch.setattr(sys, "argv", [*argv, "drb2:2"])
    with pytest.raises(SystemExit) as exc:
        run_reports.main()
    assert exc.value.code == 2
    assert "LLM Judge did not finish" in capsys.readouterr().err


def test_judge_grades_a_finished_run_offline(datasets, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.delenv("DRB2_JUDGE_REASONING_EFFORT", raising=False)
    output = _finished_drb2_run(datasets, tmp_path)
    clients = []

    def factory(config):
        clients.append(ScriptedJudge(config))
        return clients[-1]

    asyncio.run(run_reports.judge_run(_judge_args(datasets, output, "--dry-run"), client_factory=factory))
    plan = json.loads(capsys.readouterr().out)
    assert plan["to_judge"] == ["1"] and plan["not_judged"] == {"2": "agent status agent_error"}
    assert not clients and not (output / "judge").exists()

    summary = asyncio.run(run_reports.judge_run(_judge_args(datasets, output), client_factory=factory))
    assert clients[0].probes == 1 and len(clients[0].prompts) == 1
    record = json.loads((output / "trials/1/result.json").read_text())
    assert record["status"] == "completed" and record["scoring_status"] == "official_protocol_scored"
    assert record["official_score"] == 0.5 and record["rubric_scores"]["blocked_rate"] == 0.25
    assert record["judge"]["model"] == record["judge"]["upstream_model"] == "gpt-5.5"
    assert record["judge"]["reasoning_effort"] == "medium"
    detail = json.loads((output / "trials/1/judge/drb2_rubric.json").read_text())
    assert detail["result"]["scores"]["analysis"]["c"] == {"score": 1, "reason": "r", "evidence": "e"}
    assert "api_key" not in json.dumps(detail)
    attempts_path = output / "trials/1" / detail["attempts"]
    attempts = [json.loads(line) for line in attempts_path.read_text().splitlines()]
    assert len(attempts) == 1 and attempts[0]["status"] == "valid"
    assert attempts[0]["batch"] == 1 and attempts[0]["attempt"] == 1
    assert attempts[0]["judge_model"] == "gpt-5.5"
    assert attempts[0]["response"].startswith("```json")
    assert attempts_path.stat().st_mode & 0o777 == 0o600
    failed = json.loads((output / "trials/2/result.json").read_text())
    assert failed["scoring_status"] == "not_judged" and failed["official_score"] is None
    exported = [json.loads(line) for line in (output / "judge/drb2_result.jsonl").read_text().splitlines()]
    assert exported == [{"model": "bcg-stateful-react-agent", "idx": 1, "result": detail["result"]}]
    rubric = summary["rubric"]
    assert rubric["complete"] and rubric["judge_models"] == ["gpt-5.5"]
    assert rubric["valid_only"]["total"] == 0.5 and rubric["valid_only"]["tasks"] == 1
    assert rubric["zero_filled"]["total"] == 0.25 and rubric["zero_filled"]["tasks"] == 2
    assert summary["official_score"] == 0.5
    assert summary["scoring_status"] == "official_protocol_scored"
    assert json.loads((output / "summary.json").read_text())["rubric"] == rubric

    asyncio.run(run_reports.judge_run(_judge_args(datasets, output), client_factory=factory))
    assert len(clients) == 1  # Nothing left to grade: no client, no probe.
    asyncio.run(run_reports.judge_run(_judge_args(datasets, output, "--force"), client_factory=factory))
    assert len(clients) == 2 and len(clients[1].prompts) == 1
    # A regrade preserves the original response journal instead of overwriting it.
    updated = json.loads((output / "trials/1/judge/drb2_rubric.json").read_text())
    assert updated["attempts"] != detail["attempts"] and attempts_path.is_file()


def test_run_with_judge_reuses_existing_scoring_and_does_not_rerun_agent(datasets, tmp_path, monkeypatch):
    output = _finished_drb2_run(datasets, tmp_path)
    args = run_reports.parser().parse_args(
        ["run", "drb2", "--data-root", str(datasets), "--pipeline", "stateful-react-agent",
         "--out", str(output), "--judge", "--judge-workers", "2"]
    )
    clients = []

    def factory(config):
        clients.append(ScriptedJudge(config))
        return clients[-1]

    async def unexpected_worker(*args):
        raise AssertionError("completed reports must not rerun the Agent")

    monkeypatch.setattr(run_reports, "run_worker", unexpected_worker)
    monkeypatch.setattr(run_reports.drb2_judge, "OpenAIChatClient", factory)
    tasks = run_reports.load_tasks(args)
    asyncio.run(run_reports.run_with_judge(args, tasks))
    record = json.loads((output / "trials/1/result.json").read_text())
    assert record["official_score"] == 0.5 and record["scoring_status"] == "official_protocol_scored"
    assert len(clients) == 1 and len(clients[0].prompts) == 1
    assert (output / "trials/1/judge/drb2_rubric.json").is_file()
    asyncio.run(run_reports.run_with_judge(args, tasks))
    assert len(clients) == 1  # Resume does not pay to grade already scored reports.


@pytest.mark.parametrize("dry,enabled", [(True, True), (False, False)])
def test_run_judge_is_explicit_and_dry_run_is_free(datasets, tmp_path, monkeypatch, dry, enabled):
    args = run_reports.parser().parse_args(
        ["run", "drb2", "--data-root", str(datasets), "--out", str(tmp_path / "out"),
         *(["--judge"] if enabled else []), *(["--dry-run"] if dry else [])]
    )
    calls = []

    async def run(args, tasks):
        calls.append("run")

    async def judge(*args):
        raise AssertionError("Judge must not run for dry-run or without --judge")

    monkeypatch.setattr(run_reports, "run", run)
    monkeypatch.setattr(run_reports, "judge_run", judge)
    asyncio.run(run_reports.run_with_judge(args, []))
    assert calls == ["run"]


def test_run_judge_forwards_source_and_surfaces_partial_grading(datasets, tmp_path, monkeypatch):
    args = run_reports.parser().parse_args(
        ["run", "drb2", "--out", str(tmp_path / "out"), "--data-root", str(datasets),
         "--data-file", str(tmp_path / "custom.jsonl"), "--task-ids", "drb2:1,2", "--judge", "--judge-workers", "3"]
    )
    calls = []

    async def run(args, tasks, *, manifest_ready):
        calls.append("reports")
        manifest_ready.set()

    async def judge(actual, *, producer_done):
        assert calls == ["reports"]
        assert producer_done()
        assert actual.data_root == args.data_root and actual.data_file == args.data_file
        assert actual.out == args.out and actual.workers == 3
        assert actual.task_ids is None and actual.force is False  # Uses the run's selection.
        return {"rubric": {"complete": False}}

    monkeypatch.setattr(run_reports, "run", run)
    monkeypatch.setattr(run_reports, "judge_run", judge)
    with pytest.raises(RuntimeError, match="Reports are preserved"):
        asyncio.run(run_reports.run_with_judge(args, []))
    args.benchmark = drbench.NAME
    calls.clear()
    with pytest.raises(ValueError, match=r"only.*drb2"):
        asyncio.run(run_reports.run_with_judge(args, []))
    assert calls == []


def test_run_scores_first_published_report_before_second_finishes(datasets, tmp_path, monkeypatch):
    output = tmp_path / "live"
    args = run_reports.parser().parse_args(["run", "drb2", "--data-root", str(datasets), "--out", str(output),
                                            "--judge", "--workers", "1", "--judge-workers", "1"])
    tasks = run_reports.load_tasks(args)
    clients = []
    manifest = run_reports.build_config(args, tasks)

    async def produce(args, tasks, *, manifest_ready):
        run_reports.write_json(output / "run.json", manifest)
        manifest_ready.set()
        first, second = (output / "trials" / t.task_id for t in tasks)
        _write(first / "report.md", "completed first report")
        _write(second / "report.md", "draft, not yet an eligible report")
        await asyncio.sleep(0.03)
        assert not clients  # no probe or score for an unfinished report
        run_reports.write_json(first / "result.json", {"status": "completed", "duration_seconds": 1})
        async with asyncio.timeout(4):
            while json.loads((first / "result.json").read_text()).get("official_score") is None:
                await asyncio.sleep(0.01)
        assert json.loads((output / "summary.json").read_text())["rubric"]["counts"]["awaiting_run"] == 1
        assert len(clients) == 1 and not (second / "judge/drb2_rubric.json").exists()
        _write(second / "report.md", "completed second report")
        run_reports.write_json(second / "result.json", {"status": "completed", "duration_seconds": 2})

    def factory(config):
        clients.append(ScriptedJudge(config))
        return clients[-1]

    monkeypatch.setattr(run_reports, "run", produce)
    monkeypatch.setattr(run_reports, "_JUDGE_POLL_SECONDS", 0.005)
    monkeypatch.setattr(run_reports.drb2_judge, "OpenAIChatClient", factory)
    asyncio.run(run_reports.run_with_judge(args, tasks))
    assert len(clients) == 1 and clients[0].probes == 1 and len(clients[0].prompts) == 2
    summary = json.loads((output / "summary.json").read_text())
    assert summary["rubric"]["complete"] and summary["rubric"]["counts"]["scored"] == 2


def test_follow_and_legacy_batch_judge_do_not_double_score(datasets, tmp_path, monkeypatch):
    output = tmp_path / "live"
    args = run_reports.parser().parse_args(["run", "drb2", "--data-root", str(datasets), "--out", str(output)])
    run_reports.write_json(output / "run.json", run_reports.build_config(args, run_reports.load_tasks(args)))
    first, second = (output / "trials" / k for k in ("1", "2"))
    _write(first / "report.md", "first report")
    run_reports.write_json(first / "result.json", {"status": "completed", "duration_seconds": 1})
    monkeypatch.setattr(run_reports, "_JUDGE_POLL_SECONDS", 0.005)
    judges = []
    def factory(config):
        judges.append(ScriptedJudge(config))
        return judges[-1]

    async def overlap():
        args = _judge_args(datasets, output)
        live = asyncio.create_task(run_reports.judge_run(args, client_factory=factory, producer_done=lambda: False))
        async with asyncio.timeout(4):
            while not (first / "judge/drb2_rubric.json").is_file():
                await asyncio.sleep(0.01)
            legacy = asyncio.create_task(run_reports.judge_run(args, client_factory=factory))
            await asyncio.sleep(0.03)
            assert not legacy.done() and not live.done()
            run_reports.write_json(second / "result.json", {"status": "timeout", "duration_seconds": 1})
            results = await asyncio.gather(live, legacy)
        assert all(result["rubric"]["complete"] for result in results)
    asyncio.run(overlap())
    assert len(judges) == 1 and len(judges[0].prompts) == 1 and judges[0].probes == 1
    assert json.loads((second / "result.json").read_text())["scoring_status"] == "not_judged"


def test_live_judge_does_not_wait_forever_for_interrupted_producer(datasets, tmp_path):
    output = tmp_path / "interrupted"
    args = run_reports.parser().parse_args(["run", "drb2", "--data-root", str(datasets), "--out", str(output)])
    run_reports.write_json(output / "run.json", run_reports.build_config(args, run_reports.load_tasks(args)))
    def unexpected_client(*args):
        raise AssertionError("No valid reports: must not call the Judge")
    result = asyncio.run(run_reports.judge_run(_judge_args(datasets, output), client_factory=unexpected_client,
                                               producer_done=lambda: True))
    assert result["finished"] == 0 and not result.get("rubric")


def test_grading_failure_does_not_cancel_generation(datasets, tmp_path, monkeypatch):
    args = run_reports.parser().parse_args(["run", "drb2", "--data-root", str(datasets), "--out",
                                             str(tmp_path / "out"), "--judge"])
    judge_failed = asyncio.Event()
    generated = []
    async def produce(args, tasks, *, manifest_ready):
        generated.append("first")
        manifest_ready.set()
        await judge_failed.wait()
        generated.append("last")
    async def grade(*args, **kwargs):
        judge_failed.set()
        raise RuntimeError("unavailable Judge")
    monkeypatch.setattr(run_reports, "run", produce)
    monkeypatch.setattr(run_reports, "judge_run", grade)
    with pytest.raises(RuntimeError, match="unavailable Judge"):
        asyncio.run(run_reports.run_with_judge(args, []))
    assert generated == ["first", "last"]


def test_run_with_judge_rejects_stale_manifest_before_any_grading(datasets, tmp_path, monkeypatch):
    output = tmp_path / "old"
    run_reports.write_json(output / "run.json", {"fingerprint": "belongs to a different run"})
    args = run_reports.parser().parse_args(["run", "drb2", "--data-root", str(datasets), "--out",
                                             str(output), "--judge"])
    async def never_grade(*args, **kwargs):
        pytest.fail("must not start a Judge on the existing mismatched run")
    monkeypatch.setattr(run_reports, "judge_run", never_grade)
    with pytest.raises(ValueError, match="different settings"):
        asyncio.run(run_reports.run_with_judge(args, run_reports.load_tasks(args)))
    assert not (output / "judge").exists()


def test_judge_fails_closed_and_retries_errors(datasets, tmp_path, monkeypatch):
    output = _finished_drb2_run(datasets, tmp_path)
    with pytest.raises(RuntimeError, match="not usable"):
        asyncio.run(
            run_reports.judge_run(
                _judge_args(datasets, output),
                client_factory=lambda config: ScriptedJudge(probe_error=ValueError("404 model")),
            )
        )
    assert json.loads((output / "trials/1/result.json").read_text())["scoring_status"] == "official_pending"

    monkeypatch.setattr(
        run_reports.drb2_judge.JudgeConfig, "from_env",
        classmethod(lambda cls: cls(max_retries=1)),
    )
    summary = asyncio.run(
        run_reports.judge_run(
            _judge_args(datasets, output), client_factory=lambda config: ScriptedJudge(failures=["x"])
        )
    )
    record = json.loads((output / "trials/1/result.json").read_text())
    assert record["scoring_status"] == "judge_error" and record["official_score"] is None
    assert summary["official_score"] is None and not summary["rubric"]["complete"]
    summary = asyncio.run(
        run_reports.judge_run(_judge_args(datasets, output), client_factory=ScriptedJudge)
    )
    assert summary["rubric"]["complete"] and summary["official_score"] == 0.5


def test_judge_refuses_changed_data_and_other_benchmarks(datasets, tmp_path):
    output = _finished_drb2_run(datasets, tmp_path)
    source = datasets / drb2.NAME / drb2.TASKS_FILENAME
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    rows[0]["content"]["rubric"]["analysis"].append("new item")
    changed = _jsonl(tmp_path / "changed" / drb2.NAME / drb2.TASKS_FILENAME, rows)
    with pytest.raises(ValueError, match="dataset_sha256"):
        asyncio.run(
            run_reports.judge_run(
                run_reports.parser().parse_args(
                    ["judge", "--out", str(output), "--data-file", str(changed)]
                ),
                client_factory=ScriptedJudge,
            )
        )
    config = json.loads((output / "run.json").read_text())
    run_reports.write_json(output / "run.json", {**config, "benchmark": drbench.NAME})
    with pytest.raises(ValueError, match="only for DeepResearch Bench II"):
        asyncio.run(run_reports.judge_run(_judge_args(datasets, output), client_factory=ScriptedJudge))


def test_rubric_summary_leaderboard_views_drop_upstream_exclusions():
    def scored(total):
        return {
            "scoring_status": "official_protocol_scored",
            "judge": {"model": "m"},
            "rubric_scores": {"inforecall": total, "analysis": total, "presentation": total,
                              "total": total, "blocked_rate": 0.0},
        }

    summary = run_reports.rubric_summary(
        {"5": scored(0.6), "112": scored(0.0), "7": {"scoring_status": "not_judged"}},
        ["5", "112", "7", "9"],
    )
    assert summary["valid_only"]["total"] == pytest.approx(0.3)
    assert summary["valid_only_leaderboard"] == {**summary["valid_only_leaderboard"], "tasks": 1, "total": 0.6}
    assert summary["zero_filled_leaderboard"]["total"] == pytest.approx(0.3)
    assert summary["counts"]["awaiting_run"] == 1 and not summary["complete"]
    assert run_reports.rubric_summary({"5": {"scoring_status": "official_pending"}}, ["5"]) is None


@pytest.mark.parametrize(("query", "mode", "hint"), [
    (["red apple"], "any", True),
    (["red", "green apple"], "all", True),
    (["green\tpear"], "any", True),
    (["blue", "green"], "any", False),
    ("green apple", "all", False),
    ("green apple", "phrase", False),
    (["red fruit"], "any", False),
])
def test_find_in_source_literal_list_hint(tmp_path, query, mode, hint):
    from benchmarks.public.reports.sources import SourceStore

    store = SourceStore(tmp_path)
    sid = store.add("https://example.org/fruit", "red fruit\napple").source_id
    result = store.find(sid, query, match_mode=mode)
    message = ("List items are matched as literal phrases without splitting on spaces; pass individual "
               "keywords as separate list items (or one space-separated string) for keyword matching.")
    assert (message in result) is hint
    if hint:
        assert result.splitlines()[-2].startswith("No matching text in this page of cached-source matches.")
        assert result.splitlines()[-1] == message
    if mode == "phrase":
        assert "This was exact phrase matching" in result
