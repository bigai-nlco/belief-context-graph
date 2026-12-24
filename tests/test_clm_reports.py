"""CLM integration checks; optional real harness + sandbox uses a fake local LLM."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.public.reports import clm
from benchmarks.public.reports.clm.bridge import Bridge
from benchmarks.public.reports.clm.worker import reasoning_count, track_reasoning_usage
from benchmarks.public.reports.models import BenchmarkTask
from benchmarks.public.runner import run_reports
from tools.case_study_studio.clm_records import CLMRecords
from tools.case_study_studio.tests.test_control import build_fixture, request_config, write


def test_clm_shell_timeout_returns_one_failed_observation(tmp_path):
    bridge = Bridge(None, {}, tmp_path, tmp_path)
    run = Mock(side_effect=[
        TimeoutError("private details"),
        SimpleNamespace(stdout="ok", stderr="", exit_code=0),
        RuntimeError("sandbox unavailable"),
    ])
    bridge.sandbox = SimpleNamespace(commands=SimpleNamespace(run=run))
    request = {"op": "exec", "command": "slow"}
    result = asyncio.run(bridge.control_request(request))
    run.assert_called_once_with("slow", timeout=120)
    assert result == {"return_code": 124, "stdout": "", "stderr": "Command timed out after 120s"}
    assert asyncio.run(bridge.control_request({**request, "timeout": 300}))["stdout"] == "ok"
    run.assert_called_with("slow", timeout=180)
    with pytest.raises(RuntimeError, match="sandbox unavailable"):
        asyncio.run(bridge.control_request(request))


def profile(base="http://127.0.0.1:1/v1", model="Qwen3.5-9B"):
    return {"llm": {"model": model, "api_key": "fake-private-provider-key", "base_url": base,
                    "temperature": 1.0, "top_p": 0.95, "max_tokens": 8192,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20}},
            "agent": {"context_mode": "clm", "max_len": 65536, "main_max_turns": 3}}


def test_reasoning_accounting_only_replaces_the_reasoning_subset():
    from types import SimpleNamespace as Obj

    def original(response, totals):
        for key in totals:
            totals[key] += getattr(response.usage, key, 0)

    agent = Obj(_accumulate_usage=original)
    track_reasoning_usage(agent)
    totals = dict(reasoning_tokens=0, completion_tokens=0, total_tokens=0)
    for extra in ({"completion_tokens_details": Obj(reasoning_tokens=7), "reasoning_tokens": 7},
                  {"output_tokens_details": {"reasoning_tokens": 2}}, {"reasoning_tokens": 4}, {}):
        agent._accumulate_usage(Obj(usage=Obj(completion_tokens=20, total_tokens=120, **extra)), totals)
    assert totals == {"reasoning_tokens": 13, "completion_tokens": 80, "total_tokens": 480}
    assert reasoning_count({"completion_tokens_details": {"reasoning_tokens": 0}}) == 0
    assert reasoning_count({}) is None


def test_reasoning_backfill_requires_matching_completed_trial(tmp_path):
    from benchmarks.public.reports.clm.repair_usage import reconcile

    root = tmp_path / "clm"
    usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "reasoning_tokens": 0}
    write(root, "agent/usage.json", usage)
    write(root, "summary.json", {"usage": usage, "status": "submitted", "model_calls": 1})
    response = {"usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                          "output_tokens_details": {"reasoning_tokens": 7}}}
    write(root, "turns/0001/output.json", response)
    with pytest.raises(ValueError, match="not finished"):
        reconcile(tmp_path, True)
    write(tmp_path, "result.json", {"status": "completed"})
    assert reconcile(tmp_path) == (True, 7)
    assert json.loads((root / "agent/usage.json").read_text()) == usage
    assert reconcile(tmp_path, True) == (True, 7)
    assert reconcile(tmp_path, True) == (False, 7)
    assert json.loads((root / "summary.json").read_text())["usage"] == {**usage, "reasoning_tokens": 7}
    response["usage"]["output_tokens"] = 21
    write(root, "turns/0001/output.json", response)
    with pytest.raises(ValueError, match="do not match"):
        reconcile(tmp_path, True)


@pytest.mark.parametrize(("preset", "expected"), [
    ("gpt6-luna", 227328), ("gpt6-sol", 227328), ("qwen35-9b", 55296),
])
def test_studio_clm_effective_thresholds(preset, expected, monkeypatch):
    import yaml

    # Changing FrontierAgent's trigger must not change the new CLM policy.
    monkeypatch.setenv("AGENT_COMPACTION_TRIGGER_RATIO", "0.5")
    path = clm.ROOT / "tools/case_study_studio/profiles" / f"{preset}.yaml"
    selected = yaml.safe_load(path.read_text())
    actual = clm.settings(selected)
    assert actual["context_budget_tokens"] == selected["agent"]["max_input_tokens"]
    assert actual["max_tokens"] == selected["llm"]["max_tokens"]
    assert actual["context_budget_tokens"] - actual["context_budget_reserve_tokens"] == expected
    assert actual["context_budget_tokens"] + actual["max_tokens"] <= selected["agent"]["max_len"]


def test_clm_window_matching_caps_and_archived_profiles(monkeypatch):
    monkeypatch.setenv("AGENT_COMPACTION_TRIGGER_RATIO", "0.75")
    selected = profile(model="gpt-6-luna")
    agent = selected["agent"]
    # Old saved GPT run profiles did not opt into window matching.
    assert clm.settings(selected)["context_budget_tokens"] == 28672
    agent["clm"] = {"context_budget_tokens": "match_frontier", "context_budget_reserve_tokens": 1024}
    assert clm.settings(selected)["context_budget_tokens"] == 49152 + 1024
    agent["max_input_tokens"] = 32000
    assert clm.settings(selected)["context_budget_tokens"] == 32000 + 1024
    selected["llm"]["max_tokens"] = 40000
    assert clm.settings(selected)["context_budget_tokens"] == 65536 - 40000
    agent["clm"]["context_budget_tokens"] = 12000
    assert clm.settings(selected)["context_budget_tokens"] == 12000


def test_clm_agent_input_uses_usable_input_then_native_reserve():
    selected = profile()
    selected["agent"]["clm"] = {"context_budget_tokens": "agent_input", "context_budget_reserve_tokens": 1024}
    for cap, expected in ((None, 57344), (48000, 48000), (65536, 57344)):
        selected["agent"]["max_input_tokens"] = cap
        effective = clm.settings(selected)
        assert effective["context_budget_tokens"] == expected
        assert effective["context_budget_reserve_tokens"] == 1024
        assert effective["max_tokens"] == 8192


def test_settings_and_wire_generation_policy(tmp_path):
    selected = profile()
    settings = clm.settings(selected)
    assert settings["context_budget_tokens"] - settings["context_budget_reserve_tokens"] == 26624
    assert settings["lm_call_cap"] == 3
    bridge = Bridge(None, selected["llm"], tmp_path, tmp_path)
    incoming = {"model": "Qwen3.5-9B", "messages": [{"role": "user", "content": "protected"}],
                "tools": [{"type": "function"}], "max_tokens": 1, "temperature": 0.7}
    payload = bridge.payload(incoming)
    assert payload["messages"] == incoming["messages"] and payload["tools"] == incoming["tools"]
    assert payload["temperature"] == 1 and payload["max_tokens"] == 8192
    assert payload["chat_template_kwargs"]["enable_thinking"] and payload["top_k"] == 20
    bridge.llm = {**selected["llm"], "model": "gpt-6-luna", "extra_body": {"reasoning_effort": "low"}}
    payload = bridge.payload({**incoming, "model": "gpt-6-luna"})
    assert payload["reasoning_effort"] == "low" and payload["max_completion_tokens"] == 8192
    assert "max_tokens" not in payload and "chat_template_kwargs" not in payload
    selected["agent"]["max_len"] = 30000
    with pytest.raises(ValueError, match="context window"):
        clm.settings(selected)


def test_clm_run_selection_and_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(clm, "installation", lambda: {"available": True, "reason": ""})
    control = build_fixture(tmp_path)
    user = control.register("clm-test")["user"]
    run = control.create_run(request_config(mode="clm", graph_profile="not-used"), user)
    config = json.loads(control.row(run["id"])["config"])
    assert config["pipeline"] == "clm" and config["judge_reports"]
    assert not config["task_state"] and "graph_profile" not in config
    assert run["graph"] is None and run["tasks"][0]["graph_tokens"] == 0
    with pytest.raises(Exception, match="任务状态"):
        control.create_run(request_config(mode="clm", task_state=True), user)
    # No extra --clm-results flag or server restart is needed for managed runs.
    trial = control.directory(control.row(run["id"])) / "drb2/trials/2"
    write(trial, "clm/summary.json", {"status": "submitted", "task_id": "drb2:2"})
    write(trial, "clm/manifest.json", {"settings": {"model_name": "Qwen"}})
    write(trial, "clm/report.md", "# Report")
    write(trial, "result.json", {"status": "completed"})
    store = CLMRecords([], control)
    alias = f"{run['number']}-task-2"
    assert store.runs()[0]["id"] == alias and store.summary(alias)["status"] == "completed"
    assert control.detail(run["id"])["tasks"][0]["clm_recording"] == alias
    assert store.report(alias)["report"] == "# Report"
    write(trial, "agent/trajectories/react_agent.jsonl", json.dumps({"t": "llm", "usage": {
        "prompt_tokens": 100, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 7}}}) + "\n")
    visible = store.summary(alias)["usage"]
    assert visible["reasoning_tokens"] == 7 and visible["total_tokens"] == 120
    # Unselected tasks and arbitrary sibling folders are not published.
    write(trial.parent / "99", "clm/summary.json", {"status": "submitted"})
    assert len(store.runs()) == 1
    monkeypatch.setattr(clm, "installation", lambda: {"available": False, "reason": "CLM 未安装"})
    with pytest.raises(Exception, match="未安装"):
        control.create_run(request_config(mode="clm"), user)


def test_launch_preview_uses_selected_profile_clm_settings(tmp_path, monkeypatch):
    import yaml

    monkeypatch.setattr(clm, "installation", lambda: {"available": True, "reason": ""})
    monkeypatch.delenv("AGENT_COMPACTION_TRIGGER_RATIO", raising=False)
    control = build_fixture(tmp_path)

    def thresholds():
        return {p["id"]: p["clm_threshold_tokens"] for p in control.settings()["profiles"]}

    assert thresholds() == {"qwen35-9b": 55296, "gpt6-luna": 227328, "gpt6-sol": 227328}
    # The preview must follow a profile override, not just map model names to labels.
    path = tmp_path / control.profiles()["gpt6-luna"]["source"]
    selected = yaml.safe_load(path.read_text())
    selected["agent"]["clm"] = {"context_budget_tokens": 50000, "context_budget_reserve_tokens": 1000}
    path.write_text(yaml.safe_dump(selected))
    assert thresholds()["gpt6-luna"] == 49000


def test_responses_replay_follows_editable_history(tmp_path):
    bridge = Bridge(None, {"model": "gpt-6-luna", "protocol": "responses", "effort": "high"}, tmp_path, tmp_path)
    prefix = [{"role": "system", "content": "rules"}, {"role": "user", "content": "task"}]

    def request(messages):
        return bridge.payload({"model": "gpt-6-luna", "messages": messages})["input"]

    raw = {"id": "resp-1", "model": "gpt-6-luna", "status": "completed", "output": [
        {"type": "reasoning", "id": "r1", "summary": [{"type": "summary_text", "text": "Observation"}],
         "encrypted_content": "opaque"},
        {"type": "function_call", "name": "bash", "arguments": "{}", "call_id": "c1", "id": "fc1"}]}
    assert request(prefix) == prefix
    msg = bridge.responses.for_harness(raw)["choices"][0]["message"]
    obs = {"role": "tool", "tool_call_id": "c1", "content": "result"}
    assert msg["reasoning_content"] == "Observation" and "opaque" not in json.dumps(msg)
    assert request(prefix + [msg, obs])[2:] == raw["output"] + [
        {"type": "function_call_output", "call_id": "c1", "output": "result"}]
    aged = request(prefix + [msg, obs, {"role": "user", "content": "budget reminder"}])
    assert aged[2:4] == raw["output"]
    bridge.responses.accepted_edit()
    edited = prefix + [{"role": "assistant", "content": "shortened note"}]
    assert request(edited) == edited
    aged = request(prefix + [msg, obs, {"role": "assistant", "content": "later turn"}])
    assert "Observation" in json.dumps(aged) and "opaque" not in json.dumps(aged)
    raw["output"] = [{"type": "reasoning", "summary": [], "encrypted_content": "new-opaque"},
                     {"type": "message", "content": [{"type": "output_text", "text": "Done"}]}]
    msg2 = bridge.responses.for_harness(raw)["choices"][0]["message"]
    assert msg2 == {"role": "assistant", "content": "Done"}
    assert request(prefix + [msg2]) == prefix + [msg2]
    with pytest.raises(ValueError, match="no matching call"):
        request(prefix + [obs])
    with pytest.raises(ValueError, match="Missing CLM tool result"):
        request(prefix + [msg])


def test_responses_keep_retained_native_turns_across_edits_rollbacks_and_retries(tmp_path):
    bridge = Bridge(None, {"model": "gpt-6-luna", "protocol": "responses"}, tmp_path, tmp_path)
    base = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    def send(history):
        return bridge.payload({"model": "gpt-6-luna", "messages": history})["input"]
    def answer(n, *, tool=False):
        items = [{"type": "reasoning", "encrypted_content": f"cipher{n}", "summary": []},
                 {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "same"}]}]
        if tool:
            items.extend([{"type": "reasoning", "encrypted_content": f"more{n}", "summary": []},
                          {"type": "function_call", "call_id": f"id{n}", "name": "bash", "arguments": "{}"}])
        msg = bridge.responses.for_harness({"id": str(n), "model": "gpt-6-luna", "status": "completed",
                                            "output": items})["choices"][0]["message"]
        result = {"role": "tool", "tool_call_id": f"id{n}", "content": "result"}
        return ([msg, result] if tool else [msg]), items
    def ciphers(items):
        return [x["encrypted_content"] for x in items if x.get("encrypted_content")]
    def step(applied):
        asyncio.run(bridge.control_request({"op": "step", "call": bridge.call, "command": "bash edit",
                                            "tool_message": "result", "context_edit_applied": applied}))

    history = list(base)
    send(history)
    first, _ = answer(1); history += first
    assert ciphers(send(history)) == ["cipher1"]
    second, _ = answer(2); history += second
    assert first == second  # same text, different raw response; don't key by text alone
    assert ciphers(send(history)) == ["cipher1", "cipher2"]
    third, raw3 = answer(3, tool=True); history += third
    step(False)
    unchanged = send(history)
    assert unchanged[-5:-1] == raw3  # interleaved reasoning, message and function call
    assert ciphers(unchanged) == ["cipher1", "cipher2", "cipher3", "more3"]
    assert send(history) == unchanged
    # Budget rollback drops the tail. Text identical to a dropped reply must
    # not later resurrect its ciphertext.
    history = base + first + [{"role": "user", "content": "rollback"}]
    assert ciphers(send(history)) == ["cipher1"]
    edit, _ = answer(4, tool=True)
    step(True)
    history = base + first + edit  # a surviving identical note in the rewritten text
    edited = send(history)
    assert edited[len(base)] == first[0]
    assert ciphers(edited) == ["cipher4", "more4"]
    follow, _ = answer(5, tool=True); history += follow
    assert ciphers(send(history)) == ["cipher4", "more4", "cipher5", "more5"]


@pytest.mark.skipif(os.getenv("RUN_CLM_SANDBOX_TESTS") != "1", reason="opt-in local harness + bwrap test")
@pytest.mark.parametrize("outcome", ["submitted", "draft", "cancelled", "responses"])
def test_official_harness_with_fake_model(tmp_path: Path, monkeypatch, outcome):
    """Three real CLM turns, no paid LLM, no search or grading requests."""
    import yaml

    async def exercise():
        info = clm.provenance()
        seen = []
        edited = "[[CTX_TURN 1 role=assistant]]\nVerified: synthetic evidence collected. Next: submit the report.\n"
        report = "# Synthetic report\n\nThis offline report tests integration, not benchmark performance.\n\n## References\nhttps://example.org/\n"
        commands = ["python3 -c \"print('synthetic evidence ' * 500)\"",
                    f"python3 -c \"from pathlib import Path; Path('/tmp/.live_ctx/LIVE_CTX_MAIN.txt').write_text({edited!r}); Path('/workspace/report.md').write_text({report!r})\"",
                    "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" if outcome in {"submitted", "responses"} else "echo Not submitted"]
        if outcome == "cancelled":
            commands[0] = "sleep 60"

        async def fake_llm(reader, writer):
            headers = await reader.readuntil(b"\r\n\r\n")
            fields = dict(line.split(b":", 1) for line in headers.split(b"\r\n")[1:] if b":" in line)
            length = int(next(v for k, v in fields.items() if k.lower() == b"content-length"))
            incoming = json.loads(await reader.readexactly(length))
            seen.append(incoming)
            index = len(seen)
            response = {"id": f"fake-{index}", "object": "chat.completion", "created": 1,
                        "model": "Qwen3.5-9B", "choices": [{"index": 0, "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": "Offline test", "reasoning_content": "Test reasoning",
                                    "tool_calls": [{"id": f"call-{index}", "type": "function", "function": {
                                        "name": "bash", "arguments": json.dumps({"command": commands[min(index-1, 2)]})}}]}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                                  "completion_tokens_details": {"reasoning_tokens": 5}}}
            if outcome == "responses":
                assert headers.splitlines()[0] == b"POST /v1/responses HTTP/1.1"
                response = {"id": f"resp-{index}", "object": "response", "status": "completed",
                            "model": "gpt-6-luna", "output": [
                                {"type": "reasoning", "id": f"rs-{index}", "encrypted_content": f"opaque-{index}",
                                 "summary": [{"type": "summary_text", "text": f"Summary of step {index}"}]},
                                {"type": "function_call", "id": f"fc-{index}", "call_id": f"call-{index}",
                                 "name": "bash", "arguments": json.dumps({"command": commands[index-1]})}],
                            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                                      "output_tokens_details": {"reasoning_tokens": 7}}}
            body = json.dumps(response).encode()
            writer.write(f"HTTP/1.1 200 OK\r\nx-litellm-response-cost: 0.000009\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(fake_llm, "127.0.0.1", 0)
        try:
            selected = profile(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1")
            if outcome == "responses":
                selected["llm"].update(model="gpt-6-luna", protocol="responses", effort="high", extra_body={})
            path = tmp_path / "profile.yaml"
            path.write_text(yaml.safe_dump(selected))
            task = BenchmarkTask("deepresearch_bench_ii", "5", "Write an offline synthetic report for task FIVE.",
                                 reference={"rubric": "DO NOT SHOW PRIVATE RUBRIC"})
            config = {"profile": str(path), "pipeline": "clm", "mode": "clm", "max_turns": 3,
                      "search_calls": 7, "fetch_calls": 9, "fetch_chars": 20000,
                      "clm_runtime": info, "clm_settings": clm.settings(selected, 3)}
            trial = tmp_path / "trial"
            running = asyncio.create_task(run_reports.execute_task(task, config, trial))
            if outcome == "cancelled":
                for _ in range(300):
                    if (trial / "clm/turns/0001/context.before.txt").exists():
                        break
                    if running.done():
                        raise AssertionError(await running)
                    await asyncio.sleep(0.05)
                else:
                    running.cancel()
                    raise AssertionError("CLM did not enter the first sandbox command")
                running.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(running, 8)
                assert run_reports.collect_usage(trial, mode="clm")["combined"]["total_tokens"] == 120
                return
            result = await asyncio.wait_for(running, 90)
            assert result["status"] == ("completed" if outcome in {"submitted", "responses"} else "agent_error"), (result, (trial / "clm/run.log").read_text())
            assert len(seen) == 3
            assert all("PRIVATE RUBRIC" not in json.dumps(request) for request in seen)
            history = "input" if outcome == "responses" else "messages"
            assert "task FIVE" in seen[0][history][1]["content"]
            assert "7 searches and 9 page fetches" in seen[0][history][1]["content"]
            assert seen[0][history][:2] == seen[2][history][:2]
            assert any("Verified: synthetic evidence" in str(m) for m in seen[2][history])
            if outcome == "responses":
                assert all(r["store"] is False and "previous_response_id" not in r for r in seen)
                before = (trial / "clm/turns/0002/context.before.txt").read_text()
                assert "Summary of step 1" in before and "opaque-" not in before
                for i in (1, 2):
                    tail = [x for x in seen[i]["input"] if x.get("type") in
                            {"reasoning", "function_call", "function_call_output"}]
                    assert [x["type"] for x in tail] == ["reasoning", "function_call", "function_call_output"]
                    assert tail[0]["encrypted_content"] == f"opaque-{i}"
                    assert tail[1]["call_id"] == tail[2]["call_id"] == f"call-{i}"
                for removed in ("opaque-1", "Summary of step 1", "synthetic evidence " * 5):
                    assert removed not in json.dumps(seen[2])
                assert json.loads((trial / "clm/turns/0003/output.json").read_text())["object"] == "response"
            assert result["usage"]["combined"]["total_tokens"] == 360
            assert result["usage"]["agent_cost"] == {"currency":"USD", "reported_calls":3,
                "unpriced_calls":0, "reported_usd":pytest.approx(0.000027)}
            expected_reasoning = 21 if outcome == "responses" else 15
            usage = json.loads((trial / "clm/agent/usage.json").read_text())
            assert usage["reasoning_tokens"] == expected_reasoning and usage["completion_tokens"] == 60
            assert json.loads((trial / "clm/summary.json").read_text())["usage"] == usage
            assert result["usage"]["graph"]["total_tokens"] == 0
            assert (trial / "report.md").read_text().strip() == report.strip()
            assert (trial / "case-study.json.gz").is_file()
            step = json.loads((trial / "clm/turns/0002/step.json").read_text())
            assert step["context_edit_applied"] and step["file_changed"]
            assert (trial / "clm/turns/0002/context.after.txt").read_text() == edited
            assert json.loads((trial / "clm/turns/0003/input.json").read_text()) == seen[2]
            assert not (trial / "agent/bcg").exists()
            assert not any("fake-private-provider-key" in p.read_text() for p in trial.rglob("*.json"))
        finally:
            server.close()
            await server.wait_closed()

    monkeypatch.setenv("SANDBOX_BACKEND", "bwrap")
    asyncio.run(exercise())
