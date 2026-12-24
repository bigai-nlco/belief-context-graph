"""Local wire counter contracts."""
from types import SimpleNamespace
from workflows.stateful_react_agent.bcg import window as win
def test_local_counter_only_for_matching_deployment_and_uses_wire_template(tmp_path, monkeypatch):
    monkeypatch.setattr(win.Path, "home", lambda: tmp_path)
    route = {"model": "Qwen3.5-9B", "base_url": "http://127.0.0.1:8001/v1",
             "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    assert win.local_chat_counter(route) is None
    path = tmp_path / "PLM/Qwen3.5-9B"
    path.mkdir(parents=True)
    (path / "tokenizer.json").touch()
    assert win.local_chat_counter({**route, "base_url": "https://llm.example/v1"}) is None
    assert win.local_chat_counter({**route, "model": "other"}) is None
    count = win.local_chat_counter(route)
    messages = [{"role": "user", "content": "task"}]
    tools = [{"type": "function", "function": {"name": "search"}}]
    def template(sent, **kwargs):
        assert sent == messages
        assert kwargs == dict(tools=tools, tokenize=True, return_dict=False,
                              add_generation_prompt=True, enable_thinking=False)
        return [1, 2, 3]
    monkeypatch.setattr(win, "_tokenizer", lambda p: SimpleNamespace(apply_chat_template=template))
    assert count(messages, tools) == 3
    # An unavailable local tokenizer falls back to estimates, without a network call.
    monkeypatch.setattr(win, "_tokenizer", lambda p: None)
    assert count(messages, tools) is None
