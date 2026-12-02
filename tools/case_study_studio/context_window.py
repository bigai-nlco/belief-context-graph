"""Agent-only experiment windows, preserving the preset's input/output proportions."""
from __future__ import annotations


def window_options(profile: dict) -> list[dict]:
    agent = profile["agent"]
    maximum = agent["max_len"]
    inputs, outputs = agent["max_input_tokens"], profile["llm"]["max_tokens"]
    if not 0 < inputs or not 0 < outputs or inputs + outputs > maximum:
        raise ValueError("Agent 的输入和输出预算超出总窗口")
    return [{"tokens": window, "max_input_tokens": inputs * window // maximum,
             "max_output_tokens": outputs * window // maximum}
            for window in (262144, 65536) if window <= maximum]


def resolve_window(profile: dict, window: int) -> dict:
    for option in window_options(profile):
        if type(window) is int and option["tokens"] == window:
            return option
    raise ValueError("请选择当前 Agent 支持的上下文窗口")


def with_window(profile: dict, window: int) -> dict:
    option = resolve_window(profile, window)
    return {**profile, "llm": {**profile["llm"], "max_tokens": option["max_output_tokens"]},
            "agent": {**profile["agent"], "max_len": window, "max_input_tokens": option["max_input_tokens"]}}
