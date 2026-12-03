"""Agent-only experiment windows, preserving the preset's input/output proportions."""
from __future__ import annotations

_MIN_REASONING_OUTPUT_TOKENS = 12288


def window_options(profile: dict) -> list[dict]:
    agent = profile["agent"]
    maximum = agent["max_len"]
    inputs, outputs = agent["max_input_tokens"], profile["llm"]["max_tokens"]
    if inputs <= 0 or outputs <= 0 or inputs + outputs > maximum:
        raise ValueError("Agent 的输入和输出预算超出总窗口")
    # Preserve enough single-turn output room (reasoning + long final report) even under 64K experiments
    # whenever the model profile itself natively supports >= 16K output tokens.
    options: list[dict] = []
    for window in (262144, 65536):
        if window > maximum:
            continue
        scaled_out = outputs * window // maximum
        if outputs >= _MIN_REASONING_OUTPUT_TOKENS:
            max_out = min(outputs, max(scaled_out, min(_MIN_REASONING_OUTPUT_TOKENS, window // 4)))
        else:
            max_out = scaled_out
        max_in = min(inputs * window // maximum, window - max_out) if max_out == scaled_out else window - max_out
        options.append({"tokens": window, "max_input_tokens": max_in, "max_output_tokens": max_out})
    return options


def resolve_window(profile: dict, window: int) -> dict:
    for option in window_options(profile):
        if type(window) is int and option["tokens"] == window:
            return option
    raise ValueError("请选择当前 Agent 支持的上下文窗口")


def with_window(profile: dict, window: int) -> dict:
    option = resolve_window(profile, window)
    return {**profile, "llm": {**profile["llm"], "max_tokens": option["max_output_tokens"]},
            "agent": {**profile["agent"], "max_len": window, "max_input_tokens": option["max_input_tokens"]}}
