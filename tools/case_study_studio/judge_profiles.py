"""Studio's report Judge presets. Agent/Graph settings are independent."""
from benchmarks.public.reports.drb2_judge import DEFAULT_MODEL, DEFAULT_REASONING_EFFORT

JUDGE_EFFORTS = {DEFAULT_MODEL: DEFAULT_REASONING_EFFORT, "gpt-6-luna": "high"}


def judge_preset(model: str) -> dict[str, str]:
    if not isinstance(model, str) or model not in JUDGE_EFFORTS:
        raise ValueError("请选择列表中的报告评分 Judge")
    return {"model": model, "reasoning_effort": JUDGE_EFFORTS[model]}


def worker_selection(config: dict, recorded: dict | None = None) -> dict[str, str]:
    # A historical run may have been regraded since launch. Match its published
    # scores on retry, including custom (pre-selector) model/effort pairs.
    if isinstance(recorded, dict) and all(isinstance(recorded.get(k), str) and recorded[k]
                                          for k in ("model", "reasoning_effort")):
        return {k: recorded[k] for k in ("model", "reasoning_effort")}
    return judge_preset(config["judge_profile"]) if "judge_profile" in config else {}
