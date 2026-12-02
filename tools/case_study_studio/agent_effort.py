"""Studio's per-Agent thinking controls; Graph and Judge have separate profiles."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentEffort:
    choices: tuple[str, ...]
    default: str
    template_switch: bool = False

    def public(self) -> dict:
        return {"effort_options": list(self.choices), "default_effort": self.default}

    def validate(self, value: object) -> str:
        if not isinstance(value, str) or value not in self.choices:
            raise ValueError("当前 Agent 模型的思考强度可选：" + "、".join(self.choices))
        return value

    def apply(self, llm: dict, value: str) -> None:
        value = self.validate(value)
        if self.template_switch:
            # Qwen's served chat template has a boolean switch, not GPT effort levels.
            body = llm.setdefault("extra_body", {})
            body.pop("reasoning_effort", None)
            body.setdefault("chat_template_kwargs", {})["enable_thinking"] = value == "on"
        else:
            # LiteLLM GPT profiles run on the OpenAI Responses protocol (`llm.effort`).
            llm["protocol"] = "responses"
            llm["effort"] = value
            if isinstance(llm.get("extra_body"), dict):
                llm["extra_body"].pop("reasoning_effort", None)
                if not llm["extra_body"]:
                    llm.pop("extra_body", None)

    def read(self, llm: dict) -> str | None:
        if self.template_switch:
            body = llm.get("extra_body") or {}
            switch = (body.get("chat_template_kwargs") or {}).get("enable_thinking")
            return ("on" if switch else "off") if isinstance(switch, bool) else None
        value = llm.get("effort")
        return value if isinstance(value, str) and value in self.choices else None


LITELLM_GPT_PROFILES = {"gpt6-luna": "GPT-6-Luna", "gpt6-sol": "GPT-6-Sol"}
AGENT_EFFORTS = {
    **dict.fromkeys(LITELLM_GPT_PROFILES, AgentEffort(("none", "low", "medium", "high"), "low")),
    "qwen35-9b": AgentEffort(("on", "off"), "on", template_switch=True),
}
