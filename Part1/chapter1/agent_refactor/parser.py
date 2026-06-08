import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolAction:
    tool_name: str
    kwargs: dict[str, str]
    raw: str


@dataclass(frozen=True)
class FinishAction:
    answer: str
    raw: str


@dataclass(frozen=True)
class InvalidAction:
    error: str
    raw: str


ParsedAction = ToolAction | FinishAction | InvalidAction


def keep_first_thought_action(text: str) -> str:
    """Keep only the first Thought/Action pair when the model says too much."""
    match = re.search(
        r"(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)",
        text,
        re.DOTALL,
    )
    if not match:
        return text.strip()
    return match.group(1).strip()


def parse_action(llm_output: str) -> ParsedAction:
    action_match = re.search(r"Action:\s*(.*)", llm_output, re.DOTALL)
    if not action_match:
        return InvalidAction(
            error="未能解析到 Action 字段。请确保回复遵循 'Thought: ... Action: ...'。",
            raw=llm_output,
        )

    action_text = action_match.group(1).strip()
    if action_text.startswith("Finish"):
        finish_match = re.fullmatch(r"Finish\[(.*)\]", action_text, re.DOTALL)
        if not finish_match:
            return InvalidAction(
                error="Finish 格式错误，正确格式是 Finish[最终答案]。",
                raw=action_text,
            )
        return FinishAction(answer=finish_match.group(1), raw=action_text)

    tool_call_match = re.fullmatch(r"(\w+)\((.*)\)", action_text, re.DOTALL)
    if not tool_call_match:
        return InvalidAction(
            error="工具调用格式错误，正确格式如 get_weather(city=\"武汉\")。",
            raw=action_text,
        )

    tool_name = tool_call_match.group(1)
    args_text = tool_call_match.group(2)
    kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_text))
    return ToolAction(tool_name=tool_name, kwargs=kwargs, raw=action_text)

