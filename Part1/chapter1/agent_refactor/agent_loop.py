from collections.abc import Mapping

from .parser import (
    FinishAction,
    InvalidAction,
    ToolAction,
    keep_first_thought_action,
    parse_action,
)
from .prompts import AGENT_SYSTEM_PROMPT
from .tools import Tool


class AgentRunner:
    """Run the Thought/Action/Observation loop."""

    def __init__(
        self,
        llm,
        tools: Mapping[str, Tool],
        system_prompt: str = AGENT_SYSTEM_PROMPT,
        max_steps: int = 5,
    ):
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, user_prompt: str) -> str:
        prompt_history = [f"用户请求: {user_prompt}"]

        print(f"用户输入: {user_prompt}\n" + "=" * 40)

        for step in range(1, self.max_steps + 1):
            print(f"--- 循环 {step} ---\n")

            full_prompt = "\n".join(prompt_history)
            raw_output = self.llm.generate(full_prompt, system_prompt=self.system_prompt)
            llm_output = keep_first_thought_action(raw_output)
            if llm_output != raw_output.strip():
                print("已截断多余的 Thought-Action 对")

            print(f"模型输出:\n{llm_output}\n")
            prompt_history.append(llm_output)

            action = parse_action(llm_output)
            if isinstance(action, InvalidAction):
                observation = "错误: " + action.error
            elif isinstance(action, FinishAction):
                print(f"任务完成，最终答案: {action.answer}")
                return action.answer
            elif isinstance(action, ToolAction):
                observation = self._execute_tool(action)
            else:
                observation = "错误: 未知的 Action 类型。"

            observation_text = f"Observation: {observation}"
            print(f"{observation_text}\n" + "=" * 40)
            prompt_history.append(observation_text)

        return "达到最大循环次数，任务未完成。"

    def _execute_tool(self, action: ToolAction) -> str:
        if action.tool_name not in self.tools:
            return f"未定义的工具 '{action.tool_name}'"

        try:
            result = self.tools[action.tool_name](**action.kwargs)
            print(f"触发工具调用 '{action.tool_name}'")
            return result
        except TypeError as error:
            return f"工具参数错误 - {error}"
        except Exception as error:
            return f"工具执行失败 - {error}"

