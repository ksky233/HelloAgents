import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo_root))
    from Part1.chapter1.agent_refactor.agent_loop import AgentRunner
    from Part1.chapter1.agent_refactor.llm_client import OpenAICompatibleClient
    from Part1.chapter1.agent_refactor.tools import AVAILABLE_TOOLS
else:
    from .agent_loop import AgentRunner
    from .llm_client import OpenAICompatibleClient
    from .tools import AVAILABLE_TOOLS


DEFAULT_PROMPT = "你好，请帮我查询一下今天武汉的天气，然后根据天气推荐一个合适的旅游景点。"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the refactored Agent Loop demo.")
    parser.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_PROMPT,
        help="用户请求，不传则使用默认旅行助手示例。",
    )
    args = parser.parse_args()

    llm = OpenAICompatibleClient.from_env()
    agent = AgentRunner(llm=llm, tools=AVAILABLE_TOOLS)
    agent.run(args.prompt)


if __name__ == "__main__":
    main()

