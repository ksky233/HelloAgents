# Agent Loop 拆分版

这个目录是 `raw_agent_demo.py` 的独立拆分版，原文件保留不动，方便对照学习。

## 文件分工

- `prompts.py`: 存放 Agent 的系统提示词。
- `tools.py`: 存放可调用工具，以及工具注册表 `AVAILABLE_TOOLS`。
- `llm_client.py`: 封装 OpenAI 兼容接口调用。
- `parser.py`: 解析 LLM 输出中的 `Action`。
- `agent_loop.py`: 组织 `Thought -> Action -> Observation` 循环。
- `main.py`: 命令行入口。

## 运行方式

在项目根目录运行：

```powershell
python -m Part1.chapter1.agent_refactor.main
```

也可以传入自己的问题：

```powershell
python -m Part1.chapter1.agent_refactor.main "帮我查一下今天杭州天气，并推荐一个适合去的地方"
```

需要 `.env` 中存在：

```text
DEEPSEEK_API_KEY=...
DEEPSEEK_API_BASE=...
DEEPSEEK_MODEL_ID=...
TAVILY_API_KEY=...
```

