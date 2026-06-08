import os


class OpenAICompatibleClient:
    """Small wrapper for any OpenAI-compatible chat completion service."""

    def __init__(self, model: str, api_key: str, base_url: str):
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError("未安装 openai，请先安装项目依赖。") from error

        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    @classmethod
    def from_env(cls) -> "OpenAICompatibleClient":
        try:
            from dotenv import find_dotenv, load_dotenv
        except ImportError as error:
            raise RuntimeError("未安装 python-dotenv，请先安装项目依赖。") from error

        load_dotenv(find_dotenv())

        model = os.getenv("DEEPSEEK_MODEL_ID")
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_API_BASE")

        missing = [
            name
            for name, value in {
                "DEEPSEEK_MODEL_ID": model,
                "DEEPSEEK_API_KEY": api_key,
                "DEEPSEEK_API_BASE": base_url,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError("缺少环境变量: " + ", ".join(missing))

        return cls(model=model, api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, system_prompt: str) -> str:
        print("正在调用大语言模型...")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                stream=False,
            )
            print("大语言模型响应成功。")
            return response.choices[0].message.content or ""
        except Exception as error:
            print(f"调用LLM API时发生错误: {error}")
            return "错误:调用语言模型服务时出错。"
