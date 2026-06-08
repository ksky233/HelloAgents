import requests
import os
from dotenv import load_dotenv, find_dotenv
from tavily import TavilyClient
from openai import OpenAI
import re

load_dotenv(find_dotenv()) # 加载环境变量，从.env文件中读取TAVILY_API_KEY
API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_API_BASE")
MODEL_ID = os.getenv("DEEPSEEK_MODEL_ID")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对Thought和Action：

Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]

Action的格式必须是以下之一：
1. 调用工具：function_name(arg_name="arg_value")
2. 结束任务：Finish[最终答案]

# 重要提示:
- 每次只输出一对Thought-Action
- Action必须在同一行，不要换行
- 当收集到足够信息可以回答用户问题时，必须使用 Action: Finish[最终答案] 格式结束

请开始吧！
"""

## 定义天气工具函数
def get_weather(city: str) -> str:
    """
    通过调用 wttr.in API 查询真实的天气信息。
    """
    # API端点，我们请求JSON格式的数据
    url = f"https://wttr.in/{city}?format=j1"
    
    try:

        response = requests.get(url)
        response.raise_for_status()   # 检查响应状态码是否为200 (成功)
        data = response.json() # 解析返回的JSON数据
        
        # 提取当前天气状况
        current_condition = data['current_condition'][0]
        weather_desc = current_condition['weatherDesc'][0]['value']
        temp_c = current_condition['temp_C']
        
        # 格式化成自然语言返回
        return f"{city}当前天气:{weather_desc}，气温{temp_c}摄氏度"
        
    except requests.exceptions.RequestException as e:
        return f"错误:查询天气时遇到网络问题 - {e}"
    except (KeyError, IndexError) as e:
        return f"错误:解析天气数据失败，可能是城市名称无效 - {e}"


def get_attraction(city: str, weather: str) -> str:
    """
    根据城市和天气，使用Tavily Search API搜索并返回优化后的景点推荐。
    """

    api_key = TAVILY_API_KEY
    if not api_key:
        return "错误:未配置TAVILY_API_KEY环境变量。"

    tavily = TavilyClient(api_key=api_key)
   
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"
    
    try:
        # include_answer=True会返回一个综合性的回答
        response = tavily.search(query=query, search_depth="basic", include_answer=True)
        
        if response.get("answer"): # response['answer'] 是一个基于所有搜索结果的总结性回答
            return response["answer"]
        
        formatted_results = [] # 如果没有综合性回答，则格式化原始结果
        for result in response.get("results", []):
            formatted_results.append(f"- {result['title']}: {result['content']}")
        
        if not formatted_results:
             return "抱歉，没有找到相关的旅游景点推荐。"

        return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted_results)

    except Exception as e:
        return f"错误:执行Tavily搜索时出现问题 - {e}"


# 注册工具函数
available_tools = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
}


class OpenAICompatibleClient:
    """
    一个用于调用任何兼容OpenAI接口的LLM服务的客户端。
    """
    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, system_prompt: str) -> str:
        """调用LLM API来生成回应。"""
        print("正在调用大语言模型...")
        try:
            messages = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': prompt}
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False
            )
            answer = response.choices[0].message.content
            print("大语言模型响应成功。")
            return answer
        except Exception as e:
            print(f"调用LLM API时发生错误: {e}")
            return "错误:调用语言模型服务时出错。"


## Agent Loop
# --- 1. 配置LLM客户端 ---
llm = OpenAICompatibleClient(
    model=MODEL_ID,
    api_key=API_KEY,
    base_url=BASE_URL
)

# --- 2. 初始化 ---
user_prompt = "你好，请帮我查询一下今天武汉的天气，然后根据天气推荐一个合适的旅游景点。"
prompt_history = [f"用户请求: {user_prompt}"]

print(f"用户输入: {user_prompt}\n" + "="*40)

# --- 3. 运行主循环 ---
for i in range(5): # 设置最大循环次数
    print(f"--- 循环 {i+1} ---\n")
    
    # 3.1. 构建Prompt
    full_prompt = "\n".join(prompt_history)
    
    # 3.2. 调用LLM进行思考
    llm_output = llm.generate(full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)
    # 模型可能会输出多余的Thought-Action，需要截断
    match = re.search(r'(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)', llm_output, re.DOTALL)
    if match:
        truncated = match.group(1).strip()
        if truncated != llm_output.strip():
            llm_output = truncated
            print("已截断多余的 Thought-Action 对")
    print(f"模型输出:\n{llm_output}\n")
    prompt_history.append(llm_output)
    
    # 3.3. 解析并执行行动
    # 手动解析Action字段，判断LLM的输出
    action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
    # 如果没有解析到Action字段，说明模型输出格式错误
    if not action_match:
        # 手动组织观察结果，这里是设置可以用于理解ToolMessage和Observation的差别
        observation = "错误: 未能解析到 Action 字段。请确保你的回复严格遵循 'Thought: ... Action: ...' 的格式。"
        observation_str = f"Observation: {observation}"  
        print(f"{observation_str}\n" + "="*40)
        prompt_history.append(observation_str) # 相当于ToolMessage
        continue
    # 解析到Action字段，继续分析Action内容
    action_str = action_match.group(1).strip()
    # 如果Action内容以Finish[...]开头，说明任务完成
    if action_str.startswith("Finish"):
        final_answer = re.match(r"Finish\[(.*)\]", action_str).group(1)
        print(f"任务完成，最终答案: {final_answer}")
        break
    
    # 不是Finish，就继续解析Action内容，提取工具调用和参数
    # 例如: Action: get_weather(city="武汉")
    tool_name = re.search(r"(\w+)\(", action_str).group(1)
    args_str = re.search(r"\((.*)\)", action_str).group(1)
    kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))

    # 调用工具函数，执行Action
    if tool_name in available_tools:
        observation = available_tools[tool_name](**kwargs) 
        print(f"触发工具调用 '{tool_name}'")
    else:
        observation = f"错误:未定义的工具 '{tool_name}'"

    # 3.4. 记录观察结果
    observation_str = f"Observation: {observation}"
    print(f"{observation_str}\n" + "="*40)
    prompt_history.append(observation_str)




#  执行结果示例
# 用户输入: 你好，请帮我查询一下今天武汉的天气，然后根据天气推荐一个合适的旅游景点。
# ========================================
# --- 循环 1 ---

# 正在调用大语言模型...
# 大语言模型响应成功。
# 模型输出:
# Thought: 用户需要查询武汉的天气，然后根据天气推荐景点。首先需要调用 get_weather 获取武汉的天气信息。
# Action: get_weather(city="武汉")

# 触发工具调用 'get_weather'
# Observation: 武汉当前天气:Partly Cloudy ，气温29摄氏度
# ========================================
# --- 循环 2 ---

# 正在调用大语言模型...
# 大语言模型响应成功。
# 模型输出:


# Observation: 错误: 未能解析到 Action 字段。请确保你的回复严格遵循 'Thought: ... Action: ...' 的格式。
# ========================================
# --- 循环 3 ---

# 正在调用大语言模型...
# 大语言模型响应成功。
# 模型输出:
# Thought: 获取到武汉天气为Partly Cloudy，气温29摄氏度。接下来需要根据天气推荐景点，调用get_attraction函数，传入城市和天气。
# Action: get_attraction(city="武汉", weather="Partly Cloudy")

# 触发工具调用 'get_attraction'
# Observation: Under partly cloudy weather, Wuhan's Huanghelou and the Yangtze River Bridge offer scenic views and pleasant walks. These spots are ideal for enjoying the city's cultural and historical ambiance without the heat.
# ========================================
# --- 循环 4 ---

# 正在调用大语言模型...
# 大语言模型响应成功。
# 模型输出:
# Thought: 获取天气和景点推荐都已完成，可以回答用户问题。
# Action: Finish[今天武汉天气为Partly Cloudy，气温29摄氏度。推荐游览黄鹤楼和武汉长江大桥，这些景点在部分多云天气下风景优美，适合散步，能享受到城市的历史文化氛围。]

# 任务完成，最终答案: 今天武汉天气为Partly Cloudy，气温29摄氏度。推荐游览黄鹤楼和武汉长江大桥，这些景点在部分多云天气下风景 优美，适合散步，能享受到城市的历史文化氛围。