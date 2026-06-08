# 知识点1：函数字典调用

```python
observation = available_tools[tool_name](**kwargs)
```

这一行其实包含了 **4 个 Python 特性** 串联在一起：

---

### 1️⃣ 字典查找（Dict Lookup）

```python
available_tools[tool_name]
```

`available_tools` 是一个**字典**，键是字符串（工具名），值是**函数对象本身**：

```python
available_tools = {
    "get_weather": get_weather,    # 值是函数对象，不是函数调用结果
    "get_attraction": get_attraction,
}
```

当 `tool_name = "get_weather"` 时，`available_tools["get_weather"]` 返回的是 `get_weather` 这个**函数对象**。

> 💡 Python 中函数是「一等公民」，可以像普通值一样存在字典里、赋给变量、作为参数传递。

---

### 2️⃣ 函数是可调用对象（Functions are Callable）

```python
available_tools[tool_name]   # → 得到函数对象
available_tools[tool_name]() # → 调用这个函数
```

因为字典的值存的是函数引用，所以拿到之后可以直接加 `()` 调用它。这跟直接写 `get_weather()` 效果一样，但好处是**函数名是动态的**，由 `tool_name` 变量决定。

---

### 3️⃣ `**kwargs` — 字典解包为关键字参数（Dict Unpacking）

这是最核心的特性。先看 `kwargs` 是怎么来的（[第189行](file:///e:/AI_Projects/LearnProjects/HelloAgents/Part1/raw_agent_demo.py#L189)）：

```python
# 从 LLM 输出中解析出参数，例如: city="武汉"
kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))
# 结果: kwargs = {"city": "武汉"}
```

`kwargs` 是一个**普通字典** `{"city": "武汉"}`。

`**` 操作符的作用是**把字典解包成关键字参数**：

```python
# 这两种写法完全等价：
get_weather(city="武汉")                  # 手动写参数
get_weather(**{"city": "武汉"})            # 用 ** 解包字典
```

展开过程：
```python
available_tools["get_weather"](**{"city": "武汉"})
# 等价于 ↓
get_weather(city="武汉")
```

> 💡 `**` 在不同位置有不同含义：
> - **函数调用时 `f(**dict)`**：解包字典为关键字参数（这里就是这种用法）
> - **函数定义时 `def f(**kwargs)`**：收集多余的关键字参数为字典

---

### 4️⃣ 链式调用（Chaining）

整行其实是一个链式操作：

```python
observation = available_tools[tool_name](**kwargs)
#              ─────────┬─────────── ──┬───
#               ① 从字典取出函数对象    ② 解包字典并调用
```

等价于分步写：

```python
func = available_tools[tool_name]   # ① 取出函数
observation = func(**kwargs)         # ② 调用函数
```

---

### 🎯 为什么这样设计？

这是 Agent 框架中非常经典的**工具路由模式**：

- LLM 输出的是文本，如 `get_weather(city="武汉")`
- 代码用正则解析出 `tool_name="get_weather"` 和 `kwargs={"city": "武汉"}`
- 然后通过 `字典查找 + **解包` 动态调用对应函数

这样做的好处是：**新增工具只需要往字典里注册一个条目**，不需要改任何调用逻辑。这就是 LangChain、OpenAI Function Calling 等框架底层的核心思想。