# GGUF + llama.cpp 本地服务方案

这份文档只是保留本地运行方案的思路。当前第三章 demo 先走百炼云 API，避免被本地模型、编译环境和多模态适配细节拖慢。

## 适用场景

- 希望模型完全本地运行，不把文本、图片、视频发到云端。
- 希望后续做离线检索、私有数据向量库、局域网服务。
- 能接受下载 GGUF 模型文件，并单独启动一个本地模型服务。

## 需要哪些文件

以 `DevQuasar/Qwen.Qwen3-VL-Embedding-2B-GGUF` 为例：

- 主模型文件：只下载一个量化版本即可，例如 `Qwen.Qwen3-VL-Embedding-2B.Q4_K_M.gguf`。
- 多模态投影文件：做图像、视频等视觉输入时，需要 `mmproj-Qwen.Qwen3-VL-Embedding-2B.f16.gguf`。
- `.gitattributes` 不需要运行。
- `README.md` 只用于阅读说明，不需要运行。

如果只做纯文本 embedding，可能只需要主模型文件；如果做图文、视频、多模态融合向量，通常需要同时准备 `mmproj`。

## 是否需要 PyTorch

不需要。`llama.cpp` 直接加载 GGUF 文件运行，和 PyTorch / safetensors 路线不同。

需要注意的是：如果从源码编译 `llama.cpp`，需要 C/C++ 编译环境；如果使用预编译包，则不需要自己编译。

## 目录建议

```text
Part1/chapter3/
  models/
    Qwen.Qwen3-VL-Embedding-2B.Q4_K_M.gguf
    mmproj-Qwen.Qwen3-VL-Embedding-2B.f16.gguf
```

模型文件通常较大，不建议提交到 git。

## 启动本地服务

示例命令：

```powershell
llama-server `
  -m Part1\chapter3\models\Qwen.Qwen3-VL-Embedding-2B.Q4_K_M.gguf `
  --mmproj Part1\chapter3\models\mmproj-Qwen.Qwen3-VL-Embedding-2B.f16.gguf `
  --embedding `
  --host 127.0.0.1 `
  --port 8080
```

启动后，业务代码通过 HTTP 调用本地服务。这样 Python 项目本身不需要安装 PyTorch，也不需要直接链接 C++ 推理库。

## Python 调用示例

```python
import requests

response = requests.post(
    "http://127.0.0.1:8080/v1/embeddings",
    json={
        "model": "local",
        "input": "一只猫坐在窗边",
    },
    timeout=60,
)
response.raise_for_status()
embedding = response.json()["data"][0]["embedding"]
print(len(embedding))
```

## 和云 API 的取舍

本地服务的优点：

- 数据不出本机。
- 不按调用次数计费。
- 可以和本地向量库组合做完整离线检索。

本地服务的缺点：

- 要下载模型文件。
- 要处理 llama.cpp 安装、版本、多模态 `mmproj` 适配。
- 需要本机 CPU/GPU 性能支撑。
- 学习 demo 会多一层服务进程，心智负担比直接调 API 更重。

所以当前项目先使用百炼 `qwen3-vl-embedding` 云 API，把重点放在向量化、融合向量、独立向量和相似度计算这些概念上。

## 参考

- llama.cpp 多模态文档：https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md
- 百炼多模态向量化文档：https://www.alibabacloud.com/help/zh/model-studio/multimodal-embedding-api-reference
