import json
import math
import os
from typing import Any
from dotenv import load_dotenv
load_dotenv()
import requests


API_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
    "multimodal-embedding/multimodal-embedding"
)
MODEL = "qwen3-vl-embedding"
SUPPORTED_DIMENSIONS = [2560, 2048, 1536, 1024, 768, 512, 256]


def get_api_key() -> str:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise SystemExit("Please set DASHSCOPE_API_KEY first.")
    return api_key


def build_payload(
    contents: list[dict[str, str]],
    enable_fusion: bool,
    dimension: int | None = None,
) -> dict[str, Any]:
    parameters: dict[str, Any] = {"enable_fusion": enable_fusion}
    if dimension is not None:
        parameters["dimension"] = dimension

    return {
        "model": MODEL,
        "input": {"contents": contents},
        "parameters": parameters,
    }


def request_embedding(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )

    try:
        data = response.json()
    except ValueError as error:
        raise RuntimeError(f"Response is not valid JSON: {response.text}") from error

    if response.status_code >= 400:
        raise RuntimeError(json.dumps(data, ensure_ascii=False, indent=2))

    return data


def extract_embeddings(response_data: dict[str, Any]) -> list[dict[str, Any]]:
    return response_data.get("output", {}).get("embeddings", [])


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def print_response_summary(response_data: dict[str, Any]) -> None:
    embeddings = extract_embeddings(response_data)
    print(f"request_id: {response_data.get('request_id')}")
    print(f"usage: {json.dumps(response_data.get('usage', {}), ensure_ascii=False)}")
    print(f"embedding_count: {len(embeddings)}")

    for item in embeddings:
        vector = item.get("embedding", [])
        print(
            "embedding "
            f"index={item.get('index')} "
            f"type={item.get('type')} "
            f"dimension={len(vector)} "
            f"preview={vector[:5]}"
        )

