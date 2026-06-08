import argparse
import json

from dashscope_multimodal_embedding import (
    SUPPORTED_DIMENSIONS,
    build_payload,
    cosine_similarity,
    extract_embeddings,
    get_api_key,
    request_embedding,
)


IMAGE_URL = "https://pic1.imgdb.cn/item/6a18f351105bdfb81152dc8d.jpg"
TEXT_QUERIES = ["向日葵", "向日葵花田", "晚霞"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare one image embedding with several text embeddings."
    )
    parser.add_argument(
        "--dimension",
        type=int,
        choices=SUPPORTED_DIMENSIONS,
        default=None,
        help="Optional output dimension. Default is model dimension.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Print full API response before similarity results.",
    )
    return parser.parse_args()


def get_vector(item: dict) -> list[float]:
    vector = item.get("embedding")
    if not isinstance(vector, list):
        return []
    return vector


def main() -> None:
    args = parse_args()
    contents = [{"image": IMAGE_URL}] + [{"text": text} for text in TEXT_QUERIES]
    payload = build_payload(
        contents=contents,
        enable_fusion=False,
        dimension=args.dimension,
    )
    response_data = request_embedding(payload, get_api_key())

    if args.raw:
        print(json.dumps(response_data, ensure_ascii=False, indent=2))

    embeddings = extract_embeddings(response_data)
    if len(embeddings) < len(contents):
        raise RuntimeError(
            f"Expected at least {len(contents)} embeddings, got {len(embeddings)}."
        )

    image_vector = get_vector(embeddings[0])
    if not image_vector:
        raise RuntimeError("Image embedding is empty.")

    results = []
    for text, item in zip(TEXT_QUERIES, embeddings[1:]):
        text_vector = get_vector(item)
        if not text_vector:
            raise RuntimeError(f"Text embedding is empty: {text}")
        results.append((text, cosine_similarity(image_vector, text_vector)))

    results.sort(key=lambda item: item[1], reverse=True)

    print(f"image: {IMAGE_URL}")
    print(f"image_dimension: {len(image_vector)}")
    print("similarity:")
    for text, score in results:
        print(f"- {text}: {score:.6f}")


if __name__ == "__main__":
    main()
