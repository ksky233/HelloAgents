import argparse
import json

from dashscope_multimodal_embedding import (
    SUPPORTED_DIMENSIONS,
    build_payload,
    get_api_key,
    print_response_summary,
    request_embedding,
)


DEFAULT_CONTENTS = [
    {"text": "This is a test text for generating a multimodal fusion embedding."},
    {"image": "https://dashscope.oss-cn-beijing.aliyuncs.com/images/256_1.png"},
    {
        "video": (
            "https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/"
            "zh-CN/20250107/lbcemt/new+video.mp4"
        )
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FusionDemo: generate one fused multimodal embedding."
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
        help="Print full API response. The embedding array is long.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_payload(
        contents=DEFAULT_CONTENTS,
        enable_fusion=True,
        dimension=args.dimension,
    )
    response_data = request_embedding(payload, get_api_key())

    if args.raw:
        print(json.dumps(response_data, ensure_ascii=False, indent=2))
    else:
        print_response_summary(response_data)


if __name__ == "__main__":
    main()

