"""下载本地向量模型（BGE-small-zh-v1.5 的 ONNX 量化版，约 23 MB）。

国内直连 huggingface.co 不通，默认走 hf-mirror.com。
用法：python scripts/download_model.py
"""
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "bge-small-zh-v1.5"
REPO = "Xenova/bge-small-zh-v1.5"
MIRROR = "https://hf-mirror.com/{repo}/resolve/main/{path}"
FILES = ["onnx/model_quantized.onnx", "tokenizer.json", "config.json", "tokenizer_config.json", "special_tokens_map.json"]


def main() -> None:
    for f in FILES:
        dst = DEST / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 0:
            print(f"skip  {f}")
            continue
        with httpx.stream("GET", MIRROR.format(repo=REPO, path=f), timeout=120, follow_redirects=True) as r:
            r.raise_for_status()
            with open(dst, "wb") as fp:
                for chunk in r.iter_bytes(65536):
                    fp.write(chunk)
        print(f"ok    {f:32} {dst.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
