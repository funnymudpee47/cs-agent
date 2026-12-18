"""本地向量模型（BGE-small-zh-v1.5, ONNX 量化版）。

用途：不依赖任何 API、不花钱、断网可跑的 dense 基线。
CPU 上 44 段文本大约 1 秒，评测完全够用。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"
MAX_LEN = 512


class LocalEmbedder:
    name = "bge-small-zh-v1.5-onnx-int8"

    def __init__(self, model_dir: Path = MODEL_DIR):
        onnx_path = model_dir / "onnx" / "model_quantized.onnx"
        if not onnx_path.exists():
            raise RuntimeError(f"缺少模型文件：{onnx_path}，先跑 scripts/download_model.py")
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=MAX_LEN)
        self.tok.enable_padding(length=None)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.sess.get_inputs()]

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encs = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {}
        for name in self.input_names:
            if name == "input_ids":
                feeds[name] = ids
            elif name == "attention_mask":
                feeds[name] = mask
            elif name == "token_type_ids":
                feeds[name] = np.zeros_like(ids)
            else:
                raise RuntimeError(f"未知模型输入：{name}")
        out = self.sess.run(None, feeds)
        hidden = out[0]                      # [batch, seq, dim]
        cls = hidden[:, 0, :]                # BGE 用 [CLS] 做句向量
        return cls

    def embed(self, texts: list[str], batch_size: int = 16, show_progress: bool = False) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            vecs.append(self._encode_batch(texts[i:i + batch_size]))
            if show_progress:
                print(f"  encoded {min(i + batch_size, len(texts))}/{len(texts)}", end="\r")
        mat = np.vstack(vecs).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


if __name__ == "__main__":
    emb = LocalEmbedder()
    v = emb.embed(["Enco X3 的充电接口是 Type-C", "FreeBuds Neo 游戏延迟 43ms", "耳机拆封了还能退吗"])
    print("\nshape:", v.shape, "norm:", np.round(np.linalg.norm(v, axis=1), 4))
    sim = v @ v.T
    print("相似度矩阵:\n", np.round(sim, 3))
