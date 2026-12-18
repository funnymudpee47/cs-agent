"""Embedding 客户端：读 .env / 环境变量，批量调方舟，带本地缓存。

缓存的意义：同一段文本不会重复付费，评测可复现，断网也能重跑。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "embeddings.json"


def load_env() -> dict[str, str]:
    """先读真实环境变量，再用 .env 补。.env 不入库（见 .gitignore）。"""
    env = dict(os.environ)
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip())
    return env


class Embedder:
    def __init__(self, batch_size: int = 20, retries: int = 4):
        env = load_env()
        self.api_key = env.get("ARK_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("缺少 ARK_API_KEY：在 E:\\cs-agent\\.env 里写 ARK_API_KEY=...")
        self.base_url = env.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
        self.model = env.get("ARK_EMBED_MODEL", "doubao-embedding-large-text-250515")
        self.batch_size = batch_size
        self.retries = retries
        self._cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        CACHE.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _sig(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _call(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts, "encoding_format": "float"}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = httpx.post(f"{self.base_url}/embeddings", json=payload, headers=headers, timeout=60)
                if r.status_code == 200:
                    body = r.json()
                    return [d["embedding"] for d in body["data"]]
                last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                raise last_err
            except httpx.HTTPError as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"embedding 调用失败：{last_err}")

    def embed(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """返回归一化后的 float32 矩阵。缺失的走 API，已缓存的直接读。"""
        todo = [t for t in texts if self._sig(t) not in self._cache]
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            vecs = self._call(batch)
            for t, v in zip(batch, vecs):
                self._cache[self._sig(t)] = v
            if show_progress:
                done = min(i + self.batch_size, len(todo))
                print(f"  embedded {done}/{len(todo)}")
            CACHE.write_text(json.dumps(self._cache), encoding="utf-8")

        mat = np.array([self._cache[self._sig(t)] for t in texts], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


if __name__ == "__main__":
    emb = Embedder()
    print("model:", emb.model)
    v = emb.embed(["Enco X3 的充电接口是 Type-C", "FreeBuds Neo 游戏延迟 43ms"], show_progress=True)
    print("shape:", v.shape, "norm:", np.round(np.linalg.norm(v, axis=1), 4))
