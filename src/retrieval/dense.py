"""Dense 检索档：句向量 + 余弦相似度。

向量只算一次，缓存在 .cache/chunk_vecs.npy（同模型 + 同语料版本才复用），
改 chunk 后缓存自动失效，不用手动清。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.retrieval.local_embed import LocalEmbedder

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache"


def _fingerprint(model_name: str, chunks: list[dict]) -> str:
    h = hashlib.sha1(model_name.encode())
    for c in chunks:
        h.update(c["chunk_id"].encode())
        h.update(c["text"].encode())
    return h.hexdigest()[:16]


class DenseRetriever:
    def __init__(self, chunks: list[dict], embedder=None):
        self.chunks = chunks
        self.ids = [c["chunk_id"] for c in chunks]
        self.embedder = embedder or LocalEmbedder()
        self.name = f"dense:{self.embedder.name}"

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fp = _fingerprint(self.embedder.name, chunks)
        cache = CACHE_DIR / f"chunk_vecs_{fp}.npy"
        if cache.exists():
            self.doc_vecs = np.load(cache)
        else:
            print(f"  首次编码 {len(chunks)} 个 chunk ...")
            self.doc_vecs = self.embedder.embed([c["text"] for c in chunks], show_progress=True)
            np.save(cache, self.doc_vecs)
            print()

    def search_many(self, queries: list[str], topk: int = 20) -> list[list[str]]:
        qv = self.embedder.embed(queries)
        sims = qv @ self.doc_vecs.T                      # 都已归一化，内积即余弦
        out = []
        for row in sims:
            order = row.argsort()[::-1][:topk]
            out.append([self.ids[i] for i in order])
        return out


def rrf_fuse(rank_lists: list[list[str]], k: int = 60, topk: int = 20) -> list[str]:
    """Reciprocal Rank Fusion：多路召回按 1/(k+rank) 累加，不依赖各路的分数尺度。"""
    scores: dict[str, float] = {}
    for ranked in rank_lists:
        for rank, cid in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return [cid for cid, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:topk]]
