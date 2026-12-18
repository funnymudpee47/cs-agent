"""BM25 检索档：不依赖模型，作为 baseline 与 hybrid 的一路召回。"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_CJK_SEG = re.compile(r"[\u4e00-\u9fff]+")
_LATIN = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """中文按字符二元组切，英文数字按整词切。不引入分词器，保证基线可复现。"""
    text = text.lower()
    tokens: list[str] = []
    for seg in _CJK_SEG.findall(text):
        tokens.extend(seg if len(seg) == 1 else [seg[i:i + 2] for i in range(len(seg) - 1)])
    tokens.extend(_LATIN.findall(text))
    return tokens


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.ids = [c["chunk_id"] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search_many(self, queries: list[str], topk: int = 20) -> list[list[str]]:
        out = []
        for q in queries:
            scores = self.bm25.get_scores(tokenize(q))
            order = scores.argsort()[::-1][:topk]
            out.append([self.ids[i] for i in order])
        return out
