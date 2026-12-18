"""检索指标：Recall@k / MRR / 覆盖率。

只对“应该由知识库回答”的 case 统计召回；
tool / refuse / clarify 三类不参与召回统计，单独计数。
"""
from __future__ import annotations

from typing import Iterable


def recall_at_k(ranked: Iterable[str], gold: set[str], k: int) -> bool:
    return bool(gold & set(list(ranked)[:k]))


def mrr(ranked: list[str], gold: set[str]) -> float:
    for i, cid in enumerate(ranked, 1):
        if cid in gold:
            return 1.0 / i
    return 0.0


def evaluate(rows: list[dict], ks: tuple[int, ...] = (5, 20)) -> dict:
    """rows: 每条含 category / expected_action / gold_chunk_ids / ranked_ids"""
    scored = [r for r in rows if r["gold_chunk_ids"]]
    neg = [r for r in rows if not r["gold_chunk_ids"]]

    out: dict = {"n_total": len(rows), "n_scored": len(scored), "n_negative": len(neg)}
    for k in ks:
        out[f"recall@{k}"] = round(
            sum(1 for r in scored if recall_at_k(r["ranked_ids"], set(r["gold_chunk_ids"]), k)) / len(scored), 4
        ) if scored else 0.0
    out["mrr"] = round(sum(mrr(r["ranked_ids"], set(r["gold_chunk_ids"])) for r in scored) / len(scored), 4) if scored else 0.0

    # 覆盖率：gold 有几块被召回到（多跳题专用，衡量是否漏召回）
    cover = []
    for r in scored:
        gold = set(r["gold_chunk_ids"])
        cover.append(len(gold & set(r["ranked_ids"][:20])) / len(gold))
    out["gold_coverage@20"] = round(sum(cover) / len(cover), 4) if cover else 0.0

    # 按类别拆开，这是归因的入口
    by_cat: dict[str, dict] = {}
    for r in scored:
        c = r["category"]
        b = by_cat.setdefault(c, {"n": 0, "hit@5": 0, "hit@20": 0, "rr": 0.0})
        b["n"] += 1
        b["hit@5"] += int(recall_at_k(r["ranked_ids"], set(r["gold_chunk_ids"]), 5))
        b["hit@20"] += int(recall_at_k(r["ranked_ids"], set(r["gold_chunk_ids"]), 20))
        b["rr"] += mrr(r["ranked_ids"], set(r["gold_chunk_ids"]))
    for c, b in by_cat.items():
        n = b["n"]
        by_cat[c] = {
            "n": n,
            f"recall@5": round(b["hit@5"] / n, 4),
            f"recall@20": round(b["hit@20"] / n, 4),
            "mrr": round(b["rr"] / n, 4),
        }
    out["by_category"] = by_cat
    return out
