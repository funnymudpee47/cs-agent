"""评测运行器：同一份语料、同一套 case，跑指定档位，输出指标 + 失败明细。

用法：
    python -m src.eval.runner --mode bm25
    python -m src.eval.runner --mode dense
    python -m src.eval.runner --mode hybrid
    python -m src.eval.runner --all          # 三档一起跑，出对比表
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from src.eval.metrics import evaluate
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever, rrf_fuse

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "chunks.jsonl"
RESULTS = ROOT / "results"


def load_chunks() -> list[dict]:
    rows = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise SystemExit("chunks.jsonl 为空，先跑 python -m src.ingest.chunk")
    return rows


def load_cases(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_modes(chunks: list[dict], cases: list[dict], mode: str) -> dict[str, list[list[str]]]:
    queries = [c["query"] for c in cases]
    ranked: dict[str, list[list[str]]] = {}
    if mode in ("bm25", "hybrid"):
        ranked["bm25"] = BM25Retriever(chunks).search_many(queries, topk=20)
    if mode in ("dense", "hybrid"):
        ranked["dense"] = DenseRetriever(chunks).search_many(queries, topk=20)
    if mode == "hybrid":
        ranked["hybrid"] = [rrf_fuse([b, d]) for b, d in zip(ranked["bm25"], ranked["dense"])]
    return ranked


def run(mode: str, cases_path: Path) -> dict:
    chunks = load_chunks()
    cases = load_cases(cases_path)
    ranked = build_modes(chunks, cases, mode)

    reports, all_rows = {}, {}
    for name, lists in ranked.items():
        rows = [{**c, "ranked_ids": r} for c, r in zip(cases, lists)]
        all_rows[name] = rows
        reports[name] = evaluate(rows)

    meta = {
        "mode": mode,
        "cases": cases_path.name,
        "n_chunks": len(chunks),
        "git_commit": git_commit(),
        "run_at": datetime.now().isoformat(timespec="seconds"),
    }
    art = {"meta": meta, "metrics": reports,
           "failures": {n: [r for r in rows if r["gold_chunk_ids"]
                            and not set(r["gold_chunk_ids"]) & set(r["ranked_ids"][:5])]
                        for n, rows in all_rows.items()}}

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{mode}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(art, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": out, "reports": reports, "failures": art["failures"], "rows": all_rows, "n": len(chunks)}


def print_report(res: dict) -> None:
    print(f"\n=== {res['n']} chunks / {sum(res['reports'].values() and [1])} 档 ===")
    head = f"{'档位':<24}{'R@5':>8}{'R@20':>8}{'MRR':>8}"
    print(head)
    for name, rep in res["reports"].items():
        print(f"{name:<24}{rep['recall@5']:>8}{rep['recall@20']:>8}{rep['mrr']:>8}")
    for name, rep in res["reports"].items():
        print(f"\n  --- {name} 按类别 ---")
        for cat, v in rep["by_category"].items():
            print(f"  {cat:<6} n={v['n']:<3} R@5={v['recall@5']:<6} R@20={v['recall@20']:<6} MRR={v['mrr']}")
    for name, fails in res["failures"].items():
        if fails:
            print(f"\n  --- {name} 未进 Top5（{len(fails)} 条）---")
            for f in fails:
                print(f"  {f['id']} {f['query']}  gold={f['gold_chunk_ids']} got={f['ranked_ids'][:3]}")
    print(f"\n结果已写入 {res['path']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="bm25", choices=["bm25", "dense", "hybrid", "all"])
    ap.add_argument("--cases", default="data/eval/cases_biz.jsonl")
    args = ap.parse_args()
    modes = ["bm25", "dense", "hybrid"] if args.mode == "all" else [args.mode]
    for m in modes:
        print_report(run(m, ROOT / args.cases))


if __name__ == "__main__":
    main()
