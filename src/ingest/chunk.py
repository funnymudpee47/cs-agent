"""把 data/raw/skus/spu*.json 转成带 id 的检索块。

输出 data/chunks.jsonl，每行一个 chunk：
  chunk_id   形如 spu01_spec_01，评测时作为 gold_chunk_ids 的取值
  spu_id     归属的商品
  chunk_type spec / param / selling / package / policy / variant
  text       用于向量化与检索的自然语言文本（不是 JSON 片段）
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKU_DIR = ROOT / "data" / "raw" / "skus"
OUT = ROOT / "data" / "chunks.jsonl"

# 参数按语义分组，同一组进一个 chunk：同组内的字段常被一起问到
SPEC_GROUPS = {
    "basic": ["型号", "商品编号", "国补备案型号", "场景", "佩戴方式", "连接", "兼容", "功能"],
    "param": ["续航时间", "防尘性能", "防水等级", "防护等级", "主动降噪", "降噪", "降噪深度",
              "蓝牙版本", "充电接口", "发声单元", "耳机重量", "充电盒电池容量", "延迟", "音质"],
}
GROUP_LABEL = {
    "basic": "基本信息",
    "param": "核心参数",
}


def to_sentence(key: str, value: str) -> str:
    """把 键:值 写成自然语言，避免向量检索召不回字段式文本。"""
    table = {
        "续航时间": f"续航时间为 {value}",
        "防尘性能": f"防尘性能为 {value}",
        "防水等级": f"防水等级为 {value}",
        "防护等级": f"防护等级为 {value}",
        "充电接口": f"充电接口为 {value}",
        "佩戴方式": f"佩戴方式为 {value}",
        "蓝牙版本": f"支持蓝牙 {value}",
        "降噪深度": f"降噪深度达到 {value}",
        "主动降噪": f"支持主动降噪（{value}）",
        "耳机重量": f"单只耳机重量为 {value}",
        "充电盒电池容量": f"充电盒电池容量为 {value}",
        "发声单元": f"发声单元为 {value}",
        "延迟": f"延迟为 {value}",
        "商品编号": f"京东商品编号为 {value}",
    }
    return table.get(key, f"{key}为 {value}")


def model_head(d: dict) -> str:
    return f"{d['brand']} {d['model']}（{d.get('form_factor') or d.get('category')}）"


def build(spu_path: Path) -> list[dict]:
    d = json.loads(spu_path.read_text(encoding="utf-8"))
    spu_id = d["spu_id"]
    head = model_head(d)
    out: list[dict] = []

    def add(chunk_type: str, text: str) -> None:
        idx = sum(1 for c in out if c["chunk_type"] == chunk_type) + 1
        out.append({
            "chunk_id": f"{spu_id}_{chunk_type}_{idx:02d}",
            "spu_id": spu_id,
            "model": d["model"],
            "brand": d["brand"],
            "chunk_type": chunk_type,
            "text": text,
        })

    specs = {k: v for k, v in (d.get("specs") or {}).items() if v}
    for gname, keys in SPEC_GROUPS.items():
        picked = [(k, specs[k]) for k in keys if k in specs]
        if not picked:
            continue
        sentences = [to_sentence(k, str(v)) for k, v in picked]
        add("spec" if gname == "param" else "param",
            f"{head} 的{GROUP_LABEL[gname]}：{'；'.join(sentences)}。")

    if d.get("selling_points"):
        add("selling", f"{head} 的主要卖点：{'；'.join(d['selling_points'])}。")

    if d.get("box"):
        add("package", f"{head} 的包装清单：{d['box']}。")

    policy = d.get("return_policy") or ""
    services = d.get("services") or []
    if policy or services:
        text = f"{head} 的售后与退换政策：{policy}。" if policy else f"{head} 的售后政策："
        if services:
            text += f"服务包含：{'、'.join(services)}。"
        add("policy", text)

    variants = d.get("variants") or []
    if variants:
        colors = []
        versions = []
        for v in variants:
            if v.get("color") and v["color"] not in colors:
                colors.append(v["color"])
            if v.get("version") and v["version"] not in versions:
                versions.append(v["version"])
        text = (f"{head} 共有 {len(variants)} 个规格，可选颜色：{'、'.join(colors)}；"
                f"可选版本：{'、'.join(versions)}。")
        add("variant", text)

    return out


def main() -> None:
    rows: list[dict] = []
    for p in sorted(SKU_DIR.glob("spu*.json")):
        rows.extend(build(p))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 {len(rows)} 个 chunk -> {OUT}")
    types: dict[str, int] = {}
    for r in rows:
        types[r["chunk_type"]] = types.get(r["chunk_type"], 0) + 1
    print("按类型统计:", types)


if __name__ == "__main__":
    main()
