"""
사람이 판단한 어울림(fit_labels.json)으로 점수 방식들을 비교한다.

각 기준 상품의 후보 묶음을 점수 방식마다 다시 정렬하고, 위쪽에 "어울림" 판정이 얼마나 많은지 본다.
  P@3, P@5    상위 3개, 5개 중 "어울림"(2점) 비율
  NDCG@5      어울림 2점, 애매 1점, 안 어울림 0점으로 계산한 순위 품질 (1이 최고)

실행 (interior-data 폴더에서):
    python scripts/eval_fit_labels.py
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

POOL_FILE = Path("interim/fit_pool.json")
LABEL_FILE = Path("fit_labels.json")


def variants():
    v = {
        "인기순": lambda r: r["pop"],
        "속성만": lambda r: r["attr"],
        "이미지만": lambda r: r["img"],
        "속성 + 이미지×3": lambda r: r["attr"] + 3 * r["img"],
        "속성 + 이미지×6": lambda r: r["attr"] + 6 * r["img"],
        "속성 + 이미지×10": lambda r: r["attr"] + 10 * r["img"],
    }
    for alpha in (0.1, 0.25, 0.5, 1.0, 2.0):
        v[f"인기 + 어울림×{alpha}"] = (lambda a: lambda r: r["pop"] + a * (r["attr"] + 6 * r["img"]))(alpha)
    return v


def ndcg_at_k(gains, k=5):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def main():
    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    labels = json.loads(LABEL_FILE.read_text(encoding="utf-8"))

    results = defaultdict(lambda: defaultdict(list))   # variant -> metric -> [값]
    by_task = defaultdict(lambda: defaultdict(list))
    label_counts = defaultdict(int)
    used = 0
    for p in pool:
        cands = [c for c in p["candidates"] if f"{p['anchor']}|{c['item_id']}" in labels]
        if len(cands) < 5:
            continue
        used += 1
        for c in cands:
            label_counts[labels[f"{p['anchor']}|{c['item_id']}"]] += 1
        task = f"{p['anchor_cat']} → {p['target_cat']}"
        for name, fn in variants().items():
            ranked = sorted(cands, key=fn, reverse=True)
            gains = [labels[f"{p['anchor']}|{c['item_id']}"] for c in ranked]
            m = {
                "P@3": np.mean([g == 2 for g in gains[:3]]),
                "P@5": np.mean([g == 2 for g in gains[:5]]),
                "NDCG@5": ndcg_at_k(gains),
            }
            for k, val in m.items():
                results[name][k].append(val)
                by_task[task][f"{name}|{k}"].append(val)

    total = sum(label_counts.values())
    print(f"평가한 기준 상품: {used}개 / 판정한 후보 {total}개 "
          f"(어울림 {label_counts[2]}, 애매 {label_counts[1]}, 안 어울림 {label_counts[0]})\n")

    print(f"{'방식':<22}{'P@3':>8}{'P@5':>8}{'NDCG@5':>9}")
    for name in variants():
        r = results[name]
        print(f"{name:<22}{np.mean(r['P@3']) * 100:>7.1f}%{np.mean(r['P@5']) * 100:>7.1f}%{np.mean(r['NDCG@5']):>9.3f}")

    print("\n[과제별 NDCG@5]")
    names = list(variants())
    for task, d in by_task.items():
        best = max(names, key=lambda n: np.mean(d[f"{n}|NDCG@5"]))
        row = "  ".join(f"{n} {np.mean(d[f'{n}|NDCG@5']):.2f}" for n in ("인기순", "속성 + 이미지×6", "인기 + 어울림×0.5"))
        print(f"  {task:<28} {row}   ← 가장 좋은 방식: {best}")


if __name__ == "__main__":
    main()
