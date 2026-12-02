"""
방 꾸미기 공간 평가: 사람 판단(bedroom_fit_labels.json)으로 기준 상품 없는 흐름의 가중치를 정한다.

순위는 "사진 가중치 ÷ 배수" 비율 하나로만 정해지므로(make_bedroom_eval_task.py 참고),
배수를 2.0 으로 두고 사진 가중치를 바꿔 본다. 다른 배수로 옮길 때는 비율을 유지하면 된다
(예: 배수 2.0·사진 5 = 배수 1.0·사진 2.5).

지표: P@3, P@5 (상위 중 "어울림" 비율), NDCG@5 (어울림 2점, 애매 1점)
      지금 값(사진 10)과의 차이는 과제 단위 부트스트랩 95% 구간으로 본다

실행 (interior-data 폴더에서, bedroom_fit_labels.json 을 이 폴더에 넣은 뒤):
    .venv/bin/python scripts/eval_bedroom_weights.py
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from make_bedroom_eval_task import POOL_FILE, ROOM_WEIGHTS, SCALE, label_photo_key, ranked

LABEL_FILE = Path("bedroom_fit_labels.json")
IMAGE_WEIGHTS = [0.0, 1.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 40.0, None]
NOW = 10.0


def ndcg_at_k(gains, k=5):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains, reverse=True)[:k]))
    return dcg / idcg if idcg else 0.0


def name(w):
    if w is None:
        return "사진만"
    extra = {0.0: " (속성만)", NOW: " (지금)"}.get(w, "")
    return f"사진 {w:g}{extra}"


def bootstrap_ci(diffs, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    means = rng.choice(np.asarray(diffs), size=(n, len(diffs)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    labels = json.loads(LABEL_FILE.read_text(encoding="utf-8"))

    ndcg = defaultdict(list)          # w → 과제별 NDCG
    prec = defaultdict(lambda: defaultdict(list))
    by_group = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for p in pool:
        photo_key = label_photo_key(p)
        cands = [dict(c, label=labels[f"{photo_key}|{p['target_cat']}|{c['item_id']}"])
                 for c in p["candidates"] if f"{photo_key}|{p['target_cat']}|{c['item_id']}" in labels]
        if len(cands) < 5:
            continue
        for c in cands:
            counts[c["label"]] += 1
        for w in IMAGE_WEIGHTS:
            gains = [c["label"] for c in ranked(cands, w)]
            ndcg[w].append(ndcg_at_k(gains))
            prec[w]["P@3"].append(np.mean([g == 2 for g in gains[:3]]))
            prec[w]["P@5"].append(np.mean([g == 2 for g in gains[:5]]))
            by_group[p["target_cat"]][w].append(ndcg_at_k(gains))
            by_group["분위기 사진 있음" if p["mood"] else "공간 사진만"][w].append(ndcg_at_k(gains))

    n_tasks = len(ndcg[NOW])
    print(f"과제 {n_tasks}개, 판단 {sum(counts.values())}개 "
          f"(어울림 {counts[2]}, 애매 {counts[1]}, 안 어울림 {counts[0]})")
    print(f"배수 {SCALE} 고정, 공간 속성 가중치(배수 1 기준) {ROOM_WEIGHTS}\n")
    print(f"{'':<18}{'P@3':>8}{'P@5':>8}{'NDCG@5':>9}   지금 대비 차이 (95% 구간)")
    for w in IMAGE_WEIGHTS:
        diffs = np.array(ndcg[w]) - np.array(ndcg[NOW])
        lo, hi = bootstrap_ci(diffs) if w != NOW else (0, 0)
        ci = "" if w == NOW else f"   {diffs.mean():+.3f} ({lo:+.3f} ~ {hi:+.3f})"
        print(f"{name(w):<18}{np.mean(prec[w]['P@3']) * 100:>7.1f}%{np.mean(prec[w]['P@5']) * 100:>7.1f}%"
              f"{np.mean(ndcg[w]):>9.3f}{ci}")

    print("\n[묶음별 NDCG@5]")
    for group, d in by_group.items():
        best = max(IMAGE_WEIGHTS, key=lambda w: np.mean(d[w]))
        print(f"  {group:<14}(과제 {len(d[NOW])}개) " +
              "  ".join(f"{name(w).split(' (')[0]}: {np.mean(d[w]):.2f}" for w in IMAGE_WEIGHTS) +
              f"   → 최고 {name(best)}")


if __name__ == "__main__":
    main()
