"""
점수 규칙을 바꿨을 때, 사람이 판단한 어울림(fit_labels.json) 기준으로 좋아지는지 확인하는 틀.

후보 묶음(interim/fit_pool.json)의 각 (기준 상품, 후보) 쌍에 대해 지식그래프에서 점수 성분을 다시 계산하고,
규칙 조합(VARIANTS)마다 순위를 매겨 P@3, P@5, NDCG@5를 비교한다.
새 규칙을 시험하고 싶으면 component 계산에 성분을 추가하고 VARIANTS에 조합을 넣으면 된다.

이번에 비교하는 것: 색상 점수
  color_any   (지금 규칙) 같은 색을 하나라도 공유하면 1, 같은 색 계열만 공유하면 0.5
  color_ratio (새 규칙)   큰 색상 기준으로 겹치는 비율 = 겹친 색 수 / 둘 중 많은 쪽 색 수
                          투톤끼리 두 색 모두 맞으면 1, 한 색만 맞으면 0.5. 단색끼리는 지금과 같음

실행 (interior-data 폴더에서):
    python scripts/eval_fit_rules.py
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from recommend_demo import PRICE_ORDER, load_kg

POOL_FILE = Path("interim/fit_pool.json")
LABEL_FILE = Path("fit_labels.json")
BASE_W = {"style": 3.0, "finish": 2.0, "material": 1.5, "price": 1.0}
REL = {"style": "has_style", "finish": "has_finish", "material": "made_of", "brand": "by_brand"}


def components(anchor, cand, attrs, shade_base, aux_name):
    A, B = attrs[anchor], attrs[cand]
    comp = {k: float(bool(A.get(rel, set()) & B.get(rel, set()))) for k, rel in REL.items()}

    ca, cb = A.get("has_color", set()), B.get("has_color", set())
    base_a = {shade_base.get(c, c) for c in ca}
    base_b = {shade_base.get(c, c) for c in cb}
    comp["color_any"] = 1.0 if ca & cb else (0.5 if base_a & base_b else 0.0)
    comp["color_ratio"] = len(base_a & base_b) / max(len(base_a), len(base_b)) if base_a and base_b else 0.0

    pa = [PRICE_ORDER.get(aux_name[x]) for x in A.get("in_price_range", set())]
    pb = [PRICE_ORDER.get(aux_name[x]) for x in B.get("in_price_range", set())]
    gap = abs(pa[0] - pb[0]) if pa and pb else None
    comp["price"] = 1.0 if gap == 0 else (0.5 if gap == 1 else 0.0)
    return comp


def score(comp, img, color_key, color_w, img_w, brand_w=1.0):
    return (sum(w * comp[k] for k, w in BASE_W.items()) + color_w * comp[color_key]
            + brand_w * comp["brand"] + img_w * img)


# (색상 규칙, 색상 가중치, 이미지 가중치, 브랜드 가중치)
VARIANTS = {
    "이전 규칙 (색상 any, 브랜드 1)": ("color_any", 2.0, 10.0, 1.0),
    "지금 규칙 (색상 비율×3, 브랜드 1)": ("color_ratio", 3.0, 10.0, 1.0),
    "브랜드 0.5": ("color_ratio", 3.0, 10.0, 0.5),
    "브랜드 0": ("color_ratio", 3.0, 10.0, 0.0),
    "브랜드 2 (참고)": ("color_ratio", 3.0, 10.0, 2.0),
}


def ndcg_at_k(gains, k=5):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains, reverse=True)[:k]))
    return dcg / idcg if idcg else 0.0


def main():
    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    labels = json.loads(LABEL_FILE.read_text(encoding="utf-8"))
    aux_name, attrs, shade_base, _, _ = load_kg()

    res = defaultdict(lambda: defaultdict(list))
    by_task = defaultdict(lambda: defaultdict(list))
    changed = 0
    for p in pool:
        a = p["anchor"]
        cands = [c for c in p["candidates"] if f"{a}|{c['item_id']}" in labels]
        if len(cands) < 5:
            continue
        task = f"{p['anchor_cat']} → {p['target_cat']}"
        comps = {c["item_id"]: components(a, c["item_id"], attrs, shade_base, aux_name) for c in cands}
        changed += sum(comps[c["item_id"]]["color_any"] != comps[c["item_id"]]["color_ratio"] for c in cands)
        for name, (ck, cw, iw, bw) in VARIANTS.items():
            ranked = sorted(cands, key=lambda c: score(comps[c["item_id"]], c["img"], ck, cw, iw, bw), reverse=True)
            gains = [labels[f"{a}|{c['item_id']}"] for c in ranked]
            m = {"P@3": np.mean([g == 2 for g in gains[:3]]),
                 "P@5": np.mean([g == 2 for g in gains[:5]]),
                 "NDCG@5": ndcg_at_k(gains)}
            for k, v in m.items():
                res[name][k].append(v)
            by_task[task][name].append(m["NDCG@5"])

    print(f"색상 점수가 두 규칙에서 달라지는 후보: {changed}개\n")
    print(f"{'규칙':<30}{'P@3':>8}{'P@5':>8}{'NDCG@5':>9}")
    for name in VARIANTS:
        r = res[name]
        print(f"{name:<30}{np.mean(r['P@3']) * 100:>7.1f}%{np.mean(r['P@5']) * 100:>7.1f}%{np.mean(r['NDCG@5']):>9.3f}")

    print("\n[과제별 NDCG@5]")
    names = list(VARIANTS)
    for task, d in by_task.items():
        print(f"  {task:<28}" + "  ".join(f"{n.split(' (')[0]}: {np.mean(d[n]):.2f}" for n in names[1:4]))

    # 같은 브랜드 후보가 얼마나 있고, 사람은 어떻게 판단했는지
    same, diff = [], []
    for p in pool:
        a = p["anchor"]
        for c in p["candidates"]:
            key = f"{a}|{c['item_id']}"
            if key not in labels:
                continue
            is_same = bool(attrs[a].get("by_brand", set()) & attrs[c["item_id"]].get("by_brand", set()))
            (same if is_same else diff).append(labels[key] == 2)
    if same:
        print(f"\n같은 브랜드 후보 {len(same)}개 중 '어울림' {np.mean(same) * 100:.0f}% / "
              f"다른 브랜드 {len(diff)}개 중 {np.mean(diff) * 100:.0f}%")


if __name__ == "__main__":
    main()
