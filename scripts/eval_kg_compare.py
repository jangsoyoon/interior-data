"""
두 지식그래프(예: v2 Qwen 태그 vs v3 Claude 태그)를 같은 사람 라벨로 짝지어 비교한다.

  1. 짝지은 비교: 과제(기준 상품)마다 NDCG@5 를 두 그래프로 계산해, 나아진·나빠진 과제 수와
     차이의 부트스트랩 95% 구간을 본다 (과제 20개라 평균 차이만으로는 우연과 구분이 안 됨)
  2. 원인 분리: 새 그래프에서 속성 하나만 옛 그래프 값으로 되돌려, 어느 속성이 차이를 만드는지 본다

점수 규칙은 eval_fit_rules.py 의 "지금 규칙"(백엔드와 같음) 그대로다.

실행 (interior-data 폴더에서):
    OLD_KG_DIR=out/interior_v2/raw KG_DIR=out/interior_v3_dining/raw .venv/bin/python scripts/eval_kg_compare.py
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

import recommend_demo
from eval_fit_rules import LABEL_FILE, POOL_FILE, VARIANTS, components, ndcg_at_k, score

RULE = VARIANTS["지금 규칙 (색상 비율×3, 브랜드 1)"]
SWAPPABLE = {"스타일": "has_style", "색상": "has_color", "마감": "has_finish", "소재": "made_of"}


def load(path):
    recommend_demo.KG_DIR = Path(path)
    aux_name, attrs, shade_base, _, _ = recommend_demo.load_kg()
    return aux_name, attrs, shade_base


def per_task_ndcg(pool, labels, aux_name, attrs, shade_base):
    out = {}
    for p in pool:
        a = p["anchor"]
        cands = [c for c in p["candidates"] if f"{a}|{c['item_id']}" in labels]
        if len(cands) < 5:
            continue
        comps = {c["item_id"]: components(a, c["item_id"], attrs, shade_base, aux_name) for c in cands}
        ranked = sorted(cands, key=lambda c: score(comps[c["item_id"]], c["img"], *RULE), reverse=True)
        out[(a, p["target_cat"])] = (ndcg_at_k([labels[f"{a}|{c['item_id']}"] for c in ranked]),
                                     f"{p['anchor_cat']} → {p['target_cat']}")
    return out


def bootstrap_ci(diffs, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs)
    means = rng.choice(diffs, size=(n, len(diffs)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    old_path, new_path = os.getenv("OLD_KG_DIR", "out/interior_v2/raw"), os.environ["KG_DIR"]
    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    labels = json.loads(LABEL_FILE.read_text(encoding="utf-8"))
    old, new = load(old_path), load(new_path)
    aux_name = {**old[0], **new[0]}
    shade_base = {**old[2], **new[2]}

    base_old = per_task_ndcg(pool, labels, aux_name, old[1], shade_base)
    base_new = per_task_ndcg(pool, labels, aux_name, new[1], shade_base)
    keys = sorted(base_old)
    diffs = [base_new[k][0] - base_old[k][0] for k in keys]
    lo, hi = bootstrap_ci(diffs)
    print(f"옛 {old_path}  →  새 {new_path}")
    print(f"과제 {len(keys)}개: 평균 NDCG@5 {np.mean([base_old[k][0] for k in keys]):.3f} → "
          f"{np.mean([base_new[k][0] for k in keys]):.3f} (차이 {np.mean(diffs):+.3f}, 95% 구간 {lo:+.3f} ~ {hi:+.3f})")
    print(f"  나아짐 {sum(d > 0.001 for d in diffs)} / 같음 {sum(abs(d) <= 0.001 for d in diffs)} / "
          f"나빠짐 {sum(d < -0.001 for d in diffs)}")

    by_task = defaultdict(list)
    for k, d in zip(keys, diffs):
        by_task[base_old[k][1]].append(d)
    for task, ds in by_task.items():
        print(f"    {task:<28} 과제 {len(ds)}개, 평균 차이 {np.mean(ds):+.3f}")

    print("\n[원인 분리] 새 그래프에서 이 속성만 옛 값으로 되돌렸을 때 평균 NDCG@5")
    for label, rel in SWAPPABLE.items():
        mixed = {}
        for iid, rels in new[1].items():
            m = dict(rels)
            m[rel] = old[1].get(iid, {}).get(rel, set())
            mixed[iid] = m
        r = per_task_ndcg(pool, labels, aux_name, mixed, shade_base)
        print(f"  {label:<4} 되돌림: {np.mean([r[k][0] for k in keys]):.3f}")


if __name__ == "__main__":
    main()
