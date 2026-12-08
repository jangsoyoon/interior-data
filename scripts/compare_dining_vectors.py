"""
다이닝 상품 → 상품 어울림을 여러 상품 벡터로 같은 조건에서 돌려 나란히 비교한다.
조건은 eval_midterm.eval_dining_fit 과 같다 (서비스 + 벡터×3/6/10, 대상 품목 추천 후보 안 0~1, 없으면 중립).
각 벡터 세트는 자기 세트 안에서만 비교한다 (서로 다른 세트의 벡터를 섞어 내적하지 않는다).

과제 묶음 (--sets-of-tasks)
  old  기존 20과제 (interim/fit_pool.json, fit_labels.json)
  new  추가 25과제 (interim/fit_pool_v2.json, fit_labels_v2.json)
  all  합친 45과제
출력: 묶음마다 서비스만 대비 차이와 95% 구간 (과제 단위 부트스트랩), 세트끼리의 짝 비교, 품목 짝별 ×6

실행:
    PYTHONPATH=scripts .venv/bin/python scripts/compare_dining_vectors.py \
        학습=spike 투영=out/spike/interior_dining_v3_text/item_text_emb.f32 \
        사진=interim/photo_profiles_v1/photo.f32:interim/photo_profiles_v1/photo_ids.txt \
        [--tasks old,new,all] [--pairs 사진-태그,...] [--out report.txt]
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

import eval_midterm as em
from midterm_common import bootstrap_ci, load_image, load_products, load_spike, load_text, load_vectors

METHODS = ["SPiKE", "서비스+SPiKE×3", "서비스+SPiKE×6", "서비스+SPiKE×10"]
TASK_FILES = {"old": ("interim/fit_pool.json", "fit_labels.json"), "new": ("interim/fit_pool_v2.json", "fit_labels_v2.json")}
TASK_TITLE = {"old": "기존 20과제", "new": "추가 25과제", "all": "합친 45과제"}


def load_set(spec):
    if spec == "spike":
        return load_spike("dining")
    path, _, ids = spec.partition(":")
    return load_vectors(path, ids or None, 64 if ids else None)


def load_tasks(which):
    keys = ["old", "new"] if which == "all" else [which]
    pool, labels = [], {}
    for k in keys:
        p, l = TASK_FILES[k]
        pool += json.loads(Path(p).read_text(encoding="utf-8"))
        labels.update(json.loads(Path(l).read_text(encoding="utf-8")))
    return pool, labels


def section(title, res, pairs, pool):
    L = []
    base = np.array(next(iter(res.values()))["서비스"])
    L.append(f"\n==== {title} (과제 {len(base)}개) 서비스만 {base.mean():.3f}")
    L.append("[서비스만 대비 차이 (95% 구간)]")
    L.append(f"{'벡터':<10}" + "".join(f"{m:>30}" for m in METHODS))
    for name, per in res.items():
        cells = []
        for m in METHODS:
            d = np.array(per[m]) - base
            lo, hi = bootstrap_ci(d)
            cells.append(f"{np.mean(per[m]):.3f} {d.mean():+.3f} ({lo:+.3f}~{hi:+.3f})")
        L.append(f"{name:<10}" + "".join(f"{c:>30}" for c in cells))
    if pairs:
        L.append("[짝 비교 (B − A, 95% 구간), 과제별 B 높음/같음/낮음]")
        for pr in pairs.split(","):
            x, y = pr.split("-")
            row = []
            for m in METHODS:
                d = np.array(res[y][m]) - np.array(res[x][m])
                lo, hi = bootstrap_ci(d)
                row.append(f"{m} {d.mean():+.3f} ({lo:+.3f}~{hi:+.3f}) {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()}")
            L.append(f"  {y} − {x}: " + " | ".join(row))
    groups = {}
    for k, t in enumerate(pool):
        groups.setdefault(f"{t['anchor_cat']}→{t['target_cat']}", []).append(k)
    L.append("[품목 짝별 서비스+SPiKE×6]")
    for g, idx in groups.items():
        L.append(f"  {g:<28} 과제 {len(idx):>2}  서비스 {base[idx].mean():.2f}  " +
                 "  ".join(f"{n} {np.mean([per['서비스+SPiKE×6'][i] for i in idx]):.2f}" for n, per in res.items()))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="이름=경로[:ids]  (경로 spike = 학습 벡터)")
    ap.add_argument("--tasks", default="old", help="쉼표로: old, new, all")
    ap.add_argument("--pairs", default="", help="짝 비교: 이름A-이름B,...  (B − A)")
    ap.add_argument("--out")
    a = ap.parse_args()
    P, I, T = load_products(), load_image(), load_text()
    vecs = {s.split("=", 1)[0]: load_set(s.split("=", 1)[1]) for s in a.sets}
    L = []
    for which in a.tasks.split(","):
        pool, labels = load_tasks(which)
        res = {}
        for name, v in vecs.items():
            with contextlib.redirect_stdout(io.StringIO()):
                res[name] = em.eval_dining_fit(P, I, T, v, name, pool=pool, labels=labels)
        n = len(next(iter(res.values()))["서비스"])
        if n != len(pool):
            raise SystemExit(f"{which}: 후보가 5개 미만이라 빠진 과제가 있음 ({n}/{len(pool)}) — 품목 짝별 표가 어긋남")
        L += section(TASK_TITLE[which], res, a.pairs, pool)
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
