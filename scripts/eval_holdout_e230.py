"""
200개 뺀 모델 e230(전체 모델과 같은 epoch) 투영 평가 + 지난번 410 모델과 나란히.
투영 벡터는 같은 학습끼리만 쓴다 (세트마다 기준 상품·후보·정규화 범위 모두 그 세트 벡터). 서로 다른 세트는 과제별 NDCG 만 비교.

세트
  전체   전체 모델 투영 (interior_dining_v3_text), 사진 3회 평균
  410    holdout200 (epoch 410) 투영, 사진·태그 3회 평균
  e230   holdout200_e230 투영, 사진·태그 3회 평균
처음 보는 상품 = 전체 모델에는 있고 holdout200 모델에는 없는 284개.

실행:
    PYTHONPATH=scripts .venv/bin/python scripts/eval_holdout_e230.py --out interim/v4eval/report_dining_holdout200_e230.txt
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np

import eval_midterm as em
from compare_dining_vectors import load_tasks
from midterm_common import bootstrap_ci, load_image, load_products, load_text, load_vectors

D = "interim/photo_profiles_v1"
SETS = {
    "전체_사진": f"{D}/photo_avg3_1679",
    "410_사진": f"{D}/holdout200/photo_avg3_1679",
    "410_태그": f"{D}/holdout200/tags_avg3_1679",
    "e230_사진": f"{D}/holdout200_e230/photo_avg3_1679",
    "e230_태그": f"{D}/holdout200_e230/tags_avg3_1679",
}
W = ("서비스+SPiKE×6", "서비스+SPiKE×10")
FULL_IDS = Path("out/spike/interior_dining_v3/item_ids.txt")
HOLD_IDS = Path("out/spike/interior_dining_v3_holdout200_e230_text/item_ids.txt")


def diff(a, b, idx=None):
    a, b = np.array(a), np.array(b)
    if idx is not None:
        a, b = a[idx], b[idx]
    d = b - a
    lo, hi = bootstrap_ci(d) if len(d) > 1 else (np.nan, np.nan)
    return f"{d.mean():+.3f} ({lo:+.3f}~{hi:+.3f}) {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()}"


def block(title, res, idx=None):
    base = res["e230_사진"]["서비스"]
    n = len(base) if idx is None else len(idx)
    sb = np.mean(base if idx is None else np.array(base)[idx])
    L = [f"\n==== {title} (과제 {n}개) 서비스만 {sb:.3f}   [차이 (95% 구간) 높음/같음/낮음]"]
    rows = [("e230 사진 − 서비스", lambda m: diff(res["e230_사진"]["서비스"], res["e230_사진"][m], idx)),
            ("e230 사진 − 전체 사진 (하락)", lambda m: diff(res["전체_사진"][m], res["e230_사진"][m], idx)),
            ("e230 사진 − e230 태그", lambda m: diff(res["e230_태그"][m], res["e230_사진"][m], idx)),
            ("410 사진 − 서비스", lambda m: diff(res["410_사진"]["서비스"], res["410_사진"][m], idx)),
            ("410 사진 − 전체 사진 (하락)", lambda m: diff(res["전체_사진"][m], res["410_사진"][m], idx)),
            ("410 사진 − 410 태그", lambda m: diff(res["410_태그"][m], res["410_사진"][m], idx)),
            ("e230 사진 − 410 사진", lambda m: diff(res["410_사진"][m], res["e230_사진"][m], idx))]
    for name, f in rows:
        L.append(f"  {name:<24} " + " | ".join(f"{m.replace('서비스+SPiKE', '')} {f(m)}" for m in W))
    L.append("  점수: " + "  ".join(
        f"{k} ×6 {np.mean(np.array(v[W[0]])[idx] if idx is not None else v[W[0]]):.3f} ×10 {np.mean(np.array(v[W[1]])[idx] if idx is not None else v[W[1]]):.3f}"
        for k, v in res.items()))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    P, I, T = load_products(), load_image(), load_text()
    vecs = {k: load_vectors(p + ".f32", p + "_ids.txt", 64) for k, p in SETS.items()}
    unseen = set(FULL_IDS.read_text().split()) - set(HOLD_IDS.read_text().split())
    assert len(unseen) == 284
    L = ["200개 뺀 모델 e230 (20261208-162254_spike-e230) 투영 평가, 지난번 410 (20261206-005919_spike) 과 나란히",
         "모든 세트: 사진·태그 글 3회 평균, 투영은 같은 학습끼리만 (세트끼리는 과제별 NDCG@5 만 비교)",
         f"처음 보는 상품 = 전체 모델에 있고 holdout200 모델에 없는 {len(unseen)}개"]
    per_task_unseen = {}
    for which, title in (("old", "기존 20과제"), ("all", "합친 45과제")):
        pool, labels = load_tasks(which)
        res = {}
        for k, v in vecs.items():
            with contextlib.redirect_stdout(io.StringIO()):
                res[k] = em.eval_dining_fit(P, I, T, v, k, pool=pool, labels=labels)
            assert len(res[k]["서비스"]) == len(pool)
        L += block(title, res)
        if which == "all":
            # 과제별 처음 보는 상품 수 (라벨 있는 후보 기준) + 기준 상품이 처음 보는 상품인지
            cnt = []
            L.append("\n==== 과제별 처음 보는 상품 수 (라벨 있는 후보 중, 기준 상품 표시 *)")
            for k, t in enumerate(pool):
                cands = [c["item_id"] for c in t["candidates"] if f"{t['anchor']}|{c['item_id']}" in labels]
                n_u = sum(c in unseen for c in cands)
                cnt.append(n_u)
                tag = "기존" if k < 20 else "추가"
                d6 = res["e230_사진"][W[0]][k] - res["e230_사진"]["서비스"][k]
                L.append(f"  {tag} {k + 1:>2} {t['anchor_cat']}→{t['target_cat']:<14} 기준 {t['anchor']}"
                         f"{'*' if t['anchor'] in unseen else ' '} 후보 {len(cands):>2} 중 처음 보는 {n_u:>2}"
                         f"   e230 사진 ×6 − 서비스 {d6:+.3f}")
            cnt = np.array(cnt)
            L.append(f"  분포: 0개 {(cnt == 0).sum()}과제, 1~2개 {((cnt >= 1) & (cnt <= 2)).sum()}과제, "
                     f"3개 이상 {(cnt >= 3).sum()}과제 (기존 20과제 중 3개 이상 {(cnt[:20] >= 3).sum()})")
            idx = np.where(cnt >= 3)[0]
            if len(idx):
                L += block("처음 보는 상품이 3개 이상인 과제만 (45과제 중)", res, idx)
            idx0 = np.where(cnt < 3)[0]
            if len(idx0):
                L += block("비교: 처음 보는 상품이 2개 이하인 과제 (45과제 중)", res, idx0)
            else:
                L.append("  (2개 이하인 과제가 없어 3개 이상/이하 비교는 의미 없음 → 아래 추가 25과제로 나눠 봄)")
            share = np.array([cnt[k] / sum(f"{t['anchor']}|{c['item_id']}" in labels for c in t["candidates"])
                              for k, t in enumerate(pool)])
            L += block(f"추가 25과제만 (처음 보는 후보 비율 평균 {share[20:].mean():.0%}, 기준 상품이 처음 보는 상품인 과제 "
                       f"{sum(pool[k]['anchor'] in unseen for k in range(20, 45))}개)", res, np.arange(20, 45))
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
