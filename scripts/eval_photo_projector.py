"""
팀원 "사진 글 전용 투영기"(ridge, 다이닝 v3 학습 공간 20261202-161604_spike) 평가.
투영 벡터는 길이가 실제 상품보다 짧으므로 모두 코사인으로 비교한다 (Vectors 가 행마다 길이 1로 맞춤).

  avg     3회분: 회차마다 정규화 → 평균 → 다시 정규화 → out/spike/interior_dining_v3_photo_projector/eval_photo_avg3.f32
  a       기준 상품·후보 모두 투영 벡터 (둘 다 새 상품)
  b       기준 상품은 학습 벡터, 후보만 투영 벡터 (기존 상품 기준으로 새 상품 고르기). 과제마다 그 과제의 기준 상품만 학습 벡터
  비교    학습 벡터, 예전 투영기(리뷰 글 학습, interior_dining_v3_text) + 사진 글 3회 평균
  코사인  eval 1,679개: 투영 벡터 vs 자기 학습 벡터, 학습 상품 전체 중 자기 상품 순위

실행:
    PYTHONPATH=scripts .venv/bin/python scripts/eval_photo_projector.py --out interim/v4eval/report_dining_photo_projector.txt
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np

import eval_midterm as em
from compare_dining_vectors import load_tasks
from midterm_common import Vectors, bootstrap_ci, load_image, load_products, load_spike, load_text, load_vectors

PDIR = Path("out/spike/interior_dining_v3_photo_projector")
OLD = "interim/photo_profiles_v1/photo_avg3_1679"
M = ("서비스+SPiKE×6", "서비스+SPiKE×10")


def unit(m):
    return m / np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-12)


class AnchorLearned:
    """기준 상품 하나만 학습 벡터, 나머지(후보·정규화 범위)는 투영 벡터"""

    def __init__(self, learned, proj, anchor):
        self.learned, self.proj, self.anchor = learned, proj, anchor

    def get(self, iid):
        return self.learned.get(iid) if iid == self.anchor else self.proj.get(iid)

    def sims(self, vec, ids):
        return self.proj.sims(vec, ids)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def ci(d):
    d = np.asarray(d)
    lo, hi = bootstrap_ci(d) if len(d) > 1 else (np.nan, np.nan)
    return f"{d.mean():+.3f} ({lo:+.3f}~{hi:+.3f}) {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    ids = (PDIR / "eval_ids.txt").read_text().split()
    runs = [np.fromfile(PDIR / f"eval_photo_run{k}.f32", dtype="<f4").reshape(len(ids), 64) for k in (1, 2, 3)]
    avg = unit(np.mean([unit(r) for r in runs], axis=0)).astype("<f4")
    avg.tofile(PDIR / "eval_photo_avg3.f32")
    (PDIR / "eval_photo_avg3_ids.txt").write_text("\n".join(ids) + "\n")

    learned = load_spike("dining")
    L = ["팀원 사진 글 전용 투영기 (ridge, 학습 공간 20261202-161604_spike) 평가 — 모두 코사인",
         f"3회 평균: 회차마다 정규화 → 평균 → 정규화 → {PDIR}/eval_photo_avg3.f32"]

    # 3. 투영 vs 실제 학습 벡터
    L.append("\n==== 투영 벡터 vs 자기 상품 학습 벡터 (eval 1,679개, 순위는 학습 상품 "
             f"{len(learned.index):,}개 중 코사인 순)")
    norm_l = np.array([np.linalg.norm(np.fromfile(Path('out/spike/interior_dining_v3/item_emb.f32'), dtype='<f4')
                                      .reshape(-1, 64)[learned.index[i]]) for i in ids])
    for name, m in [("run1", runs[0]), ("run2", runs[1]), ("run3", runs[2]), ("3회 평균", avg)]:
        u = unit(m.astype(np.float32))
        tgt = np.stack([learned.get(i) for i in ids])
        cos = (u * tgt).sum(1)
        allsim = u @ learned.mat.T
        rank = (allsim > cos[:, None]).sum(1) + 1
        extra = f"  길이 비율(투영/실제) 평균 {np.mean(np.linalg.norm(m, axis=1) / norm_l):.2f}" if name != "3회 평균" else ""
        L.append(f"  {name:<8} 코사인 평균 {cos.mean():.3f} (중앙 {np.median(cos):.3f})  자기 순위 중앙 {np.median(rank):.0f}등  "
                 f"1등 {np.mean(rank == 1):.1%}  상위 10 {np.mean(rank <= 10):.1%}  상위 100 {np.mean(rank <= 100):.1%}{extra}")

    # 2. 45과제
    P, I, T = load_products(), load_image(), load_text()
    proj = Vectors(ids, avg)
    old = load_vectors(OLD + ".f32", OLD + "_ids.txt", 64)
    pool, labels = load_tasks("all")
    res = {"학습 벡터": quiet(em.eval_dining_fit, P, I, T, learned, pool=pool, labels=labels),
           "예전 투영기 사진": quiet(em.eval_dining_fit, P, I, T, old, pool=pool, labels=labels),
           "a 새 투영기 (둘 다 투영)": quiet(em.eval_dining_fit, P, I, T, proj, pool=pool, labels=labels)}
    b = {}
    for t in pool:
        r = quiet(em.eval_dining_fit, P, I, T, AnchorLearned(learned, proj, t["anchor"]), pool=[t], labels=labels)
        for k, v in r.items():
            b.setdefault(k, []).extend(v)
    res["b 새 투영기 (기준=학습)"] = b
    for k, v in res.items():
        assert len(v["서비스"]) == len(pool), k
    base = np.array(res["학습 벡터"]["서비스"])
    groups = {"old": range(0, 20), "new": range(20, 45), "all": range(45)}
    title = {"old": "기존 20과제", "new": "추가 25과제", "all": "합친 45과제"}
    for g in ("all", "old", "new"):
        idx = list(groups[g])
        L.append(f"\n==== {title[g]} (과제 {len(idx)}) 서비스만 {base[idx].mean():.3f}   [서비스 대비 차이 (95% 구간) 높음/같음/낮음]")
        for k, v in res.items():
            L.append(f"  {k:<22} " + " | ".join(
                f"{m.split("SPiKE")[1]} {np.mean(np.array(v[m])[idx]):.3f} {ci(np.array(v[m])[idx] - base[idx])}" for m in M))
        for k in ("a 새 투영기 (둘 다 투영)", "b 새 투영기 (기준=학습)"):
            L.append(f"  {k[:1]} − 예전 투영기 사진     " + " | ".join(
                f"{m.split("SPiKE")[1]} {ci(np.array(res[k][m])[idx] - np.array(res['예전 투영기 사진'][m])[idx])}" for m in M))
        L.append(f"  b − a                   " + " | ".join(
            f"{m.split("SPiKE")[1]} {ci(np.array(res['b 새 투영기 (기준=학습)'][m])[idx] - np.array(res['a 새 투영기 (둘 다 투영)'][m])[idx])}"
            for m in M))

    # 4. 의자 → 식탁
    idx = [k for k, t in enumerate(pool) if t["anchor_cat"] == "Chairs" and t["target_cat"] == "Tables"]
    L.append(f"\n==== 의자 → 식탁 (과제 {len(idx)}) 서비스 {base[idx].mean():.3f}")
    for k, v in res.items():
        L.append(f"  {k:<22} " + "  ".join(f"{m.split("SPiKE")[1]} {np.mean(np.array(v[m])[idx]):.3f} "
                                          f"({np.mean(np.array(v[m])[idx]) - base[idx].mean():+.3f})" for m in M))
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
