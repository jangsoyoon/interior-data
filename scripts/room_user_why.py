"""
방 사진 → 사용자 벡터가 방 꾸미기에서 효과가 없던 원인 확인 (새 생성 없음, 이미 있는 벡터·라벨만).
후보 구성과 점수는 room_user_fit.evaluate / eval_midterm.eval_dining_fit 과 똑같이 다시 만든다.

1. 정보 겹침: 과제마다 후보의 서비스 점수 vs 벡터 점수 스피어만 (벡터 없는 후보 제외), 다이닝 45과제와 비교
2. 벡터 단독 신호: 벡터 단독 NDCG@5 vs 랜덤 순서 (전체 후보 / 벡터 있는 후보만)
3. 규칙이 놓친 과제: 서비스 단독 5위 안에 최고 라벨 후보가 없는 과제에서 서비스 vs 서비스+벡터×3/×6

실행:
    PYTHONPATH=scripts .venv/bin/python scripts/room_user_why.py --out interim/v4eval/report_room_user_why.txt
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import eval_midterm as em
from midterm_common import (bootstrap_ci, load_image, load_products, load_spike, load_text, load_vectors,
                            ndcg_at_k)
from room_user_fit import SPACES, load_set

TEAM = "out/spike/interior_room_v4b_layer2_text/item_text_emb.f32"
ROOM_SETS = {"(A) 팀원 상품 벡터": ("interim/room_user/A_avg3", TEAM),
             "(A) 사진 글 상품 벡터(C)": ("interim/room_user/A_avg3", "interim/room_user/C_avg3.f32"),
             "(B) 팀원 상품 벡터": ("interim/room_user/B_avg3", TEAM)}
D = "interim/photo_profiles_v1"
DINING_SETS = {"학습 벡터": "spike", "사진 글 벡터": f"{D}/photo_avg3_1679.f32:{D}/photo_avg3_1679_ids.txt"}
N_RANDOM = 2000


# ─────────────────────────── 과제별 후보 (svc, vec, vec_n, covered, label, reviews)
def room_tasks(products, user_prefix, items_spec):
    from room_worker import merge_profiles
    users = load_set(f"{user_prefix}.f32:{user_prefix}_ids.txt")
    items = load_set(items_spec)
    tasks = []
    for space in SPACES:
        pool = json.loads(Path(f"interim/{space}_eval_pool.json").read_text(encoding="utf-8"))
        labels = json.loads(Path(f"{space}_fit_labels.json").read_text(encoding="utf-8"))
        profiles = json.loads(Path(f"interim/{space}_eval_profiles_claude.json").read_text(encoding="utf-8"))
        for t in pool:
            room = merge_profiles(profiles[t["photo"]], profiles[t["mood"]] if t["mood"] else None)
            uv = users.get(f"{space}|{t['photo']}|{t['mood'] or ''}")
            cat_ids = [i for i in items.index if products.get(i, {}).get("cat") == t["target_cat"]]
            sp_all = items.sims(uv, cat_ids)
            lo, hi, mean = np.nanmin(sp_all), np.nanmax(sp_all), float(np.nanmean(sp_all))
            span = (hi - lo) or 1.0
            photo_key = f"eval-rooms/{space}/{em.quote(t['photo'])}" + (
                f"+eval-rooms/{space}/{em.quote(t['mood'])}" if t["mood"] else "")
            cands = []
            for c0 in t["candidates"]:
                k = f"{photo_key}|{t['target_cat']}|{c0['item_id']}"
                if k not in labels or c0["item_id"] not in products:
                    continue
                c = dict(products[c0["item_id"]])
                comp = em.room_components(room, c)
                tag = em.ROOM_SCALE * sum(em.ROOM[x] * comp[x] for x in em.ROOM) + \
                    em.ROOM_PIECE * em.ROOM_SCALE * em.piece_share(room, c)
                iv = items.get(c["id"])
                u = float(iv @ uv) if iv is not None else mean
                cands.append({"svc": tag + em.ROOM_IMAGE * c0["img"], "vec": u, "vec_n": (u - lo) / span,
                              "covered": iv is not None, "label": labels[k], "reviews": c["reviews"]})
            if len(cands) >= 5:
                tasks.append({"space": space, "cands": cands})
    return tasks


def dining_tasks(products, image, spike):
    tasks = []
    for which in ("old", "new"):
        p, l = {"old": ("interim/fit_pool.json", "fit_labels.json"),
                "new": ("interim/fit_pool_v2.json", "fit_labels_v2.json")}[which]
        pool = json.loads(Path(p).read_text(encoding="utf-8"))
        labels = json.loads(Path(l).read_text(encoding="utf-8"))
        for t in pool:
            a = products[t["anchor"]]
            cat_ids = [i for i, q in products.items() if q["cat"] == t["target_cat"] and q["recommendable"]]
            img_all = image.sims(image.get(a["id"]), cat_ids)
            lo_i, hi_i = np.nanmin(img_all), np.nanmax(img_all)
            av = spike.get(a["id"])
            sp_all = spike.sims(av, cat_ids) if av is not None else np.zeros(len(cat_ids))
            if np.all(np.isnan(sp_all)):
                sp_all = np.zeros(len(cat_ids))
            lo_s, hi_s, mean_s = np.nanmin(sp_all), np.nanmax(sp_all), float(np.nanmean(sp_all))
            span_s = (hi_s - lo_s) or 1.0
            cands = []
            for cid in (c["item_id"] for c in t["candidates"]):
                key = f"{a['id']}|{cid}"
                if key not in labels:
                    continue
                c = dict(products[cid])
                img_n = (float(image.get(cid) @ image.get(a["id"])) - lo_i) / (hi_i - lo_i)
                sv = spike.get(cid)
                has = sv is not None and av is not None
                s = float(sv @ av) if has else mean_s
                cands.append({"svc": em.tag_points(a, c) + 10 * img_n, "vec": s, "vec_n": (s - lo_s) / span_s,
                              "covered": has, "label": labels[key], "reviews": c["reviews"]})
            if len(cands) >= 5:
                tasks.append({"space": which, "cands": cands})
    return tasks


# ─────────────────────────── 분석
def ndcg(cands, f):
    order = sorted(cands, key=lambda c: (f(c), c["reviews"]), reverse=True)
    return ndcg_at_k([c["label"] for c in order])


def random_ndcg(cands, rng):
    g = np.array([c["label"] for c in cands], dtype=float)
    return float(np.mean([ndcg_at_k(list(g[rng.permutation(len(g))])) for _ in range(N_RANDOM)]))


def spearman_per_task(tasks):
    rs, skipped = [], 0
    for t in tasks:
        cov = [c for c in t["cands"] if c["covered"]]
        sv, vv = [c["svc"] for c in cov], [c["vec"] for c in cov]
        if len(cov) < 3 or len(set(sv)) < 2 or len(set(vv)) < 2:
            skipped += 1
            continue
        rs.append(spearmanr(sv, vv).statistic)
    return np.array(rs), skipped


def fmt_dist(rs):
    q = np.percentile(rs, [0, 25, 50, 75, 100])
    lo, hi = bootstrap_ci(rs - 0) if len(rs) > 1 else (np.nan, np.nan)
    return (f"평균 {rs.mean():+.3f} (95% 구간 {lo:+.3f}~{hi:+.3f})  "
            f"최소 {q[0]:+.2f} / 1사분위 {q[1]:+.2f} / 중앙 {q[2]:+.2f} / 3사분위 {q[3]:+.2f} / 최대 {q[4]:+.2f}  "
            f"양수 {(rs > 0).sum()}/{len(rs)}")


def best_missed(cands):
    """서비스 단독 5위 안에 최고 라벨(>0) 후보가 하나도 없으면 True"""
    top = max(c["label"] for c in cands)
    if top <= 0:
        return False
    order = sorted(cands, key=lambda c: (c["svc"], c["reviews"]), reverse=True)[:5]
    return all(c["label"] < top for c in order)


def ci_line(name, a, b):
    d = np.array(b) - np.array(a)
    lo, hi = bootstrap_ci(d)
    return (f"  {name:<16} {np.mean(b):.3f}  서비스 대비 {d.mean():+.3f} ({lo:+.3f}~{hi:+.3f})  "
            f"높음/같음/낮음 {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    products = load_products()
    image = load_image()
    rng = np.random.default_rng(2026)
    room = {n: room_tasks(products, u, i) for n, (u, i) in ROOM_SETS.items()}
    dining = {}
    for n, spec in DINING_SETS.items():
        if spec == "spike":
            v = load_spike("dining")
        else:
            path, _, ids = spec.partition(":")
            v = load_vectors(path, ids, 64)
        dining[n] = dining_tasks(products, image, v)

    L = ["방 사진 → 사용자 벡터 효과 없던 원인 확인 (새 생성 없음)",
         f"방 꾸미기: 침실·책상 {len(next(iter(room.values())))}과제 / 다이닝 비교: {len(next(iter(dining.values())))}과제",
         "서비스 점수 = 방: 방 속성×2 + 15×사진 + 가구 점수 / 다이닝: 태그 + 10×사진(0~1)",
         "벡터 점수 = 방: 사용자 투영·상품 투영 / 다이닝: 기준 상품·후보 코사인"]

    # 1
    L.append("\n==== 1. 정보 겹침: 과제별 스피어만(서비스 점수, 벡터 점수), 벡터 있는 후보만 (3개 미만·한쪽이 모두 같은 과제 제외)")
    for grp, sets in (("방 꾸미기", room), ("다이닝 (비교)", dining)):
        L.append(f"[{grp}]")
        for n, tasks in sets.items():
            rs, sk = spearman_per_task(tasks)
            L.append(f"  {n:<20} 과제 {len(rs)} (제외 {sk})  {fmt_dist(rs)}")
            if grp == "방 꾸미기":
                for sp in SPACES:
                    rs2, _ = spearman_per_task([t for t in tasks if t["space"] == sp])
                    L.append(f"    {({'bedroom': '침실', 'desk': '책상'})[sp]:<18} 과제 {len(rs2)}  평균 {rs2.mean():+.3f}  중앙 {np.median(rs2):+.2f}")

    # 2
    L.append(f"\n==== 2. 벡터 단독 신호: 벡터 단독 NDCG@5 vs 랜덤 순서 (과제마다 무작위 {N_RANDOM}번 평균)")
    for grp, sets in (("방 꾸미기", room), ("다이닝 (참고)", dining)):
        L.append(f"[{grp}]")
        for n, tasks in sets.items():
            for title, sub in (("전체 후보(없는 후보 중립)", lambda t: t["cands"]),
                               ("벡터 있는 후보만", lambda t: [c for c in t["cands"] if c["covered"]])):
                vs, rd, sv = [], [], []
                for t in tasks:
                    cs = sub(t)
                    if len(cs) < 5 or not any(c["label"] for c in cs):
                        continue
                    vs.append(ndcg(cs, lambda c: c["vec"]))
                    rd.append(random_ndcg(cs, rng))
                    sv.append(ndcg(cs, lambda c: c["svc"]))
                if not vs:
                    continue
                d = np.array(vs) - np.array(rd)
                lo, hi = bootstrap_ci(d)
                L.append(f"  {n:<20} {title:<16} 과제 {len(vs):>2}  벡터 {np.mean(vs):.3f}  랜덤 {np.mean(rd):.3f}  "
                         f"차이 {d.mean():+.3f} ({lo:+.3f}~{hi:+.3f})  [같은 후보에서 서비스 {np.mean(sv):.3f}]")

    # 3
    L.append("\n==== 3. 규칙이 놓친 과제: 서비스 단독 5위 안에 최고 라벨 후보가 없는 과제만 (전체 후보, 없는 후보 중립)")
    for grp, sets in (("방 꾸미기", room), ("다이닝 (참고)", dining)):
        L.append(f"[{grp}]")
        for n, tasks in sets.items():
            miss = [t for t in tasks if best_missed(t["cands"])]
            if len(miss) < 2:
                L.append(f"  {n}: 해당 과제 {len(miss)}개 — 비교 생략")
                continue
            base = [ndcg(t["cands"], lambda c: c["svc"]) for t in miss]
            L.append(f"  {n}  (해당 과제 {len(miss)}/{len(tasks)}, 서비스 {np.mean(base):.3f})")
            for w in (3, 6):
                L.append(ci_line(f"서비스+벡터×{w}", base,
                                 [ndcg(t["cands"], (lambda w: lambda c: c["svc"] + w * c["vec_n"])(w)) for t in miss]))
    L.append("\n주의: 방 꾸미기 과제 수가 적어(놓친 과제는 더 적음) 구간이 넓다. 랜덤 기준은 동점 처리 없이 순서를 무작위로 섞은 기대값.")
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
