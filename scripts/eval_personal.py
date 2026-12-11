"""
취향 추천(SPiKE) 평가: 같은 사람의 숨겨 둔 구매(test)를 얼마나 맞히나 — 인기순·SPiKE·서비스 추천순 비교.

분할은 팀원 SPiKE 학습과 똑같이 다시 만든 것 (mySPiKE preprocess.py, seed 2020, 7:1:2, 사용자마다 무작위).
  다이닝: --user-min 5 (사용자 26,111 · 상품 24,278) / 방 꾸미기: --user-min 3 (54,457 · 19,181)
학습(train)·검증(valid)에서 산 상품은 후보에서 빼고, test 상품을 맞힌 비율(Recall@K)과 순위 점수(NDCG@K)를 잰다.

두 가지 장면:
  [전체]    모든 상품 중 상위 K (모델 논문 방식. 팀원 학습 기록의 test recall@10 과 같은지로 방식 확인)
  [같은 품목] 숨긴 구매의 품목 안에서 상위 K (서비스에서 "의자"를 둘러볼 때와 같은 상황)

비교하는 방법:
  무작위 · 인기순(학습 데이터 구매 수) · 인기순(서비스 = 아마존 평점·리뷰 수 큰 값)
  · SPiKE 사용자 벡터 (리뷰어와 연결된 회원) · SPiKE 담은 상품 평균 (새 회원: 학습 구매 상품 벡터 평균)
  · 서비스 추천순 (서비스 인기 상위 300개를 0.4 × 인기 순위 + 0.6 × 취향으로 다시 정렬, 나머지는 인기순)

실행 (interior-data 폴더에서):
    python3 scripts/eval_personal.py --prep <prep/v1 폴더> --spike out/spike/interior_dining_v3 --name dining
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

K = 10
POOL = 300
TASTE_WEIGHT = 0.6


def read_split(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts:
            out[int(parts[0])] = [int(x) for x in parts[1:]]
    return out


def load(prep, spike, products_csv):
    prep = Path(prep)
    users = {r["user_id"]: int(r["user_idx"]) for r in csv.DictReader(open(prep / "user_list.csv"))}
    items = {r["item_id"]: int(r["item_idx"]) for r in csv.DictReader(open(prep / "item_list.csv"))}
    n_users, n_items = len(users), len(items)
    train, valid, test = (read_split(prep / f"{p}.txt") for p in ("train", "valid", "test"))

    spike = Path(spike)
    dim = json.load(open(spike / "manifest.json"))["dim"]
    def vectors(kind):
        ids = [l for l in (spike / f"{kind}_ids.txt").read_text().splitlines() if l]
        mat = np.fromfile(spike / f"{kind}_emb.f32", dtype="<f4").reshape(len(ids), dim)
        return ids, mat
    uid, umat = vectors("user")
    iid, imat = vectors("item")
    U = np.zeros((n_users, dim), np.float32)
    I = np.zeros((n_items, dim), np.float32)
    hit_u = hit_i = 0
    for k, x in enumerate(uid):
        if x in users:
            U[users[x]] = umat[k]; hit_u += 1
    for k, x in enumerate(iid):
        if x in items:
            I[items[x]] = imat[k]; hit_i += 1

    # 서비스 인기순 = 카탈로그 greatest(rating_number, review_count), 품목
    pop_service = np.zeros(n_items, np.float32)
    category = np.full(n_items, -1, np.int32)
    cat_ids = {}
    for r in csv.DictReader(open(products_csv)):
        k = items.get(r["item_id"])
        if k is None:
            continue
        pop_service[k] = max(float(r["rating_number"] or 0), float(r["review_count"] or 0))
        category[k] = cat_ids.setdefault(r["category"], len(cat_ids))
    pop_train = np.zeros(n_items, np.float32)
    for its in train.values():
        pop_train[its] += 1
    return dict(n_users=n_users, n_items=n_items, train=train, valid=valid, test=test, U=U, I=I,
                pop_train=pop_train, pop_service=pop_service, category=category, cat_names={v: k for k, v in cat_ids.items()},
                coverage=(hit_u, hit_i))


def minmax(x, axis=-1):
    lo = x.min(axis=axis, keepdims=True)
    hi = x.max(axis=axis, keepdims=True)
    return np.where(hi > lo, (x - lo) / np.where(hi > lo, hi - lo, 1), 0.0)


def service_scores(taste, pop_service, cand_mask):
    """서비스 추천순: 후보 중 서비스 인기 상위 POOL 개를 (1-w)·인기 순위 + w·취향(0~1)으로, 나머지는 인기순으로 뒤에"""
    n_rows, n = taste.shape
    out = np.empty_like(taste)
    order = np.argsort(-pop_service, kind="stable")
    rank_of = np.empty(n, np.int64)
    rank_of[order] = np.arange(n)
    for r in range(n_rows):
        cand = np.flatnonzero(cand_mask[r])
        if cand.size == 0:
            out[r] = -np.inf
            continue
        cand = cand[np.argsort(rank_of[cand], kind="stable")]
        pool, rest = cand[:POOL], cand[POOL:]
        last = max(len(pool) - 1, 1)
        t = taste[r, pool]
        t = (t - t.min()) / (t.max() - t.min()) if t.max() > t.min() else np.zeros_like(t)
        s = (1 - TASTE_WEIGHT) * (1 - np.arange(len(pool)) / last) + TASTE_WEIGHT * t
        out[r] = -np.inf
        out[r, pool] = 2 + s                      # 풀은 늘 나머지보다 앞
        out[r, rest] = 1 - np.arange(len(rest)) / max(len(rest), 1)
    return out


def metrics(scores, targets):
    """scores: (users, items) — 후보가 아닌 칸은 -inf. targets: 사용자별 정답 상품 목록. Recall@K·NDCG@K 의 사용자 평균"""
    top = np.argpartition(-scores, K, axis=1)[:, :K]
    rows = np.arange(scores.shape[0])[:, None]
    top = top[rows, np.argsort(-scores[rows, top], axis=1)]
    rec, ndcg = [], []
    disc = 1 / np.log2(np.arange(2, K + 2))
    for r, t in enumerate(targets):
        if not t:
            continue
        ts = set(t)
        hits = np.array([1.0 if x in ts else 0.0 for x in top[r]])
        rec.append(hits.sum() / len(ts))
        ideal = disc[: min(len(ts), K)].sum()
        ndcg.append((hits * disc).sum() / ideal)
    return rec, ndcg


def evaluate(d, max_users=None, seed=7):
    rng = np.random.default_rng(seed)
    users = [u for u in range(d["n_users"]) if d["test"].get(u)]
    if max_users and len(users) > max_users:
        users = sorted(rng.choice(users, max_users, replace=False).tolist())
    methods = ["무작위", "인기순(학습 구매 수)", "인기순(서비스)", "SPiKE 사용자 벡터", "SPiKE 담은 상품 평균", "서비스 추천순"]
    res = {"전체": defaultdict(lambda: ([], [])), "같은 품목": defaultdict(lambda: ([], []))}
    I, U = d["I"], d["U"]
    n = d["n_items"]
    cat = d["category"]
    for start in range(0, len(users), 512):
        batch = users[start:start + 512]
        seen = np.zeros((len(batch), n), bool)
        for r, u in enumerate(batch):
            seen[r, d["train"].get(u, [])] = True
            seen[r, d["valid"].get(u, [])] = True
        cand = ~seen
        uvec = U[batch]
        mean_vec = np.stack([I[d["train"][u]].mean(0) if d["train"].get(u) else np.zeros(I.shape[1], np.float32) for u in batch])
        raw = {
            "무작위": rng.random((len(batch), n)).astype(np.float32),
            "인기순(학습 구매 수)": np.broadcast_to(d["pop_train"] + rng.random(n) * 1e-3, (len(batch), n)).copy(),
            "인기순(서비스)": np.broadcast_to(d["pop_service"] + rng.random(n) * 1e-3, (len(batch), n)).copy(),
            "SPiKE 사용자 벡터": uvec @ I.T,
            "SPiKE 담은 상품 평균": mean_vec @ I.T,
        }
        targets_all = [d["test"][u] for u in batch]
        for m, s in raw.items():
            s = np.where(cand, s, -np.inf)
            rec, nd = metrics(s, targets_all)
            res["전체"][m][0].extend(rec); res["전체"][m][1].extend(nd)
        s = service_scores(raw["SPiKE 사용자 벡터"], d["pop_service"], cand)
        rec, nd = metrics(s, targets_all)
        res["전체"]["서비스 추천순"][0].extend(rec); res["전체"]["서비스 추천순"][1].extend(nd)

        # 같은 품목: 숨긴 구매의 품목마다, 그 품목 상품만 후보
        for r, u in enumerate(batch):
            by_cat = defaultdict(list)
            for it in d["test"][u]:
                if cat[it] >= 0:
                    by_cat[cat[it]].append(it)
            for c, ts in by_cat.items():
                cmask = cand[r] & (cat == c)
                if cmask.sum() <= K:
                    continue
                for m in methods:
                    if m == "서비스 추천순":
                        s = service_scores(raw["SPiKE 사용자 벡터"][r:r + 1], d["pop_service"], cmask[None, :])
                    else:
                        s = np.where(cmask, raw[m][r], -np.inf)[None, :]
                    rec, nd = metrics(s, [ts])
                    res["같은 품목"][m][0].extend(rec); res["같은 품목"][m][1].extend(nd)
    return users, methods, res


def bootstrap(a, b, iters=1000, seed=11):
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    diffs = [(b[idx] - a[idx]).mean() for idx in (rng.integers(0, len(a), len(a)) for _ in range(iters))]
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--spike", required=True)
    ap.add_argument("--products", default="out/backend/products.csv")
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-users", type=int, default=None, help="시간을 줄이려면 사용자 표본 수")
    args = ap.parse_args()

    d = load(args.prep, args.spike, args.products)
    users, methods, res = evaluate(d, args.max_users)
    lines = [f"취향 추천 평가 · {args.name}  (평가 사용자 {len(users):,}명, 상품 {d['n_items']:,}개, "
             f"벡터 있는 사용자 {d['coverage'][0]:,} · 상품 {d['coverage'][1]:,})",
             f"분할: mySPiKE preprocess (seed 2020, 7:1:2). 학습·검증 구매는 후보에서 뺌. K={K}"]
    out = {"name": args.name, "users": len(users), "items": d["n_items"], "k": K, "scenes": {}}
    for scene in ("전체", "같은 품목"):
        base = res[scene]["인기순(서비스)"]
        lines.append(f"\n### {scene}  (측정 {len(base[0]):,}건)")
        lines.append(f"{'방법':<22}{'Recall@10':>10}{'NDCG@10':>10}   서비스 인기순 대비 NDCG (95% 구간)")
        out["scenes"][scene] = {}
        for m in methods:
            rec, nd = res[scene][m]
            lo, hi = bootstrap(base[1], nd) if m != "인기순(서비스)" else (0.0, 0.0)
            diff = float(np.mean(nd) - np.mean(base[1]))
            lines.append(f"{m:<22}{np.mean(rec):>10.4f}{np.mean(nd):>10.4f}   {diff:+.4f} ({lo:+.4f} ~ {hi:+.4f})")
            out["scenes"][scene][m] = {"recall": float(np.mean(rec)), "ndcg": float(np.mean(nd)), "diff": diff, "ci": [lo, hi], "n": len(nd)}
    report = "\n".join(lines)
    print(report)
    Path(f"interim/v4eval/report_personal_{args.name}.txt").write_text(report + "\n", encoding="utf-8")
    Path(f"interim/v4eval/report_personal_{args.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
