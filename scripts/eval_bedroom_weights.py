"""
방 꾸미기 공간 평가: 사람 판단(bedroom_fit_labels.json)으로 기준 상품 없는 흐름의 가중치를 정한다.

순위는 "사진 가중치 ÷ 배수" 비율로 정해지므로(make_bedroom_eval_task.py 참고),
배수를 2.0 으로 두고 사진 가중치·가구 점수 가중치를 바꿔 본다.

지표: P@3, P@5 (상위 중 "어울림" 비율), NDCG@5 (어울림 2점, 애매 1점)
      기준값과의 차이는 과제 단위 부트스트랩 95% 구간으로 본다

실행 (interior-data 폴더에서, bedroom_fit_labels.json 을 이 폴더에 넣은 뒤):
    # 1차: 과제를 만들 때의 공간 분석 그대로, 사진 가중치 비교
    .venv/bin/python scripts/eval_bedroom_weights.py
    # 2차: 워커가 바뀌면(사진 속 가구별 속성 등) 같은 사진을 새 분석기로 다시 분석하고, 같은 후보·라벨로 다시 계산
    .venv/bin/python scripts/eval_bedroom_weights.py --reanalyze
    .venv/bin/python scripts/eval_bedroom_weights.py --rescore --room-profiles interim/bedroom_eval_profiles_claude.json
    # 책상 공간: 앞에 EVAL_SPACE=desk 를 붙인다 (desk_fit_labels.json, interim/desk_eval_*.json)
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from make_bedroom_eval_task import (
    MODEL, PHOTO_DIR, POOL_FILE, ROOM_WEIGHTS, SCALE, SPACE, label_photo_key, load_products, piece_share, ranked,
    room_components,
)

LABEL_FILE = Path(f"{SPACE}_fit_labels.json")
PROFILE_FILE = Path(f"interim/{SPACE}_eval_profiles_claude.json")
IMAGE_WEIGHTS = [0.0, 1.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 40.0, None]
PIECE_WEIGHTS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
NOW_IMAGE = 15.0   # 백엔드 roomImage (1차 평가로 10 → 15)
NOW_PIECE = 2.0    # 백엔드 roomPiece (침실 평가로 확정)
FURNITURE_TARGETS = {"Beds", "Desks", "Desk Chairs", "Bookcases"}  # scope 가 *_furniture 인 대상


def ndcg_at_k(gains, k=5):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains, reverse=True)[:k]))
    return dcg / idcg if idcg else 0.0


def bootstrap_ci(diffs, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    means = rng.choice(np.asarray(diffs), size=(n, len(diffs)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def reanalyze():
    """과제에 쓰인 사진(공간·분위기)을 지금 워커의 분석기로 다시 분석해 사진별로 저장한다"""
    from room_worker import ClaudeRoomAnalyzer

    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    photos = sorted({t["photo"] for t in pool} | {t["mood"] for t in pool if t["mood"]})
    analyzer = ClaudeRoomAnalyzer(MODEL, with_clip=False)
    profiles = {}
    for name in photos:
        profiles[name] = analyzer.analyze(PHOTO_DIR / name)
        pieces = ", ".join(f"{f['category']}({'/'.join(f['materials'] + f['finishes'])})"
                           for f in profiles[name]["furniture"])
        print(f"{name}: 가구 {pieces or '없음'}")
    PROFILE_FILE.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {PROFILE_FILE}")


def rescore(pool, profile_file):
    """같은 후보·같은 라벨로, 공간 성분과 가구 점수만 새 분석으로 다시 계산한다 (사진 유사도는 그대로)"""
    from room_worker import merge_profiles

    profiles = json.loads(Path(profile_file).read_text(encoding="utf-8"))
    products = load_products(include_all=True)
    for t in pool:
        profile = merge_profiles(profiles[t["photo"]], profiles[t["mood"]] if t["mood"] else None)
        t["room"] = profile
        for c in t["candidates"]:
            p = products[c["item_id"]]
            c["room"] = room_components(profile, p)
            c["piece"] = piece_share(profile, p)
    print(f"공간 분석: {profile_file} (공간 성분·가구 점수 다시 계산)\n")


def evaluate(pool, labels, variants, base_key, groups_of):
    """variants: {이름: ranked 에 넘길 kwargs}. 과제별 NDCG 와 기준 대비 차이를 출력"""
    ndcg = defaultdict(list)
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
        for name, kw in variants.items():
            gains = [c["label"] for c in ranked(cands, **kw)]
            ndcg[name].append(ndcg_at_k(gains))
            prec[name]["P@3"].append(np.mean([g == 2 for g in gains[:3]]))
            prec[name]["P@5"].append(np.mean([g == 2 for g in gains[:5]]))
            for g in groups_of(p):
                by_group[g][name].append(ndcg_at_k(gains))

    print(f"과제 {len(ndcg[base_key])}개, 판단 {sum(counts.values())}개 "
          f"(어울림 {counts[2]}, 애매 {counts[1]}, 안 어울림 {counts[0]})")
    print(f"{'':<22}{'P@3':>8}{'P@5':>8}{'NDCG@5':>9}   기준 대비 차이 (95% 구간)")
    for name in variants:
        diffs = np.array(ndcg[name]) - np.array(ndcg[base_key])
        ci = ""
        if name != base_key:
            lo, hi = bootstrap_ci(diffs)
            ci = f"   {diffs.mean():+.3f} ({lo:+.3f} ~ {hi:+.3f})"
        print(f"{name:<22}{np.mean(prec[name]['P@3']) * 100:>7.1f}%{np.mean(prec[name]['P@5']) * 100:>7.1f}%"
              f"{np.mean(ndcg[name]):>9.3f}{ci}")
    print("  [묶음별 NDCG@5]")
    for group, d in by_group.items():
        best = max(variants, key=lambda n: np.mean(d[n]))
        print(f"    {group:<12}(과제 {len(d[base_key])}개) " +
              "  ".join(f"{n.split(' (')[0]}: {np.mean(d[n]):.2f}" for n in variants) + f"   → 최고 {best}")
    return ndcg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reanalyze", action="store_true", help="사진을 지금 워커 분석기로 다시 분석해 저장만 한다")
    parser.add_argument("--rescore", action="store_true", help="--room-profiles 의 분석으로 공간 성분·가구 점수를 다시 계산")
    parser.add_argument("--room-profiles", default=str(PROFILE_FILE))
    parser.add_argument("--only-recommendable", action="store_true",
                        help="지금 추천 후보(products.csv recommendable=true)인 후보만 남긴다 (카탈로그 정제 뒤 확인용)")
    args = parser.parse_args()
    if args.reanalyze:
        return reanalyze()

    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    labels = json.loads(LABEL_FILE.read_text(encoding="utf-8"))
    if args.rescore:
        rescore(pool, args.room_profiles)
    if args.only_recommendable:
        products = load_products()
        for t in pool:
            t["candidates"] = [c for c in t["candidates"] if c["item_id"] in products]
        print("지금 추천 후보인 상품만 남김\n")
    print(f"배수 {SCALE} 고정, 공간 속성 가중치(배수 1 기준) {ROOM_WEIGHTS}\n")

    def by_cat_and_mood(p):
        return [p["target_cat"], "분위기 있음" if p["mood"] else "공간 사진만"]

    piece_now = NOW_PIECE if args.rescore else 0.0
    print(f"[사진 가중치] 가구 점수 {piece_now:g}")
    image_variants = {}
    for w in IMAGE_WEIGHTS:
        label = "사진만" if w is None else f"사진 {w:g}" + {0.0: " (속성만)", NOW_IMAGE: " (지금)"}.get(w, "")
        image_variants[label] = {"image_weight": w, "piece_weight": piece_now}
    evaluate(pool, labels, image_variants, f"사진 {NOW_IMAGE:g} (지금)", by_cat_and_mood)

    if not args.rescore:
        return
    # 가구 점수는 가구 품목(침대, 책상·책상 의자·책장)에만 붙으므로 그 과제만 따로 본다
    beds = [t for t in pool if t["target_cat"] in FURNITURE_TARGETS]
    with_piece = sum(1 for t in beds for c in t["candidates"] if c.get("piece"))
    print(f"\n[가구 점수 가중치] 가구 과제만, 사진 {NOW_IMAGE:g}. 가구 후보 중 가구 점수를 받는 후보 "
          f"{with_piece}/{sum(len(t['candidates']) for t in beds)}개")
    piece_variants = {f"가구 {w:g}" + {0.0: " (없음)", NOW_PIECE: " (지금)"}.get(w, ""):
                      {"image_weight": NOW_IMAGE, "piece_weight": w} for w in PIECE_WEIGHTS}
    evaluate(beds, labels, piece_variants, "가구 0 (없음)",
             lambda p: [p["target_cat"], "분위기 있음" if p["mood"] else "공간 사진만"])


if __name__ == "__main__":
    main()
