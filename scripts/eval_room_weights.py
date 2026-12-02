"""
공간 가중치 평가: 사람이 판단한 공간 어울림(room_fit_labels.json)으로 공간 가중치 배수를 비교한다.

배수 0 = 공간 무시, 0.5 = 지금 백엔드 값, 1 = 기준 상품 쪽과 같은 무게, 2·4 = 공간 우선
지표: P@3, P@5 (상위 중 "어울림" 비율), NDCG@5 (어울림 2점, 애매 1점)

실행 (interior-data 폴더에서, room_fit_labels.json 을 이 폴더에 넣은 뒤):
    python scripts/eval_room_weights.py
"""
import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np

from make_room_eval_task import POOL_FILE, ROOM_BASE_WEIGHTS, total

LABEL_FILE = Path("room_fit_labels.json")
MULTIPLIERS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def ndcg_at_k(gains, k=5):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains, reverse=True)[:k]))
    return dcg / idcg if idcg else 0.0


def rescore(pool, old_kg, new_kg):
    """같은 후보·같은 라벨로, 태그에서 나오는 점수만 새 지식그래프로 다시 계산한다.
    base = 기준 상품 어울림(태그) + 이미지 유사도×10(태그와 무관) → 옛 어울림을 빼고 새 어울림을 더한다.
    공간 성분은 과제 파일에 저장된 공간 분석 결과로 새 태그에 대해 다시 계산한다."""
    import recommend_demo
    from make_room_eval_task import room_components

    def kg(path):
        recommend_demo.KG_DIR = Path(path)
        aux_name, attrs, shade_base, _, _ = recommend_demo.load_kg()
        return aux_name, attrs, shade_base

    old, new = kg(old_kg), kg(new_kg)
    missing = 0
    for p in pool:
        for c in p["candidates"]:
            if c["item_id"] not in new[1] or p["anchor"] not in new[1]:
                missing += 1
                continue
            attr_old, _ = recommend_demo.compat(p["anchor"], c["item_id"], old[1], old[2], old[0])
            attr_new, _ = recommend_demo.compat(p["anchor"], c["item_id"], new[1], new[2], new[0])
            c["base"] = c["base"] - attr_old + attr_new
            c["room"] = room_components(p["room"], new[1][c["item_id"]], new[0], new[2])
    print(f"다시 계산: 옛 지식그래프 {old_kg} → 새 지식그래프 {new_kg} (새 그래프에 없는 후보 {missing}개는 옛 점수 유지)\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescore", action="store_true",
                        help="태그 점수를 KG_DIR(새 지식그래프)로 다시 계산 (OLD_KG_DIR: 과제를 만든 지식그래프, 기본 v2)")
    parser.add_argument("--room-profiles", default=None,
                        help="공간 분석 결과를 이 파일로 바꿈 (analyze_eval_rooms.py 결과). --rescore 와 함께 사용")
    args = parser.parse_args()
    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    if args.room_profiles:
        assert args.rescore, "--room-profiles 는 공간 성분을 다시 계산해야 해서 --rescore 와 함께 써야 합니다"
        profiles = json.loads(Path(args.room_profiles).read_text(encoding="utf-8"))
        for p in pool:
            p["room"] = profiles[p["photo"]]
        print(f"공간 분석: {args.room_profiles}")
    if args.rescore:
        rescore(pool, os.getenv("OLD_KG_DIR", "out/interior_v2/raw"), os.environ["KG_DIR"])
    labels = json.loads(LABEL_FILE.read_text(encoding="utf-8"))

    res = defaultdict(lambda: defaultdict(list))
    by_target = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for p in pool:
        # 라벨링 화면은 사진 경로를 URL 형식(eval-rooms/Dining%20Room...)으로 키를 만들었다
        photo_key = "eval-rooms/" + quote(p["photo"])

        def key(c):
            return f"{photo_key}|{p['target_cat']}|{c['item_id']}"
        cands = [c for c in p["candidates"] if key(c) in labels]
        if len(cands) < 5:
            continue
        for c in cands:
            counts[labels[key(c)]] += 1
        for m in MULTIPLIERS:
            gains = [labels[key(c)] for c in sorted(cands, key=lambda c: total(c, m), reverse=True)]
            res[m]["P@3"].append(np.mean([g == 2 for g in gains[:3]]))
            res[m]["P@5"].append(np.mean([g == 2 for g in gains[:5]]))
            res[m]["NDCG@5"].append(ndcg_at_k(gains))
            by_target[p["target_cat"]][m].append(ndcg_at_k(gains))

    n = sum(counts.values())
    print(f"판단 {n}개 (어울림 {counts[2]}, 애매 {counts[1]}, 안 어울림 {counts[0]})")
    print(f"공간 가중치 기준(배수 1): {ROOM_BASE_WEIGHTS}\n")
    print(f"{'배수':<20}{'P@3':>8}{'P@5':>8}{'NDCG@5':>9}")
    for m in MULTIPLIERS:
        label = {0.0: " (공간 무시)", 0.5: " (지금 백엔드)"}.get(m, "")
        r = res[m]
        print(f"{str(m) + label:<20}{np.mean(r['P@3']) * 100:>7.1f}%{np.mean(r['P@5']) * 100:>7.1f}%"
              f"{np.mean(r['NDCG@5']):>9.3f}")

    print("\n[품목별 NDCG@5]")
    for target, d in by_target.items():
        print(f"  {target:<12}" + "  ".join(f"×{m}: {np.mean(d[m]):.2f}" for m in MULTIPLIERS))


if __name__ == "__main__":
    main()
