"""
품목(카테고리) 간 연결표를 실제 구매 데이터로 만든다.

같은 사용자가 두 카테고리의 상품을 모두 샀으면 "함께 쓰이는 품목"으로 보고,
리프트(lift)로 우연보다 얼마나 더 자주 함께 샀는지를 계산한다.

    lift(A, B) = P(A와 B를 함께 산 사용자) / (P(A를 산 사용자) × P(B를 산 사용자))

출력
    interim/category_pairs.csv   카테고리 쌍별 함께 산 사용자 수, 리프트
    (화면) 카테고리 목록, 주요 카테고리별 함께 쓰이는 품목 상위 목록

실행 (interior-data 폴더에서):
    python scripts/category_cooccurrence.py
    python scripts/category_cooccurrence.py --room   # 방 꾸미기 (interim/room/ 의 파일 사용)
    # v4a: 상위 카테고리 정리 뒤 카테고리로
    python scripts/category_cooccurrence.py --category-map interim/v4a/category_map.csv --out interim/v4a/category_pairs.csv
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ITEMS_FILE = Path("interim/items_normalized.jsonl")
INTERACTIONS_FILE = Path("interim/interactions_final.jsonl")
OUT_FILE = Path("interim/category_pairs.csv")
MIN_PAIR_USERS = 20   # 함께 산 사용자가 너무 적은 쌍은 우연일 수 있어 제외
TOP_K = 10


def main():
    global ITEMS_FILE, INTERACTIONS_FILE, OUT_FILE
    parser = argparse.ArgumentParser()
    parser.add_argument("--room", action="store_true", help="방 꾸미기: 카탈로그 상품의 전체 리뷰로 계산")
    parser.add_argument("--category-map", default=None,
                        help="상품별 카테고리 바꾸기 (csv: item_id, after). v4a 상위 카테고리 정리용")
    parser.add_argument("--out", default=None, help="출력 파일 (기본: interim/category_pairs.csv)")
    args = parser.parse_args()
    furniture_scopes = {"dining_furniture"}
    if args.room:
        ITEMS_FILE = Path("interim/room/items_normalized.jsonl")
        INTERACTIONS_FILE = Path("interim/room/interactions_all.jsonl")
        OUT_FILE = Path("interim/room/category_pairs.csv")
        furniture_scopes = {"bedroom_furniture", "office_furniture"}

    if args.out:
        OUT_FILE = Path(args.out)
    cmap = {}
    if args.category_map:
        with open(args.category_map, encoding="utf-8") as f:
            cmap = {r["item_id"]: r["after"] for r in csv.DictReader(f) if r["after"]}

    # ① 상품 → 카테고리, 카테고리 → 범위
    item_cat, cat_scope = {}, {}
    with ITEMS_FILE.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            cat = cmap.get(it["item_id"], it["category_fine"])
            item_cat[it["item_id"]] = cat
            cat_scope[cat] = it["scope"]

    # ② 사용자별로 산 카테고리 집합
    user_cats = defaultdict(set)
    with INTERACTIONS_FILE.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cat = item_cat.get(r["item_id"])
            if cat:
                user_cats[r["user_id"]].add(cat)

    n_users = len(user_cats)
    cat_users = Counter()
    pair_users = Counter()
    for cats in user_cats.values():
        cat_users.update(cats)
        for a, b in combinations(sorted(cats), 2):
            pair_users[(a, b)] += 1

    # ③ 리프트 계산
    rows = []
    for (a, b), n_ab in pair_users.items():
        if n_ab < MIN_PAIR_USERS:
            continue
        lift = (n_ab / n_users) / ((cat_users[a] / n_users) * (cat_users[b] / n_users))
        rows.append((a, b, n_ab, lift))
    rows.sort(key=lambda r: -r[3])

    with OUT_FILE.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category_a", "category_b", "users_both", "lift"])
        for a, b, n, lift in rows:
            w.writerow([a, b, n, f"{lift:.3f}"])

    # ④ 출력
    print(f"사용자 {n_users:,}명 / 카테고리 {len(cat_users)}개 / 유효한 쌍 {len(rows):,}개 → {OUT_FILE}\n")

    print("[카테고리 목록 (구매 사용자 수)]")
    for cat, n in cat_users.most_common():
        print(f"  {n:>7,}  [{cat_scope[cat]}] {cat}")

    neighbors = defaultdict(list)
    for a, b, n, lift in rows:
        neighbors[a].append((b, n, lift))
        neighbors[b].append((a, n, lift))

    print(f"\n[가구 카테고리별 함께 쓰이는 품목 상위 {TOP_K}개 (리프트 순)]")
    for cat in sorted(c for c in cat_users if cat_scope[c] in furniture_scopes):
        print(f"\n  ■ {cat}")
        for other, n, lift in sorted(neighbors[cat], key=lambda x: -x[2])[:TOP_K]:
            print(f"      lift {lift:5.2f}  함께 산 사용자 {n:>5,}  [{cat_scope[other]}] {other}")


if __name__ == "__main__":
    main()
