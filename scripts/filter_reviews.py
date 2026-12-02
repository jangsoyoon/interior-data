import json
import sys
from collections import Counter
from pathlib import Path

# ① 설정
ITEMS_FILE = Path("interim/items_scope.jsonl")
REVIEWS_FILE = next(Path("raw/review_categories").glob("*Home_and_Kitchen*.jsonl"))
OUT_FILE = Path("interim/reviews_scope.jsonl")
MIN_USER_REVIEWS = 5

FINAL_SUBCATEGORIES = {
    "dining_furniture": {
        "Chairs",
        "Table & Chair Sets",
        "Tables",
        "Buffets & Sideboards",
        "Table Benches",
    },
    "tableware": {"Glassware & Drinkware", "Dinnerware & Serveware", "Flatware"},
    "table_linens": {"Tablecloths", "Table Runners", "Place Mats", "Cloth Napkins"},
}

# ② 최종 범위 상품 ID 집합 만들기
item_scope = {}  # item_id -> scope
with ITEMS_FILE.open(encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        if item["sub_category"] in FINAL_SUBCATEGORIES[item["scope"]]:
            item_scope[item["item_id"]] = item["scope"]
print(f"최종 범위 상품: {len(item_scope):,}", file=sys.stderr)

# ③ 리뷰 걸러내기
seen_pairs = set()
user_counter = Counter()
total = kept = empty = duplicated = 0

with REVIEWS_FILE.open(encoding="utf-8") as fin, OUT_FILE.open(
    "w", encoding="utf-8"
) as fout:
    for line in fin:
        total += 1
        if total % 5_000_000 == 0:
            print(f"... {total:,}개 읽음 (남긴 리뷰 {kept:,})", file=sys.stderr)

        review = json.loads(line)
        item_id = review.get("parent_asin")
        if item_id not in item_scope:
            continue

        text = (review.get("text") or "").strip()
        if not text:
            empty += 1
            continue

        pair = (review["user_id"], item_id)
        if pair in seen_pairs:
            duplicated += 1
            continue
        seen_pairs.add(pair)

        record = {
            "user_id": review["user_id"],
            "item_id": item_id,
            "scope": item_scope[item_id],
            "title": review.get("title"),
            "review": text,
            "rating": review.get("rating"),
            "timestamp": review.get("timestamp"),  # 원본은 밀리초
        }
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        user_counter[review["user_id"]] += 1
        kept += 1

# ④ 사용자 관문 확인
active_users = {u for u, c in user_counter.items() if c >= MIN_USER_REVIEWS}
active_items = Counter()
active_scope = Counter()
with OUT_FILE.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["user_id"] in active_users:
            active_items[r["item_id"]] += 1
            active_scope[r["scope"]] += 1

print(f"\n전체 리뷰: {total:,}")
print(f"범위 상품 리뷰 (남김): {kept:,}  → {OUT_FILE}")
print(f"  본문 비어서 제외: {empty:,}")
print(f"  같은 (사용자, 상품) 중복 제외: {duplicated:,}")
print(f"리뷰 남긴 사용자: {len(user_counter):,}")
print(f"\n[리뷰 {MIN_USER_REVIEWS}개 이상 사용자 기준]")
print(f"  사용자: {len(active_users):,}")
print(f"  상호작용: {sum(active_scope.values()):,}")
print(f"  덮는 상품: {len(active_items):,}")
for scope, n in active_scope.items():
    print(f"    {scope:<18} 상호작용 {n:,}")
