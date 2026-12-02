import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ① 설정
META_FILE = next(Path("raw/meta_categories").glob("*Home_and_Kitchen*.jsonl"))
OUT_FILE = Path("interim/items_scope.jsonl")

SCOPES = {
    "dining_furniture": ("Home & Kitchen", "Furniture", "Dining Room Furniture"),
    "tableware": ("Home & Kitchen", "Kitchen & Dining", "Dining & Entertaining"),
    "table_linens": ("Home & Kitchen", "Kitchen & Dining", "Kitchen & Table Linens"),
}
DETAIL_KEYS = ("Style", "Material", "Color", "Product Dimensions")


# ② 상품이 어느 범위에 속하는지 판단
def find_scope(categories):
    head = tuple(categories[:3])
    for scope_name, prefix in SCOPES.items():
        if head == prefix:
            return scope_name
    return None


# ③ 대표 이미지 URL 고르기 (MAIN 우선, 고해상도 우선)
def pick_main_image(images):
    if not images:
        return None
    main = next((img for img in images if img.get("variant") == "MAIN"), images[0])
    return main.get("hi_res") or main.get("large")


# ④ 필요한 필드만 남긴 상품 레코드 만들기
def to_record(item, scope_name):
    details = item.get("details") or {}
    categories = item["categories"]
    return {
        "item_id": item["parent_asin"],
        "title": item.get("title"),
        "scope": scope_name,
        "sub_category": categories[3] if len(categories) > 3 else None,
        "categories": categories,
        "brand": details.get("Brand") or item.get("store"),
        "style": details.get("Style"),
        "material": details.get("Material"),
        "color": details.get("Color"),
        "dimensions": details.get("Product Dimensions"),
        "price": item.get("price"),
        "average_rating": item.get("average_rating"),
        "rating_number": item.get("rating_number"),
        "features": item.get("features") or [],
        "description": item.get("description") or [],
        "image_url": pick_main_image(item.get("images")),
    }


# ⑤ 셀 것들
scope_counter = Counter()
sub_counter = defaultdict(Counter)  # 범위별 하위 카테고리 수
fill_counter = defaultdict(Counter)  # 범위별 속성 채움 수
no_image = Counter()
total = 0

# ⑥ 읽으면서 고르고 저장
with META_FILE.open(encoding="utf-8") as fin, OUT_FILE.open(
    "w", encoding="utf-8"
) as fout:
    for line in fin:
        total += 1
        item = json.loads(line)
        categories = item.get("categories") or []
        scope_name = find_scope(categories)
        if scope_name is None:
            continue

        record = to_record(item, scope_name)
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")

        scope_counter[scope_name] += 1
        sub_counter[scope_name][record["sub_category"]] += 1
        details = item.get("details") or {}
        for key in DETAIL_KEYS:
            if details.get(key):
                fill_counter[scope_name][key] += 1
        if record["image_url"] is None:
            no_image[scope_name] += 1

        if total % 500_000 == 0:
            print(f"... {total:,}개 읽음", file=sys.stderr)

# ⑦ 결과 출력
print(f"전체 상품: {total:,}")
print(f"범위 상품: {sum(scope_counter.values()):,}  → {OUT_FILE}")

for scope_name in SCOPES:
    n = scope_counter[scope_name]
    print(f"\n==== {scope_name}: {n:,}개 (이미지 없음 {no_image[scope_name]:,}) ====")

    print("  [속성 채움 비율]")
    for key in DETAIL_KEYS:
        ratio = fill_counter[scope_name][key] / n * 100 if n else 0
        print(f"    {key:<20} {ratio:5.1f}%")

    print("  [하위 카테고리 상위 15개]")
    for sub, count in sub_counter[scope_name].most_common(15):
        print(f"    {count:>8,}  {sub}")
