import json
import sys
from collections import Counter
from pathlib import Path

# ① 설정
META_DIR = Path("raw/meta_categories")
META_FILE = next(META_DIR.glob("*Home_and_Kitchen*.jsonl"))
TARGET_CATEGORIES = ("Kitchen & Dining", "Furniture")
DETAIL_KEYS = ("Style", "Material", "Color", "Product Dimensions")

# ② 셀 것들
path_counter = Counter()      # 카테고리 경로별 상품 수
detail_counter = Counter()    # 대상 상품 중 속성이 채워진 수
total = 0
no_category = 0
target_total = 0

# ③ 한 줄씩 읽기
with META_FILE.open(encoding="utf-8") as f:
    for line in f:
        total += 1
        item = json.loads(line)
        categories = item.get("categories") or []

        if not categories:
            no_category += 1
            continue

        # ④ 앞쪽 3단계 경로 세기
        path_counter[" > ".join(categories[:3])] += 1

        # ⑤ 대상 범위 상품이면 속성 채움 여부 세기
        if any(c in categories for c in TARGET_CATEGORIES):
            target_total += 1
            details = item.get("details") or {}
            for key in DETAIL_KEYS:
                if details.get(key):
                    detail_counter[key] += 1

        if total % 500_000 == 0:
            print(f"... {total:,}개 읽음", file=sys.stderr)

# ⑥ 결과 출력
print(f"\n전체 상품: {total:,}")
print(f"카테고리 없는 상품: {no_category:,}")

print("\n[카테고리 경로 상위 50개 (앞 3단계)]")
for path, count in path_counter.most_common(50):
    print(f"{count:>9,}  {path}")

print(f"\n[대상 범위 상품: {target_total:,}개 중 속성 채움 비율]")
for key in DETAIL_KEYS:
    ratio = detail_counter[key] / target_total * 100 if target_total else 0
    print(f"  {key:<20} {detail_counter[key]:>9,}  ({ratio:.1f}%)")