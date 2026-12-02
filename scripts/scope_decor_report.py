"""
방 꾸미기(침구·소품·조명) 범위로 넓힐 수 있는지 데이터를 확인한다.

원본 Home_and_Kitchen 메타데이터에서
  1. 대분류(categories[1]) 전체 개수
  2. 침구·홈 데코·조명·쿠션·러그 관련 대분류 안의 하위 카테고리 개수와 리뷰 수 합
를 센다. 300만 개 넘게 읽어서 몇 분 걸린다.

실행 (interior-data 폴더에서):
    python -u scripts/scope_decor_report.py | tee decor_scope_report.txt
"""
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

META = Path("raw/meta_categories/meta_Home_and_Kitchen.jsonl")
KEYWORDS = ["bedding", "decor", "lighting", "lamp", "light", "pillow", "rug", "curtain", "wall art", "candle", "vase", "bookend",
            "furniture"]


def plain(text):
    """악센트 문자를 빼고 소문자로 (Décor → decor)"""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()


def matches(name):
    return any(k in plain(name) for k in KEYWORDS)


def main():
    level1 = Counter()
    sub_items = defaultdict(Counter)
    sub_reviews = defaultdict(Counter)
    total = 0
    with META.open(encoding="utf-8") as f:
        for line in f:
            total += 1
            it = json.loads(line)
            cats = it.get("categories") or []
            if len(cats) < 2:
                continue
            top = cats[1]
            level1[top] += 1
            if matches(top):
                sub = " > ".join(cats[2:4]) if len(cats) > 2 else "(없음)"
                sub_items[top][sub] += 1
                sub_reviews[top][sub] += it.get("rating_number") or 0
            if total % 500_000 == 0:
                print(f"... {total:,}개 읽음", flush=True)

    print(f"\n전체 상품 {total:,}개\n")
    print("[대분류 (categories[1]) 상위 30]")
    for name, n in level1.most_common(30):
        mark = "  ←" if matches(name) else ""
        print(f"  {n:>9,}  {name}{mark}")

    for top in sorted(sub_items, key=lambda t: -sum(sub_items[t].values())):
        print(f"\n==== {top}: {sum(sub_items[top].values()):,}개 ====")
        print(f"  {'상품 수':>9}  {'리뷰 수 합':>12}  하위 카테고리")
        for sub, n in sub_items[top].most_common(40):
            print(f"  {n:>9,}  {sub_reviews[top][sub]:>12,}  {sub}")


if __name__ == "__main__":
    main()
