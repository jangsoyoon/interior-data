"""
방 꾸미기 범위 데이터 만들기 (다이닝의 filter_items → filter_reviews → save_final 을 한 파일로)

단계
  items   : 원본 메타데이터에서 방 꾸미기 품목 상품을 골라, 품목마다 무작위로 후보를 뽑는다
  reviews : 후보 상품의 리뷰만 원본 리뷰 파일에서 골라낸다
  final   : k-core(사용자·상품 최소 리뷰 수)로 거른 뒤, 품목당 상한까지 무작위로 줄인다

결과는 interim/room/ 에 저장한다 (다이닝 파일을 덮어쓰지 않음).
품목 이름은 category_fine, 묶음 이름은 scope 칸에 넣는다 (다이닝과 같은 칸 → 뒤 단계 그대로 사용).

실행 (interior-data 폴더에서, items+reviews 는 30분 이상 걸림):
    caffeinate -i .venv/bin/python -u scripts/room_scope.py --stage all | tee room_scope_report.txt
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

META_FILE = Path("raw/meta_categories/meta_Home_and_Kitchen.jsonl")
REVIEWS_FILE = Path("raw/review_categories/Home_and_Kitchen.jsonl")
OUT_DIR = Path("interim/room")
CANDIDATES = OUT_DIR / "items_scope.jsonl"
REVIEWS_OUT = OUT_DIR / "reviews_scope.jsonl"
FINAL_ITEMS = OUT_DIR / "items_final.jsonl"
FINAL_INTER = OUT_DIR / "interactions_final.jsonl"   # SPiKE 학습용 (k-core)
ALL_INTER = OUT_DIR / "interactions_all.jsonl"       # 카탈로그 상품의 전체 리뷰 (인기도·품목 연결표용)

SEED = 42
MIN_RATINGS = 20  # 리뷰가 너무 적은 상품은 후보에서 뺀다 (k-core 에서 어차피 사라짐)
POOL_FACTOR = 2   # 후보는 상한의 2배까지 뽑아 두고, k-core 후 상한으로 줄인다
MIN_USER = 5

# ① 품목 정의: (categories[1:] 앞부분, 묶음, 품목 이름, 품목당 상한)
#    비교는 악센트·대소문자를 무시한다 (Home Décor → home decor)
CATEGORY_RULES = [
    # 침실 가구
    (("Furniture", "Bedroom Furniture", "Beds, Frames & Bases"), "bedroom_furniture", "Beds", 3000),
    (("Furniture", "Bedroom Furniture", "Nightstands"), "bedroom_furniture", "Nightstands", 3000),
    (("Furniture", "Bedroom Furniture", "Dressers"), "bedroom_furniture", "Dressers", 3000),
    (("Furniture", "Bedroom Furniture", "Vanities & Vanity Benches"), "bedroom_furniture", "Vanities", 3000),
    # 공부·작업 공간 가구
    (("Furniture", "Home Office Furniture", "Home Office Desks"), "office_furniture", "Desks", 3000),
    (("Furniture", "Home Office Furniture", "Home Office Chairs"), "office_furniture", "Desk Chairs", 3000),
    (("Furniture", "Home Office Furniture", "Bookcases"), "office_furniture", "Bookcases", 3000),
    # 침구
    (("Bedding", "Comforters & Sets", "Comforter Sets"), "bedding", "Comforter Sets", 3000),
    (("Bedding", "Duvet Covers & Sets", "Duvet Cover Sets"), "bedding", "Duvet Cover Sets", 3000),
    (("Bedding", "Quilts & Sets", "Quilt Sets"), "bedding", "Quilt Sets", 3000),
    (("Bedding", "Decorative Pillows, Inserts & Covers", "Throw Pillow Covers"), "bedding", "Throw Pillow Covers", 3000),
    (("Bedding", "Blankets & Throws", "Throws"), "bedding", "Throws", 3000),
    # 소품
    (("Wall Art", "Posters & Prints"), "decor", "Wall Art", 1500),
    (("Home Decor Products", "Rugs, Pads & Protectors", "Area Rugs"), "decor", "Area Rugs", 1500),
    (("Home Decor Products", "Window Treatments", "Curtains & Drapes"), "decor", "Curtains", 1500),
    (("Home Decor Products", "Photo Albums, Frames & Accessories", "Picture Frames"), "decor", "Picture Frames", 1500),
    (("Home Decor Products", "Vases"), "decor", "Vases", 1500),
    (("Home Decor Products", "Candles & Holders", "Candleholders"), "decor", "Candleholders", 1500),
    (("Home Decor Products", "Mirrors", "Wall-Mounted Mirrors"), "decor", "Wall Mirrors", 1500),
    (("Home Decor Products", "Home Decor Accents", "Floating Shelves"), "decor", "Floating Shelves", 1500),
    (("Home Decor Products", "Artificial Plants & Flowers", "Artificial Plants & Greenery"), "decor", "Artificial Plants", 1500),
    (("Home Decor Products", "Clocks", "Wall Clocks"), "decor", "Wall Clocks", 1500),
    (("Home Decor Products", "Clocks", "Alarm Clocks"), "decor", "Desk Clocks", 1500),
    # 조명 (조명 본체는 이 파일에 없어서 실내 줄조명만)
    (("Seasonal Decor", "Seasonal Lighting", "Indoor String Lights"), "lighting", "String Lights", 1500),
]
CAPS = {name: cap for _, _, name, cap in CATEGORY_RULES}
SCOPE_OF = {name: scope for _, scope, name, _ in CATEGORY_RULES}

# 북엔드는 따로 카테고리가 없어서 홈 데코 안에서 상품명으로 고른다
BOOKEND = ("bookends", "decor", "Bookends", 1500)
CAPS["Bookends"] = BOOKEND[3]
SCOPE_OF["Bookends"] = BOOKEND[1]
BOOKEND_RE = re.compile(r"\bbook\s?ends?\b", re.I)

# 줄조명은 크리스마스·야외용을 뺀다
SEASONAL_RE = re.compile(r"christmas|xmas|halloween|holiday|easter|valentine|outdoor|solar|\btree\b|patio", re.I)

# 가구는 리뷰가 적어서 다이닝 때처럼 상품 최소 리뷰 수를 1로
MIN_ITEM_BY_SCOPE = {"bedroom_furniture": 1, "office_furniture": 1, "bedding": 3, "decor": 3, "lighting": 3}


def plain(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()


PLAIN_RULES = [(tuple(plain(p) for p in prefix), scope, name) for prefix, scope, name, _ in CATEGORY_RULES]


def classify(item):
    """(scope, category_fine) 또는 None"""
    cats = [plain(c) for c in (item.get("categories") or [])[1:]]
    title = item.get("title") or ""
    if cats and cats[0] == "home decor products" and BOOKEND_RE.search(title):
        return BOOKEND[1], BOOKEND[2]
    for prefix, scope, name in PLAIN_RULES:
        if tuple(cats[: len(prefix)]) == prefix:
            if name == "String Lights" and SEASONAL_RE.search(title):
                return None
            return scope, name
    return None


def pick_main_image(images):
    if not images:
        return None
    main = next((img for img in images if img.get("variant") == "MAIN"), images[0])
    return main.get("hi_res") or main.get("large")


def to_record(item, scope, name):
    details = item.get("details") or {}
    categories = item["categories"]
    return {
        "item_id": item["parent_asin"],
        "title": item.get("title"),
        "scope": scope,
        "sub_category": categories[3] if len(categories) > 3 else None,
        "category_fine": name,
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


# ② items: 원본에서 고르고 품목마다 무작위 후보 뽑기
def stage_items():
    by_cat = defaultdict(list)
    seen_cat = Counter()
    total = 0
    with META_FILE.open(encoding="utf-8") as f:
        for line in f:
            total += 1
            if total % 500_000 == 0:
                print(f"... 메타 {total:,}개 읽음", file=sys.stderr)
            if '"categories"' not in line:
                continue
            item = json.loads(line)
            hit = classify(item)
            if hit is None:
                continue
            scope, name = hit
            seen_cat[name] += 1
            if (item.get("rating_number") or 0) < MIN_RATINGS:
                continue
            record = to_record(item, scope, name)
            if not record["image_url"] or not record["title"]:
                continue
            by_cat[name].append(record)

    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n[items] 원본 {total:,}개 중 방 꾸미기 품목")
    print(f"  {'품목':<20} {'전체':>8} {'리뷰≥' + str(MIN_RATINGS):>9} {'후보':>7}")
    n_out = 0
    with CANDIDATES.open("w", encoding="utf-8") as fout:
        for name in CAPS:
            pool = by_cat.get(name, [])
            k = min(len(pool), CAPS[name] * POOL_FACTOR)
            chosen = rng.sample(pool, k)
            for rec in chosen:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += k
            print(f"  {name:<20} {seen_cat[name]:>8,} {len(pool):>9,} {k:>7,}")
    print(f"  후보 합계 {n_out:,}개 → {CANDIDATES}")


# ③ reviews: 후보 상품의 리뷰만 골라내기
def stage_reviews():
    item_info = {}
    with CANDIDATES.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            item_info[it["item_id"]] = (it["scope"], it["category_fine"])
    seen_pairs = set()
    total = kept = empty = dup = 0
    with REVIEWS_FILE.open(encoding="utf-8") as fin, REVIEWS_OUT.open("w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            if total % 5_000_000 == 0:
                print(f"... 리뷰 {total:,}개 읽음 (남긴 리뷰 {kept:,})", file=sys.stderr)
            review = json.loads(line)
            item_id = review.get("parent_asin")
            if item_id not in item_info:
                continue
            text = (review.get("text") or "").strip()
            if not text:
                empty += 1
                continue
            pair = (review["user_id"], item_id)
            if pair in seen_pairs:
                dup += 1
                continue
            seen_pairs.add(pair)
            scope, name = item_info[item_id]
            fout.write(json.dumps({
                "user_id": review["user_id"],
                "item_id": item_id,
                "scope": scope,
                "category_fine": name,
                "title": review.get("title"),
                "review": text,
                "rating": review.get("rating"),
                "timestamp": review.get("timestamp"),
            }, ensure_ascii=False) + "\n")
            kept += 1
    print(f"\n[reviews] 전체 {total:,} / 남김 {kept:,} (본문 없음 {empty:,}, 중복 {dup:,}) → {REVIEWS_OUT}")


def kcore(pairs, scope_of_item):
    current = pairs
    while True:
        user_cnt = Counter(u for u, _ in current)
        item_cnt = Counter(i for _, i in current)
        filtered = [(u, i) for u, i in current
                    if user_cnt[u] >= MIN_USER and item_cnt[i] >= MIN_ITEM_BY_SCOPE[scope_of_item[i]]]
        if len(filtered) == len(current):
            return filtered
        current = filtered


# ④ final: k-core → 품목당 상한까지 무작위로 줄이기 → 다시 k-core
def stage_final():
    items = {}
    with CANDIDATES.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items[it["item_id"]] = it
    scope_of_item = {i: it["scope"] for i, it in items.items()}
    pairs = []
    with REVIEWS_OUT.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pairs.append((r["user_id"], r["item_id"]))
    print(f"\n[final] 리뷰 쌍 {len(pairs):,}")

    survivors = kcore(pairs, scope_of_item)
    alive = {i for _, i in survivors}
    by_cat = defaultdict(list)
    for i in sorted(alive):
        by_cat[items[i]["category_fine"]].append(i)

    # 카탈로그(태깅·추천 대상)와 SPiKE 학습용 상호작용을 나눈다
    #  - 소품은 한 사람이 여러 개 사지 않아 k-core 를 통과하는 상품이 적다 (벽 장식 54개 등)
    #  - 카탈로그: k-core 통과 상품을 먼저 넣고, 남는 자리는 나머지 후보(리뷰 20개 이상)에서 무작위로 채움
    #  - 상호작용: k-core 통과분(interactions_final), 카탈로그 상품의 전체 리뷰(interactions_all)
    rng = random.Random(SEED)
    rest_by_cat = defaultdict(list)
    for i in sorted(items):
        if i not in alive:
            rest_by_cat[items[i]["category_fine"]].append(i)
    catalog = set()
    core_by_cat, fill_by_cat = Counter(), Counter()
    for name in CAPS:
        core = by_cat.get(name, [])
        core = rng.sample(core, min(len(core), CAPS[name]))
        rest = rest_by_cat.get(name, [])
        fill = rng.sample(rest, min(len(rest), CAPS[name] - len(core)))
        catalog.update(core)
        catalog.update(fill)
        core_by_cat[name], fill_by_cat[name] = len(core), len(fill)

    survivors = kcore([(u, i) for u, i in survivors if i in catalog], scope_of_item)
    keep_pairs = set(survivors)

    n_inter = n_all = 0
    inter_by_cat = Counter()
    with REVIEWS_OUT.open(encoding="utf-8") as fin, FINAL_INTER.open("w", encoding="utf-8") as fout, \
            ALL_INTER.open("w", encoding="utf-8") as fall:
        for line in fin:
            r = json.loads(line)
            if r["item_id"] in catalog:
                fall.write(line)
                n_all += 1
            if (r["user_id"], r["item_id"]) in keep_pairs:
                fout.write(line)
                n_inter += 1
                inter_by_cat[r["category_fine"]] += 1
    with FINAL_ITEMS.open("w", encoding="utf-8") as fout:
        for i in sorted(catalog):
            fout.write(json.dumps(items[i], ensure_ascii=False) + "\n")

    users = {u for u, _ in survivors}
    print(f"  카탈로그 상품 {len(catalog):,} (k-core 통과 {sum(core_by_cat.values()):,} + 무작위 채움 {sum(fill_by_cat.values()):,})")
    print(f"  SPiKE용 k-core: 사용자 {len(users):,} / 상품 {len({i for _, i in survivors}):,} / 상호작용 {n_inter:,}")
    print(f"  카탈로그 상품의 전체 리뷰: {n_all:,}")
    print(f"  {'품목':<20} {'묶음':<18} {'카탈로그':>8} {'k-core':>7} {'상호작용':>9}")
    for name in CAPS:
        total = core_by_cat[name] + fill_by_cat[name]
        print(f"  {name:<20} {SCOPE_OF[name]:<18} {total:>8,} {core_by_cat[name]:>7,} {inter_by_cat[name]:>9,}")
    print(f"→ {FINAL_ITEMS}, {FINAL_INTER}, {ALL_INTER}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["items", "reviews", "final", "all"], required=True)
    args = parser.parse_args()
    if args.stage in ("items", "all"):
        stage_items()
    if args.stage in ("reviews", "all"):
        stage_reviews()
    if args.stage in ("final", "all"):
        stage_final()


if __name__ == "__main__":
    main()
