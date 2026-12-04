"""
SPiKE 제출용 5개 파일을 만든다.
    interactions.jsonl, items.csv, auxs.csv, kg.csv, relations.csv

입력
    interim/items_normalized.jsonl   상품 메타데이터 (표준화 완료)
    interim/vision_tags.jsonl        이미지 태깅 결과 (Qwen 7B)
    interim/interactions_final.jsonl 최종 상호작용

출력
    out/interior/raw/ (이 폴더를 팀 저장소의 data/interior/raw/ 로 복사해서 제출)

실행 (interior-data 폴더에서):
    python scripts/build_kg.py                 # 태깅된 상품만 사용 (태깅 진행 중 테스트용)
    python scripts/build_kg.py --all-items     # 태깅이 끝난 뒤 전체
"""
import argparse
import csv
import html
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

# 입력 폴더 (다이닝만: interim, 다이닝+방 꾸미기 합본: DATA_DIR=interim/v3 → build_v3.py 가 만듦)
DATA_DIR = Path(os.getenv("DATA_DIR", "interim"))
ITEMS_FILE = DATA_DIR / "items_normalized.jsonl"
TAGS_FILE = DATA_DIR / "vision_tags.jsonl"
INTERACTIONS_FILE = DATA_DIR / "interactions_final.jsonl"
# 원목 마감(Light/Medium/Dark Wood)을 소재와 상관없이 허용하는 가구 묶음
FURNITURE_SCOPES = {"dining_furniture", "bedroom_furniture", "office_furniture"}
OUT_DIR = Path("out/interior/raw")

MIN_BRAND_ITEMS = 3      # 상품 3개 이상인 브랜드만
MIN_SHADE_ITEMS = 10     # 상품 10개 이상인 세부 색상만 노드로
MAX_NAME_LEN = 70        # 상품명 최대 길이
PRICE_TIERS = ["Budget", "Mid-Range", "Premium", "Luxury"]
WOOD_FINISHES = {"Light Wood", "Medium Wood", "Dark Wood"}
WOOD_MATERIALS = {"Wood", "Bamboo"}
TEXTILE_MATERIALS = {"Fabric", "Cotton", "Linen", "Polyester"}
TRANSPARENT_MATERIALS = {"Glass", "Crystal"}
# 원래 유광이 기본인 소재 (--drop-default-glossy): 유광이라는 정보가 구분에 도움이 안 됨
GLAZED_MATERIALS = {"Porcelain", "Ceramic", "Stoneware", "Melamine"}
METAL_MATERIALS = {"Stainless Steel", "Metal"}

# 상품 10개 미만 카테고리 → 같은 부모(Glassware & Drinkware) 아래 이미 있는 가장 가까운 카테고리
# (SPiKE 학습 결과 보고서 6.5절 「개선 사항」 3.2: 아주 작은 카테고리 노드). --merge-small-categories 일 때만
MIN_CATEGORY_ITEMS = 10
CATEGORY_MERGE = {
    "Sake Cups": "Sake Sets",
    "Stemmed Water Glasses": "Goblets & Chalices",
    "Kiddush Cups & Sets": "Goblets & Chalices",
    "Punch Bowls": "Glassware & Drinkware",
}

RELATIONS = [
    # relation, head_type, tail_type, sentence, reverse_sentence
    ("has_style", "item", "aux", "{head} is designed in {tails} style", "{tail} is the design style of {head}"),
    ("made_of", "item", "aux", "{head} is made of {tails}", "{tail} is a material used in {head}"),
    ("has_color", "item", "aux", "{head} comes in {tails}", "{tail} is a color of {head}"),
    ("has_finish", "item", "aux", "{head} has a {tails} finish", "{tail} is the finish of {head}"),
    ("in_category", "item", "aux", "{head} belongs to the {tails} category", "{tail} is the product category of {head}"),
    ("by_brand", "item", "aux", "{head} is made by {tails}", "{tail} is the brand that makes {head}"),
    ("in_price_range", "item", "aux", "{head} is priced in the {tails} range for its category",
     "{tail} is the price range of {head} within its category"),
    ("shade_of", "aux", "aux", "{head} is a shade of {tails}", "{tail} includes the shade {head}"),
]


# ─────────────────────────────────────────────
# 도우미 함수
# ─────────────────────────────────────────────
def slug(text):
    return re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")


def short_name(title):
    """첫 구분 기호에서 자르고, 그래도 길면 단어 단위로 70자 이내로."""
    name = re.split(r",| - | \| |\(", title or "", maxsplit=1)[0].strip()
    if len(name) > MAX_NAME_LEN:
        name = name[:MAX_NAME_LEN].rsplit(" ", 1)[0]
    return name or (title or "")[:MAX_NAME_LEN]


def brand_key(brand):
    return re.sub(r"[^0-9a-z]+", "", (brand or "").lower())


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


BR_TAG = re.compile(r"<br\s*/?>", re.I)
ANY_TAG = re.compile(r"<[^>]+>")


def clean_review(text):
    """리뷰에 남아 있는 HTML 태그와 엔티티를 정리한다. (<br /> → 줄바꿈, &#34; → ", &amp; → &)"""
    text = BR_TAG.sub("\n", text or "")
    text = ANY_TAG.sub(" ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


# ─────────────────────────────────────────────
# ① 속성 합치기: 메타데이터 + 이미지 태깅
# ─────────────────────────────────────────────
def merge_attributes(item, tag, max_styles=2, drop_default_glossy=False, drop_default_matte=False):
    pred = tag["pred"] if tag else {}

    # 스타일: 판매자 값은 믿기 어려워서 이미지 태깅 결과를 기준으로 쓴다 (없으면 메타데이터)
    styles = list(pred.get("style") or item.get("style_std") or [])
    # Modern은 모델이 기본값처럼 앞에 붙이는 포괄적인 값이라,
    # 더 구체적인 스타일(Minimalist, Contemporary 등)과 함께 나오면 뺀다 (거대 노드 방지)
    if "Modern" in styles and len(styles) > 1:
        styles = [s for s in styles if s != "Modern"]

    # 소재: 메타데이터가 있으면 우선, 없으면 이미지
    materials = item.get("material_std") or pred.get("material") or []

    # 색상: 판매자 값(세부+큰 색상)과 이미지 값을 합침 (최대 2개)
    #  - 투톤 가구처럼 판매자가 한 가지 색만 적은 경우 이미지가 나머지 색을 채움
    #  - 판매자 값을 앞에 두어 세부 색상과의 대응(같은 순서)이 유지되게 함
    shades = item.get("color_shade") or []
    meta_colors = list(item.get("color_base") or [])
    if len(meta_colors) > 2:
        meta_colors = ["Multicolor"]
    colors = list(meta_colors)
    for c in pred.get("color") or []:
        if c not in colors:
            colors.append(c)
    colors = colors[:2]

    # 마감: 이미지에서만 나옴
    #  - 천 소재(식탁보 등)는 원래 무광이라 Matte/Glossy/Metallic이 의미 없음 → 원목 마감(가구 다리 등)만 허용
    #  - 원목 마감은 가구이거나 원목·대나무 소재일 때만 허용
    finishes = pred.get("finish") or []
    allow_wood = item["scope"] in FURNITURE_SCOPES or WOOD_MATERIALS & set(materials)
    if materials and set(materials) <= TEXTILE_MATERIALS:
        finishes = [f for f in finishes if f in WOOD_FINISHES and item["scope"] in FURNITURE_SCOPES]
    #  - 유리·크리스탈은 투명해서 유광/무광 판단이 의미 없고, 실제로 모델이 반반으로 갈려 답함(잡음)
    if materials and set(materials) <= TRANSPARENT_MATERIALS:
        finishes = [f for f in finishes if f not in ("Glossy", "Matte")]
    finishes = [f for f in finishes if f not in WOOD_FINISHES or allow_wood]
    #  - (v3) 도자기·식기는 유약 때문에 원래 유광 → Glossy 를 뺀다 (무광 도자기는 뚜렷한 스타일이라 Matte 는 남김)
    #    금속은 반짝임이 곧 Metallic → Glossy 를 Metallic 으로 바꾼다
    #    Claude 태그에서 Glossy 가 상품의 37.9%에 몰려 validate_dataset 거대 노드 경고(30% 이상)가 났음
    if drop_default_glossy and materials and "Glossy" in finishes:
        if set(materials) <= GLAZED_MATERIALS:
            finishes = [f for f in finishes if f != "Glossy"]
        elif set(materials) <= METAL_MATERIALS:
            finishes = list(dict.fromkeys("Metallic" if f == "Glossy" else f for f in finishes))
    #  - (방 꾸미기 v1) 나무만으로 된 상품은 원래 무광이라 Matte 가 구분 정보가 안 되고(원목 마감 Light/Dark Wood 가 대신함),
    #    조화(Artificial Plants)의 무광도 의미 없음 → Matte 를 뺀다. 방 꾸미기에서 Matte 가 32.4%로 거대 노드 경고가 났음
    if drop_default_matte and "Matte" in finishes:
        if (materials and set(materials) <= WOOD_MATERIALS) or item.get("category_fine") == "Artificial Plants":
            finishes = [f for f in finishes if f != "Matte"]

    return {
        "style": styles[:max_styles],
        "material": materials[:2],
        "shade": shades[:2],
        "color": colors[:2],
        "finish": finishes[:2],
    }


# ─────────────────────────────────────────────
# ② 가격대: 카테고리 안에서 4등분
# ─────────────────────────────────────────────
def assign_price_tiers(items):
    by_cat = defaultdict(list)
    for it in items:
        if isinstance(it.get("price"), (int, float)) and it["price"] > 0:
            by_cat[it["category_fine"]].append(it)
    tiers = {}
    for cat, group in by_cat.items():
        if len(group) < 4:
            continue  # 너무 적으면 등분 의미가 없음
        group.sort(key=lambda x: x["price"])
        for rank, it in enumerate(group):
            tiers[it["item_id"]] = PRICE_TIERS[min(rank * 4 // len(group), 3)]
    return tiers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-items", action="store_true", help="태깅 안 된 상품도 포함 (태깅 완료 후 사용)")
    parser.add_argument("--tags-override", nargs="*", default=[],
                        help="기본 태깅 결과를 상품별로 덮어쓸 태깅 파일 (예: 가구 상품명 없이 재태깅)")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="출력 폴더 (기본: out/interior/raw)")
    parser.add_argument("--max-styles", type=int, default=2,
                        help="상품당 스타일 수 (v3: 1. Claude 는 두 번째 스타일을 자주 붙여 Casual 등이 허브가 되고, "
                             "어울림 평가에서 2개일 때 NDCG@5 0.778, 1개일 때 0.810)")
    parser.add_argument("--drop-default-glossy", action="store_true",
                        help="도자기·식기 소재의 Glossy 는 빼고, 금속의 Glossy 는 Metallic 으로 (거대 노드 방지)")
    parser.add_argument("--drop-default-matte", action="store_true",
                        help="나무만으로 된 상품과 조화의 Matte 를 뺀다 (방 꾸미기 v1, 거대 노드 방지)")
    parser.add_argument("--link-base-color", action="store_true",
                        help="세부 색상(Walnut)이 있어도 큰 색상(Brown)에 has_color 를 같이 잇는다 (보고서 6.5절 3.1)")
    parser.add_argument("--merge-small-categories", action="store_true",
                        help=f"상품 {MIN_CATEGORY_ITEMS}개 미만 카테고리를 CATEGORY_MERGE 대로 합친다 (보고서 6.5절 3.2)")
    parser.add_argument("--include-uninteracted", action="store_true",
                        help="상호작용이 없는 상품도 넣음 (방 꾸미기 카탈로그: k-core 를 통과 못 한 소품도 추천 대상)")
    parser.add_argument("--names", default=None, help="상품명 대응 파일 (fix_names.py 결과, item_id → 이름)")
    parser.add_argument("--category-map", default=None,
                        help="상품별 카테고리 바꾸기 (csv: item_id, after). v4a 상위 카테고리 정리용. "
                             "가격대는 바꾸기 전 카테고리로 매겨 v3 와 같게 둔다 (카테고리만 바뀌도록)")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    name_map = json.loads(Path(args.names).read_text(encoding="utf-8")) if args.names else {}

    tags = {t["item_id"]: t for t in read_jsonl(TAGS_FILE)} if TAGS_FILE.exists() else {}
    for path in args.tags_override:
        override = {t["item_id"]: t for t in read_jsonl(Path(path))}
        tags.update(override)
        print(f"태깅 덮어쓰기: {path} ({len(override):,}개)")
    interactions = list(read_jsonl(INTERACTIONS_FILE))
    interacted = {r["item_id"] for r in interactions}

    items = []
    for it in read_jsonl(ITEMS_FILE):
        if it["item_id"] not in interacted and not args.include_uninteracted:
            continue
        if not args.all_items and it["item_id"] not in tags:
            continue
        it["attrs"] = merge_attributes(it, tags.get(it["item_id"]), args.max_styles, args.drop_default_glossy,
                                       args.drop_default_matte)
        items.append(it)
    item_ids = {it["item_id"] for it in items}
    print(f"상품: {len(items):,}개 (태깅된 상품 {len(tags):,}개 중)")

    if args.merge_small_categories:
        for it in items:
            it["category_fine"] = CATEGORY_MERGE.get(it["category_fine"], it["category_fine"])
        cat_count = Counter(it["category_fine"] for it in items)
        small = {c: n for c, n in cat_count.items() if n < MIN_CATEGORY_ITEMS}
        print(f"작은 카테고리 합침: {CATEGORY_MERGE}")
        if small:
            print(f"  주의: 아직 상품 {MIN_CATEGORY_ITEMS}개 미만인 카테고리 {small} (CATEGORY_MERGE 에 추가 필요)")

    # ─ 브랜드: 표기 정리 후 상품 3개 이상만
    brand_items = defaultdict(list)
    brand_names = defaultdict(Counter)
    for it in items:
        key = brand_key(it.get("brand"))
        if key:
            brand_items[key].append(it["item_id"])
            brand_names[key][it["brand"].strip()] += 1
    kept_brands = {k: brand_names[k].most_common(1)[0][0]
                   for k, ids in brand_items.items() if len(ids) >= MIN_BRAND_ITEMS}

    # ─ 세부 색상: 상품 10개 이상만 노드로 남김
    shade_count = Counter(s for it in items for s in it["attrs"]["shade"])
    kept_shades = {s for s, c in shade_count.items() if c >= MIN_SHADE_ITEMS}

    price_tiers = assign_price_tiers(items)

    if args.category_map:
        with open(args.category_map, encoding="utf-8") as f:
            cmap = {r["item_id"]: r["after"] for r in csv.DictReader(f) if r["after"]}
        changed = Counter()
        for it in items:
            new = cmap.get(it["item_id"])
            if new and new != it["category_fine"]:
                changed[(it["category_fine"], new)] += 1
                it["category_fine"] = new
        print(f"카테고리 바꿈 (--category-map): {sum(changed.values()):,}개, 가격대는 바꾸기 전 카테고리 기준")
        cat_count = Counter(it["category_fine"] for it in items)
        small = {c: n for c, n in cat_count.items() if n < MIN_CATEGORY_ITEMS}
        if small:
            print(f"  주의: 상품 {MIN_CATEGORY_ITEMS}개 미만인 카테고리 {small}")

    # ─────────────────────────────────────────
    # ③ 트리플 만들기
    # ─────────────────────────────────────────
    auxs = {}       # aux_id -> (name, aux_type)
    triples = []    # (head_type, head, relation, tail_type, tail)
    shade_to_base = {}

    def add(item_id, relation, aux_type, value):
        aux_id = f"{aux_type}:{slug(value)}"
        auxs[aux_id] = (value, aux_type)
        triples.append(("item", item_id, relation, "aux", aux_id))

    for it in items:
        iid, a = it["item_id"], it["attrs"]
        for v in a["style"]:
            add(iid, "has_style", "style", v)
        for v in a["material"]:
            add(iid, "made_of", "material", v)
        for v in a["finish"]:
            add(iid, "has_finish", "finish", v)

        # 색상: 남길 세부 색상이 있으면 세부 색상에 연결, 아니면 큰 색상에 연결
        linked_shade = [s for s in a["shade"] if s in kept_shades]
        for s in linked_shade:
            add(iid, "has_color", "color", s)
        bases_from_shades = set()
        if linked_shade and a["color"]:
            # 세부 색상 → 큰 색상 대응 (같은 순서로 저장되어 있음)
            for s, b in zip(a["shade"], a["color"]):
                if s in kept_shades and b != "Multicolor":
                    shade_to_base[s] = b
                    bases_from_shades.add(b)
        for b in a["color"]:
            if b not in bases_from_shades or args.link_base_color:
                add(iid, "has_color", "color", b)

        add(iid, "in_category", "category", it["category_fine"])

        key = brand_key(it.get("brand"))
        if key in kept_brands:
            add(iid, "by_brand", "brand", kept_brands[key])

        if iid in price_tiers:
            add(iid, "in_price_range", "price_range", price_tiers[iid])

    # 세부 색상 → 큰 색상 (aux → aux). 큰 색상 노드가 상품과 직접 연결된 경우만 (명세 5.4)
    directly_linked = {t[4] for t in triples if t[0] == "item"}
    for shade, base in shade_to_base.items():
        head, tail = f"color:{slug(shade)}", f"color:{slug(base)}"
        if head in directly_linked and tail in directly_linked:
            triples.append(("aux", head, "shade_of", "aux", tail))

    triples = list(dict.fromkeys(triples))  # 완전히 같은 행 제거 (순서 유지)

    # ─────────────────────────────────────────
    # ④ 파일 쓰기
    # ─────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)

    n_inter = 0
    with (out_dir / "interactions.jsonl").open("w", encoding="utf-8") as f:
        for r in interactions:
            if r["item_id"] not in item_ids:
                continue
            ts = r.get("timestamp")
            row = {
                "user_id": r["user_id"],
                "item_id": r["item_id"],
                "review": clean_review(r["review"]),
                "timestamp": ts // 1000 if isinstance(ts, int) and ts > 10**11 else ts,  # 밀리초 → 초
                "rating": float(r["rating"]) if r.get("rating") is not None else None,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_inter += 1

    with (out_dir / "items.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "name"])
        for it in items:
            w.writerow([it["item_id"], name_map.get(it["item_id"]) or short_name(it["title"])])

    with (out_dir / "auxs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["aux_id", "name", "aux_type"])
        for aux_id, (name, aux_type) in sorted(auxs.items()):
            w.writerow([aux_id, name, aux_type])

    with (out_dir / "kg.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["head_type", "head", "relation", "tail_type", "tail"])
        w.writerows(triples)

    used_relations = {t[2] for t in triples}
    with (out_dir / "relations.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["relation", "head_type", "tail_type", "sentence", "reverse_sentence"])
        for rel in RELATIONS:
            if rel[0] in used_relations:  # 정의만 하고 안 쓰는 관계는 넣지 않음 (명세 6.5)
                w.writerow(rel)

    # ─────────────────────────────────────────
    # ⑤ 요약
    # ─────────────────────────────────────────
    print(f"상호작용: {n_inter:,}")
    print(f"보조 노드: {len(auxs):,}  /  트리플: {len(triples):,}")
    print(f"브랜드: 상품 {MIN_BRAND_ITEMS}개 이상 {len(kept_brands):,}개 "
          f"(브랜드 연결 상품 {sum(1 for it in items if brand_key(it.get('brand')) in kept_brands) / len(items) * 100:.1f}%)")
    print(f"세부 색상 노드: {sorted(kept_shades)}")
    print("관계별 트리플 수:")
    for rel, c in Counter(t[2] for t in triples).most_common():
        print(f"  {rel:<16} {c:,}")
    hub = Counter(t[4] for t in triples if t[0] == "item" and t[2] != "in_category")
    print("상품이 가장 많이 몰린 보조 노드 (카테고리 제외) 상위 10:")
    for aux_id, c in hub.most_common(10):
        print(f"  {auxs[aux_id][0]:<22} {c:>6,}  ({c / len(items) * 100:.1f}%)")
    with_shade = [it for it in items if any(s in kept_shades for s in it["attrs"]["shade"])]
    item_colors = defaultdict(set)
    for t in triples:
        if t[2] == "has_color":
            item_colors[t[1]].add(t[4])
    # 세부 색상 자신의 큰 색상(Walnut → Brown)에도 연결됐는지 (다른 큰 색상이 연결된 것은 세지 않음)
    both = sum(1 for it in with_shade
               if all(f"color:{slug(shade_to_base[sh])}" in item_colors[it["item_id"]]
                      for sh in it["attrs"]["shade"] if sh in kept_shades and sh in shade_to_base))
    print(f"세부 색상이 있는 상품 {len(with_shade):,}개 중 그 세부 색상의 큰 색상에도 연결된 상품 {both:,}개")
    print(f"\n→ {out_dir}/ 에 5개 파일 생성 완료")


if __name__ == "__main__":
    main()
