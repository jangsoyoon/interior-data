"""
백엔드(interior-recommender)가 읽을 데이터를 내보낸다.

출력 (out/backend/)
  products.csv          상품 1행 = item_id, name, title, category, scope, image_url,
                        review_count, average_rating, rating_number, recommendable, audience, attributes(JSON)
                        audience = ADULT / KIDS / BABY (scripts/audience_tags.py → interim/audience_tags.jsonl)
                        attributes = {"styles": [...], "finishes": [...], "colors": [{"name","base"}],
                                      "materials": [...], "priceTier": "PREMIUM", "brand": "..."}
  complements.csv       품목 연결표 = anchor_category, target_category, sort_order
  image_emb.f32         이미지 임베딩, float32 little-endian, 행 우선 (상품 수 × 512), 정규화됨
  image_emb_ids.txt     image_emb.f32의 각 행이 어떤 상품인지 (한 줄에 하나)
  manifest.json         개수, 차원, 원본 지식그래프 버전 등

규칙은 recommend_demo.py와 같은 함수를 그대로 쓴다 (품질 필터, 품목 연결표, 색상 세부→큰 색상).

실행 (interior-data 폴더에서):
    python scripts/export_backend.py
    # v4a (상위 카테고리 정리): 합본 KG 를 --category-map 으로 다시 만든 뒤
    DATA_DIR=interim/v3 KG_DIR=out/interior_v4a/raw PAIRS_FILE=interim/v4a/category_pairs.csv python scripts/export_backend.py
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from recommend_demo import (
    DATA_DIR,
    IMAGE_EMB,
    IMAGE_EMB_IDS,
    ITEMS_META,
    KG_DIR,
    build_complements,
    is_good_candidate,
    load_kg,
)

OUT_DIR = Path("out/backend")
# 누구를 위한 상품인지 (ADULT / KIDS / BABY). scripts/audience_tags.py 가 만든다
AUDIENCE_FILE = Path("interim/audience_tags.jsonl")
# ── 백엔드 카탈로그 정제 (SPiKE 데이터셋과 무관, 추천 후보 여부만 바꾼다. 상품은 products.csv 에 남김) ──
# 추천 후보 기준: recommend_demo.is_good_candidate(평점 4.0·평점 수 20·시즌 상품 제외) 위에 더 엄격하게
MIN_RATINGS_BACKEND = 50
# 평점 수 50 으로 후보가 이 수보다 적어지는 품목은 기존 기준(20)을 쓴다 (그라울러·사케 세트 등 원래 작은 품목)
MIN_CANDIDATES_PER_CATEGORY = 30
# 맞춤 제작·부속품: 사진·이름을 넣어 주문하는 상품이나 교체 부품은 일반 추천에 맞지 않는다
CUSTOM_PATTERN = re.compile(
    r"\b(?:personali[sz]ed|custom(?:i[sz]ed|izable)?|monogram(?:med)?|your (?:photo|name|text)"
    r"|hang(?:er|ing) kit|hardware kit|spare (?:carafe|lid|glass|part)s?"
    r"|(?<!box spring )replacement)\b", re.I)
# 사진 콜라주: 액자 품목에서는 여러 장 넣는 액자가 정상 상품이라 빼지 않는다 (담요·쿠션 등의 사진 콜라주 맞춤 상품만)
COLLAGE_PATTERN = re.compile(r"\bcollage\b", re.I)
COLLAGE_OK_CATEGORIES = {"Picture Frames", "Wall Art"}
# 품목 안의 다른 상품: 침대 줄의 헤드보드 단품, 러그 줄의 욕실 매트
#  - 침대: "Bed Frame with Headboard" 가 흔해서, headboard 를 지운 뒤 침대 단어가 하나도 없을 때만 헤드보드 단품으로 본다
#  - 러그: "for Living Room, Bedroom, Bathroom" 처럼 쓸 곳을 나열한 일반 러그가 많아서, 욕실 매트를 부르는 표현만
HEADBOARD = re.compile(r"\bheadboards?\b", re.I)
BED_WORDS = re.compile(r"\bbed\b|bed ?frame|platform|daybed|bunk|loft", re.I)
BATH_MAT = re.compile(r"\bbath ?(?:rug|mat|runner|carpet)s?\b|\bbathroom (?:rug|mat|runner)s?\b", re.I)


def wrong_product(category, title):
    if category == "Beds" and HEADBOARD.search(title) and not BED_WORDS.search(HEADBOARD.sub(" ", title)):
        return "침대 줄의 헤드보드 단품"
    if category == "Area Rugs" and BATH_MAT.search(title):
        return "러그 줄의 욕실 매트"
    return None


def variant_key(category, brand, name):
    """같은 상품의 색·크기 변형: 같은 품목·같은 브랜드·같은 짧은 상품명. 브랜드가 없으면 묶지 않는다"""
    if not brand:
        return None
    return category, brand.strip().lower(), re.sub(r"[^a-z0-9 ]", "", name.lower()).strip()


def refine_candidates(rows):
    """rows: {item_id, category, title, brand, name, rating_number, review_count, base_ok}
    → (추천 후보 item_id 집합, 빠진 이유별 개수). base_ok = 기존 기준(품질·시즌·품목 판정) 통과 여부"""
    reasons = Counter()
    stage = []
    for r in rows:
        if not r["base_ok"]:
            continue
        if r["category"] in NON_RECOMMENDABLE_CATEGORIES:
            reasons["식기가 아닌 상품 (Other Dining Accessories)"] += 1
            continue
        if CUSTOM_PATTERN.search(r["title"]) or (
                COLLAGE_PATTERN.search(r["title"]) and r["category"] not in COLLAGE_OK_CATEGORIES):
            reasons["맞춤 제작·부속품"] += 1
            continue
        wrong = wrong_product(r["category"], r["title"])
        if wrong:
            reasons[wrong] += 1
            continue
        stage.append(r)
    by_cat = defaultdict(list)
    for r in stage:
        by_cat[r["category"]].append(r)
    relaxed = []
    kept = []
    for cat, rs in by_cat.items():
        strict = [r for r in rs if r["rating_number"] >= MIN_RATINGS_BACKEND]
        if len(strict) < MIN_CANDIDATES_PER_CATEGORY:
            relaxed.append(cat)
            strict = rs
        reasons[f"평점 수 {MIN_RATINGS_BACKEND} 미만"] += len(rs) - len(strict)
        kept += strict
    best = {}
    for r in kept:
        k = variant_key(r["category"], r["brand"], r["name"]) or r["item_id"]
        if k not in best or (r["review_count"], r["rating_number"]) > (best[k]["review_count"], best[k]["rating_number"]):
            best[k] = r
    reasons["같은 상품 변형"] += len(kept) - len(best)
    return {r["item_id"] for r in best.values()}, reasons, sorted(relaxed)


# 품목 전체를 추천 후보에서 빼는 카테고리 (상품은 products.csv 에 남김). 품목 연결표에서도 뺀다
#  - Other Dining Accessories: v4a 상위 카테고리 정리에서 식기가 아니라고 본 상품 (음식 덮개, 커피 메이커, 혈압계 등)
NON_RECOMMENDABLE_CATEGORIES = {"Other Dining Accessories"}


PRICE_TIER = {"Budget": "BUDGET", "Mid-Range": "MID_RANGE", "Premium": "PREMIUM", "Luxury": "LUXURY"}


def names(aux_ids, aux_name):
    return sorted(aux_name[a] for a in aux_ids)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aux_name, attrs, shade_base, item_cat, popularity = load_kg()
    # v3: 방 꾸미기 카탈로그는 k-core 밖 상품도 있어서, 인기도는 build_v3.py 가 센 전체 리뷰 수를 쓴다
    pop_file = DATA_DIR / "popularity.json"
    if pop_file.exists():
        # (다이닝은 최종 상호작용 수 그대로, 방 꾸미기는 k-core 통과 상품도 전체 리뷰 수로 통일)
        for k, v in json.loads(pop_file.read_text()).items():
            popularity[k] = v

    short_names = {}
    with (KG_DIR / "items.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            short_names[row["item_id"]] = row["name"]

    # Claude 가 "그 품목이 아니다"라고 본 상품: 상품 표에는 넣되 추천 후보에서 뺀다 (build_v3.py)
    off_file = DATA_DIR / "off_category.json"
    off_category = set(json.loads(off_file.read_text())) if off_file.exists() else set()

    meta, cat_scope = {}, {}
    with ITEMS_META.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            cat_scope[it["category_fine"]] = it["scope"]
            if it["item_id"] in attrs:
                meta[it["item_id"]] = it

    # ① 상품
    base_rows = []
    for iid in attrs:
        it = meta.get(iid)
        if it is None or iid not in item_cat:
            continue
        base_rows.append({
            "item_id": iid, "category": item_cat[iid], "title": it["title"], "brand": it.get("brand") or "",
            "name": short_names.get(iid, it["title"][:80]), "rating_number": it.get("rating_number") or 0,
            "review_count": popularity[iid], "base_ok": is_good_candidate(it) and iid not in off_category,
        })
    candidates, reasons, relaxed = refine_candidates(base_rows)

    with AUDIENCE_FILE.open(encoding="utf-8") as f:
        audience = {r["item_id"]: r["audience"] for r in map(json.loads, f)}
    no_audience = [r["item_id"] for r in base_rows if r["item_id"] not in audience]
    if no_audience:
        raise SystemExit(f"{AUDIENCE_FILE} 에 없는 상품 {len(no_audience)}개 (예: {no_audience[:5]}) → audience_tags.py 를 다시 돌려 주세요")
    print(f"추천 후보: 기존 기준 {sum(r['base_ok'] for r in base_rows):,}개 → 정제 후 {len(candidates):,}개")
    for k, v in reasons.items():
        print(f"  빠짐 - {k}: {v:,}개")
    print(f"  평점 수 기준을 {MIN_RATINGS_BACKEND} 대신 20으로 둔 작은 품목: {relaxed}")

    n_products = n_recommendable = 0
    with (OUT_DIR / "products.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "name", "title", "category", "scope", "image_url",
                    "review_count", "average_rating", "rating_number", "recommendable", "audience",
                    "styles", "finishes", "color_names", "color_bases", "materials", "price_tier", "brand",
                    "attributes"])
        for iid, rels in attrs.items():
            it = meta.get(iid)
            if it is None or iid not in item_cat:
                continue
            colors = [{"name": aux_name[c], "base": aux_name[shade_base.get(c, c)]}
                      for c in sorted(rels.get("has_color", set()))]
            price = [PRICE_TIER[aux_name[p]] for p in rels.get("in_price_range", set())]
            brand = [aux_name[b] for b in rels.get("by_brand", set())]
            attributes = {
                "styles": names(rels.get("has_style", set()), aux_name),
                "finishes": names(rels.get("has_finish", set()), aux_name),
                "colors": colors,
                "materials": names(rels.get("made_of", set()), aux_name),
                "priceTier": price[0] if price else None,
                "brand": brand[0] if brand else None,
            }
            recommendable = iid in candidates
            # 백엔드는 PostgreSQL 배열 칼럼으로 적재한다 (값 사이는 | 로 구분). attributes JSON은 확인용으로 함께 둔다
            join = "|".join
            w.writerow([
                iid, short_names.get(iid, it["title"][:80]), it["title"], item_cat[iid], it["scope"],
                it.get("image_url") or "", popularity[iid], it.get("average_rating") or "",
                it.get("rating_number") or "", str(recommendable).lower(), audience[iid],
                join(attributes["styles"]), join(attributes["finishes"]),
                join(c["name"] for c in colors), join(c["base"] for c in colors),
                join(attributes["materials"]), attributes["priceTier"] or "", attributes["brand"] or "",
                json.dumps(attributes, ensure_ascii=False),
            ])
            n_products += 1
            n_recommendable += recommendable

    # ② 품목 연결표 (recommend_demo.py와 같은 규칙)
    categories = sorted(set(item_cat.values()) - NON_RECOMMENDABLE_CATEGORIES)
    targets_of = build_complements(set(categories), cat_scope)
    n_complements = 0
    with (OUT_DIR / "complements.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["anchor_category", "target_category", "sort_order"])
        for anchor in categories:
            for order, target in enumerate(targets_of(anchor)):
                w.writerow([anchor, target, order])
                n_complements += 1

    # ③ 이미지 임베딩: float16 → float32, 지식그래프에 있는 상품만, 정규화 유지
    emb = np.load(IMAGE_EMB).astype(np.float32)
    ids = json.loads(IMAGE_EMB_IDS.read_text())
    keep = [i for i, iid in enumerate(ids) if iid in attrs]
    emb = emb[keep]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
    emb.astype("<f4").tofile(OUT_DIR / "image_emb.f32")
    (OUT_DIR / "image_emb_ids.txt").write_text("\n".join(ids[i] for i in keep) + "\n", encoding="utf-8")

    manifest = {
        "knowledgeGraph": str(KG_DIR),
        "products": n_products,
        "recommendableProducts": n_recommendable,
        "candidateRules": {"minAverageRating": 4.0, "minRatings": MIN_RATINGS_BACKEND,
                           "minRatingsSmallCategories": 20, "relaxedCategories": relaxed,
                           "excluded": dict(reasons)},
        "categories": len(categories),
        "complementRows": n_complements,
        "embeddings": {"count": int(emb.shape[0]), "dim": int(emb.shape[1]), "dtype": "float32-le"},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

    # 확인용: 품목 연결표 일부
    by_anchor = defaultdict(list)
    for anchor in categories:
        by_anchor[anchor] = targets_of(anchor)
    for anchor in ("Tables", "Chairs", "Dinnerware", "Beds", "Desks", "Bookcases"):
        if anchor in by_anchor:
            print(f"{anchor} → {', '.join(by_anchor[anchor])}")


if __name__ == "__main__":
    main()
