"""
Amazon Berkeley Objects (ABO) 에 우리 품목이 얼마나 있는지, 우리 아마존 리뷰 데이터와 얼마나 겹치는지 센다.

ABO: https://amazon-berkeley-objects.s3.amazonaws.com/index.html
  abo-listings.tar (약 83MB) = 상품 147,702개 메타데이터 (json.gz 여러 개). 사진은 따로 (small 3GB / original 110GB)
  라이선스는 받은 tar 안의 LICENSE 파일로 확인한다 (논문은 CC BY-NC 4.0, 지금 사이트는 CC BY 4.0 으로 안내)

실행 (interior-data 폴더, 맥):
    mkdir -p interim/abo && curl -L -o interim/abo/abo-listings.tar https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-listings.tar
    python3 scripts/abo_check.py interim/abo/abo-listings.tar
결과: interim/abo/report.txt, interim/abo/candidates.jsonl (우리 품목에 해당하고 우리 데이터에 없는 상품),
      interim/abo/overlap.jsonl (우리 데이터에도 있는 상품, 사진 출처가 달라도 벡터가 맞는지 보는 용도)
"""
import csv
import gzip
import io
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("interim/abo")
PRODUCTS = Path("out/backend/products.csv")
MODEL_IDS = {
    "dining": Path("out/spike/interior_dining_v3/item_ids.txt"),
    "room": Path("out/spike/interior_room_v4b_mu3/item_ids.txt"),
}

# ABO 의 product_type → 우리 품목. product_type 이 넓은 것(HOME, TABLE, CHAIR 등)은 상품명으로 다시 가른다.
# 위에서부터 먼저 맞는 것. (product_type 집합, 상품명에 있어야 하는 말, 없어야 하는 말)
EXCLUDE = r"swatch|renewed|compostable|paper plate|disposable|patio|outdoor|replacement|cover only|pad\b|mixing bowl|fridge|grill|pet\b|dog|cat\b|baby|kids?\b"
RULES = [
    ("Beds", {"BED", "BED_FRAME"}, r"bed", r"headboard|bean bag|sofa"),
    ("Nightstands", {"TABLE", "HOME_FURNITURE_AND_DECOR", "CABINET", "HOME", "FURNITURE"}, r"nightstand|night stand|bedside", None),
    ("Dressers", {"DRESSER", "HOME_FURNITURE_AND_DECOR", "CABINET", "FURNITURE"}, r"dresser|chest of drawers|drawer chest", None),
    ("Vanities", {"TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE"}, r"vanity", r"bathroom"),
    ("Desks", {"DESK", "TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE"}, r"\bdesk\b|escritorio|schreibtisch|bureau", r"organizer|lamp|chair|mat\b|stand\b"),
    ("Desk Chairs", {"CHAIR"}, r"office|desk|task|executive|gaming|swivel", None),
    ("Chairs", {"CHAIR", "STOOL_SEATING"}, r"dining|kitchen|side chair", r"swivel|office|bar stool|counter"),
    ("Tables", {"TABLE", "HOME_FURNITURE_AND_DECOR", "FURNITURE"}, r"dining|kitchen table|trestle", r"coffee|end table|side table|console|cart|bench|nesting"),
    ("Table Benches", {"BENCH", "FURNITURE", "HOME_FURNITURE_AND_DECOR"}, r"dining bench|table bench|kitchen bench", None),
    ("Buffets & Sideboards", {"CABINET", "HOME_FURNITURE_AND_DECOR", "FURNITURE", "TABLE"}, r"sideboard|buffet", None),
    ("Bookcases", {"SHELF", "HOME_FURNITURE_AND_DECOR", "FURNITURE", "CABINET"}, r"bookcase|bookshel|book shel|étagère|etagere", r"floating|wall shelf|wall-mounted"),
    ("Floating Shelves", {"SHELF", "HOME_FURNITURE_AND_DECOR", "HOME"}, r"floating|wall shel|wall-mounted shel|wall mounted shel", None),
    ("Area Rugs", {"RUG", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"\brug\b|\brugs\b|runner", r"mat\b|anti-fatigue|underlay"),
    ("Curtains", {"CURTAIN", "HOME", "HOME_BED_AND_BATH", "HOME_FURNITURE_AND_DECOR"}, r"curtain|drape", r"rod|shower|wall art|print"),
    ("Wall Mirrors", {"HOME_MIRROR", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"mirror", r"vanity|makeup|car\b|compact"),
    ("Wall Clocks", {"CLOCK", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"wall clock|wall-clock", None),
    ("Desk Clocks", {"CLOCK", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"clock", r"wall"),
    ("Wall Art", {"WALL_ART", "HOME", "HOME_FURNITURE_AND_DECOR", "CURTAIN"}, r"wall art|canvas|print|painting|poster|wall decor", r"frame only|mirror|clock|shel"),
    ("Picture Frames", {"PICTURE_FRAME", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"picture frame|photo frame", None),
    ("Vases", {"VASE", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"\bvases?\b", None),
    ("Candleholders", {"CANDLE_HOLDER", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"candle ?holder|candlestick|tealight holder|lantern", None),
    ("Artificial Plants", {"ARTIFICIAL_PLANT", "ARTIFICIAL_TREE", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"artificial|faux", r"fur\b|leather|christmas"),
    ("Throw Pillow Covers", {"PILLOW", "HOME", "HOME_BED_AND_BATH", "HOME_FURNITURE_AND_DECOR"}, r"throw pillow|pillow cover|cushion cover|decorative pillow|lumbar", r"sleeping|bed pillow|memory foam"),
    ("Throws", {"BLANKET", "HOME", "HOME_BED_AND_BATH", "HOME_FURNITURE_AND_DECOR"}, r"\bthrow\b|throw blanket", r"pillow|ladder"),
    ("Comforter Sets", {"HOME_BED_AND_BATH", "HOME"}, r"comforter", None),
    ("Duvet Cover Sets", {"HOME_BED_AND_BATH", "HOME"}, r"duvet", r"insert|alternative|filled"),
    ("Quilt Sets", {"HOME_BED_AND_BATH", "HOME"}, r"\bquilt\b|quilt set|coverlet", None),
    ("Dinnerware", {"DISHWARE_PLACE_SETTING", "DISHWARE_PLATE", "DISHWARE_BOWL", "KITCHEN", "HOME"}, r"dinnerware|plate|bowl|place setting", r"warmer|cereal|food|storage"),
    ("Flatware Sets", {"FLATWARE", "KITCHEN"}, r"flatware|cutlery|silverware", r"tray|organizer|holder"),
    ("Place Mats", {"PLACEMAT", "KITCHEN", "HOME"}, r"placemat|place mat", None),
    ("Tablecloths", {"KITCHEN", "HOME"}, r"tablecloth|table cloth", None),
    ("Table Runners", {"KITCHEN", "HOME", "HOME_FURNITURE_AND_DECOR"}, r"table runner", None),
]


def first(listing, key, prefer="en_US"):
    vals = listing.get(key) or []
    if not vals:
        return ""
    for v in vals:
        if isinstance(v, dict) and v.get("language_tag") == prefer:
            return v.get("value") or ""
    v = vals[0]
    return (v.get("value") or "") if isinstance(v, dict) else str(v)


def listings(tar_path):
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            if m.name.endswith(".json.gz") and "listings" in m.name:
                with gzip.open(io.BytesIO(tar.extractfile(m).read()), "rt", encoding="utf-8") as f:
                    for line in f:
                        yield json.loads(line)
            if m.name.upper().startswith(("LICENSE", "ABO/LICENSE", "LISTINGS/LICENSE")) or "LICENSE" in m.name.upper():
                print("라이선스 파일:", m.name)


def our_category(listing):
    ptype = first(listing, "product_type")
    name = first(listing, "item_name")
    if re.search(EXCLUDE, name, re.I):
        return None
    for cat, types, need, avoid in RULES:
        if ptype in types and re.search(need, name, re.I) and not (avoid and re.search(avoid, name, re.I)):
            return cat
    return None


def korean_name(listing):
    for v in listing.get("item_name") or []:
        if isinstance(v, dict) and v.get("language_tag") == "ko_KR":
            return v.get("value") or ""
    return ""


def main():
    tar_path = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    ours = {r["item_id"] for r in csv.DictReader(PRODUCTS.open(encoding="utf-8"))}
    model = {k: set(p.read_text().split()) for k, p in MODEL_IDS.items() if p.exists()}

    total = 0
    ptype = Counter()
    by_cat = defaultdict(lambda: Counter())
    countries = Counter()
    langs = Counter()
    cands = []
    overlap = []   # 우리 카탈로그에도 있는 상품: ABO 사진으로 만든 벡터를 그 상품의 학습 벡터와 비교할 수 있다
    for l in listings(tar_path):
        total += 1
        ptype[first(l, "product_type")] += 1
        countries[l.get("country", "")] += 1
        for v in l.get("item_name") or []:
            if isinstance(v, dict):
                langs[v.get("language_tag", "")] += 1
        cat = our_category(l)
        if not cat:
            continue
        iid = l.get("item_id", "")
        c = by_cat[cat]
        c["all"] += 1
        c["with_image"] += bool(l.get("main_image_id"))
        c["with_ko"] += bool(korean_name(l))
        c["in_our_catalog"] += iid in ours
        for k, ids in model.items():
            c[f"in_model_{k}"] += iid in ids
        if iid in ours and l.get("main_image_id"):
            overlap.append({"item_id": iid, "category": cat, "name": first(l, "item_name"),
                            "brand": first(l, "brand"), "color": first(l, "color"), "style": first(l, "style"),
                            "product_type": first(l, "product_type"), "name_ko": korean_name(l),
                            "main_image_id": l.get("main_image_id"), "other_image_id": l.get("other_image_id") or [],
                            "country": l.get("country", "")})
        if iid not in ours and l.get("main_image_id"):
            cands.append({"item_id": iid, "category": cat, "name": first(l, "item_name"),
                          "brand": first(l, "brand"), "color": first(l, "color"), "style": first(l, "style"),
                          "product_type": first(l, "product_type"), "name_ko": korean_name(l), "main_image_id": l.get("main_image_id"),
                          "other_image_id": l.get("other_image_id") or [], "country": l.get("country", "")})

    lines = [f"ABO 상품 {total:,}개", "",
             "우리 품목에 해당하는 상품 (product_type + 상품명 규칙. 상품명은 en_US 우선)",
             f"  {'품목':22s}{'전체':>7s}{'사진있음':>9s}{'한글이름':>9s}{'우리카탈로그':>12s}" +
             "".join(f"{'모델_' + k:>12s}" for k in model)]
    for cat, *_ in RULES:
        c = by_cat.get(cat)
        if not c:
            continue
        lines.append(f"  {cat:22s}{c['all']:>7,}{c['with_image']:>9,}{c['with_ko']:>9,}{c['in_our_catalog']:>12,}" +
                     "".join(f"{c[f'in_model_{k}']:>12,}" for k in model))
    s = Counter()
    for c in by_cat.values():
        s.update(c)
    lines.append(f"  {'합계':22s}{s['all']:>7,}{s['with_image']:>9,}{s['with_ko']:>9,}{s['in_our_catalog']:>12,}" +
                 "".join(f"{s[f'in_model_{k}']:>12,}" for k in model))
    lines += ["", f"우리 데이터에 없고 사진이 있는 후보 {len(cands):,}개 → interim/abo/candidates.jsonl",
              "", "product_type 상위 40", *[f"  {k or '(없음)'}: {v:,}" for k, v in ptype.most_common(40)],
              "", "country 상위 10", *[f"  {k or '(없음)'}: {v:,}" for k, v in countries.most_common(10)],
              "", "상품명 언어 상위 15", *[f"  {k or '(없음)'}: {v:,}" for k, v in langs.most_common(15)]]
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text + "\n", encoding="utf-8")
    with (OUT / "candidates.jsonl").open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (OUT / "overlap.jsonl").open("w", encoding="utf-8") as f:
        for c in overlap:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(text)


if __name__ == "__main__":
    main()
