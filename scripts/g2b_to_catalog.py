"""
조달청 나라장터쇼핑몰 품목(interim/g2b/items.jsonl) → 서비스 카탈로그 행 (out/backend/products_kr.csv).
열은 products.csv 와 같다. 서버 CatalogSeeder 가 products.csv 와 함께 읽는다.

하는 일
  1. 집에 들일 만한 품명만 남긴다 (KEEP). 도로조명·실험대·교탁·로커처럼 기관 전용은 뺀다
  2. 품명 → 우리 품목(category)·범위(scope). 라운지용의자는 1인용이면 1인 의자, 2인 이상이면 소파
  3. 규격(prdctSpecNm)에서 크기(mm)·인용·단수·어린이용을 읽는다 ("책상, 청진기업, CJC-OT2211, 2200×1102×720mm, 1인용")
  4. 같은 사진·같은 (제조사, 모델) 은 하나만. 한 제조사가 한 품목을 채우지 않게 (품목, 제조사)마다 최대 --per-maker 개,
     가격대가 고르게 남도록 가격 순으로 고르게 뽑는다
  5. 가격대(price_tier)는 품목 안 가격 4분위로 (BUDGET / MID_RANGE / PREMIUM / LUXURY)

스타일·색·재질은 공공데이터에 없어서 비워 둔다 → recommendable=false (쇼핑·검색에는 나오고, 방 추천 후보에는 아직 안 들어간다).
사진으로 속성을 붙이는 다음 단계를 거치면 true 로 바꾼다.

사진은 조달청 쇼핑몰 주소를 그대로 쓴다 (내려받지 않는다). 사진 저작권은 공급업체에 있을 수 있어 상세 화면에 출처를 적는다.

실행 (interior-data 폴더에서):
    python3 scripts/g2b_to_catalog.py
    python3 scripts/g2b_to_catalog.py --per-maker 40
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path("interim/g2b/items.jsonl")
OUT = Path("out/backend/products_kr.csv")
HEADER = ["item_id", "name", "title", "category", "scope", "image_url", "review_count", "average_rating", "rating_number",
          "recommendable", "audience", "styles", "finishes", "color_names", "color_bases", "materials", "price_tier",
          "brand", "attributes", "price_usd", "price_krw", "price_estimated"]

# 품명 → (category, scope, 화면용 한국어 품명). category 가 None 이면 규격을 보고 정한다
KEEP = {
    "침대": ("Beds", "bedroom_furniture", "침대"),
    "매트리스": ("Mattresses", "bedroom_furniture", "매트리스"),
    "장롱": ("Wardrobes", "bedroom_furniture", "옷장"),
    "소파": ("Sofas", "living_room_furniture", "소파"),
    "라운지용의자": (None, "living_room_furniture", "라운지 체어"),
    "응접탁자": ("Coffee Tables", "living_room_furniture", "거실 테이블"),
    "텔레비전보관장및받침대": ("TV Stands", "living_room_furniture", "TV 거실장"),
    "식탁": ("Tables", "dining_furniture", "식탁"),
    "스툴의자": ("Stools", "dining_furniture", "스툴"),
    "접이식의자": ("Chairs", "dining_furniture", "접이식 의자"),
    "책장": ("Bookcases", "office_furniture", "책장"),
    "책상": ("Desks", "office_furniture", "책상"),
    "컴퓨터책상": ("Desks", "office_furniture", "컴퓨터 책상"),
    "보조책상": ("Desks", "office_furniture", "보조 책상"),
    "작업용의자": ("Desk Chairs", "office_furniture", "의자"),
    "신발장": ("Shoe Cabinets", "storage_furniture", "신발장"),
    "커튼": ("Curtains", "decor", "커튼"),
    "이불": ("Comforter Sets", "bedding", "이불"),
    "담요": ("Throws", "bedding", "담요"),
    "베개": ("Pillows", "bedding", "베개"),
    "LED실내조명등": ("Ceiling Lights", "lighting", "LED 조명"),
}
# 집 책상으로 보기 어려운 크기 (교실·사무실용 큰 책상)
DESK_MAX_WIDTH = 1800
TIERS = ["BUDGET", "MID_RANGE", "PREMIUM", "LUXURY"]

DIMS = re.compile(r"(?:Φ\s*)?(\d{2,5})(?:~\d+)?\s*[×xX*]\s*(\d{2,5})(?:~\d+)?(?:\s*[×xX*]\s*(\d{2,5})(?:~\d+)?)?\s*mm")
SEATS = re.compile(r"(\d+)\s*인용")
SHELVES = re.compile(r"(\d+)\s*단")
WATT = re.compile(r"(\d+)\s*W\b")


def clean_maker(raw):
    return re.sub(r"\(주문자상표부착\)\s*", "", raw or "").strip() or None


def parse_spec(spec):
    """'책상, 청진기업, CJC-OT2211, 2200×1102×720mm, 1인용' → model, dims, seats, shelves, kids, extra"""
    parts = [p.strip() for p in (spec or "").split(",")]
    model = parts[2] if len(parts) > 2 else None
    rest = ", ".join(parts[3:])
    m = DIMS.search(rest)
    dims = [int(x) for x in m.groups() if x] if m else []
    seats = SEATS.search(rest)
    shelves = SHELVES.search(rest)
    watt = WATT.search(rest)
    return {
        "model": model,
        "dims": dims,
        "seats": int(seats.group(1)) if seats else None,
        "shelves": int(shelves.group(1)) if shelves else None,
        "watt": int(watt.group(1)) if watt else None,
        "kids": "어린이용" in rest,
    }


def category_of(name, spec):
    category, scope, label = KEEP[name]
    if category is None:  # 라운지용의자
        if (spec["seats"] or 1) >= 2:
            return "Sofas", scope, "소파"
        return "Accent Chairs", scope, label
    return category, scope, label


def title_of(label, maker, spec):
    bits = []
    if spec["seats"]:
        bits.append(f"{spec['seats']}인용")
    if spec["shelves"]:
        bits.append(f"{spec['shelves']}단")
    bits.append(label)
    name = " ".join(bits)
    if spec["model"]:
        name += f" {spec['model']}"
    if spec["dims"]:
        name += " (" + "×".join(map(str, spec["dims"])) + "mm)"
    if spec["watt"]:
        name += f" {spec['watt']}W"
    title = f"{maker or ''} {name}".strip()
    return name, title


def keep_item(category, spec):
    if category == "Desks" and spec["dims"] and spec["dims"][0] > DESK_MAX_WIDTH:
        return False
    if category == "Ceiling Lights" and spec["watt"] and spec["watt"] > 60:
        return False
    return True


def spread(items, n):
    """가격 순으로 늘어놓고 고르게 n개 (싼 것만·비싼 것만 남지 않게)"""
    if len(items) <= n:
        return items
    items = sorted(items, key=lambda r: r["price"])
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def tier_of(price, cuts):
    for i, cut in enumerate(cuts):
        if price <= cut:
            return TIERS[i]
    return TIERS[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-maker", type=int, default=25, help="(품목, 제조사)마다 최대 몇 개")
    args = ap.parse_args()

    seen_img, seen_model = set(), set()
    dropped = Counter()
    groups = defaultdict(list)
    for line in SRC.open(encoding="utf-8"):
        r = json.loads(line)
        name = r.get("prdctClsfcNoNm")
        if name not in KEEP:
            dropped["집 품목 아님"] += 1
            continue
        price = int(r.get("cntrctPrceAmt") or 0)
        img = r.get("prdctImgUrl")
        if not img or price <= 0:
            dropped["사진·가격 없음"] += 1
            continue
        spec = parse_spec(r.get("prdctSpecNm"))
        maker = clean_maker(r.get("prdctMakrNm"))
        category, scope, label = category_of(name, spec)
        if not keep_item(category, spec):
            dropped["집에 안 맞는 크기·용량"] += 1
            continue
        key = (maker, spec["model"])
        if img in seen_img or (spec["model"] and key in seen_model):
            dropped["같은 사진·모델"] += 1
            continue
        seen_img.add(img)
        seen_model.add(key)
        groups[(category, maker)].append({"raw": r, "spec": spec, "maker": maker, "category": category,
                                          "scope": scope, "label": label, "price": price, "img": img})

    chosen = []
    for (category, maker), items in groups.items():
        picked = spread(items, args.per_maker)
        dropped["제조사 상한"] += len(items) - len(picked)
        chosen.extend(picked)

    # 품목 안 가격 4분위
    prices = defaultdict(list)
    for c in chosen:
        prices[c["category"]].append(c["price"])
    cuts = {}
    for category, ps in prices.items():
        ps.sort()
        cuts[category] = [ps[int(len(ps) * q / 4) - 1] if len(ps) >= 4 else ps[-1] for q in (1, 2, 3)]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    by_category = Counter()
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for c in sorted(chosen, key=lambda c: (c["category"], c["maker"] or "", c["price"])):
            r, spec = c["raw"], c["spec"]
            name, title = title_of(c["label"], c["maker"], spec)
            tier = tier_of(c["price"], cuts[c["category"]])
            attributes = {
                "styles": [], "finishes": [], "colors": [], "materials": [], "priceTier": tier, "brand": c["maker"],
                "source": "g2b", "dimensionsMm": spec["dims"] or None, "seats": spec["seats"],
                "shelves": spec["shelves"], "procurementId": r["prdctIdntNo"], "origin": r.get("prdctOrgplceNm"),
            }
            attributes = {k: v for k, v in attributes.items() if v not in (None, [])} | {
                "styles": [], "finishes": [], "colors": [], "materials": []}
            w.writerow([
                f"KR{r['prdctIdntNo']}", name, title, c["category"], c["scope"], c["img"], 0, "", "",
                "false", "KIDS" if spec["kids"] else "ADULT", "", "", "", "", "", tier, c["maker"] or "",
                json.dumps(attributes, ensure_ascii=False), "", c["price"], "false",
            ])
            by_category[c["category"]] += 1

    print(f"→ {OUT} ({len(chosen):,}개)")
    for category, n in by_category.most_common():
        ps = sorted(prices[category])
        print(f"  {category:16} {n:5,}개  가격 중앙값 {ps[len(ps) // 2]:>10,}원  (제조사 {sum(1 for k in groups if k[0] == category)}곳)")
    print("뺀 것:", ", ".join(f"{k} {v:,}" for k, v in dropped.most_common()))


if __name__ == "__main__":
    main()
