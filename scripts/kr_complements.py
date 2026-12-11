"""
조달청 상품에만 있는 새 품목(소파, 협탁 말고 거실장 등)의 "어울리는 조합" 품목 연결표를 만든다.

아마존 카탈로그 품목은 complements.csv(export_backend.py)에 연결표가 있지만, g2b_to_catalog.py 가 새로 만든
품목(Sofas, Accent Chairs …)은 없어서 상품 상세의 "어울리는 조합"이 에러가 났다.
연결 대상은 추천에 쓰는 아마존 품목만 고른다 (조달청 상품은 추천 후보가 아니라서).

실행 (interior-data 폴더에서):
    .venv/bin/python scripts/kr_complements.py
→ out/backend/complements_kr.csv. 백엔드 CatalogSeeder 가 complements.csv 와 함께 적재한다.
"""
import csv
from pathlib import Path

BASE = Path("out/backend/complements.csv")
OUT = Path("out/backend/complements_kr.csv")
CATALOG_KR = Path("out/backend/products_kr.csv")

# 기준 품목 → 같이 두면 좋은 품목 (앞에서부터 보여 준다). 쇼룸 구성(거실·침실·현관)을 기준으로 골랐다
KR_COMPLEMENTS = {
    "Sofas": ["Area Rugs", "Throw Pillow Covers", "Throws", "Wall Art", "Vases", "Wall Clocks"],
    "Accent Chairs": ["Throw Pillow Covers", "Throws", "Area Rugs", "Wall Art", "Artificial Plants"],
    "Coffee Tables": ["Area Rugs", "Vases", "Candleholders", "Artificial Plants", "Throw Pillow Covers"],
    "TV Stands": ["Wall Art", "Floating Shelves", "Area Rugs", "Picture Frames", "Artificial Plants", "Wall Clocks"],
    "Wardrobes": ["Wall Mirrors", "Dressers", "Nightstands", "Area Rugs", "Curtains"],
    "Mattresses": ["Comforter Sets", "Duvet Cover Sets", "Quilt Sets", "Throw Pillow Covers", "Nightstands"],
    "Shoe Cabinets": ["Wall Mirrors", "Wall Art", "Picture Frames", "Artificial Plants", "Area Rugs"],
    "Stools": ["Tables", "Desks", "Area Rugs", "Wall Art", "Wall Clocks"],
    "Ceiling Lights": ["Curtains", "Area Rugs", "Wall Art", "Wall Mirrors", "Artificial Plants"],
    "Pillows": ["Comforter Sets", "Duvet Cover Sets", "Quilt Sets", "Throws", "Throw Pillow Covers"],
}


def main():
    with BASE.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    anchors = {r["anchor_category"] for r in rows}
    known = anchors | {r["target_category"] for r in rows}

    kr_categories = set()
    if CATALOG_KR.exists():
        with CATALOG_KR.open(encoding="utf-8") as f:
            kr_categories = {r["category"] for r in csv.DictReader(f)}

    out, skipped = [], []
    for anchor, targets in KR_COMPLEMENTS.items():
        if anchor in anchors:
            skipped.append(f"{anchor}(이미 complements.csv 에 있음)")
            continue
        unknown = [t for t in targets if t not in known]
        if unknown:
            raise SystemExit(f"{anchor}: 추천 품목에 없는 대상 {unknown} — 이름을 확인해 주세요")
        out += [{"anchor_category": anchor, "target_category": t, "sort_order": i} for i, t in enumerate(targets)]

    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["anchor_category", "target_category", "sort_order"])
        w.writeheader()
        w.writerows(out)

    missing = sorted(c for c in kr_categories if c not in anchors and c not in KR_COMPLEMENTS)
    print(f"품목 연결 {len(out)}건 ({len(KR_COMPLEMENTS) - len(skipped)}개 품목) → {OUT}")
    if skipped:
        print("건너뜀:", ", ".join(skipped))
    print("연결표가 없는 조달청 품목:", ", ".join(missing) if missing else "없음")


if __name__ == "__main__":
    main()
