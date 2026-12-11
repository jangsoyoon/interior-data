"""
상품 상세 "리뷰" 목록용 데이터 내보내기: 학습 데이터(아마존 리뷰)의 리뷰를 상품별로.

출력: out/backend/reviews/product_reviews.csv
  item_id, user_id, rating, title, body, reviewed_at(초)
  - 서비스 카탈로그(out/backend/products.csv)에 있는 상품만
  - 같은 (사람, 상품) 은 하나만 (다이닝·방 데이터에 같은 리뷰가 겹쳐 있을 수 있다)
  - 제목 120자, 본문 1,500자까지 (넘으면 자르고 … 를 붙인다)
서버는 interior.reviews.file 로 이 파일을 product_review 테이블에 적재한다 (같은 줄 수면 다시 적재하지 않는다).

리뷰는 Amazon Reviews 2023 (McAuley Lab) 연구용 데이터다. 학습한 데이터를 시연에서 보여 주는 용도이고,
실제 출시에서는 우리 서비스 구매자의 리뷰로 바꿔야 한다.

실행 (interior-data 폴더에서):
    python3 scripts/export_product_reviews.py
"""
import csv
import json
from pathlib import Path

SOURCES = [Path("interim/interactions_final.jsonl"), Path("interim/room_mu3/interactions_final.jsonl")]
PRODUCTS = Path("out/backend/products.csv")
OUT = Path("out/backend/reviews/product_reviews.csv")
TITLE_MAX = 120
BODY_MAX = 1500


def clip(text, n):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def main():
    with PRODUCTS.open(encoding="utf-8") as f:
        catalog = {r["item_id"] for r in csv.DictReader(f)}

    seen = set()
    rows = 0
    skipped = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["item_id", "user_id", "rating", "title", "body", "reviewed_at"])
        for src in SOURCES:
            for line in src.open(encoding="utf-8"):
                r = json.loads(line)
                key = (r["user_id"], r["item_id"])
                if r["item_id"] not in catalog or key in seen:
                    skipped += 1
                    continue
                seen.add(key)
                body = clip(r.get("review"), BODY_MAX)
                if not body:
                    skipped += 1
                    continue
                rating = r.get("rating")
                w.writerow([
                    r["item_id"],
                    r["user_id"],
                    "" if rating is None else rating,
                    clip(r.get("title"), TITLE_MAX),
                    body,
                    int(r["timestamp"]) // 1000,
                ])
                rows += 1
    items = len({i for _, i in seen})
    print(f"→ {OUT} 리뷰 {rows:,}개 · 상품 {items:,}개 (뺀 것 {skipped:,}: 카탈로그 밖·중복·빈 본문)")


if __name__ == "__main__":
    main()
