"""
상품 가격 채우기 (쇼핑·테스트 결제 시연용). out/backend/products.csv 에 가격 칸을 더한다.

  price_usd        아마존 원본 가격 (메타데이터 price). 없으면 빈칸
  price_krw        화면·결제에 쓰는 원화 가격 = price_usd × USD_KRW, 100원 단위 반올림
                   원본 가격이 없으면 같은 품목의 가격 있는 상품 중앙값(없으면 같은 scope, 그것도 없으면 전체)으로 정한다
  price_estimated  true = 원본 가격이 없어 품목 중앙값으로 정한 "예상가" (화면에 예상가로 표시)

가격대(price_tier)는 바꾸지 않는다 (추천 점수가 쓰는 값이라 원본 가격 있는 상품만 그대로 둔다).
실제 판매가 아니라 시연용이다: 아마존 미국 가격을 고정 환율로 바꾼 값이고, 테스트 결제(토스페이먼츠 테스트 모드)에만 쓴다.

실행 (interior-data 폴더에서):
    python3 scripts/product_prices.py            # 확인만 (몇 개에 원본 가격이 있는지, 품목별 중앙값)
    python3 scripts/product_prices.py --write    # out/backend/products.csv 에 칸을 더한다 (원본은 out/backend_before_price/ 로 복사)
"""
import argparse
import csv
import json
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

BACKEND = Path("out/backend")
BACKUP = Path("out/backend_before_price")
META_FILES = (
    Path("interim/v3/items_normalized.jsonl"),
    Path("interim/items_final.jsonl"),
    Path("interim/room_mu3/items_final.jsonl"),
)
USD_KRW = 1400  # 시연용 고정 환율
NEW_COLUMNS = ("price_usd", "price_krw", "price_estimated")


def load_prices():
    prices = {}
    for path in META_FILES:
        if not path.exists():
            print(f"  (없음: {path})")
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                it = json.loads(line)
                p = it.get("price")
                if isinstance(p, (int, float)) and p > 0 and it["item_id"] not in prices:
                    prices[it["item_id"]] = float(p)
    return prices


def to_krw(usd):
    return int(round(usd * USD_KRW, -2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    src = BACKEND / "products.csv"
    with src.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = [h for h in reader.fieldnames if h not in NEW_COLUMNS]  # 다시 돌려도 칸이 겹치지 않게
        rows = list(reader)

    prices = load_prices()
    by_cat, by_scope = defaultdict(list), defaultdict(list)
    for r in rows:
        p = prices.get(r["item_id"])
        if p:
            by_cat[r["category"]].append(p)
            by_scope[r["scope"]].append(p)
    overall = statistics.median([p for v in by_cat.values() for p in v])

    def estimate(r):
        for pool in (by_cat.get(r["category"]), by_scope.get(r["scope"])):
            if pool and len(pool) >= 5:
                return statistics.median(pool)
        return overall

    n_real = 0
    fallback = defaultdict(int)
    for r in rows:
        p = prices.get(r["item_id"])
        if p:
            n_real += 1
            r["price_usd"], r["price_krw"], r["price_estimated"] = f"{p:.2f}", to_krw(p), "false"
        else:
            if not (by_cat.get(r["category"]) and len(by_cat[r["category"]]) >= 5):
                fallback[r["category"]] += 1
            r["price_usd"], r["price_krw"], r["price_estimated"] = "", to_krw(estimate(r)), "true"

    print(f"상품 {len(rows):,}개 중 원본 가격 {n_real:,}개 ({n_real / len(rows):.0%}), 예상가 {len(rows) - n_real:,}개")
    print(f"환율 {USD_KRW}원/달러, 전체 중앙값 ${overall:.2f} → {to_krw(overall):,}원")
    print("품목별 (가격 있는 상품 수, 중앙값):")
    for c in sorted(by_cat, key=lambda c: -len(by_cat[c]))[:25]:
        print(f"  {c:28s} {len(by_cat[c]):6,d}  ${statistics.median(by_cat[c]):8.2f}  {to_krw(statistics.median(by_cat[c])):>10,d}원")
    if fallback:
        print("품목에 가격 있는 상품이 5개 미만이라 scope/전체 중앙값을 쓴 품목:", dict(fallback))

    if not args.write:
        print("\n확인만 했습니다. 쓰려면 --write")
        return
    BACKUP.mkdir(parents=True, exist_ok=True)
    if not (BACKUP / "products.csv").exists():
        shutil.copy2(src, BACKUP / "products.csv")
    tmp = BACKEND / "products.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header + list(NEW_COLUMNS))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(src)
    print(f"\n→ {src} 에 {', '.join(NEW_COLUMNS)} 를 더했습니다 (원본: {BACKUP / 'products.csv'})")


if __name__ == "__main__":
    main()
