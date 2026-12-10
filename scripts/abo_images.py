"""
ABO 후보 상품(interim/abo/candidates.jsonl)의 대표 사진만 받는다. 전체 사진 묶음(110GB)을 받지 않으려고
images/metadata/images.csv.gz 로 image_id → 경로를 찾아 원본 사진을 한 장씩 받는다.

라이선스: CC BY 4.0 (abo-listings.tar 의 LICENSE-CC-BY-4.0.txt). 화면에 쓸 때는 출처를 표시한다:
  "상품 정보·사진: Amazon Berkeley Objects (CC BY 4.0)"

실행 (interior-data 폴더, 맥):
    .venv/bin/python scripts/abo_images.py                      # 기본: 다이닝 품목만
    .venv/bin/python scripts/abo_images.py --groups dining,room # 방 가구까지
    .venv/bin/python scripts/abo_images.py --limit 20           # 먼저 몇 장만 시험
    .venv/bin/python scripts/abo_images.py --source overlap --groups dining   # 우리 데이터에도 있는 상품 (평가용)
출력: interim/abo/images/{item_id}.jpg (긴 변 1024px), interim/abo/images.jsonl (받은 목록)
"""
import argparse
import csv
import gzip
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://amazon-berkeley-objects.s3.amazonaws.com"
OUT = Path("interim/abo")
GROUPS = {
    "dining": {"Tables", "Chairs", "Table Benches", "Buffets & Sideboards", "Dinnerware", "Flatware Sets",
               "Place Mats", "Tablecloths"},
    "room": {"Beds", "Nightstands", "Dressers", "Vanities", "Desks", "Desk Chairs", "Bookcases"},
    "decor": {"Area Rugs", "Curtains", "Wall Mirrors", "Wall Clocks", "Desk Clocks", "Wall Art", "Picture Frames",
              "Vases", "Candleholders", "Artificial Plants", "Floating Shelves"},
    "bedding": {"Throw Pillow Covers", "Throws", "Comforter Sets", "Duvet Cover Sets", "Quilt Sets"},
}


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def image_paths():
    cache = OUT / "images.csv.gz"
    if not cache.exists():
        cache.write_bytes(fetch(f"{BASE}/images/metadata/images.csv.gz"))
    with gzip.open(cache, "rt", encoding="utf-8") as f:
        return {r["image_id"]: r["path"] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="dining")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--source", choices=["candidates", "overlap"], default="candidates",
                    help="overlap = 우리 데이터에도 있는 상품 (사진 출처 비교 평가용)")
    a = ap.parse_args()
    from PIL import Image

    want = set().union(*(GROUPS[g] for g in a.groups.split(",")))
    cands = [json.loads(l) for l in (OUT / f"{a.source}.jsonl").open(encoding="utf-8")]
    cands = [c for c in cands if c["category"] in want][: a.limit]
    paths = image_paths()
    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    def one(c):
        dst = img_dir / f"{c['item_id']}.jpg"
        if dst.exists():
            return c, "있음"
        path = paths.get(c["main_image_id"])
        if not path:
            return c, "경로 없음"
        try:
            im = Image.open(io.BytesIO(fetch(f"{BASE}/images/original/{path}"))).convert("RGB")
            im.thumbnail((1024, 1024))
            im.save(dst, "JPEG", quality=90)
            return c, "받음"
        except Exception as e:  # noqa: BLE001
            return c, f"실패 {str(e)[:80]}"

    done = []
    with ThreadPoolExecutor(8) as ex:
        for k, (c, status) in enumerate(ex.map(one, cands), 1):
            if status in ("받음", "있음"):
                done.append(c)
            elif k <= 5 or k % 200 == 0:
                print(c["item_id"], status, flush=True)
            if k % 200 == 0:
                print(f"... {k}/{len(cands)}", flush=True)
    with (OUT / ("images.jsonl" if a.source == "candidates" else "images_overlap.jsonl")).open("w", encoding="utf-8") as f:
        for c in done:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"대상 {len(cands)}, 사진 있음 {len(done)} → {img_dir}")


if __name__ == "__main__":
    main()
