"""
태깅과 별개로 상품 이미지를 미리 받아 둔다.
태깅 스크립트(tag_vision.py)는 이미지가 이미 있으면 다운로드를 건너뛰므로 그만큼 빨라진다.

- 여러 개를 동시에 받는다 (스레드 8개)
- 이미 받은 이미지는 건너뛴다 (다시 실행해도 안전)
- 임시 파일에 저장한 뒤 이름을 바꿔서, 태깅 쪽이 반쯤 저장된 파일을 읽지 않게 한다

실행 (interior-data 폴더에서, 태깅과 다른 터미널에서):
    python -u scripts/prefetch_images.py
    python -u scripts/prefetch_images.py --items interim/room/items_normalized.jsonl   # 방 꾸미기
"""
import argparse
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

ITEMS_FILE = Path("interim/items_normalized.jsonl")
IMAGE_DIR = Path("images")
WORKERS = 8


def fetch(item):
    path = IMAGE_DIR / f"{item['item_id']}.jpg"
    if path.exists():
        return "skip"
    resp = requests.get(item["image_url"], timeout=20)
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    img.thumbnail((512, 512))
    tmp_path = path.with_suffix(".jpg.tmp")
    img.save(tmp_path, "JPEG", quality=90)
    os.replace(tmp_path, path)  # 저장이 끝난 뒤 한 번에 이름 변경 (원자적)
    return "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", default=str(ITEMS_FILE), help="상품 파일 (기본: 다이닝)")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    IMAGE_DIR.mkdir(exist_ok=True)
    items = []
    with Path(args.items).open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("image_url") and not (IMAGE_DIR / f"{item['item_id']}.jpg").exists():
                items.append(item)
    print(f"받을 이미지: {len(items):,}개")

    counts = {"ok": 0, "skip": 0, "fail": 0}
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, item) for item in items]
        for idx, future in enumerate(as_completed(futures), 1):
            try:
                counts[future.result()] += 1
            except Exception:
                counts["fail"] += 1
            if idx % 1000 == 0 or idx == len(items):
                elapsed = time.time() - started
                print(f"[{idx:,}/{len(items):,}] 성공 {counts['ok']:,} / 실패 {counts['fail']:,} | {elapsed / 60:.1f}분 경과")

    print(f"\n완료: {counts}")


if __name__ == "__main__":
    main()
