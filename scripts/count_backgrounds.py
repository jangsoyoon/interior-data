"""
상품 대표 사진 중 흰 배경이 아닌 사진(방 안 연출 사진 등)이 얼마나 되는지 센다.

판별: 사진 테두리(가장자리 4%) 픽셀 중 거의 흰색(RGB 모두 235 이상)인 비율이 90% 이상이면 흰 배경.
      Amazon 대표 사진은 흰 배경이 원칙이라, 테두리가 흰색이 아니면 연출 사진일 가능성이 높다.

출력
  화면: 전체·범위별 흰 배경 비율
  bg_check.html: 흰 배경이 아닌 사진 무작위 40장 (판별이 맞는지 눈으로 확인용)

실행 (interior-data 폴더에서):
    python scripts/count_backgrounds.py
    python -m http.server 8000  →  http://localhost:8000/bg_check.html
"""
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ITEMS_FILE = Path("interim/items_normalized.jsonl")
IMAGE_DIR = Path("images")
OUT_HTML = Path("bg_check.html")
BORDER = 0.04
WHITE_LEVEL = 235
WHITE_SHARE = 0.90


def border_white_share(path):
    img = np.asarray(Image.open(path).convert("RGB"))
    h, w, _ = img.shape
    bh, bw = max(1, int(h * BORDER)), max(1, int(w * BORDER))
    border = np.concatenate([
        img[:bh].reshape(-1, 3), img[-bh:].reshape(-1, 3),
        img[:, :bw].reshape(-1, 3), img[:, -bw:].reshape(-1, 3),
    ])
    return float((border >= WHITE_LEVEL).all(axis=1).mean())


def main():
    scope_of = {}
    with ITEMS_FILE.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            scope_of[it["item_id"]] = it["scope"]

    total, non_white = Counter(), Counter()
    non_white_ids = []
    for i, (iid, scope) in enumerate(scope_of.items(), 1):
        path = IMAGE_DIR / f"{iid}.jpg"
        if not path.exists():
            continue
        total[scope] += 1
        if border_white_share(path) < WHITE_SHARE:
            non_white[scope] += 1
            non_white_ids.append(iid)
        if i % 5000 == 0:
            print(f"... {i:,}장 확인")

    n, m = sum(total.values()), sum(non_white.values())
    print(f"\n전체 {n:,}장 중 흰 배경이 아닌 사진 {m:,}장 ({m / n * 100:.1f}%)")
    for scope in total:
        print(f"  {scope:<18} {non_white[scope]:>6,} / {total[scope]:>6,}  ({non_white[scope] / total[scope] * 100:.1f}%)")

    random.seed(1)
    sample = random.sample(non_white_ids, min(40, len(non_white_ids)))
    cards = "".join(f"<div><img src='images/{iid}.jpg'><p>{iid} · {scope_of[iid]}</p></div>" for iid in sample)
    OUT_HTML.write_text(
        "<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>흰 배경이 아닌 사진</title>"
        "<style>body{font-family:-apple-system,sans-serif;margin:20px}"
        ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}"
        "img{width:100%;height:160px;object-fit:contain;border:1px solid #ddd}p{font-size:11px;color:#666}</style>"
        f"</head><body><h2>흰 배경이 아닌 사진 (무작위 {len(sample)}장)</h2><div class='g'>{cards}</div></body></html>",
        encoding="utf-8")
    print(f"\n확인용 화면 → {OUT_HTML}")


if __name__ == "__main__":
    main()
