"""
상품 이미지를 CLIP 벡터(임베딩)로 바꿔 저장한다.

이 벡터로 할 수 있는 것
  - 상품 ↔ 상품의 시각적 유사도 (기준 식탁과 후보 의자가 실제로 비슷한 느낌인가)
  - 핀터레스트 사진 ↔ 상품 (원하는 분위기와 비슷한 상품)
  - 방 사진 ↔ 상품 (내 공간과 어울리는 색감·질감)
  모두 같은 모델로 벡터를 만들고 코사인 유사도로 비교하면 된다.

출력
  interim/image_emb.npy        (상품 수 × 512) float16, 정규화된 벡터
  interim/image_emb_ids.json   각 행이 어떤 상품인지 (순서 그대로)

실행 (interior-data 폴더에서, 태깅이 끝난 뒤 권장 — 동시에 돌리면 GPU를 나눠 써서 둘 다 느려짐):
    pip install torch open_clip_torch
    python -u scripts/embed_images.py
    python -u scripts/embed_images.py --items interim/room/items_normalized.jsonl --out-prefix interim/room/image_emb
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import open_clip
from PIL import Image

ITEMS_FILE = Path("interim/items_normalized.jsonl")
IMAGE_DIR = Path("images")
OUT_EMB = Path("interim/image_emb.npy")
OUT_IDS = Path("interim/image_emb_ids.json")

MODEL_NAME = "ViT-B-16"
PRETRAINED = "laion2b_s34b_b88k"
BATCH_SIZE = 64


def main():
    global ITEMS_FILE, OUT_EMB, OUT_IDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", default=str(ITEMS_FILE))
    parser.add_argument("--out-prefix", default=None, help="예: interim/room/image_emb → image_emb.npy, image_emb_ids.json")
    args = parser.parse_args()
    ITEMS_FILE = Path(args.items)
    if args.out_prefix:
        OUT_EMB = Path(args.out_prefix + ".npy")
        OUT_IDS = Path(args.out_prefix + "_ids.json")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"장치: {device} / 모델: {MODEL_NAME} ({PRETRAINED})")

    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model = model.to(device).eval()

    # ① 이미지가 있는 상품 목록
    ids = []
    with ITEMS_FILE.open(encoding="utf-8") as f:
        for line in f:
            iid = json.loads(line)["item_id"]
            if (IMAGE_DIR / f"{iid}.jpg").exists():
                ids.append(iid)
    print(f"이미지가 있는 상품: {len(ids):,}개")

    # ② 배치로 벡터 만들기
    vectors = []
    started = time.time()
    with torch.no_grad():
        for start in range(0, len(ids), BATCH_SIZE):
            batch_ids = ids[start:start + BATCH_SIZE]
            images = torch.stack([
                preprocess(Image.open(IMAGE_DIR / f"{iid}.jpg").convert("RGB")) for iid in batch_ids
            ]).to(device)
            emb = model.encode_image(images)
            emb = emb / emb.norm(dim=-1, keepdim=True)   # 정규화 → 내적이 곧 코사인 유사도
            vectors.append(emb.cpu().numpy().astype(np.float16))

            done = start + len(batch_ids)
            if (start // BATCH_SIZE) % 20 == 0 or done == len(ids):
                elapsed = time.time() - started
                print(f"[{done:,}/{len(ids):,}] {elapsed / 60:.1f}분 경과")

    matrix = np.concatenate(vectors)
    np.save(OUT_EMB, matrix)
    OUT_IDS.write_text(json.dumps(ids), encoding="utf-8")
    print(f"\n완료: {matrix.shape} → {OUT_EMB}, {OUT_IDS}")

    # ③ 간단한 확인: 무작위 상품 3개의 시각적으로 가장 비슷한 상품
    rng = np.random.default_rng(7)
    sims_all = matrix.astype(np.float32)
    for q in rng.choice(len(ids), size=3, replace=False):
        sims = sims_all @ sims_all[q]
        nearest = [int(i) for i in np.argsort(-sims)[1:6]]
        print(f"\n기준 {ids[q]} → 비슷한 이미지: " + ", ".join(f"{ids[i]}({sims[i]:.2f})" for i in nearest))


if __name__ == "__main__":
    main()
