"""
다이닝(v2)과 방 꾸미기를 합친 v3 입력 파일을 interim/v3/ 에 만든다.
build_kg.py · export_backend.py 는 DATA_DIR=interim/v3 로 이 폴더를 읽는다.

만드는 파일
  items_normalized.jsonl    다이닝 상품 + 방 꾸미기 카탈로그
  vision_tags.jsonl         다이닝 Claude 재태깅(interim/vision_tags_claude.jsonl) + 방 꾸미기 Claude 태깅
  off_category.json         Claude 가 "그 품목이 아니다"라고 본 방 꾸미기 상품 (추천 후보에서만 제외)
  interactions_final.jsonl  다이닝 상호작용 + 방 꾸미기 k-core 상호작용 (SPiKE 학습용)
  popularity.json           상품별 리뷰 수 (다이닝: 최종 상호작용, 방 꾸미기: 카탈로그 상품의 전체 리뷰)
  item_names.json           짧은 상품명 (다이닝: fix_names.py 결과, 방 꾸미기: Claude 태깅 때 받은 이름)
  image_emb.npy / _ids.json 두 임베딩을 이어 붙임 (같은 CLIP 모델)

실행 (interior-data 폴더에서, 방 꾸미기 태깅·임베딩이 끝난 뒤):
    .venv/bin/python scripts/build_v3.py
    .venv/bin/python scripts/build_v3.py --dining-only   # 다이닝만 → interim/v3_dining (재평가용)
    DATA_DIR=interim/v3 .venv/bin/python scripts/build_kg.py --all-items --include-uninteracted \\
        --names interim/v3/item_names.json --out-dir out/interior_v3/raw
    DATA_DIR=interim/v3 KG_DIR=out/interior_v3/raw .venv/bin/python scripts/export_backend.py
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

DINING = Path("interim")
ROOM = Path("interim/room")
OUT = Path("interim/v3")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows):
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dining-only", action="store_true",
                        help="다이닝만 (Claude 재태깅 평가용) → interim/v3_dining/")
    parser.add_argument("--room-only", action="store_true",
                        help="방 꾸미기만 (SPiKE 방 꾸미기 v1 데이터셋용) → interim/v3_room/")
    args = parser.parse_args()
    assert not (args.dining_only and args.room_only)
    out = Path("interim/v3_dining") if args.dining_only else Path("interim/v3_room") if args.room_only else OUT
    out.mkdir(parents=True, exist_ok=True)

    # ① 다이닝 태그: Claude 재태깅 결과만 쓴다 (Qwen 태그·가구 재태깅 덮어쓰기는 v3 에서 쓰지 않음)
    dining_items = [] if args.room_only else list(read_jsonl(DINING / "items_normalized.jsonl"))
    tags = {} if args.room_only else {t["item_id"]: t for t in read_jsonl(DINING / "vision_tags_claude.jsonl")}
    missing = [it["item_id"] for it in dining_items if it["item_id"] not in tags]
    if missing:
        raise SystemExit(f"다이닝 Claude 태그가 없는 상품이 {len(missing):,}개 있습니다 (예: {missing[:3]}). "
                         "tag_vision_claude.py --dataset dining collect / submit 을 먼저 끝내 주세요.")

    room_items, room_tags, off_category = [], {}, set()
    if not args.dining_only:
        room_items = list(read_jsonl(ROOM / "items_normalized.jsonl"))
        room_tags = {t["item_id"]: t for t in read_jsonl(ROOM / "vision_tags.jsonl")}
        # ② Claude 가 "그 품목이 아니다"라고 본 상품 (예: 벽 장식으로 올라온 종이 테이프, 주방 형광등)
        #    지식그래프에는 남기고(상호작용이 있으면 SPiKE 학습에 쓸모 있음), 추천 후보에서만 뺀다
        #    → export_backend.py 가 off_category.json 을 읽어 recommendable=false
        off_category = {i for i, t in room_tags.items() if t.get("in_category") is False}
        overlap = {i["item_id"] for i in dining_items} & {i["item_id"] for i in room_items}
        assert not overlap, f"다이닝과 방 꾸미기에 같은 상품이 있습니다: {list(overlap)[:5]}"
        tags.update(room_tags)
    (out / "off_category.json").write_text(json.dumps(sorted(off_category)), encoding="utf-8")

    n_items = write_jsonl(out / "items_normalized.jsonl", dining_items + room_items)
    n_tags = write_jsonl(out / "vision_tags.jsonl", tags.values())

    # ③ 상호작용과 인기도
    dining_inter = [] if args.room_only else list(read_jsonl(DINING / "interactions_final.jsonl"))
    room_inter = [] if args.dining_only else list(read_jsonl(ROOM / "interactions_final.jsonl"))
    n_inter = write_jsonl(out / "interactions_final.jsonl", dining_inter + room_inter)
    popularity = Counter(r["item_id"] for r in dining_inter)
    if not args.dining_only:
        popularity.update(r["item_id"] for r in read_jsonl(ROOM / "interactions_all.jsonl"))
    (out / "popularity.json").write_text(json.dumps(popularity), encoding="utf-8")

    # ④ 상품명
    names = {} if args.room_only else json.loads((DINING / "item_names.json").read_text(encoding="utf-8"))
    n_room_names = 0
    for iid, t in room_tags.items():
        name = (t.get("name") or "").strip()
        if 3 <= len(name) <= 80:
            names[iid] = name
            n_room_names += 1
    (out / "item_names.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")

    # ⑤ 이미지 임베딩
    if args.room_only:
        emb = np.load(ROOM / "image_emb.npy")
        ids = json.loads((ROOM / "image_emb_ids.json").read_text())
    else:
        emb = np.load(DINING / "image_emb.npy")
        ids = json.loads((DINING / "image_emb_ids.json").read_text())
    if not args.dining_only and not args.room_only:
        emb_r = np.load(ROOM / "image_emb.npy")
        ids_r = json.loads((ROOM / "image_emb_ids.json").read_text())
        assert emb.shape[1] == emb_r.shape[1], "임베딩 차원이 다릅니다 (같은 CLIP 모델인지 확인)"
        emb, ids = np.concatenate([emb, emb_r]), ids + ids_r
    np.save(out / "image_emb.npy", emb)
    (out / "image_emb_ids.json").write_text(json.dumps(ids), encoding="utf-8")

    print(f"상품 {n_items:,} (다이닝 {len(dining_items):,} + 방 꾸미기 {len(room_items):,})")
    print(f"  품목이 아니라고 본 방 꾸미기 상품 {len(off_category):,}개: 지식그래프에는 남기고 추천 후보에서 제외")
    print(f"태깅 {n_tags:,} (다이닝 Claude {len(dining_items):,} + 방 꾸미기 {len(room_tags):,})")
    print(f"상호작용 {n_inter:,} (다이닝 {len(dining_inter):,} + 방 꾸미기 {len(room_inter):,})")
    print(f"상품명: 방 꾸미기 Claude 이름 {n_room_names:,}개 사용")
    print(f"임베딩 {len(ids):,}개 → {out}")


if __name__ == "__main__":
    main()
