"""
중간 평가용 「텍스트 프로필」 벡터: 상품명 + 카테고리 + 태그로 짧은 문장을 만들고 SimCSE 로 임베딩한다.
SPiKE 가 상품 프로필 문장을 임베딩할 때 쓴 인코더(simcse-roberta-large)와 같은 계열이다.
(팀원 학습에 쓴 Claude 프로필 문장은 로컬에 없어서, 같은 지식그래프 태그로 만든 템플릿 문장으로 대신한다)

대상: 다이닝 v3 상품 전체 + 방 꾸미기 v1 상품(k-core) + 침실·책상 평가 과제 후보 (k-core 밖 상품 포함)
태그 출처: out/backend/products.csv (서비스와 같은 태그)

출력
  interim/v4eval/text_emb.npy (float16, 정규화) / text_emb_ids.json / text_profiles.jsonl (문장 확인용)

실행 (interior-data 폴더에서):
    .venv/bin/python -u scripts/build_text_profiles.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

MODEL = "princeton-nlp/sup-simcse-roberta-large"
OUT = Path("interim/v4eval")
BATCH = 64


def item_text(r):
    parts = [f"{r['name']}.", f"Category: {r['category']}."]
    for label, key in (("Style", "styles"), ("Material", "materials"), ("Color", "color_bases"), ("Finish", "finishes")):
        if r[key]:
            parts.append(f"{label}: {', '.join(dict.fromkeys(r[key].split('|')))}.")
    return " ".join(parts)


def room_text(profile, category):
    """공간 사진 분석 결과 → 같은 템플릿 문장 (공간이 기준인 과제용). 사진 속 같은 품목 가구가 있으면 그 속성을 앞에"""
    piece = next((f for f in profile.get("furniture", []) if f["category"] == category), None)
    parts = [f"A {category.lower()} for this room." if piece is None else f"{category} in this room."]
    src = {"styles": profile.get("styles", []),
           "materials": (piece or {}).get("materials") or profile.get("materials", []),
           "colors": (piece or {}).get("colors") or profile.get("colors", []),
           "finishes": (piece or {}).get("finishes") or profile.get("finishes", [])}
    for label, key in (("Style", "styles"), ("Material", "materials"), ("Color", "colors"), ("Finish", "finishes")):
        if src[key]:
            parts.append(f"{label}: {', '.join(src[key])}.")
    return " ".join(parts)


def encoder():
    from transformers import AutoModel, AutoTokenizer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()

    def encode(texts):
        out = []
        for i in range(0, len(texts), BATCH):
            batch = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            with torch.no_grad():
                emb = model(**batch).pooler_output  # 지도 학습 SimCSE 는 [CLS] pooler 출력을 쓴다
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
            out.append(emb.cpu().numpy())
            if (i // BATCH) % 50 == 0:
                print(f"  {i + len(texts[i:i + BATCH]):,}/{len(texts):,}", flush=True)
        return np.concatenate(out)
    return encode


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    products = {r["item_id"]: r for r in csv.DictReader(open("out/backend/products.csv", encoding="utf-8"))}
    want = set()
    for path in ("out/spike/interior_dining_v3/item_ids.txt", "out/spike/interior_room_v1/item_ids.txt"):
        want |= set(Path(path).read_text().split())
    for pool in ("interim/bedroom_eval_pool.json", "interim/desk_eval_pool.json", "interim/fit_pool.json"):
        for t in json.loads(Path(pool).read_text(encoding="utf-8")):
            want |= {c["item_id"] for c in t["candidates"]}
            if t.get("anchor"):
                want.add(t["anchor"])
    ids = sorted(i for i in want if i in products)
    print(f"상품 {len(ids):,}개 (products.csv 에 없는 것 {len(want) - len(ids)}개 제외)")
    texts = [item_text(products[i]) for i in ids]
    with (OUT / "text_profiles.jsonl").open("w", encoding="utf-8") as f:
        for i, t in zip(ids, texts):
            f.write(json.dumps({"item_id": i, "text": t}, ensure_ascii=False) + "\n")
    print("예:", texts[0])

    encode = encoder()
    emb = encode(texts)
    np.save(OUT / "text_emb.npy", emb.astype(np.float16))
    (OUT / "text_emb_ids.json").write_text(json.dumps(ids))

    # 공간 사진 과제의 기준 문장 (사진 × 대상 품목)
    rooms = {}
    for space in ("bedroom", "desk"):
        profiles = json.loads(Path(f"interim/{space}_eval_profiles_claude.json").read_text(encoding="utf-8"))
        for t in json.loads(Path(f"interim/{space}_eval_pool.json").read_text(encoding="utf-8")):
            from room_worker import merge_profiles
            prof = merge_profiles(profiles[t["photo"]], profiles[t["mood"]] if t["mood"] else None)
            key = f"{space}|{t['photo']}|{t['mood']}|{t['target_cat']}"
            rooms[key] = room_text(prof, t["target_cat"])
    keys = sorted(rooms)
    remb = encode([rooms[k] for k in keys])
    np.save(OUT / "room_text_emb.npy", remb.astype(np.float16))
    (OUT / "room_text_keys.json").write_text(json.dumps({"keys": keys, "texts": [rooms[k] for k in keys]},
                                                         ensure_ascii=False, indent=1))
    print(f"→ {OUT}/text_emb.npy {emb.shape}, room_text_emb.npy {remb.shape}")


if __name__ == "__main__":
    main()
