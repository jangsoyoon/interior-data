"""
중간 평가 ② 「비슷한 상품」 라벨을 STL-Home 의 같은 박스 대안 묶음으로 만든다 (쿠션·러그·거울·커튼·의자).

STL 에서 장면의 같은 박스(위치)에 붙은 상품들 = 같은 물건을 대신할 대안 상품 (사람이 고른 것).
  1. 대안이 3개 이상인 박스를 품목별로 고르고 상품 사진을 받는다 (interim/stl/images, git 제외)
  2. STL 상품마다 CLIP 으로 우리 상품 1위에 연결한다.
     연결 대상 = 대응 품목의 추천 후보 중 사진·텍스트·SPiKE 벡터가 모두 있는 상품 (모든 방법이 점수를 매길 수 있게)
  3. 묶음 전체(모든 대안)가 같은 우리 품목으로 이어지는 묶음만 쓴다 (예: 의자 묶음이 Chairs·Desk Chairs 로 갈리면 버림).
     그 안에서 연결 유사도 LINK_MIN 미만인 대안은 빼고, 서로 다른 우리 상품이 2개 이상 남는 묶음만 쓴다
  4. 기준 상품 = 연결 유사도가 가장 높은 대안의 우리 상품. 나머지 대안의 우리 상품 = 2점(비슷함)
     후보 10개를 채우는 0점 = 같은 품목의 다른 STL 묶음(다른 물건)에 연결된 우리 상품

출력
  interim/v4eval/similar_pool_stl.json  (similar_pool.json 과 같은 모양 + source="stl")
  interim/v4eval/similar_labels_stl.json

실행 (interior-data 폴더에서):
    PYTHONPATH=scripts .venv/bin/python scripts/make_stl_similar.py
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from midterm_common import load_image, load_products, load_spike_all, load_text
from stl_home import IMG_DIR, fetch_many, load_pairs

STL_TO_OURS = {
    "Home & Garden|Decor|Throw Pillows": ["Throw Pillow Covers"],
    "Home & Garden|Decor|Rugs": ["Area Rugs"],
    "Home & Garden|Decor|Mirrors": ["Wall Mirrors"],
    "Home & Garden|Decor|Window Treatments|Curtains & Drapes": ["Curtains"],
    "Furniture|Chairs": ["Chairs", "Desk Chairs"],
}
BOXES_PER_CAT = 300      # 품목별로 받아 볼 박스 수 (연결 조건에서 많이 빠진다)
MAX_ALTS = 6             # 박스당 대안 상품 최대 수
LINK_MIN = 0.75          # 연결로 인정하는 CLIP 유사도 (match50.html 에서 사용자가 기준을 정하면 바꾼다)
N_CANDIDATES = 10
OUT_POOL = Path("interim/v4eval/similar_pool_stl.json")
OUT_LABELS = Path("interim/v4eval/similar_labels_stl.json")


def clip_embed(sigs):
    import open_clip
    import torch
    from PIL import Image
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
    model = model.to(device).eval()
    out = {}
    for i in range(0, len(sigs), 64):
        batch = sigs[i:i + 64]
        x = torch.stack([preprocess(Image.open(IMG_DIR / f"{s}.jpg").convert("RGB")) for s in batch]).to(device)
        with torch.no_grad():
            v = model.encode_image(x)
            v = (v / v.norm(dim=-1, keepdim=True)).cpu().float().numpy()
        out.update(zip(batch, v))
    return out


def main():
    rng = random.Random(2026)
    pairs, catmap = load_pairs()
    boxes = defaultdict(list)
    for p in pairs:
        if catmap[p["product"]] in STL_TO_OURS:
            boxes[(p["scene"], tuple(p["bbox"]))].append(p["product"])
    by_cat = defaultdict(list)
    for key, prods in boxes.items():
        prods = sorted(set(prods))
        cats = {catmap[x] for x in prods}
        if len(prods) >= 3 and len(cats) == 1:
            by_cat[cats.pop()].append((key, prods[:MAX_ALTS]))
    chosen = []
    for k in sorted(by_cat):
        groups = by_cat[k]
        rng.shuffle(groups)
        seen = set()
        for key, prods in groups:
            if key[0] not in seen:
                seen.add(key[0])
                chosen.append((k, key, prods))
            if len(seen) >= BOXES_PER_CAT:
                break
        print(f"{k.split('|')[-1]:<20} 대안 3개 이상 박스 {len(groups):,}개 중 {len(seen)}개")
    sigs = sorted({s for _, _, prods in chosen for s in prods})
    res = fetch_many(sigs)
    print(f"상품 사진 받아짐 {sum(v == 'ok' for v in res.values()):,}/{len(sigs):,}")
    vecs = clip_embed([s for s in sigs if res[s] == "ok"])

    products = load_products()
    image, text, spike = load_image(), load_text(), load_spike_all()
    pool_ids = defaultdict(list)
    for iid, p in products.items():
        if p["recommendable"] and image.has(iid) and text.has(iid) and spike.has(iid):
            pool_ids[p["cat"]].append(iid)

    kept = defaultdict(list)   # 우리 품목 → [묶음]
    drop = defaultdict(lambda: defaultdict(int))
    for k, key, prods in chosen:
        cand = [i for o in STL_TO_OURS[k] for i in pool_ids[o]]
        mat = image.mat[[image.index[i] for i in cand]]
        links = []
        for s in prods:
            if s not in vecs:
                continue
            sims = mat @ vecs[s]
            j = int(np.argmax(sims))
            links.append((cand[j], float(sims[j]), s))
        name = k.split("|")[-1]
        if len(links) < 2:
            drop[name]["사진 못 받음"] += 1
        elif len({products[i]["cat"] for i, _, _ in links}) > 1:
            drop[name]["우리 품목이 갈림"] += 1
        elif len({i for i, s, _ in links if s >= LINK_MIN}) < 2:
            drop[name][f"유사도 {LINK_MIN} 이상인 서로 다른 연결이 2개 미만"] += 1
        else:
            links = [t for t in links if t[1] >= LINK_MIN]
            links.sort(key=lambda t: -t[1])
            items = list(dict.fromkeys(i for i, _, _ in links))
            kept[products[items[0]]["cat"]].append({"stl": k, "scene": key[0], "bbox": list(key[1]),
                                                   "anchor": items[0], "positives": items[1:],
                                                   "links": [[i, round(s, 3), sg] for i, s, sg in links]})
    for name, d in drop.items():
        print(f"  {name:<20} 버림 {dict(d)}")

    pool, labels = [], {}
    for cat, groups in sorted(kept.items()):
        for g in groups:
            others = [i for h in groups if h is not g for i in [h["anchor"], *h["positives"]]
                      if i != g["anchor"] and i not in g["positives"]]
            others = list(dict.fromkeys(others))
            n_neg = N_CANDIDATES - len(g["positives"])
            if len(others) < n_neg:
                continue
            negs = rng.sample(others, n_neg)
            cands = g["positives"] + negs
            rng.shuffle(cands)
            pool.append({"anchor": g["anchor"], "cat": cat, "candidates": cands, "source": "stl",
                         "stl_category": g["stl"], "scene": g["scene"], "bbox": g["bbox"], "links": g["links"]})
            for c in cands:
                labels[f"{g['anchor']}|{c}"] = 2 if c in g["positives"] else 0
        print(f"{cat:<20} 과제 {sum(t['cat'] == cat for t in pool)}개 "
              f"(비슷함 평균 {np.mean([len(g['positives']) for g in groups]):.1f}개)")
    OUT_POOL.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_LABELS.write_text(json.dumps(labels, indent=1), encoding="utf-8")
    print(f"\n과제 {len(pool)}개, 라벨 {len(labels)}개 → {OUT_POOL}, {OUT_LABELS}")


if __name__ == "__main__":
    main()
