"""
중간 평가(재학습 없이 SPiKE 상품 벡터를 재 보기) 공통 부품.

벡터 4종 (모두 정규화해서 코사인으로 비교)
  image  CLIP 상품 사진 (out/backend/image_emb.f32, 서비스와 같은 벡터)
  text   텍스트 프로필: 상품명 + 카테고리 + 태그 문장의 SimCSE 임베딩 (build_text_profiles.py)
  spike  팀원 SPiKE 상품 벡터 (out/spike/interior_dining_v3, interior_room_v1). 64차원, 내적용이라 정규화해서 코사인으로

서비스 규칙 (interior-recommender Scoring.kt 를 그대로 옮김, 2026-12-04 기준 rules-20261202-piece2)
  tag_points(a, c)    기준 상품 ↔ 후보의 태그 점수: 스타일 3, 색 3×겹친 비율, 마감 2, 소재 1.5, 가격대 1(한 단계 0.5), 브랜드 1
  service(a, c, img)  tag_points + 이미지 10 × (후보 카테고리 안 0~1 정규화한 이미지 유사도)
  piece_points(a, c, img)  「+ 비슷한 상품」(scoreForPiece) 을 기준 상품으로: 이미지 10 + 색 3×(겹친 색/기준 색 수) + 마감 2 + 소재 1.5
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

PRODUCTS = Path("out/backend/products.csv")
# 방 꾸미기 벡터는 환경 변수 SPIKE_ROOM_DIR 로 바꿔 끼워 비교한다 (예: out/spike/interior_room_v4b_mu3)
SPIKE_DIRS = {"dining": Path("out/spike/interior_dining_v3"),
              "room": Path(os.environ.get("SPIKE_ROOM_DIR", "out/spike/interior_room_v1"))}
PRICE_ORDER = {"BUDGET": 0, "MID_RANGE": 1, "PREMIUM": 2, "LUXURY": 3}
W = {"style": 3.0, "image": 10.0, "color": 3.0, "finish": 2.0, "material": 1.5, "price": 1.0, "brand": 1.0}


def split(v):
    return set(v.split("|")) if v else set()


def load_products():
    rows = {}
    with PRODUCTS.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["item_id"]] = {
                "id": r["item_id"], "cat": r["category"], "scope": r["scope"], "name": r["name"] or r["title"][:70],
                "recommendable": r["recommendable"] == "true", "reviews": int(r["review_count"] or 0),
                "styles": split(r["styles"]), "colors": split(r["color_bases"]), "finishes": split(r["finishes"]),
                "materials": split(r["materials"]), "price": PRICE_ORDER.get(r["price_tier"]),
                "brand": r["brand"] or None,
            }
    return rows


class Vectors:
    """item_id → 정규화된 벡터. 없는 상품은 None"""

    def __init__(self, ids, mat):
        mat = np.asarray(mat, dtype=np.float32)
        mat /= np.linalg.norm(mat, axis=1, keepdims=True).clip(min=1e-12)
        self.mat, self.index = mat, {i: k for k, i in enumerate(ids)}

    def has(self, iid):
        return iid in self.index

    def get(self, iid):
        k = self.index.get(iid)
        return None if k is None else self.mat[k]

    def sims(self, vec, ids):
        """vec 와 ids 의 코사인 (없는 상품은 nan)"""
        out = np.full(len(ids), np.nan)
        rows = [(n, self.index[i]) for n, i in enumerate(ids) if i in self.index]
        if rows:
            pos, idx = zip(*rows)
            out[list(pos)] = self.mat[list(idx)] @ vec
        return out


def load_image():
    ids = Path("out/backend/image_emb_ids.txt").read_text().split()
    return Vectors(ids, np.fromfile("out/backend/image_emb.f32", dtype="<f4").reshape(len(ids), -1))


def load_text():
    ids = json.loads(Path("interim/v4eval/text_emb_ids.json").read_text())
    return Vectors(ids, np.load("interim/v4eval/text_emb.npy"))


def load_spike(name):
    d = SPIKE_DIRS[name]
    ids = (d / "item_ids.txt").read_text().split()
    dim = json.loads((d / "manifest.json").read_text())["dim"]
    return Vectors(ids, np.fromfile(d / "item_emb.f32", dtype="<f4").reshape(len(ids), dim))


def load_vectors(path, ids_path=None, dim=None):
    """item_emb.f32 와 같은 형식의 벡터 파일 (float32 little-endian, row-major).
    ids 는 ids_path, 없으면 같은 폴더의 item_ids.txt. 차원은 dim, 없으면 같은 폴더 manifest.json 의 dim, 그것도 없으면 파일 크기로"""
    path = Path(path)
    ids = Path(ids_path or path.parent / "item_ids.txt").read_text().split()
    raw = np.fromfile(path, dtype="<f4")
    if dim is None:
        man = path.parent / "manifest.json"
        dim = json.loads(man.read_text()).get("dim") if man.exists() else None
        dim = dim or raw.size // len(ids)
    if raw.size != len(ids) * dim:
        raise ValueError(f"{path}: 값 {raw.size:,}개가 ids {len(ids):,} × 차원 {dim} 와 맞지 않음")
    return Vectors(ids, raw.reshape(len(ids), dim))


def load_spike_all():
    """다이닝·방 꾸미기 SPiKE 벡터를 하나로 (두 데이터셋에 겹치는 상품이 없다)"""
    a, b = load_spike("dining"), load_spike("room")
    ids = list(a.index) + list(b.index)
    return Vectors(ids, np.vstack([a.mat, b.mat]))


def minmax(values):
    """카테고리 안 0~1 정규화 (서비스 RankingPolicy.normalizeImageSimilarity 와 같음). nan 은 0"""
    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    out = np.zeros_like(v)
    if ok.sum() and v[ok].max() > v[ok].min():
        out[ok] = (v[ok] - v[ok].min()) / (v[ok].max() - v[ok].min())
    return out


def tag_points(a, c):
    s = 0.0
    if a["styles"] & c["styles"]:
        s += W["style"]
    if a["finishes"] & c["finishes"]:
        s += W["finish"]
    if a["colors"] and c["colors"]:
        s += W["color"] * len(a["colors"] & c["colors"]) / max(len(a["colors"]), len(c["colors"]))
    if a["materials"] & c["materials"]:
        s += W["material"]
    if a["price"] is not None and c["price"] is not None:
        d = abs(a["price"] - c["price"])
        s += W["price"] if d == 0 else W["price"] * 0.5 if d == 1 else 0.0
    if a["brand"] and a["brand"] == c["brand"]:
        s += W["brand"]
    return s


def piece_points(a, c, img_norm):
    s = W["image"] * img_norm
    if a["colors"]:
        s += W["color"] * len(a["colors"] & c["colors"]) / len(a["colors"])
    if a["finishes"] & c["finishes"]:
        s += W["finish"]
    if a["materials"] & c["materials"]:
        s += W["material"]
    return s


def ndcg_at_k(gains, k=5):
    import math
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains, reverse=True)[:k]))
    return dcg / idcg if idcg else 0.0


def bootstrap_ci(diffs, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    means = rng.choice(np.asarray(diffs), size=(n, len(diffs)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])
