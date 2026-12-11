"""
방 카탈로그에서 학습 벡터가 없는 상품에 SPiKE 벡터 만들기 (팀원의 방 사진 글 투영기 사용).

왜: 방 상품 51,277개 중 학습 모델(interior_room_v4b_mu3)에 있는 건 19,181개뿐이라, 나머지는 취향 반영·상품 어울림에서
빠진다. 사진 글 투영기는 "상품 사진 + 지식그래프 원재료 글"로 쓴 글을 mu3 학습 상품 벡터와 같은 공간으로 옮겨 준다
(v = W·x + b, x = SimCSE cls). 그래서 투영한 벡터를 학습 벡터 폴더와 같은 모양으로 내보내면 서버가 그대로 쓴다.

대상: out/backend/products.csv 의 방 쪽 상품(다이닝 scope 제외) 중 학습 모델에 없고, 추천 후보(recommendable)이며,
     사진(images/{id}.jpg)이 있는 상품. --all 이면 추천 후보가 아닌 상품도 (기준 상품으로만 쓰인다)

원재료 글: 이 상품들은 지식그래프에 없어서 products.csv 의 속성으로 같은 문장 틀(mu3 relations.csv)을 채워 만든다.
          check 로 지식그래프에 있는 mu3 상품에서 두 방법의 글이 같은지 먼저 확인한다.

하위 명령
  check    원재료 글 규칙 확인 (mu3 상품 중 무작위 500개에서 지식그래프 글과 같은지). API 없음
  targets  대상 상품 고르기 → interim/room_catalog_photo/ids.json. API 없음, 예상 비용 출력
  gen      사진 글 생성 (Claude Haiku, mu3 시스템 프롬프트, 리뷰 없음). --runs 1~3 (기본 1). 끊겨도 다시 돌리면 이어서
  project  팀원 투영기(--projector 폴더의 photo_proj.npz)로 투영. 상품마다 있는 회분만큼 평균 (gen 이 덜 끝나도 된다)
           → out/spike/interior_room_v4b_mu3_photo_ext/ (투영한 상품만)
           → out/spike/interior_room_v4b_mu3_photo/     (mu3 학습 상품 + 투영 상품 + 사용자 벡터를 한 폴더로.
              서버 INTERIOR_SPIKE_DIRS 에서 mu3 대신 이 폴더를 쓴다: 취향·어울림·리뷰어 추천이 모두 투영 상품까지 본다)

실행 (interior-data 폴더에서, Mac):
    PYTHONPATH=scripts .venv/bin/python scripts/room_catalog_vectors.py check
    PYTHONPATH=scripts .venv/bin/python scripts/room_catalog_vectors.py targets
    PYTHONPATH=scripts .venv/bin/python scripts/room_catalog_vectors.py gen
    PYTHONPATH=scripts .venv/bin/python scripts/room_catalog_vectors.py project --projector out/spike/interior_room_v4b_mu3_photo_projector
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PRODUCTS = Path("out/backend/products.csv")
KG_DIR = Path("out/interior_v4b_room_mu3/raw")
MODEL_DIR = Path("out/spike/interior_room_v4b_mu3")
DINING_MODEL_IDS = Path("out/spike/interior_dining_v3/item_ids.txt")
TEXT_DIR = Path("out/spike/interior_room_v4b_mu3_text")          # profile_prompt.md (room_projector_train.py 가 풀어 둠)
ENCODER_DIR = Path("out/spike/interior_dining_v3_text")          # project_text.py + 인코더 설정 (SimCSE, 같은 인코더)
OUT = Path("interim/room_catalog_photo")
EXPORT = Path("out/spike/interior_room_v4b_mu3_photo_ext")
MERGED = Path("out/spike/interior_room_v4b_mu3_photo")
DINING_SCOPES = {"dining_furniture", "tableware", "table_linens"}
RUNS = ("photo", "photo_r2", "photo_r3")
PRICE_NAMES = {"BUDGET": "Budget", "MID_RANGE": "Mid-Range", "PREMIUM": "Premium", "LUXURY": "Luxury"}


def split(value):
    return [v for v in (value or "").split("|") if v]


def ids(path):
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


def catalog():
    with PRODUCTS.open(encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def sentences():
    """mu3 relations.csv 의 상품 관계 문장 틀, 관계 이름순 (photo_profiles_v1.raw_texts 와 같은 순서)"""
    with (KG_DIR / "relations.csv").open(encoding="utf-8") as f:
        rels = {r["relation"]: r["sentence"] for r in csv.DictReader(f) if r["head_type"] == "item"}
    return [(k, rels[k]) for k in sorted(rels)]


_VOCAB = None


def vocab():
    """지식그래프에 있는 꼬리 이름 (종류별). 지식그래프는 드문 브랜드 등을 빼고 만들어서, 그 규칙을 따르려고 이 안의 이름만 쓴다"""
    global _VOCAB
    if _VOCAB is None:
        from collections import defaultdict
        _VOCAB = defaultdict(set)
        with (KG_DIR / "auxs.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                _VOCAB[r["aux_type"]].add(r["name"])
    return _VOCAB


REL_TYPE = {"by_brand": "brand", "has_color": "color", "has_finish": "finish", "has_style": "style",
            "in_category": "category", "made_of": "material", "in_price_range": "price_range"}


def tails_of(row):
    """products.csv 한 줄 → 관계별 꼬리 이름들 (지식그래프 aux 이름과 같게, 지식그래프에 없는 이름은 뺀다)"""
    v = vocab()
    return {rel: [n for n in names if rel == "in_category" or n in v[REL_TYPE[rel]]]
            for rel, names in _raw_tails(row).items()}


def _raw_tails(row):
    tier = PRICE_NAMES.get(row.get("price_tier") or "")
    return {
        "by_brand": [row["brand"]] if row.get("brand") else [],
        "has_color": split(row.get("color_names")),
        "has_finish": split(row.get("finishes")),
        "has_style": split(row.get("styles")),
        "in_category": [row["category"]],
        "made_of": split(row.get("materials")),
        "in_price_range": [tier] if tier else [],
    }


def raw_text(row, rels):
    import photo_profiles_v1 as pp
    t = tails_of(row)
    return " ".join(tpl.format(head=f"'{row['name']}'", tails=pp.join_names(t[rel])) + "."
                    for rel, tpl in rels if t.get(rel))


def check(args):
    import photo_profiles_v1 as pp
    pp.KG_DIR = KG_DIR
    rels = sentences()
    cat = catalog()
    sample = random.Random(1).sample([i for i in ids(MODEL_DIR / "item_ids.txt") if i in cat], 500)
    kg = pp.raw_texts(sample)
    same = [i for i in sample if raw_text(cat[i], rels) == kg[i]]
    print(f"지식그래프 글과 같음: {len(same)}/{len(sample)}")
    for i in [i for i in sample if i not in same][:5]:
        print(f"\n{i}\n  KG : {kg[i]}\n  CSV: {raw_text(cat[i], rels)}")


def targets(args):
    cat = catalog()
    learned = set(ids(MODEL_DIR / "item_ids.txt")) | set(ids(DINING_MODEL_IDS))
    chosen = sorted(i for i, r in cat.items()
                    if i not in learned and r["scope"] not in DINING_SCOPES
                    and (args.all or r["recommendable"] == "true")
                    and Path(f"images/{i}.jpg").exists())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ids.json").write_text(json.dumps(chosen))
    from collections import Counter
    print(f"대상 {len(chosen):,}개 ({'추천 후보 아닌 상품 포함' if args.all else '추천 후보만'}) → {OUT / 'ids.json'}")
    for c, n in Counter(cat[i]["category"] for i in chosen).most_common():
        print(f"  {c:24s} {n:6,d}")
    c = json.loads(Path("interim/room_photo_profiles/train/cost.json").read_text())
    per = sum(c[v]["in"] for v in RUNS) / sum(c[v]["n"] for v in RUNS), sum(c[v]["out"] for v in RUNS) / sum(c[v]["n"] for v in RUNS)
    from photo_profiles_v1 import PRICE
    usd = len(chosen) * (per[0] * PRICE["in"] + per[1] * PRICE["out"]) / 1e6
    print(f"예상: 1회 약 ${usd:.2f}, 3회 약 ${usd * 3:.2f} (방 학습 사진 글 실측 기준)")


def gen(args):
    import photo_profiles_v1 as pp
    pp.KG_DIR, pp.TEXT_DIR, pp.OUT = KG_DIR, TEXT_DIR, OUT
    cat = catalog()
    rels = sentences()
    pp.raw_texts = lambda wanted: {i: raw_text(cat[i], rels) for i in wanted}   # 지식그래프 대신 products.csv 로
    want = json.loads((OUT / "ids.json").read_text())
    (OUT / "settings.json").write_text(json.dumps({
        "model": pp.MODEL, "thinking": "disabled", "effort": "low", "max_tokens": 1024, "content_retries": 2,
        "system": pp.system_prompt(), "reviews": "없음", "photo": "사용자 메시지 앞에 상품 사진 (긴 변 512px JPEG)",
        "raw_text": "products.csv 속성으로 mu3 relations.csv 문장 틀을 채움 (check 로 지식그래프 글과 비교)",
        "n": len(want)}, ensure_ascii=False, indent=1), encoding="utf-8")
    pp.gen(argparse.Namespace(ids_file=str(OUT / "ids.json"), limit=None, variants=",".join(RUNS[: args.runs])))


def read_texts(path):
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r["text"]
    return out


def project(args):
    proj_dir = Path(args.projector)
    manifest = json.loads((proj_dir / "manifest.json").read_text())
    enc = manifest["projection"]["encoder"]
    weights = np.load(proj_dir / manifest["projection"]["weights"])
    w, b = weights["w"].astype(np.float32), weights["b"].astype(np.float32)
    model_manifest = json.loads((MODEL_DIR / "manifest.json").read_text())
    if manifest.get("modelVersion") != model_manifest.get("modelVersion"):
        raise SystemExit(f"투영기 학습 대상({manifest.get('modelVersion')})이 mu3 모델({model_manifest.get('modelVersion')})과 다릅니다")

    # 인코더는 팀원 project_text.py 로 읽는다 (같은 SimCSE·revision·sha256 인지 확인)
    sys.path.insert(0, str(ENCODER_DIR.resolve()))
    import project_text as pt
    _, settings = pt.read_weights(ENCODER_DIR / "text_proj_item.npz")
    for k in ("model", "revision", "weights_sha256", "pooling", "max_length"):
        if str(settings.get(k)) != str(enc.get(k)):
            raise SystemExit(f"인코더 설정이 다릅니다: {k} = {settings.get(k)} / 투영기 {enc.get(k)}")
    if enc.get("normalize"):
        raise SystemExit("투영기 입력은 정규화하지 않은 벡터여야 합니다")
    encoder = pt.TextProjector(ENCODER_DIR / "text_proj_item.npz", args.device, args.batch_size)

    runs = [read_texts(OUT / f"{v}.jsonl") for v in RUNS if (OUT / f"{v}.jsonl").exists()]
    want = [i for i in json.loads((OUT / "ids.json").read_text()) if any(i in r for r in runs)]
    index = {i: n for n, i in enumerate(want)}
    print(f"사진 글 {len(runs)}회분, 투영할 상품 {len(want):,}개")
    total = np.zeros((len(want), w.shape[0]), dtype=np.float32)
    count = np.zeros(len(want), dtype=np.float32)
    for k, texts in enumerate(runs, 1):
        have = [i for i in want if i in texts]
        x = encoder.encode([texts[i] for i in have])
        rows = [index[i] for i in have]
        total[rows] += x @ w.T + b
        count[rows] += 1
        print(f"  {k}회차 {len(have):,}개 투영 완료", flush=True)
    # 사진 글 여러 번의 평균 (평가에서 avg3 가 가장 좋았다). gen 이 덜 끝난 상품은 있는 회분만 평균
    vectors = total / count[:, None]
    per_item = {int(n): int((count == n).sum()) for n in np.unique(count)}
    print("  상품별 회분:", ", ".join(f"{k}회 {v:,}개" for k, v in sorted(per_item.items())))

    # ridge 는 벡터 길이를 줄인다 → 내적 순위에서 학습 벡터와 섞이면 불리하므로, 교차 검증의 길이 비율만큼 되돌린다
    ratio = manifest.get("crossValidation", {}).get("heldOut", {}).get("normRatio")
    if args.rescale and ratio:
        vectors = vectors / float(ratio)
    EXPORT.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(vectors, dtype="<f4").tofile(EXPORT / "item_emb.f32")
    (EXPORT / "item_ids.txt").write_text("".join(i + "\n" for i in want), encoding="utf-8")
    (EXPORT / "manifest.json").write_text(json.dumps({
        "modelVersion": model_manifest["modelVersion"],
        "dataset": "interior_room_v4b_mu3_photo_ext",
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "vector": "학습 모델에 없는 방 상품의 사진 글을 팀원 사진 글 투영기로 옮긴 벡터 (mu3 학습 상품 벡터와 같은 공간)",
        "score": "dot",
        "normalized": False,
        "dim": int(vectors.shape[1]),
        "items": {"vectors": "item_emb.f32", "ids": "item_ids.txt", "rows": len(want)},
        "runs": len(runs),
        "runsPerItem": per_item,
        "rescaledByNormRatio": float(ratio) if args.rescale and ratio else None,
        "projector": str(proj_dir),
        "note": "서버 INTERIOR_SPIKE_DIRS 에 interior_room_v4b_mu3 다음에 넣는다 (겹치는 상품은 먼저 적은 학습 벡터를 쓴다)",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {EXPORT} ({len(want):,}개, {vectors.shape[1]}차원{', 길이 비율 ' + str(ratio) + ' 로 보정' if args.rescale and ratio else ''})")
    merge(model_manifest, want, vectors, ratio if args.rescale else None, per_item)


def merge(model_manifest, ext_ids, ext_vectors, ratio, per_item):
    """mu3 학습 상품 + 투영 상품을 한 모델 폴더로. 서버가 한 저장소로 읽어 서로 비교(어울림)·사용자 벡터 점수(리뷰어 추천)가 된다"""
    dim = int(model_manifest["dim"])
    base_ids = ids(MODEL_DIR / "item_ids.txt")
    base = np.fromfile(MODEL_DIR / "item_emb.f32", dtype="<f4").reshape(-1, dim)
    known = set(base_ids)
    extra = [n for n, i in enumerate(ext_ids) if i not in known]
    MERGED.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(np.vstack([base, ext_vectors[extra]]), dtype="<f4").tofile(MERGED / "item_emb.f32")
    (MERGED / "item_ids.txt").write_text("".join(i + "\n" for i in base_ids + [ext_ids[n] for n in extra]), encoding="utf-8")
    for name in ("user_emb.f32", "user_ids.txt"):
        shutil.copyfile(MODEL_DIR / name, MERGED / name)
    users = model_manifest["users"]
    (MERGED / "manifest.json").write_text(json.dumps({
        # 행동 기록에 남는 모델 버전을 학습 벡터만 쓰던 때와 나눠 보려고 "+photo" 를 붙인다
        "modelVersion": model_manifest["modelVersion"] + "+photo",
        "baseModelVersion": model_manifest["modelVersion"],
        "dataset": "interior_room_v4b_mu3_photo",
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "score": "dot",
        "normalized": False,
        "dim": dim,
        "users": {"vectors": "user_emb.f32", "ids": "user_ids.txt", "rows": users["rows"]},
        "items": {"vectors": "item_emb.f32", "ids": "item_ids.txt", "rows": len(base_ids) + len(extra),
                  "learned": len(base_ids), "projected": len(extra)},
        "projected": {"from": str(EXPORT), "rescaledByNormRatio": ratio, "runsPerItem": per_item,
                      "note": "학습 상품 뒤에 붙인 행은 사진 글 투영 벡터 (같은 공간, 길이 보정)"},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {MERGED} (학습 {len(base_ids):,} + 투영 {len(extra):,} = {len(base_ids) + len(extra):,}개, 사용자 {users['rows']:,}명)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "targets", "gen", "project"])
    ap.add_argument("--all", action="store_true", help="targets: 추천 후보가 아닌 상품도")
    ap.add_argument("--runs", type=int, default=1, choices=[1, 2, 3], help="gen: 상품마다 사진 글 몇 번 (평균용)")
    ap.add_argument("--projector", help="project: 팀원이 준 투영기 폴더 (manifest.json + photo_proj.npz)")
    ap.add_argument("--no-rescale", dest="rescale", action="store_false", help="project: 길이 보정 끄기")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    {"check": check, "targets": targets, "gen": gen, "project": project}[a.cmd](a)


if __name__ == "__main__":
    main()
