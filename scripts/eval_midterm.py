"""
중간 평가: 재학습 없이 팀원 SPiKE 상품 벡터(out/spike/)를 사람 판단 라벨로 재 본다.

① 어울림 NDCG@5
   - 다이닝: 기준 상품 20개, 판단 250개 (fit_labels.json, interim/fit_pool.json)
   - 침실·책상: 공간 사진이 기준 (bedroom_fit_labels.json 415개, desk_fit_labels.json 255개)
② 비슷한 상품 NDCG@5 (similar_labels.json = 아래 두 라벨을 합친 것)
   - 책상·책상 의자·침대 기준 각 7개 × 후보 10개, Claude 판단 라벨 (make_similar_task.py, label_similar_claude.py)
   - STL-Home 같은 박스 대안 묶음 (쿠션·러그·거울·커튼·의자, make_stl_similar.py): 대안 = 2점, 다른 묶음 = 0점
③ 가까운 상품 10개 중 기준 상품과 같은 스타일 비율 (다이닝 v3 · 방 꾸미기 v1 상품, 기준 300개씩)

방법
  사진        CLIP 코사인 (공간 기준: 공간 사진 ↔ 상품 사진, 분위기 사진은 워커처럼 0.65 섞음)
  태그 규칙   서비스 점수에서 사진 성분을 뺀 것 (상품 기준: 스타일·색·마감·소재·가격·브랜드,
              공간 기준: 공간 속성 ×2 + 사진 속 가구 점수)
  텍스트      텍스트 프로필(상품명 + 카테고리 + 태그 문장, SimCSE) 코사인. 공간 기준은 공간 분석 결과로 같은 문장
  SPiKE       SPiKE 상품 벡터 코사인
              공간 기준은 상품 벡터가 없어서, 공간 사진과 CLIP 이 가장 가까운 방 꾸미기 상품 10개의 SPiKE 벡터 평균으로 대신
  서비스      지금 서비스 점수 (상품 기준: 태그 + 사진 10, 공간 기준: 공간 속성 ×2 + 사진 15 + 가구 점수,
              비슷한 상품: + 비슷한 상품 규칙 = 사진 10 + 색 3 + 마감 2 + 소재 1.5)
  서비스 + SPiKE×w   SPiKE 유사도를 후보 카테고리 안 0~1로 정규화해 w 배 더함 (w = 0/3/6/10)
  동점은 리뷰 수 많은 순 (서비스와 같음)

실행 (interior-data 폴더에서):
    .venv/bin/python scripts/eval_midterm.py            # 라벨이 있는 것만
    # 다이닝 상품 → 상품 어울림만, 학습 벡터 대신 다른 상품 벡터로 (같은 조건: ×3/6/10, 품목 후보 안 0~1, 없으면 중립)
    .venv/bin/python scripts/eval_midterm.py --only dining --dining-vectors path/item_emb.f32 [--dining-ids ids.txt] [--dim 64]
"""
import json
import random
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np

from midterm_common import (
    SPIKE_DIRS, bootstrap_ci, load_image, load_products, load_spike, load_spike_all, load_text, load_vectors, minmax,
    ndcg_at_k, piece_points, tag_points,
)

SPIKE_WEIGHTS = [0, 3, 6, 10]
ROOM = {"style": 3.0, "color": 3.0, "finish": 2.0, "material": 1.5}
ROOM_SCALE, ROOM_IMAGE, ROOM_PIECE = 2.0, 15.0, 2.0
MOOD_IMAGE_WEIGHT = 0.65
SPIKE_PROXY_K = 10
METHODS = ["사진", "태그 규칙", "텍스트", "SPiKE", "서비스"] + [f"서비스+SPiKE×{w}" for w in SPIKE_WEIGHTS[1:]]


def rank_ndcg(cands, labels_of, score_of):
    order = sorted(cands, key=lambda c: (score_of(c), c["reviews"]), reverse=True)
    return ndcg_at_k([labels_of(c) for c in order])


def report(title, per_task, groups=None, base="서비스", note=""):
    """per_task: {방법: [과제별 NDCG]}"""
    n = len(per_task[base])
    print(f"\n### {title} (과제 {n}개){note}")
    print(f"{'방법':<18}{'NDCG@5':>8}   서비스 대비 (95% 구간)")
    for m in per_task:
        diff = np.array(per_task[m]) - np.array(per_task[base])
        ci = ""
        if m != base:
            lo, hi = bootstrap_ci(diff)
            ci = f"   {diff.mean():+.3f} ({lo:+.3f} ~ {hi:+.3f})"
        print(f"{m:<18}{np.mean(per_task[m]):>8.3f}{ci}")
    if groups:
        for g, idx in groups.items():
            print(f"   [{g}, 과제 {len(idx)}개] " + "  ".join(
                f"{m}: {np.mean([per_task[m][i] for i in idx]):.2f}" for m in per_task))


# ─────────────────────────── ① 다이닝 어울림
def eval_dining_fit(products, image, text, spike, vec_name="SPiKE", pool=None, labels=None):
    """spike: 상품 벡터 (학습 벡터 또는 --dining-vectors 로 준 다른 벡터).
    정규화 범위 = 대상 품목의 추천 후보 전체, 벡터 없는 후보 = 중립(범위 안 벡터 있는 상품의 평균, 서비스와 같은 처리).
    기준 상품에 벡터가 없으면 그 과제의 SPiKE 성분은 모두 중립(가산 효과 없음)"""
    if pool is None:
        pool = json.loads(Path("interim/fit_pool.json").read_text(encoding="utf-8"))
    if labels is None:
        labels = json.loads(Path("fit_labels.json").read_text(encoding="utf-8"))
    per = defaultdict(list)
    groups = defaultdict(list)
    cover = [0, 0, 0]   # 벡터 있는 후보, 전체 후보, 벡터 없는 기준 상품
    for t in pool:
        a = products[t["anchor"]]
        # 정규화 범위 = 서비스처럼 대상 카테고리의 추천 후보 전체
        cat_ids = [i for i, p in products.items() if p["cat"] == t["target_cat"] and p["recommendable"]]
        img_all = image.sims(image.get(a["id"]), cat_ids)
        lo_i, hi_i = np.nanmin(img_all), np.nanmax(img_all)
        av = spike.get(a["id"])
        if av is None:
            cover[2] += 1
            sp_all = np.zeros(len(cat_ids))
        else:
            sp_all = spike.sims(av, cat_ids)
        if np.all(np.isnan(sp_all)):
            sp_all = np.zeros(len(cat_ids))
        lo_s, hi_s = np.nanmin(sp_all), np.nanmax(sp_all)
        mean_s = float(np.nanmean(sp_all))
        span_s = (hi_s - lo_s) or 1.0
        cands = []
        for cid in (c["item_id"] for c in t["candidates"]):
            key = f"{a['id']}|{cid}"
            if key not in labels:
                continue
            c = dict(products[cid])
            c["label"] = labels[key]
            c["img"] = float(image.get(cid) @ image.get(a["id"]))
            c["img_n"] = (c["img"] - lo_i) / (hi_i - lo_i)
            c["text"] = float(text.get(cid) @ text.get(a["id"]))
            sv = spike.get(cid)
            has = sv is not None and av is not None
            c["spike"] = float(sv @ av) if has else mean_s
            c["spike_n"] = (c["spike"] - lo_s) / span_s
            c["tag"] = tag_points(a, c)
            cover[0] += sv is not None
            cover[1] += 1
            cands.append(c)
        if len(cands) < 5:
            continue
        score = {"사진": lambda c: c["img"], "태그 규칙": lambda c: c["tag"], "텍스트": lambda c: c["text"],
                 "SPiKE": lambda c: c["spike"], "서비스": lambda c: c["tag"] + 10 * c["img_n"]}
        for w in SPIKE_WEIGHTS[1:]:
            score[f"서비스+SPiKE×{w}"] = (lambda w: lambda c: c["tag"] + 10 * c["img_n"] + w * c["spike_n"])(w)
        groups[f"{t['anchor_cat']}→{t['target_cat']}"].append(len(per["서비스"]))
        for m, f in score.items():
            per[m].append(rank_ndcg(cands, lambda c: c["label"], f))
    note = (f"  벡터: {vec_name}, 벡터 있는 후보 {cover[0]}/{cover[1]}, 벡터 없는 기준 상품 {cover[2]}"
            " (없는 후보는 중립)")
    report("① 어울림 · 다이닝 (기준 상품)", per, groups, note=note)
    return per


# ─────────────────────────── ① 침실·책상 어울림 (공간 사진 기준)
def room_components(room, p):
    colors = p["colors"]
    return {"style": float(bool(p["styles"] & set(room["styles"]))),
            "color": len(colors & set(room["colors"])) / len(colors) if colors and room["colors"] else 0.0,
            "finish": float(bool(p["finishes"] & set(room["finishes"]))),
            "material": float(bool(p["materials"] & set(room["materials"])))}


def piece_share(room, p):
    if not p["scope"].endswith("_furniture"):
        return 0.0
    piece = next((f for f in room.get("furniture", []) if f["category"] == p["cat"]), None)
    if piece is None:
        return 0.0
    if set(piece["finishes"]) & p["finishes"]:
        return 1.0
    return 0.5 if set(piece["materials"]) & p["materials"] else 0.0


def eval_room_fit(products, image, text, spike_room, missing="bottom"):
    """missing: SPiKE 벡터가 없는 후보 처리. bottom = SPiKE 최하위·가산 0,
    neutral = 벡터 있는 같은 품목 상품들의 평균 (서비스와 같은 처리)"""
    from room_worker import ClipEmbedder, merge_profiles

    clip = ClipEmbedder()
    room_text = json.loads(Path("interim/v4eval/room_text_keys.json").read_text(encoding="utf-8"))
    room_text_emb = np.load("interim/v4eval/room_text_emb.npy").astype(np.float32)
    room_text_vec = dict(zip(room_text["keys"], room_text_emb))
    kcore = [i for i in spike_room.index if image.has(i)]
    kcore_img = np.stack([image.get(i) for i in kcore])
    results = {}
    for space in ("bedroom", "desk"):
        pool = json.loads(Path(f"interim/{space}_eval_pool.json").read_text(encoding="utf-8"))
        labels = json.loads(Path(f"{space}_fit_labels.json").read_text(encoding="utf-8"))
        profiles = json.loads(Path(f"interim/{space}_eval_profiles_claude.json").read_text(encoding="utf-8"))
        photo_dir = Path(f"eval-rooms/{space}")
        vec_cache = {}
        per, per_cov = defaultdict(list), defaultdict(list)
        groups = defaultdict(list)
        n_cand = n_cov = 0
        for t in pool:
            room = merge_profiles(profiles[t["photo"]], profiles[t["mood"]] if t["mood"] else None)
            key = (t["photo"], t["mood"])
            if key not in vec_cache:
                v = clip.embed(photo_dir / t["photo"])
                if t["mood"]:
                    v = (1 - MOOD_IMAGE_WEIGHT) * v + MOOD_IMAGE_WEIGHT * clip.embed(photo_dir / t["mood"])
                v = v / np.linalg.norm(v)
                # SPiKE 대신: 공간 사진과 CLIP 이 가장 가까운 방 꾸미기 상품들의 SPiKE 벡터 평균
                near = np.argsort(-(kcore_img @ v))[:SPIKE_PROXY_K]
                sv = np.mean([spike_room.get(kcore[k]) for k in near], axis=0)
                vec_cache[key] = sv / np.linalg.norm(sv)
            sv = vec_cache[key]
            tv = room_text_vec[f"{space}|{t['photo']}|{t['mood']}|{t['target_cat']}"]
            cat_ids = [i for i in spike_room.index if products.get(i, {}).get("cat") == t["target_cat"]]
            sp_all = spike_room.sims(sv, cat_ids)
            lo_s, hi_s = np.nanmin(sp_all), np.nanmax(sp_all)
            mean_s = float(np.nanmean(sp_all))
            miss_raw, miss_n = (-1.0, 0.0) if missing == "bottom" else (mean_s, (mean_s - lo_s) / (hi_s - lo_s))
            photo_key = f"eval-rooms/{space}/{quote(t['photo'])}" + (
                f"+eval-rooms/{space}/{quote(t['mood'])}" if t["mood"] else "")
            cands = []
            for c0 in t["candidates"]:
                k = f"{photo_key}|{t['target_cat']}|{c0['item_id']}"
                if k not in labels or c0["item_id"] not in products:
                    continue
                c = dict(products[c0["item_id"]])
                c["label"], c["img"] = labels[k], c0["img"]
                comp = room_components(room, c)
                c["tag"] = ROOM_SCALE * sum(ROOM[x] * comp[x] for x in ROOM) + ROOM_PIECE * ROOM_SCALE * piece_share(room, c)
                c["text"] = float(text.get(c["id"]) @ tv) if text.has(c["id"]) else -1.0
                s = spike_room.get(c["id"])
                c["covered"] = s is not None
                c["spike"] = float(s @ sv) if s is not None else miss_raw
                c["spike_n"] = (c["spike"] - lo_s) / (hi_s - lo_s) if s is not None else miss_n
                cands.append(c)
            if len(cands) < 5:
                continue
            n_cand += len(cands)
            n_cov += sum(c["covered"] for c in cands)
            score = {"사진": lambda c: c["img"], "태그 규칙": lambda c: c["tag"], "텍스트": lambda c: c["text"],
                     "SPiKE": lambda c: c["spike"], "서비스": lambda c: c["tag"] + ROOM_IMAGE * c["img"]}
            for w in SPIKE_WEIGHTS[1:]:
                score[f"서비스+SPiKE×{w}"] = (lambda w: lambda c: c["tag"] + ROOM_IMAGE * c["img"] + w * c["spike_n"])(w)
            groups[t["target_cat"]].append(len(per["서비스"]))
            for m, f in score.items():
                per[m].append(rank_ndcg(cands, lambda c: c["label"], f))
            cov = [c for c in cands if c["covered"]]
            if len(cov) >= 5 and any(c["label"] for c in cov):
                for m, f in score.items():
                    per_cov[m].append(rank_ndcg(cov, lambda c: c["label"], f))
        name = {"bedroom": "침실", "desk": "책상 공간"}[space]
        how = "SPiKE 최하위·가산 0" if missing == "bottom" else "중립 = 벡터 있는 같은 품목 상품 평균"
        report(f"① 어울림 · {name} (공간 사진 기준)", per, groups,
               note=f"  SPiKE 벡터가 있는 후보 {n_cov}/{n_cand}개 (없는 후보는 {how})")
        if missing == "bottom":
            report(f"① 어울림 · {name} · SPiKE 벡터가 있는 후보만", per_cov)
        results[space] = (per, per_cov)
    return results


# ─────────────────────────── ② 비슷한 상품
SIMILAR_SOURCES = [
    ("책상·책상 의자·침대 (Claude 판단 라벨)", Path("interim/v4eval/similar_pool.json"),
     Path("interim/v4eval/similar_labels_claude.json")),
    ("STL 같은 박스 대안 묶음", Path("interim/v4eval/similar_pool_stl.json"), Path("interim/v4eval/similar_labels_stl.json")),
]


def eval_similar(products, image, text, spike):
    """spike: 다이닝+방 꾸미기 합친 벡터 (의자 Chairs 는 다이닝 SPiKE 에 있다)"""
    merged = {}
    for _, _, lp in SIMILAR_SOURCES:
        if lp.exists():
            merged.update(json.loads(lp.read_text(encoding="utf-8")))
    if not merged:
        print("\n### ② 비슷한 상품: 라벨이 아직 없어 건너뜀")
        return None
    Path("similar_labels.json").write_text(json.dumps(merged, indent=1), encoding="utf-8")
    out = {}
    for title, pool_path, label_path in SIMILAR_SOURCES:
        if not (pool_path.exists() and label_path.exists()):
            continue
        out[title] = _eval_similar_pool(title, json.loads(pool_path.read_text(encoding="utf-8")),
                                        json.loads(label_path.read_text(encoding="utf-8")), products, image, text, spike)
    return out


def _eval_similar_pool(title, pool, labels, products, image, text, spike):
    per = defaultdict(list)
    groups = defaultdict(list)
    cat_ids_of = {}
    for t in pool:
        a = products[t["anchor"]]
        if t["cat"] not in cat_ids_of:
            cat_ids_of[t["cat"]] = [i for i, p in products.items() if p["cat"] == t["cat"] and p["recommendable"]]
        cat_ids = cat_ids_of[t["cat"]]
        img_all = image.sims(image.get(a["id"]), cat_ids)
        sp_all = spike.sims(spike.get(a["id"]), cat_ids)
        lo_i, hi_i = np.nanmin(img_all), np.nanmax(img_all)
        lo_s, hi_s = np.nanmin(sp_all), np.nanmax(sp_all)
        cands = []
        for cid in t["candidates"]:
            if f"{a['id']}|{cid}" not in labels:
                continue
            c = dict(products[cid])
            c["label"] = labels[f"{a['id']}|{cid}"]
            c["img"] = float(image.get(cid) @ image.get(a["id"]))
            c["img_n"] = (c["img"] - lo_i) / (hi_i - lo_i)
            c["text"] = float(text.get(cid) @ text.get(a["id"]))
            c["spike"] = float(spike.get(cid) @ spike.get(a["id"]))
            c["spike_n"] = (c["spike"] - lo_s) / (hi_s - lo_s)
            c["tag"] = tag_points(a, c)
            c["piece"] = piece_points(a, c, c["img_n"])
            cands.append(c)
        if len(cands) < 5 or not any(c["label"] for c in cands):
            continue
        score = {"사진": lambda c: c["img"], "태그 규칙": lambda c: c["tag"], "텍스트": lambda c: c["text"],
                 "SPiKE": lambda c: c["spike"], "서비스": lambda c: c["piece"]}
        for w in SPIKE_WEIGHTS[1:]:
            score[f"서비스+SPiKE×{w}"] = (lambda w: lambda c: c["piece"] + w * c["spike_n"])(w)
        groups[t["cat"]].append(len(per["서비스"]))
        for m, f in score.items():
            per[m].append(rank_ndcg(cands, lambda c: c["label"], f))
        # 무작위 순서 기준선 (같은 후보를 섞은 평균, 시드 고정)
        rs = np.random.default_rng(len(per["서비스"]))
        per["(무작위)"].append(float(np.mean([ndcg_at_k([cands[k]["label"] for k in rs.permutation(len(cands))])
                                             for _ in range(50)])))
    report(f"② 비슷한 상품: {title}", per, groups)
    return per


# ─────────────────────────── ③ 가까운 상품 10개 중 같은 스타일 비율
def eval_style_neighbors(products, image, text, spikes, n_anchor=300, k=10):
    rng = random.Random(7)
    print(f"\n### ③ 가까운 상품 {k}개 중 기준 상품과 같은 스타일 비율 (기준 {n_anchor}개씩, 스타일 = 지식그래프 has_style)")
    print("    태그 규칙은 스타일이 같으면 3점을 주는 규칙이라 같은 스타일이 앞에 오는 게 당연하다 (참고용)")
    out = {}
    for name, spike in spikes.items():
        ids = [i for i in spike.index if i in products and products[i]["styles"] and image.has(i) and text.has(i)]
        by_cat = defaultdict(list)
        for i in ids:
            by_cat[products[i]["cat"]].append(i)
        anchors = rng.sample(ids, min(n_anchor, len(ids)))
        res = {scope: defaultdict(list) for scope in ("같은 품목", "전체")}
        for aid in anchors:
            a = products[aid]
            for scope, pool_ids in (("같은 품목", by_cat[a["cat"]]), ("전체", ids)):
                pool_ids = [i for i in pool_ids if i != aid]
                same = np.array([bool(products[i]["styles"] & a["styles"]) for i in pool_ids])
                rev = np.array([products[i]["reviews"] for i in pool_ids]) * 1e-12
                scores = {
                    "사진": image.sims(image.get(aid), pool_ids),
                    "텍스트": text.sims(text.get(aid), pool_ids),
                    "SPiKE": spike.sims(spike.get(aid), pool_ids),
                    "태그 규칙": np.array([tag_points(a, products[i]) for i in pool_ids]) + rev,
                }
                for m, s in scores.items():
                    res[scope][m].append(same[np.argsort(-s)[:k]].mean())
                res[scope]["무작위 (기댓값)"].append(same.mean())
        out[name] = res
        label = {"dining": "다이닝 v3", "room": "방 꾸미기 v1"}[name]
        for scope, r in res.items():
            print(f"  {label} · {scope}: " + "  ".join(f"{m} {np.mean(v) * 100:.1f}%" for m, v in r.items()))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["dining"], help="dining = 다이닝 상품 → 상품 어울림만")
    ap.add_argument("--dining-vectors", help="다이닝 어울림에 학습 벡터 대신 쓸 상품 벡터 (item_emb.f32 형식)")
    ap.add_argument("--dining-ids", help="그 벡터의 ids 파일 (기본: 같은 폴더 item_ids.txt)")
    ap.add_argument("--dim", type=int, help="차원 (기본: 같은 폴더 manifest.json, 없으면 파일 크기로)")
    a = ap.parse_args()
    products = load_products()
    image, text = load_image(), load_text()
    spike_d = load_spike("dining")
    if a.dining_vectors:
        dining_vec, vec_name = load_vectors(a.dining_vectors, a.dining_ids, a.dim), a.dining_vectors
    else:
        dining_vec, vec_name = spike_d, f"학습 벡터 ({SPIKE_DIRS['dining']}/item_emb.f32)"
    eval_dining_fit(products, image, text, dining_vec, vec_name)
    if a.only == "dining":
        return
    spike_r = load_spike("room")
    eval_room_fit(products, image, text, spike_r)
    eval_similar(products, image, text, load_spike_all())
    eval_style_neighbors(products, image, text, {"dining": spike_d, "room": spike_r})


if __name__ == "__main__":
    main()
