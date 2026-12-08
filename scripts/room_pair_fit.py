"""
방 꾸미기 「상품 → 상품」 어울림 평가 (기준 = 상품). 라벨은 사람이 아니라 Claude 판단(대리 라벨).

짝: 책상 → 책상 의자, 책상 → 책장, 침대 → 협탁, 침대 → 서랍장. 짝마다 기준 상품 7개 × 후보 10개
  기준 상품: 추천 후보 + 사진·텍스트·방 꾸미기 SPiKE 벡터가 모두 있는 상품, 스타일이 겹치지 않게 (리뷰 수 상위 절반)
  후보: 대상 품목의 추천 후보 중 사진·텍스트 벡터가 있는 상품 (SPiKE 는 없어도 됨)
        사진·태그 규칙·텍스트·SPiKE·서비스 상위를 돌아가며 9개 + 무작위 1개
  라벨: Claude(Opus 5.5)가 기준 상품 사진 + 후보 10장을 보고 2 = 잘 어울림, 1 = 무난, 0 = 안 어울림

점수 (서비스 Scoring.kt 기준 상품 점수, midterm_common.tag_points + 이미지 10)
  서비스            tag_points + 10 × 이미지 유사도(대상 품목 추천 후보 안 0~1 정규화)
  서비스+SPiKE×w    + w × SPiKE 코사인(대상 품목 추천 후보 중 벡터 있는 상품 안 0~1 정규화)
  SPiKE 벡터가 없는 후보 = 중립 (벡터 있는 대상 품목 추천 후보들의 평균, 서비스와 같은 처리)

하위 명령 (interior-data 폴더에서)
    PYTHONPATH=scripts .venv/bin/python scripts/room_pair_fit.py pool
    PYTHONPATH=scripts .venv/bin/python scripts/room_pair_fit.py label     # Claude 호출 (키는 .env, 출력 안 함)
    PYTHONPATH=scripts .venv/bin/python scripts/room_pair_fit.py eval      # → interim/v4eval/report_room_pairs.txt
"""
import argparse
import base64
import io
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from midterm_common import (bootstrap_ci, load_image, load_products, load_spike, load_text, minmax, ndcg_at_k,
                            tag_points)

PAIRS = [("Desks", "Desk Chairs"), ("Desks", "Bookcases"), ("Beds", "Nightstands"), ("Beds", "Dressers")]
N_ANCHORS, N_CANDIDATES = 7, 10
SPIKE_WEIGHTS = [3, 6, 10]
ANCHOR_OK = {"Desks": re.compile(r"\bdesk", re.I),
             "Beds": re.compile(r"\bbed\b(?! rest)|bed ?frame|daybed|bunk|loft bed|platform", re.I)}
# 이름에 bed 가 들어가도 침대가 아닌 상품 (침대 다리 받침 "Under Bed Storage Risers" 등)
ANCHOR_NOT = re.compile(r"riser|under ?bed|bed rest|bedside|bed ?skirt|tray", re.I)
POOL = Path("interim/v4eval/room_pair_pool.json")
LABELS = Path("interim/v4eval/room_pair_labels_claude.json")
REPORT = Path("interim/v4eval/report_room_pairs.txt")
MODEL = "claude-opus-5-5"
PRICE = {"in": 4.0, "out": 20.0}   # $/MTok


class Scorer:
    """기준 상품 a 에 대해 대상 품목 후보 점수. 정규화 범위 = 대상 품목 추천 후보"""

    def __init__(self, products, image, text, spike):
        self.p, self.image, self.text, self.spike = products, image, text, spike
        self.cat_ids = defaultdict(list)
        for i, p in products.items():
            if p["recommendable"] and image.has(i):
                self.cat_ids[p["cat"]].append(i)

    def scores(self, a, target, ids):
        all_ids = self.cat_ids[target]
        img_all = self.image.sims(self.image.get(a["id"]), all_ids)
        sp_all = self.spike.sims(self.spike.get(a["id"]), all_ids)
        lo_i, hi_i = np.nanmin(img_all), np.nanmax(img_all)
        lo_s, hi_s = np.nanmin(sp_all), np.nanmax(sp_all)
        mean_s = float(np.nanmean(sp_all))
        img = self.image.sims(self.image.get(a["id"]), ids)
        sp = self.spike.sims(self.spike.get(a["id"]), ids)
        covered = ~np.isnan(sp)
        sp = np.where(covered, sp, mean_s)                     # 중립
        out = {
            "img": img, "img_n": (img - lo_i) / (hi_i - lo_i),
            "text": self.text.sims(self.text.get(a["id"]), ids),
            "spike": sp, "spike_n": (sp - lo_s) / (hi_s - lo_s), "covered": covered,
            "tag": np.array([tag_points(a, self.p[c]) for c in ids]),
        }
        out["service"] = out["tag"] + 10 * out["img_n"]
        return out


def load_all():
    products = load_products()
    return products, load_image(), load_text(), load_spike("room")


def pool_cmd(args):
    rng = random.Random(2026)
    products, image, text, spike = load_all()
    sc = Scorer(products, image, text, spike)
    pool = []
    anchors_of = {}
    for acat in sorted({a for a, _ in PAIRS}):
        items = [p for p in products.values() if p["cat"] == acat and p["recommendable"]
                 and image.has(p["id"]) and text.has(p["id"]) and spike.has(p["id"])]
        median = np.median([p["reviews"] for p in items])
        by_style = defaultdict(list)
        for p in sorted(items, key=lambda p: -p["reviews"]):
            if p["reviews"] >= median and ANCHOR_OK[acat].search(p["name"]) and not ANCHOR_NOT.search(p["name"]):
                by_style[next(iter(sorted(p["styles"])), "(없음)")].append(p)
        styles = sorted(by_style, key=lambda s: -len(by_style[s]))
        # 짝마다 다른 기준 상품 7개 (같은 책상이 두 짝에 겹치지 않게 14개를 뽑아 나눈다)
        n_need = N_ANCHORS * sum(a == acat for a, _ in PAIRS)
        chosen = []
        while len(chosen) < n_need:
            for s in styles:
                rest = [p for p in by_style[s] if p not in chosen]
                if rest and len(chosen) < n_need:
                    chosen.append(rng.choice(rest[:30]))
        rng.shuffle(chosen)
        anchors_of[acat] = chosen
    used = defaultdict(int)
    for acat, tcat in PAIRS:
        anchors = anchors_of[acat][used[acat]:used[acat] + N_ANCHORS]
        used[acat] += N_ANCHORS
        cands_all = [i for i in sc.cat_ids[tcat] if text.has(i)]
        for a in anchors:
            s = sc.scores(a, tcat, cands_all)
            spike_rank = np.where(s["covered"], s["spike"], -np.inf)
            orders = {"image": np.argsort(-s["img"]), "tag": np.argsort(-(s["tag"] + 1e-9 * np.array(
                [products[c]["reviews"] for c in cands_all]))), "text": np.argsort(-s["text"]),
                "spike": np.argsort(-spike_rank), "service": np.argsort(-s["service"])}
            chosen, rank = [], 0
            while len(chosen) < N_CANDIDATES - 1:
                for m in rng.sample(list(orders), len(orders)):
                    k = int(orders[m][rank])
                    if k not in chosen and len(chosen) < N_CANDIDATES - 1:
                        chosen.append(k)
                rank += 1
            chosen.append(rng.choice([k for k in range(len(cands_all)) if k not in chosen]))
            rng.shuffle(chosen)
            pool.append({"anchor": a["id"], "anchor_cat": acat, "target_cat": tcat,
                         "candidates": [cands_all[k] for k in chosen]})
            cov = sum(spike.has(cands_all[k]) for k in chosen)
            print(f"{acat}→{tcat:<12} {a['name'][:50]:<50} 후보 SPiKE 있음 {cov}/10")
    POOL.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"과제 {len(pool)}개 → {POOL}")


GUIDE = """You are an interior designer judging product combinations for a home furnishing service.
Image 0 is the ANCHOR product (a {acat} item). Images 1-10 are candidate {tcat} items.
For each candidate, judge how well it would go with the anchor when placed together in the same room
(style, color, material and overall look harmony). Ignore price, brand and exact size.
Score each candidate: 2 = goes well together, 1 = acceptable, 0 = does not go well.
Respond with JSON only: {{"1": score, "2": score, ..., "10": score}}"""


def img_block(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def label_cmd(args):
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv()  # 키는 출력하지 않는다
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    tin = tout = 0
    for n, t in enumerate(pool, 1):
        if all(f"{t['anchor']}|{c}" in labels for c in t["candidates"]):
            continue
        content = [{"type": "text", "text": "Image 0 (anchor):"}, img_block(f"images/{t['anchor']}.jpg")]
        for k, c in enumerate(t["candidates"], 1):
            content += [{"type": "text", "text": f"Image {k}:"}, img_block(f"images/{c}.jpg")]
        content.append({"type": "text", "text": GUIDE.format(acat=t["anchor_cat"], tcat=t["target_cat"])})
        msg = client.messages.create(model=MODEL, max_tokens=8000, messages=[{"role": "user", "content": content}])
        tin += msg.usage.input_tokens
        tout += msg.usage.output_tokens
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        scores = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        for k, c in enumerate(t["candidates"], 1):
            labels[f"{t['anchor']}|{c}"] = int(scores[str(k)])
        LABELS.write_text(json.dumps(labels, indent=1))
        print(f"{n}/{len(pool)} {t['anchor_cat']}→{t['target_cat']:<12} " + " ".join(str(scores[str(k)]) for k in range(1, 11)))
    print(f"토큰 입력 {tin:,} 출력 {tout:,} → 약 ${tin / 1e6 * PRICE['in'] + tout / 1e6 * PRICE['out']:.2f}")


def report(title, per, groups=None, base="서비스"):
    lines = [f"\n### {title} (과제 {len(per[base])}개)", f"{'방법':<18}{'NDCG@5':>8}   서비스 대비 (95% 구간)"]
    for m in per:
        diff = np.array(per[m]) - np.array(per[base])
        ci = ""
        if m != base:
            lo, hi = bootstrap_ci(diff)
            ci = f"   {diff.mean():+.3f} ({lo:+.3f} ~ {hi:+.3f})"
        lines.append(f"{m:<18}{np.mean(per[m]):>8.3f}{ci}")
    for g, idx in (groups or {}).items():
        lines.append(f"   [{g}, 과제 {len(idx)}개] " + "  ".join(f"{m}: {np.mean([per[m][i] for i in idx]):.2f}" for m in per))
    return lines


def eval_cmd(args):
    products, image, text, spike = load_all()
    sc = Scorer(products, image, text, spike)
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    labels = json.loads(LABELS.read_text())
    per, per_cov = defaultdict(list), defaultdict(list)
    groups, groups_cov = defaultdict(list), defaultdict(list)
    n_cand = n_cov = 0
    lab_dist = defaultdict(int)
    for t in pool:
        a = products[t["anchor"]]
        ids = [c for c in t["candidates"] if f"{a['id']}|{c}" in labels]
        s = sc.scores(a, t["target_cat"], ids)
        lab = np.array([labels[f"{a['id']}|{c}"] for c in ids])
        rev = np.array([products[c]["reviews"] for c in ids])
        for v in lab:
            lab_dist[int(v)] += 1
        n_cand += len(ids)
        n_cov += int(s["covered"].sum())
        methods = {"서비스": s["service"], "사진": s["img"], "태그 규칙": s["tag"], "텍스트": s["text"], "SPiKE": s["spike"]}
        for w in SPIKE_WEIGHTS:
            methods[f"서비스+SPiKE×{w}"] = s["service"] + w * s["spike_n"]
        g = f"{t['anchor_cat']}→{t['target_cat']}"

        def ndcg(score, mask):
            order = sorted(np.flatnonzero(mask), key=lambda k: (score[k], rev[k]), reverse=True)
            return ndcg_at_k([int(lab[k]) for k in order])
        if lab.any():
            groups[g].append(len(per["서비스"]))
            for m, v in methods.items():
                per[m].append(ndcg(v, np.ones(len(ids), bool)))
        cov = s["covered"]
        if cov.sum() >= 5 and lab[cov].any():
            groups_cov[g].append(len(per_cov["서비스"]))
            for m, v in methods.items():
                per_cov[m].append(ndcg(v, cov))
    lines = ["방 꾸미기 「상품 → 상품」 어울림 NDCG@5",
             "※ 라벨은 사람이 아니라 Claude(claude-opus-5-5) 판단(대리 라벨)입니다. 2 = 잘 어울림, 1 = 무난, 0 = 안 어울림",
             f"   라벨 분포: 2점 {lab_dist[2]}  1점 {lab_dist[1]}  0점 {lab_dist[0]}",
             "   SPiKE 벡터 없는 후보 = 중립(대상 품목 추천 후보 중 벡터 있는 상품 평균), 정규화 범위 = 대상 품목 추천 후보",
             f"   후보 중 SPiKE 벡터 있음 {n_cov}/{n_cand}개"]
    lines += report("① 전체 (짝별 포함)", per, groups)
    lines += report("② SPiKE 벡터가 있는 후보만 (5개 이상 남은 과제)", per_cov, groups_cov)
    text_out = "\n".join(lines)
    print(text_out)
    REPORT.write_text(text_out + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "label", "eval"])
    a = ap.parse_args()
    {"pool": pool_cmd, "label": label_cmd, "eval": eval_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
