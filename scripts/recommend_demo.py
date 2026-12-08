"""
어울림 추천 시제품.

기준 상품(예: 식탁) 하나를 주면,
  ① 품목 연결표로 함께 추천할 카테고리를 정하고 (의자, 테이블 매트, 수저 ...)
  ② 카테고리마다 기준 상품과 스타일·마감·색상·소재·가격대·브랜드를 많이 공유하는 상품을 고르고
  ③ 추천 이유와 함께 HTML 페이지로 보여 준다.

지금은 build_kg.py 로 만든 지식그래프(out/interior/raw)에 들어 있는 상품만 대상으로 한다.
태깅이 더 진행됐다면 build_kg.py 를 먼저 다시 돌리면 후보가 늘어난다.

실행 (interior-data 폴더에서):
    python scripts/recommend_demo.py                       # 식탁 3개를 무작위로 골라 추천
    python scripts/recommend_demo.py --anchor-category Chairs
    python scripts/recommend_demo.py --anchor B0XXXXXXX     # 특정 상품 기준
    python -m http.server 8000  →  http://localhost:8000/demo_recs.html
"""
import argparse
import csv
import html
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# 어느 버전의 지식그래프를 쓸지 환경 변수로 고를 수 있게 (예: KG_DIR=out/interior_v2/raw)
KG_DIR = Path(os.getenv("KG_DIR", "out/interior_v2/raw"))
# 데이터 폴더도 환경 변수로 (다이닝만: interim, 다이닝+방 꾸미기 합본: DATA_DIR=interim/v3)
DATA_DIR = Path(os.getenv("DATA_DIR", "interim"))
ITEMS_META = DATA_DIR / "items_normalized.jsonl"
PAIRS_FILE = Path(os.getenv("PAIRS_FILE", "interim/category_pairs.csv"))  # v4a: interim/v4a/category_pairs.csv
ROOM_PAIRS_FILE = Path("interim/room/category_pairs.csv")
IMAGE_EMB = DATA_DIR / "image_emb.npy"
IMAGE_EMB_IDS = DATA_DIR / "image_emb_ids.json"
OUT_HTML = Path("demo_recs.html")
TOP_N = 5
# 이미지 유사도 가중치: 후보 카테고리 안에서 0~1로 정규화한 뒤 곱함
# (사람이 판단한 어울림 평가: 3 → 6 → 10으로 갈수록 좋아졌고, 10에서 NDCG@5 0.801로 가장 높음)
IMAGE_WEIGHT = 10.0
# "잘 어울려요" 줄: 어울림 점수 순 (인기는 동점일 때만)
#  - 구매 기록 평가에서는 인기를 섞는 게 좋았지만, 사람이 판단한 어울림 평가에서는
#    인기순이 무작위보다도 낮았고(P@3 35%), 어울림만 쓴 방식이 가장 좋았음(P@3 68%)
ALPHA = 0.0
# 카테고리 안에서 인기 상위 20%가 아닌 상품을 '숨은 상품'으로 표시
HEAD_QUANTILE = 0.8
# "많이 찾는 어울림" 줄: 어울림 점수가 카테고리 1위의 이 비율 이상인 상품만
POPULAR_MIN_RATIO = 0.85
# 두 번째 줄은 어울림이 눈에 띄게 떨어져서 기본은 끔 (첫 줄이 이미 어울림 기준 + 숨은 상품 표시)
SHOW_POPULAR_ROW = False

# ── 품목 연결표 규칙 ─────────────────────────────
# 가구 → 가구: 데이터 기준 (리프트, 함께 산 사용자 수)
MIN_LIFT, MIN_USERS = 1.5, 50
# 식사 세팅 품목: 가구를 기준으로 할 때 함께 제안할 테이블 위 품목
TABLE_SETTING = ["Tablecloths", "Table Runners", "Place Mats", "Cloth Napkins",
                 "Dinnerware", "Flatware Sets", "Tumblers & Water Glasses",
                 "Wine & Champagne Glasses", "Serveware", "Cups, Mugs, & Saucers"]
# 식사 공간 꾸미기와 결이 다른 품목은 추천에서 제외
EXCLUDED = {"Cocktail Drinkware", "Beer Glasses", "Beer Mugs & Steins", "Growlers",
            "Liqueur & Spirits Glasses", "Sake Sets", "Sake Cups", "Kiddush Cups & Sets",
            "Punch Bowls", "Condiment Squeeze Bottles", "Egg Cups"}

# ── 방 꾸미기 품목 연결표 ─────────────────────────
# 묶음마다 함께 추천할 수 있는 품목(허용 목록)을 정하고, 그 안에서는 함께 산 기록(리프트) 순서로 정렬한다.
# (방 꾸미기 리뷰 273만 개 기준: 책장→북엔드, 책상↔사무용 의자, 서랍장↔협탁이 각각 1위)
ROOM_SCOPES = {"bedroom_furniture", "office_furniture", "bedding", "decor", "lighting"}
BEDDING = ["Comforter Sets", "Duvet Cover Sets", "Quilt Sets", "Throw Pillow Covers", "Throws"]
BEDROOM_DECOR = ["Area Rugs", "Curtains", "Wall Art", "Wall Mirrors", "Artificial Plants", "Desk Clocks",
                 "String Lights", "Candleholders", "Vases", "Picture Frames", "Wall Clocks", "Floating Shelves"]
DESK_DECOR = ["Bookends", "Picture Frames", "Desk Clocks", "Vases", "Artificial Plants", "Floating Shelves",
              "Wall Art", "Wall Clocks", "String Lights", "Area Rugs", "Wall Mirrors", "Candleholders"]
ROOM_FURNITURE = ["Beds", "Nightstands", "Dressers", "Vanities", "Desks", "Desk Chairs", "Bookcases"]
ROOM_ALLOWED = {
    # 침대·협탁·서랍장·화장대 → 다른 침실 가구 + 침구 + 침실 소품
    "bedroom_furniture": ["Beds", "Nightstands", "Dressers", "Vanities"] + BEDDING + BEDROOM_DECOR,
    # 책상·의자·책장 → 다른 작업 공간 가구 + 책상 위·벽 소품
    "office_furniture": ["Desks", "Desk Chairs", "Bookcases"] + DESK_DECOR,
    # 침구 → 다른 침구 + 침실 가구 + 침실 소품
    "bedding": BEDDING + ["Beds", "Nightstands", "Dressers"] + BEDROOM_DECOR,
    # 소품·조명 → 다른 소품 + 가구
    "decor": ROOM_FURNITURE + BEDROOM_DECOR + DESK_DECOR + ["Throw Pillow Covers", "Throws"],
    "lighting": ROOM_FURNITURE + BEDROOM_DECOR + BEDDING,
}
ROOM_MAX_TARGETS = 10

# ── 어울림 점수 가중치 ───────────────────────────
WEIGHTS = {"has_style": 3.0, "has_finish": 2.0, "has_color": 3.0,
           "made_of": 1.5, "in_price_range": 1.0, "by_brand": 1.0}
PRICE_ORDER = {"Budget": 0, "Mid-Range": 1, "Premium": 2, "Luxury": 3}

# ── 후보 품질 필터 ───────────────────────────────
# 평점이 낮거나 평가 수가 너무 적은 상품은 추천 후보에서 뺀다
MIN_AVG_RATING = 4.0
MIN_RATING_COUNT = 20
# 시즌·행사·업소용 상품은 일상적인 식사 공간 꾸미기와 결이 달라 기본적으로 뺀다
# - 단어 단위로 비교한다. 예전 부분 문자열 방식은 "easter"가 "Eastern"에 걸려 멀쩡한 상품을 빼고 있었다
# - 복수형(-s, -es)도 걸러낸다 (restaurants, weddings, banquets ...)
# - 넣었다가 뺌 단어: parties(일반 식탁보가 "for Parties"를 검색어로 씀), shamrock(Fiesta 색상 이름),
#   ornament(무늬 이름) → check_occasion_filter.py 로 확인한 오탐
OCCASION_WORDS = [
    "christmas", "xmas", "halloween", "thanksgiving", "easter", "valentine", "st patrick",
    "hanukkah", "holiday", "baby shower", "bridal", "birthday",
    "disposable", "compostable", "paperboard", "banquet", "catering", "bulk",
    "spandex", "fitted",
    # 추가: 추천 API 확인 중 발견된 시즌 상품 (Lighted Snow Table Runner, Lenox Holly Damask Napkin)
    "snow", "snowflake", "snowman", "lighted", "holly", "santa", "reindeer", "gingerbread",
    "poinsettia", "mistletoe", "nutcracker", "pumpkin", "spooky", "witch",
    "patriotic", "4th of july", "fourth of july", "new year", "mardi gras",
]
# 단어가 붙어 있는 브랜드·업소용 표현 (Restaurantware, PartyDelight, Weddingstar) 과 대량 포장(Pack of 50 이상)
OCCASION_PREFIXES = ["restaurant", "party", "wedding"]
OCCASION_EXTRA = [r"pack of (?:[5-9]\d|\d{3,})"]
OCCASION_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(
        [re.escape(w) + r"(?:s|es)?" for w in OCCASION_WORDS]
        + [re.escape(p) + r"\w*" for p in OCCASION_PREFIXES]
        + OCCASION_EXTRA
    )
    + r")\b"
)


def is_good_candidate(it):
    if (it.get("average_rating") or 0) < MIN_AVG_RATING:
        return False
    if (it.get("rating_number") or 0) < MIN_RATING_COUNT:
        return False
    title = (it.get("title") or "").lower()
    return OCCASION_PATTERN.search(title) is None


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ① 지식그래프 불러오기
def load_kg():
    aux_name = {r["aux_id"]: r["name"] for r in read_csv(KG_DIR / "auxs.csv")}
    attrs = defaultdict(lambda: defaultdict(set))   # item -> relation -> {aux_id}
    shade_base = {}
    for r in read_csv(KG_DIR / "kg.csv"):
        if r["relation"] == "shade_of":
            shade_base[r["head"]] = r["tail"]
        elif r["head_type"] == "item":
            attrs[r["head"]][r["relation"]].add(r["tail"])
    item_cat = {}
    for iid, rels in attrs.items():
        cats = rels.get("in_category")
        if cats:
            item_cat[iid] = aux_name[next(iter(cats))]
    popularity = Counter(json.loads(l)["item_id"] for l in (KG_DIR / "interactions.jsonl").open(encoding="utf-8"))
    return aux_name, attrs, shade_base, item_cat, popularity


# ② 품목 연결표
def build_complements(all_cats, cat_scope):
    pairs = defaultdict(list)
    rows = read_csv(PAIRS_FILE) + (read_csv(ROOM_PAIRS_FILE) if ROOM_PAIRS_FILE.exists() else [])
    for r in rows:
        a, b, users, lift = r["category_a"], r["category_b"], int(r["users_both"]), float(r["lift"])
        pairs[a].append((b, users, lift))
        pairs[b].append((a, users, lift))

    def room_targets(anchor_cat):
        allowed = ROOM_ALLOWED[cat_scope[anchor_cat]]
        lift_of = {other: lift for other, _, lift in pairs[anchor_cat]}
        # 함께 산 기록이 있는 품목은 리프트 순, 기록이 없는 품목은 허용 목록 순서로 뒤에 붙인다
        ordered = sorted((c for c in allowed if c in lift_of), key=lambda c: -lift_of[c])
        ordered += [c for c in allowed if c not in lift_of]
        seen, final = set(), []
        for c in ordered:
            if c != anchor_cat and c in all_cats and c not in seen:
                seen.add(c)
                final.append(c)
        return final[:ROOM_MAX_TARGETS]

    def targets(anchor_cat):
        if cat_scope.get(anchor_cat) in ROOM_SCOPES:
            return room_targets(anchor_cat)
        result = []
        if cat_scope.get(anchor_cat) == "dining_furniture":
            # 가구끼리는 데이터 기준
            for other, users, lift in sorted(pairs[anchor_cat], key=lambda x: -x[2]):
                if cat_scope.get(other) == "dining_furniture" and lift >= MIN_LIFT and users >= MIN_USERS:
                    result.append(other)
            # 테이블 위 품목은 식사 세팅 목록
            result += TABLE_SETTING
        else:
            # 식기·린넨 기준: 식사 세팅 품목 + 데이터상 함께 많이 산 품목
            result += TABLE_SETTING
            for other, users, lift in sorted(pairs[anchor_cat], key=lambda x: -x[2]):
                if lift >= 1.2 and users >= MIN_USERS and other not in result:
                    result.append(other)
        seen, final = set(), []
        for c in result:
            if c != anchor_cat and c not in EXCLUDED and c in all_cats and c not in seen:
                seen.add(c)
                final.append(c)
        return final[:8]

    return targets


# ③ 어울림 점수 (점수 + 이유)
def compat(anchor, cand, attrs, shade_base, aux_name):
    A, B = attrs[anchor], attrs[cand]
    score, reasons = 0.0, []
    for rel, w in WEIGHTS.items():
        shared = A.get(rel, set()) & B.get(rel, set())
        if rel == "has_color":
            # 큰 색상 기준 겹치는 비율 (투톤끼리 두 색 모두 맞으면 1, 한 색만 맞으면 0.5)
            # 사람이 판단한 어울림 평가에서 NDCG@5 0.801 → 0.824 (가중치 3일 때)
            base_a = {shade_base.get(c, c) for c in A.get(rel, set())}
            base_b = {shade_base.get(c, c) for c in B.get(rel, set())}
            if base_a and base_b:
                common = base_a & base_b
                ratio = len(common) / max(len(base_a), len(base_b))
                if ratio > 0:
                    score += w * ratio
                    reasons.append("색상 " + "/".join(aux_name[c] for c in common)
                                   + (" (투톤 일치)" if len(common) >= 2 else ""))
            continue
        if rel == "in_price_range":
            pa = [PRICE_ORDER.get(aux_name[x]) for x in A.get(rel, set())]
            pb = [PRICE_ORDER.get(aux_name[x]) for x in B.get(rel, set())]
            if pa and pb:
                gap = abs(pa[0] - pb[0])
                if gap == 0:
                    score += w
                    reasons.append(f"같은 가격대({aux_name[next(iter(A[rel]))]})")
                elif gap == 1:
                    score += w * 0.5
            continue
        if shared:
            score += w
            label = {"has_style": "스타일", "has_finish": "마감", "made_of": "소재", "by_brand": "브랜드"}[rel]
            reasons.append(f"{label} " + "/".join(aux_name[s] for s in shared))
    return score, reasons


def describe(iid, attrs, aux_name):
    parts = []
    for rel in ("has_style", "has_finish", "has_color", "made_of", "in_price_range"):
        vals = [aux_name[x] for x in attrs[iid].get(rel, set())]
        if vals:
            parts.append("/".join(vals))
    return " · ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor", help="기준 상품 ID")
    parser.add_argument("--anchor-category", default="Tables", help="무작위로 고를 기준 카테고리")
    parser.add_argument("--n", type=int, default=3, help="무작위 기준 상품 개수")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-image", action="store_true", help="이미지 유사도 없이 속성 점수만 (비교용)")
    args = parser.parse_args()

    aux_name, attrs, shade_base, item_cat, popularity = load_kg()

    # 이미지 임베딩 (정규화되어 있어 내적 = 코사인 유사도)
    use_image = not args.no_image and IMAGE_EMB.exists()
    if use_image:
        emb = np.load(IMAGE_EMB).astype(np.float32)
        emb_index = {iid: i for i, iid in enumerate(json.loads(IMAGE_EMB_IDS.read_text()))}
    print(f"이미지 유사도: {'사용' if use_image else '사용 안 함'}")
    meta, cat_scope = {}, {}
    with ITEMS_META.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            cat_scope[it["category_fine"]] = it["scope"]
            if it["item_id"] in attrs:
                meta[it["item_id"]] = it
    by_cat = defaultdict(list)
    filtered_out = 0
    for iid, cat in item_cat.items():
        if iid in meta and is_good_candidate(meta[iid]):
            by_cat[cat].append(iid)
        else:
            filtered_out += 1
    print(f"품질 필터로 제외된 후보: {filtered_out:,}개 "
          f"(평점 {MIN_AVG_RATING} 미만, 평가 {MIN_RATING_COUNT}개 미만, 시즌·행사·업소용)")
    targets_of = build_complements(set(by_cat), cat_scope)

    if args.anchor:
        anchors = [args.anchor]
    else:
        pool = by_cat.get(args.anchor_category, [])
        random.seed(args.seed)
        anchors = random.sample(pool, min(args.n, len(pool)))
    print(f"지식그래프 상품 {len(attrs):,}개 / 기준 상품 {len(anchors)}개\n")

    sections = []
    long_tail = set()
    for anchor in anchors:
        a_cat = item_cat[anchor]
        print(f"■ 기준: [{a_cat}] {meta[anchor]['title'][:70]}")
        print(f"   속성: {describe(anchor, attrs, aux_name)}")
        rows = []
        for t_cat in targets_of(a_cat):
            cands = by_cat.get(t_cat, [])
            # 후보 카테고리 안에서 이미지 유사도를 0~1로 정규화
            #  (식탁과 의자처럼 종류가 다르면 절대값이 낮아서, 카테고리 안에서의 상대 순위로 본다)
            img_score = {}
            if use_image and anchor in emb_index:
                idx = [emb_index[c] for c in cands if c in emb_index]
                if idx:
                    sims = emb[idx] @ emb[emb_index[anchor]]
                    lo, hi = float(sims.min()), float(sims.max())
                    for c, sim in zip([c for c in cands if c in emb_index], sims):
                        img_score[c] = (float(sim) - lo) / (hi - lo) if hi > lo else 0.0
            scored = []
            for cand in cands:
                s, why = compat(anchor, cand, attrs, shade_base, aux_name)
                if cand in img_score:
                    s += IMAGE_WEIGHT * img_score[cand]
                    why = why + [f"이미지 유사 {img_score[cand]:.2f}"]
                scored.append((s, popularity[cand], cand, why))
            if not scored:
                continue

            # ① 기본 추천: 어울림 점수 순, 동점이면 리뷰 많은 순
            by_fit = sorted(scored, key=lambda x: (-x[0], -x[1]))
            main = by_fit[:TOP_N]
            main_ids = {c for _, _, c, _ in main}

            # 카테고리 인기 상위 20%에 들지 않는 상품 = 숨은 상품 (카드에 표시)
            head_cut = float(np.quantile([p for _, p, _, _ in scored], HEAD_QUANTILE))
            long_tail.update(c for _, p, c, _ in scored if p <= head_cut)

            # ② 많이 찾는 어울림: 어울림이 1위의 85% 이상이면서 실제로 리뷰가 많은(카테고리 상위 20%) 상품만
            #  작은 카테고리에서 덜 어울리는 상품이 채워지지 않도록 고정 개수 대신 점수 기준을 쓴다.
            #  조건을 만족하는 상품이 없으면 이 줄은 보여 주지 않는다.
            best_fit = by_fit[0][0]
            hidden = sorted(
                [x for x in by_fit
                 if x[2] not in main_ids and x[0] >= POPULAR_MIN_RATIO * best_fit and x[1] > head_cut],
                key=lambda x: (-x[1], -x[0]))[:TOP_N]
            if not SHOW_POPULAR_ROW:
                hidden = []

            rows.append((t_cat, main, hidden))
            print(f"   - {t_cat}")
            print("       잘 어울려요   : " + " | ".join(f"{meta[c]['title'][:28]}(리뷰 {p})" for _, p, c, _ in main[:3]))
            if hidden:
                print("       많이 찾는 어울림: " + " | ".join(f"{meta[c]['title'][:28]}(리뷰 {p})" for _, p, c, _ in hidden[:3]))
        sections.append((anchor, rows))
        print()

    # ④ HTML 페이지 만들기
    def card(iid, score=None, why=None, reviews=None, mode="fit"):
        title = html.escape(meta[iid]["title"][:80])
        info = html.escape(describe(iid, attrs, aux_name))
        extra = ""
        if score is not None:
            head = f"<div class='score'>어울림 {score:.1f}점</div>"
            badge = "<span class='badge'>숨은 상품</span>" if iid in long_tail else ""
            extra = (head + f"<div class='rev'>리뷰 {reviews}개 {badge}</div>"
                     f"<div class='why'>{html.escape(', '.join(why) or '공유 속성 없음')}</div>")
        return (f"<div class='card'><img src='images/{iid}.jpg' loading='lazy'>"
                f"<div class='t'>{title}</div><div class='info'>{info}</div>{extra}</div>")

    body = []
    for anchor, rows in sections:
        body.append(f"<section><h2>기준 상품 · {html.escape(item_cat[anchor])}</h2>"
                    f"<div class='anchor'>{card(anchor)}</div>")
        for t_cat, main, hidden in rows:
            body.append(f"<h3>{html.escape(t_cat)}</h3>")
            body.append("<div class='label'>이 상품과 잘 어울려요</div><div class='row'>"
                        + "".join(card(c, s, why, p) for s, p, c, why in main) + "</div>")
            if hidden:
                body.append("<div class='label hidden'>많이 찾는 어울림 · 잘 어울리면서 리뷰가 많은 상품</div><div class='row'>"
                            + "".join(card(c, s, why, p) for s, p, c, why in hidden) + "</div>")
        body.append("</section>")

    page = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>어울림 추천 시제품</title>
<style>
body {{ font-family: -apple-system, sans-serif; margin: 24px; background: #f7f7f7; color: #222; }}
section {{ background: #fff; padding: 20px; border-radius: 12px; margin-bottom: 28px; }}
h2 {{ margin-top: 0; }} h3 {{ margin: 18px 0 8px; font-size: 15px; }}
.row {{ display: flex; gap: 12px; overflow-x: auto; }}
.card {{ width: 180px; flex: none; border: 1px solid #e3e3e3; border-radius: 10px; padding: 8px; background: #fff; }}
.anchor .card {{ width: 260px; border: 2px solid #2b6cb0; }}
.card img {{ width: 100%; height: 160px; object-fit: contain; }}
.anchor .card img {{ height: 240px; }}
.t {{ font-size: 12px; margin-top: 6px; line-height: 1.3; }}
.info {{ font-size: 11px; color: #666; margin-top: 4px; }}
.score {{ font-weight: 700; margin-top: 6px; color: #2b6cb0; }}
.why {{ font-size: 11px; color: #444; margin-top: 2px; }}
.rev {{ font-weight: 400; color: #888; font-size: 11px; }}
.label {{ font-size: 12px; font-weight: 600; color: #2b6cb0; margin: 6px 0; }}
.label.hidden {{ color: #b7791f; }}
.badge {{ background: #fefcbf; color: #975a16; border-radius: 4px; padding: 1px 5px; font-size: 10px; margin-left: 4px; }}
</style></head><body><h1>어울림 추천 시제품</h1>{''.join(body)}</body></html>"""
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"→ {OUT_HTML} (python -m http.server 8000 후 http://localhost:8000/{OUT_HTML})")


if __name__ == "__main__":
    main()
