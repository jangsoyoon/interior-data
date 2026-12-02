"""
어울림 추천 평가.

정답: 한 사용자가 서로 어울리는 카테고리의 상품 두 개를 샀다면 (예: 식탁을 먼저, 의자를 나중에)
      먼저 산 상품을 기준으로 주고, 나중에 산 상품이 그 카테고리 전체 후보 중 몇 위에 오는지 본다.

비교하는 점수 방식
  popularity        리뷰가 많은 순 (기준선)
  attr              지식그래프 속성 점수 (recommend_demo.py와 같은 가중치)
  image             CLIP 이미지 유사도만
  attr+image        지금 시제품 (이미지 가중치 3.0)
  attr+image (가격·브랜드 0)   가격대·브랜드 점수를 뺀 버전
  attr+image (이미지 6)       이미지 비중을 두 배로

지표
  HR@10, HR@50   정답이 상위 10개, 50개 안에 들어온 비율
  MRR            정답 순위 역수의 평균 (1위면 1, 10위면 0.1)
  중앙 순위       정답 순위의 중앙값 (작을수록 좋음)
  같은 점수끼리는 평균 순위로 처리 (동점이 많은 속성 점수가 유리하지 않게)

실행 (interior-data 폴더에서):
    python scripts/eval_compat.py > eval_report.txt
"""
import argparse
import json
import random
from collections import Counter, defaultdict

import numpy as np

from recommend_demo import (
    IMAGE_EMB,
    IMAGE_EMB_IDS,
    ITEMS_META,
    KG_DIR,
    PRICE_ORDER,
    build_complements,
    load_kg,
)

COMPONENTS = ["style", "finish", "color", "material", "price", "brand", "image", "popularity"]
REL_OF = {"style": "has_style", "finish": "has_finish", "material": "made_of", "brand": "by_brand"}

VARIANTS = {
    "popularity": {"popularity": 1.0},
    "attr": {"style": 3.0, "finish": 2.0, "color": 2.0, "material": 1.5, "price": 1.0, "brand": 1.0},
    "image": {"image": 1.0},
    "attr+image": {"style": 3.0, "finish": 2.0, "color": 2.0, "material": 1.5, "price": 1.0, "brand": 1.0,
                   "image": 3.0},
    "attr+image (가격·브랜드 0)": {"style": 3.0, "finish": 2.0, "color": 2.0, "material": 1.5, "image": 3.0},
    "attr+image (이미지 6)": {"style": 3.0, "finish": 2.0, "color": 2.0, "material": 1.5, "price": 1.0,
                             "brand": 1.0, "image": 6.0},
}

# 인기도 + 어울림 혼합: 어울림 점수가 인기순 위에 얼마나 더해 주는지 확인
_COMPAT = {"style": 3.0, "finish": 2.0, "color": 2.0, "material": 1.5, "price": 1.0, "brand": 1.0, "image": 3.0}
for _alpha in (0.1, 0.25, 0.5):
    VARIANTS[f"인기 + 어울림×{_alpha}"] = {"popularity": 1.0, **{k: v * _alpha for k, v in _COMPAT.items()}}


class CategoryFeatures:
    """카테고리 하나의 후보 상품들을 행렬로 만들어, 기준 상품과의 공유 여부를 한 번에 계산한다."""

    def __init__(self, items, attrs, shade_base, aux_name, emb, emb_index, popularity):
        self.items = items
        self.pos = {iid: i for i, iid in enumerate(items)}
        n = len(items)
        self.mats = {}
        for comp, rel in REL_OF.items():
            self.mats[comp] = self._onehot([attrs[i].get(rel, set()) for i in items])
        colors = [attrs[i].get("has_color", set()) for i in items]
        self.mats["color"] = self._onehot(colors)
        self.mats["color_base"] = self._onehot([{shade_base.get(c, c) for c in cs} for cs in colors])
        self.price = np.array([
            PRICE_ORDER.get(aux_name[next(iter(attrs[i]["in_price_range"]))], -1)
            if attrs[i].get("in_price_range") else -1 for i in items])
        self.has_emb = np.array([i in emb_index for i in items])
        self.emb = np.zeros((n, emb.shape[1]), dtype=np.float32)
        for k, iid in enumerate(items):
            if iid in emb_index:
                self.emb[k] = emb[emb_index[iid]]
        self.pop = np.log1p(np.array([popularity[i] for i in items], dtype=np.float32))
        # 카테고리 안에서 인기 상위 20% = 머리(head), 나머지 = 긴 꼬리(long tail)
        cut = np.quantile(self.pop, 0.8) if n else 0
        self.is_head = self.pop > cut

    @staticmethod
    def _onehot(sets):
        vocab = {v: k for k, v in enumerate(sorted({v for s in sets for v in s}))}
        mat = np.zeros((len(sets), max(len(vocab), 1)), dtype=bool)
        for r, s in enumerate(sets):
            for v in s:
                mat[r, vocab[v]] = True
        return mat, vocab

    def _shared(self, comp, values):
        mat, vocab = self.mats[comp]
        idx = [vocab[v] for v in values if v in vocab]
        if not idx:
            return np.zeros(len(self.items), dtype=np.float32)
        return mat[:, idx].any(axis=1).astype(np.float32)

    def components(self, anchor, attrs, shade_base, aux_name, anchor_emb):
        A = attrs[anchor]
        comp = {c: self._shared(c, A.get(REL_OF[c], set())) for c in REL_OF}
        exact = self._shared("color", A.get("has_color", set()))
        base = self._shared("color_base", {shade_base.get(c, c) for c in A.get("has_color", set())})
        comp["color"] = np.maximum(exact, 0.5 * base)
        a_price = (PRICE_ORDER.get(aux_name[next(iter(A["in_price_range"]))], -1)
                   if A.get("in_price_range") else -1)
        price = np.zeros(len(self.items), dtype=np.float32)
        if a_price >= 0:
            gap = np.abs(self.price - a_price)
            price[(self.price >= 0) & (gap == 0)] = 1.0
            price[(self.price >= 0) & (gap == 1)] = 0.5
        comp["price"] = price
        if anchor_emb is not None:
            sims = self.emb @ anchor_emb
            valid = sims[self.has_emb]
            lo, hi = float(valid.min()), float(valid.max())
            img = (sims - lo) / (hi - lo) if hi > lo else np.zeros_like(sims)
            img[~self.has_emb] = 0.0
        else:
            img = np.zeros(len(self.items), dtype=np.float32)
        comp["image"] = img
        comp["popularity"] = self.pop
        return comp


def rank_of(scores, target_pos):
    """동점은 평균 순위로 (1등부터)."""
    t = scores[target_pos]
    greater = int((scores > t).sum())
    equal = int((scores == t).sum()) - 1
    return 1 + greater + equal / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pairs", type=int, default=5000)
    parser.add_argument("--max-pairs-per-user", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-days", type=int, default=None,
                        help="기준 구매 후 이 기간(일) 안에 산 상품만 정답으로 (함께 구성해서 산 가능성이 높은 쌍)")
    args = parser.parse_args()
    random.seed(args.seed)

    aux_name, attrs, shade_base, item_cat, popularity = load_kg()
    emb = np.load(IMAGE_EMB).astype(np.float32)
    emb_index = {iid: i for i, iid in enumerate(json.loads(IMAGE_EMB_IDS.read_text()))}

    cat_scope = {}
    with ITEMS_META.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            cat_scope[it["category_fine"]] = it["scope"]

    by_cat = defaultdict(list)
    for iid, cat in item_cat.items():
        by_cat[cat].append(iid)
    targets_of = build_complements(set(by_cat), cat_scope)

    # ① 정답 쌍 만들기: 같은 사용자가 먼저 산 상품(기준) → 나중에 산 어울리는 카테고리 상품(정답)
    user_hist = defaultdict(list)
    with (KG_DIR / "interactions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["item_id"] in item_cat:
                user_hist[r["user_id"]].append((r.get("timestamp") or 0, r["item_id"]))

    pairs = []
    for hist in user_hist.values():
        hist.sort()
        user_pairs = []
        for i, (ta, a) in enumerate(hist):
            allowed = set(targets_of(item_cat[a]))
            for tb, b in hist[i + 1:]:
                if args.max_days is not None and tb - ta > args.max_days * 86400:
                    break
                if item_cat[b] in allowed:
                    user_pairs.append((a, b))
        random.shuffle(user_pairs)
        pairs.extend(user_pairs[:args.max_pairs_per_user])
    random.shuffle(pairs)
    pairs = pairs[:args.max_pairs]
    print(f"평가 쌍: {len(pairs):,}개 (사용자당 최대 {args.max_pairs_per_user}개"
          f"{f', 기준 구매 후 {args.max_days}일 이내' if args.max_days else ''})")
    print("기준 범위별:", dict(Counter(cat_scope[item_cat[a]] for a, _ in pairs)))
    print()

    # ② 점수 방식별 순위 계산
    features = {}
    ranks = defaultdict(list)          # variant -> [rank]
    ranks_scope = defaultdict(lambda: defaultdict(list))
    cand_sizes = []
    # 추천 목록(상위 10개)의 성격: 긴 꼬리 비율, 평균 인기도, 추천에 한 번이라도 나온 상품 수
    tail_share = defaultdict(list)
    avg_pop = defaultdict(list)
    covered = defaultdict(set)
    evaluated_items = set()
    for a, b in pairs:
        cat = item_cat[b]
        if cat not in features:
            features[cat] = CategoryFeatures(by_cat[cat], attrs, shade_base, aux_name, emb, emb_index, popularity)
        F = features[cat]
        anchor_emb = emb[emb_index[a]] if a in emb_index else None
        comp = F.components(a, attrs, shade_base, aux_name, anchor_emb)
        target_pos = F.pos[b]
        cand_sizes.append(len(F.items))
        scope = cat_scope[item_cat[a]]
        for name, weights in VARIANTS.items():
            scores = sum(w * comp[c] for c, w in weights.items())
            r = rank_of(scores, target_pos)
            ranks[name].append(r)
            ranks_scope[scope][name].append(r)
            top10 = np.argsort(-scores, kind="stable")[:10]
            tail_share[name].append(float((~F.is_head[top10]).mean()))
            avg_pop[name].append(float(np.expm1(F.pop[top10]).mean()))
            covered[name].update(F.items[k] for k in top10)
        evaluated_items.update(F.items)

    # ③ 결과
    def summarize(rs):
        rs = np.array(rs)
        return (np.mean(rs <= 10) * 100, np.mean(rs <= 50) * 100, np.mean(1 / rs), np.median(rs))

    print(f"후보 수 (정답 카테고리 크기): 평균 {np.mean(cand_sizes):.0f}, 중앙값 {np.median(cand_sizes):.0f}")
    print(f"무작위로 골랐을 때 HR@10 기대값: {np.mean([min(10, n) / n for n in cand_sizes]) * 100:.1f}%\n")

    header = f"{'방식':<28}{'HR@10':>8}{'HR@50':>8}{'MRR':>8}{'중앙순위':>10}"
    print("[전체]")
    print(header)
    for name in VARIANTS:
        h10, h50, mrr, med = summarize(ranks[name])
        print(f"{name:<28}{h10:>7.1f}%{h50:>7.1f}%{mrr:>8.3f}{med:>10.0f}")

    for scope in sorted(ranks_scope):
        n = len(next(iter(ranks_scope[scope].values())))
        print(f"\n[기준 상품 범위: {scope}]  ({n:,}쌍)")
        print(header)
        for name in VARIANTS:
            h10, h50, mrr, med = summarize(ranks_scope[scope][name])
            print(f"{name:<28}{h10:>7.1f}%{h50:>7.1f}%{mrr:>8.3f}{med:>10.0f}")

    print("\n[추천 목록의 성격 (상위 10개 기준)]")
    print("  긴 꼬리 비율: 카테고리 인기 상위 20%가 아닌 상품의 비율 (높을수록 숨은 상품을 더 보여 줌)")
    print("  커버리지: 평가한 카테고리 상품 중 한 번이라도 추천에 나온 상품의 비율")
    print(f"{'방식':<28}{'긴꼬리':>8}{'평균리뷰수':>10}{'커버리지':>10}")
    for name in VARIANTS:
        print(f"{name:<28}{np.mean(tail_share[name]) * 100:>7.1f}%{np.mean(avg_pop[name]):>10.1f}"
              f"{len(covered[name]) / len(evaluated_items) * 100:>9.1f}%")


if __name__ == "__main__":
    main()
