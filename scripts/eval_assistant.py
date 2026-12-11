"""
쇼핑 도우미 평가 세트: 이어 묻기에서 도우미가 조건을 지켰는지 실제 가격·스펙·설명 글로 채점한다.

시나리오 (기본 30개, --seed 로 같은 기준 상품을 다시 뽑는다)
  cheaper        "비슷한데 더 저렴한 것"   → 보여 준 상품이 모두 기준보다 15% 이상 싼가
  more_storage   "수납 넉넉한 것"          → 모두 같은 품목이고 수납 점수·서랍+선반이 기준보다 많은가
  lighter        "더 밝은 색"              → 모두 밝기(tone)가 기준보다 밝은가
  smaller        "더 작은 것"              → 모두 바닥 면적(가로×깊이)이 기준보다 15% 이상 작은가
  budget         "10만원 이하 협탁 추천해줘" → 모두 그 품목이고 가격 이하인가
  situation      "고양이 키우는 집에 좋은 러그" 등 상황 질문 → 모두 그 품목이고, 설명 글·리뷰에 근거 낱말이 있고,
                 그 상황에서 피해야 할 소재(소재 태그·이름)가 아닌가. 프롬프트 예시에 없는 상황을 일부러 많이 넣었다
  carry          상황 질문 뒤 "더 저렴한 것" → 도우미가 기준을 그대로 둘지 묻고, "유지"를 고르면
                 그 기준(피할 소재)이 지켜지는가 (묻지 않고 바로 답해도 기준을 지켰으면 통과)

상품 하나라도 조건을 어기면 그 시나리오는 실패. 상품을 하나도 안 보여 주면 '빈 답'(실패로 세되 따로 센다).
결과는 out/eval/assistant_<label>_<시각>.json 에 남는다 (고치기 전 커밋에서 --label before 로 돌려 비교).

실행 (백엔드가 켜져 있어야 한다, interior-data 폴더에서)
    python scripts/eval_assistant.py --label after
    python scripts/eval_assistant.py --label after --n 10 --only more_storage
"""
import argparse
import csv
import json
import random
import re
import time
from datetime import datetime
from pathlib import Path

import requests

BACKEND = Path("out/backend")
OUT_DIR = Path("out/eval")

FOLLOW_UP = {
    "cheaper": "비슷한데 더 저렴한 것",
    "more_storage": "수납 넉넉한 것",
    "lighter": "더 밝은 색",
    "smaller": "더 작은 것",
}
FOLLOW_CATEGORIES = ["Nightstands", "Dressers", "Bookcases", "Desks"]
CATEGORY_KO = {"Nightstands": "협탁", "Dressers": "서랍장", "Bookcases": "책장", "Desks": "책상", "Area Rugs": "러그",
               "Comforter Sets": "이불", "Chairs": "의자", "Curtains": "커튼"}
BUDGETS = [("Nightstands", 100_000), ("Desks", 150_000), ("Bookcases", 120_000), ("Area Rugs", 80_000)]
# (품목, 질문, 근거 낱말, 피할 것: 소재 태그 또는 이름 낱말)
BREAKABLE = {"Glass", "Crystal", "Ceramic", "Porcelain", "Stoneware"}
SITUATIONS = [
    ("Area Rugs", "고양이 키우는 집에 좋은 러그 추천해줘", r"\b(pet|pets|cat|cats|dog|dogs|claw|scratch\w*|fur|hair)\b", {"Leather", "shag"}),
    ("Throws", "강아지 키우는 집 소파에 덮을 블랭킷 추천해줘", r"\b(pet|pets|dog|dogs|cat|cats|fur|hair|machine washable|washable)\b", {"Leather"}),
    ("Chairs", "아이가 있는 집에 튼튼한 식탁 의자 추천해줘", r"\b(kid|kids|child|children|sturdy|durable|stable|solid)\b", {"Glass"}),
    ("Desks", "좁은 원룸에 놓을 책상 추천해줘", r"\b(small|compact|space|apartment|dorm|narrow)\b", set()),
    ("Curtains", "햇빛 완전히 막는 암막 커튼 추천해줘", r"\b(blackout|block\w*|darken\w*|light)\b", set()),
    # ↓ 프롬프트 예시에 없는 상황
    ("Dinnerware", "아이가 쓸 깨지지 않는 그릇 추천해줘", r"\b(unbreakable|break\w*|shatter\w*|kid\w*|child\w*|drop\w*|melamine|plastic|bamboo)\b", BREAKABLE),
    ("Vases", "고양이가 자꾸 넘어뜨려서 안 깨지는 화병 찾고 있어", r"\b(unbreakable|shatter\w*|plastic|metal|cat\w*|knock\w*|break\w*|sturdy|resin)\b", BREAKABLE),
    # "이불"은 차렵이불·퀼트·이불 커버 모두 맞다
    (("Comforter Sets", "Quilt Sets", "Duvet Cover Sets"), "더위를 많이 타서 땀 안 차는 시원한 이불 추천해줘", r"\b(cool\w*|breathable|sweat\w*|hot|lightweight|summer)\b", set()),
    ("Duvet Cover Sets", "강아지 털이 덜 붙는 이불 커버 있어?", r"\b(pet|pets|dog\w*|fur|hair|lint)\b", set()),
    ("Bookcases", "아이가 매달려도 안 넘어지는 책장 추천해줘", r"\b(anti-?tip\w*|tip\w*|anchor\w*|wall|sturdy|stable|kid\w*)\b", set()),
    ("Desk Chairs", "하루 종일 앉아 있어도 허리 편한 의자 추천해줘", r"\b(lumbar|back|ergonomic|comfort\w*|hours)\b", set()),
    ("Beds", "삐걱거리는 소리 안 나는 침대 프레임 추천해줘", r"\b(squeak\w*|creak\w*|nois\w*|quiet|silent)\b", set()),
    ("Wall Mirrors", "자취방이라 벽에 못을 못 박는데 거울 추천해줘", r"\b(lean\w*|floor|stand\w*|adhesive|renter\w*|apartment|door)\b", set()),
    ("Throw Pillow Covers", "자주 빨아도 보풀 안 생기는 쿠션 커버 추천해줘", r"\b(wash\w*|pill\w*|lint|durable|fad\w*)\b", set()),
    ("Curtains", "습한 반지하 방에 곰팡이 덜 생기는 커튼 추천해줘", r"\b(mold|mildew|moist\w*|humid\w*|wash\w*|damp)\b", set()),
    ("Desks", "이사가 잦아서 조립이랑 분해 쉬운 책상 추천해줘", r"\b(assembl\w*|no tools|fold\w*|portable|lightweight|disassembl\w*|put together)\b", set()),
    ("Artificial Plants", "고양이가 잎을 씹어도 괜찮은 식물 장식 추천해줘", r"\b(pet|cat\w*|dog\w*|safe|non-?toxic|fake|artificial)\b", set()),
    ("Area Rugs", "아기가 기어다니는 거실에 깔 러그 추천해줘", r"\b(bab\w*|kid\w*|child\w*|toddler\w*|soft|non-?slip|washable|crawl\w*)\b", set()),
]
# 상황 질문 다음 이어 묻기: 앞 답의 [기준: …] 을 화면처럼 붙여 보내고, 피할 것이 여전히 지켜지는지 본다
CARRY = [0, 5, 6]  # SITUATIONS 번호


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_catalog():
    products = {}
    for r in read_csv(BACKEND / "products.csv"):
        products[r["item_id"]] = {
            "category": r["category"], "name": r["name"], "recommendable": r["recommendable"] == "true",
            "price": int(r["price_krw"]) if r.get("price_krw", "").isdigit() else None,
            "materials": set(filter(None, r.get("materials", "").split("|"))),
        }
    specs = {}
    for r in read_csv(BACKEND / "product_specs.csv"):
        specs[r["item_id"]] = {k: (int(v) if v.isdigit() else (v or None)) for k, v in r.items() if k != "item_id"}
    descriptions = {}
    path = BACKEND / "product_descriptions.csv"
    if path.exists():
        csv.field_size_limit(10_000_000)
        for r in read_csv(path):
            descriptions[r["item_id"]] = r["body"] + " " + r.get("reviews", "")
    return products, specs, descriptions


def compartments(s):
    vals = [s.get(k) for k in ("drawers", "shelves", "doors") if isinstance(s.get(k), int)]
    return sum(vals) if vals else None


def footprint(s):
    w, d = s.get("width_cm"), s.get("depth_cm")
    return w * d if isinstance(w, int) and isinstance(d, int) else None


KEEP_CHOICE = "기준 유지하고 찾기"


def with_marks(data):
    """화면처럼 도우미 답 끝에 [보여 준 상품] · [기준] 을 붙인다"""
    marks = []
    if data.get("products"):
        marks.append(f"[보여 준 상품: {', '.join(p['itemId'] for p in data['products'])}]")
    if data.get("criteria"):
        marks.append(f"[기준: {data['criteria']}]")
    return {"role": "assistant", "text": "\n".join([data.get("text", "")[:700]] + marks)}


def category_ok(p, case):
    """품목이 맞는지. 시나리오 품목은 하나 또는 여럿 (예: 이불 = 차렵이불·퀼트·이불 커버)"""
    wanted = case["category"]
    return p.get("category") in (wanted if isinstance(wanted, (list, tuple)) else (wanted,))


def avoided(p, avoid):
    """피할 것에 걸린 것: 소재 태그 또는 상품 이름 낱말 (대소문자 무시)"""
    lower = {a.lower() for a in avoid}
    hits = {m for m in p.get("materials", set()) if m.lower() in lower}
    hits |= {a for a in avoid if re.search(rf"\b{re.escape(a)}\b", p.get("name", ""), re.I)}
    return hits


# ── 채점: 상품 하나가 조건을 지켰는지 (이유 문장) ──
def check_follow(kind, base_id, pid, products, specs):
    b, p = products[base_id], products.get(pid)
    if p is None:
        return False, "카탈로그에 없는 상품"
    if p["category"] != b["category"]:
        return False, f"품목이 다름 ({p['category']})"
    bs, ps = specs.get(base_id, {}), specs.get(pid, {})
    if kind == "cheaper":
        if not (b["price"] and p["price"]):
            return False, "가격 모름"
        return p["price"] <= b["price"] * 0.85, f"{b['price']:,} → {p['price']:,}원"
    if kind == "more_storage":
        bst, pst, bc, pc = bs.get("storage"), ps.get("storage"), compartments(bs), compartments(ps)
        better = (isinstance(bst, int) and isinstance(pst, int) and pst > bst) or (bc is not None and pc is not None and pc > bc)
        return better, f"수납 {bst} → {pst}, 칸 {bc} → {pc}"
    if kind == "lighter":
        bt, pt = bs.get("tone"), ps.get("tone")
        return isinstance(bt, int) and isinstance(pt, int) and pt < bt, f"밝기 {bt} → {pt}"
    if kind == "smaller":
        bf, pf = footprint(bs), footprint(ps)
        return bf is not None and pf is not None and pf <= bf * 0.85, f"면적 {bf} → {pf}"
    raise ValueError(kind)


def pick_bases(kind, n, products, specs, rng):
    pool = []
    for iid, s in specs.items():
        p = products.get(iid)
        if not p or not p["recommendable"] or p["category"] not in FOLLOW_CATEGORIES:
            continue
        ok = {
            "cheaper": bool(p["price"]),
            "more_storage": isinstance(s.get("storage"), int) and s["storage"] <= 3,
            "lighter": isinstance(s.get("tone"), int) and s["tone"] >= 3,
            "smaller": footprint(s) is not None,
        }[kind]
        if ok:
            pool.append(iid)
    rng.shuffle(pool)
    return pool[:n]


class Assistant:
    def __init__(self, api):
        self.api = api
        self.s = requests.Session()
        self.s.get(f"{api}/api/v1/auth/providers", timeout=10)  # XSRF-TOKEN 쿠키 받기

    def chat(self, messages):
        token = self.s.cookies.get("XSRF-TOKEN", "")
        started = time.time()
        r = self.s.post(f"{self.api}/api/v1/assistant/chat", json={"messages": messages},
                        headers={"X-XSRF-TOKEN": token}, timeout=120)
        r.raise_for_status()
        data = r.json()
        return data, time.time() - started


def run(args):
    rng = random.Random(args.seed)
    products, specs, descriptions = load_catalog()
    bot = Assistant(args.api)
    cases = []

    per = max(1, args.n // 6)
    for kind in FOLLOW_UP:
        for base in pick_bases(kind, per, products, specs, rng):
            name = products[base]["name"][:40]
            history = [
                {"role": "user", "text": f"「{name}」 이 상품 어때요? ({base})"},
                {"role": "assistant", "text": f"네, 좋아요! 이 상품 정리해 드릴게요.\n[보여 준 상품: {base}]"},
                {"role": "user", "text": FOLLOW_UP[kind]},
            ]
            cases.append({"kind": kind, "base": base, "messages": history})
    for category, limit in BUDGETS[:per]:
        q = f"{limit // 10_000}만원 이하 {CATEGORY_KO[category]} 추천해줘"
        cases.append({"kind": "budget", "category": category, "limit": limit, "messages": [{"role": "user", "text": q}]})
    for category, q, pattern, avoid in SITUATIONS:
        cases.append({"kind": "situation", "category": category, "pattern": pattern, "avoid": sorted(avoid),
                      "messages": [{"role": "user", "text": q}]})
    for i in CARRY:
        category, q, _, avoid = SITUATIONS[i]
        cases.append({"kind": "carry", "category": category, "avoid": sorted(avoid), "first": q,
                      "messages": [{"role": "user", "text": q}]})
    if args.only:
        cases = [c for c in cases if c["kind"] == args.only]

    results = []
    for i, case in enumerate(cases, 1):
        try:
            if case["kind"] == "carry":
                # 첫 답을 받고, 화면처럼 [보여 준 상품] · [기준] 을 붙여 이어 묻는다
                first, _ = bot.chat(case["messages"])
                case["first_criteria"] = first.get("criteria")
                case["messages"] = case["messages"] + [with_marks(first), {"role": "user", "text": "비슷한데 더 저렴한 것"}]
            data, took = bot.chat(case["messages"])
            if case["kind"] == "carry" and KEEP_CHOICE in (data.get("choices") or []):
                # 기준을 둘지 물었다 → "유지"를 고르고 이어서 받은 답을 채점한다
                case["asked_keep"] = True
                case["messages"] = case["messages"] + [with_marks(data), {"role": "user", "text": KEEP_CHOICE}]
                data, more = bot.chat(case["messages"])
                took += more
        except Exception as e:
            results.append({**case, "ok": False, "error": str(e)[:200]})
            print(f"[{i}/{len(cases)}] {case['kind']:<12} 오류: {e}")
            continue
        shown = [p["itemId"] for p in data.get("products", [])]
        checks = []
        for pid in shown:
            if case["kind"] in FOLLOW_UP:
                ok, why = check_follow(case["kind"], case["base"], pid, products, specs)
            elif case["kind"] == "budget":
                p = products.get(pid, {})
                ok = p.get("category") == case["category"] and p.get("price") is not None and p["price"] <= case["limit"]
                why = f"{p.get('category')} {p.get('price')}"
            elif case["kind"] == "carry":
                p = products.get(pid, {})
                bad = avoided(p, case["avoid"])
                ok = category_ok(p, case) and not bad
                why = f"{p.get('category')}" + (f" 피할 것={','.join(sorted(bad))}" if bad else "")
            else:
                p = products.get(pid, {})
                hit = re.search(case["pattern"], descriptions.get(pid, ""), re.I)
                bad = avoided(p, case["avoid"])
                ok = category_ok(p, case) and bool(hit) and not bad
                why = f"{p.get('category')} 근거={hit.group(0) if hit else '없음'}" + (f" 피할 것={','.join(sorted(bad))}" if bad else "")
            checks.append({"item_id": pid, "ok": ok, "why": why})
        passed = bool(checks) and all(c["ok"] for c in checks)
        results.append({**case, "ok": passed, "empty": not checks, "reply": data.get("text", "")[:200], "criteria": data.get("criteria"),
                        "tools": data.get("usedTools", []), "checks": checks, "seconds": round(took, 1)})
        mark = "통과" if passed else ("빈 답" if not checks else "실패")
        print(f"[{i}/{len(cases)}] {case['kind']:<12} {mark}  상품 {len(checks)}개  도구 {','.join(data.get('usedTools', []))}  ({took:.0f}초)")
        if case["kind"] in ("situation", "carry") and data.get("criteria"):
            print(f"      기준 {data['criteria']}")
        for c in checks:
            if not c["ok"]:
                print(f"      ✗ {c['item_id']} {c['why']}")

    print("\n종류별 통과율")
    for kind in list(FOLLOW_UP) + ["budget", "situation", "carry"]:
        rs = [r for r in results if r["kind"] == kind]
        if rs:
            ok = sum(r["ok"] for r in rs)
            empty = sum(r.get("empty", False) for r in rs)
            print(f"  {kind:<13} {ok}/{len(rs)}" + (f"  (빈 답 {empty})" if empty else ""))
    total = sum(r["ok"] for r in results)
    print(f"  전체          {total}/{len(results)} ({total * 100 // max(1, len(results))}%)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"assistant_{args.label}_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps({"label": args.label, "seed": args.seed, "results": results}, ensure_ascii=False, indent=2))
    print(f"\n결과 → {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--label", default="after", help="결과 파일 이름 (예: before / after)")
    parser.add_argument("--n", type=int, default=30, help="이어 묻기·예산 시나리오 수 (종류마다 n/6). 상황·기준 이어 가기는 늘 전부")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--only", choices=list(FOLLOW_UP) + ["budget", "situation", "carry"])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
