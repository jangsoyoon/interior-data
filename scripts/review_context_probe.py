"""
방 꾸미기 리뷰에서 「공간 정보」와 「같이 쓴 가구」를 얼마나 뽑을 수 있는지 추정한다 (데이터셋은 만들지 않는다).

room v1 리뷰(interim/room/interactions_final.jsonl, 56,345개)에서 무작위 500개를 골라 Claude Haiku 로 뽑는다.
  ① 공간: 방 종류, 스타일·분위기
  ② 같이 쓴 가구·소품: 품목(우리 25개 품목 또는 그 밖), 색, 소재, 리뷰 상품과 어울린다고 했는지

하위 명령
  run      500개 추출 → interim/review_ctx/extract.jsonl (+ 토큰 cost.json). 이미 뽑은 리뷰는 건너뜀
  summary  비율, 상위 조합, 서로 다른 가구 품목끼리 이어지는 경우, 전체 적용 시 예상 건수·비용 → report.txt

실행 (interior-data 폴더에서):
    PYTHONPATH=scripts .venv/bin/python scripts/review_context_probe.py run
    PYTHONPATH=scripts .venv/bin/python scripts/review_context_probe.py summary
"""
import argparse
import json
import os
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from room_scope import CAPS

SRC = Path("interim/room/interactions_final.jsonl")
OUT = Path("interim/review_ctx")
EXTRACT = OUT / "extract.jsonl"
COST = OUT / "cost.json"
REPORT = OUT / "report.txt"
MODEL = "claude-haiku-5-5"
PRICE = {"in": 0.10, "out": 0.50}   # $/MTok (Haiku 5.5). 배치 API 는 절반
N_SAMPLE = 500
SEED = 42
CATS = list(CAPS)
FURNITURE = {"Beds", "Nightstands", "Dressers", "Vanities", "Desks", "Desk Chairs", "Bookcases", "Floating Shelves"}
# 규모 추정(estimate_room_scale.py)의 시나리오 B·C 상호작용 수
SCALE = {"room v1 전체": 56_345, "B. 무작위 추출 없앰": 573_705, "C. B + 평점 수 기준 없앰": 620_533}

PROMPT = """You extract room context from a customer review of a home product.

Reviewed product category: {cat}
Review title: {title}
Review text: {review}

Extract ONLY what the review explicitly says. Do not guess.

1. room: the room/space where the reviewer uses the product, or null if not stated.
   Use one of: bedroom, kids room, nursery, guest room, dorm, home office, living room, dining room, entryway, bathroom, kitchen, other.
2. style: style or mood words describing the reviewer's room or decor (e.g. "farmhouse", "mid-century", "boho", "cozy", "minimalist").
   Not quality words about the product itself (not "sturdy", "cheap", "pretty"). Empty list if none.
3. mentioned: OTHER furniture, bedding or decor items the reviewer owns or uses together with the product
   (e.g. "matches my walnut dresser", "fits next to my bed", "my gray sofa"). Exclude the reviewed product itself,
   its parts/accessories, and items mentioned only as the thing it replaced. Exclude electronics, people, pets.
   For each item give:
     item: short noun phrase as written (e.g. "dresser")
     category: one of [{cats}] if it fits, otherwise "Other: <generic name>" (e.g. "Other: Sofa", "Other: Mattress")
     kind: furniture | bedding | decor
     color: color as written, or null
     material: material/finish as written (e.g. "walnut", "oak", "metal", "velvet"), or null
     matches: true if the review says the product matches / goes with / was chosen to go with this item, else false

Respond with JSON only:
{{"room": ..., "style": [...], "mentioned": [{{"item": ..., "category": ..., "kind": ..., "color": ..., "material": ..., "matches": ...}}]}}"""


def sample():
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    random.Random(SEED).shuffle(rows)
    return rows[:N_SAMPLE]


def run(args):
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv()  # 키는 출력하지 않는다
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(r["user_id"], r["item_id"]) for r in map(json.loads, EXTRACT.open())} if EXTRACT.exists() else set()
    todo = [r for r in sample() if (r["user_id"], r["item_id"]) not in done]
    cost = json.loads(COST.read_text()) if COST.exists() else {"in": 0, "out": 0, "n": 0}
    lock = threading.Lock()

    def one(r):
        text = PROMPT.format(cat=r["category_fine"], title=r.get("title") or "", review=r["review"], cats=", ".join(CATS))
        for _ in range(3):
            try:
                msg = client.messages.create(model=MODEL, max_tokens=1500, messages=[{"role": "user", "content": text}])
                body = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                ext = json.loads(re.search(r"\{.*\}", body, re.S).group(0))
                break
            except Exception as e:  # noqa: BLE001  응답 형식 오류는 다시 시도
                err = str(e)[:200]
        else:
            ext, msg = {"error": err}, None
        with lock:
            if msg is not None:
                cost["in"] += msg.usage.input_tokens
                cost["out"] += msg.usage.output_tokens
                cost["n"] += 1
            rec = {k: r[k] for k in ("user_id", "item_id", "category_fine", "title", "review")} | {"ext": ext}
            with EXTRACT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            COST.write_text(json.dumps(cost))
            if cost["n"] % 50 == 0:
                print(f"... {cost['n']}", flush=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, todo))
    print(f"완료 {cost['n']}개, 토큰 입력 {cost['in']:,} 출력 {cost['out']:,}")


def norm_cat(c):
    c = (c or "").strip()
    if c in CATS:
        return c
    m = re.match(r"(?i)other:\s*(.+)", c)
    return ("기타:" + m.group(1).strip().title()) if m else ("기타:" + c.title())


def summary(args):
    recs = [r for r in map(json.loads, EXTRACT.open()) if "error" not in r["ext"]]
    errs = sum(1 for r in map(json.loads, EXTRACT.open()) if "error" in r["ext"])
    n = len(recs)
    cost = json.loads(COST.read_text())
    L = []
    p = lambda k: f"{k}/{n} ({k / n:.1%})"
    L.append(f"표본: room v1 리뷰 {n}개 (실패 {errs}), 모델 {MODEL}, 시드 {SEED}")

    room = [r for r in recs if r["ext"].get("room")]
    style = [r for r in recs if r["ext"].get("style")]
    sp = [r for r in recs if r["ext"].get("room") or r["ext"].get("style")]
    ments = lambda r: r["ext"].get("mentioned") or []
    m_any = [r for r in recs if ments(r)]
    m_attr = [r for r in recs if any(x.get("color") or x.get("material") for x in ments(r))]
    m_furn = [r for r in recs if any(x.get("kind") == "furniture" for x in ments(r))]
    m_match = [r for r in recs if any(x.get("matches") for x in ments(r))]
    both = [r for r in recs if (r["ext"].get("room") or r["ext"].get("style")) and ments(r)]
    L.append("\n[비율]")
    L.append(f"① 공간 (방 종류 또는 스타일): {p(len(sp))}")
    L.append(f"   방 종류: {p(len(room))} / 스타일·분위기: {p(len(style))}")
    L.append(f"② 같이 쓴 가구·소품: {p(len(m_any))}")
    L.append(f"   그중 색·소재까지: {p(len(m_attr))} / 가구: {p(len(m_furn))} / 「어울린다」고 함: {p(len(m_match))}")
    L.append(f"①과 ② 둘 다: {p(len(both))}")

    L.append("\n[방 종류 분포]  " + ", ".join(f"{k} {v}" for k, v in Counter(r["ext"]["room"] for r in room).most_common()))
    L.append("[스타일·분위기 상위]  " + ", ".join(f"{k} {v}" for k, v in
             Counter(s.lower() for r in style for s in r["ext"]["style"]).most_common(20)))
    L.append("[같이 쓴 품목 상위]  " + ", ".join(f"{k} {v}" for k, v in
             Counter(norm_cat(x.get("category")) for r in m_any for x in ments(r)).most_common(25)))

    # 조합 상위 20: (방 종류, 리뷰 상품 품목) / (리뷰 상품 품목 → 같이 쓴 품목)
    c1 = Counter((r["ext"]["room"], r["category_fine"]) for r in room)
    L.append("\n[공간 × 리뷰 상품 품목 상위 20]")
    L += [f"  {k[0]:<12} × {k[1]:<20} {v}" for k, v in c1.most_common(20)]
    c2 = Counter()
    for r in m_any:
        for c in {norm_cat(x.get("category")) for x in ments(r)}:
            c2[(r["category_fine"], c)] += 1
    L.append("\n[리뷰 상품 품목 → 같이 쓴 품목 상위 20]  (리뷰 수)")
    L += [f"  {k[0]:<20} → {k[1]:<24} {v}" for k, v in c2.most_common(20)]
    c3 = Counter()
    for r in m_any:
        for x in ments(r):
            if x.get("color") or x.get("material"):
                desc = " ".join(t for t in (x.get("color"), x.get("material")) if t).lower()
                c3[(r["category_fine"], f"{desc} {norm_cat(x.get('category'))}")] += 1
    L.append("\n[색·소재가 붙은 예 상위 20]")
    L += [f"  {k[0]:<20} → {k[1]:<40} {v}" for k, v in c3.most_common(20)]

    # 서로 다른 가구 품목끼리: 리뷰 상품이 가구이고, 같이 쓴 가구의 품목이 다른 것
    def furn_links(r, ours_only):
        if r["category_fine"] not in FURNITURE:
            return set()
        out = set()
        for x in ments(r):
            c = norm_cat(x.get("category"))
            if x.get("kind") != "furniture" or c == r["category_fine"]:
                continue
            if ours_only and c not in FURNITURE:
                continue
            out.add(c)
        return out

    furn_reviews = [r for r in recs if r["category_fine"] in FURNITURE]
    fl_all = [r for r in recs if furn_links(r, False)]
    fl_ours = [r for r in recs if furn_links(r, True)]
    fl_attr = [r for r in recs if any((x.get("color") or x.get("material")) and norm_cat(x.get("category")) in furn_links(r, False)
                                      for x in ments(r))]
    fl_match = [r for r in recs if any(x.get("matches") and norm_cat(x.get("category")) in furn_links(r, False) for x in ments(r))]
    L.append(f"\n[서로 다른 가구 품목끼리 이어지는 경우]  (리뷰 상품이 가구인 리뷰 {len(furn_reviews)}개 기준)")
    q = lambda k: f"{k}/{len(furn_reviews)} ({k / max(1, len(furn_reviews)):.1%}), 전체 표본 대비 {k / n:.1%}"
    L.append(f"  다른 가구 언급 (모든 가구): {q(len(fl_all))}")
    L.append(f"  그중 우리 가구 8품목끼리 (침대·협탁·서랍장·화장대·책상·책상 의자·책장·벽 선반): {q(len(fl_ours))}")
    L.append(f"  다른 가구에 색·소재까지: {q(len(fl_attr))}")
    L.append(f"  다른 가구와 「어울린다」고 함: {q(len(fl_match))}")
    c4 = Counter((r["category_fine"], c) for r in fl_all for c in furn_links(r, False))
    L.append("  짝 (리뷰 상품 → 언급 가구):")
    L += [f"    {k[0]:<14} → {k[1]:<22} {v}" for k, v in c4.most_common(20)]

    # 전체 적용 시 예상
    per_in, per_out = cost["in"] / cost["n"], cost["out"] / cost["n"]
    L.append(f"\n[전체 적용 시 예상]  리뷰당 토큰 입력 {per_in:.0f} / 출력 {per_out:.0f}, 이번 500개 비용 "
             f"${cost['in'] / 1e6 * PRICE['in'] + cost['out'] / 1e6 * PRICE['out']:.3f}")
    rate = {"① 공간": len(sp) / n, "② 같이 쓴 가구·소품": len(m_any) / n, "①+②": len(both) / n,
            "가구→다른 가구": len(fl_all) / n, "가구→다른 가구 (우리 8품목)": len(fl_ours) / n}
    for name, N in SCALE.items():
        usd = N * (per_in * PRICE["in"] + per_out * PRICE["out"]) / 1e6
        L.append(f"  {name} ({N:,}개): 비용 ${usd:.1f} (배치 API ${usd / 2:.1f}) / " +
                 ", ".join(f"{k} ≈{N * v:,.0f}" for k, v in rate.items()))
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    a = ap.parse_args()
    {"run": run, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
