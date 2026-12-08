"""
상품마다 "누구를 위한 상품인지(audience)" 태그를 붙인다: ADULT / KIDS / BABY.

1. 후보 (API 없이): 상품명(title)에 아기·아이·10대 단어가 '단어 단위로' 있는 상품
   (skid·sateen·boyfriend·cowboy 처럼 다른 단어 안에 들어간 경우는 후보가 아니다)
2. 확인 (Claude Haiku): 후보만 상품명을 보고 ADULT / KIDS / BABY 중 하나로 분류
3. 후보가 아닌 상품은 전부 ADULT

출력
  interim/audience_tags.jsonl         {item_id, audience, matched_words, reason}  (두 카탈로그 전체 75,555개)
  interim/audience_claude_raw.jsonl   Claude 판단 원본 (다시 돌리면 이미 받은 상품은 건너뜀)
  audience_report.txt                 --report: 품목별 KIDS·BABY 수 + 클래스별 무작위 20개 예시

실행 (interior-data 폴더에서):
    python scripts/audience_tags.py            # 후보 수와 예상 비용만 (API 호출 없음)
    python scripts/audience_tags.py --run      # Claude 분류 → audience_tags.jsonl
    DATA_DIR=interim/v3 KG_DIR=out/interior_v4a/raw PAIRS_FILE=interim/v4a/category_pairs.csv \
        python scripts/export_backend.py       # products.csv 에 audience 칸
    python scripts/audience_tags.py --report   # 요약 (products.csv 의 품목 기준)
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Literal

CATALOGS = {"room": Path("interim/room/items_final.jsonl"), "dining": Path("interim/items_final.jsonl")}
OUT_TAGS = Path("interim/audience_tags.jsonl")
RAW = Path("interim/audience_claude_raw.jsonl")
PRODUCTS = Path("out/backend/products.csv")
REPORT = Path("audience_report.txt")

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50   # $ / 100만 토큰 (Haiku 5.5, 프롬프트 10만 토큰 이하)
CHUNK = 50                          # 요청 1번에 넣는 상품 수
WORKERS = 4

WORDS = {
    "baby": r"nursery|bab(?:y|ies)|cribs?|infants?|newborns?",
    "kid": r"kids?|child|children|toddlers?|boys?|girls?|youth",
    "teen": r"teens?|teenagers?|dorms?|dormitor(?:y|ies)",
    # grandkids·grandchildren 은 넣지 않는다: 조부모 선물용이라 어른 방 상품 (단어 단위라 kids·children 에도 안 걸림)
}
PATTERN = re.compile(r"\b(" + "|".join(WORDS.values()) + r")\b", re.I)

PROMPT = """You tag home-goods products by who they are for. For each product title, answer exactly one:
- BABY: made for babies/infants/newborns or a nursery (crib sheets, nursery decor, baby feeding sets)
- KIDS: made for children/toddlers/kids' rooms (kids' tables, children's plates, kids' room decor)
- ADULT: everything else

Rules:
- The title already contains a child-related word; decide whether the product is really FOR that audience.
- Products adults also use are ADULT, e.g. "for women and girls", "gift for mom from kids", "safe around kids and pets", "grandkids" gifts.
- Teen and dorm products are ADULT if they would not look out of place in an adult's room (plain dorm bedding, desk lamps). Only use KIDS when the design is clearly childish (cartoon characters, princess/dinosaur themes, kid-sized furniture).
- Brand or design names that merely contain the word (e.g. "Boy Smells" candle, "Girl Scout" print) are ADULT.
- When BABY and KIDS both fit (e.g. "baby and toddler"), pick BABY if it suits infants, else KIDS.

Give a short reason (Korean, at most 20 characters) for each.

Products (item_id | title):
{rows}"""


def load_items():
    items = {}
    for cat, path in CATALOGS.items():
        with path.open(encoding="utf-8") as f:
            for line in f:
                it = json.loads(line)
                items[it["item_id"]] = {"item_id": it["item_id"], "title": it["title"], "catalog": cat}
    return items


def matched_words(title):
    return sorted({w.lower() for w in PATTERN.findall(title)})


def candidates(items):
    return [dict(it, matched_words=m) for it in items.values() if (m := matched_words(it["title"]))]


def estimate(cands):
    # 글자 수 ÷ 4 ≈ 토큰. 상품 1개 출력 = {"item_id","audience","reason"} ≈ 35 토큰
    n_req = -(-len(cands) // CHUNK)
    tok_in = sum(len(c["title"]) + 15 for c in cands) / 4 + n_req * len(PROMPT) / 4
    tok_out = len(cands) * 35
    cost = tok_in / 1e6 * PRICE_IN + tok_out / 1e6 * PRICE_OUT
    return n_req, int(tok_in), tok_out, cost


def read_raw():
    if not RAW.exists():
        return {}
    with RAW.open(encoding="utf-8") as f:
        return {r["item_id"]: r for r in map(json.loads, f)}


def classify(chunk):
    from anthropic import Anthropic
    from dotenv import load_dotenv
    from pydantic import BaseModel

    class Tag(BaseModel):
        item_id: str
        audience: Literal["ADULT", "KIDS", "BABY"]
        reason: str

    class Tags(BaseModel):
        tags: List[Tag]

    load_dotenv()  # 키는 출력하지 않음
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": workspace} if workspace else None)
    rows = "\n".join(f"{c['item_id']} | {c['title'][:300]}" for c in chunk)
    resp = client.messages.parse(
        model=MODEL, max_tokens=8000, output_config={"effort": "low"},
        messages=[{"role": "user", "content": PROMPT.format(rows=rows)}],
        output_format=Tags,
    )
    want = {c["item_id"] for c in chunk}
    got = {t.item_id: t for t in resp.parsed_output.tags if t.item_id in want}
    return got, resp.usage


def run(cands):
    done = read_raw()
    todo = [c for c in cands if c["item_id"] not in done]
    print(f"Claude 분류: 후보 {len(cands):,}개 중 이미 받은 {len(cands) - len(todo):,}개, 이번에 {len(todo):,}개")
    usage = Counter()
    for attempt in range(2):   # 응답에서 빠진 상품은 한 번 더 묻는다
        if not todo:
            break
        chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
        missing = []
        with ThreadPoolExecutor(WORKERS) as pool, RAW.open("a", encoding="utf-8") as out:
            for chunk, (got, u) in zip(chunks, pool.map(classify, chunks)):
                usage["input"] += u.input_tokens
                usage["output"] += u.output_tokens
                for c in chunk:
                    t = got.get(c["item_id"])
                    if t is None:
                        missing.append(c)
                        continue
                    out.write(json.dumps({"item_id": c["item_id"], "audience": t.audience,
                                          "reason": t.reason}, ensure_ascii=False) + "\n")
                print(f"  {sum(usage.values()):,} 토큰 사용, 빠진 상품 {len(missing)}", end="\r")
        print()
        todo = missing
    cost = usage["input"] / 1e6 * PRICE_IN + usage["output"] / 1e6 * PRICE_OUT
    print(f"사용 토큰: 입력 {usage['input']:,} / 출력 {usage['output']:,} → 약 ${cost:.3f}")
    if todo:
        sys.exit(f"Claude 답이 없는 후보 {len(todo)}개: 다시 --run 해 주세요 "
                 f"(예: {[c['item_id'] for c in todo[:5]]})")


def write_tags(items, cands):
    raw = read_raw()
    cand = {c["item_id"]: c for c in cands}
    missing = [i for i in cand if i not in raw]
    if missing:
        sys.exit(f"Claude 판단이 없는 후보 {len(missing)}개 → --run 을 먼저 끝내 주세요")
    counts = Counter()
    with OUT_TAGS.open("w", encoding="utf-8") as f:
        for iid in items:
            if iid in cand:
                rec = {"item_id": iid, "audience": raw[iid]["audience"],
                       "matched_words": cand[iid]["matched_words"], "reason": raw[iid]["reason"]}
            else:
                rec = {"item_id": iid, "audience": "ADULT", "matched_words": [], "reason": "후보 단어 없음"}
            counts[(items[iid]["catalog"], rec["audience"])] += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{OUT_TAGS}: {len(items):,}개")
    for cat in CATALOGS:
        print(f"  {cat}: " + ", ".join(f"{a} {counts[(cat, a)]:,}" for a in ("ADULT", "KIDS", "BABY")))


def report(items):
    with OUT_TAGS.open(encoding="utf-8") as f:
        tags = {r["item_id"]: r for r in map(json.loads, f)}
    category = {}
    with PRODUCTS.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            category[row["item_id"]] = row["category"]
            if row.get("audience") not in (None, tags[row["item_id"]]["audience"]):
                sys.exit(f"products.csv 의 audience 가 태그 파일과 다름: {row['item_id']} → export_backend.py 를 다시 돌려 주세요")
    if "audience" not in next(csv.reader(PRODUCTS.open(encoding="utf-8"))):
        print("주의: products.csv 에 아직 audience 칸이 없음 (export_backend.py 를 다시 돌리기 전)")

    lines = []
    by_cat = defaultdict(Counter)
    for iid, t in tags.items():
        by_cat[category.get(iid, "(products.csv 에 없음)")][t["audience"]] += 1
    total = Counter(t["audience"] for t in tags.values())
    lines.append(f"전체 {len(tags):,}개: " + ", ".join(f"{a} {total[a]:,}" for a in ("ADULT", "KIDS", "BABY")))
    lines.append("")
    lines.append("품목별 KIDS·BABY 수 (하나라도 있는 품목, KIDS+BABY 많은 순)")
    lines.append(f"{'품목':<40} {'KIDS':>6} {'BABY':>6} {'전체':>7}")
    rows = [(c, n) for c, n in by_cat.items() if n["KIDS"] or n["BABY"]]
    for c, n in sorted(rows, key=lambda x: -(x[1]["KIDS"] + x[1]["BABY"])):
        lines.append(f"{c:<40} {n['KIDS']:>6} {n['BABY']:>6} {sum(n.values()):>7}")

    rng = random.Random(0)
    for aud in ("KIDS", "BABY", "ADULT"):
        # ADULT 예시는 후보 중에서 (Claude 가 '어른용'이라고 본 상품): 후보가 아닌 ADULT 는 판단이 없어서 볼 게 없다
        pool = [t for t in tags.values() if t["audience"] == aud and t["matched_words"]]
        lines.append("")
        lines.append(f"[{aud}] 무작위 20개" + (" (후보 단어가 있는데 ADULT 로 본 상품)" if aud == "ADULT" else "")
                     + f" / 이 클래스 후보 {len(pool):,}개")
        for t in rng.sample(pool, min(20, len(pool))):
            lines.append(f"- {items[t['item_id']]['title'][:110]}")
            lines.append(f"    → {aud} | 단어: {', '.join(t['matched_words'])} | {t['reason']}")
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text)
    print(f"→ {REPORT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="Claude 로 후보 분류 (비용 발생)")
    ap.add_argument("--report", action="store_true", help="요약: 품목별 수 + 클래스별 예시")
    args = ap.parse_args()

    items = load_items()
    cands = candidates(items)
    if args.report:
        report(items)
        return

    per = Counter(c["catalog"] for c in cands)
    words = Counter(w for c in cands for w in c["matched_words"])
    print(f"카탈로그 {len(items):,}개 / 후보 {len(cands):,}개 "
          f"(방 꾸미기 {per['room']:,}, 다이닝 {per['dining']:,})")
    print("단어별 후보 수:", ", ".join(f"{w} {n}" for w, n in words.most_common()))
    n_req, tok_in, tok_out, cost = estimate(cands)
    print(f"예상: 요청 {n_req}번 (요청당 {CHUNK}개), 입력 약 {tok_in:,} / 출력 약 {tok_out:,} 토큰 → 약 ${cost:.2f} ({MODEL})")
    if not args.run:
        print("API 는 호출하지 않았습니다. 분류하려면 --run")
        return
    run(cands)
    write_tags(items, cands)


if __name__ == "__main__":
    main()
