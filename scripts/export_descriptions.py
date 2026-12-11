"""
상품 설명 글 + 리뷰 근거 내보내기: 쇼핑 도우미가 "고양이 있는 집", "원룸에 좁게"처럼 정해진 속성으로 못 거르는 질문을
설명 글·리뷰 검색(PostgreSQL 전문 검색, 영어)으로 찾게 한다.

설명 글 = LLM 이 리뷰까지 읽고 정리한 상품 프로필(item_llm_profiles_v4b_room.jsonl)이 있으면 그것,
          없으면 제목 + 특징 + 설명 원문 (interim/v3/items_normalized.jsonl)
리뷰 근거 = 실제 구매자 리뷰에서 상황이 드러난 문장만 골라 상품마다 최대 REVIEW_SENTENCES 개
          (반려동물·아이·좁은 집·청소·튼튼함·조립·소음·냄새·습기·크기·알레르기·보풀·색감 …)
          좋은 말만 고르지 않고 낮은 별점 문장도 넣는다. "피할 것"을 찾는 데 더 쓸모 있어서
대상     = 추천 후보 상품 (out/backend/products.csv 의 recommendable)

출력  out/backend/product_descriptions.csv  (item_id, source, body, reviews)
      → 백엔드 CatalogSeeder 가 product_description 에 적재 (V28 부터 reviews 열)

실행 (interior-data 폴더에서, API 호출 없음. 리뷰 파일이 커서 몇 분 걸린다)
    python scripts/export_descriptions.py
    python scripts/export_descriptions.py --no-reviews     리뷰 없이 설명 글만
    python scripts/export_descriptions.py --max-lines 1500000 --out /tmp/sample.csv   리뷰 일부만 읽어 미리 보기
"""
import argparse
import csv
import heapq
import json
import re
import sys
import time
from pathlib import Path

PRODUCTS_CSV = Path("out/backend/products.csv")
PROFILES = Path("item_llm_profiles_v4b_room.jsonl")
ITEMS = Path("interim/v3/items_normalized.jsonl")
REVIEW_FILES = [Path("interim/reviews_scope.jsonl"), Path("interim/room/reviews_scope.jsonl")]
OUT = Path("out/backend/product_descriptions.csv")
MAX_CHARS = 1800

REVIEW_SENTENCES = 8      # 상품마다 남길 리뷰 문장 수
REVIEW_CHARS = 1400       # 상품마다 리뷰 근거 전체 길이
PER_TOPIC = 2             # 같은 주제 문장은 최대 2개
CANDIDATES = 40           # 상품마다 후보로 들고 있을 문장 수 (메모리)
MIN_LEN, MAX_LEN = 25, 220

# 주제별 낱말. 낱말 경계로 찾는다
TOPICS = {
    "pet": r"cats?|kittens?|kitty|dogs?|pupp(?:y|ies)|pets?|fur|claws?|scratch(?:es|ed|ing)?|chew(?:ed|ing)?",
    "kid": r"kids?|child(?:ren)?|toddlers?|bab(?:y|ies)|grandkids|nursery|teens?",
    "small": r"small (?:space|room|apartment)s?|apartments?|studio|dorm|tiny|compact|narrow|space[- ]saving",
    "clean": r"wipes?|washable|washed|machine wash|stains?|spill(?:s|ed)?|easy to clean|dust",
    "sturdy": r"sturdy|wobbl(?:e|y|es)|durable|flimsy|broke|broken|crack(?:ed|s)?|peel(?:ing|ed)?|sag(?:s|ging)?|solid",
    "assembly": r"assembl(?:e|y|ed)|screws|tools? needed|put together",
    "comfort": r"comfortable|uncomfortable|firm|soft|cozy|itchy|scratchy",
    "noise": r"squeak(?:s|y|ing)?|creak(?:s|y|ing)?|nois(?:e|y)|quiet|loud",
    "smell": r"smells?|odor|odour|chemical|off-?gas",
    "moisture": r"humid(?:ity)?|moisture|mold|mould|rust(?:ed|y)?|water(?:proof)?|damp|bathroom",
    "size": r"smaller than|bigger than|larger than|fits? (?:perfectly|well|in)|too (?:big|small|tall|short|low|high)|height|dimensions",
    "allergy": r"allerg(?:y|ies|ic)|hypoallergenic|asthma|sensitive skin",
    "temp": r"sleeps? (?:hot|cool)|too (?:hot|warm)|breathable|sweat(?:y|ing)?",
    "sun": r"fad(?:e|ed|es|ing)|sunlight",
    "lint": r"pill(?:s|ing|ed)?|shed(?:s|ding)?|lint|fuzz",
    "color": r"colou?rs? (?:is|was|are|were)|looks? (?:exactly )?like the (?:picture|photo)|darker than|lighter than",
    "heavy": r"heavy|lightweight|easy to move",
}
# 상황이 드러나는 주제는 무겁게, 어디에나 나오는 말(부드럽다·튼튼하다)은 가볍게
SITUATIONAL = {"pet", "kid", "small", "allergy", "moisture", "noise", "smell", "temp", "lint", "sun", "size", "color"}
TOPIC_RE = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in TOPICS.items()}
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\s*<br\s*/?>\s*")
TAGS = re.compile(r"<[^>]+>")
ITEM_ID = re.compile(r'"item_id":\s*"([^"]+)"')


def squash(text):
    return " ".join(str(text or "").split())


def clip(text, n=MAX_CHARS):
    text = squash(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wanted_items():
    wanted = set()
    with PRODUCTS_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["recommendable"] == "true":
                wanted.add(r["item_id"])
    return wanted


def descriptions(wanted):
    profiles = {p["item_id"]: p["text"] for p in read_jsonl(PROFILES) if p.get("text")}
    rows = {}
    for iid, text in profiles.items():
        if iid in wanted:
            rows[iid] = ("profile", clip(text))
    for it in read_jsonl(ITEMS):
        iid = it["item_id"]
        if iid not in wanted or iid in rows:
            continue
        parts = [it.get("title"), " ".join(it.get("features") or []), " ".join(it.get("description") or [])]
        body = clip(". ".join(squash(p) for p in parts if p))
        if body:
            rows[iid] = ("listing", body)
    return rows


def topics_of(sentence):
    return frozenset(k for k, rx in TOPIC_RE.items() if rx.search(sentence))


def score(topics, rating, sentence):
    """주제가 여럿 걸리면 더, 극단 별점(1~2, 5)은 조금 더, 너무 짧으면 덜"""
    s = sum(3.0 if t in SITUATIONAL else 1.0 for t in topics)
    if rating <= 2:
        s += 0.8
    elif rating >= 5:
        s += 0.3
    s += min(len(sentence), 140) / 140
    return s


def collect_reviews(wanted, max_lines=None):
    """상품마다 상황이 드러난 리뷰 문장 후보를 점수 순으로 CANDIDATES 개까지 모은다"""
    heaps = {}
    seen = set()
    counter = 0
    for path in REVIEW_FILES:
        if not path.exists():
            print(f"  (없음) {path}")
            continue
        started = time.time()
        lines = kept = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                lines += 1
                if max_lines and lines > max_lines:
                    break
                if lines % 1_000_000 == 0:
                    print(f"  {path} {lines:,}줄 · 문장 {kept:,}개 · {time.time() - started:.0f}초", flush=True)
                m = ITEM_ID.search(line, 0, 300)
                if not m or m.group(1) not in wanted:
                    continue
                r = json.loads(line)
                text = TAGS.sub(" ", str(r.get("review") or ""))
                rating = int(float(r.get("rating") or 0))
                iid = r["item_id"]
                for raw in SENT_SPLIT.split(text):
                    sentence = squash(raw)
                    if not (MIN_LEN <= len(sentence) <= MAX_LEN):
                        continue
                    topics = topics_of(sentence)
                    if not topics:
                        continue
                    key = hash((iid, sentence.lower()))
                    if key in seen:
                        continue
                    seen.add(key)
                    counter += 1
                    entry = (score(topics, rating, sentence), counter, rating, sentence, topics)
                    h = heaps.setdefault(iid, [])
                    if len(h) < CANDIDATES:
                        heapq.heappush(h, entry)
                        kept += 1
                    elif entry[0] > h[0][0]:
                        heapq.heapreplace(h, entry)
        print(f"  {path} 끝: {lines:,}줄, {time.time() - started:.0f}초", flush=True)
    return heaps


def pick(candidates):
    """주제가 겹치지 않게 고른다: 같은 주제는 PER_TOPIC 개까지, 낮은 별점 문장도 하나는 (있으면)"""
    ordered = sorted(candidates, key=lambda e: -e[0])
    chosen, per_topic, total = [], {}, 0

    def take(e):
        nonlocal total
        chosen.append(e)
        total += len(e[3]) + 8
        for t in e[4]:
            per_topic[t] = per_topic.get(t, 0) + 1

    low = next((e for e in ordered if e[2] <= 2), None)
    if low:
        take(low)
    for e in ordered:
        if len(chosen) >= REVIEW_SENTENCES or total >= REVIEW_CHARS:
            break
        if e is low or all(per_topic.get(t, 0) >= PER_TOPIC for t in e[4]):
            continue
        if total + len(e[3]) + 8 > REVIEW_CHARS:
            continue
        take(e)
    chosen.sort(key=lambda e: -e[2])
    return " | ".join(f'★{e[2]} "{e[3]}"' for e in chosen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-reviews", action="store_true")
    parser.add_argument("--max-lines", type=int, help="리뷰 파일마다 앞에서 이만큼만 읽는다 (미리 보기)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out

    wanted = wanted_items()
    rows = descriptions(wanted)
    print(f"추천 후보 {len(wanted):,}개 중 설명 글 {len(rows):,}개", flush=True)

    reviews = {}
    if not args.no_reviews:
        print("리뷰에서 근거 문장 고르는 중…", flush=True)
        heaps = collect_reviews(wanted, args.max_lines)
        reviews = {iid: pick(h) for iid, h in heaps.items() if h}

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "source", "body", "reviews"])
        for iid, (source, body) in rows.items():
            w.writerow([iid, source, body, reviews.get(iid, "")])
    n_profile = sum(1 for s, _ in rows.values() if s == "profile")
    n_reviews = sum(1 for iid in rows if reviews.get(iid))
    print(
        f"설명 글 {len(rows):,}개 (리뷰 정리 {n_profile:,} / 원문 {len(rows) - n_profile:,}), "
        f"리뷰 근거 있는 상품 {n_reviews:,}개 → {out}"
    )


if __name__ == "__main__":
    sys.exit(main())
