"""
v4a: 상위 카테고리(다른 카테고리를 포함하는 카테고리)에 붙은 상품을 하위 카테고리로 다시 나눈다.

상위 카테고리는 아마존 경로가 4단계에서 끝난 상품에 생긴다 (normalize.fine_category 는 5번째 단계를 쓰고,
없으면 4번째를 씀 → "Dinnerware & Serveware" 처럼 부모 이름이 그대로 카테고리가 됨).
찾는 방법: 어떤 카테고리 이름이 다른 카테고리 상품의 경로 중간에 나오면 상위 카테고리.

나누는 순서
  1. 상품명 키워드 (KEYWORD_RULES, 위에서부터 처음 맞는 규칙)
  2. 남은 상품만 Claude 가 상품명을 보고 분류 → 기존 카테고리 하나 / SET(여러 품목 세트) / NONE(어디에도 안 맞음)
  SET·NONE 은 억지로 넣지 않고 따로 표시한다 (처리 방법은 사람이 정함)

출력
  interim/v4a/category_map.csv   item_id, before, after, reason, title
      reason: keyword:<규칙> / claude / set:주된 품목 (SET_DECISIONS) / none:식기 아님 (→ OTHER_CATEGORY) /
              small_merge (Punch Bowls: 상위에 합쳐지던 작은 카테고리 → SMALL_MERGED)
  interim/v4a/claude_raw.json    Claude 응답 원본 (다시 돌리지 않고 재사용)

실행 (interior-data 폴더에서):
    .venv/bin/python scripts/reclassify_parent_categories.py            # 찾기 + 키워드 + Claude
    .venv/bin/python scripts/reclassify_parent_categories.py --no-claude
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

ITEMS = Path("interim/v3/items_normalized.jsonl")   # 다이닝 + 방 꾸미기 카탈로그 전체
OUT_DIR = Path("interim/v4a")
MAP_FILE = OUT_DIR / "category_map.csv"
CLAUDE_RAW = OUT_DIR / "claude_raw.json"
MODEL = "claude-opus-5-5"

# 사람이 정한 것 (12/4)
OTHER_CATEGORY = "Other Dining Accessories"   # NONE: 식기가 아닌 상품을 한 카테고리로 (백엔드에서는 recommendable=false)
SET_DECISIONS = {                             # SET: 주된 품목으로
    "B003KN27QO": "Dinnerware",   # LunchBots 접시+그릇+머그 → 아마존도 Dinnerware > Dinnerware Sets
    "B07WW1SDC7": "Serveware",    # Libbey 유리잔 4개+피처 → 음료 서빙(Beverage Serveware)
    "B0041OPVH8": "Dinnerware",   # Libbey 파르페 잔+스푼 → 같은 줄의 선데·디저트 그릇과 같이
}
SMALL_MERGED = {"Punch Bowls": "Serveware"}   # build_kg CATEGORY_MERGE 로 상위(Glassware & Drinkware)에 합쳐지던 작은 카테고리

# (규칙 이름, 정규식, 이후 카테고리, 제외 정규식) — 상품명 소문자에 적용, 위에서부터 처음 맞는 것
NOT_TABLEWARE = r"cover|tent|lid|maker|handle (only|for)|straw|label|opener|bottle|gift box|spa |decor|primitive|holder caddy|organizer|basket for washing"
KEYWORD_RULES = [
    ("chopstick rest", r"chopsticks? (rest|holder)|cutlery rest", "Chopstick & Cutlery Rests", None),
    ("flatware set", r"silverware set|flatware set|cutlery set|\d+[- ]piece .*(silverware|flatware)", "Flatware Sets",
     r"travel|camping|portable|holder|caddy"),
    ("knives", r"\bkni(fe|ves)\b", "Knives", r"set for \d|silverware|flatware set"),
    ("chopsticks", r"chopsticks?\b", "Chopsticks", r"spoon|fork|pot\b|bowl|basket|straw"),
    ("spoons", r"\bspoons?\b", "Spoons", r"fork|chopstick|spork|turner|caddy|holder|jar|parfait|glass"),
    ("forks", r"\bforks?\b", "Forks", r"spoon|spork|toothpick|pick"),
    ("wine glass", r"wine glass|stemless wine|champagne|wine goblet", "Wine & Champagne Glasses",
     r"holder|aerator|tumbler|gift|care package"),
    ("shot glass", r"shot glass", "Liqueur & Spirits Glasses", None),
    ("cocktail", r"\btiki\b|margarita|cocktail glass", "Cocktail Drinkware", None),
    ("mug/cup", r"\bmugs?\b|coffee cups?|tea ?cups?|latte|cappuccino|espresso cups?|tea glasses", "Cups, Mugs, & Saucers",
     r"tumbler|lid|copper mug|self stirring|" + NOT_TABLEWARE),
    ("tumbler/glass", r"tumblers?\b|drinking glass|water glass|beverage glass|soda glass|glassware, \d+ ounce",
     "Tumblers & Water Glasses", r"mug|stainless|insulated|wine|gift|nurse|teacher|" + NOT_TABLEWARE),
    ("teapot/coffee pot", r"tea ?pot|coffee pot|coffee server", "Teapots & Coffee Servers", r"maker|" + NOT_TABLEWARE),
    ("cream & sugar", r"creamer|sugar bowl|sugar dispenser", "Cream & Sugar", None),
    ("serveware", r"serving (tray|board)|platter|cheese board|olive (dish|tray)|dipping dish|gravy|cloche|toast rack|"
                  r"butter dish|pedestal bowl|pizza tray|\btrays?\b", "Serveware", NOT_TABLEWARE + r"|warming"),
    ("plates/bowls", r"\bplates?\b|\bbowls?\b", "Dinnerware",
     r"fruit|serving|basket|stone bowl|" + NOT_TABLEWARE),
]


def read_items():
    with ITEMS.open(encoding="utf-8") as f:
        return {it["item_id"]: it for it in map(json.loads, f)}


def find_parents(items):
    """{상위 카테고리: 하위 카테고리 집합}. 다른 카테고리 상품 경로의 중간에 이름이 나오면 상위"""
    names = {it["category_fine"] for it in items.values()}
    children = defaultdict(set)
    for it in items.values():
        cat, path = it["category_fine"], it["categories"]
        # 경로 마지막 단계는 상품 자신의 자리라 부모가 아님 (방 꾸미기 규칙으로 Floating Shelves 경로 상품 3개가
        # Bookends 가 된 경우처럼, 마지막 단계까지 보면 우연한 겹침을 부모로 잘못 봄)
        for name in path[:-1]:
            if name in names and name != cat:
                children[name].add(cat)
    # 상위 카테고리로 붙은 상품은 모두 경로가 그 이름에서 끝나야 함 (아니면 이름만 겹친 것)
    by_cat = defaultdict(list)
    for it in items.values():
        by_cat[it["category_fine"]].append(it)
    real = {}
    for parent, ch in children.items():
        if all(it["categories"][-1] == parent for it in by_cat[parent]):
            real[parent] = ch
    return real


# 키워드로 정하지 않고 Claude 에게 넘기는 상품 (부속품·여러 품목 세트일 수 있는 것)
SKIP_KEYWORDS = r"hooks?\b|hangers?|basket for|dishwasher basket|dish set|plate and bowl and|includes plate"


def keyword_category(title):
    t = title.lower()
    if re.search(SKIP_KEYWORDS, t):
        return None, None
    for name, pat, cat, exclude in KEYWORD_RULES:
        if re.search(pat, t) and not (exclude and re.search(exclude, t)):
            return cat, name
    return None, None


PROMPT = """You are cleaning product categories for a dining/tableware catalog (Amazon Home & Kitchen).
Each product below is currently filed under a too-broad PARENT category. Re-file each one into exactly one of the allowed categories, judging from the product title.

Allowed categories:
{cats}

Special answers:
- SET: a genuine multi-type set that spans two or more allowed categories (e.g. plates + bowls + mugs dinnerware set with serving pieces, glasses + pitcher). Do NOT use SET for many pieces of one type (a 12-piece tumbler set is Tumblers & Water Glasses; a flatware set is Flatware Sets; a dinnerware set of plates/bowls is Dinnerware).
- NONE: the product does not fit any allowed category (not tableware: food cover tents, microwave covers, coffee makers, lids, straws, water bottles, travel tumblers, gift baskets, kitchen tools, etc.)

Answer with one JSON array only, no prose: [{{"id": "<item_id>", "category": "<allowed category | SET | NONE>"}}, ...] covering every product.

Products (item_id | current parent | title):
{rows}"""


def ask_claude(rows, allowed):
    from anthropic import Anthropic
    from dotenv import load_dotenv

    load_dotenv()  # 키는 출력하지 않음
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": workspace} if workspace else None)
    prompt = PROMPT.format(cats="\n".join(f"- {c}" for c in allowed),
                           rows="\n".join(f"{r['item_id']} | {r['before']} | {r['title'][:200]}" for r in rows))
    with client.messages.stream(model=MODEL, max_tokens=16000, thinking={"type": "adaptive"},
                                messages=[{"role": "user", "content": prompt}]) as stream:
        msg = stream.get_final_message()
    text = "".join(b.text for b in msg.content if b.type == "text")
    answer = json.loads(text[text.index("["): text.rindex("]") + 1])
    return {a["id"]: a["category"] for a in answer}, msg.usage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-claude", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = read_items()
    parents = find_parents(items)
    for p, ch in parents.items():
        print(f"상위 카테고리 {p}: 하위 {len(ch)}개 {sorted(ch)}")

    parent_scopes = {it["scope"] for it in items.values() if it["category_fine"] in parents}
    dining_cats = sorted({it["category_fine"] for it in items.values() if it["scope"] in parent_scopes} - set(parents))
    rows = []
    for iid, it in items.items():
        if it["category_fine"] in parents:
            cat, rule = keyword_category(it["title"])
            rows.append({"item_id": iid, "before": it["category_fine"], "after": cat or "",
                         "reason": f"keyword:{rule}" if cat else "", "title": it["title"]})
    rest = [r for r in rows if not r["after"]]
    print(f"\n상위 카테고리 상품 {len(rows)}개 → 키워드 {len(rows) - len(rest)}개, 남은 것 {len(rest)}개")

    if rest and not args.no_claude:
        if CLAUDE_RAW.exists():
            answer = json.loads(CLAUDE_RAW.read_text(encoding="utf-8"))
            print(f"Claude 응답 재사용: {CLAUDE_RAW}")
        else:
            answer, usage = ask_claude(rest, dining_cats)
            CLAUDE_RAW.write_text(json.dumps(answer, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"Claude {MODEL}: 입력 {usage.input_tokens:,} / 출력 {usage.output_tokens:,} 토큰")
        for r in rest:
            a = answer.get(r["item_id"])
            if a in ("SET", "NONE"):
                r["after"], r["reason"] = "", a.lower()
            elif a in dining_cats:
                r["after"], r["reason"] = a, "claude"
            else:
                r["reason"] = f"claude_invalid:{a}"

    # 사람이 정한 처리 반영 (SET → 주된 품목, NONE → OTHER_CATEGORY)
    for r in rows:
        if r["reason"] == "set":
            r["after"], r["reason"] = SET_DECISIONS[r["item_id"]], "set:주된 품목"
        elif r["reason"] == "none":
            r["after"], r["reason"] = OTHER_CATEGORY, "none:식기 아님"
    for iid, it in items.items():
        if it["category_fine"] in SMALL_MERGED:
            rows.append({"item_id": iid, "before": f"{it['category_fine']} (→ Glassware & Drinkware 로 합쳐짐)",
                         "after": SMALL_MERGED[it["category_fine"]], "reason": "small_merge", "title": it["title"]})
    assert all(r["after"] for r in rows), [r for r in rows if not r["after"]][:3]

    with MAP_FILE.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "before", "after", "reason", "title"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["before"], r["reason"], r["after"])))
    print(f"→ {MAP_FILE}")
    print(Counter((r["before"], r["reason"].split(":")[0]) for r in rows))


if __name__ == "__main__":
    main()
