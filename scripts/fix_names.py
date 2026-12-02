"""
items.csv 에 들어갈 상품명을 다시 만든다.

1단계 (규칙, 몇 초): 원본 상품명을 구분 기호로 나눈 뒤, 상품 종류 단어가 들어가고 25자 이상이 될 때까지
                  앞에서부터 조각을 이어 붙인다. 80자 이내, 끝이 with/and/for 같은 연결어면 그 앞에서 자른다.
2단계 (선택, LLM): 규칙으로도 상품 종류 단어가 안 들어간 이름만 로컬 LLM(Ollama)으로 다시 만든다.
                  처리한 결과는 바로 파일에 기록하고, 다시 실행하면 이어서 한다.

출력: interim/item_names.json  (item_id → 이름)
      build_kg.py --names interim/item_names.json 으로 사용

실행 (interior-data 폴더에서):
    python scripts/fix_names.py                  # 규칙만
    python scripts/fix_names.py --llm --limit 50 # LLM 속도 시험
    python scripts/fix_names.py --llm            # 남은 문제 이름 전부
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests

ITEMS_FILE = Path("interim/items_normalized.jsonl")
OUT_FILE = Path("interim/item_names.json")
LLM_CACHE = Path("interim/llm_names.jsonl")
OLLAMA_URL = "http://localhost:11434/api/generate"

MAX_LEN, MIN_LEN = 80, 25
TYPE_WORDS = re.compile(
    r"\b(tables?|chairs?|bench(es)?|stools?|sideboards?|buffets?|cabinets?|sets?|tablecloths?|runners?|"
    r"placemats?|place mats?|mats?|napkins?|plates?|bowls?|mugs?|cups?|glass(es)?|tumblers?|flatware|"
    r"silverware|spoons?|forks?|knives|knife|dinnerware|serveware|platters?|trays?|pitchers?|carafes?|"
    r"jars?|jugs?|teapots?|saucers?|goblets?|dish(es)?|servers?|stands?|holders?|bottles?|straws?|"
    r"chopsticks|ramekins?|crocks?|coasters?|decanters?|flutes?|covers?|linens?|steins?|shot glass(es)?|"
    r"cutlery|utensils?|ladles?|tongs|boards?|baskets?|bins?|canisters?|dispensers?)\b", re.I)
TRAILING = re.compile(r"(\s+(with|and|for|of|in|to|by|the|a|an|&|-|/|\+))+\s*$", re.I)


def clean(text):
    text = re.sub(r"\s+", " ", text).strip(" ,-|/")
    if len(text) > MAX_LEN:
        text = text[:MAX_LEN].rsplit(" ", 1)[0]
    return TRAILING.sub("", text).strip(" ,-|/")


def rule_name(title):
    parts = [p.strip() for p in re.split(r",| - | \| |\(|\)|;", title or "") if p.strip()]
    name = ""
    for p in parts:
        name = f"{name} {p}".strip() if name else p
        if len(name) >= MIN_LEN and TYPE_WORDS.search(name):
            break
    return clean(name or title or "")


def is_bad(name):
    return len(name) < 12 or not TYPE_WORDS.search(name)


PROMPT = """/no_think
Rewrite this Amazon product title as a short, clean product name (4 to 10 words).
Rules: keep the brand if present, always include what the product is (e.g. mug, tablecloth, dining chair),
drop marketing words, sizes and pack counts unless essential. Answer with the name only, nothing else.

Title: {title}
Category: {category}
Name:"""

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
REASONING_START = re.compile(r"^(hmm|okay|ok,|alright|let me|the user|first,|so,|wait)", re.I)


def llm_name(model, title, category):
    resp = requests.post(OLLAMA_URL, json={
        "model": model,
        "prompt": PROMPT.format(title=title, category=category),
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": 60},
    }, timeout=120)
    resp.raise_for_status()
    text = THINK_BLOCK.sub("", resp.json().get("response", ""))
    lines = [l.strip().strip('"\'*` ') for l in text.splitlines() if l.strip()]
    if not lines:
        return ""
    name = lines[-1]
    if name.lower().startswith("name:"):
        name = name[5:].strip()
    return clean(name)


def is_valid_llm_name(name):
    """모델이 이름 대신 생각 과정을 내놓는 경우를 걸러낸다."""
    if not name or len(name) > MAX_LEN or len(name.split()) > 14:
        return False
    if REASONING_START.search(name) or "user" in name.lower() or "rewrite" in name.lower():
        return False
    return not is_bad(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="\uaddc\uce59\ub85c \ubabb \uace0\uce5c \uc774\ub984\uc744 \ub85c\uceec LLM\uc73c\ub85c \ub2e4\uc2dc \ub9cc\ub4e6")
    parser.add_argument("--model", default="qwen3:30b-a3b")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    items = [json.loads(l) for l in ITEMS_FILE.open(encoding="utf-8")]
    names = {it["item_id"]: rule_name(it["title"]) for it in items}
    bad = [it for it in items if is_bad(names[it["item_id"]])]
    print(f"\uc0c1\ud488 {len(items):,}\uac1c / \uaddc\uce59 \uc801\uc6a9 \ud6c4\uc5d0\ub3c4 \ubb38\uc81c \uc788\ub294 \uc774\ub984 {len(bad):,}\uac1c ({len(bad) / len(items) * 100:.1f}%)")

    # LLM \uacb0\uacfc \uce90\uc2dc (\uc774\uc5b4\uc11c \ud558\uae30)
    cache = {}
    if LLM_CACHE.exists():
        for line in LLM_CACHE.open(encoding="utf-8"):
            try:
                r = json.loads(line)
                cache[r["item_id"]] = r["name"]
            except (json.JSONDecodeError, KeyError):
                continue

    if args.llm:
        todo = [it for it in bad if it["item_id"] not in cache][:args.limit]
        print(f"LLM\uc73c\ub85c \ub2e4\uc2dc \ub9cc\ub4e4 \uc774\ub984: {len(todo):,}\uac1c (\uc774\ubbf8 \ucc98\ub9ac {len(cache):,}\uac1c)")
        started = time.time()
        rejected = 0
        with LLM_CACHE.open("a", encoding="utf-8") as f:
            for i, it in enumerate(todo, 1):
                try:
                    name = llm_name(args.model, it["title"], it.get("category_fine", ""))
                except Exception as e:
                    print(f"  \uc2e4\ud328 {it['item_id']}: {e}")
                    continue
                if name and is_valid_llm_name(name):
                    cache[it["item_id"]] = name
                    f.write(json.dumps({"item_id": it["item_id"], "name": name}, ensure_ascii=False) + "\n")
                    f.flush()
                else:
                    rejected += 1
                if i % 50 == 0 or i == len(todo):
                    per = (time.time() - started) / i
                    print(f"  [{i:,}/{len(todo):,}] \uc0c1\ud488\ub2f9 {per:.2f}\ucd08 | \ub0a8\uc740 \uc2dc\uac04 \uc57d {per * (len(todo) - i) / 60:.0f}\ubd84")

    # 캐시에도 검사를 통과한 이름만 쓴다 (예전에 잘못 저장된 값 방지)
    names.update({k: v for k, v in cache.items() if is_valid_llm_name(v)})
    OUT_FILE.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    still_bad = sum(1 for n in names.values() if is_bad(n))
    print(f"\n\uc800\uc7a5: {OUT_FILE} / \ub0a8\uc740 \ubb38\uc81c \uc774\ub984 {still_bad:,}\uac1c")

    print("\n[\uc608\uc2dc: \uc6d0\ubcf8 \u2192 \uc0c8 \uc774\ub984]")
    shown = 0
    for it in bad:
        print(f"  {it['title'][:70]}\n    \u2192 {names[it['item_id']]}")
        shown += 1
        if shown >= 8:
            break


if __name__ == "__main__":
    main()
