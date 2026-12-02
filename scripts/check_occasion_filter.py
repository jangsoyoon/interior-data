"""
시즌 단어 필터를 바꾼 뒤, 이전 규칙(부분 문자열)과 새 규칙(단어 단위 + 복수형)의 차이를 확인한다.

실행 (interior-data 폴더에서):
    python scripts/check_occasion_filter.py
"""
import json
from pathlib import Path

from recommend_demo import MIN_AVG_RATING, MIN_RATING_COUNT, OCCASION_PATTERN

ITEMS = Path("interim/items_normalized.jsonl")
OLD_WORDS = [
    "christmas", "xmas", "halloween", "thanksgiving", "easter", "valentine", "st patrick",
    "hanukkah", "holiday", "wedding", "party", "birthday", "baby shower", "bridal",
    "disposable", "restaurant", "banquet", "catering", "bulk", "pack of 50", "pack of 100",
    "spandex", "fitted",
]


def main():
    newly_passed, newly_blocked = [], []
    for line in ITEMS.open(encoding="utf-8"):
        it = json.loads(line)
        if (it.get("average_rating") or 0) < MIN_AVG_RATING or (it.get("rating_number") or 0) < MIN_RATING_COUNT:
            continue
        title = (it.get("title") or "").lower()
        old_ok = not any(w in title for w in OLD_WORDS)
        new_ok = OCCASION_PATTERN.search(title) is None
        if new_ok and not old_ok:
            newly_passed.append(it["title"][:90])
        elif old_ok and not new_ok:
            newly_blocked.append((OCCASION_PATTERN.search(title).group(0), it["title"][:90]))

    print(f"새로 통과 (이전엔 걸렸음): {len(newly_passed)}개")
    for t in newly_passed[:15]:
        print("   ", t)
    print(f"\n새로 걸림: {len(newly_blocked)}개")
    for word, t in newly_blocked[:25]:
        print(f"    [{word}] {t}")


if __name__ == "__main__":
    main()
