import json
from collections import Counter
from pathlib import Path

REVIEWS_FILE = Path("interim/reviews_scope.jsonl")
SCOPES = ("dining_furniture", "tableware", "table_linens")

# ① 리뷰를 (사용자, 상품, 범위)로 메모리에 올리기
pairs = []
with REVIEWS_FILE.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        pairs.append((r["user_id"], r["item_id"], r["scope"]))
print(f"전체 쌍: {len(pairs):,}\n")


# ② 반복 k-core 필터
def kcore(pairs, min_user, min_item_by_scope):
    current = pairs
    while True:
        user_cnt = Counter(u for u, _, _ in current)
        item_cnt = Counter(i for _, i, _ in current)
        filtered = [
            (u, i, s)
            for u, i, s in current
            if user_cnt[u] >= min_user and item_cnt[i] >= min_item_by_scope[s]
        ]
        if len(filtered) == len(current):  # 더 이상 줄지 않으면 종료
            return filtered
        current = filtered


# ③ 결과 요약
def summarize(name, result):
    users = {u for u, _, _ in result}
    items = {i for _, i, _ in result}
    scope_inter = Counter(s for _, _, s in result)
    items_by_scope = {s: len({i for _, i, sc in result if sc == s}) for s in SCOPES}
    print(f"[{name}]")
    print(
        f"  사용자 {len(users):,} / 상품 {len(items):,} / 상호작용 {len(result):,}"
        f" / 상품당 평균 {len(result) / max(len(items), 1):.1f}"
    )
    for s in SCOPES:
        print(
            f"    {s:<18} 상품 {items_by_scope[s]:>7,}  상호작용 {scope_inter[s]:>8,}"
        )
    print()


# ④ 여러 기준 시험
settings = {
    "사용자5 / 상품3 (전체 동일)": (
        5,
        {"dining_furniture": 3, "tableware": 3, "table_linens": 3},
    ),
    "사용자5 / 가구2, 나머지3": (
        5,
        {"dining_furniture": 2, "tableware": 3, "table_linens": 3},
    ),
    "사용자5 / 가구1, 나머지3": (
        5,
        {"dining_furniture": 1, "tableware": 3, "table_linens": 3},
    ),
}
for name, (min_user, min_item) in settings.items():
    summarize(name, kcore(pairs, min_user, min_item))
