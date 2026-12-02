import json
from collections import Counter
from pathlib import Path

REVIEWS_FILE = Path("interim/reviews_scope.jsonl")
ITEMS_FILE = Path("interim/items_scope.jsonl")
OUT_INTERACTIONS = Path("interim/interactions_final.jsonl")
OUT_ITEMS = Path("interim/items_final.jsonl")

MIN_USER = 5
MIN_ITEM_BY_SCOPE = {"dining_furniture": 1, "tableware": 3, "table_linens": 3}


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
        if len(filtered) == len(current):
            return filtered
        current = filtered


# ① k-core로 살아남을 (사용자, 상품) 쌍 계산
pairs = []
with REVIEWS_FILE.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        pairs.append((r["user_id"], r["item_id"], r["scope"]))
survivors = kcore(pairs, MIN_USER, MIN_ITEM_BY_SCOPE)
keep_pairs = {(u, i) for u, i, _ in survivors}
keep_items = {i for _, i, _ in survivors}
del pairs, survivors

# ② 살아남은 리뷰만 저장
n_inter = 0
with REVIEWS_FILE.open(encoding="utf-8") as fin, OUT_INTERACTIONS.open(
    "w", encoding="utf-8"
) as fout:
    for line in fin:
        r = json.loads(line)
        if (r["user_id"], r["item_id"]) in keep_pairs:
            fout.write(line)
            n_inter += 1

# ③ 살아남은 상품의 메타데이터만 저장
n_items = 0
scope_items = Counter()
with ITEMS_FILE.open(encoding="utf-8") as fin, OUT_ITEMS.open(
    "w", encoding="utf-8"
) as fout:
    for line in fin:
        item = json.loads(line)
        if item["item_id"] in keep_items:
            fout.write(line)
            n_items += 1
            scope_items[item["scope"]] += 1

print(f"상호작용: {n_inter:,} → {OUT_INTERACTIONS}")
print(f"상품: {n_items:,} → {OUT_ITEMS}")
for scope, n in scope_items.items():
    print(f"  {scope:<18} {n:,}")
