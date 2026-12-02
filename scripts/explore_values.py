import json
from collections import Counter, defaultdict
from pathlib import Path

ITEMS_FILE = Path("interim/items_final.jsonl")
FIELDS = ("style", "material", "color", "brand")

values = defaultdict(Counter)  # 필드별 값 빈도
filled = defaultdict(Counter)  # 범위별 채움 수
scope_total = Counter()

with ITEMS_FILE.open(encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        scope = item["scope"]
        scope_total[scope] += 1
        for field in FIELDS:
            v = item.get(field)
            if v:
                values[field][v.strip()] += 1
                filled[scope][field] += 1

total = sum(scope_total.values())
print(f"상품: {total:,}\n")

print("[범위별 채움 비율]")
for scope, n in scope_total.items():
    row = "  ".join(f"{fld} {filled[scope][fld] / n * 100:5.1f}%" for fld in FIELDS)
    print(f"  {scope:<18} {row}")

for field in FIELDS:
    counter = values[field]
    distinct = len(counter)
    singletons = sum(1 for c in counter.values() if c == 1)
    print(f"\n==== {field} ====")
    print(
        f"  서로 다른 값: {distinct:,}  /  상품 하나에만 쓰인 값: {singletons:,} "
        f"({singletons / distinct * 100 if distinct else 0:.1f}%)"
    )
    print("  [상위 40개]")
    for v, c in counter.most_common(40):
        print(f"    {c:>6,}  {v}")
