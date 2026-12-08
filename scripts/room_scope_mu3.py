"""
방 꾸미기 학습 데이터 늘린 버전 (팀원 재학습용): 카탈로그 고정, k-core 만 MIN_USER = 3 으로 다시.

room_scope.py --stage final 은 카탈로그를 다시 뽑으므로 쓰지 않는다 (기존 평가 과제를 그대로 쓰기 위해 카탈로그 고정).
  입력  interim/room/interactions_all.jsonl  카탈로그 상품(51,277개)의 전체 리뷰
        interim/room/items_final.jsonl       카탈로그 (그대로 복사)
  k-core  사용자 최소 3, 상품 최소는 room_scope.py 와 같음 (가구 1, 침구·소품·조명 3)
  출력  interim/room_mu3/interactions_final.jsonl, items_final.jsonl
        (interim/room/ 은 건드리지 않음)

실행:
    .venv/bin/python scripts/room_scope_mu3.py
"""
import json
import shutil
from collections import Counter
from pathlib import Path

from room_scope import MIN_ITEM_BY_SCOPE

SRC = Path("interim/room")
OUT = Path("interim/room_mu3")
MIN_USER = 3


def kcore(pairs, scope_of_item):
    current = pairs
    while True:
        uc = Counter(u for u, _ in current)
        ic = Counter(i for _, i in current)
        nxt = [(u, i) for u, i in current if uc[u] >= MIN_USER and ic[i] >= MIN_ITEM_BY_SCOPE[scope_of_item[i]]]
        if len(nxt) == len(current):
            return nxt
        current = nxt


def main():
    catalog = {}
    with (SRC / "items_final.jsonl").open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            catalog[it["item_id"]] = it["scope"]
    pairs, seen = [], set()
    with (SRC / "interactions_all.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            p = (r["user_id"], r["item_id"])
            assert r["item_id"] in catalog and p not in seen   # 카탈로그 밖·중복 쌍 없음 (reviews 단계에서 이미 거름)
            seen.add(p)
            pairs.append(p)
    keep = set(kcore(pairs, catalog))

    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with (SRC / "interactions_all.jsonl").open(encoding="utf-8") as fin, \
            (OUT / "interactions_final.jsonl").open("w", encoding="utf-8") as fout:
        for line in fin:
            r = json.loads(line)
            if (r["user_id"], r["item_id"]) in keep:
                fout.write(line)
                n += 1
    shutil.copy2(SRC / "items_final.jsonl", OUT / "items_final.jsonl")
    print(f"입력 쌍 {len(pairs):,} → k-core(사용자 ≥{MIN_USER}, 상품 ≥{MIN_ITEM_BY_SCOPE}) "
          f"상호작용 {n:,} / 사용자 {len({u for u, _ in keep}):,} / 상품 {len({i for _, i in keep}):,} → {OUT}/")


if __name__ == "__main__":
    main()
