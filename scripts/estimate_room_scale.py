"""
방 꾸미기 SPiKE 데이터 규모 추정 (데이터셋은 만들지 않는다).

room v1 의 거르는 단계 (room_scope.py)
  ① 카테고리 25개  ② 상품 평점 수 20개 이상  ③ 품목당 상한×2 무작위 추출
  ④ k-core: 사용자 리뷰 5건 이상, 가구 상품 1건 이상, 그 외 상품 3건 이상  ⑤ 품목 상한(3,000/1,500) 후 k-core 다시
이 단계를 하나씩 낮추거나 넓히면 사용자·상품·상호작용, 그리고 「서로 다른 가구 품목을 2개 이상 산 사용자」가 얼마나 되는지 센다.

하위 명령
  scan      원본 메타·리뷰를 한 번 훑어 넓은 범위(Furniture·Bedding·Home Décor·Wall Art·Seasonal Decor) 상품과
            그 리뷰의 (사용자, 상품) 쌍만 interim/scale/ 에 저장 (1시간 가까이 걸림)
  estimate  시나리오별 숫자

실행 (interior-data 폴더에서):
    PYTHONPATH=scripts .venv/bin/python -u scripts/estimate_room_scale.py scan
    PYTHONPATH=scripts .venv/bin/python scripts/estimate_room_scale.py estimate
"""
import argparse
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from room_scope import CAPS, META_FILE, MIN_USER, POOL_FACTOR, REVIEWS_FILE, classify, plain

OUT = Path("interim/scale")
BROAD_TOP = {"furniture", "bedding", "home decor products", "wall art", "seasonal decor"}
FURNITURE_NOW = {"Beds", "Nightstands", "Dressers", "Vanities", "Desks", "Desk Chairs", "Bookcases", "Floating Shelves"}
RE_ASIN = re.compile(r'"parent_asin": "([^"]+)"')
RE_USER = re.compile(r'"user_id": "([^"]+)"')


def scan(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    n = 0
    with META_FILE.open(encoding="utf-8") as f:
        for line in f:
            n += 1
            if n % 500_000 == 0:
                print(f"... 메타 {n:,}", file=sys.stderr)
            if '"categories"' not in line:
                continue
            it = json.loads(line)
            cats = it.get("categories") or []
            if len(cats) < 2 or plain(cats[1]) not in BROAD_TOP:
                continue
            hit = classify(it)
            fine = hit[1] if hit else None
            rows.append({"item_id": it["parent_asin"], "now_cat": fine, "top": plain(cats[1]),
                         "path": " > ".join(cats[1:4]), "leaf": cats[3] if len(cats) > 3 else cats[-1],
                         "rating_number": it.get("rating_number") or 0,
                         "usable": bool(it.get("title")) and bool(it.get("images"))})
    items = pd.DataFrame(rows).drop_duplicates("item_id")
    items.to_parquet(OUT / "items.parquet")
    print(f"넓은 범위 상품 {len(items):,} (지금 25개 품목 {items.now_cat.notna().sum():,})")
    ids = set(items.item_id)
    n = kept = 0
    with REVIEWS_FILE.open(encoding="utf-8") as f, (OUT / "pairs.tsv").open("w") as out:
        for line in f:
            n += 1
            if n % 5_000_000 == 0:
                print(f"... 리뷰 {n:,} (남김 {kept:,})", file=sys.stderr)
            m = RE_ASIN.search(line)
            if not m or m.group(1) not in ids or '"text": ""' in line:
                continue
            u = RE_USER.search(line)
            if u:
                out.write(f"{u.group(1)}\t{m.group(1)}\n")
                kept += 1
    print(f"리뷰 {n:,}줄 중 넓은 범위 상품 리뷰 {kept:,}")


def kcore(df, min_user):
    """df: user, item, min_item(상품별 최소 리뷰 수 칸). 사용자·상품 기준을 만족할 때까지 반복해서 거른다"""
    while True:
        uc = df.groupby("user")["item"].transform("size")
        ic = df.groupby("item")["user"].transform("size")
        keep = (uc >= min_user) & (ic >= df["min_item"])
        if keep.all():
            return df
        df = df[keep]


def describe(name, df, furn_col="furn"):
    users, items = df.user.nunique(), df.item.nunique()
    f = df[df[furn_col].notna()][["user", furn_col]].drop_duplicates()
    per_user = f.groupby("user")[furn_col].nunique()
    multi = int((per_user >= 2).sum())
    return {"시나리오": name, "사용자": users, "상품": items, "상호작용": len(df),
            "가구 산 사용자": int(per_user.size), "가구 품목 2개 이상": multi}


def top_pairs(df, furn_col="furn", k=8):
    f = df[df[furn_col].notna()][["user", furn_col]].drop_duplicates()
    c = Counter()
    for _, g in f.groupby("user")[furn_col]:
        c.update(combinations(sorted(set(g)), 2))
    return c.most_common(k)


def estimate(args):
    items = pd.read_parquet(OUT / "items.parquet")
    pairs = pd.read_csv(OUT / "pairs.tsv", sep="\t", names=["user", "item"], dtype=str)
    # 메모리·속도: 문자열 → 정수 번호
    pairs["user"] = pd.factorize(pairs["user"])[0].astype(np.int32)
    items = items[items.usable].reset_index(drop=True)
    code = pd.Series(np.arange(len(items), dtype=np.int32), index=items.item_id)
    pairs["item"] = pairs["item"].map(code)
    pairs = pairs.dropna().astype({"item": np.int32}).drop_duplicates()
    df = pairs.join(items.drop(columns=["item_id", "usable"]), on="item")
    for col in ("now_cat", "top", "leaf"):
        df[col] = df[col].astype("category")
    print(f"넓은 범위 리뷰 쌍 {len(df):,}, 사용자 {df.user.nunique():,}, 상품 {df.item.nunique():,}")
    # 가구 품목 이름: 지금 25개 품목은 그 이름, 그 밖의 Furniture 는 원본 경로 끝 이름
    df["furn_now"] = df.now_cat.where(df.now_cat.isin(FURNITURE_NOW))
    leaf = df.leaf.astype(object)
    now_cat = df.now_cat.astype(object)
    furn_all = pd.Series(np.where(now_cat.notna(), now_cat, leaf), index=df.index)
    keep = ((df.top == "furniture") & now_cat.isna()) | now_cat.isin(FURNITURE_NOW)
    df["furn_all"] = furn_all.where(keep).astype("category")

    now = df[df.now_cat.notna()].copy()
    res = []

    def run(name, base, min_user, item_furn, item_other, furn_col):
        d = base.copy()
        furn = d[furn_col].notna() if furn_col == "furn_all" else d.now_cat.isin(FURNITURE_NOW)
        d["min_item"] = np.where(furn, item_furn, item_other)
        d = kcore(d, min_user)
        d = d.rename(columns={furn_col: "furn"})
        r = describe(name, d)
        res.append(r)
        return d

    # ③ 무작위 추출을 흉내: 품목마다 평점 수 20 이상 상품에서 상한×2 를 무작위로 (room_scope 와 같은 시드는 아니어서 근사)
    rng = np.random.default_rng(42)
    elig = now[now.rating_number >= 20].drop_duplicates("item")[["item", "now_cat"]]
    sampled = set()
    for cat, g in elig.groupby("now_cat"):
        k = min(len(g), CAPS[cat] * POOL_FACTOR)
        sampled.update(rng.choice(g.item.values, k, replace=False))
    s0 = now[now.item.isin(sampled)]
    s1 = now[now.rating_number >= 20]

    run("A. 지금 기준 근사 (25품목·평점20·무작위 추출·k5/1/3, 상한 전)", s0, MIN_USER, 1, 3, "furn_now")
    run("B. 무작위 추출 없앰", s1, MIN_USER, 1, 3, "furn_now")
    run("C. B + 평점 수 기준 없앰", now, MIN_USER, 1, 3, "furn_now")
    run("D. C + 사용자 k 5→3", now, 3, 1, 3, "furn_now")
    run("E. D + 모든 상품 1건 이상", now, 3, 1, 1, "furn_now")
    run("F. C + 사용자 k 5→2, 모든 상품 1건", now, 2, 1, 1, "furn_now")
    furn_scope = df[df.now_cat.notna() | (df.top == "furniture")]
    run("G. 범위: 25품목 + 다른 가구 전체 (거실·식탁·수납 등), k5/1/3", furn_scope, MIN_USER, 1, 3, "furn_all")
    run("H. G + 사용자 k 5→3", furn_scope, 3, 1, 3, "furn_all")
    run("I. 범위: Furniture·Bedding·Home Décor·Wall Art·Seasonal 전체, k5/1/3", df, MIN_USER, 1, 3, "furn_all")
    run("J. I + 사용자 k 5→3", df, 3, 1, 3, "furn_all")
    out = pd.DataFrame(res)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(out.to_string(index=False))
    out.to_csv(OUT / "estimate.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "estimate"])
    a = ap.parse_args()
    {"scan": scan, "estimate": estimate}[a.cmd](a)


if __name__ == "__main__":
    main()
