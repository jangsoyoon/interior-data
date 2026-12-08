"""
v4b: 서비스의 품목 짝 목록(complements.csv)을 지식그래프의 카테고리 → 카테고리 관계(pairs_with)로 넣는다.
v4a 데이터셋을 그대로 복사하고 relations.csv 에 한 줄, kg.csv 에 aux → aux 줄만 더한다 (태그·카테고리는 그대로).

규칙
  - 출처: v4a 에서 갱신한 out/backend/complements.csv (바뀐 카테고리 이름 기준)
  - 양쪽 카테고리가 모두 그 데이터셋에 있고 상품과 연결된(in_category 의 tail 인) 쌍만
    → 명세 5.4: 모든 aux 는 item → aux 트리플의 tail 이어야 함 (기존 shade_of 와 같은 조건)
  - 자기 자신과 잇는 쌍은 뺀다
  - 명세상 kg.csv 관계는 양방향 (역방향 트리플은 학습 코드가 reverse_sentence 로 자동 생성,
    같은 관계의 역방향을 넣으면 validate 의 E_KG_REVERSE 에러) → A→B, B→A 가 모두 있어도 한 줄만 넣는다.
    남기는 방향: 한쪽만 있으면 그 방향, 둘 다 있으면 이름 순으로 앞선 카테고리를 head 로
  - 다른 데이터셋을 건너는 쌍, 빠진 쌍은 목록으로 (out-dir/../complement_pairs_report.txt)

실행 (interior-data 폴더에서):
    .venv/bin/python scripts/add_complement_relations.py out/interior_v4a_dining/raw out/interior_v4b_dining/raw
    .venv/bin/python scripts/add_complement_relations.py out/interior_v4a_room/raw out/interior_v4b_room/raw
"""
import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

from build_kg import slug

COMPLEMENTS = Path("out/backend/complements.csv")
PRODUCTS = Path("out/backend/products.csv")
RELATION = ("pairs_with", "aux", "aux", "{head} is often paired with {tails}", "{tail} is often paired with {head}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src", help="v4a raw 폴더")
    parser.add_argument("dst", help="v4b raw 폴더 (새로 만듦)")
    args = parser.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("interactions.jsonl", "items.csv", "auxs.csv"):
        shutil.copyfile(src / name, dst / name)

    with (src / "kg.csv").open(encoding="utf-8") as f:
        kg = list(csv.reader(f))
    # 이 데이터셋에서 상품과 연결된 카테고리 aux
    linked = {r[4] for r in kg[1:] if r[0] == "item" and r[2] == "in_category"}
    with (src / "auxs.csv").open(encoding="utf-8") as f:
        aux_name = {r["aux_id"]: r["name"] for r in csv.DictReader(f)}
    # 카탈로그 전체(백엔드)에서 카테고리가 어느 쪽 데이터셋 소속인지 (scope 로 다이닝/방 꾸미기 구분)
    with PRODUCTS.open(encoding="utf-8") as f:
        cat_scope = {r["category"]: r["scope"] for r in csv.DictReader(f)}
    here_scopes = {cat_scope[aux_name[a]] for a in linked if aux_name[a] in cat_scope}

    with COMPLEMENTS.open(encoding="utf-8") as f:
        comps = [(r["anchor_category"], r["target_category"]) for r in csv.DictReader(f)]

    directed = set()
    cross, missing, self_pairs = [], [], []
    for a, b in comps:
        in_a, in_b = cat_scope.get(a) in here_scopes, cat_scope.get(b) in here_scopes
        if not (in_a or in_b):
            continue  # 다른 데이터셋 안의 쌍
        if a == b:
            self_pairs.append((a, b))
            continue
        if in_a != in_b:
            cross.append((a, b))
            continue
        ha, hb = f"category:{slug(a)}", f"category:{slug(b)}"
        if ha not in linked or hb not in linked:
            missing.append((a, b, [c for c, h in ((a, ha), (b, hb)) if h not in linked]))
            continue
        directed.add((ha, hb))

    # 양방향: 쌍마다 한 줄
    rows = []
    for ha, hb in sorted(directed):
        if (hb, ha) in directed and hb < ha:
            continue  # 둘 다 있으면 이름 순으로 앞선 쪽을 head 로 (그 줄은 다른 차례에 들어감)
        rows.append(("aux", ha, RELATION[0], "aux", hb))
    both = sum(1 for ha, hb in directed if (hb, ha) in directed) // 2

    with (dst / "kg.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows(kg)
        w.writerows(rows)
    with (src / "relations.csv").open(encoding="utf-8") as f:
        rel = list(csv.reader(f))
    assert RELATION[0] not in {r[0] for r in rel}
    with (dst / "relations.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows(rel + [list(RELATION)])

    cats_used = {r[1] for r in rows} | {r[4] for r in rows}
    lines = [
        f"출처 {COMPLEMENTS}: {len(comps)}줄 (방향 있는 품목 짝)",
        f"이 데이터셋 안의 쌍 {len(directed)}개 (방향 기준) → 양방향이라 {len(rows)}줄 "
        f"(A→B, B→A 가 모두 있던 쌍 {both}개를 한 줄로)",
        f"pairs_with 에 쓰인 카테고리 {len(cats_used)}개 / 이 데이터셋 카테고리 {len(linked)}개",
        f"자기 자신과 잇는 쌍 (뺌): {self_pairs or '없음'}",
        f"\n다른 데이터셋을 건너는 쌍 (뺌) {len(cross)}개:",
        *[f"  {a} → {b}" for a, b in cross],
        f"\n카테고리가 이 데이터셋에 없거나 상품과 연결되지 않은 쌍 (뺌) {len(missing)}개:",
        *[f"  {a} → {b}  (없는 쪽: {', '.join(m)})" for a, b, m in missing],
        f"\n넣은 줄 {len(rows)}개:",
        *[f"  {aux_name[r[1]]} — {aux_name[r[4]]}" for r in rows],
    ]
    report = dst.parent / "complement_pairs_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"→ {dst}, 보고서 {report}")


if __name__ == "__main__":
    main()
