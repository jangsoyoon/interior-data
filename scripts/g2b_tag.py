"""
조달청 나라장터 상품(out/backend/products_kr.csv)에 스타일·마감·색상·소재 속성을 붙인다.

조달청 데이터에는 이 속성들이 없어서 지금은 비어 있다 → 상세 페이지 태그, 태그 페이지, 브랜드 소개,
비슷한 상품·어울리는 조합 점수에서 빠진다. 아마존 상품과 같은 방법(Claude Haiku 가 사진 + 상품명을 보고
같은 표준 값 목록에서 고른다, tag_vision_claude.py)으로 붙인다.

순서 (interior-data 폴더에서):
    1. 태깅할 상품 목록 만들기 (API 호출 없음)
         PYTHONPATH=scripts .venv/bin/python scripts/g2b_tag.py prepare
    2. 사진 받기 (shop.g2b.go.kr, 512px 로 줄여 images/ 에 저장. 다시 실행해도 받은 건 건너뜀)
         .venv/bin/python -u scripts/prefetch_images.py --items interim/g2b/items.jsonl
    3. 비용 확인 (API 호출 없음) → 제출 (비용이 생김. 예상 비용을 보여 주고 yes 를 입력해야 제출)
         PYTHONPATH=scripts .venv/bin/python scripts/tag_vision_claude.py --dataset g2b estimate
         PYTHONPATH=scripts .venv/bin/python scripts/tag_vision_claude.py --dataset g2b submit
    4. 상태 확인 / 결과 받기 (보통 1시간 안쪽, 여러 번 실행해도 안전)
         PYTHONPATH=scripts .venv/bin/python scripts/tag_vision_claude.py --dataset g2b status
         PYTHONPATH=scripts .venv/bin/python scripts/tag_vision_claude.py --dataset g2b collect
    5. products_kr.csv 에 반영 (처음 한 번 원본을 products_kr.untagged.csv 로 남긴다)
         PYTHONPATH=scripts .venv/bin/python scripts/g2b_tag.py apply
    6. 사진 벡터 (CLIP, 아마존 상품과 같은 모델) → 백엔드 벡터 파일에 붙이기
         .venv/bin/python -u scripts/embed_images.py --items interim/g2b/items.jsonl --out-prefix interim/g2b/image_emb
         PYTHONPATH=scripts .venv/bin/python scripts/g2b_tag.py embed-merge
       조달청 상품은 지금 사진 벡터가 없어서 "비슷한 상품"이 같은 품목 안 가격순으로만 나오고,
       "어울리는 조합"도 비교할 근거가 없어 인기 상품이 그대로 나온다. 벡터를 붙이면 사진으로 비교한다.
    그다음 백엔드를 다시 띄우면 CatalogSeeder 가 새 속성을, 이미지 유사도가 새 벡터를 읽는다.

g2b_to_catalog.py 로 products_kr.csv 를 다시 만들었으면 5번(apply)만, export_backend.py 로 벡터 파일을
다시 만들었으면 embed-merge 만 다시 하면 된다 (받은 태그·만든 벡터는 interim/g2b 에 남아 있다).
"""
import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

CATALOG = Path("out/backend/products_kr.csv")
BACKUP = Path("out/backend/products_kr.untagged.csv")
ITEMS = Path("interim/g2b/items.jsonl")
TAGS = Path("interim/g2b/vision_tags.jsonl")

ARRAY_COLUMNS = ("styles", "finishes", "color_names", "color_bases", "materials")


def read_catalog():
    with CATALOG.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def cmd_prepare(_args):
    _, rows = read_catalog()
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    n = no_image = 0
    with ITEMS.open("w", encoding="utf-8") as f:
        for r in rows:
            if not r["image_url"]:
                no_image += 1
                continue
            # tag_vision_claude.py 가 쓰는 칸: item_id, title(상품명), category_fine(품목 확인용), scope, image_url
            f.write(json.dumps({
                "item_id": r["item_id"],
                "title": r["title"] or r["name"],
                "category_fine": r["category"],
                "scope": r["scope"],
                "image_url": r["image_url"],
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"태깅 대상 {n:,}개 → {ITEMS}  (사진 없음 {no_image:,}개 제외)")
    print("다음: .venv/bin/python -u scripts/prefetch_images.py --items interim/g2b/items.jsonl")


def read_tags():
    tags = {}
    if not TAGS.exists():
        return tags
    with TAGS.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            tags[r["item_id"]] = r  # 같은 상품이 두 번 있으면 나중 것
    return tags


def cmd_apply(_args):
    tags = read_tags()
    if not tags:
        print(f"태그 결과가 없습니다: {TAGS}  (tag_vision_claude.py --dataset g2b collect 먼저)")
        return
    if not BACKUP.exists():
        shutil.copyfile(CATALOG, BACKUP)
        print(f"원본을 남겼습니다: {BACKUP}")

    fields, rows = read_catalog()
    tagged = off_category = 0
    styles, colors, materials = Counter(), Counter(), Counter()
    for r in rows:
        t = tags.get(r["item_id"])
        if not t:
            continue
        pred = t["pred"]
        # 표준 값 색상은 큰 색(White, Brown …)이라 세부 색과 큰 색 칸에 같은 값을 넣는다 (아마존 상품과 같은 규칙)
        values = {
            "styles": pred["style"],
            "finishes": pred["finish"],
            "color_names": pred["color"],
            "color_bases": pred["color"],
            "materials": pred["material"],
        }
        for col in ARRAY_COLUMNS:
            r[col] = "|".join(values[col])
        attrs = json.loads(r["attributes"]) if r["attributes"] else {}
        attrs.update({
            "styles": pred["style"],
            "finishes": pred["finish"],
            "colors": pred["color"],
            "materials": pred["material"],
            "visionModel": t.get("model"),
        })
        if t.get("in_category") is False:
            # 품목이 틀려 보이는 상품: 지우지 않고 표시만 (조달청 분류를 그대로 믿을지 나중에 판단)
            attrs["visionInCategory"] = False
            off_category += 1
        r["attributes"] = json.dumps(attrs, ensure_ascii=False)
        tagged += 1
        styles.update(pred["style"])
        colors.update(pred["color"])
        materials.update(pred["material"])

    tmp = CATALOG.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(CATALOG)

    print(f"속성 반영 {tagged:,} / {len(rows):,}개 → {CATALOG}")
    print(f"품목이 틀려 보인다고 답한 상품 {off_category:,}개 (attributes.visionInCategory=false 로 표시만)")
    print("많이 나온 스타일:", ", ".join(f"{k} {v:,}" for k, v in styles.most_common(6)))
    print("많이 나온 색상:  ", ", ".join(f"{k} {v:,}" for k, v in colors.most_common(6)))
    print("많이 나온 소재:  ", ", ".join(f"{k} {v:,}" for k, v in materials.most_common(6)))
    print("다음: 백엔드를 다시 띄우면 새 속성이 적재됩니다.")


EMB_DIR = Path("out/backend")
G2B_EMB = Path("interim/g2b/image_emb.npy")
G2B_EMB_IDS = Path("interim/g2b/image_emb_ids.json")
DIM = 512


def cmd_embed_merge(_args):
    """조달청 사진 벡터를 백엔드 벡터 파일(image_emb.f32 + image_emb_ids.txt) 뒤에 붙인다. 이미 있는 상품은 건너뛴다"""
    import numpy as np

    if not G2B_EMB.exists():
        print(f"벡터가 없습니다: {G2B_EMB}  (embed_images.py --items interim/g2b/items.jsonl --out-prefix interim/g2b/image_emb 먼저)")
        return
    vectors_file, ids_file = EMB_DIR / "image_emb.f32", EMB_DIR / "image_emb_ids.txt"
    base_ids = [l for l in ids_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    base = np.fromfile(vectors_file, dtype="<f4")
    if base.size != len(base_ids) * DIM:
        raise SystemExit(f"기존 벡터 파일 크기가 맞지 않습니다: 값 {base.size:,}개, ID {len(base_ids):,}개 × {DIM}")

    new = np.load(G2B_EMB).astype("<f4")
    new_ids = json.loads(G2B_EMB_IDS.read_text(encoding="utf-8"))
    if new.shape != (len(new_ids), DIM):
        raise SystemExit(f"조달청 벡터 모양이 맞지 않습니다: {new.shape}, ID {len(new_ids):,}개")
    have = set(base_ids)
    keep = [i for i, iid in enumerate(new_ids) if iid not in have]
    if not keep:
        print(f"붙일 벡터가 없습니다 (조달청 {len(new_ids):,}개 모두 이미 있음).")
        return

    # 쓰는 도중 멈춰도 백엔드가 반쯤 쓴 파일을 읽지 않게 임시 파일에 쓰고 이름을 바꾼다 (ID 파일을 마지막에)
    merged = np.concatenate([base.reshape(-1, DIM), new[keep]])
    tmp_vec, tmp_ids = vectors_file.with_suffix(".f32.tmp"), ids_file.with_suffix(".txt.tmp")
    merged.astype("<f4").tofile(tmp_vec)
    tmp_ids.write_text("\n".join(base_ids + [new_ids[i] for i in keep]) + "\n", encoding="utf-8")
    tmp_vec.replace(vectors_file)
    tmp_ids.replace(ids_file)
    print(f"사진 벡터 {len(keep):,}개를 붙였습니다 → {vectors_file} (전체 {merged.shape[0]:,}개)")
    print("다음: 백엔드를 다시 띄우면 조달청 상품도 사진으로 비교합니다.")


def main():
    parser = argparse.ArgumentParser(description="조달청 상품 속성 태깅 (prepare → 사진 → tag_vision_claude → apply)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("apply")
    sub.add_parser("embed-merge")
    args = parser.parse_args()
    {"prepare": cmd_prepare, "apply": cmd_apply, "embed-merge": cmd_embed_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
