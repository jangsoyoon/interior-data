"""
우리가 만든 상품 투영 벡터(사진 글 등)를 팀원 export_text 폴더와 같은 형식으로 묶는다.
서비스는 INTERIOR_SPIKE_TEXT_DIRS 로 이 폴더를 읽는다.

폴더 내용
  manifest.json      modelVersion(투영 가중치를 만든 학습, 원본 export_text 의 값 그대로), dim 64, score "cosine",
                     normalized true, items.vectors / items.ids / items.rows, 우리 글 정보, sha256
  item_text_emb.f32  float32 little-endian row-major [rows, 64], 행마다 길이 1
  item_ids.txt       n번째 줄 = n번째 행의 item_id

modelVersion 은 반드시 투영에 쓴 text_proj_item.npz 가 나온 학습의 값이어야 한다
(같은 학습의 사용자 투영 벡터와만 비교할 수 있으므로). 그래서 --source 로 그 export_text 폴더를 받는다.

실행:
    .venv/bin/python scripts/pack_text_vectors.py --source out/spike/interior_room_v4b_layer2_text \
        --vectors interim/.../photo_avg3.f32 --ids interim/.../photo_avg3_ids.txt \
        --profile-version v1_haiku-5-5_noreview_photo_avg3 --note "사진 + 카탈로그 태그 글 3회 평균" \
        --out out/spike/interior_room_v4b_layer2_text_photo
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np


def sha(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="투영 가중치가 나온 팀원 export_text 폴더 (manifest.json 이 있는 곳)")
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--profile-version", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src = json.loads((Path(a.source) / "manifest.json").read_text(encoding="utf-8"))
    ids = Path(a.ids).read_text().splitlines()
    dim = src["dim"]
    m = np.fromfile(a.vectors, dtype="<f4")
    if m.size != len(ids) * dim:
        raise SystemExit(f"값 {m.size:,}개가 ids {len(ids):,} × {dim} 와 맞지 않음")
    m = m.reshape(len(ids), dim)
    if len(set(ids)) != len(ids):
        raise SystemExit("ids 에 중복이 있음")
    norms = np.linalg.norm(m, axis=1)
    if np.abs(norms - 1).max() > 1e-4:
        raise SystemExit(f"길이 1이 아닌 행이 있음 (최대 오차 {np.abs(norms - 1).max():.2e})")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m.astype("<f4").tofile(out / "item_text_emb.f32")
    (out / "item_ids.txt").write_text("\n".join(ids) + "\n")
    for f in ("project_text.py", "text_proj_item.npz"):   # 다시 투영할 수 있게 같은 가중치·스크립트를 같이 둔다
        if (Path(a.source) / f).exists():
            shutil.copy2(Path(a.source) / f, out / f)

    manifest = {
        "modelVersion": src["modelVersion"],
        "dataset": src.get("dataset"),
        "createdAt": datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds"),
        "vector": f"상품 프로필 텍스트의 투영 벡터. 글: {a.note or a.profile_version} (데이터 세션이 만든 글, 팀원 프로필 글 아님)",
        "normalized": True,
        "score": "cosine",
        "scoreNote": "길이 1인 벡터라 내적 = 코사인. 같은 학습(modelVersion)의 투영 벡터끼리 비교한다 "
                     "(상품끼리, 또는 같은 학습의 사용자 투영 벡터와). item_emb.f32, user_emb.f32, 다른 학습의 투영 벡터와 섞지 않는다",
        "dtype": "float32", "byteOrder": "little", "layout": "row-major",
        "dim": dim,
        "items": {"vectors": "item_text_emb.f32", "ids": "item_ids.txt", "rows": len(ids)},
        "idsNote": "ids 파일의 n번째 줄이 벡터 파일 n번째 행의 원래 ID다 (원본 데이터의 item_id)",
        "projection": src.get("projection"),
        "source": {
            "projectionFrom": str(a.source),
            "projectionModelVersion": src["modelVersion"],
            "profileVersion": a.profile_version,
            "profileNote": a.note,
            "vectorsFrom": str(a.vectors),
        },
        "sha256": {f: sha(out / f) for f in ("item_text_emb.f32", "item_ids.txt", "text_proj_item.npz", "project_text.py")
                   if (out / f).exists()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(ids):,}개 → {out}/ (modelVersion {src['modelVersion']})")


if __name__ == "__main__":
    main()
