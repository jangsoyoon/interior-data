"""
같은 상품의 투영 벡터 여러 개(f32 + ids)를 평균 내고 다시 길이 1로 맞춘다 (생성 흔들림 줄이기용).
모든 입력에 있는 상품만 남기고, 출력 ids 는 첫 입력의 순서를 따른다.

실행: .venv/bin/python scripts/average_vectors.py out_prefix a.f32:a_ids.txt b.f32:b_ids.txt ... [--dim 64]
출력: out_prefix.f32, out_prefix_ids.txt
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--dim", type=int, default=64)
    a = ap.parse_args()
    sets = []
    for spec in a.inputs:
        f, ids = spec.split(":")
        ids = Path(ids).read_text().split()
        m = np.fromfile(f, dtype="<f4").reshape(len(ids), a.dim)
        sets.append(dict(zip(ids, m)))
    keep = [i for i in sets[0] if all(i in s for s in sets[1:])]
    mean = np.mean([[s[i] for i in keep] for s in sets], axis=0)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True).clip(min=1e-12)
    mean.astype("<f4").tofile(f"{a.out}.f32")
    Path(f"{a.out}_ids.txt").write_text("\n".join(keep) + "\n")
    print(f"{len(keep)}개 (입력 {len(sets)}개 평균, 길이 1) → {a.out}.f32")


if __name__ == "__main__":
    main()
