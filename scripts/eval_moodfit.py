"""
원하는 스타일 + 목록의 "지금 공간 어울림" 배수 평가 (make_moodfit_task.py → label_moodfit_claude.py 다음).

같은 후보·같은 라벨로 배수마다 base + w × unit 으로 다시 줄 세우고 상위 5개를 잰다.
  닮음 NDCG@5   : similar 점수만 (원래 목적이 얼마나 지켜지나, 떨어지면 안 된다)
  어울림 NDCG@5 : fit 점수만 (보조 점수가 노린 것)
  둘 다 NDCG@5  : similar + fit (0~4)
  둘 다 P@5     : 상위 5개 중 similar ≥ 1 이고 fit ≥ 1 인 비율
과제 단위 부트스트랩으로 배수 0 대비 차이의 95% 구간을 같이 보여 준다 (과제가 적어 방향성 근거).

정하는 법: 닮음 NDCG@5 가 배수 0 보다 0.01 넘게 떨어지지 않는 배수 중 둘 다 NDCG@5 가 가장 높은 것

실행: python scripts/eval_moodfit.py  [--labels interim/moodfit/labels_claude.json]
"""
import argparse
import json
import math
import random
from pathlib import Path

from make_moodfit_task import POOL_FILE

DEFAULT_LABELS = Path("interim/moodfit/labels_claude.json")
K = 5
MAX_SIMILAR_DROP = 0.01


def ndcg(gains, ideal, k=K):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(ideal, reverse=True)[:k]))
    return dcg / idcg if idcg else 0.0


def task_metrics(task, labels, w):
    cands = [c for c in task["candidates"] if f"{task['task']}|{c['item_id']}" in labels]
    if not cands:
        return None
    lab = {c["item_id"]: labels[f"{task['task']}|{c['item_id']}"] for c in cands}
    ranked = sorted(cands, key=lambda c: (c["base"] + w * c["unit"], c["item_id"]), reverse=True)
    sim = [lab[c["item_id"]]["similar"] for c in ranked]
    fit = [lab[c["item_id"]]["fit"] for c in ranked]
    both = [s + f for s, f in zip(sim, fit)]
    good = [1 if s >= 1 and f >= 1 else 0 for s, f in zip(sim, fit)]
    return {
        "similar": ndcg(sim, sim),
        "fit": ndcg(fit, fit),
        "both": ndcg(both, both),
        "p5": sum(good[:K]) / min(K, len(good)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    data = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    weights, served, tasks = data["weights"], data["served_weight"], data["tasks"]
    labels = json.loads(args.labels.read_text())

    per_w = {w: [task_metrics(t, labels, w) for t in tasks] for w in weights}
    keep = [i for i in range(len(tasks)) if all(per_w[w][i] for w in weights)]
    if not keep:
        print("라벨이 있는 과제가 없어요")
        return
    print(f"과제 {len(keep)}개 · 라벨 {len(labels)}개 ({args.labels.name}) · 지금 백엔드 배수 {served}\n")
    keys = ["similar", "fit", "both", "p5"]
    mean = {w: {k: sum(per_w[w][i][k] for i in keep) / len(keep) for k in keys} for w in weights}
    print(f"{'배수':>6} {'닮음':>8} {'어울림':>8} {'둘 다':>8} {'둘다 P@5':>9}   둘 다 차이(배수 0 대비, 95% 구간)")
    rng = random.Random(0)
    for w in weights:
        diffs = []
        for _ in range(args.boot):
            sample = [rng.choice(keep) for _ in keep]
            diffs.append(sum(per_w[w][i]["both"] - per_w[weights[0]][i]["both"] for i in sample) / len(sample))
        diffs.sort()
        lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]
        m = mean[w]
        mark = " ← 지금" if abs(w - served) < 1e-9 else ""
        print(f"{w:>6.2f} {m['similar']:>8.3f} {m['fit']:>8.3f} {m['both']:>8.3f} {m['p5']:>9.3f}   "
              f"{m['both'] - mean[weights[0]]['both']:+.3f} ({lo:+.3f} ~ {hi:+.3f}){mark}")

    ok = [w for w in weights if mean[w]["similar"] >= mean[weights[0]]["similar"] - MAX_SIMILAR_DROP]
    best = max(ok, key=lambda w: mean[w]["both"])
    print(f"\n닮음이 {MAX_SIMILAR_DROP} 넘게 떨어지지 않는 배수 중 둘 다 NDCG@5 가 가장 높은 배수: {best}")
    print("(Claude 대리 라벨, 과제 수가 적어 방향성 근거. 바꾸려면 application.yml 의 interior.scoring.current-room-fit)")


if __name__ == "__main__":
    main()
