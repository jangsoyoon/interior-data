"""
사람 라벨(정답)과 모델 예측, 판매자 스타일을 비교한다.

입력
    human_labels.json  (라벨링 화면에서 다운로드한 파일을 interior-data 폴더에 둔다)
    interim/pilot_sample.jsonl  (판매자 스타일 = style_std)
    interim/pilot_results/*.jsonl  (모델 예측: 있는 것만 비교)
      - local_Qwen2.5-VL-7B-Instruct-4bit.jsonl
      - claude_claude-haiku-5-5.jsonl

실행 (interior-data 폴더에서):
    python scripts/eval_human_labels.py
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

HUMAN_FILE = Path("human_labels.json")
SAMPLE_FILE = Path("interim/pilot_sample.jsonl")
MODEL_FILES = {
    "Qwen2.5-VL 7B (로컬)": Path("interim/pilot_results/local_Qwen2.5-VL-7B-Instruct-4bit.jsonl"),
    "Claude Haiku 5.5 (API)": Path("interim/pilot_results/claude_claude-haiku-5-5.jsonl"),
}

# 스타일 묶음: 정확히 같지 않아도 사람이 보기에 같은 계열이면 맞은 것으로 보는 두 번째 기준
STYLE_GROUPS = {
    "modern": {"Modern", "Contemporary", "Minimalist", "Mid-Century Modern"},
    "classic": {"Classic", "Traditional", "Transitional", "French Country", "Art Deco"},
    "rustic": {"Farmhouse", "Industrial", "Vintage", "Casual"},
    "eclectic": {"Bohemian", "Asian"},
}


def group_of(style):
    return next((g for g, members in STYLE_GROUPS.items() if style in members), style)


def apply_modern_rule(styles):
    """build_kg.py와 같은 후처리: 더 구체적인 스타일과 함께 나온 Modern은 뺀다."""
    if "Modern" in styles and len(styles) > 1:
        return [s for s in styles if s != "Modern"]
    return styles


def load_predictions(path):
    preds = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            preds[r["item_id"]] = {k: r["pred"].get(k) or [] for k in ("style", "finish", "color", "material")}
    return preds


def main():
    human = json.loads(HUMAN_FILE.read_text(encoding="utf-8"))
    sample = {json.loads(l)["item_id"]: json.loads(l) for l in SAMPLE_FILE.open(encoding="utf-8")}
    models = {name: load_predictions(p) for name, p in MODEL_FILES.items() if p.exists()}
    missing = [name for name, p in MODEL_FILES.items() if not p.exists()]

    # 비교 대상: 사람이 스타일을 고른 상품 중 모든 모델에 예측이 있는 것 (같은 상품으로 공정하게 비교)
    targets = [iid for iid, h in human.items()
               if h.get("styles") and iid in sample and all(iid in m for m in models.values())]
    print(f"비교 대상: {len(targets)}개 / 모델: {', '.join(models)}"
          + (f"  (결과 없음: {', '.join(missing)})" if missing else "") + "\n")

    candidates = {"판매자 스타일 (메타데이터)": lambda iid: sample[iid].get("style_std") or []}
    for name, preds in models.items():
        candidates[name] = (lambda p: lambda iid: p[iid]["style"])(preds)
        candidates[name + " + Modern 후처리"] = (lambda p: lambda iid: apply_modern_rule(p[iid]["style"]))(preds)

    print(f"{'방식':<38}{'정확히 일치':>10}{'같은 계열':>10}   범위별(정확히)")
    for name, fn in candidates.items():
        exact = group = 0
        by_scope = defaultdict(lambda: [0, 0])
        for iid in targets:
            gold = set(human[iid]["styles"])
            pred = fn(iid)
            ok = bool(pred) and pred[0] in gold
            ok_group = bool(pred) and group_of(pred[0]) in {group_of(g) for g in gold}
            exact += ok
            group += ok_group
            by_scope[sample[iid]["scope"]][0] += ok
            by_scope[sample[iid]["scope"]][1] += 1
        n = len(targets)
        scope_txt = "  ".join(f"{s} {h}/{t}" for s, (h, t) in by_scope.items())
        print(f"{name:<38}{exact / n * 100:>9.1f}%{group / n * 100:>9.1f}%   {scope_txt}")

    # 두 모델이 다르게 답한 상품: 어느 쪽이 사람과 맞았는지
    if len(models) == 2:
        (a_name, a), (b_name, b) = models.items()
        diff = [iid for iid in targets if (a[iid]["style"][:1] != b[iid]["style"][:1])]
        a_win = sum(1 for iid in diff if a[iid]["style"][:1] and a[iid]["style"][0] in human[iid]["styles"])
        b_win = sum(1 for iid in diff if b[iid]["style"][:1] and b[iid]["style"][0] in human[iid]["styles"])
        print(f"\n[두 모델의 1순위가 다른 상품 {len(diff)}개] {a_name} 맞음 {a_win} / {b_name} 맞음 {b_win}")

        # 색상·소재도 두 모델이 얼마나 같은 답을 내는지 (사람 라벨은 스타일만 있으므로 일치율만)
        for key in ("color", "material", "finish"):
            agree = sum(1 for iid in targets if set(a[iid][key]) & set(b[iid][key]))
            print(f"  {key:<9} 두 모델이 하나 이상 같은 값을 고른 비율: {agree / len(targets) * 100:.0f}%")

    dist = Counter(human[iid]["styles"][0] for iid in targets)
    print("\n[사람이 고른 1순위 스타일 분포]")
    for s, c in dist.most_common():
        print(f"  {c:>3}  {s}")


if __name__ == "__main__":
    main()
