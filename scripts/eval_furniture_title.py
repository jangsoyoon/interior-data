"""
가구 태깅에 상품명을 넣을지 정한다: 손 라벨 가구 30개로 Qwen·Claude × 상품명 있음/없음 비교.

다이닝 v2 에서 Qwen 은 상품명의 "Mid Century" 같은 문구에 끌려 스타일이 틀려서 가구를 이미지만으로 다시 태깅했다.
Claude 도 같은지 확인하고, 결과를 방 꾸미기 가구(침대·책상·책장 등)와 다이닝 재태깅에 그대로 적용한다.

입력
    human_labels.json, interim/pilot_sample.jsonl
    interim/pilot_results/local_Qwen2.5-VL-7B-Instruct-4bit.jsonl   (Qwen, 상품명 있음)
    interim/vision_tags_furniture_notitle.jsonl                      (Qwen, 상품명 없음: v2 재태깅)
    interim/pilot_results/claude_claude-haiku-5-5_dining_furniture.jsonl          (Claude, 상품명 있음)
    interim/pilot_results/claude_claude-haiku-5-5_notitle_dining_furniture.jsonl  (Claude, 상품명 없음)

실행 (interior-data 폴더에서):
    .venv/bin/python scripts/pilot_vision.py --backend claude --scope dining_furniture
    .venv/bin/python scripts/pilot_vision.py --backend claude --scope dining_furniture --no-title
    .venv/bin/python scripts/eval_furniture_title.py
"""
import json
from pathlib import Path

from eval_human_labels import apply_modern_rule, group_of

RUNS = {
    "Qwen 7B · 상품명 있음": Path("interim/pilot_results/local_Qwen2.5-VL-7B-Instruct-4bit.jsonl"),
    "Qwen 7B · 상품명 없음": Path("interim/vision_tags_furniture_notitle.jsonl"),
    "Claude Haiku · 상품명 있음": Path("interim/pilot_results/claude_claude-haiku-5-5_dining_furniture.jsonl"),
    "Claude Haiku · 상품명 없음": Path("interim/pilot_results/claude_claude-haiku-5-5_notitle_dining_furniture.jsonl"),
}
# 상품명 문구에 끌릴 만한 스타일 단어 (상품명에 들어 있는 상품을 따로 본다)
TITLE_STYLE_WORDS = ["mid century", "mid-century", "modern", "farmhouse", "rustic", "industrial", "vintage",
                     "retro", "traditional", "classic", "contemporary", "boho", "french", "minimalist"]


def load(path):
    out = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        out[r["item_id"]] = r["pred"].get("style") or []
    return out


def main():
    human = json.loads(Path("human_labels.json").read_text(encoding="utf-8"))
    sample = {json.loads(l)["item_id"]: json.loads(l) for l in Path("interim/pilot_sample.jsonl").open(encoding="utf-8")}
    runs = {name: load(p) for name, p in RUNS.items() if p.exists()}
    targets = [iid for iid, it in sample.items()
               if it["scope"] == "dining_furniture" and human.get(iid, {}).get("styles")
               and all(iid in r for r in runs.values())]
    worded = {iid for iid in targets if any(w in sample[iid]["title"].lower() for w in TITLE_STYLE_WORDS)}
    print(f"비교 대상 가구: {len(targets)}개 (상품명에 스타일 단어가 있는 상품 {len(worded)}개)\n")
    print(f"{'방식':<28}{'정확히':>8}{'같은 계열':>10}{'  스타일 단어 있는 상품(정확히)':>18}")
    for name, preds in runs.items():
        exact = group = w_ok = 0
        for iid in targets:
            gold = set(human[iid]["styles"])
            pred = apply_modern_rule(preds[iid])  # build_kg.py 와 같은 후처리
            ok = bool(pred) and pred[0] in gold
            exact += ok
            group += bool(pred) and group_of(pred[0]) in {group_of(g) for g in gold}
            w_ok += ok and iid in worded
        n = len(targets)
        print(f"{name:<28}{exact / n * 100:>7.1f}%{group / n * 100:>9.1f}%   {w_ok}/{len(worded)}")


if __name__ == "__main__":
    main()
