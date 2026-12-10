"""
"사진 글 전용 투영기" 학습 데이터 (팀원 전달용). 핵심: 평가 상품이 학습에 섞이지 않게 한다.

하위 명령
  select  학습용 상품 고르기 (API 없음)
          다이닝 학습 모델(out/spike/interior_dining_v3/item_ids.txt) 상품 중
          - 평가 후보(interim/photo_profiles_v1/photo_ids.txt) 제외
          - 처음 보는 상품(holdout) 제외: --holdout 파일이 있으면 그 목록,
            없으면 holdout200 모델(out/spike/interior_dining_v3_holdout200_text/item_ids.txt)에 없는 상품 전부 (200개를 포함하는 더 넓은 집합)
          - 이미지(images/{id}.jpg) 없는 상품 제외
          품목(KG in_category) 비율을 평가 후보와 같게, 품목마다 seed 고정 무작위 → interim/photo_profiles_train/train_ids.txt
  gen     사진 글 생성 (Claude, 비용 있음): photo_profiles_v1.py 의 gen 을 그대로 호출 (photo 설정, 리뷰 없음)
          → interim/photo_profiles_train/{photo,photo_r2,photo_r3}.jsonl
  zip     팀원에게 보낼 export_dining_v3_photo_projector_input.zip

실행 (interior-data 폴더에서):
    PYTHONPATH=scripts .venv/bin/python scripts/photo_projector_train.py select [--holdout 목록.txt]
    PYTHONPATH=scripts .venv/bin/python scripts/photo_projector_train.py gen
    PYTHONPATH=scripts .venv/bin/python scripts/photo_projector_train.py zip --holdout 목록.txt
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MODEL_IDS = Path("out/spike/interior_dining_v3/item_ids.txt")
HOLDOUT_MODEL_IDS = Path("out/spike/interior_dining_v3_holdout200_text/item_ids.txt")
EVAL_IDS = Path("interim/photo_profiles_v1/photo_ids.txt")
EVAL_DIR = Path("interim/photo_profiles_v1")
KG_DIR = Path("out/interior_v3_dining/raw")
OUT = Path("interim/photo_profiles_train")
N_TRAIN = 3000
SEED = 20261208
RUNS = ("photo", "photo_r2", "photo_r3")
ZIP = Path("export_dining_v3_photo_projector_input.zip")


def ids(path):
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


def categories():
    aux = {r["aux_id"]: r["name"] for r in csv.DictReader((KG_DIR / "auxs.csv").open(encoding="utf-8"))}
    return {r["head"]: aux[r["tail"]] for r in csv.DictReader((KG_DIR / "kg.csv").open(encoding="utf-8"))
            if r["relation"] == "in_category"}


EVAL_MAIN_CATEGORIES = ("Chairs", "Flatware Sets", "Place Mats", "Tables")


def category_table(train, ev, cat):
    tr, e = Counter(cat[i] for i in train), Counter(cat[i] for i in ev)
    order = sorted(set(tr) | set(e), key=lambda c: (-e[c], -tr[c], c))
    rows = ["| 품목 | 학습 (train) | 학습 비율 | 평가 후보 (eval) | 평가 비율 |", "|---|---:|---:|---:|---:|"]
    for c in order:
        rows.append(f"| {c} | {tr[c]:,} | {tr[c] / len(train):.1%} | {e[c]:,} | {e[c] / len(ev):.1%} |")
    rows.append(f"| **합계** | **{len(train):,}** | 100% | **{len(ev):,}** | 100% |")
    return "\n".join(rows)


def holdout_set(path):
    if path:
        return set(ids(Path(path))), f"{path} ({len(ids(Path(path)))}개)"
    s = set(ids(MODEL_IDS)) - set(ids(HOLDOUT_MODEL_IDS))
    return s, f"holdout200 모델에 없는 상품 전부 ({len(s)}개, 200개 목록을 포함하는 넓은 집합)"


def select(args):
    model = ids(MODEL_IDS)
    ev = set(ids(EVAL_IDS))
    ho, ho_desc = holdout_set(args.holdout)
    cat = categories()
    assert ev <= set(model), "평가 후보 중 다이닝 모델에 없는 상품이 있음"

    removed = Counter()
    pool = defaultdict(list)
    for i in model:
        if i in ev:
            removed["평가 후보"] += 1
        elif i in ho:
            removed["처음 보는 상품(holdout)"] += 1
        elif not Path(f"images/{i}.jpg").exists():
            removed["이미지 없음"] += 1
        else:
            pool[cat[i]].append(i)

    # B안: 평가 품목 4개는 남은 상품 전부, 나머지는 다른 모든 다이닝 상품에서 무작위로 N_TRAIN 까지
    #  (평가 후보가 이 4개 품목의 대부분을 차지해서 평가 비율대로는 3,000개를 못 채운다)
    rng = random.Random(SEED)
    chosen = [i for c in EVAL_MAIN_CATEGORIES for i in pool[c]]
    rest = sorted(i for c, p in pool.items() if c not in EVAL_MAIN_CATEGORIES for i in p)
    chosen += rng.sample(rest, N_TRAIN - len(chosen))
    chosen.sort()
    print(f"다이닝 모델 {len(model):,}개 → 제외: " + ", ".join(f"{k} {v:,}" for k, v in removed.items()))
    print(f"holdout 기준: {ho_desc}")
    n_main = sum(len(pool[c]) for c in EVAL_MAIN_CATEGORIES)
    print(f"평가 품목 4개 전부 {n_main:,}개 + 다른 품목 무작위 {N_TRAIN - n_main:,}개 (풀 {len(rest):,}개)")
    table = category_table(chosen, ev, cat)
    print(table)
    (OUT_TABLE := OUT / "category_table.md").parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLE.write_text(table + "\n", encoding="utf-8")

    # 누수 검사
    assert not set(chosen) & ev, "학습 목록에 평가 후보가 섞임"
    assert not set(chosen) & ho, "학습 목록에 holdout 이 섞임"
    assert len(set(chosen)) == len(chosen)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train_ids.txt").write_text("\n".join(chosen) + "\n", encoding="utf-8")
    (OUT / "train_ids.json").write_text(json.dumps(chosen), encoding="utf-8")   # photo_profiles_v1.gen --ids-file 용
    print(f"→ {OUT / 'train_ids.txt'}: {len(chosen):,}개 (seed {SEED}), 평가 후보·holdout 과 겹침 0")

    # 예상 비용: 평가 후보 photo 생성 실측(cost.json)의 상품당 토큰 × 학습 상품 수 × 3회
    c = json.loads((EVAL_DIR / "cost.json").read_text())["photo"]
    from photo_profiles_v1 import PRICE
    per_in, per_out = c["in"] / c["n"], c["out"] / c["n"]
    n_req = len(chosen) * len(RUNS)
    usd = n_req * (per_in * PRICE["in"] + per_out * PRICE["out"]) / 1e6
    print(f"예상: 요청 {n_req:,}번 ({len(chosen):,}개 × {len(RUNS)}회), 상품당 입력 {per_in:.0f} / 출력 {per_out:.0f} 토큰 "
          f"(평가 후보 photo 실측) → 약 ${usd:.2f}")


def gen(args):
    import photo_profiles_v1 as pp
    from photo_profiles_v1 import gen as v1_gen
    pp.OUT = OUT   # 같은 요청 코드, 출력 폴더만 바꾼다
    (OUT / "settings.json").write_text(json.dumps({
        **{k: v for k, v in json.loads((EVAL_DIR / "settings.json").read_text()).items() if k != "n"},
        "variants": list(RUNS), "runs_note": "photo_r2·photo_r3 = photo 와 같은 조건으로 다시 생성",
        "ids": "train_ids.txt", "n": len(ids(OUT / "train_ids.txt")),
        "same_as": str(EVAL_DIR / "settings.json")}, ensure_ascii=False, indent=1), encoding="utf-8")
    v1_gen(argparse.Namespace(ids_file=str(OUT / "train_ids.json"), limit=None, variants=",".join(RUNS)))


def read_texts(path):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    out = {r["id"]: r["text"] for r in rows}
    assert len(out) == len(rows), f"{path}: id 중복"
    assert all(t.strip() for t in out.values()), f"{path}: 빈 글"
    return out


DATA_CARD = """# 다이닝 v3 사진 글 투영기 입력 데이터

"사진 글 전용 투영기"를 학습하기 위한 상품 사진 글입니다. 상품마다 같은 조건으로 3번 생성했습니다 (run1·run2·run3).

## 구분

| 파일 | 상품 수 | 용도 |
|---|---:|---|
| `train/photo_run{{1,2,3}}.jsonl` | {n_train:,} | **학습용** |
| `eval/photo_run{{1,2,3}}.jsonl` | {n_eval:,} | **평가 후보. 학습된 투영기로 투영만 하고, 학습·검증·조기 종료 어디에도 쓰지 말 것** |
| `excluded_from_training_ids.txt` | {n_excl:,} | 학습에서 제외한 상품 (아래 참고) |
| `train_ids.txt`, `eval_ids.txt` | | 위 두 묶음의 item_id 목록 |

각 jsonl 한 줄 = `{{"item_id": "...", "text": "..."}}`. run1·run2·run3 의 상품 목록과 순서는 같습니다.

**eval 을 학습에 쓰면 안 되는 이유:** 평가 점수는 투영기가 처음 보는 상품의 글을 얼마나 잘 옮기는지를 재는 것이라, eval 글을 학습에 넣으면 그 상품을 외운 결과가 섞여 점수가 부풀려집니다.

### 학습에서 제외한 상품

- 평가 후보 {n_eval:,}개 전부.
- holdout200 모델(`interior_dining_v3_holdout200`, 학습 `{holdout_run}`)에서 빠진 **{n_excl:,}개 전체를 학습에서 제외**했습니다
  (`excluded_from_training_ids.txt`). 이 중 {n_excl_eval:,}개는 평가 후보이기도 합니다.
  **팀원의 200개 목록은 이 안에 있어야 합니다.** 200개 중 이 파일에 없는 상품이 있으면 알려 주세요 (학습 데이터에 섞였을 수 있음).
- 확인: train 은 eval·excluded 와 겹치는 item_id 가 0개입니다.

## 학습 상품 고르는 법

- 대상: 다이닝 학습 모델 `interior_dining_v3` 의 상품 {n_model:,}개에서 위 제외 상품을 뺀 것 (이미지 없는 상품은 없었음).
- 평가 후보가 Chairs·Flatware Sets·Place Mats·Tables 4개 품목의 대부분을 차지해서, 평가 비율대로는 {n_train:,}개를 채울 수 없습니다.
  그래서 **이 4개 품목은 남은 상품 전부({n_main:,}개)**를 넣고, **나머지 {n_rest:,}개는 다른 모든 다이닝 상품에서 무작위**로 골랐습니다 (seed {seed}).
- 그 결과 학습 품목 분포는 평가 후보와 다릅니다:

{table}

품목은 지식그래프(`interior_v3_dining`)의 `in_category` 입니다.

## 생성 설정 (train·eval 같음)

- 모델: `{model}`, thinking `{thinking}`, effort `{effort}`, max_tokens {max_tokens}, 빈 답이면 {retries}번 더
- 사용자 메시지: 상품 사진(긴 변 512px JPEG) + 원재료 글 (지식그래프에서 그 상품의 관계마다 한 문장: 브랜드·색·마감·스타일·품목·재질·가격대)
- 리뷰: 없음 (원재료 글의 리뷰 자리를 비움)
- 시스템 프롬프트 (그대로):

```text
{system}
```

- run2·run3 은 run1 과 같은 조건으로 다시 생성한 것 (생성 흔들림 평균용).
- train 생성 토큰: 입력 {tok_in:,} / 출력 {tok_out:,}.
"""


def zip_(args):
    import zipfile
    import photo_profiles_v1 as pp

    train = ids(OUT / "train_ids.txt")
    ev = ids(EVAL_IDS)
    model = ids(MODEL_IDS)
    excl = sorted(set(model) - set(ids(HOLDOUT_MODEL_IDS)))
    cat = categories()

    # 누수 검사
    assert not set(train) & set(ev), "train ∩ eval"
    assert not set(train) & set(excl), "train ∩ excluded"
    assert len(excl) == 284, len(excl)

    files = {}
    for split, want, src in (("train", train, OUT), ("eval", ev, EVAL_DIR)):
        for k, v in enumerate(RUNS, 1):
            texts = read_texts(src / f"{v}.jsonl")
            if set(texts) != set(want):
                raise SystemExit(f"{split}/{v}: 상품 목록이 다름 (없음 {len(set(want) - set(texts))}, 남음 {len(set(texts) - set(want))})")
            files[f"{split}/photo_run{k}.jsonl"] = "".join(
                json.dumps({"item_id": i, "text": texts[i]}, ensure_ascii=False) + "\n" for i in want)

    settings = json.loads((EVAL_DIR / "settings.json").read_text())
    train_settings = json.loads((OUT / "settings.json").read_text())
    for k in ("model", "thinking", "effort", "max_tokens", "content_retries", "system", "kg"):
        assert settings[k] == train_settings[k], f"생성 설정 다름: {k}"
    cost = json.loads((OUT / "cost.json").read_text())
    holdout_manifest = json.loads((HOLDOUT_MODEL_IDS.parent / "manifest.json").read_text())
    n_main = sum(cat[i] in EVAL_MAIN_CATEGORIES for i in train)
    card = DATA_CARD.format(
        n_train=len(train), n_eval=len(ev), n_excl=len(excl), n_excl_eval=len(set(excl) & set(ev)),
        n_model=len(model), n_main=n_main, n_rest=len(train) - n_main, seed=SEED,
        holdout_run=holdout_manifest.get("modelVersion", "?"), table=category_table(train, ev, cat),
        model=settings["model"], thinking=settings["thinking"], effort=settings["effort"],
        max_tokens=settings["max_tokens"], retries=settings["content_retries"], system=settings["system"],
        tok_in=sum(cost[v]["in"] for v in RUNS), tok_out=sum(cost[v]["out"] for v in RUNS))
    files["DATA_CARD.md"] = card
    files["train_ids.txt"] = "\n".join(train) + "\n"
    files["eval_ids.txt"] = "\n".join(ev) + "\n"
    files["excluded_from_training_ids.txt"] = "\n".join(excl) + "\n"

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    (OUT / "DATA_CARD.md").write_text(card, encoding="utf-8")
    print(f"→ {ZIP} ({ZIP.stat().st_size / 1e6:.1f} MB)")
    for name, text in files.items():
        print(f"  {name}: {text.count(chr(10)):,}줄")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "gen", "zip"])
    ap.add_argument("--holdout", help="처음 보는 상품 200개 목록 (한 줄에 item_id 하나)")
    a = ap.parse_args()
    {"select": select, "gen": gen, "zip": zip_}[a.cmd](a)


if __name__ == "__main__":
    main()
