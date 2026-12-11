"""
방(침실·홈오피스) "사진 글 전용 투영기" 학습 데이터 (팀원 전달용). 다이닝 photo_projector_train.py 의 방 버전.
핵심: 평가 상품이 학습에 섞이지 않게 한다.

대상 모델: interior_room_v4b_mu3 (out/spike/interior_room_v4b_mu3/item_ids.txt, 19,181개)
지식그래프: out/interior_v4b_room_mu3/raw  (상품이 머리인 관계만 원재료 글에 쓰임. 상품→상품 관계 없음)
시스템 프롬프트: 팀원 방 글 프로필(export_interior_room_v4b_mu3_text.zip 의 profile_prompt.md) 그대로

하위 명령
  check   원재료 글 규칙이 팀원 예시 5개와 같은지 확인 (API 없음, 리뷰 부분은 빼고 비교)
  select  평가·학습 상품 고르기 (API 없음)
          eval = 방 평가 과제 후보 전부(침실·책상 과제, 짝 맞춤 과제) 중 mu3 모델에 있는 상품
               + 평가 과제에 없는 품목마다 무작위 EXTRA_PER_CAT 개 (커튼·러그 같은 추구미 소품도 재 보려고)
          train = 나머지(이미지 있는 상품)에서 품목 비율을 모델 전체와 같게, 품목마다 seed 고정 무작위 N_TRAIN 개
  gen     사진 글 생성 (Claude Haiku, 비용 있음, train·eval 각 3번) → interim/room_photo_profiles/{train,eval}/
  zip     팀원에게 보낼 export_room_v4b_mu3_photo_projector_input.zip

실행 (interior-data 폴더에서, Mac):
    PYTHONPATH=scripts .venv/bin/python scripts/room_projector_train.py check
    PYTHONPATH=scripts .venv/bin/python scripts/room_projector_train.py select
    PYTHONPATH=scripts .venv/bin/python scripts/room_projector_train.py gen
    PYTHONPATH=scripts .venv/bin/python scripts/room_projector_train.py zip
"""
import argparse
import csv
import json
import os
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

MODEL_DIR = Path("out/spike/interior_room_v4b_mu3")
MODEL_IDS = MODEL_DIR / "item_ids.txt"
TEXT_ZIP = Path("export_interior_room_v4b_mu3_text.zip")
TEXT_DIR = Path("out/spike/interior_room_v4b_mu3_text")      # profile_prompt.md 를 여기 풀어 둔다
KG_DIR = Path("out/interior_v4b_room_mu3/raw")
EVAL_POOLS = (Path("interim/bedroom_eval_pool.json"), Path("interim/desk_eval_pool.json"))
PAIR_POOL = Path("interim/v4eval/room_pair_pool.json")
OUT = Path("interim/room_photo_profiles")
N_TRAIN = 3000
EXTRA_PER_CAT = 20
SEED = 20261210
RUNS = ("photo", "photo_r2", "photo_r3")
ZIP = Path("export_room_v4b_mu3_photo_projector_input.zip")


def ids(path):
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


def has_image(i):
    return Path(f"images/{i}.jpg").exists()


def categories():
    aux = {r["aux_id"]: r["name"] for r in csv.DictReader((KG_DIR / "auxs.csv").open(encoding="utf-8"))}
    return {r["head"]: aux[r["tail"]] for r in csv.DictReader((KG_DIR / "kg.csv").open(encoding="utf-8"))
            if r["relation"] == "in_category"}


def pp_room():
    """photo_profiles_v1 의 원재료 글·시스템 프롬프트·생성 코드를 방 지식그래프와 방 프롬프트로 돌려 쓴다."""
    if not (TEXT_DIR / "profile_prompt.md").exists():
        TEXT_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(TEXT_ZIP) as z:
            for name in ("profile_prompt.md", "manifest.json", "item_ids.txt"):
                z.extract(name, TEXT_DIR)
    import photo_profiles_v1 as pp
    pp.KG_DIR, pp.TEXT_DIR = KG_DIR, TEXT_DIR
    return pp


def task_ids():
    """방 평가 과제(침실·책상 추천, 짝 맞춤)에 나오는 상품 전부."""
    out = set()
    for p in EVAL_POOLS:
        for t in json.loads(p.read_text(encoding="utf-8")):
            out |= {c["item_id"] for c in t["candidates"]}
    for t in json.loads(PAIR_POOL.read_text(encoding="utf-8")):
        out.add(t["anchor"])
        out |= {c if isinstance(c, str) else c["item_id"] for c in t["candidates"]}
    return out


def category_table(train, ev, cat):
    tr, e = Counter(cat[i] for i in train), Counter(cat[i] for i in ev)
    order = sorted(set(tr) | set(e), key=lambda c: (-tr[c], -e[c], c))
    rows = ["| 품목 | 학습 (train) | 학습 비율 | 평가 (eval) | 평가 비율 |", "|---|---:|---:|---:|---:|"]
    for c in order:
        rows.append(f"| {c} | {tr[c]:,} | {tr[c] / len(train):.1%} | {e[c]:,} | {e[c] / len(ev):.1%} |")
    rows.append(f"| **합계** | **{len(train):,}** | 100% | **{len(ev):,}** | 100% |")
    return "\n".join(rows)


def check(args):
    pp_room().check(args)


def select(args):
    model = ids(MODEL_IDS)
    ms = set(model)
    cat = categories()
    rng = random.Random(SEED)

    # 평가: 과제 상품 (모델에 있고 이미지 있는 것) + 과제에 없는 품목마다 EXTRA_PER_CAT 개
    tasks = task_ids()
    ev_task = sorted(i for i in tasks & ms if has_image(i))
    task_cats = {cat[i] for i in ev_task}
    by_cat = defaultdict(list)
    for i in sorted(ms - tasks):
        if has_image(i):
            by_cat[cat[i]].append(i)
    ev_extra = sorted(i for c in sorted(by_cat) if c not in task_cats
                      for i in rng.sample(by_cat[c], min(EXTRA_PER_CAT, len(by_cat[c]))))
    ev = sorted(set(ev_task) | set(ev_extra))
    print(f"평가 과제 상품 {len(tasks):,}개 중 mu3 모델·이미지 있음 {len(ev_task):,}개 (품목 {len(task_cats)}개)")
    print(f"과제에 없는 품목 {len(by_cat) - len(task_cats & set(by_cat))}개 × {EXTRA_PER_CAT} → 추가 평가 {len(ev_extra):,}개")

    # 학습: 평가 뺀 나머지, 품목 비율 = 모델 전체 비율
    evs = set(ev)
    pool = defaultdict(list)
    removed = Counter()
    for i in model:
        if i in evs:
            removed["평가"] += 1
        elif not has_image(i):
            removed["이미지 없음"] += 1
        else:
            pool[cat[i]].append(i)
    total = sum(len(p) for p in pool.values())
    quota = {c: round(N_TRAIN * len(p) / total) for c, p in pool.items()}
    diff = N_TRAIN - sum(quota.values())
    for c in sorted(pool, key=lambda c: -len(pool[c]))[:abs(diff)]:
        quota[c] += 1 if diff > 0 else -1
    train = sorted(i for c in sorted(pool) for i in rng.sample(sorted(pool[c]), quota[c]))
    print(f"mu3 모델 {len(model):,}개 → 제외: " + ", ".join(f"{k} {v:,}" for k, v in removed.items()))
    table = category_table(train, ev, cat)
    print(table)

    # 누수 검사
    assert not set(train) & evs, "학습 목록에 평가 상품이 섞임"
    assert len(set(train)) == len(train) == N_TRAIN
    assert set(train) <= ms and evs <= ms

    for split, lst in (("train", train), ("eval", ev)):
        d = OUT / split
        d.mkdir(parents=True, exist_ok=True)
        (d / "ids.txt").write_text("\n".join(lst) + "\n", encoding="utf-8")
        (d / "ids.json").write_text(json.dumps(lst), encoding="utf-8")   # photo_profiles_v1.gen --ids-file 용
    (OUT / "eval_task_ids.txt").write_text("\n".join(ev_task) + "\n", encoding="utf-8")
    (OUT / "category_table.md").write_text(table + "\n", encoding="utf-8")
    print(f"→ {OUT}/train/ids.txt {len(train):,}개, {OUT}/eval/ids.txt {len(ev):,}개 (seed {SEED}), 겹침 0")

    # 예상 비용: 다이닝 학습 사진 글 생성 실측(상품당 토큰)
    c = json.loads(Path("interim/photo_profiles_train/cost.json").read_text())
    n_in, n_out, n = (sum(c[v][k] for v in RUNS) for k in ("in", "out", "n"))
    from photo_profiles_v1 import PRICE
    n_req = (len(train) + len(ev)) * len(RUNS)
    usd = n_req * (n_in / n * PRICE["in"] + n_out / n * PRICE["out"]) / 1e6
    print(f"예상: 요청 {n_req:,}번 (({len(train):,}+{len(ev):,})개 × {len(RUNS)}회) → 약 ${usd:.2f} (다이닝 실측 기준)")


def gen(args):
    pp = pp_room()
    settings = {"model": pp.MODEL, "thinking": "disabled", "effort": "low", "max_tokens": 1024, "content_retries": 2,
                "system": pp.system_prompt(), "reviews": "없음",
                "photo": "사용자 메시지 앞에 상품 사진 (긴 변 512px JPEG)", "kg": str(KG_DIR),
                "variants": list(RUNS), "runs_note": "photo_r2·photo_r3 = photo 와 같은 조건으로 다시 생성"}
    for split in args.splits.split(","):
        pp.OUT = OUT / split   # 같은 요청 코드, 출력 폴더만 바꾼다
        lst = ids(pp.OUT / "ids.txt")
        (pp.OUT / "settings.json").write_text(json.dumps({**settings, "n": len(lst)}, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
        print(f"== {split} ({len(lst):,}개)", flush=True)
        pp.gen(argparse.Namespace(ids_file=str(pp.OUT / "ids.json"), limit=None, variants=",".join(RUNS)))


def read_texts(path):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    out = {r["id"]: r["text"] for r in rows}
    assert len(out) == len(rows), f"{path}: id 중복"
    assert all(t.strip() for t in out.values()), f"{path}: 빈 글"
    return out


DATA_CARD = """# 방(침실·홈오피스) v4b_mu3 사진 글 투영기 입력 데이터

다이닝 때(`export_dining_v3_photo_projector_input.zip` → `interior_dining_v3_photo_projector`)와 **같은 방식의 방 버전**입니다.
대상 모델은 **`interior_room_v4b_mu3`** (학습 `{model_version}`, 상품 {n_model:,}개) 입니다.
상품마다 사진 + 지식그래프 원재료 글로 같은 조건에서 3번 생성했습니다 (run1·run2·run3).

## 부탁드리는 것

1. `train` 사진 글 → SimCSE(`princeton-nlp/sup-simcse-roberta-large`, cls, 정규화 안 함, 최대 512토큰; mu3 글 임베딩과 같은 설정) 벡터 x
2. `v = W·x + b` (64차원) ridge 회귀. 목표 = 그 상품의 **mu3 학습 상품 벡터** (`export/item_emb.f32`).
   run1·2·3 글 하나하나를 한 쌍으로 (학습 쌍 {n_pairs:,}개). alpha 는 train 상품을 묶음으로 나눈 교차 검증으로 (한 상품의 글은 한 묶음).
3. `eval` 글은 **투영만** 해서 run 별 벡터로 주세요.
4. 돌려받을 것: 다이닝 투영기 zip 과 같은 구성
   - `photo_proj.npz` (w [64,1024], b [64]), `manifest.json` (alpha, 교차 검증 점수·normRatio, encoder revision/sha256 포함)
   - `eval_ids.txt`, `eval_photo_run{{1,2,3}}.f32`, `eval_photo_avg3.f32` (+ `eval_photo_avg3_ids.txt`)

## 구분

| 파일 | 상품 수 | 용도 |
|---|---:|---|
| `train/photo_run{{1,2,3}}.jsonl` | {n_train:,} | **학습용** |
| `eval/photo_run{{1,2,3}}.jsonl` | {n_eval:,} | **평가. 투영만 하고, 학습·검증·조기 종료 어디에도 쓰지 말 것** |
| `train_ids.txt`, `eval_ids.txt` | | 위 두 묶음의 item_id 목록 |
| `eval_task_ids.txt` | {n_task:,} | eval 중 우리 방 평가 과제(침실·책상 추천, 짝 맞춤)에 나오는 상품 |

각 jsonl 한 줄 = `{{"item_id": "...", "text": "..."}}`. run1·run2·run3 의 상품 목록과 순서는 같습니다.
eval·train 모두 mu3 모델에 있는 상품이고, train 과 eval 은 겹치는 item_id 가 0개입니다.

## 상품 고르는 법

- **eval**: 방 평가 과제 후보 전부 중 mu3 모델에 있는 {n_task:,}개 + 과제에 없는 품목마다 무작위 {extra}개 ({n_extra:,}개; 커튼·러그·소품처럼
  사용자가 올리는 추구미 사진에 자주 나오는 품목도 재기 위해).
- **train**: 나머지(이미지 있는 상품)에서 **품목 비율을 모델 전체와 같게** 품목마다 무작위 (seed {seed}).

{table}

품목은 지식그래프(`interior_v4b_room_mu3`)의 `in_category` 입니다.

## 생성 설정 (train·eval 같음)

- 모델: `{model}`, thinking `{thinking}`, effort `{effort}`, max_tokens {max_tokens}, 빈 답이면 {retries}번 더
- 사용자 메시지: 상품 사진(긴 변 512px JPEG) + 원재료 글 (`profile_prompt.md` 규칙 1·4 그대로: 상품이 머리인 관계마다 한 문장,
  관계 이름순. 상품→상품 관계는 이 KG 에 없음). 팀원 예시 5개와 원재료 글(리뷰 앞부분)이 같은지 확인했습니다.
- 리뷰: 없음 (서비스에서 들어오는 상품은 리뷰가 없어서)
- 시스템 프롬프트 (mu3 글 프로필과 같음):

```text
{system}
```

- 생성 토큰: train 입력 {tok_in_train:,} / 출력 {tok_out_train:,}, eval 입력 {tok_in_eval:,} / 출력 {tok_out_eval:,}.
"""


def zip_(args):
    model = set(ids(MODEL_IDS))
    train = ids(OUT / "train" / "ids.txt")
    ev = ids(OUT / "eval" / "ids.txt")
    task = ids(OUT / "eval_task_ids.txt")
    cat = categories()

    assert not set(train) & set(ev), "train ∩ eval"
    assert set(train) <= model and set(ev) <= model
    assert set(task) <= set(ev)

    files = {}
    for split, want in (("train", train), ("eval", ev)):
        for k, v in enumerate(RUNS, 1):
            texts = read_texts(OUT / split / f"{v}.jsonl")
            if set(texts) != set(want):
                raise SystemExit(f"{split}/{v}: 상품 목록이 다름 (없음 {len(set(want) - set(texts))}, "
                                 f"남음 {len(set(texts) - set(want))}) → gen 을 한 번 더 돌리면 빠진 것만 채운다")
            files[f"{split}/photo_run{k}.jsonl"] = "".join(
                json.dumps({"item_id": i, "text": texts[i]}, ensure_ascii=False) + "\n" for i in want)

    st = {s: json.loads((OUT / s / "settings.json").read_text()) for s in ("train", "eval")}
    for k in ("model", "thinking", "effort", "max_tokens", "content_retries", "system", "kg"):
        assert st["train"][k] == st["eval"][k], f"생성 설정 다름: {k}"
    cost = {s: json.loads((OUT / s / "cost.json").read_text()) for s in ("train", "eval")}
    s = st["train"]
    card = DATA_CARD.format(
        model_version=json.loads((MODEL_DIR / "manifest.json").read_text()).get("modelVersion", "?"),
        n_model=len(model), n_pairs=len(train) * len(RUNS), n_train=len(train), n_eval=len(ev), n_task=len(task),
        n_extra=len(ev) - len(task), extra=EXTRA_PER_CAT, seed=SEED, table=category_table(train, ev, cat),
        model=s["model"], thinking=s["thinking"], effort=s["effort"], max_tokens=s["max_tokens"],
        retries=s["content_retries"], system=s["system"],
        tok_in_train=sum(cost["train"][v]["in"] for v in RUNS), tok_out_train=sum(cost["train"][v]["out"] for v in RUNS),
        tok_in_eval=sum(cost["eval"][v]["in"] for v in RUNS), tok_out_eval=sum(cost["eval"][v]["out"] for v in RUNS))
    files["DATA_CARD.md"] = card
    files["train_ids.txt"] = "\n".join(train) + "\n"
    files["eval_ids.txt"] = "\n".join(ev) + "\n"
    files["eval_task_ids.txt"] = "\n".join(task) + "\n"

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    (OUT / "DATA_CARD.md").write_text(card, encoding="utf-8")
    print(f"→ {ZIP} ({ZIP.stat().st_size / 1e6:.1f} MB)")
    for name, text in files.items():
        print(f"  {name}: {text.count(chr(10)):,}줄")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "select", "gen", "zip"])
    ap.add_argument("--splits", default="eval,train", help="gen 대상 (eval 먼저: 작아서 설정 확인용)")
    a = ap.parse_args()
    {"check": check, "select": select, "gen": gen, "zip": zip_}[a.cmd](a)


if __name__ == "__main__":
    main()
