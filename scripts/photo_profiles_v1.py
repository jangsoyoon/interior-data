"""
다이닝 상품 프로필 글을 팀원의 SPiKE 프로필 형식(out/spike/interior_dining_v3_text/profile_prompt.md, v1_claude-haiku-5-5)에 맞춰
리뷰 없이 다시 만들고, project_text.py 로 투영 벡터를 만든다.

대상: photo_profiles.py 와 같은 1,631개 (다이닝 상품 → 상품 20과제 200개 + 정규화 범위)
원재료 글: 팀원 규칙 그대로. 상품이 머리인 KG 트리플을 관계 번호(이름순) 순서로 관계마다 한 문장
  (relations.csv 의 sentence, 이름은 작은따옴표, 꼬리는 이름순 'A', 'B', and 'C', 마침표), 공백으로 잇기.
  다이닝 v3 에는 상품 → 상품 관계가 없어 reverse_sentence 문장은 없다. 리뷰 자리(Some users say: ...)는 비운다.
두 버전 (시스템 프롬프트·원재료 글은 같고, 사진 버전은 사용자 메시지 앞에 상품 사진만 더한다)
  photo  상품 사진 + 원재료 글
  tags   원재료 글만
  photo_plus  photo + 시스템 프롬프트 끝에 PHOTO_LINE 한 줄 (photo 와 tags 가 비슷하게 나올 때만 쓰는 추가 버전)
요청 설정: claude-haiku-5-5, thinking disabled, effort low, max_tokens 1024, 빈 답이면 2번 더

하위 명령
  check    팀원 예시 5개의 원재료 글(리뷰 앞부분)을 그대로 만들어 내는지 확인
  gen      글 생성 → interim/photo_profiles_v1/{photo,tags}.jsonl ({"id", "text"}), raw.jsonl, cost.json
  project  project_text.py 로 벡터화 → interim/photo_profiles_v1/{photo,tags}.f32 + _ids.txt

실행 (interior-data 폴더에서):
    PYTHONPATH=scripts .venv/bin/python scripts/photo_profiles_v1.py check
    PYTHONPATH=scripts .venv/bin/python scripts/photo_profiles_v1.py gen [--limit N]
    PYTHONPATH=scripts .venv/bin/python scripts/photo_profiles_v1.py project
    # 추가 버전: ... gen --variants photo_plus  /  ... project --variants photo_plus
"""
import argparse
import csv
import json
import os
import re
import subprocess
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from photo_profiles import img_block

KG_DIR = Path("out/interior_v3_dining/raw")
TEXT_DIR = Path("out/spike/interior_dining_v3_text")
TARGETS = Path("interim/photo_profiles/targets.json")
OUT = Path("interim/photo_profiles_v1")
MODEL = "claude-haiku-5-5"
PRICE = {"in": 0.10, "out": 0.50}   # $/MTok
PROFILE_VERSION = "v1_claude-haiku-5-5_noreview_{variant}"
VARIANTS = ("photo", "tags", "photo_plus", "tags_r2", "tags_r3", "photo_r2", "photo_r3")   # _r2·_r3 = 같은 버전을 같은 조건으로 다시 생성 (흔들림 평균용)
PHOTO_LINE = "If a product photo is provided, also describe its visible shape, material, color and finish."


def system_prompt():
    md = (TEXT_DIR / "profile_prompt.md").read_text(encoding="utf-8")
    return re.search(r"## 프롬프트 \(시스템 프롬프트, 그대로\)\n\n```text\n(.*?)\n```", md, re.S).group(1)


def join_names(names):
    q = [f"'{n}'" for n in sorted(names)]
    return q[0] if len(q) == 1 else ", ".join(q[:-1]) + ", and " + q[-1]


def raw_texts(ids):
    rels = list(csv.DictReader((KG_DIR / "relations.csv").open(encoding="utf-8")))
    sentence = {r["relation"]: r["sentence"] for r in rels if r["head_type"] == "item"}
    if any(r["head_type"] == "item" and r["tail_type"] == "item" for r in rels):
        raise SystemExit("상품 → 상품 관계가 있음: reverse_sentence 처리를 넣어야 한다")
    order = sorted(sentence)   # 관계 번호 = 관계 이름순 (팀원 예시와 같은 순서)
    names = {r["item_id"]: r["name"] for r in csv.DictReader((KG_DIR / "items.csv").open(encoding="utf-8"))}
    aux = {r["aux_id"]: r["name"] for r in csv.DictReader((KG_DIR / "auxs.csv").open(encoding="utf-8"))}
    want = set(ids)
    tails = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader((KG_DIR / "kg.csv").open(encoding="utf-8")):
        if r["head_type"] == "item" and r["head"] in want:
            tails[r["head"]][r["relation"]].append(aux[r["tail"]] if r["tail_type"] == "aux" else names[r["tail"]])
    out = {}
    for i in ids:
        sents = [sentence[rel].format(head=f"'{names[i]}'", tails=join_names(tails[i][rel])) + "."
                 for rel in order if tails[i].get(rel)]
        out[i] = " ".join(sents)
    return out


def check(args):
    md = (TEXT_DIR / "profile_prompt.md").read_text(encoding="utf-8")
    ex = re.findall(r"item_id (\w+)\)\n\n입력 \(원재료 글\):\n\n```text\n(.*?)\n```", md, re.S)
    mine = raw_texts([i for i, _ in ex])
    ok = 0
    for i, t in ex:
        want = t.split(" Some users say: ")[0]
        same = mine[i] == want
        ok += same
        print(f"{i}: {'같음' if same else '다름'}")
        if not same:
            print("  팀원:", want, "\n  여기:", mine[i])
    print(f"{ok}/{len(ex)} 같음")


def gen(args):
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv(".env")  # 키는 출력하지 않는다
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)
    OUT.mkdir(parents=True, exist_ok=True)
    extra = bool(args.ids_file)   # 추가 상품: 같은 jsonl 에 이어 쓰고, raw/settings 는 따로 둔다
    ids = json.loads(Path(args.ids_file).read_text()) if extra else json.loads(TARGETS.read_text())["ids"][: args.limit]
    raw = raw_texts(ids)
    with (OUT / (f"raw_{Path(args.ids_file).stem}.jsonl" if extra else "raw.jsonl")).open("w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "text": raw[i]}, ensure_ascii=False) + "\n")
    system = system_prompt()
    if not extra:
      (OUT / "settings.json").write_text(json.dumps({
        "model": MODEL, "thinking": "disabled", "effort": "low", "max_tokens": 1024, "content_retries": 2,
        "system": system, "photo_plus_line": PHOTO_LINE, "reviews": "없음", "photo": "photo 버전만 사용자 메시지 앞에 상품 사진 (긴 변 512px JPEG)",
        "kg": str(KG_DIR), "n": len(ids)}, ensure_ascii=False, indent=1))
    cost_path = OUT / "cost.json"
    cost = json.loads(cost_path.read_text()) if cost_path.exists() else {}
    lock = threading.Lock()
    for variant in args.variants.split(","):
        sys_v = system + "\n" + PHOTO_LINE if variant == "photo_plus" else system
        out_path = OUT / f"{variant}.jsonl"
        done = {json.loads(l)["id"] for l in out_path.open()} if out_path.exists() else set()
        todo = [i for i in ids if i not in done]
        c = cost.setdefault(variant, {"in": 0, "out": 0, "n": 0, "fail": 0})
        print(f"[{variant}] 대상 {len(ids)}, 이미 {len(done)}, 남은 {len(todo)}", flush=True)

        def one(iid):
            content = [{"type": "text", "text": raw[iid]}]
            if variant in ("photo", "photo_plus", "photo_r2", "photo_r3"):
                content.insert(0, img_block(f"images/{iid}.jpg"))
            text, msg = "", None
            for _ in range(3):   # 처음 + 빈 답이면 2번 더
                try:
                    msg = client.messages.create(model=MODEL, max_tokens=1024, system=sys_v,
                                                 thinking={"type": "disabled"}, output_config={"effort": "low"},
                                                 messages=[{"role": "user", "content": content}])
                except Exception as e:  # noqa: BLE001
                    print(f"  오류 {iid}: {str(e)[:150]}", flush=True)
                    continue
                with lock:
                    c["in"] += msg.usage.input_tokens
                    c["out"] += msg.usage.output_tokens
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
                if text:
                    break
            with lock:
                if not text:
                    c["fail"] += 1
                    return
                c["n"] += 1
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": iid, "text": text}, ensure_ascii=False) + "\n")
                if c["n"] % 200 == 0:
                    cost_path.write_text(json.dumps(cost, indent=1))
                    print(f"  ... {c['n']}", flush=True)

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
        cost_path.write_text(json.dumps(cost, indent=1))
        usd = c["in"] / 1e6 * PRICE["in"] + c["out"] / 1e6 * PRICE["out"]
        print(f"[{variant}] 완료 {c['n']} (빈 답 실패 {c['fail']}), 토큰 입력 {c['in']:,} 출력 {c['out']:,} → ${usd:.3f}",
              flush=True)


def project(args):
    tdir = Path(args.text_dir) if args.text_dir else TEXT_DIR
    odir = Path(args.proj_out) if args.proj_out else OUT
    odir.mkdir(parents=True, exist_ok=True)
    for variant in args.variants.split(","):
        src = (OUT / f"{variant}.jsonl").resolve()
        dst = (odir / variant).resolve()
        subprocess.run([str(Path.cwd() / ".venv/bin/python"), "-I", "project_text.py", "text_proj_item.npz",
                        str(src), str(dst)], cwd=tdir, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "gen", "project"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--variants", default="photo,tags", help=f"쉼표로: {', '.join(VARIANTS)}")
    ap.add_argument("--ids-file", help="gen: 이 JSON 목록의 상품만 만들어 기존 jsonl 에 이어 쓴다")
    ap.add_argument("--text-dir", help="project: 투영 가중치 폴더 (기본 학습 때 본 투영)")
    ap.add_argument("--proj-out", help="project: 벡터 출력 폴더 (기본 interim/photo_profiles_v1)")
    a = ap.parse_args()
    assert all(v in VARIANTS for v in a.variants.split(",")), a.variants
    {"check": check, "gen": gen, "project": project}[a.cmd](a)


if __name__ == "__main__":
    main()
