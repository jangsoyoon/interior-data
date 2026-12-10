"""
ABO 다이닝 상품 사진으로 "사진 글 → 투영"을 재 본다 (다이닝 투영기 out/spike/interior_dining_v3_photo_projector).

두 묶음
  overlap  우리 다이닝 모델에도 있는 상품 (interim/abo/images_overlap.jsonl).
           ABO 사진(다른 출처의 사진)으로 만든 벡터가 그 상품의 학습 벡터와 얼마나 가까운가.
           비교 기준: 아마존 사진으로 같은 투영을 했을 때 (report_dining_photo_projector: 코사인 0.846, 자기 순위 중앙 37등)
  new      우리 데이터에 없는 상품 (interim/abo/images.jsonl). 가장 가까운 학습 상품이 같은 품목인지 (데모 카탈로그에 넣어도 되는지)

원재료 글은 ABO 메타데이터로 지식그래프 문장 형식을 흉내 낸다 (브랜드·색·스타일·품목). 리뷰 없음.
사진 글 프롬프트·설정은 투영기 학습 글과 같다 (kr_style_test 와 같음).

하위 명령 (interior-data 폴더, 맥)
  PYTHONPATH=scripts .venv/bin/python scripts/abo_eval.py profile     # Claude Haiku, 약 700건 (몇백 원)
  .venv/bin/python scripts/abo_eval.py project
  .venv/bin/python scripts/abo_eval.py eval                          # → interim/abo/report_eval.txt
"""
import argparse
import csv
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("interim/abo")
KG_DIR = Path("out/interior_v3_dining/raw")
PROJ_DIR = Path("out/spike/interior_dining_v3_photo_projector")
LEARNED_DIR = Path("out/spike/interior_dining_v3")
MODEL = "claude-haiku-5-5"
PRICE = {"in": 0.10, "out": 0.50}
DINING = {"Tables", "Chairs", "Table Benches", "Buffets & Sideboards", "Dinnerware", "Flatware Sets", "Place Mats",
          "Tablecloths"}
SETS = {"overlap": "images_overlap.jsonl", "new": "images.jsonl"}


def items(name):
    path = OUT / SETS[name]
    if not path.exists():
        return []
    return [c for c in map(json.loads, path.open(encoding="utf-8")) if c["category"] in DINING]


def raw_text(c):
    rels = {r["relation"]: r["sentence"] for r in csv.DictReader((KG_DIR / "relations.csv").open(encoding="utf-8"))
            if r["head_type"] == "item"}
    tails = {"by_brand": [c["brand"]], "has_color": [c["color"]], "has_style": [c["style"]],
             "in_category": [c["category"]]}
    head = f"'{c['name']}'"
    return " ".join(rels[rel].format(head=head, tails=f"'{tails[rel][0]}'") + "."
                    for rel in sorted(rels) if rel in tails and tails[rel][0])


def profile(args):
    from anthropic import Anthropic
    from dotenv import load_dotenv
    from photo_profiles import img_block
    from photo_profiles_v1 import system_prompt
    load_dotenv(".env")  # 키는 출력하지 않는다
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)
    system = system_prompt()
    cost = {"in": 0, "out": 0, "n": 0, "fail": 0}
    lock = threading.Lock()
    for name in SETS:
        out_path = OUT / f"profiles_{name}.jsonl"
        done = {json.loads(l)["id"] for l in out_path.open()} if out_path.exists() else set()
        todo = [c for c in items(name) if c["item_id"] not in done and (OUT / "images" / f"{c['item_id']}.jpg").exists()]
        print(f"[{name}] 남은 {len(todo)}", flush=True)

        def one(c):
            content = [img_block(OUT / "images" / f"{c['item_id']}.jpg"), {"type": "text", "text": raw_text(c)}]
            for _ in range(3):
                try:
                    msg = client.messages.create(model=MODEL, max_tokens=1024, system=system,
                                                 thinking={"type": "disabled"}, output_config={"effort": "low"},
                                                 messages=[{"role": "user", "content": content}])
                except Exception as e:  # noqa: BLE001
                    print(f"  오류 {c['item_id']}: {str(e)[:150]}", flush=True)
                    continue
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
                with lock:
                    cost["in"] += msg.usage.input_tokens
                    cost["out"] += msg.usage.output_tokens
                if text:
                    with lock:
                        cost["n"] += 1
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"id": c["item_id"], "text": text}, ensure_ascii=False) + "\n")
                    return
            with lock:
                cost["fail"] += 1

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    usd = cost["in"] / 1e6 * PRICE["in"] + cost["out"] / 1e6 * PRICE["out"]
    print(f"완료 {cost['n']} (실패 {cost['fail']}), 입력 {cost['in']:,} 출력 {cost['out']:,} → ${usd:.3f}")


def project(args):
    import torch
    from transformers import AutoModel, AutoTokenizer
    man = json.loads((PROJ_DIR / "manifest.json").read_text())["projection"]["encoder"]
    tok = AutoTokenizer.from_pretrained(man["model"], revision=man["revision"])
    enc = AutoModel.from_pretrained(man["model"], revision=man["revision"]).eval()
    z = np.load(PROJ_DIR / "photo_proj.npz")
    for name in SETS:
        path = OUT / f"profiles_{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        xs = []
        with torch.inference_mode():
            for k in range(0, len(rows), 16):
                b = tok([r["text"] for r in rows[k:k + 16]], padding=True, truncation=True,
                        max_length=man["max_length"], return_tensors="pt")
                xs.append(enc(**b).last_hidden_state[:, 0].float().numpy())
        v = np.concatenate(xs) @ z["w"].T + z["b"]
        v.astype("<f4").tofile(OUT / f"vec_{name}.f32")
        (OUT / f"vec_{name}_ids.txt").write_text("\n".join(r["id"] for r in rows) + "\n")
        print(name, v.shape)


def unit(m):
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def load_vec(name):
    ids = (OUT / f"vec_{name}_ids.txt").read_text().split()
    return ids, unit(np.fromfile(OUT / f"vec_{name}.f32", dtype="<f4").reshape(len(ids), -1))


def eval_(args):
    ids = (LEARNED_DIR / "item_ids.txt").read_text().split()
    index = {i: k for k, i in enumerate(ids)}
    L = unit(np.fromfile(LEARNED_DIR / "item_emb.f32", dtype="<f4").reshape(len(ids), -1))
    aux = {r["aux_id"]: r["name"] for r in csv.DictReader((KG_DIR / "auxs.csv").open(encoding="utf-8"))}
    cat = {r["head"]: aux[r["tail"]] for r in csv.DictReader((KG_DIR / "kg.csv").open(encoding="utf-8"))
           if r["relation"] == "in_category"}
    cats = np.array([cat.get(i, "") for i in ids])
    lines = ["ABO 다이닝 상품 사진 → 사진 글 → 투영 (다이닝 투영기)", ""]

    if (OUT / "vec_overlap.f32").exists():
        vid, V = load_vec("overlap")
        meta = {c["item_id"]: c for c in items("overlap")}
        cos, ranks = [], []
        for k, i in enumerate(vid):
            if i not in index:
                continue
            sims = L @ V[k]
            cos.append(float(sims[index[i]]))
            ranks.append(int((sims > sims[index[i]]).sum()) + 1)
        r = np.array(ranks)
        lines += [f"[1] 우리 모델에도 있는 상품 {len(r)}개: ABO 사진으로 만든 벡터 vs 그 상품의 학습 벡터",
                  f"  코사인 평균 {np.mean(cos):.3f} (중앙 {np.median(cos):.3f})",
                  f"  자기 순위 (학습 상품 {len(ids):,}개 중) 중앙 {int(np.median(r))}등, 1등 {np.mean(r == 1):.1%}, "
                  f"상위 10 {np.mean(r <= 10):.1%}, 상위 100 {np.mean(r <= 100):.1%}",
                  "  (비교: 아마존 사진으로 같은 투영 — 코사인 0.846, 자기 순위 중앙 37등, 상위 10 30.0%, 상위 100 67.5%)",
                  "  품목별 자기 순위 중앙: " + ", ".join(
                      f"{c} {int(np.median([rk for i, rk in zip([i for i in vid if i in index], ranks) if meta.get(i, {}).get('category') == c]))}등"
                      for c in sorted({meta[i]["category"] for i in vid if i in index and i in meta})), ""]

    if (OUT / "vec_new.f32").exists():
        vid, V = load_vec("new")
        meta = {c["item_id"]: c for c in items("new")}
        by_cat = {}
        for k, i in enumerate(vid):
            c = meta[i]["category"]
            top = np.argsort(-(L @ V[k]))[:10]
            by_cat.setdefault(c, []).append(float(np.mean(cats[top] == c)))
        allv = [v for vs in by_cat.values() for v in vs]
        lines += [f"[2] 우리 데이터에 없는 상품 {len(allv)}개: 가장 가까운 학습 상품 10개 중 같은 품목 비율 평균 {np.mean(allv):.1%}"]
        for c, vs in sorted(by_cat.items(), key=lambda x: -len(x[1])):
            lines.append(f"  {c:22s} {len(vs):4d}개  {np.mean(vs):.1%}  (같은 품목이 하나도 없는 상품 {np.mean(np.array(vs) == 0):.0%})")
    text = "\n".join(lines)
    (OUT / "report_eval.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "project", "eval"])
    a = ap.parse_args()
    {"profile": profile, "project": project, "eval": eval_}[a.cmd](a)


if __name__ == "__main__":
    main()
