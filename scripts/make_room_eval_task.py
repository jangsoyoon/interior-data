"""
공간 가중치 평가 과제를 만든다 (사람이 판단하는 풀링 평가, 앞의 어울림 평가와 같은 방식).

공간 사진마다
  1. Qwen2.5-VL로 공간 속성 추출 (워커와 같은 RoomAnalyzer)
  2. CLIP으로 공간 사진과 가장 비슷한 식탁을 카탈로그에서 골라 "이 공간의 식탁"(기준 상품)으로 둔다
  3. 의자, 테이블 매트 후보를 공간 가중치 배수(0, 0.5, 1, 2)마다 상위 4개씩 뽑고 무작위 2개를 더해 섞는다
     - 배수 0 = 공간 무시, 0.5 = 지금 백엔드 값, 1 = 기준 상품 쪽과 같은 무게, 2 = 공간 우선
  4. 화면에는 점수·출처 없이 공간 사진, 기준 식탁, 후보만 보여 준다

점수는 백엔드(Kotlin WeightedCompatibilityScoring)와 같은 규칙으로 계산하고,
배수에 따라 다시 계산할 수 있게 성분을 따로 저장한다.

출력
  interim/room_eval_pool.json   과제 + 후보별 점수 성분
  room_label_tool.html          라벨링 화면 → room_fit_labels.json 다운로드

실행 (interior-data 폴더에서, 사진은 eval-rooms/ 에):
    python -u scripts/make_room_eval_task.py
    python -m http.server 8000  →  http://localhost:8000/room_label_tool.html
"""
import json
import random
from pathlib import Path
from urllib.parse import quote

import numpy as np
import open_clip
import torch
from PIL import Image

from recommend_demo import IMAGE_EMB, IMAGE_EMB_IDS, ITEMS_META, compat, is_good_candidate, load_kg
from room_worker import DEFAULT_MODEL, RoomAnalyzer

ROOM_DIR = Path("eval-rooms")
POOL_FILE = Path("interim/room_eval_pool.json")
OUT_HTML = Path("room_label_tool.html")
IMAGE_WEIGHT = 10.0
TARGETS = ["Chairs", "Place Mats"]
MULTIPLIERS = [0.0, 0.5, 1.0, 2.0]
TOP_PER_VARIANT = 4
N_RANDOM = 2
# 공간 성분의 "기준 상품 쪽과 같은 무게" (배수 1). 지금 백엔드 값은 이것의 0.5배
ROOM_BASE_WEIGHTS = {"style": 3.0, "color": 3.0, "finish": 2.0, "material": 1.5}


def names_of(rels, rel, aux_name, base=None):
    ids = rels.get(rel, set())
    if base is not None:
        ids = {base.get(a, a) for a in ids}
    return {aux_name[a] for a in ids}


def room_components(room, rels, aux_name, shade_base):
    """공간 성분(가중치 곱하기 전). 백엔드 RoomContext 규칙과 같다"""
    styles = names_of(rels, "has_style", aux_name)
    colors = names_of(rels, "has_color", aux_name, shade_base)
    finishes = names_of(rels, "has_finish", aux_name)
    materials = names_of(rels, "made_of", aux_name)
    color_fit = len(colors & set(room["colors"])) / len(colors) if colors and room["colors"] else 0.0
    return {
        "style": float(bool(styles & set(room["styles"]))),
        "color": color_fit,
        "finish": float(bool(finishes & set(room["finishes"]))),
        "material": float(bool(materials & set(room["materials"]))),
    }


def total(c, multiplier):
    room = sum(ROOM_BASE_WEIGHTS[k] * c["room"][k] for k in ROOM_BASE_WEIGHTS)
    return c["base"] + multiplier * room


def main():
    random.seed(2026)
    aux_name, attrs, shade_base, item_cat, _ = load_kg()
    emb = np.load(IMAGE_EMB).astype(np.float32)
    emb_ids = json.loads(IMAGE_EMB_IDS.read_text())
    emb_index = {iid: i for i, iid in enumerate(emb_ids)}

    meta = {}
    with ITEMS_META.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["item_id"] in attrs:
                meta[it["item_id"]] = it

    def candidates(cat):
        return [i for i, c in item_cat.items()
                if c == cat and i in meta and i in emb_index and is_good_candidate(meta[i])]

    tables = candidates("Tables")
    table_matrix = emb[[emb_index[t] for t in tables]]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    clip, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
    clip = clip.to(device).eval()
    analyzer = RoomAnalyzer(DEFAULT_MODEL, with_clip=False)

    photos = sorted(p for p in ROOM_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    pool = []
    for photo in photos:
        room = analyzer.analyze(photo)
        with torch.no_grad():
            v = clip.encode_image(preprocess(Image.open(photo).convert("RGB")).unsqueeze(0).to(device))
            v = (v / v.norm(dim=-1, keepdim=True)).cpu().numpy()[0].astype(np.float32)
        anchor = tables[int(np.argmax(table_matrix @ v))]
        print(f"{photo.name}: 공간 {room} / 기준 식탁 {meta[anchor]['title'][:60]}")

        for target in TARGETS:
            cands = candidates(target)
            sims = emb[[emb_index[c] for c in cands]] @ emb[emb_index[anchor]]
            lo, hi = float(sims.min()), float(sims.max())
            rows = []
            for c, s in zip(cands, sims):
                attr, _ = compat(anchor, c, attrs, shade_base, aux_name)
                img = (float(s) - lo) / (hi - lo) if hi > lo else 0.0
                rows.append({
                    "item_id": c,
                    "base": attr + IMAGE_WEIGHT * img,
                    "room": room_components(room, attrs[c], aux_name, shade_base),
                })
            chosen = {}
            for m in MULTIPLIERS:
                for r in sorted(rows, key=lambda r: total(r, m), reverse=True)[:TOP_PER_VARIANT]:
                    chosen[r["item_id"]] = r
            rest = [r for r in rows if r["item_id"] not in chosen]
            for r in random.sample(rest, min(N_RANDOM, len(rest))):
                chosen[r["item_id"]] = r
            cand_list = list(chosen.values())
            random.shuffle(cand_list)
            pool.append({"photo": photo.name, "room": room, "anchor": anchor, "target_cat": target,
                         "candidates": cand_list})

    POOL_FILE.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    print(f"\n과제 {len(pool)}개 / 후보 {sum(len(p['candidates']) for p in pool)}개 → {POOL_FILE}")

    view = [{
        "photo": "eval-rooms/" + quote(p["photo"]),
        "anchor": {"id": p["anchor"], "title": meta[p["anchor"]]["title"][:90]},
        "target_cat": p["target_cat"],
        "candidates": [{"id": c["item_id"], "title": meta[c["item_id"]]["title"][:70]} for c in p["candidates"]],
    } for p in pool]
    OUT_HTML.write_text(HTML.replace("__DATA__", json.dumps(view, ensure_ascii=False)), encoding="utf-8")
    print(f"라벨링 화면 → {OUT_HTML}")


HTML = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>공간 어울림 판단</title>
<style>
 body { font-family: -apple-system, sans-serif; margin: 20px; background: #f7f7f7; color: #222; }
 .top { display: flex; gap: 16px; align-items: flex-start; margin-bottom: 14px; }
 .room { width: 360px; } .room img { width: 100%; border-radius: 10px; border: 2px solid #2f855a; }
 .anchor { width: 200px; background: #fff; border: 2px solid #2b6cb0; border-radius: 10px; padding: 8px; }
 .anchor img { width: 100%; height: 160px; object-fit: contain; }
 .guide { font-size: 14px; line-height: 1.6; flex: 1; }
 .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }
 .card { background: #fff; border: 1px solid #ddd; border-radius: 10px; padding: 8px; }
 .card img { width: 100%; height: 140px; object-fit: contain; }
 .t { font-size: 12px; height: 32px; overflow: hidden; margin: 4px 0; }
 .btns { display: flex; gap: 4px; }
 .btns button { flex: 1; padding: 6px 0; border: 1px solid #bbb; border-radius: 6px; background: #fff; cursor: pointer; font-size: 12px; }
 .btns button.on.good { background: #2f855a; color: #fff; } .btns button.on.mid { background: #d69e2e; color: #fff; }
 .btns button.on.bad { background: #c53030; color: #fff; }
 .bar { margin-top: 16px; display: flex; gap: 8px; }
 .bar button { padding: 10px 14px; border-radius: 8px; border: 1px solid #999; background: #fff; cursor: pointer; }
 .bar .primary { background: #222; color: #fff; }
</style></head><body>
<div class="top">
  <div class="room"><img id="rimg"></div>
  <div class="anchor"><div id="aimg"></div><div class="t" id="atitle"></div></div>
  <div class="guide">
    <b id="progress"></b><br>
    초록 테두리가 <b>내 공간</b>, 파란 테두리가 그 공간에 놓인 <b>식탁</b>이라고 생각해 주세요.<br>
    아래 <b id="tcat"></b> 후보를 <b>이 공간에, 이 식탁과 함께</b> 두었을 때 어울리는지 골라 주세요.<br>
    벽·바닥 색, 분위기, 식탁과의 조화를 같이 보면 됩니다. 가격·브랜드는 신경 쓰지 않아도 됩니다.
  </div>
</div>
<div class="grid" id="grid"></div>
<div class="bar">
  <button onclick="prev()">← 이전</button>
  <button class="primary" onclick="next()">다음 →</button>
  <button onclick="download()">결과 다운로드</button>
</div>
<script>
const DATA = __DATA__;
const KEY = "room_fit_labels_v1";
let labels = JSON.parse(localStorage.getItem(KEY) || "{}");
let idx = 0;
function key(t, c) { return t.photo + "|" + t.target_cat + "|" + c.id; }
function save() { localStorage.setItem(KEY, JSON.stringify(labels)); }
function render() {
  const t = DATA[idx];
  const done = DATA.filter(d => d.candidates.every(c => key(d, c) in labels)).length;
  document.getElementById("progress").textContent = `${idx + 1} / ${DATA.length}  (완료 ${done}개)`;
  document.getElementById("rimg").src = t.photo;
  document.getElementById("aimg").innerHTML = `<img src="images/${t.anchor.id}.jpg">`;
  document.getElementById("atitle").textContent = t.anchor.title;
  document.getElementById("tcat").textContent = t.target_cat;
  const g = document.getElementById("grid"); g.innerHTML = "";
  t.candidates.forEach(c => {
    const k = key(t, c), v = labels[k];
    const d = document.createElement("div"); d.className = "card";
    d.innerHTML = `<img src="images/${c.id}.jpg" loading="lazy"><div class="t">${c.title}</div>
      <div class="btns">
        <button class="good ${v===2?'on':''}" data-v="2">어울림</button>
        <button class="mid ${v===1?'on':''}" data-v="1">애매</button>
        <button class="bad ${v===0?'on':''}" data-v="0">안 어울림</button></div>`;
    d.querySelectorAll("button").forEach(b => b.onclick = () => { labels[k] = +b.dataset.v; save(); render(); });
    g.appendChild(d);
  });
}
function next() { if (idx < DATA.length - 1) { idx++; render(); window.scrollTo(0,0); } else alert("마지막입니다. 결과를 다운로드하세요."); }
function prev() { if (idx > 0) { idx--; render(); window.scrollTo(0,0); } }
function download() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(labels, null, 1)], {type: "application/json"}));
  a.download = "room_fit_labels.json"; a.click();
}
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
