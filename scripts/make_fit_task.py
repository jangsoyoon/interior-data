"""
"어울림"을 사람이 직접 판단하는 평가 과제를 만든다.

기준 상품 20개마다, 여러 방식(인기순, 속성, 이미지, 인기+어울림)이 상위로 뽑은 후보를 섞어
12개 안팎의 후보 묶음을 만들고, 브라우저에서 "어울림 / 애매 / 안 어울림"을 고르게 한다.
후보를 여러 방식에서 골고루 모으는 이유: 한 방식의 결과만 보여 주면 그 방식에 유리한 평가가 되기 때문 (풀링 평가).
점수와 출처는 화면에 보여 주지 않는다 (판단이 치우치지 않게).

출력
  interim/fit_pool.json   후보 묶음 + 각 후보의 점수 성분 (평가 스크립트가 사용)
  fit_label_tool.html     라벨링 화면

실행 (interior-data 폴더에서):
    python scripts/make_fit_task.py
    python -m http.server 8000  →  http://localhost:8000/fit_label_tool.html
    끝나면 '결과 다운로드' → fit_labels.json 을 interior-data 폴더에 넣기

추가 과제 (v2, 기존 20과제의 기준·후보 상품은 기준 상품으로 쓰지 않음, 기존 파일·브라우저 저장은 건드리지 않음):
    PYTHONPATH=scripts .venv/bin/python scripts/make_fit_task.py --v2
    → interim/fit_pool_v2.json, fit_label_tool_v2.html, 다운로드 파일 fit_labels_v2.json
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from recommend_demo import (
    IMAGE_EMB,
    IMAGE_EMB_IDS,
    ITEMS_META,
    compat,
    is_good_candidate,
    load_kg,
)

POOL_FILE = Path("interim/fit_pool.json")
OUT_HTML = Path("fit_label_tool.html")
IMAGE_WEIGHT = 6.0
ALPHA = 0.5
TOP_PER_RANKER = 3
N_RANDOM = 2

# (기준 카테고리, 추천 대상 카테고리, 기준 상품 수)
TASKS = [
    ("Tables", "Chairs", 8),
    ("Chairs", "Tables", 4),
    ("Dinnerware", "Flatware Sets", 4),
    ("Dinnerware", "Place Mats", 4),
]
# v2: 새 25과제 (후보 뽑는 방식은 같고, 시드·출력 파일·브라우저 저장 키만 다름)
TASKS_V2 = [
    ("Tables", "Chairs", 10),
    ("Chairs", "Tables", 5),
    ("Dinnerware", "Flatware Sets", 5),
    ("Dinnerware", "Place Mats", 5),
]
V2 = {"pool": Path("interim/fit_pool_v2.json"), "html": Path("fit_label_tool_v2.html"), "seed": 2027,
      "key": "fit_labels_v2", "download": "fit_labels_v2.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true", help="새 25과제 (기존 20과제와 겹치지 않는 기준 상품)")
    a = ap.parse_args()
    tasks, pool_file, out_html, key, download = TASKS, POOL_FILE, OUT_HTML, "fit_labels_v1", "fit_labels.json"
    exclude = set()
    if a.v2:
        tasks, pool_file, out_html, key, download = TASKS_V2, V2["pool"], V2["html"], V2["key"], V2["download"]
        old = json.loads(POOL_FILE.read_text(encoding="utf-8"))
        exclude = {t["anchor"] for t in old} | {c["item_id"] for t in old for c in t["candidates"]}
        random.seed(V2["seed"])
    else:
        random.seed(2026)
    aux_name, attrs, shade_base, item_cat, popularity = load_kg()
    emb = np.load(IMAGE_EMB).astype(np.float32)
    emb_index = {iid: i for i, iid in enumerate(json.loads(IMAGE_EMB_IDS.read_text()))}

    meta = {}
    with ITEMS_META.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["item_id"] in attrs:
                meta[it["item_id"]] = it

    by_cat = defaultdict(list)
    for iid, cat in item_cat.items():
        if iid in meta and iid in emb_index and is_good_candidate(meta[iid]):
            by_cat[cat].append(iid)

    pool = []
    for a_cat, t_cat, n in tasks:
        anchors, cands = by_cat.get(a_cat, []), by_cat.get(t_cat, [])
        anchors = [x for x in anchors if x not in exclude and x not in {p["anchor"] for p in pool}]
        if not anchors or not cands:
            print(f"건너뜀: {a_cat} → {t_cat} (상품 없음: 기준 {len(anchors)}, 후보 {len(cands)})")
            continue
        for anchor in random.sample(anchors, min(n, len(anchors))):
            sims = emb[[emb_index[c] for c in cands]] @ emb[emb_index[anchor]]
            lo, hi = float(sims.min()), float(sims.max())
            rows = []
            for c, sim in zip(cands, sims):
                attr_score, _ = compat(anchor, c, attrs, shade_base, aux_name)
                rows.append({
                    "item_id": c,
                    "attr": attr_score,
                    "img": (float(sim) - lo) / (hi - lo) if hi > lo else 0.0,
                    "pop": float(np.log1p(popularity[c])),
                })
            rankers = {
                "popularity": lambda r: r["pop"],
                "attr": lambda r: r["attr"],
                "image": lambda r: r["img"],
                "hybrid": lambda r: r["pop"] + ALPHA * (r["attr"] + IMAGE_WEIGHT * r["img"]),
            }
            chosen = {}
            for fn in rankers.values():
                for r in sorted(rows, key=fn, reverse=True)[:TOP_PER_RANKER]:
                    chosen[r["item_id"]] = r
            rest = [r for r in rows if r["item_id"] not in chosen]
            for r in random.sample(rest, min(N_RANDOM, len(rest))):
                chosen[r["item_id"]] = r
            cand_list = list(chosen.values())
            random.shuffle(cand_list)
            pool.append({"anchor": anchor, "anchor_cat": a_cat, "target_cat": t_cat, "candidates": cand_list})

    pool_file.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    n_cands = sum(len(p["candidates"]) for p in pool)
    print(f"기준 상품 {len(pool)}개 / 후보 {n_cands}개 → {pool_file}")

    # 화면용 데이터 (점수·출처 없이 이름과 이미지만)
    view = [{
        "anchor": {"id": p["anchor"], "title": meta[p["anchor"]]["title"][:90]},
        "target_cat": p["target_cat"],
        "candidates": [{"id": c["item_id"], "title": meta[c["item_id"]]["title"][:70]} for c in p["candidates"]],
    } for p in pool]
    html = HTML.replace("__DATA__", json.dumps(view, ensure_ascii=False)).replace(
        'const KEY = "fit_labels_v1"', f'const KEY = "{key}"').replace('a.download = "fit_labels.json"', f'a.download = "{download}"')
    out_html.write_text(html, encoding="utf-8")
    print(f"라벨링 화면 → {out_html}")


HTML = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>어울림 판단</title>
<style>
 body { font-family: -apple-system, sans-serif; margin: 20px; background: #f7f7f7; color: #222; }
 .top { display: flex; gap: 20px; align-items: flex-start; margin-bottom: 14px; }
 .anchor { width: 260px; background: #fff; border: 2px solid #2b6cb0; border-radius: 10px; padding: 10px; }
 .anchor img { width: 100%; height: 220px; object-fit: contain; }
 .guide { font-size: 14px; line-height: 1.6; }
 .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 12px; }
 .card { background: #fff; border: 1px solid #ddd; border-radius: 10px; padding: 8px; }
 .card img { width: 100%; height: 150px; object-fit: contain; }
 .t { font-size: 12px; height: 32px; overflow: hidden; margin: 4px 0; }
 .btns { display: flex; gap: 4px; }
 .btns button { flex: 1; padding: 6px 0; border: 1px solid #bbb; border-radius: 6px; background: #fff; cursor: pointer; font-size: 12px; }
 .btns button.on.good { background: #2f855a; color: #fff; border-color: #2f855a; }
 .btns button.on.mid  { background: #d69e2e; color: #fff; border-color: #d69e2e; }
 .btns button.on.bad  { background: #c53030; color: #fff; border-color: #c53030; }
 .bar { margin-top: 16px; display: flex; gap: 8px; }
 .bar button { padding: 10px 14px; border-radius: 8px; border: 1px solid #999; background: #fff; cursor: pointer; }
 .bar .primary { background: #222; color: #fff; }
</style></head><body>
<div class="top">
  <div class="anchor"><div id="aimg"></div><div class="t" id="atitle"></div></div>
  <div class="guide">
    <b id="progress"></b><br>
    파란 테두리 상품을 이미 샀다고 생각하고, 아래 <b id="tcat"></b> 후보가 <b>같은 공간에 함께 두기에 어울리는지</b> 골라 주세요.<br>
    스타일, 색감, 소재, 분위기를 기준으로 판단하면 됩니다. 가격이나 브랜드는 신경 쓰지 않아도 됩니다.<br>
    <span style="color:#2f855a">어울림</span> · <span style="color:#d69e2e">애매</span> · <span style="color:#c53030">안 어울림</span>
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
const KEY = "fit_labels_v1";
let labels = JSON.parse(localStorage.getItem(KEY) || "{}");
let idx = 0;
function save() { localStorage.setItem(KEY, JSON.stringify(labels)); }
function render() {
  const t = DATA[idx];
  const done = DATA.filter(d => d.candidates.every(c => labels[d.anchor.id + "|" + c.id])).length;
  document.getElementById("progress").textContent = `${idx + 1} / ${DATA.length}  (완료 ${done}개)`;
  document.getElementById("aimg").innerHTML = `<img src="images/${t.anchor.id}.jpg">`;
  document.getElementById("atitle").textContent = t.anchor.title;
  document.getElementById("tcat").textContent = t.target_cat;
  const g = document.getElementById("grid"); g.innerHTML = "";
  t.candidates.forEach(c => {
    const k = t.anchor.id + "|" + c.id, v = labels[k];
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
  a.download = "fit_labels.json"; a.click();
}
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
