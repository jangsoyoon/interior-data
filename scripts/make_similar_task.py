"""
「이 상품과 비슷한 상품」 사람 판단 과제 (중간 평가 ②).

기준 상품: 책상·책상 의자·침대 각 7개. 방 꾸미기 SPiKE 데이터셋(k-core) 상품 중 추천 후보이고
           사진·텍스트·SPiKE 벡터가 모두 있는 상품에서, 스타일이 겹치지 않게 고른다 (리뷰 수 상위 절반)
후보: 같은 품목, 같은 조건(네 방법 모두 점수를 매길 수 있게). 같은 브랜드·같은 짧은 이름(변형)은 뺀다
풀링: 사진(CLIP) · 태그 규칙 · 텍스트 프로필 · SPiKE · 서비스(+ 비슷한 상품 규칙) 의 상위를 돌아가며 9개 + 무작위 1개 = 10개
      화면에는 점수·출처를 보여 주지 않는다

출력
  interim/v4eval/similar_pool.json
  similar_label_tool.html  →  similar_labels.json (interior-data 폴더에)

실행 (interior-data 폴더에서, build_text_profiles.py 뒤):
    .venv/bin/python scripts/make_similar_task.py
    python3 -m http.server 8000  →  http://localhost:8000/similar_label_tool.html
"""
import json
import random
import re
from pathlib import Path

import numpy as np

from midterm_common import load_image, load_products, load_spike, load_text, minmax, piece_points, tag_points

TARGETS = ["Desks", "Desk Chairs", "Beds"]
N_ANCHORS = 7
N_CANDIDATES = 10
POOL_FILE = Path("interim/v4eval/similar_pool.json")
# 기준 상품은 그 품목이 분명한 것만 (침대 줄에 독서용 등받이 쿠션 "Bed Rest" 가 섞여 있었음)
ANCHOR_OK = {"Desks": re.compile(r"\bdesk", re.I), "Desk Chairs": re.compile(r"\bchair", re.I),
             "Beds": re.compile(r"\bbed\b(?! rest)|bed ?frame|daybed|bunk|loft bed|platform", re.I)}
OUT_HTML = Path("similar_label_tool.html")


def variant(p):
    return (p["brand"] or "").lower(), re.sub(r"[^a-z0-9 ]", "", p["name"].lower()).strip()


def main():
    rng = random.Random(2026)
    products = load_products()
    image, text, spike = load_image(), load_text(), load_spike("room")
    usable = {i: p for i, p in products.items()
              if p["cat"] in TARGETS and p["recommendable"] and image.has(i) and text.has(i) and spike.has(i)}
    pool = []
    for cat in TARGETS:
        items = [p for p in usable.values() if p["cat"] == cat]
        median = np.median([p["reviews"] for p in items])
        # 스타일이 겹치지 않게: 스타일별로 리뷰 수 상위 절반에서 하나씩
        by_style = {}
        for p in sorted(items, key=lambda p: -p["reviews"]):
            if p["reviews"] < median or not ANCHOR_OK[cat].search(p["name"]):
                continue
            style = next(iter(sorted(p["styles"])), "(없음)")
            by_style.setdefault(style, []).append(p)
        styles = sorted(by_style, key=lambda s: -len(by_style[s]))
        anchors = []
        while len(anchors) < N_ANCHORS:
            for s in styles:
                rest = [p for p in by_style[s] if p not in anchors]
                if rest and len(anchors) < N_ANCHORS:
                    anchors.append(rng.choice(rest[:30]))
        for a in anchors:
            cands = [p for p in items if p["id"] != a["id"] and variant(p) != variant(a)]
            ids = [p["id"] for p in cands]
            img = image.sims(image.get(a["id"]), ids)
            img_n = minmax(img)
            scores = {
                "image": img,
                "tag": np.array([tag_points(a, c) + 1e-9 * c["reviews"] for c in cands]),
                "text": text.sims(text.get(a["id"]), ids),
                "spike": spike.sims(spike.get(a["id"]), ids),
                "service": np.array([piece_points(a, c, n) for c, n in zip(cands, img_n)]),
            }
            orders = {m: list(np.argsort(-s)) for m, s in scores.items()}
            chosen, rank = [], 0
            while len(chosen) < N_CANDIDATES - 1:
                for m in rng.sample(list(orders), len(orders)):
                    k = orders[m][rank]
                    if k not in chosen and len(chosen) < N_CANDIDATES - 1:
                        chosen.append(k)
                rank += 1
            rest = [k for k in range(len(cands)) if k not in chosen]
            chosen.append(rng.choice(rest))
            rng.shuffle(chosen)
            pool.append({"anchor": a["id"], "cat": cat, "candidates": [ids[k] for k in chosen]})
            print(f"{cat:<12} {a['name'][:50]:<50} {sorted(a['styles'])} 후보 {len(cands)}개 중 10개")

    POOL_FILE.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    view = [{"anchor": t["anchor"], "anchor_title": products[t["anchor"]]["name"][:80], "cat": t["cat"],
             "candidates": [{"id": c, "title": products[c]["name"][:70]} for c in t["candidates"]]} for t in pool]
    OUT_HTML.write_text(HTML.replace("__DATA__", json.dumps(view, ensure_ascii=False)), encoding="utf-8")
    print(f"\n과제 {len(pool)}개 / 판단 {sum(len(t['candidates']) for t in pool)}개 → {POOL_FILE}, {OUT_HTML}")


HTML = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>비슷한 상품 판단</title>
<style>
 body { font-family: -apple-system, sans-serif; margin: 20px; background: #f7f7f7; color: #222; }
 .top { display: flex; gap: 16px; align-items: flex-start; margin-bottom: 14px; flex-wrap: wrap; }
 .anchor { width: 260px; background: #fff; border: 3px solid #2b6cb0; border-radius: 10px; padding: 8px; }
 .anchor img { width: 100%; height: 220px; object-fit: contain; } .anchor .t { font-size: 13px; margin-top: 4px; }
 .guide { font-size: 14px; line-height: 1.6; flex: 1; min-width: 260px; }
 .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }
 .card { background: #fff; border: 1px solid #ddd; border-radius: 10px; padding: 8px; }
 .card img { width: 100%; height: 150px; object-fit: contain; }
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
  <div class="anchor"><img id="aimg"><div class="t" id="atitle"></div></div>
  <div class="guide">
    <b id="progress"></b><br>
    파란 테두리가 <b>기준 상품</b>입니다. 아래 <b id="cat"></b> 후보가 기준 상품과 <b>비슷한지</b> 골라 주세요.<br>
    「이 상품을 보다가 대신 살 만한 비슷한 상품」인지 보면 됩니다. 생김새(형태), 스타일, 소재, 색을 같이 보세요.<br>
    가격·브랜드·크기는 신경 쓰지 않아도 됩니다.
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
const KEY = "similar_labels_v1";
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let idx = 0;
function key(t, c) { return t.anchor + "|" + c.id; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {} }
function render() {
  const t = DATA[idx];
  const done = DATA.filter(d => d.candidates.every(c => key(d, c) in labels)).length;
  document.getElementById("progress").textContent = `${idx + 1} / ${DATA.length}  (완료 ${done}개)`;
  document.getElementById("aimg").src = `images/${t.anchor}.jpg`;
  document.getElementById("atitle").textContent = t.anchor_title;
  document.getElementById("cat").textContent = t.cat;
  const g = document.getElementById("grid"); g.innerHTML = "";
  t.candidates.forEach(c => {
    const k = key(t, c), v = labels[k];
    const d = document.createElement("div"); d.className = "card";
    d.innerHTML = `<img src="images/${c.id}.jpg" loading="lazy"><div class="t">${c.title}</div>
      <div class="btns">
        <button class="good ${v===2?'on':''}" data-v="2">비슷함</button>
        <button class="mid ${v===1?'on':''}" data-v="1">애매</button>
        <button class="bad ${v===0?'on':''}" data-v="0">안 비슷함</button></div>`;
    d.querySelectorAll("button").forEach(b => b.onclick = () => { labels[k] = +b.dataset.v; save(); render(); });
    g.appendChild(d);
  });
}
function next() { if (idx < DATA.length - 1) { idx++; render(); window.scrollTo(0,0); } else alert("마지막입니다. 결과를 다운로드하세요."); }
function prev() { if (idx > 0) { idx--; render(); window.scrollTo(0,0); } }
function download() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(labels, null, 1)], {type: "application/json"}));
  a.download = "similar_labels.json"; a.click();
}
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
