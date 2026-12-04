"""
방 꾸미기 공간 평가 과제를 만든다: 기준 상품 없이 "이 방에 어울리는 침대·러그·벽 장식" 흐름.
다이닝 공간 평가(make_room_eval_task.py)와 같은 풀링 방식이고, 기준 식탁만 없다.

백엔드 점수 (WeightedCompatibilityScoring.scoreForRoom) 를 그대로 재현한다:
    점수 = 배수 × (3·스타일 + 3·색상 비율 + 2·마감 + 1.5·소재) + 사진 가중치 × 공간 사진 유사도(카테고리 안 0~1)
    동점은 리뷰 수 많은 순 (RankingPolicy.byCompatibility)
다른 성분이 없어서 순위는 "사진 가중치 ÷ 배수" 비율 하나로만 정해진다 (10/2.0 과 5/1.0 은 같은 순위).
그래서 배수를 2.0 으로 두고 사진 가중치만 바꿔 후보를 모은다.

입력
  eval-rooms/bedroom/<이름>.jpg            공간 사진
  eval-rooms/bedroom/<이름>_mood.jpg       분위기 사진 (공간 사진으로 쓰지 않음)
  eval-rooms/bedroom/mood_pairs.json       {공간 사진: 분위기 사진} → 공간 사진만 과제와 별도로
                                           "공간 + 분위기" 과제를 만든다 (워커와 같은 규칙으로 합침)
  이미 만든 과제(interim/bedroom_eval_pool.json)는 그대로 두고 새 과제만 추가한다
  (공간 분석은 매번 조금씩 달라서, 다시 만들면 이미 단 라벨과 후보가 어긋남)
  out/backend/products.csv, image_emb.*    백엔드가 쓰는 속성·이미지 벡터 그대로
출력
  interim/bedroom_eval_pool.json   과제 + 후보별 점수 성분 (사진 가중치를 바꿔 다시 계산할 수 있게)
  bedroom_label_tool.html          라벨링 화면 → bedroom_fit_labels.json 다운로드

실행 (interior-data 폴더에서):
    .venv/bin/python -u scripts/make_bedroom_eval_task.py
    python3 -m http.server 8000  →  http://localhost:8000/bedroom_label_tool.html
책상 공간 (eval-rooms/desk/, 책상·책상 의자·책장, 파일 이름이 desk_* 로 따로 생김):
    EVAL_SPACE=desk .venv/bin/python -u scripts/make_bedroom_eval_task.py
    →  http://localhost:8000/desk_label_tool.html
"""
import csv
import json
import os
import random
from pathlib import Path
from urllib.parse import quote

import numpy as np

from room_worker import MOOD_IMAGE_WEIGHT, ClaudeRoomAnalyzer, merge_profiles

SPACES = {  # 공간별 사진 폴더·대상 품목·화면 제목
    "bedroom": {"targets": ["Beds", "Area Rugs", "Wall Art"], "title": "침실"},
    "desk": {"targets": ["Desks", "Desk Chairs", "Bookcases"], "title": "책상 공간"},
}
SPACE = os.environ.get("EVAL_SPACE", "bedroom")
PHOTO_DIR = Path(f"eval-rooms/{SPACE}")
BACKEND = Path("out/backend")
POOL_FILE = Path(f"interim/{SPACE}_eval_pool.json")
OUT_HTML = Path(f"{SPACE}_label_tool.html")
MODEL = "claude-haiku-5-5"  # 워커와 같은 분석기
TARGETS = SPACES[SPACE]["targets"]
ROOM_WEIGHTS = {"style": 3.0, "color": 3.0, "finish": 2.0, "material": 1.5}  # 백엔드 room* (배수 1 기준)
SCALE = 2.0                                   # 지금 roomOnlyScale
POOL_IMAGE_WEIGHTS = [0.0, 2.5, 5.0, 10.0, 15.0, 20.0, None]  # None = 사진만 (배수 0)
TOP_PER_VARIANT = 4
N_RANDOM = 3


def split(v):
    return set(v.split("|")) if v else set()


def load_products(include_all=False):
    """include_all: 추천 후보가 아닌 상품도 (카탈로그 정제 뒤에 예전 과제를 다시 계산할 때)"""
    rows = {}
    with (BACKEND / "products.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] in TARGETS and (r["recommendable"] == "true" or include_all):
                rows[r["item_id"]] = {
                    "id": r["item_id"], "cat": r["category"], "name": r["name"] or r["title"][:70],
                    "scope": r["scope"], "recommendable": r["recommendable"] == "true",
                    "reviews": int(r["review_count"] or 0),
                    "styles": split(r["styles"]), "colors": split(r["color_bases"]),
                    "finishes": split(r["finishes"]), "materials": split(r["materials"]),
                }
    return rows


def room_components(room, p):
    """백엔드 roomComponents 와 같은 규칙 (가중치 곱하기 전)"""
    colors = p["colors"]
    return {
        "style": float(bool(p["styles"] & set(room["styles"]))),
        "color": len(colors & set(room["colors"])) / len(colors) if colors and room["colors"] else 0.0,
        "finish": float(bool(p["finishes"] & set(room["finishes"]))),
        "material": float(bool(p["materials"] & set(room["materials"]))),
    }


def piece_share(profile, p):
    """사진 속 같은 품목 가구와의 어울림 (백엔드 pieceComponent 와 같은 규칙, 가중치 곱하기 전).
    가구 묶음(scope 가 _furniture)만. 마감이 같으면 1, 소재만 같으면 0.5"""
    if not p["scope"].endswith("_furniture"):
        return 0.0
    piece = next((f for f in profile.get("furniture", []) if f["category"] == p["cat"]), None)
    if piece is None:
        return 0.0
    if set(piece["finishes"]) & p["finishes"]:
        return 1.0
    return 0.5 if set(piece["materials"]) & p["materials"] else 0.0


def total(c, image_weight, scale=SCALE, piece_weight=0.0):
    """image_weight=None 이면 사진만. 가구 점수도 백엔드처럼 배수(scale)를 곱한다"""
    if image_weight is None:
        return c["img"]
    attr = sum(ROOM_WEIGHTS[k] * c["room"][k] for k in ROOM_WEIGHTS) + piece_weight * c.get("piece", 0.0)
    return scale * attr + image_weight * c["img"]


def label_photo_key(task):
    """라벨 키의 사진 부분. 공간 사진만 과제는 사진 경로, 분위기 과제는 "사진 경로+분위기 경로"
    (같은 공간 사진이라도 분위기가 있으면 다른 과제라 키가 겹치면 안 됨)"""
    key = f"{PHOTO_DIR}/{quote(task['photo'])}"
    return key + (f"+{PHOTO_DIR}/{quote(task['mood'])}" if task.get("mood") else "")


def ranked(cands, image_weight, scale=SCALE, piece_weight=0.0):
    return sorted(cands, key=lambda c: (total(c, image_weight, scale, piece_weight), c["reviews"]), reverse=True)


def main():
    random.seed(2026)
    products = load_products()
    emb = np.fromfile(BACKEND / "image_emb.f32", dtype="<f4").reshape(-1, 512)
    emb_ids = (BACKEND / "image_emb_ids.txt").read_text().split()
    emb_index = {iid: i for i, iid in enumerate(emb_ids)}

    photos = sorted(p for p in PHOTO_DIR.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and not p.stem.endswith("_mood"))
    assert photos, f"{PHOTO_DIR}/ 에 사진을 넣어 주세요"
    pairs_file = PHOTO_DIR / "mood_pairs.json"
    pairs = json.loads(pairs_file.read_text(encoding="utf-8")) if pairs_file.exists() else {}
    jobs = [(p, None) for p in photos] + [(PHOTO_DIR / r, PHOTO_DIR / m) for r, m in pairs.items()]

    pool = json.loads(POOL_FILE.read_text(encoding="utf-8")) if POOL_FILE.exists() else []
    done = {(t["photo"], t["mood"]) for t in pool}
    jobs = [(p, m) for p, m in jobs if (p.name, m.name if m else None) not in done]
    print(f"기존 과제 {len(pool)}개 유지, 새로 만들 사진 {len(jobs)}개")
    analyzer = ClaudeRoomAnalyzer(MODEL, with_clip=True) if jobs else None

    for photo, mood_photo in jobs:
        room = analyzer.analyze(photo)
        mood = analyzer.analyze(mood_photo) if mood_photo else None
        profile = merge_profiles(room, mood)
        vec = analyzer.embed(photo)
        if mood_photo:
            vec = (1 - MOOD_IMAGE_WEIGHT) * vec + MOOD_IMAGE_WEIGHT * analyzer.embed(mood_photo)
        print(f"{photo.name}{' + ' + mood_photo.name if mood_photo else ''}: {profile}")

        for target in TARGETS:
            cands = [p for p in products.values() if p["cat"] == target and p["id"] in emb_index]
            sims = emb[[emb_index[p["id"]] for p in cands]] @ vec
            lo, hi = float(sims.min()), float(sims.max())
            rows = [{"item_id": p["id"], "reviews": p["reviews"],
                     "img": (float(s) - lo) / (hi - lo) if hi > lo else 0.0,
                     "room": room_components(profile, p)} for p, s in zip(cands, sims)]
            chosen = {}
            for w in POOL_IMAGE_WEIGHTS:
                for r in ranked(rows, w)[:TOP_PER_VARIANT]:
                    chosen[r["item_id"]] = r
            rest = [r for r in rows if r["item_id"] not in chosen]
            for r in random.sample(rest, min(N_RANDOM, len(rest))):
                chosen[r["item_id"]] = r
            cand_list = list(chosen.values())
            random.shuffle(cand_list)
            top_now = products[ranked(rows, 15.0)[0]["item_id"]]["name"][:50]
            print(f"  {target:<10} 후보 {len(cand_list)}개 / 지금 1등: {top_now}")
            pool.append({"photo": photo.name, "mood": mood_photo.name if mood_photo else None,
                         "room": profile, "room_only": room, "target_cat": target, "candidates": cand_list})

    POOL_FILE.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    print(f"\n과제 {len(pool)}개 / 후보 {sum(len(p['candidates']) for p in pool)}개 → {POOL_FILE}")

    view = [{
        "photo": f"{PHOTO_DIR}/{quote(p['photo'])}",
        "key": label_photo_key(p),
        "mood": f"{PHOTO_DIR}/{quote(p['mood'])}" if p["mood"] else None,
        "target_cat": p["target_cat"],
        "candidates": [{"id": c["item_id"], "title": products[c["item_id"]]["name"][:70]} for c in p["candidates"]],
    } for p in pool]
    html = (HTML.replace("__DATA__", json.dumps(view, ensure_ascii=False))
            .replace("__TITLE__", SPACES[SPACE]["title"]).replace("__SPACE__", SPACE))
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"라벨링 화면 → {OUT_HTML}")


HTML = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>__TITLE__ 어울림 판단</title>
<style>
 body { font-family: -apple-system, sans-serif; margin: 20px; background: #f7f7f7; color: #222; }
 .top { display: flex; gap: 16px; align-items: flex-start; margin-bottom: 14px; flex-wrap: wrap; }
 .photo { width: 340px; } .photo img { width: 100%; border-radius: 10px; }
 .photo .cap { font-size: 12px; color: #555; margin-top: 4px; }
 #rbox img { border: 3px solid #2f855a; } #mbox img { border: 3px solid #805ad5; }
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
  <div class="photo" id="rbox"><img id="rimg"><div class="cap">내 방 (지금)</div></div>
  <div class="photo" id="mbox"><img id="mimg"><div class="cap">원하는 분위기</div></div>
  <div class="guide">
    <b id="progress"></b><br>
    초록 테두리가 <b>내 방</b>입니다. <span id="moodguide">보라 테두리는 <b>이렇게 바꾸고 싶은 분위기</b>입니다.<br></span>
    아래 <b id="tcat"></b> 후보를 <b id="ask"></b> 골라 주세요.<br>
    사진 속 가구·벽·바닥 색, 소재(원목/철제), 분위기를 같이 보면 됩니다. 가격·브랜드·사진 속 기존 물건과 똑같은지는 신경 쓰지 않아도 됩니다.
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
const KEY = "__SPACE___fit_labels_v1";
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let idx = 0;
function key(t, c) { return t.key + "|" + t.target_cat + "|" + c.id; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {} }
function render() {
  const t = DATA[idx];
  const done = DATA.filter(d => d.candidates.every(c => key(d, c) in labels)).length;
  document.getElementById("progress").textContent = `${idx + 1} / ${DATA.length}  (완료 ${done}개)`;
  document.getElementById("rimg").src = t.photo;
  document.getElementById("mbox").style.display = t.mood ? "" : "none";
  document.getElementById("moodguide").style.display = t.mood ? "" : "none";
  if (t.mood) document.getElementById("mimg").src = t.mood;
  document.getElementById("tcat").textContent = t.target_cat;
  document.getElementById("ask").textContent = t.mood ? "이 방을 이 분위기로 꾸밀 때 어울리는지" : "이 방에 두었을 때 어울리는지";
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
  a.download = "__SPACE___fit_labels.json"; a.click();
}
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
