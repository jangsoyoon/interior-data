"""
스타일 정답 라벨링 화면을 만든다.

파일럿 샘플 100개(interim/pilot_sample.jsonl)를 대상으로, 사람이 이미지를 보고
스타일을 직접 고르는 HTML 페이지(label_tool.html)를 생성한다.

- 판매자 스타일과 모델 예측은 화면에 보여 주지 않는다 (판단이 치우치지 않게)
- 진행 상황은 브라우저에 자동 저장된다 (창을 닫았다 열어도 이어서 가능)
- 끝나면 "결과 다운로드" 버튼으로 human_labels.json 을 받는다

실행 (interior-data 폴더에서):
    python scripts/make_label_page.py
    python -m http.server 8000
    → 브라우저에서 http://localhost:8000/label_tool.html
"""
import json
from pathlib import Path

SAMPLE_FILE = Path("interim/pilot_sample.jsonl")
OUT_FILE = Path("label_tool.html")

STYLES = ["Modern", "Contemporary", "Mid-Century Modern", "Minimalist", "Classic",
          "Traditional", "Transitional", "Farmhouse", "Industrial", "Vintage",
          "Bohemian", "Asian", "Art Deco", "French Country", "Casual"]

STYLE_HINTS = {
    "Modern": "깔끔한 선, 단순한 형태, 장식 적음",
    "Contemporary": "요즘 유행하는 세련된 느낌",
    "Mid-Century Modern": "1950~60년대, 원목 + 가늘고 비스듬한 다리",
    "Minimalist": "극도로 단순, 무채색, 장식 없음",
    "Classic": "시대를 타지 않는 정돈된 느낌",
    "Traditional": "장식적, 전통 문양, 격식",
    "Transitional": "클래식과 모던의 중간",
    "Farmhouse": "시골집, 거친 원목, 체크·삼베",
    "Industrial": "금속, 거친 질감, 공장 느낌",
    "Vintage": "옛날 느낌 (빈티지·레트로·앤티크)",
    "Bohemian": "자유로운 패턴, 라탄·자연 소재",
    "Asian": "동양적, 일본·중국풍",
    "Art Deco": "기하학 패턴, 금색, 화려함",
    "French Country": "곡선 조각, 우아한 시골풍",
    "Casual": "편안하고 일상적, 특별한 양식 없음",
}

HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>스타일 라벨링</title>
<style>
  body { font-family: -apple-system, sans-serif; margin: 0; padding: 20px; background: #fafafa; color: #222; }
  .wrap { max-width: 1100px; margin: 0 auto; display: flex; gap: 24px; }
  .left { flex: 1; }
  .left img { width: 100%; max-height: 520px; object-fit: contain; background: #fff; border: 1px solid #ddd; border-radius: 8px; }
  .title { margin: 12px 0; font-size: 15px; line-height: 1.4; }
  .right { width: 420px; }
  .styles { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  button.style { text-align: left; padding: 10px; border: 1px solid #ccc; border-radius: 8px; background: #fff; cursor: pointer; font-size: 14px; }
  button.style small { display: block; color: #777; font-size: 11px; margin-top: 3px; }
  button.style.sel1 { background: #2b6cb0; color: #fff; border-color: #2b6cb0; }
  button.style.sel2 { background: #90cdf4; border-color: #63b3ed; }
  button.style.sel1 small, button.style.sel2 small { color: inherit; }
  .bar { display: flex; gap: 8px; margin-top: 16px; flex-wrap: wrap; }
  .bar button { padding: 10px 14px; border-radius: 8px; border: 1px solid #aaa; background: #fff; cursor: pointer; }
  .bar button.primary { background: #222; color: #fff; border-color: #222; }
  .progress { margin-bottom: 12px; font-weight: 600; }
  .hint { color: #666; font-size: 13px; margin: 8px 0 14px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="left">
    <div class="progress" id="progress"></div>
    <img id="img" alt="">
    <div class="title" id="title"></div>
  </div>
  <div class="right">
    <div class="hint">가장 맞는 스타일을 먼저, 필요하면 두 번째를 고르세요 (최대 2개).<br>
      진한 파랑 = 1순위, 연한 파랑 = 2순위. 다시 누르면 해제됩니다.</div>
    <div class="styles" id="styles"></div>
    <div class="bar">
      <button onclick="prev()">← 이전</button>
      <button class="primary" onclick="next()">다음 →</button>
      <button onclick="skip()">판단 불가</button>
      <button onclick="download()">결과 다운로드</button>
    </div>
  </div>
</div>
<script>
const ITEMS = __ITEMS__;
const STYLES = __STYLES__;
const HINTS = __HINTS__;
const KEY = "style_labels_v1";
let labels = JSON.parse(localStorage.getItem(KEY) || "{}");
let idx = Math.min(Object.keys(labels).length, ITEMS.length - 1);

function save() { localStorage.setItem(KEY, JSON.stringify(labels)); }

function render() {
  const it = ITEMS[idx];
  const done = Object.keys(labels).length;
  document.getElementById("progress").textContent = `${idx + 1} / ${ITEMS.length}  (완료 ${done}개)`;
  document.getElementById("img").src = `images/${it.item_id}.jpg`;
  document.getElementById("title").textContent = it.title;
  const chosen = (labels[it.item_id] || {}).styles || [];
  const box = document.getElementById("styles");
  box.innerHTML = "";
  STYLES.forEach(s => {
    const b = document.createElement("button");
    b.className = "style" + (chosen[0] === s ? " sel1" : chosen[1] === s ? " sel2" : "");
    b.innerHTML = `${s}<small>${HINTS[s]}</small>`;
    b.onclick = () => toggle(s);
    box.appendChild(b);
  });
}

function toggle(s) {
  const id = ITEMS[idx].item_id;
  let cur = ((labels[id] || {}).styles || []).slice();
  if (cur.includes(s)) cur = cur.filter(x => x !== s);
  else if (cur.length < 2) cur.push(s);
  labels[id] = { styles: cur, skipped: false };
  save(); render();
}

function next() { if (idx < ITEMS.length - 1) { idx++; render(); } else alert("마지막입니다. 결과를 다운로드하세요."); }
function prev() { if (idx > 0) { idx--; render(); } }
function skip() { labels[ITEMS[idx].item_id] = { styles: [], skipped: true }; save(); next(); }

function download() {
  const blob = new Blob([JSON.stringify(labels, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "human_labels.json";
  a.click();
}

document.addEventListener("keydown", e => {
  if (e.key === "ArrowRight") next();
  if (e.key === "ArrowLeft") prev();
});
render();
</script>
</body>
</html>
"""


def main():
    items = []
    with SAMPLE_FILE.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items.append({"item_id": it["item_id"], "title": it["title"]})

    html = (HTML
            .replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__STYLES__", json.dumps(STYLES))
            .replace("__HINTS__", json.dumps(STYLE_HINTS, ensure_ascii=False)))
    OUT_FILE.write_text(html, encoding="utf-8")
    print(f"{len(items)}개 상품 → {OUT_FILE}")


if __name__ == "__main__":
    main()
