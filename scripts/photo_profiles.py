"""
다이닝 상품 → 상품 평가(interim/fit_pool.json 20과제)용 아이템 프로필 글을 만든다 (벡터화·평가는 팀원 텍스트 투영이 온 다음).

대상: 과제의 기준 상품·후보 200개 + 정규화 범위(대상 품목 Tables·Chairs·Flatware Sets·Place Mats 의 추천 후보) = 1,631개
두 버전 (리뷰는 쓰지 않는다)
  photo  상품 사진 + 카탈로그 태그
  tags   카탈로그 태그만 (사진이 태그보다 나은지 가르려고)
형식: 원본 SPiKE 아이템 프로필 틀(SPiKE-pytorch/spike/run_llm.py: 전문가 역할 → (i)(ii)(iii) → 150단어 이하 한 문단)
에 스타일·분위기·소재·색·형태를 넣은 것. 팀원의 실제 프롬프트가 오면 그 틀로 다시 만든다.
모델: claude-haiku-5-5 (원래 SPiKE 프로필 v1_claude-haiku-5-5 와 같게)

출력: interim/photo_profiles/{photo,tags}.jsonl ({"item_id", "text"}), targets.json, cost.json
실행: PYTHONPATH=scripts .venv/bin/python scripts/photo_profiles.py [--variant photo|tags|both] [--limit N]
"""
import argparse
import base64
import csv
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

MODEL = "claude-haiku-5-5"
PRICE = {"in": 0.10, "out": 0.50}   # $/MTok
POOL = Path("interim/fit_pool.json")
PRODUCTS = Path("out/backend/products.csv")
OUT = Path("interim/photo_profiles")
PROFILE_VERSION = "v0_photo_spikeframe_haiku-5-5"

SYSTEM = {
    "photo": """Assume you are an expert in home interior and tableware product recommendation.
You are given information about a product, including its product photo, title, category, and catalog tags (style, material, color, finish).
Please help (i) fill in any missing background knowledge about the product, (ii) summarize the product's style and mood, and describe its material, color and form (shape, silhouette, proportions) as seen in the photo, and (iii) analyze what kind of interiors and customers the product would suit best by drawing on relevant evidence from the photo and tags.
Your response should be a coherent paragraph and should not exceed 150 words.""",
    "tags": """Assume you are an expert in home interior and tableware product recommendation.
You are given information about a product, including its title, category, and catalog tags (style, material, color, finish).
Please help (i) fill in any missing background knowledge about the product, (ii) summarize the product's style and mood, and describe its material, color and form (shape, silhouette, proportions), and (iii) analyze what kind of interiors and customers the product would suit best by drawing on relevant evidence from the title and tags.
Your response should be a coherent paragraph and should not exceed 150 words.""",
}


def load_rows():
    with PRODUCTS.open(encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def targets(rows):
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    ids = {t["anchor"] for t in pool} | {c["item_id"] for t in pool for c in t["candidates"]}
    cats = {t["target_cat"] for t in pool}
    ids |= {i for i, r in rows.items() if r["category"] in cats and r["recommendable"] == "true"}
    return sorted(ids)


def info_text(r):
    j = lambda v: ", ".join(v.split("|")) if v else "unknown"
    return (f"Title: {r['title'] or r['name']}\nCategory: {r['category']}\nStyle: {j(r['styles'])}\n"
            f"Material: {j(r['materials'])}\nColor: {j(r['color_names'] or r['color_bases'])}\nFinish: {j(r['finishes'])}")


def img_block(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["photo", "tags", "both"], default="both")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv(".env")  # 키는 출력하지 않는다
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    ids = targets(rows)[: a.limit]
    (OUT / "targets.json").write_text(json.dumps({"n": len(ids), "ids": ids, "model": MODEL,
                                                  "profileVersion": PROFILE_VERSION, "system": SYSTEM}, indent=1))
    cost_path = OUT / "cost.json"
    cost = json.loads(cost_path.read_text()) if cost_path.exists() else {}
    lock = threading.Lock()
    for variant in (["photo", "tags"] if a.variant == "both" else [a.variant]):
        out_path = OUT / f"{variant}.jsonl"
        done = {json.loads(l)["item_id"] for l in out_path.open()} if out_path.exists() else set()
        todo = [i for i in ids if i not in done]
        c = cost.setdefault(variant, {"in": 0, "out": 0, "n": 0, "fail": 0})
        print(f"[{variant}] 대상 {len(ids)}, 이미 {len(done)}, 남은 {len(todo)}", flush=True)

        def one(iid):
            content = [{"type": "text", "text": info_text(rows[iid])}]
            if variant == "photo":
                content.insert(0, img_block(f"images/{iid}.jpg"))
            for _ in range(3):
                try:
                    msg = client.messages.create(model=MODEL, max_tokens=600, system=SYSTEM[variant],
                                                 messages=[{"role": "user", "content": content}])
                    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
                    if text:
                        break
                except Exception as e:  # noqa: BLE001
                    print(f"  재시도 {iid}: {str(e)[:120]}", flush=True)
            else:
                with lock:
                    c["fail"] += 1
                return
            with lock:
                c["in"] += msg.usage.input_tokens
                c["out"] += msg.usage.output_tokens
                c["n"] += 1
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"item_id": iid, "text": text}, ensure_ascii=False) + "\n")
                if c["n"] % 200 == 0:
                    cost_path.write_text(json.dumps(cost, indent=1))
                    print(f"  ... {c['n']}", flush=True)

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
        cost_path.write_text(json.dumps(cost, indent=1))
        usd = c["in"] / 1e6 * PRICE["in"] + c["out"] / 1e6 * PRICE["out"]
        print(f"[{variant}] 완료 {c['n']} (실패 {c['fail']}), 토큰 입력 {c['in']:,} 출력 {c['out']:,} → ${usd:.3f}", flush=True)


if __name__ == "__main__":
    main()
