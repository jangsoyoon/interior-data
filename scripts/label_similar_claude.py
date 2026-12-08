"""
중간 평가 ② 책상·책상 의자·침대 「비슷한 상품」 라벨을 Claude 로 매긴다 (STL 에 없는 품목).

과제: interim/v4eval/similar_pool.json (make_similar_task.py, 기준 상품 7개씩 × 후보 10개)
판단 기준은 사람용 화면(similar_label_tool.html)의 안내문과 같다. 2 = 비슷함, 1 = 애매, 0 = 안 비슷함
사람 라벨이 아니라 Claude 판단(대리 라벨)이라는 점을 결과에 적는다.

출력: interim/v4eval/similar_labels_claude.json ({"기준|후보": 점수}) + 사용 토큰
실행: PYTHONPATH=scripts .venv/bin/python scripts/label_similar_claude.py
"""
import base64
import io
import json
import os
import re
from pathlib import Path

from PIL import Image

MODEL = "claude-opus-5-5"
POOL = Path("interim/v4eval/similar_pool.json")
OUT = Path("interim/v4eval/similar_labels_claude.json")
PRICE = {"in": 4.0, "out": 20.0}   # $/MTok (Opus 5.5)

GUIDE = """You are judging product similarity for a furniture shopping service.
Image 0 is the ANCHOR product ({cat}). Images 1-10 are candidate products of the same category.
For each candidate, judge whether it is a similar product: "a product a shopper looking at the anchor might buy instead".
Consider shape/form, style, material and color together. Ignore price, brand and size.
Score each candidate: 2 = similar, 1 = borderline, 0 = not similar.
Respond with JSON only: {{"1": score, "2": score, ..., "10": score}}"""


def img_block(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def main():
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv()  # 키는 출력하지 않는다
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    labels = json.loads(OUT.read_text()) if OUT.exists() else {}
    tin = tout = 0
    for n, t in enumerate(pool, 1):
        if all(f"{t['anchor']}|{c}" in labels for c in t["candidates"]):
            continue
        content = [{"type": "text", "text": "Image 0 (anchor):"}, img_block(f"images/{t['anchor']}.jpg")]
        for k, c in enumerate(t["candidates"], 1):
            content += [{"type": "text", "text": f"Image {k}:"}, img_block(f"images/{c}.jpg")]
        content.append({"type": "text", "text": GUIDE.format(cat=t["cat"])})
        msg = client.messages.create(model=MODEL, max_tokens=8000, messages=[{"role": "user", "content": content}])
        tin += msg.usage.input_tokens
        tout += msg.usage.output_tokens
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        scores = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        for k, c in enumerate(t["candidates"], 1):
            labels[f"{t['anchor']}|{c}"] = int(scores[str(k)])
        OUT.write_text(json.dumps(labels, indent=1))
        print(f"{n}/{len(pool)} {t['cat']:<12} " + " ".join(str(scores[str(k)]) for k in range(1, 11)))
    cost = tin / 1e6 * PRICE["in"] + tout / 1e6 * PRICE["out"]
    print(f"토큰 입력 {tin:,} 출력 {tout:,} → 약 ${cost:.2f}")


if __name__ == "__main__":
    main()
