"""
원하는 스타일 + 목록 평가 과제(make_moodfit_task.py)에 Claude 로 라벨을 매긴다 (대리 라벨).

한 과제 = 지금 공간 사진 1장 + 원하는 스타일 사진에서 잘라낸 가구 1장 + 후보 상품 사진들.
후보마다 두 가지를 따로 묻는다
  similar: 잘라낸 가구와 닮았나 (2 = 닮음, 1 = 애매, 0 = 아님)  → 원래 이 목록의 목적
  fit:     지금 공간에 두면 어울리나 (2 = 잘 어울림, 1 = 무난, 0 = 안 어울림) → 이번에 더한 보조 점수의 목적
사람 라벨이 아니라 Claude 판단이라는 점을 결과에 적는다.

유료 API 를 쓰므로 실행 전에 과제 수·예상 비용을 보여 주고 yes 를 입력해야 시작한다.
이미 매긴 과제는 건너뛴다 (중간에 멈춰도 이어서 할 수 있다).

출력: interim/moodfit/labels_claude.json ({"과제|상품": {"similar": n, "fit": n}}) + 사용 토큰
실행: PYTHONPATH=scripts .venv/bin/python scripts/label_moodfit_claude.py
"""
import base64
import io
import json
import os
import re
from pathlib import Path

import requests
from PIL import Image

from make_moodfit_task import OUT_DIR, POOL_FILE

MODEL = "claude-opus-5-5"
OUT = OUT_DIR / "labels_claude.json"
IMAGE_CACHE = Path("images")
PRICE = {"in": 4.0, "out": 20.0}   # $/MTok (Opus 5.5)
EST_IN_PER_IMAGE = 450             # 512px 사진 한 장 대략 입력 토큰
EST_OUT_PER_TASK = 400

GUIDE = """You are judging products for a home furnishing shopping service.
Image R is the user's CURRENT ROOM. Image M is a piece of furniture ({cat}) cropped from a STYLE photo the user likes.
The user tapped that piece to find similar products for their room. Images 1-{n} are candidate products ({cat}).

For each candidate give two separate scores:
- "similar": does it look like piece M (shape/form, style, material, color)? 2 = similar, 1 = borderline, 0 = not similar.
- "fit": would it look good in the CURRENT ROOM R, with the furniture and colors already there? 2 = fits well, 1 = acceptable, 0 = clashes.
Judge the two independently: a product can be very similar to M but clash with R, or the other way round.
Ignore price, brand and size. Respond with JSON only:
{{"1": {{"similar": s, "fit": f}}, "2": {{"similar": s, "fit": f}}, ...}}"""


def to_block(im):
    im = im.convert("RGB")
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def crop(path, box):
    im = Image.open(path)
    if not box or len(box) != 4 or not (box[0] < box[2] and box[1] < box[3]):
        return im
    w, h = im.size
    pad = 0.04
    x0, y0, x1, y1 = (max(0, box[0] - pad) * w, max(0, box[1] - pad) * h, min(1, box[2] + pad) * w, min(1, box[3] + pad) * h)
    return im.crop((int(x0), int(y0), int(x1), int(y1)))


def product_image(item_id, url):
    """interior-data/images 에 있으면 그것을, 없으면 내려받아 같은 곳에 둔다"""
    path = IMAGE_CACHE / f"{item_id}.jpg"
    if not path.exists():
        if not url:
            return None
        res = requests.get(url, timeout=30)
        res.raise_for_status()
        IMAGE_CACHE.mkdir(exist_ok=True)
        path.write_bytes(res.content)
    return Image.open(path)


def main():
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv()  # 키는 출력하지 않는다

    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))["tasks"]
    labels = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [t for t in pool if not all(f"{t['task']}|{c['item_id']}" in labels for c in t["candidates"])]
    if not todo:
        print("모든 과제에 라벨이 있어요")
        return
    images = sum(len(t["candidates"]) + 2 for t in todo)
    est = (images * EST_IN_PER_IMAGE) / 1e6 * PRICE["in"] + len(todo) * EST_OUT_PER_TASK / 1e6 * PRICE["out"]
    print(f"라벨 매길 과제 {len(todo)}개 (사진 {images}장), 모델 {MODEL}, 예상 비용 약 ${est:.2f}")
    if input("진행할까요? yes 를 입력하세요: ").strip().lower() != "yes":
        print("취소했어요")
        return

    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    client = Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)
    tin = tout = 0
    for n, t in enumerate(todo, 1):
        cands = t["candidates"]
        content = [{"type": "text", "text": "Image R (current room):"}, to_block(Image.open(t["room_photo"])),
                   {"type": "text", "text": "Image M (piece from the style photo):"}, to_block(crop(t["mood_photo"], t["mood_box"]))]
        shown = []
        for c in cands:
            try:
                im = product_image(c["item_id"], c.get("image_url"))
            except requests.RequestException:
                im = None
            if im is None:
                print(f"  사진 없음, 뺌: {c['item_id']}")
                continue
            shown.append(c)
            content += [{"type": "text", "text": f"Image {len(shown)}:"}, to_block(im)]
        content.append({"type": "text", "text": GUIDE.format(cat=t["category"], n=len(shown))})
        msg = client.messages.create(model=MODEL, max_tokens=4000, messages=[{"role": "user", "content": content}])
        tin += msg.usage.input_tokens
        tout += msg.usage.output_tokens
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        scores = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        for k, c in enumerate(shown, 1):
            s = scores.get(str(k)) or {}
            labels[f"{t['task']}|{c['item_id']}"] = {"similar": int(s.get("similar", 0)), "fit": int(s.get("fit", 0))}
        OUT.write_text(json.dumps(labels, ensure_ascii=False, indent=1))
        print(f"{n}/{len(todo)} {t['task'][:60]}")
    cost = tin / 1e6 * PRICE["in"] + tout / 1e6 * PRICE["out"]
    print(f"토큰 입력 {tin:,} 출력 {tout:,} → 약 ${cost:.2f} (Claude 대리 라벨)")


if __name__ == "__main__":
    main()
