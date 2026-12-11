"""
공간 사진 분석 워커.

백엔드가 Redis Stream(room-analysis)에 넣은 작업을 꺼내서
  1. 시작 알림   POST /internal/room-analyses/{id}/processing
  2. 공간 사진(+ 분위기 사진)에서 스타일·색상·마감·소재 추출
     - 기본: Claude Haiku (상품 태깅과 같은 모델 → 공간 속성과 상품 속성을 같은 기준으로 비교)
     - 대체: 로컬 Qwen2.5-VL (--backend qwen, API 키가 없을 때)
     표준 값 목록은 상품 태깅(pilot_vision.py)과 같다
  3. 공간 사진의 CLIP 벡터 (상품 이미지 임베딩과 같은 모델, 로컬에서 계산)
     + 사진 속 가구마다 위치(box)를 잘라 만든 CLIP 벡터 (추구미 사진의 "+ 비슷한 상품")
  4. 결과 알림   POST /internal/room-analyses/{id}/result   (실패하면 /failure)
     /internal API는 X-Internal-Token 헤더가 필요하다 (.env 의 INTERIOR_INTERNAL_TOKEN = 백엔드와 같은 값)
  5. XACK (처리 완료 표시)
를 반복한다. DB에는 직접 쓰지 않는다 (상태 변경은 백엔드의 도메인 메서드로만).

워커가 도중에 죽으면, 다시 켰을 때 자기가 받아 두고 끝내지 못한 작업부터 처리한다.

준비:
    pip install redis anthropic python-dotenv
    interior-data/.env 에 ANTHROPIC_API_KEY (필요하면 ANTHROPIC_WORKSPACE_ID). 키는 출력하지 않는다
실행 (interior-data 폴더에서, 백엔드와 Redis가 떠 있는 상태):
    .venv/bin/python -u scripts/room_worker.py                 # Claude
    .venv/bin/python -u scripts/room_worker.py --backend qwen  # 로컬 Qwen
"""
import argparse
import base64
import io
import json
import os
import socket
import tempfile
import time
from pathlib import Path

import redis
import requests
from PIL import Image

from pilot_vision import COLORS, FINISHES, MATERIALS, STYLES, clean_list, parse_json

STREAM = "room-analysis"
GROUP = "workers"
DEFAULT_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"   # Qwen (make_room_eval_task.py 도 사용)
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"
PHOTO_MAX_SIDE = 768

# 사진 속 가구 종류 = 상품 카탈로그의 품목 이름 (백엔드가 같은 품목 후보와 이름으로 바로 비교한다)
# 가구뿐 아니라 카탈로그에 있는 패브릭·조명·소품도 찍는다 (사진 속 이불·쿠션·조명으로도 닮은 상품을 찾게)
FURNITURE_TYPES = [
    "Beds", "Nightstands", "Dressers", "Vanities", "Desks", "Desk Chairs", "Bookcases",
    "Tables", "Chairs", "Area Rugs", "Curtains", "Wall Art", "Wall Mirrors", "Floating Shelves",
    "Comforter Sets", "Throw Pillow Covers", "Throws",
    "Vases", "Wall Clocks", "Picture Frames",
]
# 소파·거실 테이블·TV장·1인 소파·조명은 카탈로그에 추천할 상품이 없어서 찍지 않는다 (찍어도 "닮은 상품 없음"만 나온다)
# 포인트 색은 유채색만 (백엔드 BeddingColorPolicy.CHROMATIC 과 같은 목록)
CHROMATIC_COLORS = {"Blue", "Green", "Pink", "Yellow", "Orange", "Red", "Purple"}
MAX_FURNITURE = 10

ROOM_PROMPT = f"""You are an interior designer. Look at this photo of a room (or an interior mood photo).
Describe the space using ONLY values from the given lists. Respond with JSON only, no other text.

Lists:
- style (pick 1 or 2, most fitting first): {STYLES}
- color (pick 2 or 3 dominant colors of the space: walls, floor, large furniture): {COLORS}
- finish (pick 0 to 2 dominant surface finishes): {FINISHES}
- material (pick 1 to 3 dominant materials): {MATERIALS}
- accent_color (pick 0 to 3 colors of SMALL items only: bedding, pillows, throws, curtains, rugs, decor.
  Only colors that clearly stand out from the walls and floor. Use [] if everything is neutral): {COLORS}
- furniture (0 to 10 visible items, largest first: furniture first, then textiles, lighting and decor). For each item:
  type: one of {FURNITURE_TYPES}. Use a type ONLY when the item really is that kind:
    Tables = dining/kitchen tables people sit or eat at (NOT low coffee tables).
    Bookcases = freestanding open shelving units and bookshelves. Floating Shelves = shelves mounted on a wall.
    Nightstands = small bedside tables or cabinets next to a bed.
    Comforter Sets = the comforter, duvet or bedspread covering a bed (box only the bedding, not the bed frame).
    Throw Pillow Covers = decorative cushions on a bed or sofa (one box around the group of cushions).
    Throws = a blanket draped over a sofa, chair or the end of a bed.
    Curtains = curtains or fabric/bamboo window blinds.
    Wall Art = framed posters or paintings on a wall. Picture Frames = small photo frames standing on furniture.
  SKIP entirely: rolling carts, trolleys, bar carts, kitchen islands, appliances, real plants, table or floor lamps,
  books, small clutter, baskets, radiators, built-in cabinets. When unsure, skip the item. A wrong type is worse than none.
  color, finish, material: from the lists above, describing THAT piece only
  box: [x0, y0, x1, y1] where the piece is in the photo, as fractions of width and height (0 to 1, top-left origin)

JSON format:
{{"style": [...], "color": [...], "finish": [...], "material": [...], "accent_color": [...],
 "furniture": [{{"type": "...", "color": [...], "finish": [...], "material": [...], "box": [0.1, 0.5, 0.8, 0.95]}}]}}"""


# 사용자가 "이 사진에서 ○○도 찾아 줘" 했을 때 (+ 로 안 찍힌 품목). 품목 이름은 카탈로그 이름 그대로 온다
CATEGORY_HINTS = {
    "Comforter Sets": "the comforter, duvet or bedspread covering the bed (only the bedding, not the bed frame)",
    "Duvet Cover Sets": "the duvet cover on the bed (only the bedding)",
    "Throw Pillow Covers": "the decorative cushions / throw pillows (one box around the group)",
    "Pillows": "the sleeping pillows on the bed",
    "Throws": "a throw blanket draped over a sofa, chair or bed",
    "Curtains": "curtains or window blinds",
    "Area Rugs": "the rug on the floor",
    "Wall Art": "framed art or posters on the wall",
    "Vases": "a vase",
}


def find_prompt(category):
    what = CATEGORY_HINTS.get(category, f"the {category.lower()}")
    return f"""Look at this interior photo and find {what}.
If it is clearly visible, answer with its location and look. If it is not in the photo, answer {{"found": false}}.
Use ONLY values from these lists for color, finish and material: color {COLORS} / finish {FINISHES} / material {MATERIALS}
Respond with JSON only:
{{"found": true, "box": [x0, y0, x1, y1], "color": [...], "finish": [...], "material": [...]}}
box is where it is in the photo, as fractions of width and height (0 to 1, top-left origin)."""


def clean_found(pred, category):
    """찾은 품목 하나 (못 찾았거나 위치가 틀렸으면 None)"""
    if not isinstance(pred, dict) or not pred.get("found"):
        return None
    box = clean_box(pred.get("box"))
    if box is None:
        return None
    return {
        "category": category,
        "colors": clean_list(pred.get("color"), COLORS),
        "finishes": clean_list(pred.get("finish"), FINISHES),
        "materials": with_metal_family(clean_list(pred.get("material"), MATERIALS)),
        "box": box,
        "source": "room",
    }


# 더 구체적인 금속 소재. 상품 태그는 대부분 Metal이라, 공간에 이것만 있으면 메탈 상품과 이어지지 않는다
# (방 꾸미기 공간 평가: 공간 소재 Stainless Steel → 메탈 침대에 반영 안 됨). 있으면 Metal도 같이 넣는다
METAL_FAMILY = {"Stainless Steel", "Steel", "Iron", "Aluminum", "Brass", "Copper"}


def with_metal_family(materials):
    if "Metal" in materials or "Metal" not in MATERIALS:
        return materials
    return materials + ["Metal"] if any(m in METAL_FAMILY for m in materials) else materials


def clean_box(raw):
    """[x0, y0, x1, y1] (0~1, 왼쪽 위가 원점). 범위를 살짝 넘으면 잘라 주고, 모양이 틀리면 버린다"""
    try:
        x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in raw)
    except (TypeError, ValueError):
        return None
    return [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)] if x0 < x1 and y0 < y1 else None


def clean_furniture(raw):
    out = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or item.get("type") not in FURNITURE_TYPES:
            continue
        out.append({
            "category": item["type"],
            "colors": clean_list(item.get("color"), COLORS),
            "finishes": clean_list(item.get("finish"), FINISHES),
            "materials": with_metal_family(clean_list(item.get("material"), MATERIALS)),
            "box": clean_box(item.get("box")),
        })
    return out[:MAX_FURNITURE]


def clean_room(pred):
    return {
        "styles": clean_list(pred.get("style"), STYLES),
        "colors": clean_list(pred.get("color"), COLORS),
        "finishes": clean_list(pred.get("finish"), FINISHES),
        "materials": with_metal_family(clean_list(pred.get("material"), MATERIALS)),
        "accentColors": [c for c in clean_list(pred.get("accent_color"), COLORS) if c in CHROMATIC_COLORS],
        "furniture": clean_furniture(pred.get("furniture")),
    }


def checked(profile, text):
    if not profile["styles"] and not profile["colors"]:
        raise ValueError(f"모델 응답을 해석할 수 없습니다: {text[:200]}")
    return profile


def merge_profiles(room, mood):
    """
    공간 사진은 '지금 있는 것', 분위기 사진은 '원하는 느낌'.
    분위기 사진을 일부러 올렸다는 건 그쪽으로 기울길 원한다는 뜻이라, 모든 항목에서 분위기를 앞에 두고
    공간 사진의 값도 일부 남긴다 (지금 방과 동떨어지지 않게).

    이전 규칙은 색·마감·소재에서 공간 사진을 앞에 둔 뒤 개수를 잘랐다. 흰 방 + 테라코타·세이지 분위기 사진을
    올리면 색 3칸이 모두 방의 White·Beige·Brown으로 채워져 분위기 색이 전부 빠졌다.
    """
    if mood is None:
        return {**room, "furniture": with_source(room.get("furniture", []), "room")}

    def merged(first, first_n, second, second_n, limit):
        out = []
        for v in first[:first_n] + second[:second_n] + first[first_n:] + second[second_n:]:
            if v not in out:
                out.append(v)
        return out[:limit]

    return {
        "styles": merged(mood["styles"], 2, room["styles"], 1, 2),
        "colors": merged(mood["colors"], 2, room["colors"], 2, 4),
        "finishes": merged(mood["finishes"], 1, room["finishes"], 1, 2),
        "materials": with_metal_family(merged(mood["materials"], 2, room["materials"], 1, 3)),
        "accentColors": merged(mood.get("accentColors", []), 3, room.get("accentColors", []), 1, 3),
        "furniture": merged_furniture(with_source(mood.get("furniture", []), "mood"),
                                      with_source(room.get("furniture", []), "room")),
    }


def with_source(pieces, source):
    """가구가 어느 사진에서 나왔는지 (room: 지금 방, mood: 분위기 사진). 위치(box)는 그 사진 기준이라
    화면이 다른 사진 위에 그리거나 "우리 방에 있는 가구"로 잘못 보여 주지 않게 한다"""
    return [{**p, "source": source} for p in pieces]


def merged_furniture(mood_pieces, room_pieces):
    """
    두 사진의 가구를 모두 남긴다 (같은 품목이 양쪽에 있어도). 어느 쪽을 따를지는 사용자가 결과 화면에서 고른다:
    "추구미에서 무엇을 가져올까요?"에서 고른 품목은 분위기 사진의 가구를, 나머지는 지금 방의 가구를 기준으로 찾는다.
    이전에는 같은 품목이면 분위기 사진 것만 남겨서, 내 방 침대가 결과에서 사라졌다.
    가구마다 source(room/mood)가 붙어 있어 섞이지 않는다. 사진마다 최대 MAX_FURNITURE개, 지금 방 가구가 앞에 온다
    (가구를 잘라낸 벡터는 합치기 전에 각 사진에서 만들어 붙여 두므로 섞이지 않는다. 추구미 사진은 한 장씩 따로 분석한다)
    """
    return room_pieces[:MAX_FURNITURE] + mood_pieces[:MAX_FURNITURE]


# 공간 사진 벡터에서 분위기 사진의 비중 (나머지는 지금 방). 분위기 쪽으로 기울인다
MOOD_IMAGE_WEIGHT = 0.65


def shrink_to_jpeg(photo_path):
    """큰 사진은 줄여서 넘긴다 (속도, 메모리, API 토큰)"""
    img = Image.open(photo_path).convert("RGB")
    img.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


class ClipEmbedder:
    """상품 이미지 임베딩(embed_images.py)과 같은 모델이어야 백엔드에서 바로 비교할 수 있다"""

    def __init__(self):
        import open_clip
        import torch

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-16", pretrained="laion2b_s34b_b88k")
        self.model = self.model.to(self.device).eval()

    def embed(self, photo_path):
        """공간 사진의 CLIP 벡터 (길이 1로 정규화, 512차원)"""
        return self.embed_image(Image.open(photo_path).convert("RGB"))

    def embed_image(self, image):
        """이미 연 사진(PIL)의 CLIP 벡터. 가구를 잘라낸 사진에도 쓴다"""
        img = self.preprocess(image).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            v = self.model.encode_image(img)
            v = v / v.norm(dim=-1, keepdim=True)
        return v.cpu().float().numpy()[0]


# 가구를 잘라낼 때 박스 둘레에 더하는 여유 (박스 크기 대비). 모델이 박스를 조금 좁게 잡는 경우가 있어 가장자리가 잘리지 않게
CROP_PADDING = 0.04
# 이보다 작게 잘리는 가구는 벡터를 만들지 않는다 (먼 곳의 작은 소품은 사진 비교가 의미 없음)
MIN_CROP_SIDE = 48


def crop_piece(image, box):
    """box [x0, y0, x1, y1] (0~1) 부분을 잘라낸다. 너무 작으면 None"""
    w, h = image.size
    x0, y0, x1, y1 = box
    pad_x, pad_y = (x1 - x0) * CROP_PADDING, (y1 - y0) * CROP_PADDING
    left, top = max(0.0, x0 - pad_x) * w, max(0.0, y0 - pad_y) * h
    right, bottom = min(1.0, x1 + pad_x) * w, min(1.0, y1 + pad_y) * h
    if right - left < MIN_CROP_SIDE or bottom - top < MIN_CROP_SIDE:
        return None
    return image.crop((round(left), round(top), round(right), round(bottom)))


def attach_piece_embeddings(pieces, photo_path, clip):
    """
    가구마다 그 위치를 잘라 CLIP 벡터를 붙인다 (추구미 사진의 "+ 비슷한 상품": 백엔드가 상품 사진과 비교).
    박스는 그 가구가 나온 사진 기준이라, 분위기 사진의 가구는 분위기 사진에서 잘라야 한다 (합치기 전에 붙이는 이유)
    """
    if clip is None or not pieces:
        return pieces
    image = Image.open(photo_path).convert("RGB")
    for piece in pieces:
        crop = crop_piece(image, piece["box"]) if piece.get("box") else None
        if crop is not None:
            piece["embedding"] = [round(float(x), 6) for x in clip.embed_image(crop)]
    return pieces


def without_vectors(profile):
    """로그에 찍을 때 벡터는 뺀다 (가구마다 512개라 읽을 수 없게 길어짐)"""
    out = {k: v for k, v in profile.items() if k != "embedding"}
    if "furniture" in out:
        out["furniture"] = [
            {**{k: v for k, v in p.items() if k != "embedding"}, **({"벡터": True} if "embedding" in p else {})}
            for p in out["furniture"]
        ]
    return out


class RoomAnalyzer:
    """로컬 Qwen2.5-VL (API 키가 없을 때의 대체, make_room_eval_task.py 에서도 사용)"""

    def __init__(self, model_name, with_clip=True):
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        print(f"모델 로딩: {model_name}")
        self.name = model_name
        self.model, self.processor = load(model_name)
        self.config = load_config(model_name)
        self.clip = ClipEmbedder() if with_clip else None

    def embed(self, photo_path):
        return self.clip.embed(photo_path)

    def analyze(self, photo_path):
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
            tmp.write(shrink_to_jpeg(photo_path))
            tmp.flush()
            prompt = apply_chat_template(self.processor, self.config, ROOM_PROMPT, num_images=1)
            out = generate(self.model, self.processor, prompt, [tmp.name], max_tokens=300, verbose=False)
        text = out.text if hasattr(out, "text") else out
        return checked(clean_room(parse_json(text)), text)

    def locate(self, photo_path, category):
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
            tmp.write(shrink_to_jpeg(photo_path))
            tmp.flush()
            prompt = apply_chat_template(self.processor, self.config, find_prompt(category), num_images=1)
            out = generate(self.model, self.processor, prompt, [tmp.name], max_tokens=200, verbose=False)
        text = out.text if hasattr(out, "text") else out
        return clean_found(parse_json(text), category)


class ClaudeRoomAnalyzer:
    """Claude (상품 태깅과 같은 모델). 사진 한 장에 한 번 호출, 몇 초면 끝난다"""

    def __init__(self, model_name, with_clip=True):
        from anthropic import Anthropic
        from dotenv import load_dotenv

        load_dotenv()  # interior-data/.env (키는 출력하지 않음)
        workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        self.client = Anthropic(default_headers={"anthropic-workspace-id": workspace} if workspace else None)
        self.name = model_name
        self.clip = ClipEmbedder() if with_clip else None

    def embed(self, photo_path):
        return self.clip.embed(photo_path)

    def analyze(self, photo_path):
        b64 = base64.standard_b64encode(shrink_to_jpeg(photo_path)).decode()
        last_error = None
        # JSON이 깨져 오면 한 번 더 시도한다 (가구 목록까지 답하느라 응답이 길어진 뒤로 가끔 생김)
        for attempt in (1, 2):
            msg = self.client.messages.create(
                model=self.name,
                # 생각 과정(thinking)에 토큰을 쓰고도 가구 목록까지 답이 잘리지 않게 (1024에서는 잘렸다)
                max_tokens=2048,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                        {"type": "text", "text": ROOM_PROMPT},
                    ],
                }],
            )
            # 답 앞에 생각 과정(thinking) 블록이 올 수 있어서 텍스트 블록만 모은다
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            if msg.stop_reason == "max_tokens":
                last_error = ValueError("모델 응답이 길이 제한에서 잘렸습니다")
            else:
                try:
                    return checked(clean_room(parse_json(text)), text)
                except ValueError as e:
                    last_error = e
            print(f"  응답 해석 실패 ({attempt}/2): {last_error} | 앞: {text[:120]!r} … 끝: {text[-120:]!r}")
        raise last_error

    def locate(self, photo_path, category):
        b64 = base64.standard_b64encode(shrink_to_jpeg(photo_path)).decode()
        msg = self.client.messages.create(
            model=self.name,
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": find_prompt(category)},
                ],
            }],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        try:
            return clean_found(parse_json(text), category)
        except ValueError:
            print(f"  찾기 응답 해석 실패: {text[:120]!r}")
            return None


def find_photo(photo_dir, analysis_id, stem):
    matches = sorted((photo_dir / analysis_id).glob(f"{stem}.*"))
    return matches[0] if matches else None


def internal_headers():
    """백엔드 /internal API는 X-Internal-Token 이 맞아야 받는다 (값은 .env 의 INTERIOR_INTERNAL_TOKEN, 출력하지 않음)"""
    token = os.environ.get("INTERIOR_INTERNAL_TOKEN", "")
    return {"X-Internal-Token": token} if token else {}


def notify(api, analysis_id, action, body=None):
    url = f"{api}/internal/room-analyses/{analysis_id}/{action}"
    resp = requests.post(url, json=body, headers=internal_headers(), timeout=10)
    # 409: 이미 그 상태로 바뀐 경우 (재시도 중 중복 알림) → 무시하고 진행
    if resp.status_code not in (204, 409):
        raise RuntimeError(f"{action} 알림 실패: {resp.status_code} {resp.text[:200]}")
    return resp.status_code


def handle(job_id, analysis_id, args, analyzer):
    started = time.time()
    try:
        notify(args.api, analysis_id, "processing")
        room_photo = find_photo(args.photo_dir, analysis_id, "room")
        if room_photo is None:
            raise FileNotFoundError(f"공간 사진이 없습니다: {args.photo_dir / analysis_id}")
        mood_photo = find_photo(args.photo_dir, analysis_id, "mood")

        room = analyzer.analyze(room_photo)
        attach_piece_embeddings(room["furniture"], room_photo, analyzer.clip)
        mood = analyzer.analyze(mood_photo) if mood_photo else None
        if mood:
            attach_piece_embeddings(mood["furniture"], mood_photo, analyzer.clip)
        profile = merge_profiles(room, mood)
        print(f"  공간 사진: {json.dumps(without_vectors(room), ensure_ascii=False)}")
        if mood:
            print(f"  분위기 사진: {json.dumps(without_vectors(mood), ensure_ascii=False)}")

        # 공간 사진 벡터. 분위기 사진이 있으면 분위기 쪽으로 기울인 가중 평균 방향 (지금 공간 35% + 원하는 느낌 65%)
        if analyzer.clip is not None:
            vec = analyzer.embed(room_photo)
            if mood_photo:
                vec = (1 - MOOD_IMAGE_WEIGHT) * vec + MOOD_IMAGE_WEIGHT * analyzer.embed(mood_photo)
            vec = vec / max(float((vec ** 2).sum()) ** 0.5, 1e-12)
            profile["embedding"] = [round(float(x), 6) for x in vec]

        notify(args.api, analysis_id, "result", profile)
        print(f"  완료 {analysis_id} ({time.time() - started:.1f}초) {json.dumps(without_vectors(profile), ensure_ascii=False)}"
              + (" + 이미지 벡터" if "embedding" in profile else ""))
    except Exception as e:
        print(f"  실패 {analysis_id}: {e}")
        try:
            notify(args.api, analysis_id, "failure", {"reason": str(e)[:450]})
        except Exception as notify_error:
            # 백엔드에 알리지도 못했으면 ACK하지 않고 남겨 둔다 (다시 켰을 때 재처리)
            print(f"  실패 알림도 못 보냄, 작업을 큐에 남겨 둡니다: {notify_error}")
            return False
    return True


def handle_find(analysis_id, category, args, analyzer):
    """사진에서 품목 하나를 더 찾는다. 찾으면 잘라낸 벡터와 함께 /found 로 알리고, 못 찾으면 알리지 않는다
    (화면은 잠시 기다렸다가 "사진에서 못 찾았어요"로 바꾼다). @return 큐에서 지워도 되면 True"""
    started = time.time()
    try:
        photo = find_photo(args.photo_dir, analysis_id, "room")
        if photo is None:
            print(f"  찾기: 사진이 없습니다 {analysis_id}")
            return True
        piece = analyzer.locate(photo, category)
        if piece is None:
            print(f"  찾기: {category} 없음 ({time.time() - started:.1f}초)")
            missed(args.api, analysis_id, category)
            return True
        attach_piece_embeddings([piece], photo, analyzer.clip)
        url = f"{args.api}/internal/room-analyses/{analysis_id}/found"
        resp = requests.post(url, json=piece, headers=internal_headers(), timeout=10)
        if resp.status_code >= 500:
            raise RuntimeError(f"found 알림 실패: {resp.status_code}")
        print(f"  찾기: {category} {piece['box']} → {resp.status_code} ({time.time() - started:.1f}초)")
        return True
    except Exception as e:
        print(f"  찾기 실패 {analysis_id} {category}: {e}")
        missed(args.api, analysis_id, category)
        return True  # 찾기는 다시 시도하지 않는다 (사용자가 다시 누르면 된다)


def missed(api, analysis_id, category):
    """못 찾았다고 알린다 (화면이 30초를 기다리지 않고 바로 "못 찾았어요"를 보여 주게). 알림 실패는 무시"""
    try:
        requests.post(f"{api}/internal/room-analyses/{analysis_id}/find-missed", json={"category": category},
                      headers=internal_headers(), timeout=10)
    except Exception as e:
        print(f"  못 찾음 알림 실패: {e}")


BLOCK_MS = 5000   # 새 작업을 기다리는 시간 (XREADGROUP block)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--redis-host", default="localhost")
    parser.add_argument("--redis-port", type=int, default=6380)
    parser.add_argument("--api", default="http://localhost:8080")
    parser.add_argument("--photo-dir", type=Path, default=Path("room-photos"),
                        help="백엔드의 INTERIOR_PHOTO_DIR과 같은 폴더")
    parser.add_argument("--backend", choices=["claude", "qwen"], default="claude")
    parser.add_argument("--model", default=None,
                        help=f"claude 기본: {DEFAULT_CLAUDE_MODEL} / qwen 기본: {DEFAULT_MODEL}")
    args = parser.parse_args()
    args.photo_dir = args.photo_dir.expanduser().resolve()
    from dotenv import load_dotenv
    load_dotenv()  # INTERIOR_INTERNAL_TOKEN, ANTHROPIC_API_KEY (값은 출력하지 않음)
    if not os.environ.get("INTERIOR_INTERNAL_TOKEN"):
        print("경고: INTERIOR_INTERNAL_TOKEN 이 없어 백엔드가 결과 알림을 거절할 수 있습니다 (interior-data/.env)")

    # 읽기 제한 시간(socket_timeout)은 XREADGROUP 의 block(5초)보다 넉넉히 길어야 한다.
    # 짧거나 라이브러리 기본값에 맡기면 새 작업을 기다리는 동안 TimeoutError 로 워커가 죽는다.
    r = redis.Redis(host=args.redis_host, port=args.redis_port, decode_responses=True,
                    socket_timeout=BLOCK_MS / 1000 + 25, socket_connect_timeout=5,
                    socket_keepalive=True, health_check_interval=30)
    try:
        # id="0": 그룹이 처음 만들어질 때 이미 쌓여 있던 작업도 처리 대상에 포함
        r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except redis.ResponseError as e:
        if "BUSYGROUP" not in str(e):
            raise

    consumer = f"{socket.gethostname()}-worker"
    if args.backend == "claude":
        analyzer = ClaudeRoomAnalyzer(args.model or DEFAULT_CLAUDE_MODEL)
    else:
        analyzer = RoomAnalyzer(args.model or DEFAULT_MODEL)
    print(f"대기 중: 모델={analyzer.name}, stream={STREAM}, group={GROUP}, consumer={consumer}, "
          f"사진 폴더={args.photo_dir}")

    # 처음엔 내가 받아 두고 끝내지 못한 작업("0")부터, 다 비우면 새 작업(">")을 기다린다
    read_from = "0"
    while True:
        try:
            resp = r.xreadgroup(GROUP, consumer, {STREAM: read_from}, count=1, block=BLOCK_MS)
        except (redis.TimeoutError, redis.ConnectionError) as e:
            # Redis 가 잠깐 멈추거나 연결이 끊겨도 워커는 살아서 다시 붙는다 (받아 두고 못 끝낸 작업부터)
            print(f"Redis 연결 문제, 3초 뒤 다시 시도: {type(e).__name__}: {e}", flush=True)
            read_from = "0"
            time.sleep(3)
            continue
        entries = resp[0][1] if resp else []
        if not entries:
            read_from = ">"
            continue
        for job_id, fields in entries:
            analysis_id = fields.get("analysisId")
            find = fields.get("find")
            print(f"작업 {job_id}: {analysis_id}" + (f" (찾기: {find})" if find else ""))
            if analysis_id and find:
                handle_find(analysis_id, find, args, analyzer)
                r.xack(STREAM, GROUP, job_id)
            elif analysis_id and handle(job_id, analysis_id, args, analyzer):
                r.xack(STREAM, GROUP, job_id)
            elif not analysis_id:
                r.xack(STREAM, GROUP, job_id)  # 형식이 잘못된 작업은 버린다
            else:
                # 백엔드가 응답하지 않는 경우: 잠시 쉬었다가 같은 작업을 다시 시도한다.
                # 이 작업은 ACK 하지 않아 "받았지만 못 끝낸 작업"으로 남으므로, 새 작업(">")이 아니라 "0" 부터 다시 읽어야
                # 다시 받는다 (전에는 ">" 로 계속 읽어서 워커를 껐다 켤 때까지 이 작업이 멈춰 있었다)
                read_from = "0"
                time.sleep(5)


if __name__ == "__main__":
    main()
