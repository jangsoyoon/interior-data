"""
한국 쇼핑몰 스타일 사진에서도 "사진 글 → 투영"이 통하는지 보는 시험 (다이닝).

질문: 아마존 흰 배경 사진으로 학습한 사진 글 투영기(out/spike/interior_dining_v3_photo_projector)가
      연출 컷·한글 문구가 들어간 상세페이지형 사진에서도 같은 자리(벡터)를 주는가.
사진: 실제 쇼핑몰 사진은 쓰지 않는다 (권리 문제). FLUX 로 글만 보고 새로 생성한 가상 상품 30개.
      같은 상품 설명 하나로 스타일만 바꾼다.

  white_a  흰 배경 제품 컷 (아마존과 같은 형식, 기준)
  white_b  white_a 와 같은 프롬프트, 다른 seed (같은 스타일에서 나오는 흔들림 = 비교 기준선)
  scene    한국 아파트 다이닝 공간 연출 컷
  detail   scene 사진 위에 한글 상세페이지 문구를 얹은 것 (한글 글자의 영향만 따로 본다)

하위 명령 (interior-data 폴더에서)
  images   FLUX 로 사진 생성 (맥, kg2page 가상환경: diffusers 필요)
             ../kg2page/.venv/bin/python scripts/kr_style_test.py images
  detail   scene 사진에 한글 문구 얹기 (PIL, 맥 글꼴)
             .venv/bin/python scripts/kr_style_test.py detail
  profile  사진 글 생성 (Claude Haiku, 비용 약 $0.1). 투영기 학습 글과 같은 프롬프트·원재료 글 형식
             PYTHONPATH=scripts .venv/bin/python scripts/kr_style_test.py profile
  project  SimCSE 인코더 + photo_proj.npz 로 64차원 벡터
             .venv/bin/python scripts/kr_style_test.py project
  eval     벡터 비교 (numpy 만) → interim/kr_style/report.txt
             .venv/bin/python scripts/kr_style_test.py eval

출력 폴더: interim/kr_style/ (images/, profiles_<style>.jsonl, vec_<style>.f32, report.txt)
이 사진들은 시험용 가상 상품이다. 서비스 화면에 실제 상품처럼 올리지 않는다.
"""
import argparse
import csv
import json
import os
import random
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("interim/kr_style")
IMG = OUT / "images"
KG_DIR = Path("out/interior_v3_dining/raw")
TEXT_DIR = Path("out/spike/interior_dining_v3_text")
PROJ_DIR = Path("out/spike/interior_dining_v3_photo_projector")
LEARNED_DIR = Path("out/spike/interior_dining_v3")
PRODUCTS = Path("out/backend/products.csv")
MODEL = "claude-haiku-5-5"
PRICE = {"in": 0.10, "out": 0.50}
STYLES = ("white_a", "white_b", "scene", "detail")
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
PAIRS = [("Tables", "Chairs"), ("Chairs", "Tables"), ("Dinnerware", "Flatware Sets"), ("Dinnerware", "Place Mats"),
         ("Flatware Sets", "Dinnerware"), ("Place Mats", "Dinnerware")]

# 가상 상품 30개 (품목 5종 × 6). 속성 이름은 지식그래프(interior_v3_dining) 값 그대로 쓴다.
#   desc: 이미지 생성용 영어 설명, ko: 상세페이지형 문구 (제목, 부제)
P = lambda pid, cat, name, style, color, finish, mat, price, desc, ko: dict(
    id=pid, category=cat, name=name, styles=style, colors=color, finishes=finish, materials=mat, price=price,
    desc=desc, ko=ko)
ITEMS = [
    P("kr-t1", "Tables", "Round Solid Oak Pedestal Dining Table", ["Minimalist"], ["Natural Wood"], ["Light Wood"], ["Wood"], "Mid-Range",
      "a round solid oak dining table with a single pedestal base, light natural wood, matte", ("내추럴 원목 원형 식탁", "4인용 · 오크 원목 · 무광 마감")),
    P("kr-t2", "Tables", "Walnut Rectangular 6-Seater Dining Table", ["Mid-Century Modern"], ["Walnut"], ["Dark Wood"], ["Wood"], "Premium",
      "a rectangular walnut dining table for six with slim tapered legs, dark wood grain", ("월넛 6인 식탁", "미드센추리 · 원목 다리")),
    P("kr-t3", "Tables", "White Ceramic Top Extendable Dining Table", ["Modern"], ["White"], ["Glossy"], ["Ceramic", "Metal"], "Premium",
      "a modern extendable dining table with a glossy white ceramic top and thin black metal legs", ("세라믹 확장형 식탁", "화이트 세라믹 상판 · 4~6인")),
    P("kr-t4", "Tables", "Rustic Pine Farmhouse Dining Table", ["Farmhouse"], ["Brown"], ["Distressed"], ["Wood"], "Budget",
      "a rustic farmhouse dining table in distressed brown pine with thick turned legs", ("빈티지 원목 식탁", "러스틱 파인 · 4인용")),
    P("kr-t5", "Tables", "Black Steel Frame Industrial Dining Table", ["Industrial"], ["Black", "Brown"], ["Matte"], ["Metal", "Wood"], "Mid-Range",
      "an industrial dining table with a dark wood plank top on a matte black steel frame", ("인더스트리얼 철제 식탁", "블랙 스틸 · 원목 상판")),
    P("kr-t6", "Tables", "Small Round White Cafe Table", ["Contemporary"], ["White"], ["Matte"], ["Wood", "Metal"], "Budget",
      "a small round white cafe-style table for two with a slim gold metal base", ("2인 원형 카페 테이블", "화이트 · 골드 다리")),
    P("kr-c1", "Chairs", "Oak Wishbone Dining Chair", ["Mid-Century Modern"], ["Natural Wood"], ["Light Wood"], ["Wood", "Natural Fiber"], "Premium",
      "a light oak wishbone dining chair with a woven paper cord seat", ("위시본 원목 의자", "오크 · 페이퍼코드 좌판")),
    P("kr-c2", "Chairs", "Beige Boucle Upholstered Dining Chair", ["Contemporary"], ["Beige"], ["Matte"], ["Fabric", "Metal"], "Mid-Range",
      "a rounded dining chair upholstered in cream beige boucle fabric with thin black legs", ("부클레 패브릭 의자", "베이지 · 라운드 등받이")),
    P("kr-c3", "Chairs", "Black Metal Industrial Cafe Chair", ["Industrial"], ["Black"], ["Matte"], ["Metal"], "Budget",
      "a matte black metal industrial cafe chair with a curved backrest", ("철제 카페 의자", "블랙 · 스태킹 가능")),
    P("kr-c4", "Chairs", "Walnut Spindle Back Dining Chair", ["Traditional"], ["Walnut"], ["Dark Wood"], ["Wood"], "Mid-Range",
      "a walnut dining chair with a spindle back and a solid wood seat", ("월넛 스핀들 의자", "원목 · 클래식")),
    P("kr-c5", "Chairs", "White Molded Plastic Dining Chair", ["Modern"], ["White"], ["Glossy"], ["Plastic", "Wood"], "Budget",
      "a white molded plastic dining chair on light wood dowel legs", ("화이트 플라스틱 의자", "모던 · 원목 다리")),
    P("kr-c6", "Chairs", "Green Velvet Dining Chair", ["Art Deco"], ["Green"], ["Matte"], ["Fabric", "Metal"], "Premium",
      "an art deco dining chair in deep green velvet with brass-tipped legs", ("그린 벨벳 의자", "아르데코 · 골드 포인트")),
    P("kr-d1", "Dinnerware", "Matte White Stoneware Dinnerware Set", ["Minimalist"], ["White"], ["Matte"], ["Stoneware"], "Mid-Range",
      "a set of matte white stoneware plates and bowls with soft rounded rims, stacked", ("무광 화이트 식기 세트", "스톤웨어 · 4인 16P")),
    P("kr-d2", "Dinnerware", "Speckled Beige Ceramic Plates", ["Farmhouse"], ["Beige"], ["Matte"], ["Ceramic"], "Budget",
      "speckled beige ceramic plates and bowls with an unglazed brown rim, handmade look", ("내추럴 도자기 접시", "베이지 · 핸드메이드 느낌")),
    P("kr-d3", "Dinnerware", "Navy Reactive Glaze Dinnerware Set", ["Contemporary"], ["Navy"], ["Glossy"], ["Stoneware"], "Mid-Range",
      "a navy blue reactive glaze stoneware dinnerware set with glossy variegated surface", ("네이비 반응유 식기", "유광 · 4인 세트")),
    P("kr-d4", "Dinnerware", "Classic White Porcelain Gold Rim Plates", ["Classic"], ["White", "Gold"], ["Glossy"], ["Porcelain"], "Premium",
      "classic white porcelain plates with a thin gold rim", ("골드 림 포슬린 접시", "화이트 · 클래식")),
    P("kr-d5", "Dinnerware", "Korean Style Celadon Rice Bowl Set", ["Asian"], ["Mint"], ["Glossy"], ["Porcelain"], "Mid-Range",
      "a set of pale celadon green porcelain rice bowls and soup bowls in Korean style", ("청자빛 공기 대접 세트", "한식기 · 4인")),
    P("kr-d6", "Dinnerware", "Black Matte Melamine Dinnerware Set", ["Modern"], ["Black"], ["Matte"], ["Melamine"], "Budget",
      "a matte black melamine dinnerware set with square plates and bowls", ("블랙 멜라민 식기", "깨지지 않는 · 6인")),
    P("kr-f1", "Flatware Sets", "Matte Gold Stainless Flatware Set", ["Contemporary"], ["Gold"], ["Matte"], ["Stainless Steel"], "Mid-Range",
      "a matte gold stainless steel flatware set of forks, knives and spoons", ("무광 골드 커트러리", "스테인리스 · 4인 16P")),
    P("kr-f2", "Flatware Sets", "Mirror Polished Silver Flatware Set", ["Classic"], ["Silver"], ["Metallic"], ["Stainless Steel"], "Budget",
      "a mirror polished silver stainless steel flatware set", ("실버 커트러리 세트", "유광 스테인리스")),
    P("kr-f3", "Flatware Sets", "Matte Black Flatware Set", ["Modern"], ["Matte Black"], ["Matte"], ["Stainless Steel"], "Mid-Range",
      "a matte black stainless steel flatware set with slim handles", ("무광 블랙 커트러리", "모던 · 4인")),
    P("kr-f4", "Flatware Sets", "Wood Handle Flatware Set", ["Farmhouse"], ["Brown", "Silver"], ["Medium Wood"], ["Stainless Steel", "Wood"], "Mid-Range",
      "a flatware set with warm brown wooden handles and stainless steel heads", ("원목 손잡이 커트러리", "내추럴 · 4인")),
    P("kr-f5", "Flatware Sets", "Korean Brass Spoon and Chopsticks Set", ["Asian"], ["Gold"], ["Metallic"], ["Metal"], "Premium",
      "a traditional Korean brass spoon and chopsticks set (sujeo), warm gold metallic", ("방짜 유기 수저 세트", "한국 전통 · 2인")),
    P("kr-f6", "Flatware Sets", "Rose Gold Flatware Set", ["Contemporary"], ["Rose Gold"], ["Glossy"], ["Stainless Steel"], "Budget",
      "a glossy rose gold stainless steel flatware set", ("로즈골드 커트러리", "유광 · 4인")),
    P("kr-p1", "Place Mats", "Natural Linen Place Mats Set of 4", ["Minimalist"], ["Beige"], ["Matte"], ["Linen"], "Mid-Range",
      "a set of natural beige linen place mats with frayed edges", ("린넨 테이블 매트", "베이지 · 4장")),
    P("kr-p2", "Place Mats", "Round Woven Rattan Place Mats", ["Bohemian"], ["Natural Wood"], ["Matte"], ["Natural Fiber"], "Budget",
      "round woven rattan place mats in natural tan color", ("라탄 원형 매트", "내추럴 · 4장")),
    P("kr-p3", "Place Mats", "Gray PU Leather Place Mats", ["Modern"], ["Gray"], ["Matte"], ["Leather"], "Budget",
      "rectangular gray faux leather place mats, wipeable", ("가죽 테이블 매트", "그레이 · 방수")),
    P("kr-p4", "Place Mats", "White Cotton Embroidered Place Mats", ["French Country"], ["White"], ["Matte"], ["Cotton"], "Mid-Range",
      "white cotton place mats with delicate embroidered edges", ("자수 코튼 매트", "화이트 · 프렌치")),
    P("kr-p5", "Place Mats", "Black Silicone Place Mats", ["Modern"], ["Black"], ["Matte"], ["Silicone"], "Budget",
      "matte black silicone place mats with rounded corners", ("실리콘 식탁 매트", "블랙 · 미끄럼 방지")),
    P("kr-p6", "Place Mats", "Sage Green Cotton Place Mats", ["Farmhouse"], ["Sage"], ["Matte"], ["Cotton"], "Budget",
      "sage green woven cotton place mats with tassels", ("세이지 코튼 매트", "그린 · 술 장식")),
]
SCENE_PROPS = {
    "Tables": "a few chairs around it, a small ceramic vase on top",
    "Chairs": "placed at a light wood dining table",
    "Dinnerware": "set on a light wood dining table with a linen napkin and a glass of water",
    "Flatware Sets": "laid on a linen napkin beside a white plate on a wooden table",
    "Place Mats": "on a wooden dining table with a plate and cutlery on top",
}


def prompt(item, style):
    if style.startswith("white"):
        return (f"E-commerce product photo of {item['desc']}, isolated on a pure white background, centered, "
                "soft even studio lighting, high detail, no text, no watermark")
    return (f"Lifestyle interior photo of {item['desc']}, {SCENE_PROPS[item['category']]}, in a bright modern Korean "
            "apartment dining area, warm natural window light, cozy styled scene for a Korean online shop, "
            "photorealistic, no text, no watermark")


# ── images ──
def images(args):
    import torch
    from diffusers import DiffusionPipeline
    IMG.mkdir(parents=True, exist_ok=True)
    pipe = DiffusionPipeline.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device)
    seeds = {"white_a": 11, "white_b": 22, "scene": 33}
    size = {"white_a": (768, 768), "white_b": (768, 768), "scene": (768, 960)}
    for item in ITEMS[: args.limit]:
        for style, seed in seeds.items():
            path = IMG / f"{item['id']}_{style}.png"
            if path.exists():
                continue
            w, h = size[style]
            with torch.inference_mode():
                img = pipe(prompt=prompt(item, style), width=w, height=h, num_inference_steps=args.steps,
                           guidance_scale=1.0, generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
            img.save(path)
            print("saved", path, flush=True)
    (OUT / "prompts.json").write_text(json.dumps(
        {i["id"]: {s: prompt(i, s) for s in seeds} for i in ITEMS}, ensure_ascii=False, indent=1), encoding="utf-8")


# ── detail: 한국 상세페이지처럼 위쪽 제목 띠 + 아래 배지 ──
def detail(args):
    from PIL import Image, ImageDraw, ImageFont
    for item in ITEMS:
        src = IMG / f"{item['id']}_scene.png"
        if not src.exists():
            continue
        im = Image.open(src).convert("RGB")
        w, h = im.size
        band = 190
        canvas = Image.new("RGB", (w, h + band), (250, 248, 244))
        canvas.paste(im, (0, band))
        d = ImageDraw.Draw(canvas)
        title, sub = item["ko"]
        d.text((40, 38), "NEW · 오늘의 추천", font=ImageFont.truetype(FONT, 26), fill=(180, 72, 60))
        d.text((40, 76), title, font=ImageFont.truetype(FONT, 54), fill=(40, 30, 28))
        d.text((40, 142), sub, font=ImageFont.truetype(FONT, 28), fill=(110, 100, 96))
        f = ImageFont.truetype(FONT, 30)
        badge = "무료배송 · 당일출고"
        bw = d.textlength(badge, font=f) + 40
        d.rounded_rectangle((w - bw - 30, h + band - 80, w - 30, h + band - 28), radius=24, fill=(180, 72, 60))
        d.text((w - bw - 10, h + band - 74), badge, font=f, fill=(255, 255, 255))
        canvas.save(IMG / f"{item['id']}_detail.png")
    print("detail 완료")


# ── profile: 투영기 학습 글과 같은 조건 (photo_profiles_train / photo_profiles_v1) ──
def raw_text(item):
    rels = {r["relation"]: r["sentence"] for r in csv.DictReader((KG_DIR / "relations.csv").open(encoding="utf-8"))
            if r["head_type"] == "item"}
    tails = {"has_color": item["colors"], "has_finish": item["finishes"], "has_style": item["styles"],
             "in_category": [item["category"]], "in_price_range": [item["price"]], "made_of": item["materials"]}
    join = lambda ns: (lambda q: q[0] if len(q) == 1 else ", ".join(q[:-1]) + ", and " + q[-1])([f"'{n}'" for n in sorted(ns)])
    return " ".join(rels[rel].format(head=f"'{item['name']}'", tails=join(tails[rel])) + "."
                    for rel in sorted(rels) if tails.get(rel))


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
    for style in STYLES:
        out_path = OUT / f"profiles_{style}.jsonl"
        done = {json.loads(l)["id"] for l in out_path.open()} if out_path.exists() else set()

        def one(item):
            content = [img_block(IMG / f"{item['id']}_{style}.png"), {"type": "text", "text": raw_text(item)}]
            for _ in range(3):
                try:
                    msg = client.messages.create(model=MODEL, max_tokens=1024, system=system,
                                                 thinking={"type": "disabled"}, output_config={"effort": "low"},
                                                 messages=[{"role": "user", "content": content}])
                except Exception as e:  # noqa: BLE001
                    print(f"  오류 {item['id']} {style}: {str(e)[:150]}", flush=True)
                    continue
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
                with lock:
                    cost["in"] += msg.usage.input_tokens
                    cost["out"] += msg.usage.output_tokens
                if text:
                    with lock:
                        cost["n"] += 1
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"id": item["id"], "text": text}, ensure_ascii=False) + "\n")
                    return
            with lock:
                cost["fail"] += 1

        todo = [i for i in ITEMS if i["id"] not in done and (IMG / f"{i['id']}_{style}.png").exists()]
        print(f"[{style}] 남은 {len(todo)}", flush=True)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    usd = cost["in"] / 1e6 * PRICE["in"] + cost["out"] / 1e6 * PRICE["out"]
    print(f"완료 {cost['n']} (실패 {cost['fail']}), 입력 {cost['in']:,} 출력 {cost['out']:,} → ${usd:.3f}")
    (OUT / "settings.json").write_text(json.dumps({
        "model": MODEL, "thinking": "disabled", "effort": "low", "max_tokens": 1024, "system": system,
        "raw": "지식그래프 관계 문장 형식 (photo_profiles_v1.raw_texts 와 같음, 브랜드 없음)", "reviews": "없음",
        "photo": "사용자 메시지 앞에 사진 (긴 변 512px JPEG)", "items": len(ITEMS)}, ensure_ascii=False, indent=1))


# ── project: SimCSE cls (정규화 없음, 512토큰) → v = w·x + b ──
def project(args):
    import torch
    from transformers import AutoModel, AutoTokenizer
    man = json.loads((PROJ_DIR / "manifest.json").read_text())["projection"]["encoder"]
    tok = AutoTokenizer.from_pretrained(man["model"], revision=man["revision"])
    enc = AutoModel.from_pretrained(man["model"], revision=man["revision"]).eval()
    z = np.load(PROJ_DIR / "photo_proj.npz")
    for style in STYLES:
        rows = [json.loads(l) for l in (OUT / f"profiles_{style}.jsonl").open(encoding="utf-8")]
        xs = []
        with torch.inference_mode():
            for k in range(0, len(rows), 16):
                b = tok([r["text"] for r in rows[k:k + 16]], padding=True, truncation=True,
                        max_length=man["max_length"], return_tensors="pt")
                xs.append(enc(**b).last_hidden_state[:, 0].float().numpy())
        v = np.concatenate(xs) @ z["w"].T + z["b"]
        v.astype("<f4").tofile(OUT / f"vec_{style}.f32")
        (OUT / f"vec_{style}_ids.txt").write_text("\n".join(r["id"] for r in rows) + "\n")
        print(style, v.shape)


# ── eval ──
def unit(m):
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def boot(vals, n=2000, seed=7):
    vals = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    means = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n)]
    return vals.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def eval_(args):
    ids = (LEARNED_DIR / "item_ids.txt").read_text().split()
    L = unit(np.fromfile(LEARNED_DIR / "item_emb.f32", dtype="<f4").reshape(len(ids), -1))
    aux = {r["aux_id"]: r["name"] for r in csv.DictReader((KG_DIR / "auxs.csv").open(encoding="utf-8"))}
    cat = {r["head"]: aux[r["tail"]] for r in csv.DictReader((KG_DIR / "kg.csv").open(encoding="utf-8"))
           if r["relation"] == "in_category"}
    rec = {r["item_id"] for r in csv.DictReader(PRODUCTS.open(encoding="utf-8")) if r["recommendable"] == "true"}
    cats = np.array([cat.get(i, "") for i in ids])
    cand = {c: np.where((cats == c) & np.isin(ids, list(rec)))[0] for _, c in PAIRS}
    V = {}
    for s in STYLES:
        vid = (OUT / f"vec_{s}_ids.txt").read_text().split()
        V[s] = dict(zip(vid, unit(np.fromfile(OUT / f"vec_{s}.f32", dtype="<f4").reshape(len(vid), -1))))
    items = [i for i in ITEMS if all(i["id"] in V[s] for s in STYLES)]
    lines = [f"한국 쇼핑몰 스타일 사진 → 사진 글 → 투영 (다이닝 투영기), 가상 상품 {len(items)}개",
             "기준 = white_a. white_b 는 같은 스타일·다른 seed (이만큼은 원래 흔들린다). 괄호는 95% 구간 (상품 단위 부트스트랩)", ""]

    # 1) 같은 상품 벡터끼리 코사인
    lines.append("[1] 같은 상품의 white_a 벡터와의 코사인")
    for s in STYLES[1:]:
        m, lo, hi = boot([float(V["white_a"][i["id"]] @ V[s][i["id"]]) for i in items])
        lines.append(f"  {s:8s} {m:.3f} ({lo:.3f}~{hi:.3f})")

    # 2) 가장 가까운 학습 상품 10개 중 자기 품목 비율
    lines.append("\n[2] 가장 가까운 학습 상품 10개 중 그 상품 품목 비율")
    for s in STYLES:
        vals = []
        for i in items:
            top = np.argsort(-(L @ V[s][i["id"]]))[:10]
            vals.append(float(np.mean(cats[top] == i["category"])))
        m, lo, hi = boot(vals)
        lines.append(f"  {s:8s} {m:.1%} ({lo:.1%}~{hi:.1%})")

    # 3) 서비스가 쓰는 방식: 짝 품목 추천 후보를 이 벡터와의 코사인으로 줄 세운 순위가 white_a 와 얼마나 같은가
    lines.append("\n[3] 짝 품목 후보 순위가 white_a 와 같은 정도 (서비스의 어울림 가산이 쓰는 순위)")
    lines.append("    상위 10 겹침 = 두 순위의 상위 10개 중 같은 상품 비율, 스피어만 = 후보 전체 순위 상관")
    rows = defaultdict(lambda: defaultdict(list))
    row_cat = []   # rows 의 각 칸이 어느 품목 상품인지 (스타일마다 같은 순서)
    for i in items:
        for a, b in PAIRS:
            if i["category"] != a:
                continue
            row_cat.append(a)
            C = L[cand[b]]
            base = C @ V["white_a"][i["id"]]
            for s in STYLES[1:]:
                other = C @ V[s][i["id"]]
                rows[s]["top10"].append(len(set(np.argsort(-base)[:10]) & set(np.argsort(-other)[:10])) / 10)
                rows[s]["rho"].append(spearman(base, other))
    for s in STYLES[1:]:
        m1, l1, h1 = boot(rows[s]["top10"])
        m2, l2, h2 = boot(rows[s]["rho"])
        lines.append(f"  {s:8s} 상위 10 겹침 {m1:.1%} ({l1:.1%}~{h1:.1%})  스피어만 {m2:.3f} ({l2:.3f}~{h2:.3f})  (짝 {len(rows[s]['rho'])}개)")

    # 4) 기준선과의 차이: (white_b 와의 값) − (scene/detail 과의 값), 상품별 짝 비교
    lines.append("\n[4] 스타일 차이가 seed 차이보다 얼마나 더 흔드는가 (white_b − 스타일, 0 근처면 스타일 영향 없음)")
    for s in ("scene", "detail"):
        d = np.array(rows["white_b"]["top10"]) - np.array(rows[s]["top10"])
        m, lo, hi = boot(d)
        lines.append(f"  {s:8s} 상위 10 겹침 차이 {m:+.1%} ({lo:+.1%}~{hi:+.1%})")
    d = np.array(rows["scene"]["top10"]) - np.array(rows["detail"]["top10"])
    m, lo, hi = boot(d)
    lines.append(f"  한글 문구 영향 (scene − detail) {m:+.1%} ({lo:+.1%}~{hi:+.1%})")

    # 5) 품목별
    lines.append("\n[5] 품목별 상위 10 겹침 (white_b / scene / detail)")
    for c in sorted(set(row_cat)):
        sel = [k for k, rc in enumerate(row_cat) if rc == c]
        vals = [np.mean([rows[s]["top10"][k] for k in sel]) for s in STYLES[1:]]
        lines.append(f"  {c:14s} " + " / ".join(f"{v:.0%}" for v in vals))
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["images", "detail", "profile", "project", "eval"])
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"images": images, "detail": detail, "profile": profile, "project": project, "eval": eval_}[a.cmd](a)


if __name__ == "__main__":
    main()
