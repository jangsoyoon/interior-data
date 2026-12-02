import argparse
import json
import re
from collections import Counter
from pathlib import Path

# 기본은 다이닝. 방 꾸미기:  --in interim/room/items_final.jsonl --out interim/room/items_normalized.jsonl
_parser = argparse.ArgumentParser()
_parser.add_argument("--in", dest="in_file", default="interim/items_final.jsonl")
_parser.add_argument("--out", dest="out_file", default="interim/items_normalized.jsonl")
_args = _parser.parse_args()
IN_FILE = Path(_args.in_file)
OUT_FILE = Path(_args.out_file)

# ─────────────────────────────────────────────
# ① 스타일 대응표 (원본 소문자 → 표준 값)
# ─────────────────────────────────────────────
STYLE_MAP = {
    "modern": "Modern",
    "现代": "Modern",
    "contemporary": "Contemporary",
    "mid-century modern": "Mid-Century Modern",
    "mid century modern": "Mid-Century Modern",
    "minimalist": "Minimalist",
    "classic": "Classic",
    "经典的": "Classic",
    "traditional": "Traditional",
    "farmhouse": "Farmhouse",
    "rustic": "Farmhouse",
    "country rustic": "Farmhouse",
    "country": "Farmhouse",
    "industrial": "Industrial",
    "vintage": "Vintage",
    "retro": "Vintage",
    "antique": "Vintage",
    "bohemian": "Bohemian",
    "boho": "Bohemian",
    "japanese": "Asian",
    "asian": "Asian",
    "art deco": "Art Deco",
    "french country": "French Country",
    "cottage": "French Country",
    "casual": "Casual",
    "休闲": "Casual",
    "transitional": "Transitional",
    "chinese": "Asian",
}

# ─────────────────────────────────────────────
# ② 소재 규칙 (위에서부터 검사, 정규식 → 표준 값)
#    순서가 중요: stainless를 steel보다 먼저 검사
# ─────────────────────────────────────────────
MATERIAL_RULES = [
    (r"stainless", "Stainless Steel"),
    (r"crystal", "Crystal"),
    (r"glass|borosilicate", "Glass"),
    (r"bone china|porcelain|\bchina\b", "Porcelain"),
    (r"stoneware", "Stoneware"),
    (r"ceramic|earthenware|terracotta|\bclay\b", "Ceramic"),
    (r"marble|\bstone\b|slate", "Stone"),
    (r"melamine", "Melamine"),
    (r"bamboo", "Bamboo"),
    (r"rattan|jute|straw|wicker|seagrass|water hyacinth|\bcork\b", "Natural Fiber"),
    (r"wood|acacia|\boak\b|walnut|pine|mdf|rubberwood|teak|beech", "Wood"),
    (r"silicone", "Silicone"),
    (r"leather|polyurethane|\bpu\b", "Leather"),
    (
        r"plastic|acrylic|polypropylene|polyethylene|tritan|polycarbonate|vinyl|pvc"
        r"|\babs\b|acrylonitrile|resin",
        "Plastic",
    ),
    (r"cotton", "Cotton"),
    (r"linen", "Linen"),
    (r"polyester|microfiber", "Polyester"),
    (r"fabric|textile|satin|velvet|nylon|spandex|lace|sequin", "Fabric"),
    (r"paper|cardboard", "Paper"),
    (
        r"iron|steel|aluminum|aluminium|copper|brass|zinc|titanium|metal|\bsilver\b",
        "Metal",
    ),
]

# ─────────────────────────────────────────────
# ③ 색상: 세부 색상 → (표준 세부 이름, 큰 색상)
#    세부 색상을 먼저 찾고, 남은 글자에서 큰 색상을 찾음
# ─────────────────────────────────────────────
SHADE_RULES = [
    (r"rose gold", "Rose Gold", "Gold"),
    (r"matte black", "Matte Black", "Black"),
    (r"walnut", "Walnut", "Brown"),
    (r"espresso", "Espresso", "Brown"),
    (r"cherry", "Cherry", "Brown"),
    (r"\boak\b", "Oak", "Brown"),
    (r"bamboo|acacia|unfinished|natural", "Natural Wood", "Brown"),
    (r"navy", "Navy", "Blue"),
    (r"turquoise", "Turquoise", "Blue"),
    (r"\bteal\b", "Teal", "Blue"),
    (r"\baqua\b", "Aqua", "Blue"),
    (r"cobalt", "Cobalt", "Blue"),
    (r"champagne", "Champagne", "Gold"),
    (r"amber", "Amber", "Orange"),
    (r"ivory", "Ivory", "Beige"),
    (r"cream", "Cream", "Beige"),
    (r"charcoal", "Charcoal", "Gray"),
    (r"\bmint\b", "Mint", "Green"),
    (r"\bsage\b", "Sage", "Green"),
]
BASE_COLOR_RULES = [
    (r"white|marble", "White"),
    (r"black", "Black"),
    (r"gr[ae]y", "Gray"),
    (r"silver|sliver|stainless|chrome|\bsteel\b", "Silver"),
    (r"gold|brass", "Gold"),
    (r"brown|wood|bronze|copper|coffee|chocolate|cappuccino", "Brown"),
    (r"beige|\btan\b|khaki|taupe|linen", "Beige"),
    (r"blue|peacock", "Blue"),
    (r"green|lemongrass", "Green"),
    (r"\bred\b|burgundy|maroon", "Red"),
    (r"pink|blush|\brose\b|coral|fuchsia", "Pink"),
    (r"yellow|mustard", "Yellow"),
    (r"orange|terracotta", "Orange"),
    (r"purple|lavender|violet|lilac", "Purple"),
    (r"clear|transparent|glass|crystal", "Clear"),
    (r"multi|assorted|colorful|rainbow|iridescent", "Multicolor"),
]

SPLIT_PATTERN = re.compile(r"[,/;|&]+|\band\b")


def split_values(raw):
    return [v.strip() for v in SPLIT_PATTERN.split(raw) if v.strip()]


def normalize_style(raw, unmapped):
    if not raw:
        return []
    result = set()
    for v in split_values(raw):
        std = STYLE_MAP.get(v.lower())
        if std:
            result.add(std)
        else:
            unmapped[v] += 1
    return sorted(result)


def normalize_material(raw, unmapped):
    if not raw:
        return []
    text = raw.lower()
    result = [std for pattern, std in MATERIAL_RULES if re.search(pattern, text)]
    # Stainless Steel이 잡혔으면 Metal은 중복이므로 제거
    if "Stainless Steel" in result and "Metal" in result:
        result.remove("Metal")
    if not result:
        unmapped[raw] += 1
    return result


def normalize_color(raw, unmapped):
    if not raw:
        return [], []
    text = raw.lower()
    shades, bases = [], []
    for pattern, shade, base in SHADE_RULES:
        if re.search(pattern, text):
            shades.append(shade)
            bases.append(base)
            text = re.sub(pattern, " ", text)  # 찾은 부분은 지워서 중복 매칭 방지
    for pattern, base in BASE_COLOR_RULES:
        if re.search(pattern, text) and base not in bases:
            bases.append(base)
    if len(bases) > 2:  # 색이 3개 이상 섞여 있으면 Multicolor로
        bases = ["Multicolor"]
    if not bases:
        unmapped[raw] += 1
    return shades, bases


def fine_category(item):
    cats = item["categories"]
    return cats[4] if len(cats) > 4 else item["sub_category"]


# ─────────────────────────────────────────────
# ④ 실행
# ─────────────────────────────────────────────
unmapped = {"style": Counter(), "material": Counter(), "color": Counter()}
filled = Counter()
total = 0

with IN_FILE.open(encoding="utf-8") as fin, OUT_FILE.open(
    "w", encoding="utf-8"
) as fout:
    for line in fin:
        item = json.loads(line)
        total += 1

        item["style_std"] = normalize_style(item.get("style"), unmapped["style"])
        item["material_std"] = normalize_material(
            item.get("material"), unmapped["material"]
        )
        shades, bases = normalize_color(item.get("color"), unmapped["color"])
        item["color_shade"] = shades
        item["color_base"] = bases
        # 방 꾸미기는 room_scope.py 가 품목 이름을 미리 붙여 둠 → 그대로 둔다
        item["category_fine"] = item.get("category_fine") or fine_category(item)
        item["finish"] = []  # 이미지 단계에서 채움

        for key in ("style_std", "material_std", "color_base"):
            if item[key]:
                filled[key] += 1
        fout.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"상품: {total:,} → {OUT_FILE}\n")
print("[표준화 후 채움 비율]")
for key in ("style_std", "material_std", "color_base"):
    print(f"  {key:<14} {filled[key]:>7,}  ({filled[key] / total * 100:.1f}%)")

for field, counter in unmapped.items():
    print(f"\n[대응 안 된 {field} 값 상위 30개]  (서로 다른 값 {len(counter):,}개)")
    for v, c in counter.most_common(30):
        print(f"  {c:>6,}  {v}")
