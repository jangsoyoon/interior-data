import argparse
import base64
import io
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import requests
from PIL import Image

ITEMS_FILE = Path("interim/items_normalized.jsonl")
IMAGE_DIR = Path("images")
SAMPLE_FILE = Path("interim/pilot_sample.jsonl")
RESULT_DIR = Path("interim/pilot_results")

STYLES = [
    "Modern",
    "Contemporary",
    "Mid-Century Modern",
    "Minimalist",
    "Classic",
    "Traditional",
    "Transitional",
    "Farmhouse",
    "Industrial",
    "Vintage",
    "Bohemian",
    "Asian",
    "Art Deco",
    "French Country",
    "Casual",
]
FINISHES = [
    "Light Wood",
    "Medium Wood",
    "Dark Wood",
    "Matte",
    "Glossy",
    "Metallic",
    "Distressed",
]
COLORS = [
    "White",
    "Black",
    "Gray",
    "Silver",
    "Gold",
    "Brown",
    "Beige",
    "Blue",
    "Green",
    "Red",
    "Pink",
    "Yellow",
    "Orange",
    "Purple",
    "Clear",
    "Multicolor",
]
MATERIALS = [
    "Stainless Steel",
    "Glass",
    "Crystal",
    "Porcelain",
    "Stoneware",
    "Ceramic",
    "Stone",
    "Melamine",
    "Bamboo",
    "Natural Fiber",
    "Wood",
    "Silicone",
    "Leather",
    "Plastic",
    "Cotton",
    "Linen",
    "Polyester",
    "Fabric",
    "Paper",
    "Metal",
]

PROMPT = f"""You are an interior product tagger. Look at the product image and its title.
Choose values ONLY from the given lists. Respond with JSON only, no other text.

Title: {{title}}

Lists:
- style (pick 1 or 2, most fitting first): {STYLES}
- finish (pick 0 to 2): {FINISHES}
- color (pick 1 or 2 main colors): {COLORS}
- material (pick 1 or 2): {MATERIALS}

JSON format:
{{{{"style": [...], "finish": [...], "color": [...], "material": [...]}}}}"""


# ① 샘플 뽑기 (한 번 뽑으면 파일로 고정해서 두 모델이 같은 100개를 보게 함)
def load_sample():
    if SAMPLE_FILE.exists():
        return [json.loads(l) for l in SAMPLE_FILE.open(encoding="utf-8")]
    random.seed(42)
    by_scope = {"tableware": [], "dining_furniture": [], "table_linens": []}
    for line in ITEMS_FILE.open(encoding="utf-8"):
        item = json.loads(line)
        if item["style_std"] and item.get("image_url"):
            by_scope[item["scope"]].append(item)
    quota = {"tableware": 40, "dining_furniture": 30, "table_linens": 30}
    sample = []
    for scope, n in quota.items():
        sample += random.sample(by_scope[scope], min(n, len(by_scope[scope])))
    with SAMPLE_FILE.open("w", encoding="utf-8") as f:
        for item in sample:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return sample


# ② 이미지 받아서 512px로 줄여 저장 (다시 받지 않도록 캐시)
def load_image(item):
    path = IMAGE_DIR / f"{item['item_id']}.jpg"
    if not path.exists():
        IMAGE_DIR.mkdir(exist_ok=True)
        resp = requests.get(item["image_url"], timeout=20)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img.thumbnail((512, 512))
        img.save(path, "JPEG", quality=90)
        time.sleep(0.2)  # 이미지 서버에 부담 주지 않도록 간격
    return path


# ③ 백엔드별 호출
def call_claude(client, model, image_path, title):
    b64 = base64.standard_b64encode(image_path.read_bytes()).decode()
    msg = client.messages.create(
        model=model,
        max_tokens=1024,  # 생각 과정에 토큰을 쓰고도 답이 잘리지 않게
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": PROMPT.format(title=title)},
                ],
            }
        ],
    )
    usage = (msg.usage.input_tokens, msg.usage.output_tokens)
    # 최신 모델은 답 앞에 생각 과정(thinking) 블록을 붙일 수 있어서, 텍스트 블록만 모아 쓴다
    text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
    if not text:
        raise ValueError(f"텍스트 답이 없습니다 (stop_reason={msg.stop_reason})")
    return text, usage


def call_local(model, processor, config, image_path, title):
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    prompt = apply_chat_template(
        processor, config, PROMPT.format(title=title), num_images=1
    )
    out = generate(
        model, processor, prompt, [str(image_path)], max_tokens=300, verbose=False
    )
    text = out.text if hasattr(out, "text") else out
    return text, (0, 0)


def parse_json(text):
    """답에서 첫 번째 JSON 객체만 읽는다 (뒤에 설명이나 두 번째 JSON이 붙어도 괜찮게)"""
    start = text.find("{")
    if start < 0:
        return {}
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


# 모델 답을 표준 목록 기준으로 정리
#  - 문자열로 오면 리스트로 바꿈 (3B 모델이 "Modern"처럼 답하는 경우)
#  - 목록에 없는 값은 버림 (예: "Rustic")
def clean_list(value, allowed):
    if not value:
        return []
    if isinstance(value, str):
        value = [value]
    return [v for v in value if isinstance(v, str) and v in allowed]


def clean_prediction(pred):
    return {
        "style": clean_list(pred.get("style"), STYLES),
        "finish": clean_list(pred.get("finish"), FINISHES),
        "color": clean_list(pred.get("color"), COLORS),
        "material": clean_list(pred.get("material"), MATERIALS),
    }


# ④ 실행과 평가
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["claude", "local"], required=True)
    parser.add_argument("--model", default=None,
                        help="local 기본: Qwen2.5-VL-7B-Instruct-4bit / claude 기본: claude-haiku-5-5")
    parser.add_argument("--no-title", action="store_true", help="상품명 없이 이미지만으로 (결과 파일 이름에 _notitle)")
    parser.add_argument("--scope", default=None, help="이 범위만 (예: dining_furniture)")
    args = parser.parse_args()
    if args.model is None:
        args.model = "claude-haiku-5-5" if args.backend == "claude" else "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"

    sample = load_sample()
    if args.scope:
        sample = [it for it in sample if it["scope"] == args.scope]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = ("_notitle" if args.no_title else "") + (f"_{args.scope}" if args.scope else "")
    out_path = RESULT_DIR / f"{args.backend}_{args.model.split('/')[-1]}{suffix}.jsonl"

    if args.backend == "claude":
        from dotenv import load_dotenv
        from anthropic import Anthropic

        load_dotenv()  # interior-data/.env 의 ANTHROPIC_API_KEY 를 환경 변수로 (키는 출력하지 않음)
        import os

        # 워크스페이스에 묶이지 않은 키라면 .env 의 ANTHROPIC_WORKSPACE_ID 를 헤더로 보낸다
        workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        client = Anthropic(default_headers={"anthropic-workspace-id": workspace} if workspace else None)
        call = lambda p, t: call_claude(client, args.model, p, t)
    else:
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        model, processor = load(args.model)
        config = load_config(args.model)
        call = lambda p, t: call_local(model, processor, config, p, t)

    correct = correct_top2 = parse_fail = 0
    total_time, in_tok, out_tok = 0.0, 0, 0
    gold_counter = Counter()
    scope_total = Counter()
    scope_correct = Counter()

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, item in enumerate(sample, 1):
            gold = set(item["style_std"])
            gold_counter.update(gold)
            try:
                image_path = load_image(item)
                start = time.time()
                title = "(not provided - judge from the image only)" if args.no_title else item["title"]
                text, (i_tok, o_tok) = call(image_path, title)
                total_time += time.time() - start
                in_tok += i_tok
                out_tok += o_tok
                raw_pred = parse_json(text)
            except Exception as e:
                print(f"  [{idx}] 실패: {item['item_id']} {e}")
                parse_fail += 1
                # 처음 몇 개가 전부 실패하면 설정 문제(키, 권한 등)일 가능성이 높아 바로 멈춘다
                if parse_fail >= 3 and parse_fail == idx:
                    print("\n처음 3개가 모두 실패해서 멈춥니다. 위 에러 메시지를 확인해 주세요.")
                    return
                continue

            pred = clean_prediction(raw_pred)
            pred_style = pred["style"]
            hit = bool(pred_style) and pred_style[0] in gold
            hit_top2 = any(s in gold for s in pred_style[:2])
            correct += hit
            correct_top2 += hit_top2
            scope_total[item["scope"]] += 1
            scope_correct[item["scope"]] += hit
            fout.write(
                json.dumps(
                    {
                        "item_id": item["item_id"],
                        "scope": item["scope"],
                        "gold": sorted(gold),
                        "pred": pred,
                        "raw_pred": raw_pred,
                        "hit": hit,
                        "hit_top2": hit_top2,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            print(
                f"  [{idx:3}] {'O' if hit else 'X'}  정답={sorted(gold)}  예측={pred_style}"
            )

    n = len(sample) - parse_fail
    if n == 0:
        print("\n성공한 상품이 없어서 결과를 계산하지 않습니다.")
        return
    majority_style, _ = gold_counter.most_common(1)[0]
    majority_acc = sum(1 for it in sample if majority_style in it["style_std"]) / len(
        sample
    )

    print(f"\n===== {args.backend} =====")
    print(f"평가 {n}개 / 실패 {parse_fail}개")
    print(f"스타일 정확도 (첫 번째 예측이 정답에 포함): {correct / n * 100:.1f}%")
    print(f"스타일 정확도 (1~2순위 중 하나라도 정답): {correct_top2 / n * 100:.1f}%")
    print("범위별 정확도 (첫 번째 예측 기준):")
    for scope, total in scope_total.items():
        print(f"  {scope:<18} {scope_correct[scope] / total * 100:5.1f}%  ({scope_correct[scope]}/{total})")
    print(f"기준선 (전부 '{majority_style}'로 답했을 때): {majority_acc * 100:.1f}%")
    print(f"상품당 평균 처리 시간: {total_time / n:.2f}초")
    if args.backend == "claude":
        print(f"상품당 평균 토큰: 입력 {in_tok / n:.0f}, 출력 {out_tok / n:.0f}")
        print("→ 위 토큰 수에 현재 Haiku 요금을 곱해 2.4만 개 비용을 추정하세요")


if __name__ == "__main__":
    main()
