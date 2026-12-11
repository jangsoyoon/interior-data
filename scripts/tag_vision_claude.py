"""
Claude Haiku + Message Batches API 로 상품 이미지를 태깅한다 (방 꾸미기용).

손 라벨 100개 비교에서 Claude Haiku 5.5 가 Qwen 7B 보다 스타일 정확도가 높았다 (60.6% vs 43.4%).
프롬프트·표준 값 목록·이미지 크기(512px)·결과 정리는 pilot_vision.py 와 완전히 같다.
결과 형식은 tag_vision.py(Qwen) 와 같아서 build_kg.py 에 그대로 넣을 수 있다.

순서 (interior-data 폴더에서):
    1. 이미지 미리 받기
         .venv/bin/python -u scripts/prefetch_images.py --items interim/room/items_normalized.jsonl
    2. 비용 확인 (API 호출 없음)
         .venv/bin/python scripts/tag_vision_claude.py estimate
    3. 제출 (비용이 생김. 예상 비용을 보여 주고 yes 를 입력해야 제출)
         .venv/bin/python scripts/tag_vision_claude.py submit
    4. 상태 확인 / 결과 받기 (여러 번 실행해도 안전, 끝난 배치만 받음)
         .venv/bin/python scripts/tag_vision_claude.py status
         .venv/bin/python scripts/tag_vision_claude.py collect

배치 ID 는 interim/room/claude_batches.json 에 남는다. 실패·만료된 상품은 collect 뒤 submit 을
다시 하면 그 상품만 다시 제출된다 (이미 결과가 있거나 처리 중인 상품은 건너뜀).
키는 .env 의 ANTHROPIC_API_KEY (필요하면 ANTHROPIC_WORKSPACE_ID) 에서 읽고 출력하지 않는다.
"""
import argparse
import base64
import json
import os
from datetime import datetime
from pathlib import Path

from pilot_vision import IMAGE_DIR, PROMPT, clean_prediction, parse_json

# 파일럿과 같은 프롬프트에 짧은 상품명만 하나 더 받는다 (다이닝 때 fix_names.py 로 따로 하던 일)
# 스타일·색 등 비교한 칸의 지시는 그대로라 정확도 비교 결과를 그대로 쓸 수 있다
ROOM_PROMPT = PROMPT.replace(
    '{{"style": [...], "finish": [...], "color": [...], "material": [...]}}',
    '{{"style": [...], "finish": [...], "color": [...], "material": [...], "name": "...", "in_category": true}}',
) + """

"name": a short English product name (at most 8 words) that keeps the brand if it is in the title
and always includes the product type, e.g. "Zinus Upholstered Platform Bed Frame".
"in_category": true only if this product really is a {category} item that people use to furnish or decorate a home
(the store's category can be wrong, e.g. paper tape listed as wall art); otherwise false."""
# 품목 설명 (in_category 판단용). 품목 이름만으로 애매한 것만 풀어서 쓴다
CATEGORY_HINT = {
    "Wall Art": "wall art (poster, print or canvas to hang on a wall)",
    "Desk Clocks": "desk or bedside clock",
    "String Lights": "decorative indoor string or fairy lights",
    "Floating Shelves": "wall-mounted floating shelf",
    "Artificial Plants": "artificial plant or greenery for decoration",
    "Vanities": "vanity table, makeup table or vanity bench",
    "Throws": "throw blanket",
}
assert '"material": [...], "name"' in ROOM_PROMPT, "프롬프트 JSON 형식 줄을 찾지 못했습니다"

MODEL = "claude-haiku-5-5"
# --dataset 로 고른다. 결과·배치 기록 파일이 데이터셋마다 따로라 둘을 동시에 진행해도 섞이지 않는다
#  - room  : 방 꾸미기 카탈로그. 상품명·품목 확인 칸을 더한 프롬프트
#  - dining: 다이닝 2.4만 개 Qwen → Claude 재태깅. 상품명은 fix_names.py 로 이미 고쳐 둬서 파일럿 프롬프트 그대로
#    (가구도 상품명을 넣는다: 손 라벨 가구 30개에서 Claude 는 상품명 있음 50.0% / 없음 36.7%, eval_furniture_title.py)
DATASETS = {
    "room": {
        "items": Path("interim/room/items_normalized.jsonl"),
        "out": Path("interim/room/vision_tags.jsonl"),
        "fail": Path("interim/room/vision_failures.jsonl"),
        "state": Path("interim/room/claude_batches.json"),
        "room_prompt": True,
        "avg_tokens": (1006, 244),  # 시험 배치 20개 실측 (상품명·품목 확인 포함)
    },
    # 조달청 나라장터 상품 (scripts/g2b_tag.py prepare 가 items 를 만든다). 상품명이 한글이라도 프롬프트는 그대로
    "g2b": {
        "items": Path("interim/g2b/items.jsonl"),
        "out": Path("interim/g2b/vision_tags.jsonl"),
        "fail": Path("interim/g2b/vision_failures.jsonl"),
        "state": Path("interim/g2b/claude_batches.json"),
        "room_prompt": True,
        "avg_tokens": (1006, 244),  # 방 꾸미기 시험 배치 실측을 그대로 쓴다 (첫 collect 뒤 실제 값이 나온다)
    },
    "dining": {
        "items": Path("interim/items_normalized.jsonl"),
        "out": Path("interim/vision_tags_claude.jsonl"),
        "fail": Path("interim/vision_failures_claude.jsonl"),
        "state": Path("interim/claude_batches_dining.json"),
        "room_prompt": False,
        "avg_tokens": (925, 158),  # 손 라벨 파일럿 100개 실측
    },
}
ITEMS_FILE = OUT_FILE = FAIL_FILE = STATE_FILE = None
USE_ROOM_PROMPT = True


def configure(dataset):
    global ITEMS_FILE, OUT_FILE, FAIL_FILE, STATE_FILE, USE_ROOM_PROMPT, AVG_IN_TOKENS, AVG_OUT_TOKENS
    cfg = DATASETS[dataset]
    ITEMS_FILE, OUT_FILE, FAIL_FILE, STATE_FILE = cfg["items"], cfg["out"], cfg["fail"], cfg["state"]
    USE_ROOM_PROMPT = cfg["room_prompt"]
    AVG_IN_TOKENS, AVG_OUT_TOKENS = cfg["avg_tokens"]


CHUNK_SIZE = 5000            # 배치 하나에 넣을 요청 수 (512px 이미지라 약 200MB 안쪽)
MAX_BATCH_BYTES = 200 * 1024 * 1024  # 배치 한도 256MB 보다 여유 있게

AVG_IN_TOKENS, AVG_OUT_TOKENS = DATASETS["room"]["avg_tokens"]  # configure() 가 데이터셋에 맞게 바꿈
PRICE_IN, PRICE_OUT = 0.10, 0.50  # $/100만 토큰 (Haiku 5.5, 표준 요금)
BATCH_DISCOUNT = 0.5


def client():
    from anthropic import Anthropic
    from dotenv import load_dotenv

    load_dotenv()
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    return Anthropic(default_headers={"anthropic-workspace-id": workspace} if workspace else None)


def read_jsonl(path):
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_state():
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"batches": []}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def pending_ids(state):
    """아직 결과를 받지 않은 배치에 들어 있는 상품"""
    ids = set()
    for b in state["batches"]:
        if not b.get("collected"):
            ids.update(b["item_ids"])
    return ids


def targets(state):
    done = {r["item_id"] for r in read_jsonl(OUT_FILE)}
    busy = pending_ids(state)
    items, no_image = [], 0
    for it in read_jsonl(ITEMS_FILE):
        if it["item_id"] in done or it["item_id"] in busy:
            continue
        if not (IMAGE_DIR / f"{it['item_id']}.jpg").exists():
            no_image += 1
            continue
        items.append(it)
    return items, len(done), len(busy), no_image


def estimate_cost(n):
    per_item = (AVG_IN_TOKENS * PRICE_IN + AVG_OUT_TOKENS * PRICE_OUT) / 1_000_000
    return n * per_item * BATCH_DISCOUNT


def prompt_for(item):
    if not USE_ROOM_PROMPT:
        return PROMPT.format(title=item["title"])
    category = CATEGORY_HINT.get(item["category_fine"], item["category_fine"].lower())
    return ROOM_PROMPT.format(title=item["title"], category=category)


def build_request(item):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    b64 = base64.standard_b64encode((IMAGE_DIR / f"{item['item_id']}.jpg").read_bytes()).decode()
    return Request(
        custom_id=item["item_id"],  # ASIN (영문·숫자 10자리) → custom_id 규칙에 맞음
        params=MessageCreateParamsNonStreaming(
            model=MODEL,
            max_tokens=1024,  # 파일럿과 같은 설정 (생각 과정을 써도 답이 잘리지 않게)
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": prompt_for(item)},
                ],
            }],
        ),
    ), len(b64)


def cmd_estimate(_args):
    items, done, busy, no_image = targets(load_state())
    print(f"상품 파일: {ITEMS_FILE}")
    print(f"이미 결과 있음 {done:,} / 처리 중 {busy:,} / 이미지 없음(먼저 prefetch) {no_image:,}")
    print(f"이번에 제출할 상품: {len(items):,}개")
    print(f"예상 비용 (Batch 50% 할인): 약 ${estimate_cost(len(items)):.2f}")


def cmd_submit(args):
    state = load_state()
    items, done, busy, no_image = targets(state)
    if args.limit:
        items = items[: args.limit]
    if no_image:
        print(f"주의: 이미지가 없는 상품 {no_image:,}개는 이번 제출에서 빠집니다 (prefetch_images.py 먼저).")
    if not items:
        print("제출할 상품이 없습니다.")
        return
    cost = estimate_cost(len(items))
    print(f"제출할 상품 {len(items):,}개 / 모델 {MODEL} / 예상 비용 약 ${cost:.2f}")
    if not args.yes and input("제출할까요? yes 입력: ").strip().lower() != "yes":
        print("취소했습니다.")
        return

    c = client()
    chunk, chunk_bytes, chunk_ids = [], 0, []

    def flush():
        nonlocal chunk, chunk_bytes, chunk_ids
        if not chunk:
            return
        batch = c.messages.batches.create(requests=chunk)
        state["batches"].append({
            "id": batch.id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "item_ids": chunk_ids,
            "collected": False,
        })
        save_state(state)  # 배치마다 바로 저장 (중간에 멈춰도 ID 를 잃지 않게)
        print(f"  제출: {batch.id}  ({len(chunk):,}개, {chunk_bytes / 1024 / 1024:.0f}MB)")
        chunk, chunk_bytes, chunk_ids = [], 0, []

    for it in items:
        req, size = build_request(it)
        if chunk and (len(chunk) >= CHUNK_SIZE or chunk_bytes + size > MAX_BATCH_BYTES):
            flush()
        chunk.append(req)
        chunk_ids.append(it["item_id"])
        chunk_bytes += size
    flush()
    print(f"\n배치 ID 는 {STATE_FILE} 에 저장했습니다. 'status' 로 진행 상황을 보세요.")


def cmd_status(_args):
    state = load_state()
    if not state["batches"]:
        print("제출한 배치가 없습니다.")
        return
    c = client()
    for b in state["batches"]:
        if b.get("collected"):
            print(f"  {b['id']}  결과 받음 ({len(b['item_ids']):,}개)")
            continue
        info = c.messages.batches.retrieve(b["id"])
        rc = info.request_counts
        print(f"  {b['id']}  {info.processing_status:<11} 처리 중 {rc.processing:,} / 성공 {rc.succeeded:,} / "
              f"실패 {rc.errored:,} / 만료 {rc.expired:,} / 취소 {rc.canceled:,}")


def cmd_collect(_args):
    state = load_state()
    c = client()
    scope_of = {it["item_id"]: it["scope"] for it in read_jsonl(ITEMS_FILE)}
    done = {r["item_id"] for r in read_jsonl(OUT_FILE)}
    total_ok = total_fail = 0
    in_tok = out_tok = 0
    with OUT_FILE.open("a", encoding="utf-8") as fout, FAIL_FILE.open("a", encoding="utf-8") as ffail:
        for b in state["batches"]:
            if b.get("collected"):
                continue
            info = c.messages.batches.retrieve(b["id"])
            if info.processing_status != "ended":
                print(f"  {b['id']} 아직 처리 중 ({info.request_counts.processing:,}개 남음)")
                continue
            ok = fail = 0
            for result in c.messages.batches.results(b["id"]):
                iid = result.custom_id  # 결과 순서는 제출 순서와 다를 수 있어서 ID 로 맞춘다
                if iid in done:
                    continue
                if result.result.type != "succeeded":
                    ffail.write(json.dumps({"item_id": iid, "error": result.result.type, "batch": b["id"]}) + "\n")
                    fail += 1
                    continue
                msg = result.result.message
                in_tok += msg.usage.input_tokens
                out_tok += msg.usage.output_tokens
                text = "".join(blk.text for blk in msg.content if getattr(blk, "type", "") == "text")
                try:
                    raw_pred = parse_json(text)
                except Exception as e:
                    ffail.write(json.dumps({"item_id": iid, "error": f"parse: {e}", "batch": b["id"]}) + "\n")
                    fail += 1
                    continue
                fout.write(json.dumps({
                    "item_id": iid,
                    "scope": scope_of.get(iid),
                    "pred": clean_prediction(raw_pred),
                    "raw_pred": raw_pred,
                    "name": raw_pred.get("name") if isinstance(raw_pred.get("name"), str) else None,
                    # 답이 없거나 형식이 다르면 걸러내지 않는다 (True)
                    "in_category": raw_pred.get("in_category") is not False,
                    "model": MODEL,
                    "no_title": False,
                    "tagged_at": datetime.now().isoformat(timespec="seconds"),
                }, ensure_ascii=False) + "\n")
                done.add(iid)
                ok += 1
            b["collected"] = True
            save_state(state)
            print(f"  {b['id']}  성공 {ok:,} / 실패 {fail:,}")
            total_ok += ok
            total_fail += fail
    print(f"\n이번에 받은 결과: 성공 {total_ok:,} / 실패 {total_fail:,} → {OUT_FILE}")
    if total_ok:
        n = total_ok
        actual = (in_tok * PRICE_IN + out_tok * PRICE_OUT) / 1_000_000 * BATCH_DISCOUNT
        print(f"상품당 평균 토큰: 입력 {in_tok / n:.0f}, 출력 {out_tok / n:.0f} / 실제 비용 약 ${actual:.2f}")
    if total_fail:
        print(f"실패 목록: {FAIL_FILE}  ('submit' 을 다시 하면 실패한 상품만 재제출)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASETS), default="room")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("estimate")
    p = sub.add_parser("submit")
    p.add_argument("--yes", action="store_true", help="확인 질문 없이 제출")
    p.add_argument("--limit", type=int, default=None, help="시험용: 이 개수만 제출")
    sub.add_parser("status")
    sub.add_parser("collect")
    args = parser.parse_args()
    configure(args.dataset)
    {"estimate": cmd_estimate, "submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    main()
