"""
상품 스펙 추출: 쇼핑 도우미가 "수납 더 많은 것", "더 작은 것", "더 밝은 색"을 숫자로 비교할 수 있게
가구·패브릭 상품마다 서랍 수·선반 수·수납 정도·크기·조립·색 밝기를 뽑는다.

입력  interim/v3/items_normalized.jsonl (제목·특징·설명·크기 문자열) + out/backend/products.csv (추천 후보·품목)
출력  interim/product_specs.jsonl  (상품 1줄 = {"item_id", "category", "spec": {...}})
      out/backend/product_specs.csv (export: 백엔드 CatalogSeeder 가 product_spec 표에 적재)

실행 (interior-data 폴더에서, .env 의 ANTHROPIC_API_KEY 사용, 값은 출력하지 않음)
    python scripts/extract_specs.py sample --n 5          # 바로 5개 해 보고 결과 확인 (배치 아님)
    python scripts/extract_specs.py estimate              # 남은 상품 수·예상 비용
    python scripts/extract_specs.py submit                # Batch API 로 제출 (50% 할인)
    python scripts/extract_specs.py status
    python scripts/extract_specs.py collect               # 끝난 배치 결과를 받아 jsonl 에 더한다
    python scripts/extract_specs.py export                # → out/backend/product_specs.csv
    python scripts/extract_specs.py retry-failed          # 실패한 상품을 이미 받은 배치 답에서 고쳐 다시 읽는다 (비용 없음)
                                                          # 그래도 남은 것만 submit 으로 다시 제출
"""
import re
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

from pilot_vision import parse_json

MODEL = "claude-haiku-5-5"
ITEMS_FILE = Path("interim/v3/items_normalized.jsonl")
PRODUCTS_CSV = Path("out/backend/products.csv")
OUT_FILE = Path("interim/product_specs.jsonl")
FAIL_FILE = Path("interim/product_specs_failed.jsonl")
STATE_FILE = Path("interim/product_specs_batches.json")
EXPORT_FILE = Path("out/backend/product_specs.csv")

# 스펙 비교가 의미 있는 품목 (추천 후보만)
TARGET_CATEGORIES = {
    "Nightstands", "Dressers", "Bookcases", "Floating Shelves", "Desks", "TV Stands", "Coffee Tables",
    "Shoe Cabinets", "Buffets & Sideboards", "Vanities", "Beds", "Sofas", "Accent Chairs", "Tables", "Chairs",
    "Desk Chairs", "Stools", "Table Benches", "Wardrobes", "Table & Chair Sets", "Area Rugs", "Curtains",
    "Ceiling Lights", "Wall Mirrors", "Comforter Sets", "Mattresses",
}

PRICE_IN, PRICE_OUT = 0.10, 0.50  # $/100만 토큰 (Haiku 5.5, 표준 요금)
BATCH_DISCOUNT = 0.5
AVG_IN_TOKENS, AVG_OUT_TOKENS = 750, 140
CHUNK_SIZE = 5000

PROMPT = """You extract product specs for a furniture shop's comparison tool. Use ONLY facts written in the product text.
If a value is not stated or cannot be inferred with confidence, use null. Never guess numbers.

Category: {category}
Title: {title}
Listed dimensions: {dimensions}
Color: {color} / Material: {material}
Features:
{features}
Description: {description}

Return JSON only:
{{"width_cm": number|null, "depth_cm": number|null, "height_cm": number|null,
 "drawers": integer|null, "shelves": integer|null, "doors": integer|null,
 "storage": 0-5,
 "seats": integer|null,
 "assembly": "none"|"easy"|"hard"|null,
 "tone": 1-5|null,
 "size": "small"|"medium"|"large",
 "highlights": ["...", "..."]}}

Rules:
- Convert inches to cm (1 in = 2.54 cm), round to whole cm. width = left-right, depth = front-back, height = top-bottom.
- drawers / shelves / doors: count of that piece in ONE unit (open shelves and cubbies count as shelves). 0 if clearly none.
- storage: how much can be stored in this item compared with typical items of the same category
  (0 = no storage, 1 = very little, 3 = average, 5 = a lot). Count drawers, shelves, cabinets, under-bed storage.
- seats: people it seats (sofas, benches, table sets). null for other categories.
- assembly: none = arrives assembled, easy = simple / tool-free / under 30 min, hard = many parts or reviews of difficulty.
- tone: color lightness of the main surface (1 = white/very light, 3 = mid, 5 = black/very dark).
- size: compared with typical items of the same category.
- highlights: up to 3 short English phrases (3-6 words) of concrete, checkable selling points (e.g. "2 drawers with metal slides").
- Valid JSON only: never put a double-quote character inside a string. Write inches as "in" (e.g. "fits 60 in TV"), not 60"."""

ASSEMBLY = {"none", "easy", "hard"}
SIZES = {"small", "medium", "large"}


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


def target_ids():
    """추천 후보이면서 대상 품목인 상품 → 품목"""
    out = {}
    with PRODUCTS_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["recommendable"] == "true" and r["category"] in TARGET_CATEGORIES:
                out[r["item_id"]] = r["category"]
    return out


def load_state():
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"batches": []}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2))


def pending_ids(state):
    return {i for b in state["batches"] if not b.get("collected") for i in b["item_ids"]}


def targets(state):
    wanted = target_ids()
    done = {r["item_id"] for r in read_jsonl(OUT_FILE)}
    busy = pending_ids(state)
    items = []
    for it in read_jsonl(ITEMS_FILE):
        iid = it["item_id"]
        if iid in wanted and iid not in done and iid not in busy:
            items.append({**it, "category": wanted[iid]})
    return items, len(done), len(busy)


def clip(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def prompt_for(item):
    features = "\n".join(f"- {clip(x, 220)}" for x in (item.get("features") or [])[:8]) or "- (none)"
    description = clip(" ".join(item.get("description") or []), 700) or "(none)"
    return PROMPT.format(
        category=item["category"],
        title=clip(item.get("title"), 300),
        dimensions=item.get("dimensions") or "(none)",
        color=item.get("color") or "(none)",
        material=item.get("material") or "(none)",
        features=features,
        description=description,
    )


def num(v, lo, hi):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(x) if lo <= x <= hi else None


def count(v, hi=60):
    try:
        x = int(v)
    except (TypeError, ValueError):
        return None
    return x if 0 <= x <= hi else None


def clean_spec(raw):
    """모델 답을 정해진 범위로 거른다 (이상한 값은 null)"""
    if not isinstance(raw, dict):
        raise ValueError("JSON 객체가 아닙니다")
    storage = count(raw.get("storage"), 5)
    tone = count(raw.get("tone"), 5)
    highlights = [clip(h, 60) for h in raw.get("highlights") or [] if isinstance(h, str) and h.strip()][:3]
    return {
        "width_cm": num(raw.get("width_cm"), 1, 600),
        "depth_cm": num(raw.get("depth_cm"), 1, 600),
        "height_cm": num(raw.get("height_cm"), 1, 400),
        "drawers": count(raw.get("drawers")),
        "shelves": count(raw.get("shelves")),
        "doors": count(raw.get("doors")),
        "storage": storage,
        "seats": count(raw.get("seats"), 30),
        "assembly": raw.get("assembly") if raw.get("assembly") in ASSEMBLY else None,
        "tone": tone if tone and tone >= 1 else None,
        "size": raw.get("size") if raw.get("size") in SIZES else None,
        "highlights": highlights,
    }


INCH_MARK = re.compile(r'(?<=\d)\s?"(?=[^,}\]:\n])')
HIGHLIGHTS = re.compile(r',?\s*"highlights"\s*:\s*\[.*?\](?=\s*[,}])', re.S)


def parse_spec(text):
    """모델 답을 읽는다. 깨진 JSON 은 흔한 원인부터 고쳐 본다
    1) 인치 표시(18" wide)가 문자열 안의 따옴표를 끊은 것 → 18 in
    2) 그래도 안 되면 highlights 만 버리고 숫자 스펙은 살린다"""
    try:
        return clean_spec(parse_json(text))
    except (ValueError, json.JSONDecodeError):
        pass
    fixed = INCH_MARK.sub(" in", text)
    try:
        return clean_spec(parse_json(fixed))
    except (ValueError, json.JSONDecodeError):
        pass
    return clean_spec(parse_json(HIGHLIGHTS.sub("", fixed)))


def ask(c, item):
    msg = c.messages.create(model=MODEL, max_tokens=1024, messages=[{"role": "user", "content": prompt_for(item)}])
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return parse_spec(text)


def cmd_sample(args):
    items, _, _ = targets(load_state())
    c = client()
    for it in items[: args.n]:
        spec = ask(c, it)
        print(f"\n[{it['category']}] {clip(it['title'], 90)}")
        print(f"  크기 문자열: {it.get('dimensions')}")
        print(f"  → {json.dumps(spec, ensure_ascii=False)}")


def estimate_cost(n):
    return n * (AVG_IN_TOKENS * PRICE_IN + AVG_OUT_TOKENS * PRICE_OUT) / 1_000_000 * BATCH_DISCOUNT


def cmd_estimate(_args):
    items, done, busy = targets(load_state())
    print(f"이미 결과 있음 {done:,} / 처리 중 {busy:,} / 이번에 제출할 상품 {len(items):,}개")
    print(f"예상 비용 (Batch 50% 할인): 약 ${estimate_cost(len(items)):.2f}")


def cmd_submit(args):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    state = load_state()
    items, _, _ = targets(state)
    if args.limit:
        items = items[: args.limit]
    if not items:
        print("제출할 상품이 없습니다.")
        return
    print(f"제출할 상품 {len(items):,}개 / 모델 {MODEL} / 예상 비용 약 ${estimate_cost(len(items)):.2f}")
    if not args.yes and input("제출할까요? yes 입력: ").strip().lower() != "yes":
        print("취소했습니다.")
        return
    c = client()
    for start in range(0, len(items), CHUNK_SIZE):
        chunk = items[start: start + CHUNK_SIZE]
        requests = [
            Request(
                custom_id=it["item_id"],
                params=MessageCreateParamsNonStreaming(
                    model=MODEL, max_tokens=1024, messages=[{"role": "user", "content": prompt_for(it)}]),
            )
            for it in chunk
        ]
        batch = c.messages.batches.create(requests=requests)
        state["batches"].append({
            "id": batch.id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "item_ids": [it["item_id"] for it in chunk],
            "collected": False,
        })
        save_state(state)
        print(f"  제출: {batch.id} ({len(chunk):,}개)")
    print(f"배치 ID 는 {STATE_FILE} 에 있어요. 'status' 로 진행 상황을 보세요.")


def cmd_status(_args):
    state = load_state()
    c = client()
    for b in state["batches"]:
        if b.get("collected"):
            print(f"  {b['id']}  결과 받음 ({len(b['item_ids']):,}개)")
            continue
        rc = c.messages.batches.retrieve(b["id"]).request_counts
        print(f"  {b['id']}  처리 중 {rc.processing:,} / 성공 {rc.succeeded:,} / 실패 {rc.errored:,} / 만료 {rc.expired:,}")


def cmd_collect(_args):
    state = load_state()
    c = client()
    category = target_ids()
    done = {r["item_id"] for r in read_jsonl(OUT_FILE)}
    ok = fail = 0
    with OUT_FILE.open("a", encoding="utf-8") as fout, FAIL_FILE.open("a", encoding="utf-8") as ffail:
        for b in state["batches"]:
            if b.get("collected"):
                continue
            if c.messages.batches.retrieve(b["id"]).processing_status != "ended":
                print(f"  {b['id']} 아직 처리 중")
                continue
            for result in c.messages.batches.results(b["id"]):
                iid = result.custom_id
                if iid in done:
                    continue
                if result.result.type != "succeeded":
                    ffail.write(json.dumps({"item_id": iid, "error": result.result.type}) + "\n")
                    fail += 1
                    continue
                text = "".join(blk.text for blk in result.result.message.content if getattr(blk, "type", "") == "text")
                try:
                    spec = parse_spec(text)
                except Exception as e:
                    ffail.write(json.dumps({"item_id": iid, "error": f"parse: {e}"}) + "\n")
                    fail += 1
                    continue
                fout.write(json.dumps({"item_id": iid, "category": category.get(iid), "spec": spec, "model": MODEL},
                                      ensure_ascii=False) + "\n")
                done.add(iid)
                ok += 1
            b["collected"] = True
            save_state(state)
    print(f"성공 {ok:,} / 실패 {fail:,} → {OUT_FILE}  (실패한 상품은 submit 을 다시 하면 재제출)")


def cmd_retry_failed(_args):
    """이미 받은 배치 답을 다시 읽어, 실패했던 상품을 고친 읽기(parse_spec)로 살린다. API 호출은 결과 내려받기뿐이라 비용 없음"""
    failed = {r["item_id"] for r in read_jsonl(FAIL_FILE)}
    done = {r["item_id"] for r in read_jsonl(OUT_FILE)}
    failed -= done
    if not failed:
        print("다시 읽을 실패 상품이 없어요.")
        return
    state = load_state()
    c = client()
    category = target_ids()
    saved, still = 0, {}
    with OUT_FILE.open("a", encoding="utf-8") as fout:
        for b in state["batches"]:
            ids = failed.intersection(b["item_ids"]) - done
            if not ids:
                continue
            try:
                results = c.messages.batches.results(b["id"])
            except Exception as e:  # 오래된 배치는 결과가 지워졌을 수 있다
                print(f"  {b['id']} 결과를 받을 수 없어요: {e}")
                continue
            for result in results:
                iid = result.custom_id
                if iid not in ids:
                    continue
                if result.result.type != "succeeded":
                    still[iid] = result.result.type
                    continue
                text = "".join(blk.text for blk in result.result.message.content if getattr(blk, "type", "") == "text")
                try:
                    spec = parse_spec(text)
                except Exception as e:
                    still[iid] = f"parse: {e}"
                    continue
                fout.write(json.dumps({"item_id": iid, "category": category.get(iid), "spec": spec, "model": MODEL},
                                      ensure_ascii=False) + "\n")
                done.add(iid)
                saved += 1
    remaining = failed - done
    with FAIL_FILE.open("w", encoding="utf-8") as f:
        for iid in sorted(remaining):
            f.write(json.dumps({"item_id": iid, "error": still.get(iid, "not found in batches")}) + "\n")
    print(f"살린 상품 {saved:,}개 / 남은 실패 {len(remaining):,}개")
    if remaining:
        print("남은 것은 submit 으로 다시 제출하세요 (고친 안내문으로 나가요).")


COLUMNS = ["item_id", "width_cm", "depth_cm", "height_cm", "drawers", "shelves", "doors", "storage", "seats",
           "assembly", "tone", "size", "highlights"]


def cmd_export(_args):
    rows = read_jsonl(OUT_FILE)
    EXPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with EXPORT_FILE.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            s = r["spec"]
            w.writerow([r["item_id"]] + ["" if s.get(k) is None else s[k] for k in COLUMNS[1:-1]]
                       + ["|".join(h.replace("|", "/") for h in s.get("highlights", []))])
    print(f"{len(rows):,}개 → {EXPORT_FILE}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=5)
    sub.add_parser("estimate")
    p = sub.add_parser("submit")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--yes", action="store_true")
    sub.add_parser("status")
    sub.add_parser("collect")
    sub.add_parser("export")
    sub.add_parser("retry-failed")
    args = parser.parse_args()
    {"sample": cmd_sample, "estimate": cmd_estimate, "submit": cmd_submit, "status": cmd_status,
     "collect": cmd_collect, "export": cmd_export, "retry-failed": cmd_retry_failed}[args.cmd](args)


if __name__ == "__main__":
    main()
