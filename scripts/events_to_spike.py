"""
행동 기록 → 재학습 입력 (팀 공통 약속 ③, 재학습 고리의 데이터 쪽 입구)

  fetch   : 백엔드 내부 API에서 하루(UTC)치 행동 기록을 받아 logs/interior/{yyyy-mm-dd}.jsonl 로 저장
  convert : logs/interior/*.jsonl 의 클릭·저장을 SPiKE interactions.jsonl 형식으로 바꾼다
            리뷰가 없으므로 "어떤 공간에서, 어떤 기준 상품과 함께, 무엇을 했는지" 문장을 만들어 리뷰 칸에 넣고
            review_source = "generated" 로 실제 리뷰와 구분한다 (팀원 확인: 사용자·상품과 분명히 연결되는 텍스트면 됨)

규칙
  - 노출(impression)은 학습에 넣지 않는다 (약속 ③). 클릭·저장만
  - 같은 (사용자, 상품)은 한 줄로 합치고, 저장이 있으면 저장 문장을 쓴다
  - 점수 규칙의 추천 이유는 문장에 넣지 않는다. 모델이 사용자 선호 대신 우리 규칙을 배우는 순환을 피하기 위해서
  - rating 은 비워 둔다 (null). 팀원과 처리 방식을 정하면 --rating 으로 채운다

실행 (interior-data 폴더에서, 백엔드가 떠 있는 상태):
    .venv/bin/python scripts/events_to_spike.py fetch --date 2026-12-01
    .venv/bin/python scripts/events_to_spike.py fetch --days 7          # 오늘부터 거꾸로 7일
    .venv/bin/python scripts/events_to_spike.py convert                 # → interim/feedback/interactions_generated.jsonl
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

LOG_DIR = Path("logs/interior")
OUT_FILE = Path("interim/feedback/interactions_generated.jsonl")
PRODUCTS = Path("out/backend/products.csv")  # 백엔드에 적재한 카탈로그 (상품명)


def cmd_fetch(args):
    from dotenv import load_dotenv
    load_dotenv()  # INTERIOR_INTERNAL_TOKEN (백엔드와 같은 값, 출력하지 않음)
    token = os.environ.get("INTERIOR_INTERNAL_TOKEN", "")
    headers = {"X-Internal-Token": token} if token else {}
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    days = [date.fromisoformat(args.date)] if args.date else \
        [datetime.now(timezone.utc).date() - timedelta(days=i) for i in range(args.days)]
    for d in days:
        resp = requests.get(f"{args.api}/internal/interaction-events", params={"date": d.isoformat()},
                            headers=headers, timeout=30)
        if resp.status_code == 401:
            raise SystemExit("백엔드가 거절했습니다 (401). interior-data/.env 의 INTERIOR_INTERNAL_TOKEN 이 백엔드 값과 같은지 확인하세요")
        resp.raise_for_status()
        rows = resp.json()
        path = LOG_DIR / f"{d.isoformat()}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        kinds = defaultdict(int)
        for r in rows:
            kinds[r["eventType"]] += 1
        print(f"{d}  {len(rows):>5}건 {dict(kinds)} → {path}")


def load_names():
    names = {}
    if PRODUCTS.exists():
        with PRODUCTS.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                names[row["item_id"]] = row["name"]
    return names


def room_phrase(api, analysis_id, cache):
    """분석 번호 → "a Minimalist, Modern room with White, Brown tones" (못 읽으면 None)"""
    if not analysis_id:
        return None
    if analysis_id not in cache:
        try:
            resp = requests.get(f"{api}/api/v1/room-analyses/{analysis_id}", timeout=10)
            profile = resp.json().get("profile") if resp.ok else None
        except requests.RequestException:
            profile = None
        phrase = None
        if profile and (profile.get("styles") or profile.get("colors")):
            styles = ", ".join(profile.get("styles") or []) or "a"
            colors = ", ".join(profile.get("colors") or [])
            phrase = f"a {styles} room" + (f" with {colors} tones" if colors else "")
        cache[analysis_id] = phrase
    return cache[analysis_id]


def sentence(action, room, anchor_name):
    verb = "Saved this product" if action == "save" else "Looked at this product in detail"
    parts = [verb]
    if room:
        parts.append(f"while decorating {room}")
    if anchor_name:
        parts.append(f"to go with the {anchor_name}")
    return " ".join(parts) + "."


def cmd_convert(args):
    files = sorted(LOG_DIR.glob("*.jsonl"))
    if not files:
        print(f"{LOG_DIR} 에 로그가 없습니다. 먼저 fetch 하세요.")
        return
    names = load_names()
    room_cache = {}
    # (사용자, 상품) → 가장 강한 행동 (저장 > 클릭), 가장 이른 시각, 공간·기준 상품
    pairs = {}
    n_events = 0
    for path in files:
        for line in path.open(encoding="utf-8"):
            e = json.loads(line)
            if e["eventType"] not in ("click", "save"):
                continue
            n_events += 1
            key = (e["userId"], e["itemId"])
            ts = int(datetime.fromisoformat(e["occurredAt"].replace("Z", "+00:00")).timestamp())
            cur = pairs.get(key)
            strength = 2 if e["eventType"] == "save" else 1
            if cur is None or strength > cur["strength"]:
                pairs[key] = {
                    "strength": strength, "action": e["eventType"],
                    "timestamp": min(ts, cur["timestamp"]) if cur else ts,
                    "analysisId": (e.get("context") or {}).get("analysisId"),
                    "anchor": e.get("anchorItemId"),
                }
            elif cur is not None:
                cur["timestamp"] = min(cur["timestamp"], ts)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for (user, item), p in pairs.items():
            room = room_phrase(args.api, p["analysisId"], room_cache)
            anchor_name = names.get(p["anchor"]) if p["anchor"] else None
            f.write(json.dumps({
                "user_id": user,
                "item_id": item,
                "review": sentence(p["action"], room, anchor_name),
                "timestamp": p["timestamp"],
                "rating": args.rating,
                "review_source": "generated",
            }, ensure_ascii=False) + "\n")
    saves = sum(1 for p in pairs.values() if p["action"] == "save")
    print(f"클릭·저장 {n_events}건 → (사용자, 상품) {len(pairs)}쌍 (저장 {saves}, 클릭만 {len(pairs) - saves}) → {OUT_FILE}")
    for (user, item), p in list(pairs.items())[:3]:
        print("  예:", sentence(p["action"], room_cache.get(p["analysisId"]), names.get(p["anchor"]) if p["anchor"] else None))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8080")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--date", default=None, help="YYYY-MM-DD (UTC)")
    p.add_argument("--days", type=int, default=1, help="--date 가 없으면 오늘부터 거꾸로 며칠")
    c = sub.add_parser("convert")
    c.add_argument("--rating", type=float, default=None, help="생성 상호작용에 넣을 평점 (기본: 비움)")
    args = parser.parse_args()
    {"fetch": cmd_fetch, "convert": cmd_convert}[args.cmd](args)


if __name__ == "__main__":
    main()
