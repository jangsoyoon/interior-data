"""
원하는 스타일 + 목록의 "지금 공간 어울림" 배수 평가 과제를 만든다.

무엇을 재나
  원하는 스타일 사진 속 가구의 + 를 누르면 그 가구와 닮은 상품이 나온다. 여기에 지금 공간 가구와
  색·마감·소재가 맞는 상품을 조금 더 앞으로 당기는 보조 점수(CURRENT_ROOM)를 넣었다 (기본 배수 0.3).
  배수를 0 / 0.15 / 0.3 / 0.5 / 0.8 / 1.2 로 바꿨을 때 순위가 좋아지는지 사람(또는 Claude) 판단으로 잰다.

과정
  1. eval-rooms/<공간>/mood_pairs.json 의 (지금 공간 사진, 원하는 스타일 사진) 쌍을 백엔드에 올려 분석한다
     (워커가 켜져 있어야 한다. 한 번 올린 쌍은 interim/moodfit/analyses.json 에 기억해 다시 올리지 않는다)
  2. 원하는 스타일 사진 속 가구 품목마다 백엔드에 닮은 상품 50개를 점수 성분과 함께 묻는다 (explain=true)
  3. CURRENT_ROOM 성분은 배수에 비례하므로, 다른 성분 합(base)과 배수 1일 때 값(unit)으로 나눠 저장한다
     → 배수 w 의 점수 = base + w × unit 으로 다시 줄 세울 수 있다
  4. 배수마다 상위 5개를 모으고 무작위 2개를 더해 섞는다 (점수·출처는 판단하는 쪽에 보이지 않는다)

한계: 후보는 배수 0.3 기준 상위 50개 안에서만 다시 줄 세운다. 배수를 크게 바꾸면 50위 밖에서
      올라올 상품이 빠질 수 있다 (배수 1.2 에서도 보조 점수는 최대 7.8점이라 영향은 작다)

출력: interim/moodfit/pool.json
실행 (interior-data 폴더에서, 백엔드·워커가 켜진 상태):
    python -u scripts/make_moodfit_task.py
    python -u scripts/make_moodfit_task.py --api http://localhost:8080 --spaces bedroom desk
"""
import argparse
import json
import random
import time
from pathlib import Path

import requests

OUT_DIR = Path("interim/moodfit")
POOL_FILE = OUT_DIR / "pool.json"
ANALYSES_FILE = OUT_DIR / "analyses.json"
WEIGHTS = [0.0, 0.15, 0.3, 0.5, 0.8, 1.2]
SERVED_WEIGHT = 0.3   # 백엔드 기본값 (CompatibilityWeights.currentRoomFit). 설정으로 바꿨다면 --served-weight
TOP = 5
N_RANDOM = 2
FETCH = 50


def session(api):
    """POST 는 CSRF 토큰이 필요하다: 아무 GET 으로 XSRF-TOKEN 쿠키를 받아 같은 값을 헤더로 보낸다 (웹 화면과 같은 방식)"""
    s = requests.Session()
    s.get(f"{api}/api/v1/auth/providers", timeout=10)
    s.headers["X-XSRF-TOKEN"] = s.cookies.get("XSRF-TOKEN", "")
    return s


def upload(http, api, room, mood, space):
    with open(room, "rb") as r, open(mood, "rb") as m:
        res = http.post(f"{api}/api/v1/room-analyses",
                        files={"roomPhoto": (room.name, r, "image/jpeg"), "moodPhoto": (mood.name, m, "image/jpeg")},
                        data={"space": space, "roomFor": "adult"}, timeout=60)
    res.raise_for_status()
    return res.json()["analysisId"]


def wait_done(api, analysis_id, timeout=300):
    started = time.time()
    while time.time() - started < timeout:
        a = requests.get(f"{api}/api/v1/room-analyses/{analysis_id}", timeout=30).json()
        if a["status"] in ("DONE", "FAILED"):
            return a
        time.sleep(3)
    raise TimeoutError(f"{analysis_id} 분석이 {timeout}초 안에 끝나지 않았어요 (워커가 켜져 있나요?)")


def split_score(item, served_weight):
    parts = item.get("components") or []
    current = sum(p["points"] for p in parts if p["kind"] == "CURRENT_ROOM")
    base = sum(p["points"] for p in parts if p["kind"] != "CURRENT_ROOM")
    unit = current / served_weight if served_weight > 0 else 0.0
    return base, unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8080")
    ap.add_argument("--spaces", nargs="+", default=["bedroom"])
    ap.add_argument("--served-weight", type=float, default=SERVED_WEIGHT)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    analyses = json.loads(ANALYSES_FILE.read_text()) if ANALYSES_FILE.exists() else {}
    http = session(args.api)

    pool = []
    for space in args.spaces:
        photo_dir = Path(f"eval-rooms/{space}")
        pairs_file = photo_dir / "mood_pairs.json"
        if not pairs_file.exists():
            print(f"{pairs_file} 가 없어 {space} 는 건너뛰어요")
            continue
        for room_name, mood_name in json.loads(pairs_file.read_text()).items():
            key = f"{space}/{room_name}+{mood_name}"
            if key not in analyses:
                analyses[key] = upload(http, args.api, photo_dir / room_name, photo_dir / mood_name, space)
                ANALYSES_FILE.write_text(json.dumps(analyses, ensure_ascii=False, indent=1))
            analysis = wait_done(args.api, analyses[key])
            if analysis["status"] != "DONE":
                print(f"{key}: 분석 실패, 건너뜀")
                continue
            furniture = analysis["profile"].get("furniture") or []
            current = [f for f in furniture if (f.get("source") or "room") == "room"]
            moods = [f for f in furniture if f.get("source") == "mood"]
            if not current:
                print(f"{key}: 지금 공간 가구를 못 찾아 보조 점수가 늘 0 → 건너뜀")
                continue
            seen = set()
            for piece in moods:
                cat = piece["category"]
                if cat in seen:
                    continue
                seen.add(cat)
                res = requests.get(f"{args.api}/api/v1/room-analyses/{analyses[key]}/mood-pieces/similar",
                                   params={"category": cat, "limit": FETCH, "explain": "true"}, timeout=60)
                if res.status_code != 200:
                    print(f"{key} {cat}: {res.status_code}, 건너뜀")
                    continue
                items = res.json()["items"]
                cands = []
                for it in items:
                    base, unit = split_score(it, args.served_weight)
                    cands.append({"item_id": it["itemId"], "name": it["name"], "image_url": it["imageUrl"],
                                  "base": round(base, 4), "unit": round(unit, 4)})
                if not any(c["unit"] > 0 for c in cands):
                    print(f"{key} {cat}: 지금 공간과 겹치는 후보가 없어 배수와 상관없음 → 건너뜀")
                    continue
                picked = {}
                for w in WEIGHTS:
                    ranked = sorted(cands, key=lambda c: c["base"] + w * c["unit"], reverse=True)
                    for c in ranked[:TOP]:
                        picked[c["item_id"]] = c
                rest = [c for c in cands if c["item_id"] not in picked]
                for c in random.sample(rest, min(N_RANDOM, len(rest))):
                    picked[c["item_id"]] = c
                shown = list(picked.values())
                random.shuffle(shown)
                pool.append({
                    "task": f"{key}#{cat}",
                    "analysis_id": analyses[key],
                    "room_photo": str(photo_dir / room_name),
                    "mood_photo": str(photo_dir / mood_name),
                    "category": cat,
                    "mood_box": piece.get("box"),
                    "current_pieces": [{k: f.get(k) for k in ("category", "colors", "finishes", "materials")} for f in current],
                    "candidates": shown,
                })
                print(f"{key} {cat}: 후보 {len(shown)}개 (보조 점수 있는 후보 {sum(c['unit'] > 0 for c in shown)}개)")

    POOL_FILE.write_text(json.dumps({"weights": WEIGHTS, "served_weight": args.served_weight, "tasks": pool},
                                    ensure_ascii=False, indent=1))
    print(f"\n과제 {len(pool)}개, 판단할 후보 {sum(len(t['candidates']) for t in pool)}개 → {POOL_FILE}")


if __name__ == "__main__":
    main()
