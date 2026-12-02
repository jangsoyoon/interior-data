"""
공간 가중치 평가 사진(eval-rooms/)을 Claude 공간 분석으로 다시 분석해 저장한다.

과제 파일(interim/room_eval_pool.json)의 공간 분석은 과제를 만들 때의 Qwen 결과다.
워커가 Claude 로 바뀌었으니, 평가도 같은 분석기로 맞춰 "전부 Claude" 기준으로 비교한다.
분석기는 워커와 같은 것(room_worker.ClaudeRoomAnalyzer)을 그대로 쓴다.

출력: interim/room_eval_profiles_claude.json  ({사진 파일 이름: {"styles", "colors", "finishes", "materials"}})

실행 (interior-data 폴더에서):
    .venv/bin/python scripts/analyze_eval_rooms.py
    KG_DIR=out/interior_v3_dining/raw .venv/bin/python scripts/eval_room_weights.py --rescore \\
        --room-profiles interim/room_eval_profiles_claude.json
"""
import json
from pathlib import Path

from room_worker import ClaudeRoomAnalyzer

ROOM_DIR = Path("eval-rooms")
POOL_FILE = Path("interim/room_eval_pool.json")
OUT_FILE = Path("interim/room_eval_profiles_claude.json")


def main():
    photos = sorted({p["photo"] for p in json.loads(POOL_FILE.read_text(encoding="utf-8"))})
    qwen = {p["photo"]: p["room"] for p in json.loads(POOL_FILE.read_text(encoding="utf-8"))}
    analyzer = ClaudeRoomAnalyzer("claude-haiku-5-5", with_clip=False)
    profiles = {}
    for name in photos:
        profile = analyzer.analyze(ROOM_DIR / name)
        profiles[name] = {k: sorted(v) if isinstance(v, (set, list)) else v for k, v in profile.items()}
        print(f"{name}\n  Qwen   {qwen[name]}\n  Claude {profiles[name]}")
    OUT_FILE.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT_FILE}")


if __name__ == "__main__":
    main()
