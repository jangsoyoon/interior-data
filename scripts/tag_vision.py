"""
전체 상품(약 2.4만 개)에 대해 이미지로 스타일·마감·색상·소재를 태깅한다.

- 중간에 멈춰도 다시 실행하면 이미 처리한 상품은 건너뛰고 이어서 처리한다.
- 결과는 한 줄씩 바로 파일에 기록한다 (멈춰도 처리한 만큼은 남음).
- 실패한 상품은 별도 파일에 기록하고, 다시 실행하면 재시도한다.

실행 (interior-data 폴더에서):
    caffeinate -i python -u scripts/tag_vision.py
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

# 파일럿 스크립트의 프롬프트·이미지 캐시·호출·정리 함수를 그대로 재사용
from pilot_vision import (
    call_local,
    clean_prediction,
    load_image,
    parse_json,
)

ITEMS_FILE = Path("interim/items_normalized.jsonl")
OUT_FILE = Path("interim/vision_tags.jsonl")
FAIL_FILE = Path("interim/vision_failures.jsonl")
DEFAULT_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"


# ① 이미 처리한 상품 ID 읽기 (이어서 하기)
def load_done_ids(out_file):
    if not out_file.exists():
        return set()
    done = set()
    with out_file.open(encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["item_id"])
            except (json.JSONDecodeError, KeyError):
                continue  # 강제 종료로 마지막 줄이 깨졌을 수 있음
    return done


# ② 처리할 상품 목록 (이미지 URL이 있고, 아직 안 한 것)
def load_targets(done_ids, limit=None, scope=None):
    targets = []
    with ITEMS_FILE.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item["item_id"] in done_ids or not item.get("image_url"):
                continue
            if scope and item["scope"] != scope:
                continue
            targets.append(item)
            if limit and len(targets) >= limit:
                break
    return targets


def format_eta(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, _ = divmod(rem, 60)
    return f"{h}시간 {m}분"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="테스트용: 이번 실행에서 처리할 최대 개수")
    parser.add_argument("--scope", default=None, help="이 범위만 처리 (예: dining_furniture)")
    parser.add_argument("--no-title", action="store_true", help="상품명 없이 이미지만으로 태깅")
    parser.add_argument("--out", default=None, help="결과 파일 경로 (기본: interim/vision_tags.jsonl)")
    args = parser.parse_args()

    out_file = Path(args.out) if args.out else OUT_FILE
    fail_file = out_file.with_name(out_file.stem + "_failures.jsonl") if args.out else FAIL_FILE

    done_ids = load_done_ids(out_file)
    targets = load_targets(done_ids, args.limit, args.scope)
    print(f"결과 파일: {out_file} / 상품명 사용: {'아니오' if args.no_title else '예'}")
    print(f"이미 처리: {len(done_ids):,}개 / 이번에 처리할 상품: {len(targets):,}개")
    if not targets:
        print("처리할 상품이 없습니다.")
        return

    # ③ 모델은 한 번만 로딩
    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    model, processor = load(args.model)
    config = load_config(args.model)

    started = time.time()
    ok = failed = 0

    # ④ 한 개씩 처리하고 바로 기록 (append 모드 + 매 줄 flush)
    with out_file.open("a", encoding="utf-8") as fout, fail_file.open("a", encoding="utf-8") as ffail:
        for idx, item in enumerate(targets, 1):
            try:
                image_path = load_image(item)
                title = "(not provided - judge from the image only)" if args.no_title else item["title"]
                text, _ = call_local(model, processor, config, image_path, title)
                raw_pred = parse_json(text)
                pred = clean_prediction(raw_pred)
                record = {
                    "item_id": item["item_id"],
                    "scope": item["scope"],
                    "pred": pred,
                    "raw_pred": raw_pred,
                    "model": args.model,
                    "no_title": args.no_title,
                    "tagged_at": datetime.now().isoformat(timespec="seconds"),
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                ok += 1
            except Exception as e:
                ffail.write(json.dumps({"item_id": item["item_id"], "error": str(e)}, ensure_ascii=False) + "\n")
                ffail.flush()
                failed += 1

            # ⑤ 100개마다 진행 상황과 남은 시간
            if idx % 100 == 0 or idx == len(targets):
                elapsed = time.time() - started
                per_item = elapsed / idx
                remaining = per_item * (len(targets) - idx)
                print(
                    f"[{idx:,}/{len(targets):,}] 성공 {ok:,} / 실패 {failed:,} | "
                    f"상품당 {per_item:.2f}초 | 남은 시간 약 {format_eta(remaining)}"
                )

    print(f"\n완료: 성공 {ok:,} / 실패 {failed:,}")
    print(f"결과: {out_file}")
    if failed:
        print(f"실패 목록: {fail_file}  (다시 실행하면 실패한 상품만 재시도합니다)")


if __name__ == "__main__":
    main()
