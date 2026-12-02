#!/bin/bash
# 방 꾸미기 태깅부터 v3 합본·백엔드 내보내기·방 꾸미기 SPiKE 데이터셋까지 한 번에 (사람 없이 밤새 실행용)
#
# 실행 (interior-data 폴더에서, 맥북 전원 연결 + 덮개 열어 둔 채로):
#     nohup caffeinate -i bash scripts/run_overnight.sh > overnight.log 2>&1 &
# 진행 확인:  tail -f overnight.log
#
# 단계마다 "=== [시각] 단계" 줄을 남기고, 실패하면 거기서 멈춘다 (그 뒤 단계는 앞 결과가 필요해서).
# 배치는 이미 제출·결과 받은 상품을 건너뛰므로, 중간에 멈춰도 같은 명령으로 다시 실행하면 이어서 한다.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
VALIDATE=../swacademy-mySPiKE-mainproject/validate_dataset.py
KG_FLAGS="--max-styles 1 --drop-default-glossy --link-base-color --merge-small-categories"

step() { echo; echo "=== [$(date '+%H:%M:%S')] $*"; }

wait_batches() {
  # 처리 중인 배치가 없어질 때까지 2분마다 확인 (일시적 네트워크 오류는 넘어감)
  while true; do
    out=$($PY scripts/tag_vision_claude.py status 2>&1 || true)
    if ! echo "$out" | grep -q "in_progress\|canceling"; then
      echo "$out" | tail -3
      break
    fi
    echo "[$(date '+%H:%M')] 처리 중 배치 $(echo "$out" | grep -c 'in_progress')개"
    sleep 120
  done
}

collect() {
  for i in 1 2 3; do
    $PY scripts/tag_vision_claude.py collect && return 0
    echo "결과 받기 실패, 1분 뒤 다시 ($i/3)"; sleep 60
  done
  return 1
}

step "방 꾸미기 CLIP 임베딩 시작 (배치와 동시에, 로그: interim/room_embed.log)"
$PY -u scripts/embed_images.py --items interim/room/items_normalized.jsonl \
    --out-prefix interim/room/image_emb > interim/room_embed.log 2>&1 &
EMBED_PID=$!

step "방 꾸미기 배치 제출"
$PY scripts/tag_vision_claude.py submit --yes

step "배치 처리 기다리기"
wait_batches
step "결과 받기"
collect

step "실패·만료 상품 다시 제출 (있으면 한 번)"
$PY scripts/tag_vision_claude.py submit --yes
wait_batches
collect
$PY scripts/tag_vision_claude.py estimate

step "CLIP 임베딩 끝나기 기다리기"
wait $EMBED_PID
tail -3 interim/room_embed.log

step "v3 합본 (다이닝 + 방 꾸미기, 백엔드 카탈로그용)"
$PY scripts/build_v3.py
DATA_DIR=interim/v3 $PY scripts/build_kg.py --all-items --include-uninteracted $KG_FLAGS \
    --names interim/v3/item_names.json --out-dir out/interior_v3/raw

step "백엔드 내보내기 (기존 out/backend 는 out/backend_v2_backup 으로 백업)"
if [ -d out/backend ] && [ ! -d out/backend_v2_backup ]; then cp -R out/backend out/backend_v2_backup; fi
DATA_DIR=interim/v3 KG_DIR=out/interior_v3/raw $PY scripts/export_backend.py
$PY - <<'EOF'
import csv, json
off = set(json.load(open("interim/v3/off_category.json")))
rows = list(csv.DictReader(open("out/backend/products.csv", encoding="utf-8")))
bad = [r["item_id"] for r in rows if r["item_id"] in off and r["recommendable"] != "false"]
print(f"품목이 아니라고 본 상품 {len(off):,}개 중 products.csv 에 있는 것 "
      f"{sum(r['item_id'] in off for r in rows):,}개, recommendable=false 가 아닌 것 {len(bad)}개")
assert not bad, bad[:5]
EOF

step "방 꾸미기 v1 SPiKE 데이터셋 (k-core 상호작용만)"
$PY scripts/build_v3.py --room-only
DATA_DIR=interim/v3_room $PY scripts/build_kg.py --all-items $KG_FLAGS --drop-default-matte \
    --names interim/v3_room/item_names.json --out-dir out/interior_room_v1/raw
python3 "$VALIDATE" out/interior_room_v1/raw > out/interior_room_v1/validate.txt 2>&1 || echo "검증 에러 있음 (validate.txt 확인)"
head -12 out/interior_room_v1/validate.txt

step "끝"
