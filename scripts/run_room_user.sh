#!/bin/zsh
# 방 사진 → 사용자 벡터 평가 전체 (API 한도가 풀린 뒤 실행). 끊겨도 다시 돌리면 이어서 한다.
#   (A) 팀원 상품 벡터 / (A) 사진 글 상품 벡터(C) / (B) 팀원 상품 벡터
set -e
cd "$(dirname "$0")/.."
P="env PYTHONPATH=scripts .venv/bin/python scripts/room_user_fit.py"
$=P gen-a
$=P gen-b
$=P gen-c
$=P project --name A
$=P project --name B
$=P project-c
TEAM=out/spike/interior_room_v4b_layer2_text/item_text_emb.f32
$=P eval --user interim/room_user/A_avg3 --items $TEAM --label "(A) 팀원 상품 벡터" --out interim/v4eval/report_room_user_A_team.txt
$=P eval --user interim/room_user/A_avg3 --items interim/room_user/C_avg3.f32 --label "(A) 사진 글 상품 벡터" --out interim/v4eval/report_room_user_A_photo.txt
$=P eval --user interim/room_user/B_avg3 --items $TEAM --label "(B) 팀원 상품 벡터" --out interim/v4eval/report_room_user_B_team.txt
echo "=== 끝"
