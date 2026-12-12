# interior-data

인테리어 추천 서비스 **룸메이트**의 데이터 저장소입니다.
아마존 리뷰 데이터로 다이닝·방 꾸미기 카탈로그를 만들고, 상품 사진에 속성 태그를 붙이고, SPiKE 학습용 지식그래프를 만들고, 추천을 평가해서, 백엔드가 읽을 파일로 내보냅니다. 공간 사진 분석 워커(`scripts/room_worker.py`)도 여기 있습니다.

| 저장소 | 역할 |
|---|---|
| **interior-data** (여기) | 데이터 준비, 태깅, 지식그래프, 평가, 백엔드용 내보내기, 공간 사진 분석 워커 |
| interior-api | 백엔드 (Spring). `out/backend`와 SPiKE 벡터를 읽고 워커를 실행 |
| interior-web | 프론트엔드 (Next.js) |
| swacademy-mySPiKE-mainproject | SPiKE 모델 학습 (팀원) |

세 저장소(interior-api, interior-data, interior-web)는 같은 상위 폴더에 두어야 합니다. 백엔드의 `scripts/dev.sh`가 `../interior-data`를 찾습니다.

## 저장소에 없는 것

데이터와 결과물은 용량이 크고, 일부는 재배포가 안 되어서 깃에 올리지 않습니다(`.gitignore`). 클론하면 스크립트, 보고서, 라벨 파일만 받습니다.

| 폴더 | 내용 | 구하는 방법 |
|---|---|---|
| `raw/` | 아마존 리뷰 2023 원본(카테고리별 리뷰·상품 정보), Unsplash 사진 | 원본 사이트에서 다시 받기 |
| `images/` | 상품 대표 사진 약 9만 장 | `scripts/prefetch_images.py` |
| `interim/` | 중간 파일 | 스크립트로 다시 만들기 |
| `out/` | 지식그래프, SPiKE 벡터, 백엔드용 파일 | 따로 전달 |
| `room-photos/` | 사용자가 올린 공간 사진 (워커가 읽음) | 서비스 실행 중 생김 |
| `archive/` | 지금은 쓰지 않는 예전 결과물. 원래 경로는 `archive/MOVED.txt` | 정리하는 사람만 |
| `.env` | API 키 | 아래 「환경」 |

## 서비스가 읽는 파일

이 파일들은 경로를 바꾸면 안 됩니다. 바꾸면 interior-api의 `.env`도 같이 고쳐야 합니다.

| 경로 | 읽는 곳 |
|---|---|
| `out/backend/` 전체 | 백엔드 카탈로그 적재 (상품, 품목 짝, 이미지 벡터, 리뷰, 보드 등) |
| `out/spike/interior_dining_v3/` | 백엔드 `INTERIOR_SPIKE_DIRS` (다이닝 학습 벡터) |
| `out/spike/interior_room_v4b_mu3_photo/` | 백엔드 `INTERIOR_SPIKE_DIRS` (방 꾸미기 학습 벡터) |
| `scripts/room_worker.py`와 그것이 불러오는 스크립트 | 백엔드 `scripts/dev.sh`가 실행하는 공간 사진 분석 워커 |
| `.venv/` | 워커 실행 환경. 지우면 다시 만들 때까지 사진 분석이 멈춤 |
| `logo_roomate.svg` | 로고 원본 |

## 최종 버전

| | 데이터 | 모델 |
|---|---|---|
| 다이닝 | `out/interior_v3_dining` (상품 24,278 / 사용자 26,111) | `out/spike/interior_dining_v3` (20261202-161604_spike) |
| 방 꾸미기 | `out/interior_v4b_room_mu3` (상품 19,181 / 사용자 54,457) | `out/spike/interior_room_v4b_mu3_photo` (20261209-170656_spike-ar007+photo) |
| 백엔드 카탈로그 | `out/interior_v4a` 지식그래프 → `out/backend` (상품 75,555 / 추천 대상 35,288) | |

학습 결과는 루트의 `SPiKE_interior_*_학습_결과_보고서.pdf`와 `results_*.md`, 평가 결과는 `interim/v4eval/report_*.txt`에 있습니다.

## 환경

```bash
python3 -m venv .venv
.venv/bin/pip install anthropic python-dotenv numpy pandas pillow requests torch transformers neo4j
.venv/bin/pip install mlx mlx-vlm   # 워커를 로컬 모델(Apple Silicon)로 돌릴 때
```

`.env` (값은 각자 발급, 커밋 금지): `cp .env.example .env` 로 만들고 채운다

| 변수 | 쓰는 곳 |
|---|---|
| `ANTHROPIC_API_KEY` | Claude 태깅, 프로필 글, 대리 라벨, 워커의 Claude 분석 |
| `ANTHROPIC_WORKSPACE_ID` | 키가 워크스페이스에 묶여 있지 않을 때 요청 헤더 (`anthropic-workspace-id`)로 보냄 |
| `UNSPLASH_ACCESS_KEY` | `seed_boards.py`, `unsplash_scenes.py` |
| `DATA_GO_KR_SERVICE_KEY` | `g2b_catalog.py` (조달청 상품) |
| `INTERIOR_INTERNAL_TOKEN` | 워커 → 백엔드 알림. **`interior-api/.env` 와 같은 값** (각자 아무 긴 문자열, 팀 공유 불필요). 비우거나 다르면 서버가 거절해 분석 결과가 반영되지 않음 |
| `NEO4J_URI`·`NEO4J_USER`·`NEO4J_PASSWORD` | `load_neo4j.py` (선택, 그래프 보기). URI·USER 는 비우면 `bolt://localhost:7687`·`neo4j` |

스크립트는 저장소 루트에서 실행합니다. 서로 불러오는 스크립트가 있어서 `PYTHONPATH=scripts`를 붙입니다.

```bash
PYTHONPATH=scripts .venv/bin/python scripts/<스크립트>.py
```

## 스크립트 지도

각 파일 맨 위 설명에 입력·출력·실행 예가 있습니다.

**카탈로그 만들기**
- 다이닝: `filter_items.py` → `filter_reviews.py` → `save_final.py`, 속성 값 정리 `normalize.py`
- 방 꾸미기: `room_scope.py` (같은 과정을 한 파일로), 사용자 최소 리뷰 3건 버전은 `room_scope_mu3.py`
- 조달청 국내 상품: `g2b_catalog.py` → `g2b_to_catalog.py` → `g2b_tag.py`, 품목 짝 `kr_complements.py`

**사진 태깅과 벡터**
- `prefetch_images.py` (사진 받기), `embed_images.py` (CLIP 이미지 벡터)
- `tag_vision.py` (로컬 모델), `tag_vision_claude.py` (Claude Haiku + Batches API): 스타일·마감·색·소재
- `audience_tags.py` (어른·아이·아기), `fix_names.py` (상품명)

**지식그래프 (SPiKE 입력)**
- `build_kg.py`: SPiKE 제출용 5개 파일 (interactions, items, auxs, kg, relations)
- `build_v3.py` (다이닝 + 방 합치기), `reclassify_parent_categories.py` (v4a), `add_complement_relations.py` (v4b, 품목 짝 관계)
- `load_neo4j.py`: Neo4j에 올려 눈으로 보기

**SPiKE 텍스트·사진 투영 (팀원 투영기와 함께)**
- `photo_profiles_v1.py`: 상품 사진 → 프로필 글 생성 → 투영
- `photo_projector_train.py`, `room_projector_train.py`: 사진 글 전용 투영기 학습 데이터 (평가 상품이 섞이지 않게)
- `average_vectors.py`, `pack_text_vectors.py`, `room_catalog_vectors.py`

**백엔드로 내보내기** (`out/backend/`)
- `export_backend.py` (상품, 품목 짝, 이미지 벡터), `product_prices.py` (시연용 가격)
- `export_product_reviews.py`, `export_reviewers.py`, `export_descriptions.py`, `extract_specs.py`
- `demo_accounts.py` (시연 회원), `seed_boards.py` (집구경 보드)
- `events_to_spike.py`: 서비스 행동 기록 → 재학습 입력

**평가**
- 과제 만들기: `make_fit_task.py`, `make_room_eval_task.py`, `make_bedroom_eval_task.py`, `make_similar_task.py`, `make_moodfit_task.py`, `make_stl_similar.py`
- 평가: `eval_fit_labels.py`, `eval_room_weights.py`, `eval_bedroom_weights.py`, `compare_dining_vectors.py`, `eval_midterm.py`, `eval_personal.py`, `room_pair_fit.py`, `room_user_fit.py`, `eval_holdout_e230.py`, `eval_photo_projector.py`, `eval_assistant.py`
- 라벨 화면: 루트의 `*_label_tool.html`, 라벨 결과: `*_labels.json`

**공간 사진 분석 워커**
- `room_worker.py`: 백엔드가 맡긴 공간 사진을 분석해 스타일·색·마감·소재와 가구 목록(+위치)을 돌려줌. 값 이름은 상품 태그(`pilot_vision.py`의 목록)와 같음
- 백엔드에서 `scripts/dev.sh`로 함께 실행

## 데이터 이용 주의

- **아마존 리뷰 2023**: 연구용 공개 데이터. 원본과 상품 사진은 저장소에 올리지 않습니다.
- **STL-Home(Pinterest), Unsplash 사진**: 평가와 시연에만 쓰고 재배포하지 않습니다. 깃에서 제외한 폴더에만 둡니다.
- **조달청 나라장터 품목정보**: 공공데이터포털, 이용허락범위 제한 없음.
- `.env`의 키는 출력하거나 커밋하지 않습니다.
