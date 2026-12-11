"""
"리뷰어로 체험하기"용 데이터 내보내기: 학습에 쓴 아마존 리뷰어(익명 ID)마다 리뷰한 상품 목록.
서비스는 이 목록(그동안 리뷰한 상품)과 팀원 SPiKE 의 사용자 벡터(user_emb.f32)로 "이 사람에게 모델이 추천하는 상품"을 보여 준다.

출력 (out/backend/reviewers/)
  reviewers.csv  user_id, model(dining/room), review_count, first_at, last_at   (그 모델의 user_ids.txt 에 있는 사용자만)
  reviews.csv    user_id, model, item_id, rating, title, reviewed_at           (리뷰 제목만, 본문은 넣지 않는다)

아이디는 Amazon Reviews 2023 이 원래 주는 익명화된 리뷰어 ID 라 이름·닉네임은 없다.
리뷰 본문은 서비스 화면에 필요 없고 양도 커서 빼고, 제목은 120자까지만 둔다.

실행 (interior-data 폴더에서):
    python3 scripts/export_reviewers.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

OUT = Path("out/backend/reviewers")
MODELS = {
    "dining": (Path("out/spike/interior_dining_v3"), Path("interim/interactions_final.jsonl")),
    "room": (Path("out/spike/interior_room_v4b_mu3"), Path("interim/room_mu3/interactions_final.jsonl")),
}
TITLE_MAX = 120


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "reviews.csv").open("w", encoding="utf-8", newline="") as rf, \
            (OUT / "reviewers.csv").open("w", encoding="utf-8", newline="") as uf:
        reviews = csv.writer(rf)
        reviewers = csv.writer(uf)
        reviews.writerow(["user_id", "model", "item_id", "rating", "title", "reviewed_at"])
        reviewers.writerow(["user_id", "model", "review_count", "first_at", "last_at"])
        for model, (spike_dir, interactions) in MODELS.items():
            users = set((spike_dir / "user_ids.txt").read_text().split())
            items = set((spike_dir / "item_ids.txt").read_text().split())
            by_user = defaultdict(list)
            with interactions.open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["user_id"] in users and r["item_id"] in items:
                        ts = int(str(r["timestamp"])[:10])   # 밀리초로 온 값도 초로
                        title = " ".join((r.get("title") or "").split())[:TITLE_MAX]
                        by_user[r["user_id"]].append((ts, r["item_id"], r.get("rating"), title))
            for uid in sorted(by_user):
                rows = sorted(by_user[uid])
                reviewers.writerow([uid, model, len(rows), rows[0][0], rows[-1][0]])
                for ts, iid, rating, title in rows:
                    reviews.writerow([uid, model, iid, rating, title, ts])
            print(f"{model}: 리뷰어 {len(by_user):,}명 (모델 사용자 {len(users):,}명), 리뷰 {sum(map(len, by_user.values())):,}개")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
