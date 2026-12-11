"""
시연 회원 파일 만들기: 학습 데이터 리뷰어 몇 명을 골라 "가상의 회원"으로 만든다.
서버(interior-recommender)가 뜰 때 이 파일을 읽어 보통 이메일 회원으로 가입시키고 리뷰어를 연결한다
(INTERIOR_DEMO_ACCOUNTS_FILE). 시연 때는 로그인 화면에서 이메일·비밀번호로 들어가면
첫 화면에 그 리뷰어의 사용자 벡터로 고른 추천이 나온다.

출력: out/backend/demo_accounts.csv (권한 600, out/ 은 저장소에 올라가지 않는다)
  model, reviewer_id, email, nickname, password
  - email    = 리뷰어ID(소문자)@roomate.test   (.test 는 실제로 메일이 가지 않는 예약 도메인)
  - nickname = "포근한소파27" 같은 이름
  - password = 영문+숫자 12자, 무작위 (secrets). 서버 DB 에는 해시만 남고 원문은 이 파일에만 있다

다시 돌리면 이미 있는 줄은 그대로 두고(비밀번호도 그대로) 모자란 만큼만 더한다.
비밀번호는 화면에 출력하지 않는다. 시연 때 이 파일을 열어 보면 된다.

실행 (interior-data 폴더에서):
    python3 scripts/demo_accounts.py                     # 모델마다 10명
    python3 scripts/demo_accounts.py --per-model 20
    python3 scripts/demo_accounts.py --add room:AFSKPY37N3C43SOI5IEXEK5JSIYA   # 이 리뷰어도 꼭 넣기
    python3 scripts/demo_accounts.py --list              # 계정 목록(이메일·닉네임, 비밀번호 빼고)
"""
import argparse
import csv
import os
import random
import secrets
import string
from pathlib import Path

REVIEWERS = Path("out/backend/reviewers/reviewers.csv")
OUT = Path("out/backend/demo_accounts.csv")
HEADER = ["model", "reviewer_id", "email", "nickname", "password"]
DOMAIN = "roomate.test"

ADJECTIVES = ["포근한", "따뜻한", "아늑한", "단정한", "산뜻한", "차분한", "고요한", "말랑한", "소박한", "느긋한", "다정한", "보송한"]
NOUNS = ["소파", "식탁", "러그", "조명", "창가", "선반", "의자", "침대", "화분", "커튼", "쿠션", "책상"]
# 헷갈리는 글자(0 O o 1 l I)는 뺀다: 시연 때 눈으로 보고 치기 쉽게
ALPHABET = "".join(c for c in string.ascii_letters + string.digits if c not in "0Oo1lI")


def new_password(length=12):
    """영문과 숫자가 모두 들어가게 (서버 비밀번호 규칙: 8~20자, 영문+숫자)"""
    while True:
        pw = "".join(secrets.choice(ALPHABET) for _ in range(length))
        if any(c.isalpha() for c in pw) and any(c.isdigit() for c in pw):
            return pw


def new_nickname(taken):
    while True:
        name = f"{secrets.choice(ADJECTIVES)}{secrets.choice(NOUNS)}{secrets.randbelow(90) + 10}"
        if name not in taken:
            taken.add(name)
            return name


def load_reviewers():
    with REVIEWERS.open(encoding="utf-8") as f:
        return [(r["model"], r["user_id"], int(r["review_count"])) for r in csv.DictReader(f)]


def load_existing():
    if not OUT.exists():
        return []
    with OUT.open(encoding="utf-8") as f:
        return [row for row in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-model", type=int, default=10, help="모델(dining/room)마다 몇 명까지")
    ap.add_argument("--min-reviews", type=int, default=8, help="리뷰가 이만큼은 있어야 (적으면 추천을 보여 주기 심심하다)")
    ap.add_argument("--max-reviews", type=int, default=40, help="너무 많은 사람(대량 리뷰어)은 뺀다")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--add", action="append", default=[], help="꼭 넣을 리뷰어 model:ID (여러 번 쓸 수 있다)")
    ap.add_argument("--list", action="store_true", help="지금 계정 목록 (비밀번호 빼고)")
    args = ap.parse_args()

    rows = load_existing()
    if args.list:
        for r in rows:
            print(f"{r['model']:6} {r['email']:48} {r['nickname']}")
        print(f"{len(rows)}명 · 비밀번호는 {OUT} 에 있습니다")
        return

    reviewers = load_reviewers()
    known = {(m, rid) for m, rid, _ in reviewers}
    have = {(r["model"], r["reviewer_id"]) for r in rows}
    nicknames = {r["nickname"] for r in rows}

    wanted = []
    for spec in args.add:
        model, _, rid = spec.partition(":")
        if (model, rid) not in known:
            raise SystemExit(f"체험 데이터에 없는 리뷰어입니다: {spec} (model 은 dining/room)")
        wanted.append((model, rid))

    rng = random.Random(args.seed)
    for model in ("dining", "room"):
        count = sum(1 for m, _ in have if m == model)
        pool = [rid for m, rid, n in reviewers if m == model and args.min_reviews <= n <= args.max_reviews]
        rng.shuffle(pool)
        for rid in pool:
            if count >= args.per_model:
                break
            if (model, rid) in have or (model, rid) in wanted:
                continue
            wanted.append((model, rid))
            count += 1

    added = 0
    emails = {r["email"] for r in rows}
    for model, rid in wanted:
        if (model, rid) in have:
            continue
        email = f"{rid.lower()}@{DOMAIN}"
        if email in emails:  # 같은 사람이 다이닝·방 양쪽에 있으면 이메일이 겹친다 → 모델을 붙인다
            email = f"{rid.lower()}.{model}@{DOMAIN}"
        emails.add(email)
        rows.append({"model": model, "reviewer_id": rid, "email": email,
                     "nickname": new_nickname(nicknames), "password": new_password()})
        have.add((model, rid))
        added += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    os.chmod(tmp, 0o600)
    tmp.replace(OUT)

    by_model = {m: sum(1 for r in rows if r["model"] == m) for m in ("dining", "room")}
    print(f"시연 회원 {len(rows)}명 (새로 {added}명) · 다이닝 {by_model['dining']} · 방 {by_model['room']}")
    print(f"파일: {OUT.resolve()}  (비밀번호는 여기에만 있습니다. 목록은 --list)")


if __name__ == "__main__":
    main()
