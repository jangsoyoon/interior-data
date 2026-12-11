"""
집구경용 추구미 보드 시드: Unsplash API 로 주제별 방 사진을 골라 out/backend/boards/boards.json 을 만든다.
백엔드(InspirationBoardSeeder)가 서버를 띄울 때 이 파일로 공개 보드를 만들고, 사진은 분석(가구·스타일)까지 돌린다.

Unsplash API 가이드라인을 지킨다
  - 화면에는 Unsplash 원본 주소(urls.regular)로 보여 준다 (핫링크). 서버가 받은 파일은 분석에만 쓴다
  - 사진마다 작가 이름·작가 페이지·Unsplash 링크를 남긴다 (utm_source=roomate&utm_medium=referral)
  - 보드에 쓰는 사진은 download_location 을 불러 다운로드로 집계한다
키: interior-data/.env 의 UNSPLASH_ACCESS_KEY (출력하지 않는다)
Demo 앱은 시간당 50번 → 한 번에 보드 10개(검색 몇 번 + 사진 40장 다운로드 집계)까지. 다시 실행하면 이어서 더 만든다

실행 (interior-data 폴더에서):
    .venv/bin/python scripts/seed_boards.py              # 아직 없는 보드 중 최대 10개
    .venv/bin/python scripts/seed_boards.py --limit 5
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path("out/backend/boards")
SEED = OUT / "boards.json"
API = "https://api.unsplash.com"
UTM = "utm_source=roomate&utm_medium=referral"
PHOTOS_PER_BOARD = 4

# 보드 = (보드 제목, 검색어, 보드 주인 닉네임). 닉네임은 시연용 가상 회원 (실제 사람 아님)
BOARDS = [
    ("햇살 드는 원목 침실", "scandinavian wooden bedroom sunlight", "원목수집가"),
    ("화이트 미니멀 원룸", "minimal white studio apartment interior", "화이트룸"),
    ("재팬디 거실", "japandi living room interior", "주말의방"),
    ("빈티지 무드 거실", "vintage living room interior warm", "빈티지상점"),
    ("미드센추리 모던 거실", "mid century modern living room", "에디터노트"),
    ("인더스트리얼 홈오피스", "industrial home office desk", "작업실일기"),
    ("포근한 침구 컬렉션", "cozy bedroom linen bedding", "주말의방"),
    ("카페 같은 다이닝", "cafe style dining room wooden table", "에디터노트"),
    ("파스텔 아이 방", "pastel kids room interior", "원목수집가"),
    ("보헤미안 거실", "boho living room plants rattan", "빈티지상점"),
    ("다크 우드 서재", "dark wood study room bookshelf", "작업실일기"),
    ("그린 인테리어 플랜테리어", "indoor plants living room interior", "화이트룸"),
    ("모던 블랙 앤 화이트 침실", "black and white modern bedroom", "에디터노트"),
    ("프렌치 컨트리 주방", "french country kitchen interior", "빈티지상점"),
    ("작은 방 수납 아이디어", "small bedroom storage interior", "주말의방"),
    ("라탄 & 리넨 여름 거실", "rattan linen summer living room", "원목수집가"),
]


def load_key() -> str:
    key = os.environ.get("UNSPLASH_ACCESS_KEY")
    if not key and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("UNSPLASH_ACCESS_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit(".env 에 UNSPLASH_ACCESS_KEY 가 없어요 (= 뒤에 공백 없이)")
    return key


def call(path: str, key: str, params: dict | None = None):
    url = f"{API}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
    req = urllib.request.Request(url, headers={"Authorization": f"Client-ID {key}", "Accept-Version": "v1"})
    with urllib.request.urlopen(req, timeout=30) as res:
        remaining = res.headers.get("X-Ratelimit-Remaining")
        return json.loads(res.read()), int(remaining) if remaining and remaining.isdigit() else None


def with_utm(url: str) -> str:
    return url + ("&" if "?" in url else "?") + UTM


def write_tsv(seed: dict):
    """백엔드 시더가 읽는 표: 사진 한 장 = 한 줄 (보드 제목, 주인, 파일, 원본 주소, 작가, 작가 페이지, 사진 페이지)"""
    clean = lambda v: str(v).replace("\t", " ").replace("\n", " ").strip()
    rows = ["title\towner\tfile\turl\tcreditName\tcreditUrl\tphotoUrl"]
    for b in seed["boards"]:
        for p in b["photos"]:
            rows.append("\t".join(clean(v) for v in (b["title"], b["owner"], p["file"], p["url"], p["creditName"], p["creditUrl"], p["photoUrl"])))
    (OUT / "boards.tsv").write_text("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10, help="이번에 만들 보드 수 (Demo 앱 시간당 50번 제한)")
    args = ap.parse_args()
    key = load_key()
    OUT.mkdir(parents=True, exist_ok=True)
    seed = json.loads(SEED.read_text()) if SEED.exists() else {"boards": []}
    done = {b["title"] for b in seed["boards"]}
    used_ids = {p["unsplashId"] for b in seed["boards"] for p in b["photos"]}

    made = 0
    for title, query, owner in BOARDS:
        if title in done or made >= args.limit:
            continue
        result, remaining = call("/search/photos", key, {"query": query, "per_page": 12, "orientation": "landscape", "content_filter": "high"})
        photos = []
        for p in result.get("results", []):
            if p["id"] in used_ids or len(photos) >= PHOTOS_PER_BOARD:
                continue
            # 다운로드 집계 (가이드라인: 사진을 쓸 때 download_location 을 부른다)
            _, remaining = call(urllib.parse.urlparse(p["links"]["download_location"]).path, key,
                                dict(urllib.parse.parse_qsl(urllib.parse.urlparse(p["links"]["download_location"]).query)))
            # 분석용 파일 (화면에는 urls.regular 로 핫링크)
            file = OUT / f"{p['id']}.jpg"
            if not file.exists():
                with urllib.request.urlopen(p["urls"]["regular"], timeout=60) as res:
                    file.write_bytes(res.read())
            photos.append({
                "unsplashId": p["id"],
                "file": file.name,
                "url": p["urls"]["regular"],
                "creditName": p["user"]["name"],
                "creditUrl": with_utm(p["user"]["links"]["html"]),
                "photoUrl": with_utm(p["links"]["html"]),
            })
            used_ids.add(p["id"])
        if len(photos) < 2:
            print(f"  건너뜀: {title} (쓸 사진이 모자람)")
            continue
        seed["boards"].append({"title": title, "owner": owner, "query": query, "photos": photos})
        SEED.write_text(json.dumps(seed, ensure_ascii=False, indent=2))
        made += 1
        print(f"  보드 {title} · 사진 {len(photos)}장 (남은 호출 {remaining})")
        if remaining is not None and remaining < PHOTOS_PER_BOARD + 2:
            print("이번 시간 호출 한도에 가까워 멈춰요. 한 시간 뒤 다시 실행하면 이어서 만들어요.")
            break
        time.sleep(0.5)

    write_tsv(seed)
    print(f"\n이번에 {made}개, 모두 {len(seed['boards'])}개 → {SEED}")
    print("다음: 백엔드를 다시 띄우면 공개 보드로 만들어지고 사진 분석이 돌아요.")


if __name__ == "__main__":
    main()
