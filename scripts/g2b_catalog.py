"""
조달청 나라장터쇼핑몰 품목정보 서비스(공공데이터포털, 이용허락범위 제한 없음)에서 국내 가구·인테리어 상품을 모은다.

응답에서 쓰는 것 (참고문서 1.3 기준): 상품이미지URL(prdctImgUrl), 계약가격금액(cntrctPrceAmt, 원),
  물품규격명(prdctSpecNm: "품명, 업체, 모델, 크기, 재질..."), 물품제조사명, 품명·세부품명, 대·중분류, 물품식별번호, 물품상세정보
쓰지 않는 것: 계약 담당자 이름·이메일·전화, 사업자등록번호, 공장 주소 등 → 저장하지 않는다 (개인정보·불필요 정보)

인증키: interior-data/.env 의 DATA_GO_KR_SERVICE_KEY (일반 인증키, Decoding). 값은 출력하지 않는다.
등록일시를 주지 않으면 "오늘 하루치"만 오므로, 등록일시를 한 달씩 거슬러 올라가며 품명마다 모은다.

하위 명령
  probe   품명 하나로 한 번 호출해 응답 필드와 건수를 본다 (키·주소 확인용)
  fetch   품명 목록 × 기간(월) × 계약 종류로 모은다 → interim/g2b/items.jsonl (물품식별번호로 중복 제거, 끊겨도 이어서)
  report  모은 것 요약 (품명별 건수, 가격·사진 있는 비율)

실행 (interior-data 폴더에서):
    python3 scripts/g2b_catalog.py probe --name 책상
    python3 scripts/g2b_catalog.py fetch --months 36
    python3 scripts/g2b_catalog.py report
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

BASE = "https://apis.data.go.kr/1230000/at/ShoppingMallPrdctInfoService"
OPERATIONS = {
    "mas": "getMASCntrctPrdctInfoList",     # 다수공급자계약 (가구가 가장 많다)
    "unit": "getUcntrctPrdctInfoList",      # 일반단가계약
}
OUT = Path("interim/g2b")

# 우리 카탈로그와 겹치는 품명 (조달 품명 그대로). probe 로 건수를 보고 늘리거나 줄인다
NAMES = [
    "책상", "의자", "책장", "서랍장", "침대", "테이블", "식탁", "소파", "옷장", "수납장",
    "선반", "사물함", "화장대", "협탁", "벤치", "탁자", "작업대", "커튼", "블라인드", "카펫",
    "매트리스", "이불", "베개", "거울", "시계", "액자", "조명기구", "스탠드", "화분",
]

# 저장할 필드만 (나머지, 특히 담당자 연락처·사업자번호는 버린다)
KEEP = [
    "prdctIdntNo", "prdctClsfcNo", "prdctClsfcNoNm", "dtilPrdctClsfcNo", "dtilPrdctClsfcNoNm",
    "prdctLrgclsfcNm", "prdctMidclsfcNm", "prdctSpecNm", "prdctMakrNm", "cntrctCorpNm",
    "cntrctPrceAmt", "prdctUnit", "prdctImgUrl", "prdctOrgplceNm", "prdctDtlInfo", "prodctChrInfoIntrcn",
    "cntrctMthdNm", "cntrctBgnDate", "cntrctEndDate", "rgstDt", "chgDt",
]


def service_key():
    key = os.environ.get("DATA_GO_KR_SERVICE_KEY")
    if not key and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("DATA_GO_KR_SERVICE_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("DATA_GO_KR_SERVICE_KEY 가 .env 에 없습니다 (공공데이터포털 일반 인증키, Decoding)")
    return key


CALLS_FILE = OUT / "calls.json"


def count_call(budget):
    """오늘 호출 수를 세고, 한도에 닿으면 멈춘다 (개발계정 하루 1,000번. 다음 날 다시 실행하면 이어서)"""
    OUT.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    calls = json.loads(CALLS_FILE.read_text()) if CALLS_FILE.exists() else {}
    used = calls.get(today, 0)
    if budget and used >= budget:
        raise BudgetExceeded(f"오늘 호출 {used}번으로 한도({budget})에 닿았습니다. 내일 다시 실행하면 이어서 모읍니다")
    calls = {today: used + 1}
    CALLS_FILE.write_text(json.dumps(calls))
    return used + 1


class BudgetExceeded(Exception):
    pass


BUDGET = 950


def call(op, params, retries=5):
    count_call(BUDGET)
    q = urllib.parse.urlencode({"serviceKey": service_key(), "type": "json", **params})
    url = f"{BASE}/{OPERATIONS[op]}?{q}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                text = r.read().decode("utf-8")
            data = json.loads(text)
            body = data.get("response", {}).get("body") or {}
            header = data.get("response", {}).get("header") or {}
            code = header.get("resultCode")
            if code in ("22", "23") or "LIMITED" in str(header.get("resultMsg", "")):
                raise BudgetExceeded("공공데이터포털 호출 한도에 닿았습니다. 내일 다시 실행하면 이어서 모읍니다")
            if code not in (None, "00"):
                raise RuntimeError(f"{code} {header.get('resultMsg')}")
            items = body.get("items") or []
            if isinstance(items, dict):   # 한 건이면 dict 로 오는 경우
                items = items.get("item", [])
                items = [items] if isinstance(items, dict) else items
            return items, int(body.get("totalCount") or 0)
        except json.JSONDecodeError:
            # 인증키 오류 등은 XML 로 온다. 키 값이 들어 있을 수 있어 본문은 찍지 않는다
            raise SystemExit("JSON 이 아닌 응답 (인증키가 아직 등록되지 않았거나 활용신청 승인 전일 수 있음)")
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            print(f"  다시 시도 ({type(e).__name__})", flush=True)
            time.sleep(5 * (attempt + 1))
    return [], 0


def month_ranges(months, span=1):
    """오늘부터 span 달씩 묶어 거슬러 (시작, 끝) — 등록일시 형식 YYYYMMDDHHMM. 모두 months 달"""
    y, m = date.today().year, date.today().month
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    end = date(ny, nm, 1)                       # 이번 달 다음 달 1일 (끝은 그 전날)
    left = months
    while left > 0:
        step = min(span, left)
        sy, sm = end.year, end.month - step
        while sm <= 0:
            sm += 12
            sy -= 1
        start = date(sy, sm, 1)
        yield start.strftime("%Y%m%d") + "0000", date.fromordinal(end.toordinal() - 1).strftime("%Y%m%d") + "2359"
        end, left = start, left - step


def probe(args):
    begin, end = next(month_ranges(args.span, args.span))
    for op in args.ops.split(","):
        items, total = call(op, {"numOfRows": args.rows, "pageNo": 1, "prdctClsfcNoNm": args.name,
                                 "rgstDtBgnDt": begin, "rgstDtEndDt": end})
        print(f"[{op}] '{args.name}' {begin[:8]}~{end[:8]} 등록 {total}건, 한 번에 받은 건수 {len(items)} (요청 {args.rows})")
        for it in items[:3]:
            print("  ", {k: (str(it.get(k))[:60] if it.get(k) else None) for k in
                         ("prdctIdntNo", "prdctClsfcNoNm", "prdctSpecNm", "cntrctPrceAmt", "prdctMakrNm", "prdctImgUrl")})
        if items:
            print("   응답 필드:", ", ".join(sorted(items[0].keys())))


# 품명 검색은 "앞부분이 같은" 품명을 찾는다 (책상 → 책상용콤비의자, 이불 → 이불커버). 그래서 "의자"로는
# "사무용회전의자" 같은 품명이 안 잡힌다. 후보 품명마다 1번씩만 물어 실제 건수와 품명·분류를 본다
CANDIDATES = [
    "사무용의자", "회전의자", "학생용의자", "접이식의자", "식탁의자", "등의자", "스툴", "안락의자", "흔들의자",
    "서랍장", "서랍", "옷장", "수납장", "캐비닛", "서류함", "신발장", "사물함", "책꽂이", "선반", "행거", "진열장",
    "탁자", "회의용탁자", "테이블", "사이드테이블", "협탁", "화장대", "침대", "이층침대", "소파베드",
    "거울", "전신거울", "블라인드", "롤스크린", "카펫", "러그", "매트", "방석", "쿠션", "담요",
    "조명", "조명기구", "스탠드", "탁상용스탠드", "엘이디조명기구", "액자", "시계", "벽시계", "파티션", "칸막이",
]


def discover(args):
    names = args.names.split(",") if args.names else CANDIDATES
    found = []
    for name in names:
        begin, end = next(month_ranges(args.span, args.span))
        items, total = call("mas", {"numOfRows": 20, "pageNo": 1, "prdctClsfcNoNm": name,
                                    "rgstDtBgnDt": begin, "rgstDtEndDt": end})
        kinds = Counter((it.get("prdctClsfcNoNm"), it.get("prdctMidclsfcNm")) for it in items)
        print(f"{name:10s} {total:7,d}건  " + ", ".join(f"{k[0]}({k[1]})" for k, _ in kinds.most_common(4)), flush=True)
        if total:
            found.append(name)
    print("\n건수 있는 품명:", ",".join(found))


# discover 로 찾은, 실제 건수가 있는 품명
KNOWN_NAMES = ["접이식의자", "스툴의자", "캐비닛", "신발장", "회의용탁자", "침대", "매트리스", "담요"]

# 집 꾸미기와 관계있는 물품중분류 (discover 결과와 모은 데이터에서 본 이름)
HOME_MIDS = {"일반가구", "사무용가구", "교육기관용가구", "침구/수건/커튼", "생활용품", "조명기구 및 제어장비",
             "주방용품", "실내장식품", "가구"}


def names_from_days(args):
    """품명 없이 하루치 등록을 몇 날 훑어, 실제로 쓰이는 품명 이름을 모은다 (추측한 품명이 0건일 때).
    하루에 수백~수천 건이라 날마다 --pages 쪽까지만 본다"""
    import random
    rng = random.Random(7)
    today = date.today()
    days = sorted({date.fromordinal(today.toordinal() - rng.randint(1, 365)) for _ in range(args.days)})
    names = Counter()
    mids = Counter()
    for d in days:
        begin, end = d.strftime("%Y%m%d") + "0000", d.strftime("%Y%m%d") + "2359"
        for page in range(1, args.pages + 1):
            items, total = call("mas", {"numOfRows": args.rows, "pageNo": page, "rgstDtBgnDt": begin, "rgstDtEndDt": end})
            for it in items:
                mids[it.get("prdctMidclsfcNm")] += 1
                if it.get("prdctMidclsfcNm") in HOME_MIDS or "가구" in str(it.get("prdctMidclsfcNm")):
                    names[(it.get("prdctClsfcNoNm"), it.get("prdctMidclsfcNm"))] += 1
            if page * args.rows >= total or not items:
                break
        print(f"{d} 등록 {total:,}건 훑음 (지금까지 집 관련 품명 {len(names)}개)", flush=True)
    print("\n[집 관련 품명] (건수, 중분류)")
    for (n, m), k in names.most_common(80):
        print(f"  {k:5d}  {n}  ({m})")
    print("\n[중분류 상위 30]", ", ".join(f"{m}:{k}" for m, k in mids.most_common(30)))
    found = [n for (n, _), _ in names.most_common(80)]
    (OUT / "home_names.json").write_text(json.dumps(found, ensure_ascii=False))
    print("\n→ interim/g2b/home_names.json (fetch --names 에 그대로 쓸 수 있게 쉼표로:)")
    print(",".join(found))


def fetch(args):
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "items.jsonl"
    done_path = OUT / "done.json"
    seen = set()
    if out_path.exists():
        seen = {json.loads(l)["prdctIdntNo"] for l in out_path.open(encoding="utf-8")}
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    if args.names == "home":
        # names-from-days 가 찾아 둔 품명 + 앞서 찾은 품명 (책상 등 이미 많이 모은 품명은 상한 때문에 건너뛴다)
        found = OUT / "home_names.json"
        if not found.exists():
            raise SystemExit("먼저 names-from-days 를 실행하세요 (interim/g2b/home_names.json 이 없습니다)")
        names = list(dict.fromkeys(json.loads(found.read_text()) + KNOWN_NAMES))
    else:
        names = args.names.split(",") if args.names else NAMES
    with out_path.open("a", encoding="utf-8") as f:
        per_name = Counter(json.loads(l)["query"] for l in out_path.open(encoding="utf-8")) if out_path.exists() else Counter()
        for name in names:
            for begin, end in month_ranges(args.months, args.span):
                if args.per_name and per_name[name] >= args.per_name:
                    break
                for op in args.ops.split(","):
                    key = f"{name}|{begin}|{op}"
                    if key in done:
                        continue
                    page, got = 1, 0
                    while True:
                        if args.per_name and per_name[name] >= args.per_name:
                            break
                        try:
                            items, total = call(op, {"numOfRows": args.rows, "pageNo": page, "prdctClsfcNoNm": name,
                                                 "rgstDtBgnDt": begin, "rgstDtEndDt": end})
                        except BudgetExceeded:
                            raise
                        except Exception as e:  # noqa: BLE001
                            # 이 구간만 건너뛴다 (done 에 넣지 않아 다음 실행 때 다시 묻는다)
                            print(f"  {name} {begin[:6]} {op} {page}쪽 실패, 건너뜀 ({type(e).__name__})", flush=True)
                            got = -1
                            break
                        for it in items:
                            pid = it.get("prdctIdntNo")
                            if not pid or pid in seen:
                                continue
                            seen.add(pid)
                            row = {k: it.get(k) for k in KEEP}
                            row["source"] = op
                            row["query"] = name
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            got += 1
                            per_name[name] += 1
                        if page * args.rows >= total or not items:
                            break
                        page += 1
                        time.sleep(0.1)
                    f.flush()
                    if got < 0:
                        continue
                    done.add(key)
                    done_path.write_text(json.dumps(sorted(done)))
                    if got:
                        print(f"{name} {begin[:6]} {op}: 새 상품 {got}개 (누적 {len(seen):,})", flush=True)
    print(f"→ {out_path} ({len(seen):,}개)")


def report(args):
    rows = [json.loads(l) for l in (OUT / "items.jsonl").open(encoding="utf-8")]
    print(f"상품 {len(rows):,}개, 사진 {sum(bool(r.get('prdctImgUrl')) for r in rows) / len(rows):.0%}, "
          f"가격 {sum(bool(r.get('cntrctPrceAmt')) for r in rows) / len(rows):.0%}")
    for name, n in Counter(r["query"] for r in rows).most_common():
        prices = sorted(int(float(r["cntrctPrceAmt"])) for r in rows if r["query"] == name and r.get("cntrctPrceAmt"))
        mid = prices[len(prices) // 2] if prices else 0
        print(f"  {name:8s} {n:6,d}개  가격 중앙값 {mid:>12,d}원")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "discover", "names-from-days", "fetch", "report"])
    ap.add_argument("--days", type=int, default=12, help="names-from-days: 훑을 날 수")
    ap.add_argument("--pages", type=int, default=4, help="names-from-days: 날마다 볼 쪽 수")
    ap.add_argument("--name", default="책상")
    ap.add_argument("--names", help="fetch: 쉼표로 품명 (기본: NAMES)")
    ap.add_argument("--months", type=int, default=36)
    ap.add_argument("--span", type=int, default=12, help="한 번에 묻는 등록 기간 (달). 길수록 호출이 준다")
    ap.add_argument("--rows", type=int, default=200, help="한 번에 받을 건수 (probe 로 최대를 확인)")
    ap.add_argument("--per-name", type=int, default=1500, help="fetch: 품명마다 이만큼 모이면 다음 품명으로 (책상만 쌓이지 않게). 0이면 끝까지")
    ap.add_argument("--ops", default="mas", help="mas(다수공급자, 가구 대부분) / unit(일반단가). 쉼표로 여러 개")
    a = ap.parse_args()
    try:
        {"probe": probe, "discover": discover, "names-from-days": names_from_days, "fetch": fetch, "report": report}[a.cmd](a)
    except BudgetExceeded as e:
        print(e)


if __name__ == "__main__":
    main()
