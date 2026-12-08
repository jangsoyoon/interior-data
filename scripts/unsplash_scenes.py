"""
장면 데이터 시험: Unsplash Lite 의 침실·책상·홈오피스 사진을 room_worker 분석(가구 목록 + 박스)과
가구별 CLIP 연결에 돌려 본다.

약관 (raw/unsplash/lite/TERMS.md, Unsplash Dataset Terms):
  Lite = 내려받아 저장하고, 내부 사업 목적으로 머신러닝 모델 학습에 쓸 수 있다 (2.A)
  재배포·공개 금지 (3.A·3.B) → 이미지는 raw/unsplash/ (git 제외)에만 두고, 저장소·공유에 올리지 않는다

하위 명령
  count   키워드·설명으로 침실·책상·홈오피스 사진 수 세기
  run     그중 N장: 사진 받기 → room_worker.ClaudeRoomAnalyzer(Haiku) 분석 → 가구마다 잘라 CLIP → 같은 품목 우리 상품 1위
          (room_worker.py 는 백엔드 세션 소유라 고치지 않고 가져다 쓴다. 비용은 API 응답의 토큰으로 센다)
  html    확인용 화면 (장면 사진 + 박스 + 연결된 우리 상품)

실행 (interior-data 폴더에서):
    PYTHONPATH=scripts .venv/bin/python scripts/unsplash_scenes.py count
    PYTHONPATH=scripts .venv/bin/python scripts/unsplash_scenes.py run --n 200
    PYTHONPATH=scripts .venv/bin/python scripts/unsplash_scenes.py html
"""
import argparse
import csv
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

LITE = Path("raw/unsplash/lite")
IMG_DIR = Path("raw/unsplash/images")
OUT = Path("raw/unsplash/scene_test")   # 결과도 git 제외 폴더에 (사진 URL·설명이 들어 있어서)
GROUPS = {
    "bedroom": {"keywords": {"bedroom", "bed"}, "text": r"\bbed ?rooms?\b|\bbeds?\b"},
    "desk": {"keywords": {"desk", "home office", "workspace", "office", "study"},
             "text": r"\bdesks?\b|home office|workspace|work ?station"},
}
PRICE = {"in": 0.10, "out": 0.50}   # $/MTok, Claude Haiku 5.5 (room_worker 기본 모델)


def load_lite():
    k = pd.read_csv(LITE / "keywords.tsv000", sep="\t", dtype=str, on_bad_lines="skip",
                    usecols=["photo_id", "keyword", "ai_service_1_confidence", "ai_service_2_confidence", "suggested_by_user"])
    p = pd.read_csv(LITE / "photos.tsv000", sep="\t", dtype=str,
                    usecols=["photo_id", "photo_url", "photo_image_url", "photo_description", "ai_description"])
    k["kw"] = k.keyword.str.lower()
    k["strong"] = ((k.suggested_by_user == "t") | (pd.to_numeric(k.ai_service_1_confidence, errors="coerce") >= 50)
                   | (pd.to_numeric(k.ai_service_2_confidence, errors="coerce") >= 0.5))
    return k, p


def match_sets(k, p):
    """그룹별 {photo_id: 근거} — 근거 = strong(강한 키워드) / keyword / text(설명에만)"""
    text = (p.photo_description.fillna("") + " " + p.ai_description.fillna("")).str.lower()
    out = {}
    for g, spec in GROUPS.items():
        hit = k[k.kw.isin(spec["keywords"])]
        ev = {pid: "keyword" for pid in hit.photo_id}
        ev.update({pid: "strong" for pid in hit[hit.strong].photo_id})
        for pid in p.photo_id[text.str.contains(spec["text"], regex=True)]:
            ev.setdefault(pid, "text")
        out[g] = ev
    return out


def count(args):
    k, p = load_lite()
    print(f"Lite: 사진 {len(p):,}장, 키워드 줄 {len(k):,}")
    for kw in ["bedroom", "bed", "desk", "home office", "office", "workspace", "study", "interior", "room"]:
        s = k[k.kw == kw]
        print(f"  키워드 {kw:<12} {s.photo_id.nunique():>5}장 (강하게 붙은 것 {s[s.strong].photo_id.nunique():>4})")
    sets = match_sets(k, p)
    for g, ev in sets.items():
        c = Counter(ev.values())
        print(f"{g:<8} 합계 {len(ev):>4}장  강한 키워드 {c['strong']}  키워드 {c['keyword']}  설명에만 {c['text']}")
    both = set(sets["bedroom"]) & set(sets["desk"])
    print(f"두 그룹 겹침 {len(both)}장, 합집합 {len(set(sets['bedroom']) | set(sets['desk']))}장")


def fetch(row):
    pid, url = row
    path = IMG_DIR / f"{pid}.jpg"
    if path.exists():
        return pid, True
    try:
        req = urllib.request.Request(url + ("&" if "?" in url else "?") + "w=1080&fm=jpg&q=85",
                                     headers={"User-Agent": "research-eval-script"})
        with urllib.request.urlopen(req, timeout=30) as r:
            path.write_bytes(r.read())
        return pid, True
    except Exception:  # noqa: BLE001
        return pid, False


def run(args):
    import room_worker as rw
    k, p = load_lite()
    sets = match_sets(k, p)
    rng = random.Random(2026)
    rank = {"strong": 0, "keyword": 1, "text": 2}
    chosen = []
    for g in GROUPS:  # 그룹마다 절반씩, 근거가 강한 것부터
        ids = sorted((pid for pid in sets[g] if pid not in {c for c, _ in chosen}), key=lambda i: (rank[sets[g][i]], rng.random()))
        chosen += [(pid, g) for pid in ids[: args.n // 2]]
    urls = dict(zip(p.photo_id, p.photo_image_url))
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        got = dict(ex.map(fetch, [(pid, urls[pid]) for pid, _ in chosen]))
    print(f"사진 받아짐 {sum(got.values())}/{len(chosen)}")

    analyzer = rw.ClaudeRoomAnalyzer(rw.DEFAULT_CLAUDE_MODEL)   # Haiku, .env 의 키 (출력하지 않음)
    usage = {"in": 0, "out": 0, "calls": 0}
    create = analyzer.client.messages.create

    def counted(**kw):   # 워커 코드는 그대로 두고 토큰만 센다
        msg = create(**kw)
        usage["in"] += msg.usage.input_tokens
        usage["out"] += msg.usage.output_tokens
        usage["calls"] += 1
        return msg
    analyzer.client.messages.create = counted

    ids = Path("out/backend/image_emb_ids.txt").read_text().split()
    emb = np.fromfile("out/backend/image_emb.f32", dtype="<f4").reshape(len(ids), -1)
    index = {i: n for n, i in enumerate(ids)}
    products = {r["item_id"]: r for r in csv.DictReader(open("out/backend/products.csv", encoding="utf-8"))}
    pool = defaultdict(list)
    for iid, r in products.items():
        if r["recommendable"] == "true" and iid in index:
            pool[r["category"]].append(iid)
    pool_mat = {c: emb[[index[i] for i in v]] for c, v in pool.items()}

    out_path = OUT / "scenes.jsonl"
    done = {json.loads(l)["photo_id"] for l in out_path.open()} if out_path.exists() else set()
    with out_path.open("a", encoding="utf-8") as f:
        for n, (pid, g) in enumerate(chosen, 1):
            if pid in done or not got[pid]:
                continue
            photo = IMG_DIR / f"{pid}.jpg"
            try:
                prof = analyzer.analyze(photo)
            except Exception as e:  # noqa: BLE001
                f.write(json.dumps({"photo_id": pid, "group": g, "error": str(e)[:200]}) + "\n")
                continue
            pieces = rw.attach_piece_embeddings(prof["furniture"], photo, analyzer.clip)
            for pc in pieces:
                vec = pc.pop("embedding", None)
                if vec is None or pc["category"] not in pool:
                    continue
                s = pool_mat[pc["category"]] @ np.asarray(vec, dtype=np.float32)
                top = np.argsort(-s)[:3]
                pc["links"] = [{"item_id": pool[pc["category"]][j], "name": products[pool[pc["category"]][j]]["name"],
                                "sim": round(float(s[j]), 4)} for j in top]
            row = {"photo_id": pid, "group": g, "evidence": sets[g][pid], **{k2: v for k2, v in prof.items() if k2 != "furniture"}, "furniture": pieces}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(chosen)}  누적 토큰 입력 {usage['in']:,} 출력 {usage['out']:,}")
    cost = usage["in"] / 1e6 * PRICE["in"] + usage["out"] / 1e6 * PRICE["out"]
    print(f"Claude 호출 {usage['calls']}번, 토큰 입력 {usage['in']:,} 출력 {usage['out']:,} → 약 ${cost:.3f}")
    (OUT / "cost.json").write_text(json.dumps({**usage, "usd": round(cost, 4), "model": rw.DEFAULT_CLAUDE_MODEL}))
    summarize()


def summarize():
    rows = [json.loads(l) for l in (OUT / "scenes.jsonl").open()]
    ok = [r for r in rows if "error" not in r]
    print(f"\n분석 성공 {len(ok)}/{len(rows)}")
    for g in GROUPS:
        rs = [r for r in ok if r["group"] == g]
        d = Counter(min(len(r["furniture"]), 6) for r in rs)
        print(f"{g:<8} 장면당 물건 수: " + "  ".join(f"{k}개 {d[k]}" for k in range(7)))
        ld = Counter(min(len({p['category'] + str(p['box']) for p in r['furniture'] if p.get('links')}), 6) for r in rs)
        print(f"{'':<8} 연결된 물건 수: " + "  ".join(f"{k}개 {ld[k]}" for k in range(7)))
    sims = defaultdict(list)
    for r in ok:
        for pc in r["furniture"]:
            if pc.get("links"):
                sims[pc["category"]].append(pc["links"][0]["sim"])
    print("품목별 1위 연결 유사도 (가구 잘라낸 사진 ↔ 우리 상품 사진)")
    for c, v in sorted(sims.items(), key=lambda t: -len(t[1])):
        v = np.array(v)
        print(f"  {c:<17} {len(v):>4}개  중앙 {np.median(v):.3f}  0.6 이상 {np.mean(v >= 0.6) * 100:4.0f}%  0.7 이상 {np.mean(v >= 0.7) * 100:4.0f}%")
    nolink = Counter(pc["category"] for r in ok for pc in r["furniture"] if not pc.get("links"))
    print(f"벡터 없음(박스 없음·너무 작음): {sum(nolink.values())}개 {dict(nolink)}")
    for th in (0.6, 0.65, 0.7):
        n2 = sum(len({p["category"] + str(p["box"]) for p in r["furniture"] if p.get("links") and p["links"][0]["sim"] >= th}) >= 2
                 for r in ok)
        print(f"  연결 유사도 {th} 이상 물건이 2개 이상인 장면: {n2}/{len(ok)}")


def html(args):
    rows = [json.loads(l) for l in (OUT / "scenes.jsonl").open()]
    cards = []
    colors = ["#e53e3e", "#3182ce", "#38a169", "#d69e2e", "#805ad5", "#dd6b20"]
    for r in rows:
        if "error" in r:
            continue
        boxes, links = "", ""
        for n, pc in enumerate(r["furniture"]):
            col = colors[n % len(colors)]
            if pc.get("box"):
                x0, y0, x1, y1 = pc["box"]
                boxes += (f'<div class="b" style="left:{x0*100}%;top:{y0*100}%;width:{(x1-x0)*100}%;height:{(y1-y0)*100}%;'
                          f'border-color:{col}"><span style="background:{col}">{n + 1}</span></div>')
            if pc.get("links"):
                t = pc["links"][0]
                links += (f'<figure style="border-color:{col}"><img src="../../../images/{t["item_id"]}.jpg">'
                          f'<figcaption><b>{n + 1}. {pc["category"]}</b> {t["sim"]:.2f}<br>{t["name"][:50]}</figcaption></figure>')
            else:
                links += f'<figure class="none" style="border-color:{col}"><figcaption><b>{n + 1}. {pc["category"]}</b><br>연결 없음</figcaption></figure>'
        cards.append(f'<div class="row"><div class="scene"><img src="../images/{r["photo_id"]}.jpg">{boxes}</div>'
                     f'<div class="meta">{r["group"]} · {r["evidence"]} · 스타일 {", ".join(r["styles"])}</div>'
                     f'<div class="links">{links}</div></div>')
    page = ("<!DOCTYPE html><meta charset='utf-8'><title>Unsplash 장면 연결 확인</title><style>"
            "body{font-family:sans-serif;margin:20px}.row{display:flex;flex-wrap:wrap;gap:10px;border-bottom:1px solid #ddd;padding:10px 0}"
            ".scene{position:relative;width:360px}.scene img{width:360px;display:block}.b{position:absolute;border:3px solid}"
            ".b span{color:#fff;font-size:11px;padding:0 3px}.meta{width:100%;font-size:12px;color:#555;order:-1}"
            ".links{display:flex;flex-wrap:wrap;gap:8px;flex:1}figure{margin:0;width:150px;border-top:4px solid;font-size:11px}"
            "figure img{width:150px;height:150px;object-fit:contain;background:#f4f4f4}.none{background:#fafafa;height:60px}</style>"
            "<p>Unsplash Lite 장면 + room_worker 분석 박스 + 같은 품목 우리 상품 1위 (숫자 = CLIP 유사도). "
            "이미지는 재배포 금지라 이 폴더(git 제외) 밖으로 내보내지 마세요.</p>" + "".join(cards))
    (OUT / "scenes.html").write_text(page, encoding="utf-8")
    print(f"→ {OUT / 'scenes.html'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count")
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=200)
    sub.add_parser("summary")
    sub.add_parser("html")
    a = ap.parse_args()
    {"count": count, "run": run, "summary": lambda a: summarize(), "html": html}[a.cmd](a)


if __name__ == "__main__":
    main()
