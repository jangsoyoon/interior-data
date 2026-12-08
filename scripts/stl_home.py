"""
Pinterest STL-Home (Shop the Look, Kang et al. CVPR'19) 를 평가용으로 쓴다.
원본: github.com/kang205/STL-Dataset 의 home.json(장면-상품 쌍, bbox), home-cat.json(상품 → 카테고리 경로)
이미지 라이선스가 명시돼 있지 않아 **평가에만** 쓰고, 이미지는 interim/stl/images/ (git 제외 폴더)에만 둔다.

하위 명령
  probe     방 사진·상품 사진 표본 100개씩 받아 보고 받아지는 비율을 본다
  cats      품목별 쌍 수, 우리 카탈로그 품목과의 대응표
  build     대응되는 품목의 쌍을 골라 이미지를 받고, 정답 상품마다 CLIP 으로 우리 카탈로그에서 가장 비슷한 상품 5개를 붙인다
  check     (장면 데이터 0단계) 장면 규모·장면당 상품 수, 1위 짝 50쌍 확인 화면, 「우리 상품 2개 이상과 이어지는 장면」 추정
            build 결과(stl_home_eval.jsonl)의 품목별 1위 유사도를 연결 확률로 쓴다

실행 (interior-data 폴더에서):
    .venv/bin/python scripts/stl_home.py probe
    .venv/bin/python scripts/stl_home.py cats
    .venv/bin/python scripts/stl_home.py build --per-category 200 --html
    .venv/bin/python scripts/stl_home.py check
"""
import argparse
import json
import random
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

STL_DIR = Path("../STL-Dataset")
OUT = Path("interim/stl")
IMG_DIR = OUT / "images"
UA = "Mozilla/5.0 (research evaluation script)"


def url_of(sig):
    return f"https://i.pinimg.com/400x/{sig[0:2]}/{sig[2:4]}/{sig[4:6]}/{sig}.jpg"


def load_pairs():
    with (STL_DIR / "home.json").open() as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    cats = json.loads((STL_DIR / "home-cat.json").read_text())
    return pairs, cats


def fetch(sig, save=True, timeout=15):
    """(sig, 결과) 결과 = "ok" / "http_<코드>" / "not_image" / "error:<종류>". 받은 이미지는 IMG_DIR 에 저장"""
    path = IMG_DIR / f"{sig}.jpg"
    if path.exists():
        return sig, "ok"
    req = urllib.request.Request(url_of(sig), headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        return sig, f"http_{e.code}"
    except Exception as e:  # noqa: BLE001 (네트워크 오류 종류를 그대로 기록)
        return sig, f"error:{type(e).__name__}"
    try:
        from PIL import Image
        Image.open(BytesIO(data)).verify()
    except Exception:  # noqa: BLE001
        return sig, "not_image"
    if save:
        path.write_bytes(data)
    return sig, "ok"


def fetch_many(sigs, workers=8):
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(fetch, sigs))


def probe(args):
    pairs, _ = load_pairs()
    rng = random.Random(2026)
    scenes = rng.sample(sorted({p["scene"] for p in pairs}), 100)
    products = rng.sample(sorted({p["product"] for p in pairs}), 100)
    t = time.time()
    for name, sigs in (("방 사진(scene)", scenes), ("상품 사진(product)", products)):
        res = fetch_many(sigs)
        c = Counter(res.values())
        print(f"{name}: 받아짐 {c['ok']}/100  {dict(c)}")
    print(f"({time.time() - t:.0f}초)")
    json.dump({"scenes": scenes, "products": products}, (OUT / "probe_sample.json").open("w"))


# STL 카테고리 → 우리 카탈로그 품목 (CLIP 으로 이 품목들 안에서 가장 비슷한 상품을 찾는다)
#   대응 = 같은 품목 / 일부 = 범위가 다름 / 없음 = 우리 카탈로그에 그 품목이 없음
MAPPING = {
    "Home & Garden|Decor|Throw Pillows": ("대응", ["Throw Pillow Covers"]),
    "Home & Garden|Decor|Rugs": ("대응", ["Area Rugs"]),
    "Home & Garden|Decor|Mirrors": ("대응", ["Wall Mirrors"]),
    "Home & Garden|Decor|Window Treatments|Curtains & Drapes": ("대응", ["Curtains"]),
    "Furniture|Chairs": ("일부", ["Chairs", "Desk Chairs"]),
    "Home & Garden|Decor": ("일부", ["Vases", "Candleholders", "Wall Art", "Picture Frames", "Artificial Plants",
                                     "Bookends", "Desk Clocks", "Wall Clocks", "Floating Shelves"]),
    "Furniture|Chairs|Table & Bar Stools": ("없음", []),   # 우리 Chairs 중 stool 은 16개뿐
    "Furniture|Sofas": ("없음", []),
    "Home & Garden|Lighting|Lamps": ("없음", []),
    "Home & Garden|Lighting|Lighting Fixtures|Ceiling Light Fixtures": ("없음", []),
    "Hardware|Plumbing|Plumbing Fixtures|Faucets": ("없음", []),
}
TOP_K = 5


def cats(args):
    import csv
    pairs, catmap = load_pairs()
    rows = list(csv.DictReader(open("out/backend/products.csv", encoding="utf-8")))
    n_all, n_rec = Counter(r["category"] for r in rows), Counter(r["category"] for r in rows if r["recommendable"] == "true")
    c = Counter(catmap[p["product"]] for p in pairs)
    prods, scenes = defaultdict(set), defaultdict(set)
    for p in pairs:
        prods[catmap[p["product"]]].add(p["product"])
        scenes[catmap[p["product"]]].add(p["scene"])
    print("| STL 카테고리 | 쌍 | 상품 | 장면 | 대응 | 우리 품목 (카탈로그 / 추천 후보) |")
    print("|---|---|---|---|---|---|")
    for k, n in c.most_common():
        kind, ours = MAPPING[k]
        print(f"| {k} | {n:,} | {len(prods[k]):,} | {len(scenes[k]):,} | {kind} | "
              + (", ".join(f"{o} ({n_all[o]:,}/{n_rec[o]:,})" for o in ours) or "-") + " |")


def build(args):
    import csv

    import numpy as np
    import open_clip
    import torch
    from PIL import Image

    pairs, catmap = load_pairs()
    rng = random.Random(2026)
    by_cat = defaultdict(list)
    for p in pairs:
        if MAPPING[catmap[p["product"]]][1]:
            by_cat[catmap[p["product"]]].append(p)
    chosen = []
    for k, ps in sorted(by_cat.items()):
        rng.shuffle(ps)
        seen = set()
        for p in ps:  # 장면이 겹치지 않게 품목별 N쌍
            if p["scene"] not in seen:
                seen.add(p["scene"])
                chosen.append(p)
            if len(seen) >= args.per_category:
                break
    sigs = sorted({p["scene"] for p in chosen} | {p["product"] for p in chosen})
    print(f"쌍 {len(chosen):,}개, 이미지 {len(sigs):,}장 받기")
    res = fetch_many(sigs)
    fail = Counter(v for v in res.values() if v != "ok")
    print(f"  받아짐 {sum(v == 'ok' for v in res.values()):,}/{len(sigs):,}  실패 {dict(fail)}")
    chosen = [p for p in chosen if res[p["scene"]] == "ok" and res[p["product"]] == "ok"]

    # 정답 상품 사진의 CLIP 벡터 (우리 상품 이미지와 같은 모델)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
    model = model.to(device).eval()
    prod_sigs = sorted({p["product"] for p in chosen})
    vecs = {}
    for i in range(0, len(prod_sigs), 64):
        batch = prod_sigs[i:i + 64]
        x = torch.stack([preprocess(Image.open(IMG_DIR / f"{s}.jpg").convert("RGB")) for s in batch]).to(device)
        with torch.no_grad():
            v = model.encode_image(x)
            v = (v / v.norm(dim=-1, keepdim=True)).cpu().float().numpy()
        vecs.update(zip(batch, v))

    # 우리 카탈로그: 추천 후보만 (서비스가 실제로 보여 줄 수 있는 상품)
    ids = Path("out/backend/image_emb_ids.txt").read_text().split()
    emb = np.fromfile("out/backend/image_emb.f32", dtype="<f4").reshape(len(ids), -1)
    index = {iid: k for k, iid in enumerate(ids)}
    products = {r["item_id"]: r for r in csv.DictReader(open("out/backend/products.csv", encoding="utf-8"))}
    pool = defaultdict(list)
    for iid, r in products.items():
        if r["recommendable"] == "true" and iid in index:
            pool[r["category"]].append(iid)

    out_rows = []
    sims_by_cat = defaultdict(list)
    for p in chosen:
        k = catmap[p["product"]]
        kind, ours = MAPPING[k]
        cand = [i for o in ours for i in pool[o]]
        s = emb[[index[i] for i in cand]] @ vecs[p["product"]]
        top = np.argsort(-s)[:TOP_K]
        out_rows.append({
            "scene": p["scene"], "product": p["product"], "bbox": p["bbox"], "stl_category": k, "match": kind,
            "scene_url": url_of(p["scene"]), "product_url": url_of(p["product"]),
            "top5": [{"item_id": cand[j], "category": products[cand[j]]["category"],
                      "name": products[cand[j]]["name"], "sim": round(float(s[j]), 4)} for j in top],
        })
        sims_by_cat[k].append(float(s[top[0]]))
    with (OUT / "stl_home_eval.jsonl").open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n→ {OUT / 'stl_home_eval.jsonl'}: {len(out_rows):,}쌍")
    print("1위 상품 CLIP 유사도 (정답 상품 사진 ↔ 우리 상품 사진)")
    for k, v in sims_by_cat.items():
        v = np.array(v)
        print(f"  {k:<58} {len(v):>4}쌍  중앙 {np.median(v):.3f}  0.8 이상 {np.mean(v >= 0.8) * 100:4.1f}%  0.7 미만 {np.mean(v < 0.7) * 100:4.1f}%")
    if args.html:
        write_viewer(out_rows[:: max(1, len(out_rows) // 60)])


def write_viewer(rows):
    """눈으로 확인용 (로컬 이미지 경로, 저장소에 올리지 않는 interim/ 안)"""
    cards = []
    for r in rows:
        tops = "".join(f'<figure><img src="../../images/{t["item_id"]}.jpg"><figcaption>{t["category"]}<br>{t["sim"]:.2f}</figcaption></figure>'
                       for t in r["top5"])
        cards.append(f'<div class="row"><figure><img src="images/{r["scene"]}.jpg"><figcaption>장면</figcaption></figure>'
                     f'<figure class="gt"><img src="images/{r["product"]}.jpg"><figcaption>{r["stl_category"].split("|")[-1]}</figcaption></figure>{tops}</div>')
    html = ("<!DOCTYPE html><meta charset='utf-8'><title>STL-Home 확인</title><style>body{font-family:sans-serif}"
            ".row{display:flex;gap:6px;margin:10px 0;border-bottom:1px solid #ddd}figure{margin:0;width:130px;font-size:11px}"
            "img{width:130px;height:130px;object-fit:contain;background:#f4f4f4}.gt img{outline:3px solid #2b6cb0}</style>"
            + "".join(cards))
    (OUT / "viewer.html").write_text(html, encoding="utf-8")
    print(f"확인용 화면 → {OUT / 'viewer.html'}")


def check(args):
    import numpy as np
    pairs, catmap = load_pairs()
    per_scene = defaultdict(set)
    for p in pairs:
        per_scene[p["scene"]].add(p["product"])
    print(f"home.json: 쌍 {len(pairs):,}  장면 {len(per_scene):,}  상품 {len({p['product'] for p in pairs}):,}")
    dist = Counter(min(len(v), 6) for v in per_scene.values())
    print("장면당 상품 수: " + "  ".join(f"{k if k < 6 else '6+'}개 {n:,}" for k, n in sorted(dist.items())))
    print(f"  평균 {np.mean([len(v) for v in per_scene.values()]):.2f}, 2개 이상 {sum(len(v) >= 2 for v in per_scene.values()):,}")
    # 같은 박스(위치)에 붙은 상품들은 같은 물건의 대안 상품 → 「물건」 = 장면 안 서로 다른 박스
    boxes = defaultdict(lambda: defaultdict(list))
    for p in pairs:
        boxes[p["scene"]][tuple(round(x, 2) for x in p["bbox"])].append(p["product"])
    bd = Counter(min(len(b), 4) for b in boxes.values())
    print("장면당 물건(서로 다른 박스) 수: " + "  ".join(f"{k if k < 4 else '4+'}개 {n:,}" for k, n in sorted(bd.items())))

    rows = [json.loads(l) for l in (OUT / "stl_home_eval.jsonl").open(encoding="utf-8")]
    top1 = defaultdict(list)
    for r in rows:
        top1[r["stl_category"]].append(r["top5"][0]["sim"])
    chairs = [r for r in rows if r["stl_category"] == "Furniture|Chairs"]
    print(f"Chairs 1위가 Desk Chairs 인 비율: {sum(r['top5'][0]['category'] == 'Desk Chairs' for r in chairs)}/{len(chairs)}")

    # 1위 짝 50쌍 확인 화면 (대응 4품목·의자 9쌍씩 + Decor 5쌍, 유사도 고르게 보이도록 정렬된 목록에서 등간격)
    rng = random.Random(7)
    pick = []
    for k in sorted(top1):
        rs = sorted((r for r in rows if r["stl_category"] == k), key=lambda r: r["top5"][0]["sim"])
        n = 5 if k == "Home & Garden|Decor" else 9
        pick += [rs[int(i * (len(rs) - 1) / (n - 1))] for i in range(n)]
    rng.shuffle(pick)
    cards = "".join(
        f'<tr><td>{n}</td><td><img src="images/{r["product"]}.jpg"><br>{r["stl_category"].split("|")[-1]}</td>'
        f'<td><img src="../../images/{r["top5"][0]["item_id"]}.jpg"><br>{r["top5"][0]["category"]} · {r["top5"][0]["name"][:60]}</td>'
        f'<td class="s">{r["top5"][0]["sim"]:.3f}</td></tr>' for n, r in enumerate(pick, 1))
    html = ("<!DOCTYPE html><meta charset='utf-8'><title>STL 1위 짝 50쌍</title><style>body{font-family:sans-serif;margin:20px}"
            "td{border-bottom:1px solid #ddd;padding:6px;font-size:12px;vertical-align:top;width:220px}"
            "img{width:200px;height:200px;object-fit:contain;background:#f4f4f4}.s{font-size:20px;font-weight:bold;width:80px}"
            "</style><p>왼쪽 = STL 정답 상품 사진, 가운데 = 같은 품목 안에서 CLIP 으로 가장 비슷한 우리 상품, 오른쪽 = 유사도. "
            "「비슷하다」고 볼 만한 유사도가 어디서부터인지 봐 주세요. (이미지는 평가 전용, 저장소에 올리지 않음)</p>"
            "<table><tr><th>#</th><th>STL 상품</th><th>우리 상품 1위</th><th>유사도</th></tr>" + cards + "</table>")
    (OUT / "match50.html").write_text(html, encoding="utf-8")
    print(f"확인 화면 → {OUT / 'match50.html'} ({len(pick)}쌍)")

    # 우리 상품 2개 이상과 이어지는 장면 추정: 상품마다 품목별 「1위 유사도 ≥ 기준」 비율을 연결 확률로 보고 독립 가정
    for with_decor in (False, True):
        for th in (0.7, 0.75, 0.8):
            rate = {k: float(np.mean(np.array(v) >= th)) for k, v in top1.items()
                    if with_decor or k != "Home & Garden|Decor"}
            exp2, exp2cat = 0.0, 0.0
            for prods in per_scene.values():
                ps = [rate[catmap[x]] for x in prods if catmap[x] in rate]
                # 연결 수의 분포 (포아송 이항)
                d = np.array([1.0])
                for q in ps:
                    d = np.convolve(d, [1 - q, q])
                exp2 += d[2:].sum()
                # 서로 다른 품목 2개 이상: 품목마다 「하나라도 연결」 확률
                cat_p = defaultdict(lambda: 1.0)
                for x in prods:
                    if catmap[x] in rate:
                        cat_p[catmap[x]] *= 1 - rate[catmap[x]]
                d = np.array([1.0])
                for miss in cat_p.values():
                    d = np.convolve(d, [miss, 1 - miss])
                exp2cat += d[2:].sum()
            exp2box = 0.0
            for bs in boxes.values():
                d = np.array([1.0])
                for prods in bs.values():
                    qs = [rate[catmap[x]] for x in prods if catmap[x] in rate]
                    hit = 1 - float(np.prod([1 - q for q in qs])) if qs else 0.0
                    d = np.convolve(d, [1 - hit, hit])
                exp2box += d[2:].sum()
            print(f"Decor {'포함' if with_decor else '제외'} 기준 {th}: 상품 2개 이상 연결 장면 ≈ {exp2:,.0f}  "
                  f"서로 다른 물건 2개 이상 ≈ {exp2box:,.0f}  서로 다른 품목 2개 이상 ≈ {exp2cat:,.0f}")
    usable = [v for v in per_scene.values() if sum(MAPPING[catmap[x]][1] != [] for x in v) >= 2]
    print(f"상한 (대응 품목 상품이 2개 이상인 장면, 연결 100% 가정): {len(usable):,}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    sub.add_parser("cats")
    sub.add_parser("check")
    b = sub.add_parser("build")
    b.add_argument("--per-category", type=int, default=200, help="품목별 쌍 수 (장면이 겹치지 않게)")
    b.add_argument("--html", action="store_true", help="눈으로 확인할 화면도 만든다 (interim/stl/viewer.html)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"probe": probe, "cats": cats, "build": build, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
