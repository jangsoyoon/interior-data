"""
방 사진 → 사용자 벡터 → 방 사진 → 상품 어울림 (기존 침실·책상 과제)에서 SPiKE 텍스트 투영의 효과를 본다.
방 꾸미기 v4b 층 2 학습의 사용자 투영(text_proj_user.npz)과 상품 투영(text_proj_item.npz)은 같은 학습이라 서로 비교할 수 있다.

사용자 글 (원하는 방 사진 16개 = 침실 10 조합 + 책상 6, Haiku 3회 생성 → 투영 → 평균 → 길이 1)
  (A) 방 사진을 보고 팀원 사용자 프로필 형식(취향 요약 100단어 이하)으로 바로 쓴다.
      시스템 프롬프트는 팀원 것에서 「구매 기록 대신 이 사람이 원하는 방 사진이 주어진다」는 점만 바꿨다.
      분위기 사진이 붙은 조합은 방 사진과 분위기 사진을 함께 보여 준다.
  (B) (팀원 상품 프로필 파일이 오면) 사진 속 가구마다 CLIP 으로 가장 비슷한 카탈로그 상품을 골라 팀원 원재료 글 형식으로

점수: 사용자 투영 벡터 · 상품 투영 벡터 (코사인), 같은 벡터 세트에서 대상 품목 상품들 안에서 0~1 → 서비스 공간 점수에 ×3/6/10.
      벡터 없는 후보는 중립 (범위 안 평균). 서비스 공간 점수 = 공간 속성 ×2 + 사진 15 + 가구 점수 (eval_midterm 과 같음)

하위 명령
  gen-a     (A) 사용자 글 3회 → interim/room_user/A_r{1,2,3}.jsonl
  project   사용자 글 → 사용자 투영 벡터 (회차별 + 3회 평균) interim/room_user/{name}_avg3.f32
  eval      --user <f32 접두어> --items <f32>[:ids] [--label 이름]

실행 (interior-data 폴더에서):
    PYTHONPATH=scripts .venv/bin/python scripts/room_user_fit.py gen-a
    PYTHONPATH=scripts .venv/bin/python scripts/room_user_fit.py project --name A
    PYTHONPATH=scripts .venv/bin/python scripts/room_user_fit.py eval --user interim/room_user/A_avg3 \
        --items out/spike/interior_room_v4b_layer2_text/item_text_emb.f32
"""
import argparse
import base64
import io
import json
import os
import re
import subprocess
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path("interim/room_user")
USER_DIR = Path("out/spike/interior_room_v4b_layer2_text_user")
ITEM_DIR = Path("out/spike/interior_room_v4b_layer2_text")
MODEL = "claude-haiku-5-5"
PRICE = {"in": 0.10, "out": 0.50}
SPACES = ("bedroom", "desk")
RUNS = 3

SYSTEM_A = """Assume you are an expert in bedroom and home office furniture, bedding, and decor recommendation with access to photos of the room a user wants.
Instead of a purchase and review history, you are given one or more photos of the room this user wants to have (a room photo, and optionally a mood photo showing the atmosphere they want).
Please analyze and summarize this user's shopping preferences in terms of product types, design styles, and practical needs.
Your response should be a coherent and fluent paragraph, not exceeding 100 words."""


def team_user_system():
    md = (USER_DIR / "profile_prompt.md").read_text(encoding="utf-8")
    return re.search(r"## 프롬프트 \(시스템 프롬프트, 그대로\)\n\n```text\n(.*?)\n```", md, re.S).group(1)


def inputs():
    """(id, space, photo, mood) — 과제에 나오는 (사진, 분위기 사진) 조합"""
    out = []
    for s in SPACES:
        pool = json.loads(Path(f"interim/{s}_eval_pool.json").read_text(encoding="utf-8"))
        for photo, mood in sorted({(t["photo"], t["mood"] or "") for t in pool}):
            out.append((f"{s}|{photo}|{mood}", s, photo, mood))
    return out


def img_block(path, side=1024):
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def client():
    from anthropic import Anthropic
    from dotenv import load_dotenv
    load_dotenv(".env")  # 키는 출력하지 않는다
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    return Anthropic(default_headers={"anthropic-workspace-id": ws} if ws else None)


def generate(name, system, messages_of, ids):
    """messages_of(id) → content 목록. 회차마다 interim/room_user/{name}_r{k}.jsonl"""
    cl = client()
    OUT.mkdir(parents=True, exist_ok=True)
    cost_path = OUT / "cost.json"
    cost = json.loads(cost_path.read_text()) if cost_path.exists() else {}
    lock = threading.Lock()
    for r in range(1, RUNS + 1):
        path = OUT / f"{name}_r{r}.jsonl"
        done = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
        c = cost.setdefault(f"{name}_r{r}", {"in": 0, "out": 0, "n": 0, "fail": 0})

        def one(i):
            text = ""
            for _ in range(3):
                try:
                    msg = cl.messages.create(model=MODEL, max_tokens=1024, system=system,
                                             thinking={"type": "disabled"}, output_config={"effort": "low"},
                                             messages=[{"role": "user", "content": messages_of(i)}])
                except Exception as e:  # noqa: BLE001
                    print(f"  오류 {i}: {str(e)[:150]}", flush=True)
                    continue
                with lock:
                    c["in"] += msg.usage.input_tokens
                    c["out"] += msg.usage.output_tokens
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
                if text:
                    break
            with lock:
                if not text:
                    c["fail"] += 1
                    return
                c["n"] += 1
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": i, "text": text}, ensure_ascii=False) + "\n")

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, [i for i in ids if i not in done]))
        usd = c["in"] / 1e6 * PRICE["in"] + c["out"] / 1e6 * PRICE["out"]
        print(f"[{name}_r{r}] {c['n']}개 (실패 {c['fail']}), 입력 {c['in']:,} 출력 {c['out']:,} → ${usd:.3f}", flush=True)
    cost_path.write_text(json.dumps(cost, indent=1))


def gen_a(args):
    ins = {i: (s, p, m) for i, s, p, m in inputs()}

    def content(i):
        s, p, m = ins[i]
        c = [{"type": "text", "text": "Room photo:"}, img_block(f"eval-rooms/{s}/{p}")]
        if m:
            c += [{"type": "text", "text": "Mood photo:"}, img_block(f"eval-rooms/{s}/{m}")]
        return c

    (OUT / "A_settings.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "A_settings.json").write_text(json.dumps({
        "model": MODEL, "thinking": "disabled", "effort": "low", "max_tokens": 1024, "runs": RUNS,
        "system": SYSTEM_A, "team_system": team_user_system(), "image": "긴 변 1024px JPEG",
        "inputs": list(ins)}, ensure_ascii=False, indent=1))
    generate("A", SYSTEM_A, content, list(ins))


def run_project(npz_dir, npz, src, dst):
    subprocess.run([str(Path.cwd() / ".venv/bin/python"), "-I", "project_text.py", npz, str(src.resolve()),
                    str(dst.resolve())], cwd=npz_dir, check=True)


def average(prefixes, out, dim=64):
    sets = []
    for p in prefixes:
        ids = Path(f"{p}_ids.txt").read_text().splitlines()
        sets.append(dict(zip(ids, np.fromfile(f"{p}.f32", dtype="<f4").reshape(len(ids), dim))))
    keep = [i for i in sets[0] if all(i in s for s in sets[1:])]
    m = np.mean([[s[i] for i in keep] for s in sets], axis=0)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    m.astype("<f4").tofile(f"{out}.f32")
    Path(f"{out}_ids.txt").write_text("\n".join(keep) + "\n")
    print(f"{len(keep)}개 {len(sets)}회 평균 → {out}.f32")


def project(args):
    pre = []
    for r in range(1, RUNS + 1):
        src = OUT / f"{args.name}_r{r}.jsonl"
        run_project(USER_DIR, "text_proj_user.npz", src, OUT / f"{args.name}_r{r}")
        pre.append(str(OUT / f"{args.name}_r{r}"))
    average(pre, str(OUT / f"{args.name}_avg3"))


def load_set(spec, dim=64):
    from midterm_common import Vectors
    """경로[:ids]. ids 를 안 주면 <경로>_ids.txt, 없으면 같은 폴더 item_ids.txt"""
    path, _, ids = spec.partition(":")
    if not ids:
        own = Path(path[:-4] + "_ids.txt")
        ids = own if own.exists() else Path(path).parent / "item_ids.txt"
    ids = Path(ids).read_text().splitlines()
    return Vectors(ids, np.fromfile(path, dtype="<f4").reshape(len(ids), dim))


def evaluate(args):
    import eval_midterm as em
    from midterm_common import bootstrap_ci, load_products
    from room_worker import merge_profiles

    products = load_products()
    users = load_set(f"{args.user}.f32:{args.user}_ids.txt")
    items = load_set(args.items)
    L = [f"방 사진 → 상품 어울림, 사용자 {args.user}, 상품 {args.items}"
         + (f" ({args.label})" if args.label else "")]
    for space in SPACES:
        pool = json.loads(Path(f"interim/{space}_eval_pool.json").read_text(encoding="utf-8"))
        labels = json.loads(Path(f"{space}_fit_labels.json").read_text(encoding="utf-8"))
        profiles = json.loads(Path(f"interim/{space}_eval_profiles_claude.json").read_text(encoding="utf-8"))
        per, per_cov = defaultdict(list), defaultdict(list)
        n_cand = n_cov = 0
        for t in pool:
            room = merge_profiles(profiles[t["photo"]], profiles[t["mood"]] if t["mood"] else None)
            uv = users.get(f"{space}|{t['photo']}|{t['mood'] or ''}")
            cat_ids = [i for i in items.index if products.get(i, {}).get("cat") == t["target_cat"]]
            sp_all = items.sims(uv, cat_ids)
            lo, hi, mean = np.nanmin(sp_all), np.nanmax(sp_all), float(np.nanmean(sp_all))
            span = (hi - lo) or 1.0
            photo_key = f"eval-rooms/{space}/{em.quote(t['photo'])}" + (
                f"+eval-rooms/{space}/{em.quote(t['mood'])}" if t["mood"] else "")
            cands = []
            for c0 in t["candidates"]:
                k = f"{photo_key}|{t['target_cat']}|{c0['item_id']}"
                if k not in labels or c0["item_id"] not in products:
                    continue
                c = dict(products[c0["item_id"]])
                c["label"], c["img"] = labels[k], c0["img"]
                comp = em.room_components(room, c)
                c["tag"] = em.ROOM_SCALE * sum(em.ROOM[x] * comp[x] for x in em.ROOM) + \
                    em.ROOM_PIECE * em.ROOM_SCALE * em.piece_share(room, c)
                iv = items.get(c["id"])
                c["covered"] = iv is not None
                c["u"] = float(iv @ uv) if iv is not None else mean
                c["u_n"] = (c["u"] - lo) / span
                cands.append(c)
            if len(cands) < 5:
                continue
            n_cand += len(cands)
            n_cov += sum(c["covered"] for c in cands)
            score = {"서비스": lambda c: c["tag"] + em.ROOM_IMAGE * c["img"], "사용자·상품 단독": lambda c: c["u"]}
            for w in (3, 6, 10):
                score[f"서비스+×{w}"] = (lambda w: lambda c: c["tag"] + em.ROOM_IMAGE * c["img"] + w * c["u_n"])(w)
            for m, f in score.items():
                per[m].append(em.rank_ndcg(cands, lambda c: c["label"], f))
            cov = [c for c in cands if c["covered"]]
            if len(cov) >= 5 and any(c["label"] for c in cov):
                for m, f in score.items():
                    per_cov[m].append(em.rank_ndcg(cov, lambda c: c["label"], f))
        name = {"bedroom": "침실", "desk": "책상"}[space]
        for title, P in ((f"{name} (과제 {len(per['서비스'])}개, 벡터 있는 후보 {n_cov}/{n_cand}, 없는 후보 중립)", per),
                         (f"{name} · 벡터 있는 후보만 (과제 {len(per_cov['서비스'])}개)", per_cov)):
            if not P["서비스"] or (P is per_cov and n_cov == n_cand):
                continue
            base = np.array(P["서비스"])
            L.append(f"\n[{title}]  서비스 {base.mean():.3f}")
            for m in P:
                if m == "서비스":
                    continue
                d = np.array(P[m]) - base
                lo_, hi_ = bootstrap_ci(d)
                L.append(f"  {m:<14} {np.mean(P[m]):.3f}  서비스 대비 {d.mean():+.3f} ({lo_:+.3f} ~ {hi_:+.3f})  "
                         f"높음/같음/낮음 {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()}")
        all_ = {m: per[m] for m in per}
        args._all = getattr(args, "_all", defaultdict(list))
        for m in all_:
            args._all[m] += all_[m]
    base = np.array(args._all["서비스"])
    L.append(f"\n[침실 + 책상 합침 (과제 {len(base)}개)]  서비스 {base.mean():.3f}")
    for m in args._all:
        if m == "서비스":
            continue
        d = np.array(args._all[m]) - base
        lo_, hi_ = bootstrap_ci(d)
        L.append(f"  {m:<14} {np.mean(args._all[m]):.3f}  서비스 대비 {d.mean():+.3f} ({lo_:+.3f} ~ {hi_:+.3f})")
    text = "\n".join(L)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


# ─────────────────────────── (B) 가구별 비슷한 상품 → 팀원 원재료 글
PROFILES_FILE = Path("item_llm_profiles_v4b_room.jsonl")
B_MAX = 5


def prep_b(args):
    """사진 속 가구(방 사진 + 분위기 사진)를 박스대로 잘라 CLIP 으로 같은 품목의 k-core 상품(프로필 있는 상품) 중 가장 비슷한 1개.
    품목마다 가장 비슷한 가구 하나, 최대 5개(유사도 높은 순). 원재료 글은 팀원 형식:
    첫 줄 「User's interacted items are:」, 상품을 item_id 순으로 「- 프로필」 (리뷰가 없으니 User comments 없음)"""
    from midterm_common import load_image, load_products
    from room_worker import ClipEmbedder, crop_piece

    prof = {json.loads(l)["item_id"]: json.loads(l)["text"] for l in PROFILES_FILE.open(encoding="utf-8")}
    products, image = load_products(), load_image()
    by_cat = defaultdict(list)
    for i in prof:
        if i in products and image.has(i):
            by_cat[products[i]["cat"]].append(i)
    mats = {c: np.stack([image.get(i) for i in ids]) for c, ids in by_cat.items()}
    clip = ClipEmbedder()
    picks_out, raw_out = {}, []
    for uid, space, photo, mood in inputs():
        pa = json.loads(Path(f"interim/{space}_eval_profiles_claude.json").read_text(encoding="utf-8"))
        best = {}
        for ph in [photo] + ([mood] if mood else []):
            img = Image.open(f"eval-rooms/{space}/{ph}").convert("RGB")
            for p in pa[ph].get("furniture", []):
                cat = p["category"]
                if cat not in mats or not p.get("box"):
                    continue
                crop = crop_piece(img, p["box"])
                if crop is None:
                    continue
                v = clip.embed_image(crop)
                sims = mats[cat] @ (v / np.linalg.norm(v))
                k = int(np.argmax(sims))
                if cat not in best or sims[k] > best[cat]["sim"]:
                    best[cat] = {"cat": cat, "item_id": by_cat[cat][k], "sim": round(float(sims[k]), 4), "from": ph,
                                 "name": products[by_cat[cat][k]]["name"]}
        chosen = sorted(best.values(), key=lambda x: -x["sim"])[:B_MAX]
        picks_out[uid] = chosen
        lines = ["User's interacted items are:"] + [f"- {prof[x['item_id']]}" for x in sorted(chosen, key=lambda x: x["item_id"])]
        raw_out.append({"id": uid, "text": "\n".join(lines), "n_items": len(chosen)})
        print(f"{uid}: " + ", ".join(f"{x['cat']} {x['sim']:.2f}" for x in chosen))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "B_picks.json").write_text(json.dumps(picks_out, ensure_ascii=False, indent=1))
    with (OUT / "B_raw.jsonl").open("w", encoding="utf-8") as f:
        for r in raw_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def gen_b(args):
    raw = {json.loads(l)["id"]: json.loads(l)["text"] for l in (OUT / "B_raw.jsonl").open(encoding="utf-8")}
    generate("B", team_user_system(), lambda i: [{"type": "text", "text": raw[i]}], list(raw))


# ─────────────────────────── (C) 후보 상품의 사진 + 태그 글 (방 꾸미기 팀원 상품 프롬프트)
ROOM_KG = Path("out/interior_v4b_room/raw")
TIER_NAME = {"BUDGET": "Budget", "MID_RANGE": "Mid-Range", "MID-RANGE": "Mid-Range", "PREMIUM": "Premium", "LUXURY": "Luxury"}


def team_item_system():
    md = (ITEM_DIR / "profile_prompt.md").read_text(encoding="utf-8")
    return re.search(r"## 프롬프트 \(시스템 프롬프트, 그대로\)\n\n```text\n(.*?)\n```", md, re.S).group(1)


def candidate_ids():
    u = set()
    for s in SPACES:
        for t in json.loads(Path(f"interim/{s}_eval_pool.json").read_text(encoding="utf-8")):
            u |= {c["item_id"] for c in t["candidates"]}
    return sorted(u)


def catalog_raw(rows, kg_brands, ids):
    """KG 에 없는 상품: 백엔드 카탈로그 태그로 같은 문장 틀 (관계 이름순). 방 꾸미기 v1 KG 규칙을 따라
    나무만으로 된 상품·조화의 Matte 는 빼고, 브랜드는 v4b KG 에 브랜드 노드가 있을 때만"""
    import csv
    from build_kg import WOOD_MATERIALS
    from photo_profiles_v1 import join_names
    rels = {r["relation"]: r["sentence"] for r in csv.DictReader((ROOM_KG / "relations.csv").open(encoding="utf-8"))
            if r["head_type"] == "item"}
    sp = lambda v: [x for x in v.split("|") if x] if v else []
    out = {}
    for i in ids:
        r = rows[i]
        mats, fins = sp(r["materials"]), sp(r["finishes"])
        if "Matte" in fins and ((mats and set(mats) <= WOOD_MATERIALS) or r["category"] == "Artificial Plants"):
            fins = [f for f in fins if f != "Matte"]
        tails = {"has_style": sp(r["styles"]), "made_of": mats, "has_color": sorted(set(sp(r["color_names"]))),
                 "has_finish": fins, "in_category": [r["category"]],
                 "by_brand": [r["brand"]] if r["brand"] in kg_brands else [],
                 "in_price_range": [TIER_NAME[r["price_tier"].upper()]] if r["price_tier"] else []}
        name = r["name"] or r["title"]
        out[i] = " ".join(rels[k].format(head=f"'{name}'", tails=join_names(tails[k])) + "."
                          for k in sorted(rels) if tails.get(k))
    return out


def prep_c(args):
    import csv
    import photo_profiles_v1 as pv
    ids = candidate_ids()
    kg_items = {l.split(",")[1] for l in (ROOM_KG / "kg.csv").open(encoding="utf-8") if l.startswith("item,")}
    in_kg = [i for i in ids if i in kg_items]
    pv.KG_DIR = ROOM_KG
    kg_raw = pv.raw_texts(in_kg)
    rows = {r["item_id"]: r for r in csv.DictReader(Path("out/backend/products.csv").open(encoding="utf-8"))}
    kg_brands = {r["name"] for r in csv.DictReader((ROOM_KG / "auxs.csv").open(encoding="utf-8")) if r["aux_type"] == "brand"}
    # 카탈로그로 만든 글이 KG 글과 얼마나 같은지 KG 상품으로 확인
    cat_for_kg = catalog_raw(rows, kg_brands, in_kg)
    same = sum(cat_for_kg[i] == kg_raw[i] for i in in_kg)
    print(f"후보 {len(ids)} (KG {len(in_kg)}, 카탈로그 {len(ids) - len(in_kg)}). "
          f"KG 상품에서 카탈로그 글 = KG 글: {same}/{len(in_kg)}")
    diff = [i for i in in_kg if cat_for_kg[i] != kg_raw[i]][:3]
    for i in diff:
        print(f"  다름 {i}\n    KG : {kg_raw[i]}\n    카탈: {cat_for_kg[i]}")
    raw = {**catalog_raw(rows, kg_brands, [i for i in ids if i not in kg_items]), **kg_raw}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "C_raw.jsonl").open("w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "text": raw[i], "source": "kg" if i in kg_items else "catalog"},
                               ensure_ascii=False) + "\n")


def gen_c(args):
    from photo_profiles import img_block as small_img
    raw = {json.loads(l)["id"]: json.loads(l)["text"] for l in (OUT / "C_raw.jsonl").open(encoding="utf-8")}
    generate("C", team_item_system(), lambda i: [small_img(f"images/{i}.jpg"), {"type": "text", "text": raw[i]}], list(raw))


def project_c(args):
    pre = []
    for r in range(1, RUNS + 1):
        run_project(ITEM_DIR, "text_proj_item.npz", OUT / f"C_r{r}.jsonl", OUT / f"C_r{r}")
        pre.append(str(OUT / f"C_r{r}"))
    average(pre, str(OUT / "C_avg3"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen-a", "project", "eval", "prep-b", "gen-b", "prep-c", "gen-c", "project-c"])
    ap.add_argument("--name", default="A")
    ap.add_argument("--user")
    ap.add_argument("--items")
    ap.add_argument("--label")
    ap.add_argument("--out")
    a = ap.parse_args()
    {"gen-a": gen_a, "project": project, "eval": evaluate, "prep-b": prep_b, "gen-b": gen_b,
     "prep-c": prep_c, "gen-c": gen_c, "project-c": project_c}[a.cmd](a)


if __name__ == "__main__":
    main()
