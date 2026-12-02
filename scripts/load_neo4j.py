"""
지식그래프(out/interior/raw)를 Neo4j에 올려서 눈으로 볼 수 있게 한다.

노드
  (:Item {id, name, title, scope, category, price, image_url})
  (:Aux  {id, name, type})  + 종류별 라벨 :Style :Color :Material :Finish :Category :Brand :PriceRange
  (:User {id})              ← --with-users 를 줄 때만 (상호작용이 많아 기본은 끔)

관계
  (:Item)-[:HAS_STYLE|MADE_OF|HAS_COLOR|HAS_FINISH|IN_CATEGORY|BY_BRAND|IN_PRICE_RANGE]->(:Aux)
  (:Aux)-[:SHADE_OF]->(:Aux)
  (:User)-[:REVIEWED {rating, timestamp}]->(:Item)   ← --with-users 일 때만

접속 정보는 환경 변수(.env)에서 읽는다:
  NEO4J_URI (기본 bolt://localhost:7687), NEO4J_USER (기본 neo4j), NEO4J_PASSWORD

실행 (interior-data 폴더에서):
  pip install neo4j python-dotenv
  python scripts/load_neo4j.py            # 지식그래프만
  python scripts/load_neo4j.py --with-users
"""
import argparse
import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

KG_DIR = Path("out/interior/raw")
ITEMS_META = Path("interim/items_normalized.jsonl")
BATCH = 5000

AUX_LABELS = {
    "style": "Style", "color": "Color", "material": "Material", "finish": "Finish",
    "category": "Category", "brand": "Brand", "price_range": "PriceRange",
}


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chunks(rows, size=BATCH):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def run_batches(session, query, rows, label):
    for part in chunks(rows):
        session.run(query, rows=part)
    print(f"  {label}: {len(rows):,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-users", action="store_true", help="사용자와 리뷰 관계도 올림")
    args = parser.parse_args()

    load_dotenv()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise SystemExit("NEO4J_PASSWORD 환경 변수가 없습니다. .env에 직접 설정해 주세요.")

    # ① 파일 읽기
    items = read_csv(KG_DIR / "items.csv")
    auxs = read_csv(KG_DIR / "auxs.csv")
    triples = read_csv(KG_DIR / "kg.csv")
    item_ids = {r["item_id"] for r in items}

    meta = {}
    with ITEMS_META.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["item_id"] in item_ids:
                meta[it["item_id"]] = it

    item_rows = [{
        "id": r["item_id"],
        "name": r["name"],
        "title": meta.get(r["item_id"], {}).get("title"),
        "scope": meta.get(r["item_id"], {}).get("scope"),
        "category": meta.get(r["item_id"], {}).get("category_fine"),
        "price": meta.get(r["item_id"], {}).get("price"),
        "image_url": meta.get(r["item_id"], {}).get("image_url"),
    } for r in items]

    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as s:
        print("기존 데이터 삭제 후 다시 올립니다.")
        s.run("MATCH (n) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS")

        # ② 제약 조건 (같은 id가 두 번 생기지 않게 + 조회 속도)
        s.run("CREATE CONSTRAINT item_id IF NOT EXISTS FOR (n:Item) REQUIRE n.id IS UNIQUE")
        s.run("CREATE CONSTRAINT aux_id IF NOT EXISTS FOR (n:Aux) REQUIRE n.id IS UNIQUE")
        s.run("CREATE CONSTRAINT user_id IF NOT EXISTS FOR (n:User) REQUIRE n.id IS UNIQUE")

        # ③ 상품 노드
        run_batches(s, """
            UNWIND $rows AS r
            MERGE (i:Item {id: r.id})
            SET i.name = r.name, i.title = r.title, i.scope = r.scope,
                i.category = r.category, i.price = r.price, i.image_url = r.image_url
        """, item_rows, "Item")

        # ④ 보조 노드 (종류별 라벨을 따로 붙여서 브라우저에서 색이 구분되게)
        for aux_type, label in AUX_LABELS.items():
            rows = [{"id": a["aux_id"], "name": a["name"]} for a in auxs if a["aux_type"] == aux_type]
            if rows:
                run_batches(s, f"""
                    UNWIND $rows AS r
                    MERGE (a:Aux {{id: r.id}})
                    SET a.name = r.name, a.type = '{aux_type}', a:{label}
                """, rows, f"Aux:{label}")

        # ⑤ 관계 (관계 이름을 대문자로 바꿔 Neo4j 관계 타입으로)
        by_relation = {}
        for t in triples:
            by_relation.setdefault(t["relation"], []).append({"h": t["head"], "t": t["tail"]})
        for relation, rows in by_relation.items():
            rel_type = relation.upper()
            head_label = "Aux" if relation == "shade_of" else "Item"
            run_batches(s, f"""
                UNWIND $rows AS r
                MATCH (h:{head_label} {{id: r.h}}), (t:Aux {{id: r.t}})
                MERGE (h)-[:{rel_type}]->(t)
            """, rows, f"-[:{rel_type}]->")

        # ⑥ (선택) 사용자와 리뷰
        if args.with_users:
            rows = []
            with (KG_DIR / "interactions.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    rows.append({"u": r["user_id"], "i": r["item_id"],
                                 "rating": r.get("rating"), "ts": r.get("timestamp")})
            run_batches(s, """
                UNWIND $rows AS r
                MERGE (u:User {id: r.u})
                WITH u, r
                MATCH (i:Item {id: r.i})
                MERGE (u)-[e:REVIEWED]->(i)
                SET e.rating = r.rating, e.timestamp = r.ts
            """, rows, "-[:REVIEWED]->")

        counts = s.run("""
            MATCH (n) WITH labels(n) AS l, count(*) AS c
            RETURN l, c ORDER BY c DESC
        """).data()
    driver.close()

    print("\n노드 수:")
    for row in counts:
        print(f"  {':'.join(row['l']):<20} {row['c']:,}")
    print("\nNeo4j 브라우저: http://localhost:7474")


if __name__ == "__main__":
    main()
