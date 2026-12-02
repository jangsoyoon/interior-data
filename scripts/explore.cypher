// ─────────────────────────────────────────────────────────────
// 인테리어 지식그래프 탐색용 Cypher 모음
// Neo4j 브라우저(http://localhost:7474)에 하나씩 붙여 넣어 실행
// ─────────────────────────────────────────────────────────────

// 0. 전체 구조 한눈에 보기 (노드 종류와 관계 종류가 어떻게 이어지는지)
CALL db.schema.visualization();

// 1. 관계별 개수
MATCH ()-[r]->() RETURN type(r) AS relation, count(*) AS cnt ORDER BY cnt DESC;

// 2. 보조 노드별로 연결된 상품 수 (거대 노드 확인)
MATCH (a:Aux)<-[]-(i:Item)
RETURN a.type AS type, a.name AS name, count(i) AS items
ORDER BY items DESC LIMIT 30;

// 3. 식탁 하나와 그 속성들 (상품 하나의 이웃)
MATCH (i:Item {category: 'Tables'})
WITH i LIMIT 1
MATCH (i)-[r]->(a:Aux)
RETURN i, r, a;

// 4. 식탁과 의자가 어떤 속성으로 이어지는지 (어울림의 근거가 되는 경로)
MATCH (t:Item {category: 'Tables'})
WITH t LIMIT 1
MATCH (t)-[r1]->(a:Aux)<-[r2]-(c:Item {category: 'Chairs'})
WHERE a.type IN ['style', 'finish', 'color', 'material']
RETURN t, r1, a, r2, c LIMIT 50;

// 5. 식탁 하나에 대해, 공유 속성이 많은 의자 상위 10개 (추천 시제품과 같은 원리)
MATCH (t:Item {category: 'Tables'})
WITH t LIMIT 1
MATCH (t)-[]->(a:Aux)<-[]-(c:Item {category: 'Chairs'})
WHERE a.type IN ['style', 'finish', 'color', 'material', 'price_range']
RETURN t.name AS table, c.name AS chair, collect(a.name) AS shared, count(a) AS score
ORDER BY score DESC LIMIT 10;

// 6. 세부 색상 → 큰 색상 구조
MATCH (s:Color)-[r:SHADE_OF]->(b:Color) RETURN s, r, b;

// 7. 특정 스타일 노드를 중심으로 어떤 카테고리 상품들이 모여 있는지
MATCH (st:Style {name: 'Mid-Century Modern'})<-[:HAS_STYLE]-(i:Item)
RETURN i.category AS category, count(*) AS items ORDER BY items DESC;

// 8. 스타일과 마감이 함께 쓰이는 조합 (어떤 스타일에 어떤 마감이 많은지)
MATCH (st:Style)<-[:HAS_STYLE]-(i:Item)-[:HAS_FINISH]->(f:Finish)
RETURN st.name AS style, f.name AS finish, count(*) AS items
ORDER BY items DESC LIMIT 20;

// 9. (--with-users 로 올렸을 때) 식탁과 의자를 함께 리뷰한 사용자
MATCH (u:User)-[:REVIEWED]->(t:Item {category: 'Tables'}),
      (u)-[:REVIEWED]->(c:Item {category: 'Chairs'})
RETURN u, t, c LIMIT 25;
