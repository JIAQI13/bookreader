from typing import Dict, List, Optional
from neo4j import GraphDatabase
from config import get_neo4j_driver
from utils import get_logger

logger = get_logger("graph_builder")

# Simple schema:
# (:Book {source})
# (:Chunk {id, text, page?, chapter?, source})
# (:Entity {name, type})
# Relationships:
# (Book)-[:HAS_CHUNK]->(Chunk)
# (Chunk)-[:MENTIONS]->(Entity)
# (Entity)-[:CO_OCCURS_WITH]->(Entity) [optional aggregation]

class GraphBuilder:
    def __init__(self, driver=None):
        self.driver = driver or get_neo4j_driver()

    def close(self):
        self.driver.close()

    def init_constraints(self):
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (b:Book) REQUIRE b.source IS UNIQUE")
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE")
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")

    def add_book_and_chunks(self, source: str, chunks: List[Dict]):
        """
        Upsert Book and associate Chunks.
        """
        logger.info(f"Upserting book and {len(chunks)} chunks for source={source}")
        with self.driver.session() as session:
            session.run("MERGE (b:Book {source: $source})", source=source)
            for ch in chunks:
                meta = ch.get("metadata", {})
                session.run(
                    """
                    MERGE (b:Book {source: $source})
                    MERGE (c:Chunk {id: $id})
                    ON CREATE SET c.text = $text,
                                  c.page = $page,
                                  c.chapter = $chapter,
                                  c.source = $source,
                                  c.tokens = $tokens
                    ON MATCH SET c.text = $text
                    MERGE (b)-[:HAS_CHUNK]->(c)
                    """,
                    source=source,
                    id=ch["id"],
                    text=ch["text"],
                    page=meta.get("page"),
                    chapter=meta.get("chapter"),
                    tokens=meta.get("tokens"),
                )

    def add_entities_mentions(self, chunk_id: str, entities: List[Dict]):
        """
        entities: list of {name, type}
        Create MENTIONS edges from Chunk to Entity.
        """
        if not entities:
            return
        with self.driver.session() as session:
            for ent in entities:
                session.run(
                    """
                    MATCH (c:Chunk {id: $chunk_id})
                    MERGE (e:Entity {name: $name})
                    ON CREATE SET e.type = $type
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    chunk_id=chunk_id,
                    name=ent["name"],
                    type=ent.get("type"),
                )

    def neighborhood_for_entities(self, entity_names: List[str], depth: int = 1) -> List[Dict]:
        """
        Returns neighborhood subgraph for given entity names.
        """
        if not entity_names:
            return []
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity) WHERE e.name IN $names
                CALL apoc.path.expandConfig(e, {minLevel:0, maxLevel:$depth}) YIELD path
                RETURN DISTINCT nodes(path) AS nodes, relationships(path) AS rels
                """,
                names=entity_names,
                depth=depth,
            )
            # fallback if APOC not available
            records = []
            try:
                for rec in result:
                    nodes = [dict(n) | {"_label": list(n.labels)[0]} for n in rec["nodes"]]
                    rels = [dict(r) | {"_type": r.type} for r in rec["rels"]]
                    records.append({"nodes": nodes, "relationships": rels})
            except Exception:
                # Simple gather: chunks mentioning entities
                result2 = session.run(
                    """
                    MATCH (e:Entity)-[:MENTIONS] <- (c:Chunk)
                    WHERE e.name IN $names
                    RETURN e, collect(distinct c)[0..25] AS chunks
                    """,
                    names=entity_names,
                )
                for rec in result2:
                    e = dict(rec["e"])
                    chunks = [dict(c) for c in rec["chunks"]]
                    records.append({"entity": e, "chunks": chunks})
            return records