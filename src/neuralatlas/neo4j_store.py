"""Optional Neo4j implementation of the atlas record interface."""

import json
import os
from contextlib import contextmanager
from urllib.parse import urlsplit

from .worker import canonical


class NeoRecords:
    def __init__(self, tx):
        self.tx = tx

    def get(self, namespace, key):
        row = self.tx.run(
            "MATCH (r:AtlasRecord {namespace:$ns,id:$id}) RETURN r.payload AS payload",
            ns=namespace,
            id=key,
        ).single()
        return json.loads(row["payload"]) if row else None

    def put(self, namespace, key, payload, *, fp="", kind="", search="", source="", target=""):
        self.tx.run(
            """MERGE (r:AtlasRecord {namespace:$ns,id:$id})
               SET r += $data""",
            ns=namespace,
            id=key,
            data={
                "fingerprint": fp,
                "kind": kind,
                "search": search.casefold(),
                "source": source,
                "target": target,
                "trusted": payload.get("trusted") if namespace == "proof" else None,
                "payload": canonical(payload).decode(),
            },
        ).consume()
        if namespace == "edge":
            self.tx.run(
                """MATCH (a:AtlasRecord {namespace:'node',id:$source})
                   MATCH (b:AtlasRecord {namespace:'node',id:$target})
                   MERGE (a)-[e:ATLAS_RELATION {id:$id}]->(b)
                   SET e.relation=$relation, e.evidence=$evidence""",
                source=source,
                target=target,
                id=key,
                relation=payload["relation"],
                evidence=payload["evidence"],
            ).consume()

    def parents(self, source, limit):
        rows = self.tx.run(
            """MATCH (n:AtlasRecord {namespace:'node',id:$source})
                     -[e:ATLAS_RELATION {relation:'belongs_to'}]->(p:AtlasRecord)
               RETURN p.id AS id ORDER BY e.id LIMIT $limit""",
            source=source,
            limit=limit,
        )
        return [row["id"] for row in rows]

    def scan(self, namespace, *, fp=None, kind=None, query="", anchor=None, after="", limit=50):
        rows = self.tx.run(
            """MATCH (r:AtlasRecord {namespace:$ns})
               WHERE r.id > $after AND ($fp IS NULL OR r.fingerprint=$fp)
                 AND ($kind IS NULL OR r.kind=$kind)
                 AND ($search_term='' OR r.search CONTAINS $search_term)
                 AND ($anchor IS NULL OR r.source=$anchor OR r.target=$anchor)
               RETURN r.id AS id,r.payload AS payload ORDER BY id LIMIT $limit""",
            ns=namespace,
            after=after,
            fp=fp,
            kind=kind,
            search_term=query.casefold(),
            anchor=anchor,
            limit=limit,
        )
        return [(row["id"], json.loads(row["payload"])) for row in rows]

    def proofs(self, *, after, limit, query, filters):
        condition = ["r.namespace='proof'", "r.id > $after"]
        params = {"after": after, "limit": limit}
        for field in ("fingerprint", "kind", "source", "target"):
            if filters.get(field) is not None:
                condition.append(f"r.{field}=" + "$" + field)
                params[field] = filters[field]
        if query:
            condition.append("r.search CONTAINS $search_term")
            params["search_term"] = query.casefold()
        where = " AND ".join(condition)
        rows = self.tx.run(
            f"""MATCH (r:AtlasRecord) WHERE {where}
                RETURN r.id AS id,r.payload AS payload ORDER BY id LIMIT $limit""",
            **params,
        )
        return [(row["id"], json.loads(row["payload"])) for row in rows]

    def proof_verdicts(self, scope_id):
        rows = self.tx.run(
            """MATCH (r:AtlasRecord {namespace:'proof',target:$target})
               RETURN r.kind AS verdict,r.trusted AS trusted,count(*) AS total""",
            target=scope_id,
        )
        return [(row["verdict"], row["trusted"], row["total"]) for row in rows]


class Neo4jStore:
    def __init__(self):
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise ValueError("Install the graph extra to use Neo4j") from exc

        uri = os.environ["NEURALATLAS_NEO4J_URI"]
        parsed = urlsplit(uri)
        if parsed.scheme != "bolt" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("Neo4j requires a local direct bolt URI")
        self.database = os.environ.get("NEURALATLAS_NEO4J_DATABASE", "neo4j")
        self.driver = GraphDatabase.driver(
            uri,
            auth=(os.environ["NEURALATLAS_NEO4J_USER"], os.environ["NEURALATLAS_NEO4J_PASSWORD"]),
            connection_timeout=4,
            connection_acquisition_timeout=5,
        )
        with self.driver.session(database=self.database) as session:
            session.run(
                """CREATE CONSTRAINT atlas_record_key IF NOT EXISTS FOR (r:AtlasRecord)
                   REQUIRE (r.namespace,r.id) IS UNIQUE"""
            ).consume()
            session.run(
                """CREATE CONSTRAINT atlas_mutex_key IF NOT EXISTS FOR (m:AtlasMutex)
                   REQUIRE m.id IS UNIQUE"""
            ).consume()
            session.run(
                """CREATE INDEX atlas_proof_scope IF NOT EXISTS FOR (r:AtlasRecord)
                   ON (r.namespace,r.target,r.id)"""
            ).consume()
            session.run(
                """CREATE INDEX atlas_proof_component IF NOT EXISTS FOR (r:AtlasRecord)
                   ON (r.namespace,r.source,r.id)"""
            ).consume()

    @contextmanager
    def records(self, write=False, *, consistent=False, timeout=None):
        with self.driver.session(database=self.database) as session:
            with session.begin_transaction(timeout=timeout or 5) as tx:
                if write or consistent:
                    tx.run(
                        """MERGE (m:AtlasMutex {id:'write'})
                           SET m.generation=coalesce(m.generation,0)+1"""
                    ).consume()
                yield NeoRecords(tx)
                tx.commit()

    def close(self):
        self.driver.close()
