"""Thread-safe SQLite WAL + FTS5 Knowledge Graph store with provenance & delta/tombstone sync."""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import threading
from collections import deque
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any, cast

import networkx as nx
import numpy as np

from src.graph.canonicalizer import normalize_alias, normalize_relation_type
from src.schemas import (
    EntityType,
    GraphCommunity,
    GraphEntity,
    GraphMention,
    GraphRelation,
)

_SCHEMA_VERSION = 1
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]+")


def _vec_to_blob(vec: list[float]) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tobytes()


def _normalize_query_vec(vec: list[float]) -> np.ndarray[Any, np.dtype[np.float32]]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _fts_query(text: str) -> str | None:
    terms = _FTS_TOKEN_RE.findall(text)
    if not terms:
        return None
    # Limit terms so very long queries remain fast and stay within FTS5 limits
    deduped = list(dict.fromkeys(t.lower() for t in terms if len(t) >= 2))[:16]
    if not deduped:
        deduped = list(dict.fromkeys(terms))[:16]
    return " OR ".join(f'"{t}"*' for t in deduped)


class SQLiteGraphStore:
    """Local SQLite WAL + FTS5 graph store supporting hybrid resolution, traversal & communities."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._revision = 0
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    @property
    def revision(self) -> int:
        return self._revision

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                embedding_blob BLOB,
                embedding_model TEXT,
                embedding_dims INTEGER DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);
            CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name COLLATE NOCASE);

            CREATE TABLE IF NOT EXISTS entity_aliases (
                entity_id TEXT NOT NULL,
                alias_norm TEXT NOT NULL,
                PRIMARY KEY (entity_id, alias_norm),
                FOREIGN KEY (entity_id) REFERENCES entities(entity_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_aliases_norm ON entity_aliases(alias_norm);

            CREATE TABLE IF NOT EXISTS entity_mentions (
                entity_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                parent_id TEXT NOT NULL,
                surface_form TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL DEFAULT 1.0,
                PRIMARY KEY (entity_id, doc_id, parent_id),
                FOREIGN KEY (entity_id) REFERENCES entities(entity_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_mentions_doc ON entity_mentions(doc_id);
            CREATE INDEX IF NOT EXISTS idx_mentions_entity ON entity_mentions(entity_id);
            CREATE INDEX IF NOT EXISTS idx_mentions_parent ON entity_mentions(parent_id);

            CREATE TABLE IF NOT EXISTS relations (
                relation_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                weight REAL NOT NULL DEFAULT 1.0,
                FOREIGN KEY (source_id) REFERENCES entities(entity_id) ON DELETE CASCADE,
                FOREIGN KEY (target_id) REFERENCES entities(entity_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_rel_source ON relations(source_id);
            CREATE INDEX IF NOT EXISTS idx_rel_target ON relations(target_id);
            CREATE INDEX IF NOT EXISTS idx_rel_type ON relations(relation_type);

            CREATE TABLE IF NOT EXISTS relation_evidence (
                relation_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                parent_id TEXT NOT NULL,
                fiscal_period TEXT,
                confidence REAL NOT NULL DEFAULT 1.0,
                PRIMARY KEY (relation_id, doc_id, parent_id),
                FOREIGN KEY (relation_id) REFERENCES relations(relation_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_rev_doc ON relation_evidence(doc_id);
            CREATE INDEX IF NOT EXISTS idx_rev_rel ON relation_evidence(relation_id);

            CREATE TABLE IF NOT EXISTS communities (
                community_id TEXT PRIMARY KEY,
                level INTEGER NOT NULL DEFAULT 0,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                top_entities_json TEXT NOT NULL DEFAULT '[]',
                doc_ids_json TEXT NOT NULL DEFAULT '[]',
                size INTEGER NOT NULL DEFAULT 0,
                rank_score REAL NOT NULL DEFAULT 0.0,
                member_digest TEXT NOT NULL DEFAULT '',
                embedding_blob BLOB,
                embedding_model TEXT,
                embedding_dims INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_comm_level ON communities(level);

            CREATE TABLE IF NOT EXISTS community_members (
                community_id TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                PRIMARY KEY (community_id, entity_id),
                FOREIGN KEY (community_id) REFERENCES communities(community_id) ON DELETE CASCADE,
                FOREIGN KEY (entity_id) REFERENCES entities(entity_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_cm_entity ON community_members(entity_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS entities_fts USING fts5(
                entity_id UNINDEXED,
                name,
                aliases,
                description,
                entity_type UNINDEXED
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS communities_fts USING fts5(
                community_id UNINDEXED,
                title,
                summary,
                top_entities
            );

            CREATE TABLE IF NOT EXISTS graph_extraction_cache (
                cache_key TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION};")
        self._conn.commit()

    # ------------------------------------------------------------------ transactions & mutations
    @contextlib.contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire ``_lock`` and execute an atomic ``BEGIN IMMEDIATE`` write transaction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()

    def clear(self) -> None:
        """Clear graph nodes, edges, mentions, evidence & communities (preserves LLM cache)."""
        with self._write_tx() as conn:
            conn.execute("DELETE FROM community_members")
            conn.execute("DELETE FROM communities")
            conn.execute("DELETE FROM communities_fts")
            conn.execute("DELETE FROM relation_evidence")
            conn.execute("DELETE FROM relations")
            conn.execute("DELETE FROM entity_mentions")
            conn.execute("DELETE FROM entity_aliases")
            conn.execute("DELETE FROM entities")
            conn.execute("DELETE FROM entities_fts")
            self._revision += 1

    def _refresh_entities_fts_locked(self, entity_ids: list[str]) -> None:
        unique_ids = list(dict.fromkeys(entity_ids))
        if not unique_ids:
            return
        for i in range(0, len(unique_ids), 200):
            batch = unique_ids[i : i + 200]
            ph = ",".join("?" for _ in batch)
            self._conn.execute(f"DELETE FROM entities_fts WHERE entity_id IN ({ph})", batch)
            rows = self._conn.execute(
                f"SELECT entity_id, name, description, entity_type FROM entities WHERE entity_id IN ({ph})",
                batch,
            ).fetchall()
            alias_rows = self._conn.execute(
                f"SELECT entity_id, alias_norm FROM entity_aliases WHERE entity_id IN ({ph})",
                batch,
            ).fetchall()
            aliases_by_id: dict[str, list[str]] = {}
            for eid, al in alias_rows:
                aliases_by_id.setdefault(str(eid), []).append(str(al))
            fts_rows = [
                (
                    str(eid),
                    str(name),
                    " ".join(aliases_by_id.get(str(eid), [])),
                    str(desc),
                    str(etype),
                )
                for eid, name, desc, etype in rows
            ]
            if fts_rows:
                self._conn.executemany(
                    "INSERT INTO entities_fts (entity_id, name, aliases, description, entity_type) "
                    "VALUES (?, ?, ?, ?, ?)",
                    fts_rows,
                )

    def _delete_documents_locked(self, doc_ids: list[str]) -> int:
        unique_ids = list(dict.fromkeys(doc_ids))
        if not unique_ids:
            return 0

        affected_rel_ids: set[str] = set()
        for i in range(0, len(unique_ids), 200):
            batch = unique_ids[i : i + 200]
            ph = ",".join("?" for _ in batch)
            for (rid,) in self._conn.execute(
                f"SELECT DISTINCT relation_id FROM relation_evidence WHERE doc_id IN ({ph})",
                batch,
            ).fetchall():
                affected_rel_ids.add(str(rid))
            self._conn.execute(f"DELETE FROM entity_mentions WHERE doc_id IN ({ph})", batch)
            self._conn.execute(f"DELETE FROM relation_evidence WHERE doc_id IN ({ph})", batch)

        # Prune relations with zero remaining evidence and recompute weights for surviving ones
        if affected_rel_ids:
            rel_list = sorted(affected_rel_ids)
            for i in range(0, len(rel_list), 200):
                batch = rel_list[i : i + 200]
                ph = ",".join("?" for _ in batch)
                self._conn.execute(
                    f"""
                    DELETE FROM relations
                    WHERE relation_id IN ({ph})
                      AND relation_id NOT IN (
                          SELECT DISTINCT relation_id FROM relation_evidence
                          WHERE relation_id IN ({ph})
                      )
                    """,
                    batch + batch,
                )
                self._conn.execute(
                    f"""
                    UPDATE relations
                    SET weight = COALESCE((
                        SELECT SUM(confidence) FROM relation_evidence re
                        WHERE re.relation_id = relations.relation_id
                    ), 1.0)
                    WHERE relation_id IN ({ph})
                    """,
                    batch,
                )

        # Prune orphaned entities with no mentions and no remaining relations
        orphan_rows = self._conn.execute(
            """
            SELECT entity_id FROM entities
            WHERE entity_id NOT IN (SELECT DISTINCT entity_id FROM entity_mentions)
              AND entity_id NOT IN (SELECT DISTINCT source_id FROM relations)
              AND entity_id NOT IN (SELECT DISTINCT target_id FROM relations)
            """
        ).fetchall()
        orphan_ids = [str(r[0]) for r in orphan_rows]
        for i in range(0, len(orphan_ids), 200):
            batch = orphan_ids[i : i + 200]
            ph = ",".join("?" for _ in batch)
            self._conn.execute(f"DELETE FROM entities_fts WHERE entity_id IN ({ph})", batch)
            self._conn.execute(f"DELETE FROM entities WHERE entity_id IN ({ph})", batch)
        return len(orphan_ids)

    def delete_documents(self, doc_ids: list[str]) -> int:
        """Remove all graph provenance for ``doc_ids`` and prune orphaned nodes/edges."""
        if not doc_ids:
            return 0
        with self._write_tx():
            pruned = self._delete_documents_locked(doc_ids)
            self._revision += 1
        return pruned

    def upsert_document_graph(
        self,
        doc_id: str,
        entities: list[GraphEntity],
        mentions: list[GraphMention],
        relations: list[GraphRelation],
    ) -> None:
        """Idempotently replace the graph subgraph extracted from ``doc_id``."""
        with self._write_tx():
            self._delete_documents_locked([doc_id])

            touched_entities: list[str] = []
            entity_rows = []
            alias_rows: list[tuple[str, str]] = []
            for ent in entities:
                touched_entities.append(ent.entity_id)
                entity_rows.append(
                    (
                        ent.entity_id,
                        ent.name,
                        ent.entity_type,
                        ent.description,
                        json.dumps(ent.metadata),
                    )
                )
                norm_set = {normalize_alias(ent.name), *(normalize_alias(a) for a in ent.aliases)}
                for al in norm_set:
                    if al:
                        alias_rows.append((ent.entity_id, al))

            if entity_rows:
                self._conn.executemany(
                    """
                    INSERT INTO entities (entity_id, name, entity_type, description, metadata_json)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(entity_id) DO UPDATE SET
                        description = CASE
                            WHEN LENGTH(excluded.description) > LENGTH(entities.description)
                            THEN excluded.description
                            ELSE entities.description
                        END
                    """,
                    entity_rows,
                )
            if alias_rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO entity_aliases (entity_id, alias_norm) VALUES (?, ?)",
                    alias_rows,
                )

            mention_rows = [
                (m.entity_id, m.doc_id, m.parent_id, m.surface_form, float(m.confidence))
                for m in mentions
            ]
            if mention_rows:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO entity_mentions
                        (entity_id, doc_id, parent_id, surface_form, confidence)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    mention_rows,
                )

            rel_rows = []
            ev_rows = []
            touched_rels: list[str] = []
            known_entity_ids = {e.entity_id for e in entities}
            for rel in relations:
                if rel.source_id not in known_entity_ids or rel.target_id not in known_entity_ids:
                    continue
                if rel.source_id == rel.target_id:
                    continue
                touched_rels.append(rel.relation_id)
                rel_rows.append(
                    (
                        rel.relation_id,
                        rel.source_id,
                        rel.target_id,
                        normalize_relation_type(rel.relation_type),
                        rel.description,
                        float(rel.weight),
                    )
                )
                parent_list = rel.parent_ids or [f"{doc_id}::doc"]
                for pid in parent_list:
                    ev_rows.append(
                        (
                            rel.relation_id,
                            doc_id,
                            pid,
                            rel.fiscal_period,
                            float(rel.weight),
                        )
                    )

            if rel_rows:
                self._conn.executemany(
                    """
                    INSERT INTO relations
                        (relation_id, source_id, target_id, relation_type, description, weight)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(relation_id) DO UPDATE SET
                        description = CASE
                            WHEN LENGTH(excluded.description) > LENGTH(relations.description)
                            THEN excluded.description
                            ELSE relations.description
                        END
                    """,
                    rel_rows,
                )
            if ev_rows:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO relation_evidence
                        (relation_id, doc_id, parent_id, fiscal_period, confidence)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    ev_rows,
                )
            if touched_rels:
                unique_rels = list(dict.fromkeys(touched_rels))
                for i in range(0, len(unique_rels), 200):
                    batch = unique_rels[i : i + 200]
                    ph = ",".join("?" for _ in batch)
                    self._conn.execute(
                        f"""
                        UPDATE relations
                        SET weight = COALESCE((
                            SELECT SUM(confidence) FROM relation_evidence re
                            WHERE re.relation_id = relations.relation_id
                        ), 1.0)
                        WHERE relation_id IN ({ph})
                        """,
                        batch,
                    )

            self._refresh_entities_fts_locked(touched_entities)
            self._revision += 1

    # ------------------------------------------------------------------ reads & hydration
    def _in_scope_entity_ids_locked(self, allowed_doc_ids: AbstractSet[str]) -> set[str]:
        if not allowed_doc_ids:
            return set()
        in_scope: set[str] = set()
        doc_list = list(allowed_doc_ids)
        for i in range(0, len(doc_list), 200):
            batch = doc_list[i : i + 200]
            ph = ",".join("?" for _ in batch)
            for (eid,) in self._conn.execute(
                f"SELECT DISTINCT entity_id FROM entity_mentions WHERE doc_id IN ({ph})",
                batch,
            ).fetchall():
                in_scope.add(str(eid))
            for sid, tid in self._conn.execute(
                f"""
                SELECT DISTINCT r.source_id, r.target_id
                FROM relations r
                JOIN relation_evidence re ON re.relation_id = r.relation_id
                WHERE re.doc_id IN ({ph})
                """,
                batch,
            ).fetchall():
                in_scope.add(str(sid))
                in_scope.add(str(tid))
        return in_scope

    def _hydrate_entities_locked(
        self,
        entity_ids: list[str],
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> dict[str, GraphEntity]:
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return {}
        unique_ids = list(dict.fromkeys(entity_ids))
        if not unique_ids:
            return {}
        out: dict[str, GraphEntity] = {}
        for i in range(0, len(unique_ids), 200):
            batch = unique_ids[i : i + 200]
            ph = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT entity_id, name, entity_type, description, metadata_json "
                f"FROM entities WHERE entity_id IN ({ph})",
                batch,
            ).fetchall()
            alias_map: dict[str, list[str]] = {}
            for eid, al in self._conn.execute(
                f"SELECT entity_id, alias_norm FROM entity_aliases WHERE entity_id IN ({ph})",
                batch,
            ).fetchall():
                alias_map.setdefault(str(eid), []).append(str(al))
            mention_stats: dict[str, tuple[int, int]] = {}
            degree_map: dict[str, int] = {}
            if allowed_doc_ids is None:
                for eid, dcnt, mcnt in self._conn.execute(
                    f"SELECT entity_id, COUNT(DISTINCT doc_id), COUNT(*) "
                    f"FROM entity_mentions WHERE entity_id IN ({ph}) GROUP BY entity_id",
                    batch,
                ).fetchall():
                    mention_stats[str(eid)] = (int(dcnt), int(mcnt))
                for eid, deg in self._conn.execute(
                    f"""
                    SELECT eid, COUNT(*) FROM (
                        SELECT source_id AS eid FROM relations WHERE source_id IN ({ph})
                        UNION ALL
                        SELECT target_id AS eid FROM relations WHERE target_id IN ({ph})
                    ) GROUP BY eid
                    """,
                    batch + batch,
                ).fetchall():
                    degree_map[str(eid)] = int(deg)
            else:
                scoped_docs: dict[str, set[str]] = {}
                scoped_counts: dict[str, int] = {}
                for eid, did in self._conn.execute(
                    f"SELECT entity_id, doc_id FROM entity_mentions WHERE entity_id IN ({ph})",
                    batch,
                ).fetchall():
                    did_s = str(did)
                    if did_s in allowed_doc_ids:
                        eid_s = str(eid)
                        scoped_docs.setdefault(eid_s, set()).add(did_s)
                        scoped_counts[eid_s] = scoped_counts.get(eid_s, 0) + 1
                for eid_s, cnt in scoped_counts.items():
                    mention_stats[eid_s] = (len(scoped_docs[eid_s]), cnt)

                batch_set = set(batch)
                qualifying_rels: dict[str, tuple[str, str]] = {}
                for rid, sid, tid, did in self._conn.execute(
                    f"""
                    SELECT r.relation_id, r.source_id, r.target_id, re.doc_id
                    FROM relations r
                    JOIN relation_evidence re ON re.relation_id = r.relation_id
                    WHERE r.source_id IN ({ph}) OR r.target_id IN ({ph})
                    """,
                    batch + batch,
                ).fetchall():
                    if str(did) in allowed_doc_ids:
                        qualifying_rels[str(rid)] = (str(sid), str(tid))
                for sid_s, tid_s in qualifying_rels.values():
                    if sid_s in batch_set:
                        degree_map[sid_s] = degree_map.get(sid_s, 0) + 1
                    if tid_s in batch_set:
                        degree_map[tid_s] = degree_map.get(tid_s, 0) + 1

            for eid, name, etype, desc, meta_json in rows:
                eid_s = str(eid)
                dcnt, mcnt = mention_stats.get(eid_s, (0, 0))
                out[eid_s] = GraphEntity(
                    entity_id=eid_s,
                    name=str(name),
                    entity_type=cast(EntityType, str(etype)),
                    description=str(desc),
                    aliases=sorted(alias_map.get(eid_s, [])),
                    doc_count=dcnt,
                    mention_count=mcnt,
                    degree=degree_map.get(eid_s, 0),
                    metadata=json.loads(meta_json) if meta_json else {},
                )
        return out

    def _hydrate_relations_locked(
        self,
        relation_ids: list[str],
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> dict[str, GraphRelation]:
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return {}
        unique_ids = list(dict.fromkeys(relation_ids))
        if not unique_ids:
            return {}
        out: dict[str, GraphRelation] = {}
        for i in range(0, len(unique_ids), 200):
            batch = unique_ids[i : i + 200]
            ph = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT relation_id, source_id, target_id, relation_type, description, weight "
                f"FROM relations WHERE relation_id IN ({ph})",
                batch,
            ).fetchall()
            ev_docs: dict[str, list[str]] = {}
            ev_parents: dict[str, list[str]] = {}
            ev_fp: dict[str, str | None] = {}
            ev_weights: dict[str, float] = {}
            for rid, did, pid, fp, conf in self._conn.execute(
                f"SELECT relation_id, doc_id, parent_id, fiscal_period, confidence "
                f"FROM relation_evidence WHERE relation_id IN ({ph})",
                batch,
            ).fetchall():
                did_s = str(did)
                if allowed_doc_ids is not None and did_s not in allowed_doc_ids:
                    continue
                rid_s = str(rid)
                ev_docs.setdefault(rid_s, []).append(did_s)
                ev_parents.setdefault(rid_s, []).append(str(pid))
                ev_weights[rid_s] = ev_weights.get(rid_s, 0.0) + float(conf)
                if fp and rid_s not in ev_fp:
                    ev_fp[rid_s] = str(fp)
            for rid, sid, tid, rtype, desc, weight in rows:
                rid_s = str(rid)
                if allowed_doc_ids is not None and rid_s not in ev_docs:
                    continue
                eff_weight = ev_weights[rid_s] if allowed_doc_ids is not None else float(weight)
                out[rid_s] = GraphRelation(
                    relation_id=rid_s,
                    source_id=str(sid),
                    target_id=str(tid),
                    relation_type=str(rtype),
                    description=str(desc),
                    weight=round(eff_weight, 4),
                    doc_ids=sorted(set(ev_docs.get(rid_s, []))),
                    parent_ids=sorted(set(ev_parents.get(rid_s, []))),
                    fiscal_period=ev_fp.get(rid_s),
                )
        return out

    def get_entity(self, entity_id: str) -> GraphEntity | None:
        with self._lock:
            return self._hydrate_entities_locked([entity_id]).get(entity_id)

    def get_entities(
        self,
        entity_ids: list[str],
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> dict[str, GraphEntity]:
        with self._lock:
            return self._hydrate_entities_locked(entity_ids, allowed_doc_ids=allowed_doc_ids)

    def list_entities(self, entity_type: EntityType | None = None) -> list[GraphEntity]:
        with self._lock:
            if entity_type is not None:
                rows = self._conn.execute(
                    "SELECT entity_id FROM entities WHERE entity_type = ? ORDER BY entity_id",
                    (entity_type,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT entity_id FROM entities ORDER BY entity_id"
                ).fetchall()
            ids = [str(r[0]) for r in rows]
            hydrated = self._hydrate_entities_locked(ids)
            return [hydrated[i] for i in ids if i in hydrated]

    def resolve_entities(
        self,
        query: str,
        entity_type: EntityType | None = None,
        query_vector: list[float] | None = None,
        top_k: int = 8,
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> list[tuple[GraphEntity, float]]:
        """Hybrid entity resolution combining exact alias lookup, FTS5 BM25 & dense cosine."""
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return []
        norm_q = normalize_alias(query)
        scores: dict[str, float] = {}

        with self._lock:
            scoped_eids: set[str] | None = None
            if allowed_doc_ids is not None:
                scoped_eids = self._in_scope_entity_ids_locked(allowed_doc_ids)
                if not scoped_eids:
                    return []

            # 1. Direct entity_id or exact alias match
            if norm_q:
                for (eid,) in self._conn.execute(
                    "SELECT entity_id FROM entities WHERE entity_id = ?",
                    (query.strip(),),
                ).fetchall():
                    scores[str(eid)] = max(scores.get(str(eid), 0.0), 1.2)
                for (eid,) in self._conn.execute(
                    "SELECT entity_id FROM entity_aliases WHERE alias_norm = ?",
                    (norm_q,),
                ).fetchall():
                    scores[str(eid)] = max(scores.get(str(eid), 0.0), 1.0)

            # 2. FTS5 match over names, aliases & descriptions
            fts_expr = _fts_query(query)
            if fts_expr:
                sql = (
                    "SELECT entity_id, bm25(entities_fts) AS rk FROM entities_fts "
                    "WHERE entities_fts MATCH ? "
                    + ("AND entity_type = ? " if entity_type else "")
                    + "ORDER BY rk ASC LIMIT ?"
                )
                params: list[object] = [fts_expr]
                if entity_type:
                    params.append(entity_type)
                fts_limit = max(200, top_k * 20) if scoped_eids is not None else max(20, top_k * 4)
                params.append(fts_limit)
                rows = self._conn.execute(sql, params).fetchall()
                rank_idx = 0
                for eid, _bm25 in rows:
                    eid_s = str(eid)
                    if scoped_eids is not None and eid_s not in scoped_eids:
                        continue
                    fts_score = 0.75 / (1.0 + 0.15 * rank_idx)
                    scores[eid_s] = scores.get(eid_s, 0.0) + fts_score
                    rank_idx += 1

            # 3. Dense cosine similarity over stored L2-normalized float32 embeddings
            if query_vector:
                q_arr = _normalize_query_vec(query_vector)
                q_dim = int(q_arr.shape[0])
                sql_emb = (
                    "SELECT entity_id, embedding_blob FROM entities "
                    "WHERE embedding_blob IS NOT NULL AND embedding_dims = ?"
                )
                emb_params: list[object] = [q_dim]
                if entity_type:
                    sql_emb += " AND entity_type = ?"
                    emb_params.append(entity_type)
                emb_rows = self._conn.execute(sql_emb, emb_params).fetchall()
                if scoped_eids is not None:
                    emb_rows = [r for r in emb_rows if str(r[0]) in scoped_eids]
                if emb_rows:
                    eids = [str(r[0]) for r in emb_rows]
                    mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in emb_rows])
                    sims = mat @ q_arr
                    top_n = min(len(eids), max(20, top_k * 4))
                    top_idx = np.argpartition(sims, -top_n)[-top_n:]
                    for idx in top_idx:
                        sim = float(sims[int(idx)])
                        if sim > 0.15:
                            eid_s = eids[int(idx)]
                            scores[eid_s] = scores.get(eid_s, 0.0) + 0.85 * sim

            # Apply entity_type filter if direct/alias matches slipped in
            if entity_type and scores:
                cand_ids = list(scores.keys())
                valid: set[str] = set()
                for i in range(0, len(cand_ids), 200):
                    batch_c = cand_ids[i : i + 200]
                    ph = ",".join("?" for _ in batch_c)
                    for (eid,) in self._conn.execute(
                        f"SELECT entity_id FROM entities WHERE entity_id IN ({ph}) AND entity_type = ?",
                        [*batch_c, entity_type],
                    ).fetchall():
                        valid.add(str(eid))
                scores = {k: v for k, v in scores.items() if k in valid}

            if scoped_eids is not None:
                scores = {k: v for k, v in scores.items() if k in scoped_eids}

            ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            hydrated = self._hydrate_entities_locked(
                [eid for eid, _ in ordered],
                allowed_doc_ids=allowed_doc_ids,
            )
            return [(hydrated[eid], round(score, 5)) for eid, score in ordered if eid in hydrated]

    def get_neighbors(
        self,
        entity_ids: list[str],
        relation_types: list[str] | None = None,
        hops: int = 1,
        max_edges: int = 40,
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> tuple[list[GraphEntity], list[GraphRelation]]:
        """Deterministic 1-to-3 hop neighborhood traversal returning nodes & provenance edges."""
        if not entity_ids:
            return [], []
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return [], []
        max_h = max(1, min(3, hops))
        norm_rel_types = (
            [normalize_relation_type(rt) for rt in relation_types if rt.strip()]
            if relation_types
            else None
        )

        with self._lock:
            scoped_rel_w: dict[str, float] | None = None
            if allowed_doc_ids is not None:
                scoped_rel_w = {}
                doc_list = list(allowed_doc_ids)
                for i in range(0, len(doc_list), 200):
                    batch_docs = doc_list[i : i + 200]
                    dph = ",".join("?" for _ in batch_docs)
                    for rid, w_sum in self._conn.execute(
                        f"SELECT relation_id, SUM(confidence) FROM relation_evidence "
                        f"WHERE doc_id IN ({dph}) GROUP BY relation_id",
                        batch_docs,
                    ).fetchall():
                        rid_s = str(rid)
                        scoped_rel_w[rid_s] = scoped_rel_w.get(rid_s, 0.0) + float(w_sum)

            visited_nodes: set[str] = set(entity_ids)
            frontier: set[str] = set(entity_ids)
            found_rel_ids: dict[str, float] = {}

            for _ in range(max_h):
                if not frontier:
                    break
                f_list = sorted(frontier)
                rel_clause = ""
                rel_params: list[object] = []
                if norm_rel_types:
                    rph = ",".join("?" for _ in norm_rel_types)
                    rel_clause = f" AND relation_type IN ({rph})"
                    rel_params = list(norm_rel_types)

                hop_rows: list[tuple[str, str, str, float]] = []
                row_cap = max(max_edges * 2, 100)
                for i in range(0, len(f_list), 200):
                    batch = f_list[i : i + 200]
                    ph = ",".join("?" for _ in batch)
                    if scoped_rel_w is None:
                        params: list[object] = [*batch, *batch, *rel_params, row_cap]
                        sql_hop = (
                            f"SELECT relation_id, source_id, target_id, weight "
                            f"FROM relations "
                            f"WHERE (source_id IN ({ph}) OR target_id IN ({ph})){rel_clause} "
                            f"ORDER BY weight DESC LIMIT ?"
                        )
                    else:
                        params = [*batch, *batch, *rel_params]
                        sql_hop = (
                            f"SELECT relation_id, source_id, target_id, weight "
                            f"FROM relations "
                            f"WHERE (source_id IN ({ph}) OR target_id IN ({ph})){rel_clause}"
                        )
                    for rid, sid, tid, weight in self._conn.execute(sql_hop, params).fetchall():
                        rid_s = str(rid)
                        if scoped_rel_w is not None:
                            if rid_s not in scoped_rel_w:
                                continue
                            eff_w = scoped_rel_w[rid_s]
                        else:
                            eff_w = float(weight)
                        hop_rows.append((rid_s, str(sid), str(tid), eff_w))

                hop_rows.sort(key=lambda item: item[3], reverse=True)
                next_frontier: set[str] = set()
                for rid, sid, tid, weight in hop_rows[:row_cap]:
                    found_rel_ids[rid] = weight
                    for nid in (sid, tid):
                        if nid not in visited_nodes:
                            visited_nodes.add(nid)
                            next_frontier.add(nid)
                frontier = next_frontier

            top_rel_ids = [
                rid
                for rid, _ in sorted(found_rel_ids.items(), key=lambda kv: kv[1], reverse=True)[
                    :max_edges
                ]
            ]
            rel_map = self._hydrate_relations_locked(top_rel_ids, allowed_doc_ids=allowed_doc_ids)
            ordered_rels = [rel_map[rid] for rid in top_rel_ids if rid in rel_map]

            # Include in-scope seed nodes + endpoints of selected edges
            if allowed_doc_ids is not None:
                in_scope_eids = self._in_scope_entity_ids_locked(allowed_doc_ids)
                final_node_ids = {eid for eid in entity_ids if eid in in_scope_eids}
            else:
                final_node_ids = set(entity_ids)
            for rel in ordered_rels:
                final_node_ids.add(rel.source_id)
                final_node_ids.add(rel.target_id)
            ent_map = self._hydrate_entities_locked(
                sorted(final_node_ids),
                allowed_doc_ids=allowed_doc_ids,
            )
            ordered_ents = sorted(
                ent_map.values(),
                key=lambda e: (e.entity_id not in entity_ids, -e.degree, -e.doc_count, e.entity_id),
            )
            return ordered_ents, ordered_rels

    def find_shortest_path(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 3,
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> tuple[list[GraphEntity], list[GraphRelation]]:
        """Find shortest undirected entity path up to ``max_hops`` with connecting edge provenance."""
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return [], []
        if source_id == target_id:
            if allowed_doc_ids is None:
                ent = self.get_entity(source_id)
                return ([ent] if ent else []), []
            with self._lock:
                if source_id not in self._in_scope_entity_ids_locked(allowed_doc_ids):
                    return [], []
                ent = self._hydrate_entities_locked(
                    [source_id], allowed_doc_ids=allowed_doc_ids
                ).get(source_id)
                return ([ent] if ent else []), []

        max_h = max(1, min(5, max_hops))
        with self._lock:
            # Lightweight BFS over relations table directly (no full graph export required)
            adj: dict[str, list[tuple[str, str]]] = {}
            if allowed_doc_ids is None:
                rel_rows = self._conn.execute(
                    "SELECT relation_id, source_id, target_id FROM relations"
                ).fetchall()
            else:
                scoped_rel_ids: set[str] = set()
                doc_list = list(allowed_doc_ids)
                for i in range(0, len(doc_list), 200):
                    batch_docs = doc_list[i : i + 200]
                    dph = ",".join("?" for _ in batch_docs)
                    for (rid,) in self._conn.execute(
                        f"SELECT DISTINCT relation_id FROM relation_evidence WHERE doc_id IN ({dph})",
                        batch_docs,
                    ).fetchall():
                        scoped_rel_ids.add(str(rid))
                if not scoped_rel_ids:
                    return [], []
                rel_rows = []
                rid_list = list(scoped_rel_ids)
                for i in range(0, len(rid_list), 200):
                    batch_rids = rid_list[i : i + 200]
                    rph = ",".join("?" for _ in batch_rids)
                    rel_rows.extend(
                        self._conn.execute(
                            f"SELECT relation_id, source_id, target_id FROM relations "
                            f"WHERE relation_id IN ({rph})",
                            batch_rids,
                        ).fetchall()
                    )

            for rid, sid, tid in rel_rows:
                sid_s, tid_s, rid_s = str(sid), str(tid), str(rid)
                adj.setdefault(sid_s, []).append((tid_s, rid_s))
                adj.setdefault(tid_s, []).append((sid_s, rid_s))

            if source_id not in adj or target_id not in adj:
                return [], []

            queue: deque[tuple[str, list[str], list[str]]] = deque([(source_id, [source_id], [])])
            seen: set[str] = {source_id}
            found_nodes: list[str] = []
            found_edges: list[str] = []

            while queue:
                curr, node_path, edge_path = queue.popleft()
                if len(edge_path) >= max_h:
                    continue
                for nxt, rid in adj.get(curr, []):
                    if nxt == target_id:
                        found_nodes = [*node_path, nxt]
                        found_edges = [*edge_path, rid]
                        queue.clear()
                        break
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append((nxt, [*node_path, nxt], [*edge_path, rid]))

            if not found_nodes:
                return [], []
            ent_map = self._hydrate_entities_locked(found_nodes, allowed_doc_ids=allowed_doc_ids)
            rel_map = self._hydrate_relations_locked(found_edges, allowed_doc_ids=allowed_doc_ids)
            return (
                [ent_map[nid] for nid in found_nodes if nid in ent_map],
                [rel_map[rid] for rid in found_edges if rid in rel_map],
            )

    def get_provenance_for_entities(
        self,
        entity_ids: list[str],
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> list[tuple[str, str, str, float]]:
        """Return ``(entity_id, doc_id, parent_id, confidence)`` provenance rows."""
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return []
        unique_ids = list(dict.fromkeys(entity_ids))
        if not unique_ids:
            return []
        rows_out: list[tuple[str, str, str, float]] = []
        with self._lock:
            for i in range(0, len(unique_ids), 200):
                batch = unique_ids[i : i + 200]
                ph = ",".join("?" for _ in batch)
                for eid, did, pid, conf in self._conn.execute(
                    f"SELECT entity_id, doc_id, parent_id, confidence "
                    f"FROM entity_mentions WHERE entity_id IN ({ph})",
                    batch,
                ).fetchall():
                    did_s = str(did)
                    if allowed_doc_ids is not None and did_s not in allowed_doc_ids:
                        continue
                    rows_out.append((str(eid), did_s, str(pid), float(conf)))
        return rows_out

    # ------------------------------------------------------------------ embeddings & communities
    def update_entity_embeddings(
        self,
        embeddings: dict[str, list[float]],
        model_version: str,
    ) -> None:
        if not embeddings:
            return
        rows = [
            (_vec_to_blob(vec), model_version, len(vec), eid)
            for eid, vec in embeddings.items()
            if vec
        ]
        with self._write_tx() as conn:
            conn.executemany(
                """
                UPDATE entities
                SET embedding_blob = ?, embedding_model = ?, embedding_dims = ?
                WHERE entity_id = ?
                """,
                rows,
            )
            self._revision += 1

    def replace_communities(
        self,
        communities: list[GraphCommunity],
        embeddings: dict[str, list[float]] | None = None,
        model_version: str = "",
    ) -> None:
        emb_map = embeddings or {}
        with self._write_tx() as conn:
            conn.execute("DELETE FROM community_members")
            conn.execute("DELETE FROM communities")
            conn.execute("DELETE FROM communities_fts")

            comm_rows = []
            member_rows = []
            fts_rows = []
            for comm in communities:
                vec = emb_map.get(comm.community_id)
                blob = _vec_to_blob(vec) if vec else None
                dims = len(vec) if vec else 0
                comm_rows.append(
                    (
                        comm.community_id,
                        int(comm.level),
                        comm.title,
                        comm.summary,
                        json.dumps(comm.top_entities),
                        json.dumps(comm.doc_ids),
                        int(comm.size),
                        float(comm.rank_score),
                        comm.member_digest,
                        blob,
                        model_version if blob is not None else None,
                        dims,
                    )
                )
                for eid in comm.entity_ids:
                    member_rows.append((comm.community_id, eid))
                fts_rows.append(
                    (
                        comm.community_id,
                        comm.title,
                        comm.summary,
                        " ".join(comm.top_entities),
                    )
                )

            if comm_rows:
                conn.executemany(
                    """
                    INSERT INTO communities (
                        community_id, level, title, summary, top_entities_json, doc_ids_json,
                        size, rank_score, member_digest, embedding_blob, embedding_model, embedding_dims
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    comm_rows,
                )
            if member_rows:
                conn.executemany(
                    "INSERT OR IGNORE INTO community_members (community_id, entity_id) VALUES (?, ?)",
                    member_rows,
                )
            if fts_rows:
                conn.executemany(
                    "INSERT INTO communities_fts (community_id, title, summary, top_entities) "
                    "VALUES (?, ?, ?, ?)",
                    fts_rows,
                )
            self._revision += 1

    def search_communities(
        self,
        query: str,
        level: int | None = None,
        query_vector: list[float] | None = None,
        top_k: int = 6,
        allowed_doc_ids: AbstractSet[str] | None = None,
        require_subset: bool = False,
    ) -> list[tuple[GraphCommunity, float]]:
        """Hybrid FTS5 + dense cosine search over precomputed community summaries."""
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return []
        scores: dict[str, float] = {}
        with self._lock:
            allowed_cids: set[str] | None = None
            if allowed_doc_ids is not None:
                allowed_cids = set()
                for cid, docs_json in self._conn.execute(
                    "SELECT community_id, doc_ids_json FROM communities"
                ).fetchall():
                    doc_ids_raw = json.loads(docs_json) if docs_json else []
                    doc_set = {str(d) for d in doc_ids_raw}
                    if not doc_set:
                        continue
                    if require_subset:
                        if doc_set <= allowed_doc_ids:
                            allowed_cids.add(str(cid))
                    elif doc_set & allowed_doc_ids:
                        allowed_cids.add(str(cid))
                if not allowed_cids:
                    return []

            fts_expr = _fts_query(query)
            if fts_expr:
                sql = (
                    "SELECT c.community_id, bm25(communities_fts) AS rk "
                    "FROM communities_fts "
                    "JOIN communities c ON c.community_id = communities_fts.community_id "
                    "WHERE communities_fts MATCH ? "
                    + ("AND c.level = ? " if level is not None else "")
                    + "ORDER BY rk ASC LIMIT ?"
                )
                params: list[object] = [fts_expr]
                if level is not None:
                    params.append(level)
                fts_limit = max(200, top_k * 20) if allowed_cids is not None else max(20, top_k * 3)
                params.append(fts_limit)
                rank_idx = 0
                for cid, _rk in self._conn.execute(sql, params).fetchall():
                    cid_s = str(cid)
                    if allowed_cids is not None and cid_s not in allowed_cids:
                        continue
                    scores[cid_s] = scores.get(cid_s, 0.0) + 0.75 / (1.0 + 0.15 * rank_idx)
                    rank_idx += 1

            if query_vector:
                q_arr = _normalize_query_vec(query_vector)
                q_dim = int(q_arr.shape[0])
                sql_emb = (
                    "SELECT community_id, embedding_blob FROM communities "
                    "WHERE embedding_blob IS NOT NULL AND embedding_dims = ?"
                )
                emb_params: list[object] = [q_dim]
                if level is not None:
                    sql_emb += " AND level = ?"
                    emb_params.append(level)
                emb_rows = self._conn.execute(sql_emb, emb_params).fetchall()
                if allowed_cids is not None:
                    emb_rows = [r for r in emb_rows if str(r[0]) in allowed_cids]
                if emb_rows:
                    cids = [str(r[0]) for r in emb_rows]
                    mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in emb_rows])
                    sims = mat @ q_arr
                    for idx, cid in enumerate(cids):
                        sim = float(sims[idx])
                        if sim > 0.05:
                            scores[cid] = scores.get(cid, 0.0) + 0.85 * sim

            if allowed_cids is not None:
                scores = {k: v for k, v in scores.items() if k in allowed_cids}

            # Fallback to highest-ranked communities if query had no FTS/dense matches
            if not scores:
                sql_fb = "SELECT community_id, rank_score FROM communities "
                fb_params: list[object] = []
                if level is not None:
                    sql_fb += "WHERE level = ? "
                    fb_params.append(level)
                sql_fb += "ORDER BY rank_score DESC, size DESC"
                if allowed_cids is None:
                    sql_fb += " LIMIT ?"
                    fb_params.append(top_k)
                for cid, rk in self._conn.execute(sql_fb, fb_params).fetchall():
                    cid_s = str(cid)
                    if allowed_cids is not None and cid_s not in allowed_cids:
                        continue
                    scores[cid_s] = max(0.01, float(rk) * 0.1)
                    if len(scores) >= top_k:
                        break

            ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            if not ordered:
                return []
            cids = [cid for cid, _ in ordered]
            ph = ",".join("?" for _ in cids)
            rows = self._conn.execute(
                f"""
                SELECT community_id, level, title, summary, top_entities_json, doc_ids_json,
                       size, rank_score, member_digest
                FROM communities WHERE community_id IN ({ph})
                """,
                cids,
            ).fetchall()
            members_map: dict[str, list[str]] = {}
            for cid, eid in self._conn.execute(
                f"SELECT community_id, entity_id FROM community_members WHERE community_id IN ({ph})",
                cids,
            ).fetchall():
                members_map.setdefault(str(cid), []).append(str(eid))

            comm_map: dict[str, GraphCommunity] = {}
            for cid, lvl, title, summary, top_json, docs_json, size, rk, digest in rows:
                cid_s = str(cid)
                comm_map[cid_s] = GraphCommunity(
                    community_id=cid_s,
                    level=int(lvl),
                    title=str(title),
                    summary=str(summary),
                    entity_ids=sorted(members_map.get(cid_s, [])),
                    top_entities=json.loads(top_json) if top_json else [],
                    doc_ids=json.loads(docs_json) if docs_json else [],
                    size=int(size),
                    rank_score=float(rk),
                    member_digest=str(digest),
                )
            return [(comm_map[cid], round(sc, 5)) for cid, sc in ordered if cid in comm_map]

    # ------------------------------------------------------------------ cache, export & stats
    def get_cached_extraction(self, cache_key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM graph_extraction_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            return str(row[0]) if row is not None else None

    def set_cached_extraction(self, cache_key: str, model_version: str, payload_json: str) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO graph_extraction_cache
                    (cache_key, model_version, payload_json)
                VALUES (?, ?, ?)
                """,
                (cache_key, model_version, payload_json),
            )

    def export_networkx(self, exclude_types: set[str] | None = None) -> nx.Graph:
        """Build an undirected weighted ``networkx.Graph`` projection for PPR & Louvain."""
        g: nx.Graph = nx.Graph()
        excluded = {t.upper() for t in (exclude_types or set())}
        with self._lock:
            node_docs_map: dict[str, set[str]] = {}
            all_doc_ids: set[str] = set()
            for eid, did in self._conn.execute(
                "SELECT entity_id, doc_id FROM entity_mentions"
            ).fetchall():
                did_s = str(did)
                node_docs_map.setdefault(str(eid), set()).add(did_s)
                all_doc_ids.add(did_s)

            rel_doc_weights: dict[str, dict[str, float]] = {}
            rel_doc_periods: dict[str, dict[str, set[str]]] = {}
            for rid, did, fp, conf in self._conn.execute(
                "SELECT relation_id, doc_id, fiscal_period, confidence FROM relation_evidence"
            ).fetchall():
                rid_s = str(rid)
                did_s = str(did)
                doc_map = rel_doc_weights.setdefault(rid_s, {})
                doc_map[did_s] = doc_map.get(did_s, 0.0) + float(conf)
                if fp and str(fp).strip():
                    rel_doc_periods.setdefault(rid_s, {}).setdefault(did_s, set()).add(
                        str(fp).strip()
                    )
                all_doc_ids.add(did_s)

            rel_rows = self._conn.execute(
                "SELECT relation_id, source_id, target_id, relation_type, weight FROM relations"
            ).fetchall()
            for rid, sid, tid, _rtype, _weight in rel_rows:
                r_docs = rel_doc_weights.get(str(rid))
                if r_docs:
                    node_docs_map.setdefault(str(sid), set()).update(r_docs.keys())
                    node_docs_map.setdefault(str(tid), set()).update(r_docs.keys())

            g.graph["total_docs"] = len(all_doc_ids)

            for eid, name, etype in self._conn.execute(
                "SELECT entity_id, name, entity_type FROM entities"
            ).fetchall():
                etype_s = str(etype).upper()
                if etype_s in excluded:
                    continue
                eid_s = str(eid)
                ndocs = frozenset(node_docs_map.get(eid_s, ()))
                g.add_node(
                    eid_s,
                    name=str(name),
                    entity_type=etype_s,
                    doc_ids=ndocs,
                    doc_count=len(ndocs),
                )

            for rid, sid, tid, rtype, weight in rel_rows:
                sid_s, tid_s = str(sid), str(tid)
                if sid_s in g and tid_s in g and sid_s != tid_s:
                    w = max(0.1, float(weight))
                    rid_s = str(rid)
                    rtype_s = str(rtype)
                    r_doc_w = dict(rel_doc_weights.get(rid_s, {}))
                    r_doc_p = {
                        d: frozenset(ps) for d, ps in rel_doc_periods.get(rid_s, {}).items() if ps
                    }
                    r_doc_set = frozenset(r_doc_w.keys())
                    rel_entry: tuple[
                        str, str, dict[str, float], float, dict[str, frozenset[str]]
                    ] = (
                        rid_s,
                        rtype_s,
                        r_doc_w,
                        w,
                        r_doc_p,
                    )
                    if g.has_edge(sid_s, tid_s):
                        edge = g[sid_s][tid_s]
                        edge["weight"] += w
                        edge["relation_ids"].append(rid_s)
                        edge["relation_types"].add(rtype_s)
                        edge["doc_ids"] = edge["doc_ids"] | r_doc_set
                        edge["edge_relations"].append(rel_entry)
                    else:
                        g.add_edge(
                            sid_s,
                            tid_s,
                            weight=w,
                            relation_ids=[rid_s],
                            relation_types={rtype_s},
                            doc_ids=r_doc_set,
                            edge_relations=[rel_entry],
                        )
        return g

    def get_graph_stats(self) -> dict[str, int]:
        with self._lock:
            entities_n = int(self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0])
            relations_n = int(self._conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0])
            mentions_n = int(
                self._conn.execute("SELECT COUNT(*) FROM entity_mentions").fetchone()[0]
            )
            communities_n = int(
                self._conn.execute("SELECT COUNT(*) FROM communities").fetchone()[0]
            )
            return {
                "entities": entities_n,
                "relations": relations_n,
                "mentions": mentions_n,
                "communities": communities_n,
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
