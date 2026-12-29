"""SQLite v2 ParentStore for concurrent ParentChunk hydration, FTS5 catalog, delta & KV state."""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.indexing.entity_registry import CompanyEntityRegistry, company_aliases_for
from src.schemas import DocumentMetadata, ImageAsset, ParentChunk, RawDocument

_SCHEMA_VERSION = 2
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]+")
_BULK_DELETE_CHECKPOINT_THRESHOLD = 50


class ParentStore:
    """Thread-safe local SQLite store with WAL read concurrency, FK cascade, FTS5 & KV metadata."""

    def __init__(
        self,
        db_path: str | Path,
        entity_registry: CompanyEntityRegistry | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.entity_registry = entity_registry
        self._write_lock = threading.Lock()
        self._conn_registry_lock = threading.Lock()
        self._local = threading.local()
        self._read_conns: set[sqlite3.Connection] = set()
        self._closed = False

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")

        self._check_and_init_schema()

    def _get_read_conn(self) -> sqlite3.Connection:
        """Return a thread-local read-only SQLite connection for concurrent WAL reads."""
        if self._closed:
            raise RuntimeError("ParentStore is closed")
        conn: sqlite3.Connection | None = getattr(self._local, "read_conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA query_only=ON;")
        with self._conn_registry_lock:
            if self._closed:
                conn.close()
                raise RuntimeError("ParentStore is closed")
            self._read_conns.add(conn)
        self._local.read_conn = conn
        return conn

    def _close_read_conns(self) -> None:
        """Close all thread-local read connections (used before VACUUM and on close)."""
        with self._conn_registry_lock:
            conns = list(self._read_conns)
            self._read_conns.clear()
        for conn in conns:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
        # Reset current thread's cached reference; other threads' stale refs are replaced below.
        self._local = threading.local()

    def _check_and_init_schema(self) -> None:
        current_version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        existing_tables = {
            row[0]
            for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        if existing_tables & {"parents", "documents"}:
            parent_cols = {
                row[1] for row in self._conn.execute("PRAGMA table_info(parents)").fetchall()
            }
            doc_cols = {
                row[1] for row in self._conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if (
                current_version < _SCHEMA_VERSION
                or "parent_index" not in parent_cols
                or "doc_hash" not in doc_cols
            ):
                self._conn.close()
                raise RuntimeError(
                    f"Legacy ParentStore schema (user_version={current_version}) detected at "
                    f"'{self.db_path}'. Remove the old DB or re-run ingestion with --reset to "
                    f"rebuild using schema v{_SCHEMA_VERSION}."
                )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                file_format TEXT NOT NULL,
                company TEXT,
                doc_type TEXT,
                doc_date TEXT,
                fiscal_period TEXT,
                source_path TEXT NOT NULL,
                has_tables INTEGER NOT NULL,
                has_images INTEGER NOT NULL,
                image_count INTEGER NOT NULL,
                attachment_count INTEGER NOT NULL,
                doc_hash TEXT,
                ingested_at TEXT,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL,
                images_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_docs_format ON documents(file_format COLLATE NOCASE);"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_docs_company ON documents(company COLLATE NOCASE);"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_docs_type ON documents(doc_type COLLATE NOCASE);"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_docs_date ON documents(doc_date COLLATE NOCASE);"
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS parents (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                parent_index INTEGER NOT NULL DEFAULT 0,
                text TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_parents_doc ON parents(doc_id);")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_parents_doc_order ON parents(doc_id, parent_index);"
        )

        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                doc_id UNINDEXED,
                title,
                company,
                doc_type,
                source_path
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS source_files (
                source_path TEXT PRIMARY KEY,
                file_sha256 TEXT NOT NULL,
                pipeline_sig TEXT NOT NULL,
                doc_ids_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS store_metadata (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION};")
        self._conn.commit()

    @contextlib.contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire ``_write_lock`` and run an atomic ``BEGIN IMMEDIATE`` transaction."""
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()

    def clear(self, *, vacuum: bool = False) -> None:
        with self._write_tx() as conn:
            conn.execute("DELETE FROM parents")
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM documents_fts")
            conn.execute("DELETE FROM source_files")
            conn.execute("DELETE FROM store_metadata")
        self.maintenance(vacuum=vacuum)

    def _exec_upsert_documents(
        self,
        docs: list[RawDocument],
        doc_hashes: dict[str, str] | None,
        chunk_counts: dict[str, int] | None,
        now_iso: str,
    ) -> None:
        if not docs:
            return
        deduped_docs = list({d.doc_id: d for d in docs}.values())
        doc_rows = [
            (
                d.doc_id,
                d.metadata.title,
                d.metadata.file_format,
                d.metadata.company,
                d.metadata.doc_type,
                d.metadata.doc_date.isoformat() if d.metadata.doc_date else None,
                d.metadata.fiscal_period,
                d.metadata.source_path,
                int(d.metadata.has_tables),
                int(d.metadata.has_images),
                d.metadata.image_count,
                d.metadata.attachment_count,
                doc_hashes.get(d.doc_id, d.metadata.doc_hash)
                if doc_hashes is not None
                else d.metadata.doc_hash,
                now_iso,
                chunk_counts.get(d.doc_id, 0) if chunk_counts is not None else 0,
                d.metadata.model_dump_json(),
                json.dumps([img.model_dump(mode="json") for img in d.images]),
            )
            for d in deduped_docs
        ]
        fts_rows = [
            (
                d.doc_id,
                d.metadata.title,
                d.metadata.company or "",
                d.metadata.doc_type or "",
                d.metadata.source_path,
            )
            for d in deduped_docs
        ]
        doc_ids = [d.doc_id for d in deduped_docs]
        self._conn.executemany(
            """
            INSERT INTO documents (
                doc_id, title, file_format, company, doc_type, doc_date, fiscal_period,
                source_path, has_tables, has_images, image_count, attachment_count,
                doc_hash, ingested_at, chunk_count, metadata_json, images_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                title = excluded.title,
                file_format = excluded.file_format,
                company = excluded.company,
                doc_type = excluded.doc_type,
                doc_date = excluded.doc_date,
                fiscal_period = excluded.fiscal_period,
                source_path = excluded.source_path,
                has_tables = excluded.has_tables,
                has_images = excluded.has_images,
                image_count = excluded.image_count,
                attachment_count = excluded.attachment_count,
                doc_hash = excluded.doc_hash,
                ingested_at = excluded.ingested_at,
                chunk_count = excluded.chunk_count,
                metadata_json = excluded.metadata_json,
                images_json = excluded.images_json
            """,
            doc_rows,
        )
        for i in range(0, len(doc_ids), 200):
            batch = doc_ids[i : i + 200]
            placeholders = ",".join("?" for _ in batch)
            self._conn.execute(
                f"DELETE FROM documents_fts WHERE doc_id IN ({placeholders})",
                batch,
            )
        self._conn.executemany(
            """
            INSERT INTO documents_fts (doc_id, title, company, doc_type, source_path)
            VALUES (?, ?, ?, ?, ?)
            """,
            fts_rows,
        )

    def _exec_upsert_parents(self, parents: list[ParentChunk]) -> None:
        if not parents:
            return
        doc_ids = sorted({p.doc_id for p in parents})
        rows = [
            (
                p.parent_id,
                p.doc_id,
                p.parent_index,
                p.text,
                p.token_count,
                p.metadata.model_dump_json(),
            )
            for p in parents
        ]
        for i in range(0, len(doc_ids), 200):
            batch = doc_ids[i : i + 200]
            placeholders = ",".join("?" for _ in batch)
            self._conn.execute(
                f"DELETE FROM parents WHERE doc_id IN ({placeholders})",
                batch,
            )
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO parents (
                parent_id, doc_id, parent_index, text, token_count, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    def _exec_upsert_source_records(
        self,
        records: dict[str, tuple[str, str, list[str]]],
        now_iso: str,
    ) -> None:
        if not records:
            return
        rows = [
            (
                src_path,
                file_sha256,
                pipeline_sig,
                json.dumps(list(dict.fromkeys(doc_ids))),
                now_iso,
            )
            for src_path, (file_sha256, pipeline_sig, doc_ids) in records.items()
        ]
        self._conn.executemany(
            """
            INSERT INTO source_files (
                source_path, file_sha256, pipeline_sig, doc_ids_json, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source_path) DO UPDATE SET
                file_sha256 = excluded.file_sha256,
                pipeline_sig = excluded.pipeline_sig,
                doc_ids_json = excluded.doc_ids_json,
                updated_at = excluded.updated_at
            """,
            rows,
        )

    def replace_all(
        self,
        docs: list[RawDocument],
        parents: list[ParentChunk],
        *,
        doc_hashes: dict[str, str] | None = None,
        chunk_counts: dict[str, int] | None = None,
        source_records: dict[str, tuple[str, str, list[str]]] | None = None,
        kv_items: dict[str, dict[str, Any]] | None = None,
        vacuum: bool = False,
    ) -> None:
        """Atomically replace all catalog, parent, FTS, source-file & KV rows in one transaction."""
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            conn.execute("DELETE FROM parents")
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM documents_fts")
            conn.execute("DELETE FROM source_files")
            conn.execute("DELETE FROM store_metadata")
            self._exec_upsert_documents(docs, doc_hashes, chunk_counts, now_iso)
            self._exec_upsert_parents(parents)
            if source_records:
                self._exec_upsert_source_records(source_records, now_iso)
            if kv_items:
                conn.executemany(
                    """
                    INSERT INTO store_metadata (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    [(k, json.dumps(v), now_iso) for k, v in kv_items.items()],
                )
        self.maintenance(vacuum=vacuum)

    def upsert_document_batch(
        self,
        docs: list[RawDocument],
        parents: list[ParentChunk],
        *,
        doc_hashes: dict[str, str] | None = None,
        chunk_counts: dict[str, int] | None = None,
        empty_doc_ids: list[str] | None = None,
        source_records: dict[str, tuple[str, str, list[str]]] | None = None,
    ) -> None:
        """Atomically upsert documents, parents, empty-doc cleanups & source records in one tx."""
        if not docs and not parents and not empty_doc_ids and not source_records:
            return
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            self._exec_upsert_documents(docs, doc_hashes, chunk_counts, now_iso)
            self._exec_upsert_parents(parents)
            if empty_doc_ids:
                unique_empty = list(dict.fromkeys(empty_doc_ids))
                for i in range(0, len(unique_empty), 200):
                    batch = unique_empty[i : i + 200]
                    placeholders = ",".join("?" for _ in batch)
                    conn.execute(
                        f"DELETE FROM parents WHERE doc_id IN ({placeholders})",
                        batch,
                    )
            if source_records:
                self._exec_upsert_source_records(source_records, now_iso)

    def upsert_documents(
        self,
        docs: list[RawDocument],
        doc_hashes: dict[str, str] | None = None,
        chunk_counts: dict[str, int] | None = None,
    ) -> None:
        """Upsert document catalog rows using ON CONFLICT DO UPDATE (never cascades parents)."""
        if not docs:
            return
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx():
            self._exec_upsert_documents(docs, doc_hashes, chunk_counts, now_iso)

    def upsert_parents(self, parents: list[ParentChunk]) -> None:
        if not parents:
            return
        with self._write_tx():
            self._exec_upsert_parents(parents)

    def delete_parents_for_docs(self, doc_ids: list[str]) -> None:
        """Delete parent chunks for specific ``doc_id``s without removing their document row."""
        if not doc_ids:
            return
        unique_ids = list(dict.fromkeys(doc_ids))
        with self._write_tx() as conn:
            for i in range(0, len(unique_ids), 200):
                batch = unique_ids[i : i + 200]
                placeholders = ",".join("?" for _ in batch)
                conn.execute(
                    f"DELETE FROM parents WHERE doc_id IN ({placeholders})",
                    batch,
                )

    def get_doc_hashes(self) -> dict[str, str | None]:
        """Return ``{doc_id: doc_hash}`` for all indexed documents."""
        conn = self._get_read_conn()
        cur = conn.execute("SELECT doc_id, doc_hash FROM documents")
        return {str(doc_id): (str(h) if h is not None else None) for doc_id, h in cur.fetchall()}

    def delete_documents(self, doc_ids: list[str]) -> int:
        """Delete documents by ID (cascades to ``parents`` via FK and removes FTS5 entries)."""
        if not doc_ids:
            return 0
        unique_ids = list(dict.fromkeys(doc_ids))
        deleted = 0
        with self._write_tx() as conn:
            for i in range(0, len(unique_ids), 200):
                batch = unique_ids[i : i + 200]
                placeholders = ",".join("?" for _ in batch)
                conn.execute(
                    f"DELETE FROM documents_fts WHERE doc_id IN ({placeholders})",
                    batch,
                )
                cur = conn.execute(
                    f"DELETE FROM documents WHERE doc_id IN ({placeholders})",
                    batch,
                )
                deleted += cur.rowcount if cur.rowcount > 0 else 0
        if deleted >= _BULK_DELETE_CHECKPOINT_THRESHOLD:
            self.maintenance(vacuum=False)
        return deleted

    def get_parents(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        unique_ids = list(dict.fromkeys(parent_ids))
        results: dict[str, ParentChunk] = {}
        conn = self._get_read_conn()
        for i in range(0, len(unique_ids), 400):
            batch = unique_ids[i : i + 400]
            placeholders = ",".join("?" for _ in batch)
            cur = conn.execute(
                f"SELECT parent_id, doc_id, parent_index, text, token_count, metadata_json "
                f"FROM parents WHERE parent_id IN ({placeholders})",
                batch,
            )
            for pid, doc_id, parent_index, text, tok_count, meta_json in cur.fetchall():
                results[pid] = ParentChunk(
                    parent_id=pid,
                    doc_id=doc_id,
                    parent_index=int(parent_index),
                    text=text,
                    token_count=int(tok_count),
                    metadata=DocumentMetadata.model_validate_json(meta_json),
                )
        return results

    def get_neighbor_parents(
        self,
        doc_id: str,
        parent_index: int,
        window: int = 1,
    ) -> list[ParentChunk]:
        """Return parent chunks in ``[parent_index - window, parent_index + window]`` ordered ASC."""
        w = max(0, window)
        conn = self._get_read_conn()
        cur = conn.execute(
            "SELECT parent_id, doc_id, parent_index, text, token_count, metadata_json "
            "FROM parents "
            "WHERE doc_id = ? AND parent_index BETWEEN ? AND ? "
            "ORDER BY parent_index ASC",
            (doc_id, parent_index - w, parent_index + w),
        )
        rows = cur.fetchall()
        return [
            ParentChunk(
                parent_id=pid,
                doc_id=did,
                parent_index=int(p_idx),
                text=text,
                token_count=int(tok_count),
                metadata=DocumentMetadata.model_validate_json(meta_json),
            )
            for pid, did, p_idx, text, tok_count, meta_json in rows
        ]

    def search_documents_fts(self, query: str, limit: int = 20) -> list[dict[str, object]]:
        """Full-text search over indexed document titles, companies, doc_types & paths via FTS5."""
        terms = _FTS_TOKEN_RE.findall(query)
        if not terms:
            return []
        match_expr = " ".join(f'"{t}"*' for t in terms)
        sql = (
            "SELECT d.doc_id, d.title, d.file_format, d.company, d.doc_type, d.doc_date, "
            "d.fiscal_period, d.source_path, d.has_tables, d.has_images, "
            "d.image_count, d.attachment_count, d.chunk_count, bm25(documents_fts) AS fts_rank "
            "FROM documents_fts "
            "JOIN documents d ON d.doc_id = documents_fts.doc_id "
            "WHERE documents_fts MATCH ? "
            "ORDER BY fts_rank ASC "
            "LIMIT ?"
        )
        conn = self._get_read_conn()
        cur = conn.execute(sql, (match_expr, max(1, limit)))
        cols = [desc[0] for desc in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def list_documents(
        self,
        file_format: str | None = None,
        company: str | None = None,
    ) -> list[dict[str, object]]:
        clauses: list[str] = []
        params: list[object] = []
        if file_format:
            clauses.append("file_format = ? COLLATE NOCASE")
            params.append(file_format)
        if company:
            aliases = company_aliases_for(company, registry=self.entity_registry)
            if aliases:
                placeholders = ",".join("?" for _ in aliases)
                clauses.append(
                    f"(LOWER(COALESCE(company, '')) IN ({placeholders}) "
                    "OR LOWER(COALESCE(company, '')) LIKE LOWER(?))"
                )
                params.extend(aliases)
                params.append(f"%{company}%")
            else:
                clauses.append("LOWER(COALESCE(company, '')) LIKE LOWER(?)")
                params.append(f"%{company}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT doc_id, title, file_format, company, doc_type, doc_date, fiscal_period, "
            "source_path, has_tables, has_images, image_count, attachment_count, chunk_count "
            f"FROM documents {where} ORDER BY file_format, doc_id"
        )
        conn = self._get_read_conn()
        cur = conn.execute(sql, params)
        cols = [desc[0] for desc in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def get_document_images(self, doc_id_or_name: str) -> list[ImageAsset]:
        needle = f"%{doc_id_or_name}%"
        conn = self._get_read_conn()
        cur = conn.execute(
            "SELECT images_json FROM documents "
            "WHERE doc_id = ? OR LOWER(title) LIKE LOWER(?) OR LOWER(source_path) LIKE LOWER(?)",
            (doc_id_or_name, needle, needle),
        )
        rows = cur.fetchall()
        assets: list[ImageAsset] = []
        for (images_json,) in rows:
            for item in json.loads(images_json):
                assets.append(ImageAsset.model_validate(item))
        return assets

    def get_document_metadata(
        self,
        doc_ids: list[str] | None = None,
    ) -> dict[str, DocumentMetadata]:
        """Return ``{doc_id: DocumentMetadata}`` for all or selected indexed documents."""
        conn = self._get_read_conn()
        results: dict[str, DocumentMetadata] = {}
        if doc_ids is None:
            cur = conn.execute("SELECT doc_id, metadata_json FROM documents")
            for did, meta_json in cur.fetchall():
                results[str(did)] = DocumentMetadata.model_validate_json(str(meta_json))
            return results

        unique_ids = list(dict.fromkeys(doc_ids))
        for i in range(0, len(unique_ids), 200):
            batch = unique_ids[i : i + 200]
            placeholders = ",".join("?" for _ in batch)
            cur = conn.execute(
                f"SELECT doc_id, metadata_json FROM documents WHERE doc_id IN ({placeholders})",
                batch,
            )
            for did, meta_json in cur.fetchall():
                results[str(did)] = DocumentMetadata.model_validate_json(str(meta_json))
        return results

    def get_image_by_id(self, image_id: str) -> ImageAsset | None:
        """Look up a single extracted ``ImageAsset`` by exact ``image_id``."""
        conn = self._get_read_conn()
        cur = conn.execute(
            "SELECT images_json FROM documents WHERE image_count > 0 AND images_json LIKE ?",
            (f"%{image_id}%",),
        )
        for (images_json,) in cur.fetchall():
            for item in json.loads(images_json):
                asset = ImageAsset.model_validate(item)
                if asset.image_id == image_id:
                    return asset
        return None

    # ------------------------------------------------------------------ pre-parse delta state
    def get_source_file_records(self) -> dict[str, tuple[str, str, list[str]]]:
        """Return ``{source_path: (file_sha256, pipeline_sig, produced_doc_ids)}``."""
        conn = self._get_read_conn()
        cur = conn.execute(
            "SELECT source_path, file_sha256, pipeline_sig, doc_ids_json FROM source_files"
        )
        records: dict[str, tuple[str, str, list[str]]] = {}
        for source_path, file_sha256, pipeline_sig, doc_ids_json in cur.fetchall():
            doc_ids = [str(x) for x in json.loads(doc_ids_json)]
            records[str(source_path)] = (str(file_sha256), str(pipeline_sig), doc_ids)
        return records

    def upsert_source_file_records(
        self,
        records: dict[str, tuple[str, str, list[str]]],
    ) -> None:
        """Persist source-file hashes & produced ``doc_id``s for pre-parse delta skipping."""
        if not records:
            return
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx():
            self._exec_upsert_source_records(records, now_iso)

    def delete_source_file_records(self, source_paths: list[str]) -> int:
        """Delete removed source-file tracking records."""
        if not source_paths:
            return 0
        unique_paths = list(dict.fromkeys(source_paths))
        deleted = 0
        with self._write_tx() as conn:
            for i in range(0, len(unique_paths), 200):
                batch = unique_paths[i : i + 200]
                placeholders = ",".join("?" for _ in batch)
                cur = conn.execute(
                    f"DELETE FROM source_files WHERE source_path IN ({placeholders})",
                    batch,
                )
                deleted += cur.rowcount if cur.rowcount > 0 else 0
        return deleted

    # ------------------------------------------------------------------ shared KV metadata
    def get_kv(self, key: str) -> dict[str, Any] | None:
        """Read a JSON dict from ``store_metadata`` (e.g. shared ``bm25_stats``)."""
        conn = self._get_read_conn()
        row = conn.execute(
            "SELECT value_json FROM store_metadata WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        parsed = json.loads(str(row[0]))
        return parsed if isinstance(parsed, dict) else None

    def set_kv(self, key: str, value: dict[str, Any]) -> None:
        """Persist a JSON dict in ``store_metadata``."""
        now_iso = datetime.now(UTC).isoformat()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO store_metadata (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), now_iso),
            )

    # ------------------------------------------------------------------ stats & maintenance
    def get_stats(self) -> dict[str, int]:
        """Return aggregate row counts for post-ingest reconciliation & health telemetry."""
        conn = self._get_read_conn()
        doc_count, expected_chunks = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0) FROM documents"
        ).fetchone()
        (parent_count,) = conn.execute("SELECT COUNT(*) FROM parents").fetchone()
        (source_count,) = conn.execute("SELECT COUNT(*) FROM source_files").fetchone()
        return {
            "documents": int(doc_count),
            "parents": int(parent_count),
            "expected_chunks": int(expected_chunks),
            "source_files": int(source_count),
        }

    def maintenance(self, *, vacuum: bool = False) -> None:
        """Checkpoint WAL (TRUNCATE) and optionally VACUUM to reclaim disk space."""
        with self._write_lock:
            if vacuum:
                self._close_read_conns()
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            if vacuum:
                self._conn.execute("VACUUM;")
            self._conn.commit()

    def close(self) -> None:
        self._closed = True
        self._close_read_conns()
        with self._write_lock:
            self._conn.close()
