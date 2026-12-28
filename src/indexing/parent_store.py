"""SQLite KV store for ParentChunk hydration and document/image catalog lookup."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from src.schemas import ImageAsset, ParentChunk, RawDocument


class ParentStore:
    """Thread-safe local KV store indexed by ``parent_id`` and ``doc_id``."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS parents (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                text TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_parents_doc ON parents(doc_id);")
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
                metadata_json TEXT NOT NULL,
                images_json TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM parents")
            self._conn.execute("DELETE FROM documents")
            self._conn.commit()

    def upsert_documents(self, docs: list[RawDocument]) -> None:
        if not docs:
            return
        rows = [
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
                d.metadata.model_dump_json(),
                json.dumps([img.model_dump(mode="json") for img in d.images]),
            )
            for d in docs
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO documents (
                    doc_id, title, file_format, company, doc_type, doc_date, fiscal_period,
                    source_path, has_tables, has_images, image_count, attachment_count,
                    metadata_json, images_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def upsert_parents(self, parents: list[ParentChunk]) -> None:
        if not parents:
            return
        # Delete stale parents per re-ingested doc_id for idempotent updates
        doc_ids = sorted({p.doc_id for p in parents})
        rows = [
            (
                p.parent_id,
                p.doc_id,
                p.text,
                p.token_count,
                p.metadata.model_dump_json(),
            )
            for p in parents
        ]
        with self._lock:
            for i in range(0, len(doc_ids), 200):
                batch = doc_ids[i : i + 200]
                placeholders = ",".join("?" for _ in batch)
                self._conn.execute(
                    f"DELETE FROM parents WHERE doc_id IN ({placeholders})",
                    batch,
                )
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO parents (parent_id, doc_id, text, token_count, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def get_parents(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        unique_ids = list(dict.fromkeys(parent_ids))
        results: dict[str, ParentChunk] = {}
        with self._lock:
            for i in range(0, len(unique_ids), 400):
                batch = unique_ids[i : i + 400]
                placeholders = ",".join("?" for _ in batch)
                cur = self._conn.execute(
                    f"SELECT parent_id, doc_id, text, token_count, metadata_json FROM parents "
                    f"WHERE parent_id IN ({placeholders})",
                    batch,
                )
                for pid, doc_id, text, tok_count, meta_json in cur.fetchall():
                    results[pid] = ParentChunk(
                        parent_id=pid,
                        doc_id=doc_id,
                        text=text,
                        token_count=tok_count,
                        metadata=json.loads(meta_json),
                    )
        return results

    def list_documents(
        self,
        file_format: str | None = None,
        company: str | None = None,
    ) -> list[dict[str, object]]:
        clauses: list[str] = []
        params: list[object] = []
        if file_format:
            clauses.append("LOWER(file_format) = LOWER(?)")
            params.append(file_format)
        if company:
            clauses.append("LOWER(COALESCE(company, '')) LIKE LOWER(?)")
            params.append(f"%{company}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT doc_id, title, file_format, company, doc_type, doc_date, fiscal_period, "
            "source_path, has_tables, has_images, image_count, attachment_count "
            f"FROM documents {where} ORDER BY file_format, doc_id"
        )
        with self._lock:
            cur = self._conn.execute(sql, params)
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def get_document_images(self, doc_id_or_name: str) -> list[ImageAsset]:
        needle = f"%{doc_id_or_name}%"
        with self._lock:
            cur = self._conn.execute(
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

    def close(self) -> None:
        with self._lock:
            self._conn.close()
