"""Persistent SQLite caches for embeddings (v2 float32 BLOB) and image vision descriptions."""

from __future__ import annotations

import hashlib
import logging
import math
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

EMBEDDING_CACHE_SCHEMA_VERSION = 2


def normalize_text_for_cache(text: str) -> str:
    """Normalize whitespace so cosmetically identical chunks hit cache."""
    return " ".join(text.split())


def make_text_cache_key(
    text: str,
    model_version: str,
    role: Literal["doc", "query"] = "doc",
) -> str:
    """Role-namespaced key format: ``{role}:{sha256(normalized_text)}:{model_version}``."""
    digest = hashlib.sha256(normalize_text_for_cache(text).encode("utf-8")).hexdigest()
    return f"{role}:{digest}:{model_version}"


def make_image_cache_key(image_bytes: bytes, model_version: str) -> str:
    """Content-addressed cache key for Vision LLM image descriptions."""
    digest = hashlib.sha256(image_bytes).hexdigest()
    return f"{digest}:{model_version}"


class EmbeddingCache:
    """Thread-safe SQLite v2 key-value cache storing dense float32 BLOB embedding vectors."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_ts: datetime | None = None
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")

        # Reject legacy v1 schema (vector_json without vector_blob) cleanly.
        table_exists = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='embeddings'"
        ).fetchone()
        if table_exists is not None:
            cols = {
                str(row[1])
                for row in self._conn.execute("PRAGMA table_info(embeddings)").fetchall()
            }
            if "vector_blob" not in cols:
                self._conn.close()
                raise RuntimeError(
                    f"Legacy v1 EmbeddingCache schema detected at '{self.db_path}' "
                    "(missing 'vector_blob' column). Remove this SQLite file "
                    f"(and any '{self.db_path.name}-wal'/'{self.db_path.name}-shm' sidecar files) "
                    "and re-run ingestion to rebuild the v2 float32 BLOB cache."
                )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_key TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector_blob BLOB NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                last_accessed_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model_version)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_embeddings_accessed ON embeddings(last_accessed_at)"
        )
        self._conn.execute(f"PRAGMA user_version = {EMBEDDING_CACHE_SCHEMA_VERSION};")
        self._conn.commit()

    def _next_timestamp(self) -> str:
        """Monotonically increasing microsecond UTC timestamp for deterministic LRU ordering."""
        now = datetime.now(UTC)
        if self._last_ts is not None and now <= self._last_ts:
            now = self._last_ts + timedelta(microseconds=1)
        self._last_ts = now
        return now.strftime("%Y-%m-%d %H:%M:%S.%f")

    def get_many(
        self,
        keys: list[str],
        expected_dims: int | None = None,
    ) -> dict[str, list[float]]:
        if not keys:
            return {}
        unique_keys = list(dict.fromkeys(keys))
        results: dict[str, list[float]] = {}
        hit_keys: list[str] = []
        chunk_size = 500
        with self._lock:
            for i in range(0, len(unique_keys), chunk_size):
                batch = unique_keys[i : i + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                cur = self._conn.execute(
                    f"SELECT cache_key, dims, vector_blob FROM embeddings "
                    f"WHERE cache_key IN ({placeholders})",
                    batch,
                )
                for key, dims, blob in cur.fetchall():
                    key_str = str(key)
                    stored_dims = int(dims)
                    if expected_dims is not None and stored_dims != expected_dims:
                        logger.warning(
                            "Skipping cached vector '%s': stored dims=%d != expected_dims=%d",
                            key_str,
                            stored_dims,
                            expected_dims,
                        )
                        continue
                    arr = np.frombuffer(blob, dtype=np.float32)
                    if arr.size == 0 or arr.size != stored_dims:
                        logger.warning(
                            "Skipping corrupted cached vector '%s': blob elements=%d, dims=%d",
                            key_str,
                            arr.size,
                            stored_dims,
                        )
                        continue
                    if not bool(np.all(np.isfinite(arr))):
                        logger.warning(
                            "Skipping non-finite cached vector '%s'",
                            key_str,
                        )
                        continue
                    results[key_str] = arr.tolist()
                    hit_keys.append(key_str)

            if hit_keys:
                accessed_at = self._next_timestamp()
                for i in range(0, len(hit_keys), chunk_size):
                    batch = hit_keys[i : i + chunk_size]
                    placeholders = ",".join("?" for _ in batch)
                    self._conn.execute(
                        f"UPDATE embeddings SET last_accessed_at = ? "
                        f"WHERE cache_key IN ({placeholders})",
                        [accessed_at, *batch],
                    )
                self._conn.commit()
        return results

    def set_many(self, items: dict[str, list[float]], model_version: str) -> None:
        if not items:
            return
        validated: list[tuple[str, str, int, bytes]] = []
        for key, vec in items.items():
            if not vec:
                raise ValueError(f"Cannot cache empty embedding vector for key '{key}'")
            for v in vec:
                if not math.isfinite(float(v)):
                    raise ValueError(
                        f"Cannot cache non-finite embedding value ({v!r}) for key '{key}'"
                    )
            arr = np.asarray(vec, dtype=np.float32)
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(f"Embedding vector for key '{key}' must be non-empty 1-D")
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(
                    f"Embedding vector for key '{key}' contains non-finite float32 values"
                )
            validated.append((key, model_version, int(arr.size), arr.tobytes()))

        with self._lock:
            rows = [
                (key, mv, dims, blob, ts, ts)
                for key, mv, dims, blob in validated
                for ts in (self._next_timestamp(),)
            ]
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings
                    (cache_key, model_version, dims, vector_blob, created_at, last_accessed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def prune_model(self, model_version: str) -> int:
        """Delete all cached vectors for a specific ``model_version``; return deleted row count."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM embeddings WHERE model_version = ?",
                (model_version,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def evict_lru(self, max_entries: int) -> int:
        """Evict least-recently-accessed entries until at most ``max_entries`` remain."""
        if max_entries < 0:
            raise ValueError(f"max_entries must be >= 0, got {max_entries}")
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()
            total = int(row[0]) if row else 0
            to_delete = total - max_entries
            if to_delete <= 0:
                return 0
            cur = self._conn.execute(
                """
                DELETE FROM embeddings
                WHERE cache_key IN (
                    SELECT cache_key FROM embeddings
                    ORDER BY last_accessed_at ASC, cache_key ASC
                    LIMIT ?
                )
                """,
                (to_delete,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def stats(self) -> dict[str, Any]:
        """Return cache cardinality, per-model breakdown, storage footprint, and schema version."""
        with self._lock:
            total_row = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(vector_blob)), 0) FROM embeddings"
            ).fetchone()
            total_entries = int(total_row[0]) if total_row else 0
            total_blob_bytes = int(total_row[1]) if total_row else 0

            model_rows = self._conn.execute(
                "SELECT model_version, COUNT(*) FROM embeddings GROUP BY model_version"
            ).fetchall()
            by_model_version = {str(mv): int(cnt) for mv, cnt in model_rows}

            ver_row = self._conn.execute("PRAGMA user_version").fetchone()
            schema_version = int(ver_row[0]) if ver_row else 0

        db_size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "total_entries": total_entries,
            "by_model_version": by_model_version,
            "total_blob_bytes": total_blob_bytes,
            "db_size_bytes": db_size_bytes,
            "schema_version": schema_version,
        }

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM embeddings")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class VisionDescriptionCache:
    """Thread-safe SQLite cache for Vision LLM image/chart descriptions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vision_cache (
                cache_key TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                description TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.commit()

    def get(self, key: str) -> str | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT description FROM vision_cache WHERE cache_key = ?",
                (key,),
            )
            row = cur.fetchone()
            return str(row[0]) if row else None

    def set(self, key: str, description: str, model_version: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO vision_cache (cache_key, model_version, description)
                VALUES (?, ?, ?)
                """,
                (key, model_version, description),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
