"""Persistent SQLite caches for embeddings and image vision descriptions."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path


def normalize_text_for_cache(text: str) -> str:
    """Normalize whitespace so cosmetically identical chunks hit cache."""
    return " ".join(text.split())


def make_text_cache_key(text: str, model_version: str) -> str:
    """Spec-mandated key format: sha256(normalized_text):model_version."""
    digest = hashlib.sha256(normalize_text_for_cache(text).encode("utf-8")).hexdigest()
    return f"{digest}:{model_version}"


def make_image_cache_key(image_bytes: bytes, model_version: str) -> str:
    """Content-addressed cache key for Vision LLM image descriptions."""
    digest = hashlib.sha256(image_bytes).hexdigest()
    return f"{digest}:{model_version}"


class EmbeddingCache:
    """Thread-safe SQLite key-value cache storing dense embedding vectors."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_key TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.commit()

    def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        results: dict[str, list[float]] = {}
        chunk_size = 500
        with self._lock:
            for i in range(0, len(keys), chunk_size):
                batch = keys[i : i + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                cur = self._conn.execute(
                    f"SELECT cache_key, vector_json FROM embeddings WHERE cache_key IN ({placeholders})",
                    batch,
                )
                for key, vec_json in cur.fetchall():
                    results[key] = json.loads(vec_json)
        return results

    def set_many(self, items: dict[str, list[float]], model_version: str) -> None:
        if not items:
            return
        rows = [(key, model_version, len(vec), json.dumps(vec)) for key, vec in items.items()]
        with self._lock:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings (cache_key, model_version, dims, vector_json)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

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
