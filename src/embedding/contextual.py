"""Optional async contextual chunk enrichment (Anthropic-style situating headers)."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sqlite3
import threading
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from src.config import AppConfig
from src.schemas import ChildChunk, ParentChunk

logger = logging.getLogger(__name__)


class ContextualEnricher:
    """Optionally prepend a 1–2 sentence LLM situating header to each child chunk before embedding.

    Strictly a zero-cost no-op when ``embedding.enable_contextual_enrichment`` is ``False``,
    when ``llm`` is ``None``, or when ``is_mock`` is ``True``.
    """

    def __init__(
        self,
        config: AppConfig,
        llm: BaseChatModel | None = None,
        is_mock: bool = False,
        cache_path: Path | None = None,
    ) -> None:
        self.enabled = (
            bool(config.embedding.enable_contextual_enrichment) and llm is not None and not is_mock
        )
        self.llm = llm
        self.max_concurrency = max(1, config.embedding.max_concurrency)
        self.model_version = config.llm.fast_model_name
        self._mem_cache: dict[str, str] = {}
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

        if self.enabled:
            db_path = cache_path or (
                config.resolve_path(config.project.processed_dir) / "contextual_cache.db"
            )
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contextual_headers (
                    cache_key TEXT PRIMARY KEY,
                    model_version TEXT NOT NULL,
                    header TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._conn.commit()

    def _make_key(self, doc_title: str, parent_excerpt: str, child_text: str) -> str:
        payload = f"{doc_title}\n---\n{parent_excerpt}\n---\n{child_text}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"ctx:{digest}:{self.model_version}"

    def _cache_get(self, key: str) -> str | None:
        with self._lock:
            if key in self._mem_cache:
                return self._mem_cache[key]
            if self._conn is None:
                return None
            row = self._conn.execute(
                "SELECT header FROM contextual_headers WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is not None:
                header = str(row[0])
                self._mem_cache[key] = header
                return header
            return None

    def _cache_set(self, key: str, header: str) -> None:
        with self._lock:
            self._mem_cache[key] = header
            if self._conn is None:
                return
            self._conn.execute(
                """
                INSERT OR REPLACE INTO contextual_headers (cache_key, model_version, header)
                VALUES (?, ?, ?)
                """,
                (key, self.model_version, header),
            )
            self._conn.commit()

    async def aenrich_chunks(
        self,
        children: list[ChildChunk],
        parents: list[ParentChunk],
    ) -> list[ChildChunk]:
        """Asynchronously enrich child chunks with cached 1–2 sentence contextual headers."""
        if not self.enabled or not children or self.llm is None:
            return children

        parent_by_id = {p.parent_id: p for p in parents}
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Write 1 to 2 concise sentences situating the chunk within its parent "
                    "financial document (company, fiscal period, section/table context) to "
                    "improve retrieval. Return ONLY the context sentences with no preamble.",
                ),
                (
                    "human",
                    "Document title: {title}\nParent excerpt:\n{parent}\n\nChunk:\n{chunk}",
                ),
            ]
        )
        chain = prompt | self.llm
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _enrich_one(chunk: ChildChunk) -> ChildChunk:
            parent = parent_by_id.get(chunk.parent_id)
            parent_excerpt = (
                parent.text[:1500] if parent is not None else chunk.text[:600]
            ).strip()
            title = chunk.metadata.title
            key = self._make_key(title, parent_excerpt, chunk.text)

            cached_header = await asyncio.to_thread(self._cache_get, key)
            if cached_header is not None:
                return chunk.model_copy(update={"text": f"{cached_header}\n\n{chunk.text}"})

            async with semaphore:
                try:
                    resp = await chain.ainvoke(
                        {
                            "title": title,
                            "parent": parent_excerpt,
                            "chunk": chunk.text[:1200],
                        }
                    )
                    raw = resp.content if isinstance(resp.content, str) else str(resp.content)
                    header = " ".join(raw.strip().split())
                    if header:
                        await asyncio.to_thread(self._cache_set, key, header)
                        return chunk.model_copy(update={"text": f"{header}\n\n{chunk.text}"})
                except Exception as exc:
                    logger.warning(
                        "Contextual enrichment failed for child_id='%s'; keeping original text: %s",
                        chunk.child_id,
                        exc,
                    )
            return chunk

        return list(await asyncio.gather(*(_enrich_one(ch) for ch in children)))

    def enrich_chunks(
        self,
        children: list[ChildChunk],
        parents: list[ParentChunk],
    ) -> list[ChildChunk]:
        """Synchronously enrich child chunks (no-op when disabled)."""
        if not self.enabled or not children:
            return children
        return asyncio.run(self.aenrich_chunks(children, parents))

    def close(self) -> None:
        if self._conn is not None:
            with self._lock:
                self._conn.close()
                self._conn = None
