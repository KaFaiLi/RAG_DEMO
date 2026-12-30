"""Optional async contextual chunk enrichment (document-skeleton + prompt-cache friendly)."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import sqlite3
import threading
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from src.config import AppConfig
from src.numeric import detect_table_unit_scales
from src.schemas import ChildChunk, ParentChunk, RawDocument

logger = logging.getLogger(__name__)

_OUTLINE_HEADING_RE = re.compile(r"^#{1,2}\s+(.+)$", re.MULTILINE)


def build_document_skeleton(doc: RawDocument) -> str:
    """Build a compact, static document overview prefix suitable for Azure prompt caching."""
    meta = doc.metadata
    header_parts = [f"Title: {meta.title}"]
    if meta.company:
        header_parts.append(f"Company/Entity: {meta.company}")
    if meta.doc_type:
        header_parts.append(f"Document Type: {meta.doc_type}")
    if meta.fiscal_period:
        header_parts.append(f"Primary Period: {meta.fiscal_period}")
    if meta.fiscal_periods:
        header_parts.append(f"Periods: {', '.join(meta.fiscal_periods[:8])}")
    if meta.doc_date:
        header_parts.append(f"Date: {meta.doc_date.isoformat()}")

    headings = [h.strip()[:90] for h in _OUTLINE_HEADING_RE.findall(doc.content)][:16]
    scales = detect_table_unit_scales(doc.content[:4000])
    scale_str = ", ".join(s for s, _ in scales) if scales else ""
    opening = " ".join(doc.content[:600].split())

    lines = [" | ".join(header_parts)]
    if scale_str:
        lines.append(f"Declared Table Scales: {scale_str}")
    if headings:
        lines.append("Outline: " + " > ".join(headings))
    if opening:
        lines.append(f"Opening Excerpt: {opening}")
    return "\n".join(lines)


class ContextualEnricher:
    """Optionally attach a 1-2 sentence LLM situating header onto ``ChildChunk.contextual_header``.

    Never mutates ``ChildChunk.text`` so ``[Title | ...]`` citation prefixes stay intact for
    BM25F field separation. Strictly a zero-cost no-op when disabled or under mock LLM.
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

    def _make_key(
        self,
        doc_skeleton: str,
        parent_excerpt: str,
        child_text: str,
    ) -> str:
        payload = f"v2\n{doc_skeleton}\n---\n{parent_excerpt}\n---\n{child_text}"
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

    @staticmethod
    def _merge_header(existing: str | None, llm_header: str) -> str:
        if existing and existing.strip():
            return f"{existing.strip()} | {llm_header.strip()}"
        return llm_header.strip()

    async def aenrich_chunks(
        self,
        children: list[ChildChunk],
        parents: list[ParentChunk],
        docs: list[RawDocument] | None = None,
    ) -> list[ChildChunk]:
        """Asynchronously populate ``ChildChunk.contextual_header`` using document skeletons."""
        if not self.enabled or not children or self.llm is None:
            return children

        parent_by_id = {p.parent_id: p for p in parents}
        skeleton_by_doc: dict[str, str] = (
            {d.doc_id: build_document_skeleton(d) for d in docs} if docs else {}
        )
        # Static system message + per-document skeleton prefix maximizes Azure OpenAI prompt cache hits.
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You generate 1 to 2 concise situating sentences for a financial document chunk "
                    "to improve retrieval precision. Specify the company/regulator, fiscal period, "
                    "section/table scope, and unit scale if relevant. Return ONLY the context "
                    "sentences with no preamble.\n\n"
                    "Document Overview:\n{doc_skeleton}",
                ),
                (
                    "human",
                    "Parent excerpt:\n{parent}\n\nTarget chunk:\n{chunk}",
                ),
            ]
        )
        chain = prompt | self.llm
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _enrich_one(chunk: ChildChunk) -> ChildChunk:
            if chunk.is_synopsis:
                return chunk
            parent = parent_by_id.get(chunk.parent_id)
            parent_excerpt = (
                parent.text[:1500] if parent is not None else chunk.text[:600]
            ).strip()
            doc_skeleton = skeleton_by_doc.get(chunk.doc_id) or f"Title: {chunk.metadata.title}"
            key = self._make_key(doc_skeleton, parent_excerpt, chunk.text)

            cached_header = await asyncio.to_thread(self._cache_get, key)
            if cached_header is not None:
                return chunk.model_copy(
                    update={
                        "contextual_header": self._merge_header(
                            chunk.contextual_header, cached_header
                        )
                    }
                )

            async with semaphore:
                try:
                    resp = await chain.ainvoke(
                        {
                            "doc_skeleton": doc_skeleton,
                            "parent": parent_excerpt,
                            "chunk": chunk.text[:1200],
                        }
                    )
                    raw = resp.content if isinstance(resp.content, str) else str(resp.content)
                    header = " ".join(raw.strip().split())
                    if header:
                        await asyncio.to_thread(self._cache_set, key, header)
                        return chunk.model_copy(
                            update={
                                "contextual_header": self._merge_header(
                                    chunk.contextual_header, header
                                )
                            }
                        )
                except Exception as exc:
                    logger.warning(
                        "Contextual enrichment failed for child_id='%s'; keeping original header: %s",
                        chunk.child_id,
                        exc,
                    )
            return chunk

        return list(await asyncio.gather(*(_enrich_one(ch) for ch in children)))

    def enrich_chunks(
        self,
        children: list[ChildChunk],
        parents: list[ParentChunk],
        docs: list[RawDocument] | None = None,
    ) -> list[ChildChunk]:
        """Synchronously enrich child chunks (no-op when disabled)."""
        if not self.enabled or not children:
            return children
        return asyncio.run(self.aenrich_chunks(children, parents, docs=docs))

    def close(self) -> None:
        if self._conn is not None:
            with self._lock:
                self._conn.close()
                self._conn = None
