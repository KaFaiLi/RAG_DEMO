"""Fast Cited RAG and Global Louvain Map-Reduce synthesizers backed by EvidenceLedger."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from langchain_core.prompts import ChatPromptTemplate

from src.agent.evidence import EvidenceLedger, format_citation
from src.schemas import EvidenceItem, RetrievalFilter, RetrievalResult

if TYPE_CHECKING:
    from src.pipeline import EnterpriseRAGPipeline

logger = logging.getLogger(__name__)

_FAST_SYNTHESIS_SYSTEM = (
    "You are an enterprise financial analyst. Answer the user's question concisely and accurately "
    "using ONLY the numbered evidence excerpts below.\n"
    "Rules:\n"
    "1. Cite every factual or numeric claim inline with its exact evidence ID, e.g. [E1] or [E2].\n"
    "2. Never invent numbers, dates, or facts not present in the evidence.\n"
    "3. If the evidence does not answer the question, explicitly state that there is insufficient "
    "evidence in the retrieved documents and specify what is missing.\n"
    "4. If two sources conflict (e.g., GAAP vs Non-GAAP or different fiscal periods), reconcile "
    "both explicitly with citations."
)

_MAP_SYSTEM = (
    "You are a financial research analyst performing the MAP step of a corpus-wide synthesis. "
    "Extract only key thematic points relevant to the user's question from the provided community "
    "summary and source excerpt. Preserve exact [E#] evidence IDs on every bullet. Be concise."
)

_REDUCE_SYSTEM = (
    "You are a senior financial analyst performing the REDUCE step of a corpus-wide synthesis. "
    "Combine the thematic notes below into a structured executive synthesis answering the user's "
    "question. Cite exact [E#] evidence IDs on every claim and highlight cross-document patterns, "
    "divergences, or gaps."
)


def _deterministic_evidence_summary(query: str, items: list[EvidenceItem]) -> str:
    """Offline mock-safe grounded summary citing registered ``[E#]`` evidence items."""
    if not items:
        return (
            f"Insufficient evidence: no matching passages were retrieved for '{query}' "
            "within the active access scope."
        )
    lines = [f"Grounded findings for '{query}':"]
    for item in items[:5]:
        snippet = " ".join(item.excerpt.split())[:260]
        lines.append(f"- {snippet} [{item.eid}] {item.citation}")
    return "\n".join(lines)


def _iter_text_chunks(text: str, chunk_size: int = 80) -> Iterator[str]:
    for idx in range(0, len(text), chunk_size):
        yield text[idx : idx + chunk_size]


def _extract_stream_chunk_text(chunk: object) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content) if content else ""


class FastCitedSynthesizer:
    """Single-pass hybrid(+graph) retrieval followed by grounded cited generation."""

    def __init__(self, pipeline: EnterpriseRAGPipeline) -> None:
        self.pipeline = pipeline

    def _register_hits(
        self, hits: list[RetrievalResult], ledger: EvidenceLedger
    ) -> list[EvidenceItem]:
        parent_ids = [h.parent_id for h in hits if h.parent_id]
        parent_map = self.pipeline.parent_store.get_parents(parent_ids) if parent_ids else {}
        items: list[EvidenceItem] = []
        for h in hits:
            pchunk = parent_map.get(h.parent_id) if h.parent_id else None
            p_idx = pchunk.parent_index if pchunk is not None else None
            item, _dup = ledger.register_retrieval_hit(
                h,
                source_tool="fast_cited_rag",
                parent_index=p_idx,
            )
            items.append(item)
        return items

    def _generate_from_items(self, query: str, items: list[EvidenceItem]) -> str:
        if not items:
            return (
                f"Insufficient evidence: no matching passages were found for '{query}' "
                "within the active scope."
            )
        if self.pipeline.chat_llm is None or self.pipeline.config.llm.provider == "mock":
            return _deterministic_evidence_summary(query, items)

        evidence_block = "\n\n---\n\n".join(
            f"[{it.eid}] {it.citation}\n{it.excerpt[:2400]}" for it in items
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _FAST_SYNTHESIS_SYSTEM),
                ("human", "Question: {query}\n\nEvidence:\n{evidence}"),
            ]
        )
        resp = (prompt | self.pipeline.chat_llm).invoke(
            {"query": query, "evidence": evidence_block}
        )
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return text.strip() or _deterministic_evidence_summary(query, items)

    async def _agenerate_from_items(self, query: str, items: list[EvidenceItem]) -> str:
        if not items:
            return (
                f"Insufficient evidence: no matching passages were found for '{query}' "
                "within the active scope."
            )
        if self.pipeline.chat_llm is None or self.pipeline.config.llm.provider == "mock":
            return _deterministic_evidence_summary(query, items)

        evidence_block = "\n\n---\n\n".join(
            f"[{it.eid}] {it.citation}\n{it.excerpt[:2400]}" for it in items
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _FAST_SYNTHESIS_SYSTEM),
                ("human", "Question: {query}\n\nEvidence:\n{evidence}"),
            ]
        )
        resp = await (prompt | self.pipeline.chat_llm).ainvoke(
            {"query": query, "evidence": evidence_block}
        )
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return text.strip() or _deterministic_evidence_summary(query, items)

    def run(
        self,
        query: str,
        *,
        ledger: EvidenceLedger,
        security_filter: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> str:
        mode = "hybrid_graph_rerank" if self.pipeline.config.graph.enabled else "hybrid_rerank"
        hits, _trace = self.pipeline.retrieve(
            query=query,
            filters=security_filter,
            mode=mode,
            top_k=top_k or self.pipeline.config.agent.default_top_k,
        )
        items = self._register_hits(hits, ledger)
        return self._generate_from_items(query, items)

    def stream(
        self,
        query: str,
        *,
        ledger: EvidenceLedger,
        security_filter: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> Iterator[str]:
        """Retrieve evidence and stream cited synthesis tokens incrementally."""
        mode = "hybrid_graph_rerank" if self.pipeline.config.graph.enabled else "hybrid_rerank"
        hits, _trace = self.pipeline.retrieve(
            query=query,
            filters=security_filter,
            mode=mode,
            top_k=top_k or self.pipeline.config.agent.default_top_k,
        )
        items = self._register_hits(hits, ledger)
        if not items:
            yield (
                f"Insufficient evidence: no matching passages were found for '{query}' "
                "within the active scope."
            )
            return
        if self.pipeline.chat_llm is None or self.pipeline.config.llm.provider == "mock":
            yield from _iter_text_chunks(_deterministic_evidence_summary(query, items))
            return

        evidence_block = "\n\n---\n\n".join(
            f"[{it.eid}] {it.citation}\n{it.excerpt[:2400]}" for it in items
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _FAST_SYNTHESIS_SYSTEM),
                ("human", "Question: {query}\n\nEvidence:\n{evidence}"),
            ]
        )
        emitted = False
        for chunk in (prompt | self.pipeline.chat_llm).stream(
            {"query": query, "evidence": evidence_block}
        ):
            delta = _extract_stream_chunk_text(chunk)
            if delta:
                emitted = True
                yield delta
        if not emitted:
            yield _deterministic_evidence_summary(query, items)

    async def arun(
        self,
        query: str,
        *,
        ledger: EvidenceLedger,
        security_filter: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> str:
        mode = "hybrid_graph_rerank" if self.pipeline.config.graph.enabled else "hybrid_rerank"
        hits, _trace = await self.pipeline.aretrieve(
            query=query,
            filters=security_filter,
            mode=mode,
            top_k=top_k or self.pipeline.config.agent.default_top_k,
        )
        items = self._register_hits(hits, ledger)
        return await self._agenerate_from_items(query, items)


class GlobalMapReduceSynthesizer:
    """Corpus-wide thematic synthesis mapping over Louvain communities and provenance chunks."""

    def __init__(
        self,
        pipeline: EnterpriseRAGPipeline,
        fallback_synthesizer: FastCitedSynthesizer | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.fallback = fallback_synthesizer or FastCitedSynthesizer(pipeline)

    def _register_candidates(
        self,
        candidates: list[dict[str, object]],
        ledger: EvidenceLedger,
    ) -> list[EvidenceItem]:
        items: list[EvidenceItem] = []
        for cand in candidates:
            doc_id = str(cand.get("doc_id", ""))
            parent_id = str(cand.get("parent_id", ""))
            meta = cand.get("metadata")
            citation = (
                format_citation(meta)  # type: ignore[arg-type]
                if hasattr(meta, "source_path")
                else f"[{doc_id}]"
            )
            text = str(cand.get("child_text", ""))
            score_val = cand.get("score")
            score = float(score_val) if isinstance(score_val, (int, float)) else None
            item, _dup = ledger.register_custom(
                doc_id=doc_id,
                citation=citation,
                excerpt=text,
                source_tool="global_map_reduce",
                parent_id=parent_id,
                score=score,
                dedup_key=f"global:{cand.get('child_id')}:{parent_id}",
            )
            items.append(item)
        return items

    def _map_single_sync(self, query: str, item: EvidenceItem) -> str:
        llm = self.pipeline.fast_llm or self.pipeline.chat_llm
        if llm is None or self.pipeline.config.llm.provider == "mock":
            snippet = " ".join(item.excerpt.split())[:280]
            return f"- [{item.eid}] {item.citation}: {snippet}"
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _MAP_SYSTEM),
                ("human", "Question: {query}\n\nCommunity Evidence [{eid}] {citation}:\n{text}"),
            ]
        )
        try:
            resp = (prompt | llm).invoke(
                {
                    "query": query,
                    "eid": item.eid,
                    "citation": item.citation,
                    "text": item.excerpt[:2000],
                }
            )
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            return text.strip() or f"- [{item.eid}] {item.citation}"
        except Exception as exc:
            logger.warning("Global MAP step failed for %s: %s", item.eid, exc)
            return f"- [{item.eid}] {item.citation}: {item.excerpt[:240]}"

    async def _map_single_async(self, query: str, item: EvidenceItem) -> str:
        llm = self.pipeline.fast_llm or self.pipeline.chat_llm
        if llm is None or self.pipeline.config.llm.provider == "mock":
            snippet = " ".join(item.excerpt.split())[:280]
            return f"- [{item.eid}] {item.citation}: {snippet}"
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _MAP_SYSTEM),
                ("human", "Question: {query}\n\nCommunity Evidence [{eid}] {citation}:\n{text}"),
            ]
        )
        try:
            resp = await (prompt | llm).ainvoke(
                {
                    "query": query,
                    "eid": item.eid,
                    "citation": item.citation,
                    "text": item.excerpt[:2000],
                }
            )
            text = resp.content if isinstance(resp.content, str) else str(resp.content)
            return text.strip() or f"- [{item.eid}] {item.citation}"
        except Exception as exc:
            logger.warning("Global async MAP step failed for %s: %s", item.eid, exc)
            return f"- [{item.eid}] {item.citation}: {item.excerpt[:240]}"

    def _reduce_sync(self, query: str, mapped_notes: list[str], items: list[EvidenceItem]) -> str:
        if self.pipeline.chat_llm is None or self.pipeline.config.llm.provider == "mock":
            return f"Global thematic synthesis for '{query}':\n" + "\n".join(mapped_notes)
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _REDUCE_SYSTEM),
                ("human", "Question: {query}\n\nThematic Community Notes:\n{notes}"),
            ]
        )
        resp = (prompt | self.pipeline.chat_llm).invoke(
            {"query": query, "notes": "\n\n".join(mapped_notes)}
        )
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return text.strip() or _deterministic_evidence_summary(query, items)

    async def _reduce_async(
        self, query: str, mapped_notes: list[str], items: list[EvidenceItem]
    ) -> str:
        if self.pipeline.chat_llm is None or self.pipeline.config.llm.provider == "mock":
            return f"Global thematic synthesis for '{query}':\n" + "\n".join(mapped_notes)
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _REDUCE_SYSTEM),
                ("human", "Question: {query}\n\nThematic Community Notes:\n{notes}"),
            ]
        )
        resp = await (prompt | self.pipeline.chat_llm).ainvoke(
            {"query": query, "notes": "\n\n".join(mapped_notes)}
        )
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return text.strip() or _deterministic_evidence_summary(query, items)

    def run(
        self,
        query: str,
        *,
        ledger: EvidenceLedger,
        security_filter: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> str:
        candidates, _gctx, _trace = self.pipeline.graph_searcher.search_global(
            query=query,
            filters=security_filter,
            top_k=top_k or self.pipeline.config.graph.global_top_communities,
        )
        if not candidates:
            return self.fallback.run(
                query, ledger=ledger, security_filter=security_filter, top_k=top_k
            )
        items = self._register_candidates(candidates, ledger)
        if len(items) == 1:
            mapped = [self._map_single_sync(query, items[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(items))) as pool:
                mapped = list(pool.map(lambda it: self._map_single_sync(query, it), items))
        return self._reduce_sync(query, mapped, items)

    def stream(
        self,
        query: str,
        *,
        ledger: EvidenceLedger,
        security_filter: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> Iterator[str]:
        """Map Louvain communities and stream REDUCE synthesis tokens incrementally."""
        candidates, _gctx, _trace = self.pipeline.graph_searcher.search_global(
            query=query,
            filters=security_filter,
            top_k=top_k or self.pipeline.config.graph.global_top_communities,
        )
        if not candidates:
            yield from self.fallback.stream(
                query, ledger=ledger, security_filter=security_filter, top_k=top_k
            )
            return
        items = self._register_candidates(candidates, ledger)
        if len(items) == 1:
            mapped = [self._map_single_sync(query, items[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(items))) as pool:
                mapped = list(pool.map(lambda it: self._map_single_sync(query, it), items))

        if self.pipeline.chat_llm is None or self.pipeline.config.llm.provider == "mock":
            text = f"Global thematic synthesis for '{query}':\n" + "\n".join(mapped)
            yield from _iter_text_chunks(text)
            return

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _REDUCE_SYSTEM),
                ("human", "Question: {query}\n\nThematic Community Notes:\n{notes}"),
            ]
        )
        emitted = False
        for chunk in (prompt | self.pipeline.chat_llm).stream(
            {"query": query, "notes": "\n\n".join(mapped)}
        ):
            delta = _extract_stream_chunk_text(chunk)
            if delta:
                emitted = True
                yield delta
        if not emitted:
            yield _deterministic_evidence_summary(query, items)

    async def arun(
        self,
        query: str,
        *,
        ledger: EvidenceLedger,
        security_filter: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> str:
        candidates, _gctx, _trace = await self.pipeline.graph_searcher.asearch_global(
            query=query,
            filters=security_filter,
            top_k=top_k or self.pipeline.config.graph.global_top_communities,
        )
        if not candidates:
            return await self.fallback.arun(
                query, ledger=ledger, security_filter=security_filter, top_k=top_k
            )
        items = self._register_candidates(candidates, ledger)
        mapped = await asyncio.gather(*(self._map_single_async(query, it) for it in items))
        return await self._reduce_async(query, list(mapped), items)
