"""Offline tests for metadata-enriched reranking, native async reranking & adaptive hydration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda
from src.config import RerankerConfig
from src.indexing.parent_store import ParentStore
from src.retrieval.reranker import (
    RerankerPipeline,
    _format_rerank_passage,
    _needs_adaptive_neighbor_window,
    _RerankBatchResponse,
    _ScoredItem,
)
from src.schemas import DocumentMetadata, ParentChunk, RawDocument


def _make_raw_doc(doc_id: str, title: str, content: str = "body") -> RawDocument:
    return RawDocument(
        doc_id=doc_id,
        content=content,
        metadata=DocumentMetadata(
            doc_id=doc_id,
            title=title,
            source_path=f"{doc_id}.md",
            file_format="md",
        ),
    )


class _AsyncStubRerankLLM:
    """Offline structured-output LLM recording both sync invoke and async ainvoke calls."""

    def __init__(self, response: _RerankBatchResponse | Exception) -> None:
        self.response = response
        self.sync_calls = 0
        self.async_calls = 0
        self.captured_prompts: list[str] = []

    def with_structured_output(self, _schema: Any) -> RunnableLambda[Any, _RerankBatchResponse]:
        def _invoke(prompt_val: Any) -> _RerankBatchResponse:
            self.sync_calls += 1
            self.captured_prompts.append(prompt_val.to_string())
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

        async def _ainvoke(prompt_val: Any) -> _RerankBatchResponse:
            self.async_calls += 1
            self.captured_prompts.append(prompt_val.to_string())
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

        return RunnableLambda(_invoke, afunc=_ainvoke)


def test_format_rerank_passage_enriches_metadata_and_respects_toggle() -> None:
    meta = DocumentMetadata(
        doc_id="msft_deck",
        title="Microsoft Q4 Board Deck",
        source_path="msft_deck.pptx",
        file_format="pptx",
        company="Microsoft",
        doc_type="earnings_presentation",
        fiscal_period="FY26 Q4",
        fiscal_periods=["FY26 Q4", "FY25 Q4"],
        slide_num=2,
        section="Cloud Margin Bridge",
        has_tables=True,
    )
    cand = {
        "child_text": "Azure gross margin expanded 180 bps sequentially.",
        "contextual_header": "Microsoft > Cloud Margin Bridge | Units: bps",
        "is_synopsis": True,
        "metadata": meta,
    }
    enriched = _format_rerank_passage(cand, max_chars=2400, enrich_metadata=True)
    assert "[Metadata: Company=Microsoft | Type=earnings_presentation" in enriched
    assert "Periods=FY26 Q4, FY25 Q4" in enriched
    assert "Location=Slide 2 / Cloud Margin Bridge" in enriched
    assert "Tables=yes" in enriched
    assert "Synopsis=yes" in enriched
    assert "Context: Microsoft > Cloud Margin Bridge | Units: bps" in enriched
    assert "Azure gross margin expanded 180 bps sequentially." in enriched

    plain = _format_rerank_passage(cand, max_chars=2400, enrich_metadata=False)
    assert plain == "Azure gross margin expanded 180 bps sequentially."


def test_metadata_enrichment_reaches_llm_cross_encoder_and_lexical(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "parents_meta.db")
    try:
        meta_s1 = DocumentMetadata(
            doc_id="deck_1",
            title="Board Deck",
            source_path="deck_1.pptx",
            file_format="pptx",
            company="Contoso",
            fiscal_period="FY25 Q4",
            slide_num=1,
            section="Executive Overview",
        )
        meta_s2 = DocumentMetadata(
            doc_id="deck_1",
            title="Board Deck",
            source_path="deck_1.pptx",
            file_format="pptx",
            company="Contoso",
            fiscal_period="FY26 Q4",
            slide_num=2,
            section="Segment Margin Chart",
            has_tables=True,
        )
        pstore.upsert_documents([_make_raw_doc("deck_1", "Board Deck")])
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id="p_s1",
                    doc_id="deck_1",
                    parent_index=0,
                    text="Slide 1 overview text.",
                    metadata=meta_s1,
                ),
                ParentChunk(
                    parent_id="p_s2",
                    doc_id="deck_1",
                    parent_index=1,
                    text="Slide 2 margin chart text.",
                    metadata=meta_s2,
                ),
            ]
        )

        # Identical body text and identical coarse score -> metadata must differentiate them!
        cands = [
            {
                "child_id": "c_s1",
                "parent_id": "p_s1",
                "doc_id": "deck_1",
                "child_text": "Revenue grew strongly across core segments.",
                "contextual_header": "Executive summary overview",
                "score": 0.025,
                "metadata": meta_s1,
            },
            {
                "child_id": "c_s2",
                "parent_id": "p_s2",
                "doc_id": "deck_1",
                "child_text": "Revenue grew strongly across core segments.",
                "contextual_header": "Slide 2 Segment Margin Chart FY26 Q4",
                "score": 0.025,
                "metadata": meta_s2,
            },
        ]

        # 1. Lexical reranker leverages enriched metadata + contextual_header
        lex_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="lexical",
                final_top_k=2,
                max_chunks_per_doc=2,
                enrich_passage_metadata=True,
            ),
            parent_store=pstore,
        )
        lex_hits, _ = lex_reranker.rerank_and_hydrate(
            "Contoso Slide 2 Segment Margin Chart FY26 Q4", cands
        )
        assert lex_hits[0].parent_id == "p_s2"

        # 2. Cross-encoder receives enriched passages
        captured_pairs: list[tuple[str, str]] = []

        class _CapturingCE:
            def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
                captured_pairs.extend(pairs)
                return [0.1, 2.5]

        ce_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="cross_encoder",
                final_top_k=2,
                max_chunks_per_doc=2,
                enrich_passage_metadata=True,
            ),
            parent_store=pstore,
        )
        ce_reranker._cross_encoder = _CapturingCE()
        ce_hits, _ = ce_reranker.rerank_and_hydrate("Contoso FY26 Q4 margin chart", cands)
        assert ce_hits[0].parent_id == "p_s2"
        assert "[Metadata: Company=Contoso" in captured_pairs[1][1]
        assert "Location=Slide 2 / Segment Margin Chart" in captured_pairs[1][1]

        # 3. Azure LLM receives enriched passages & period-alignment instruction in system prompt
        stub_llm = _AsyncStubRerankLLM(
            _RerankBatchResponse(
                scores=[
                    _ScoredItem(index=0, score=2.0),
                    _ScoredItem(index=1, score=9.5),
                ]
            )
        )
        llm_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                final_top_k=2,
                max_chunks_per_doc=2,
                enrich_passage_metadata=True,
            ),
            parent_store=pstore,
            llm=stub_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        llm_hits, _ = llm_reranker.rerank_and_hydrate("Contoso FY26 Q4 margin chart", cands)
        assert llm_hits[0].parent_id == "p_s2"
        assert stub_llm.sync_calls == 1
        assert "Location=Slide 2 / Segment Margin Chart" in stub_llm.captured_prompts[0]
        assert "fiscal period alignment" in stub_llm.captured_prompts[0]
    finally:
        pstore.close()


def test_native_async_arerank_and_coarse_blend_safeguard(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "parents_async.db")
    try:
        metas = [
            DocumentMetadata(doc_id=f"d{i}", title=f"Doc {i}", source_path=f"d{i}.md")
            for i in range(2)
        ]
        pstore.upsert_documents([_make_raw_doc(f"d{i}", f"Doc {i}") for i in range(2)])
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id=f"p{i}",
                    doc_id=f"d{i}",
                    parent_index=0,
                    text=f"Full parent {i}",
                    metadata=metas[i],
                )
                for i in range(2)
            ]
        )
        cands = [
            {
                "child_id": "c0",
                "parent_id": "p0",
                "doc_id": "d0",
                "child_text": "Strong coarse candidate with exact match.",
                "score": 0.90,
                "metadata": metas[0],
            },
            {
                "child_id": "c1",
                "parent_id": "p1",
                "doc_id": "d1",
                "child_text": "Weak coarse candidate slightly preferred by noisy reranker.",
                "score": 0.10,
                "metadata": metas[1],
            },
        ]

        # LLM gives d1 slightly higher score (7.5 vs 7.0), but with coarse_score_blend_weight=0.35
        # d0 (0.65*0.70 + 0.35*1.0 = 0.805) outranks d1 (0.65*0.75 + 0.35*0.0 = 0.4875).
        stub_llm = _AsyncStubRerankLLM(
            _RerankBatchResponse(
                scores=[
                    _ScoredItem(index=0, score=7.0),
                    _ScoredItem(index=1, score=7.5),
                ]
            )
        )
        reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                final_top_k=2,
                max_chunks_per_doc=1,
                coarse_score_blend_weight=0.35,
            ),
            parent_store=pstore,
            llm=stub_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        hits, _ = asyncio.run(reranker.arerank_and_hydrate("query", cands))
        assert stub_llm.async_calls == 1
        assert stub_llm.sync_calls == 0
        assert [h.doc_id for h in hits] == ["d0", "d1"]
        assert hits[0].score > hits[1].score
        assert hits[0].score == pytest.approx(0.805, abs=1e-3)
        assert hits[1].score == pytest.approx(0.4875, abs=1e-3)
        assert hits[0].stage_scores["rerank_raw_score"] == pytest.approx(7.0)
        assert hits[1].stage_scores["rerank_raw_score"] == pytest.approx(7.5)
        assert hits[0].stage_scores["rerank_calibrated_score"] == pytest.approx(0.805, abs=1e-3)
        assert hits[1].stage_scores["rerank_calibrated_score"] == pytest.approx(0.4875, abs=1e-3)
    finally:
        pstore.close()


def test_adaptive_neighbor_window_hydration_and_char_budget(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "parents_adaptive.db")
    try:
        meta_plain = DocumentMetadata(
            doc_id="doc_fin", title="Annual Report", source_path="doc_fin.pdf", file_format="pdf"
        )
        meta_cont = DocumentMetadata(
            doc_id="doc_fin",
            title="Annual Report",
            source_path="doc_fin.pdf",
            file_format="pdf",
            extra={"is_table_continuation": True},
        )
        pstore.upsert_documents([_make_raw_doc("doc_fin", "Annual Report")])
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id="pf_0",
                    doc_id="doc_fin",
                    parent_index=0,
                    text="HEADER_CONTEXT: Segment Revenue Table (in $ millions)\n| Segment | FY26 |",
                    metadata=meta_plain,
                ),
                ParentChunk(
                    parent_id="pf_1",
                    doc_id="doc_fin",
                    parent_index=1,
                    text="| Cloud Services | $59,300 |\n| Total | $90,000 |",
                    metadata=meta_cont,
                ),
                ParentChunk(
                    parent_id="pf_2",
                    doc_id="doc_fin",
                    parent_index=2,
                    text="FOOTNOTE_CONTEXT: Excludes foreign exchange impact of $420M.",
                    metadata=meta_plain,
                ),
                ParentChunk(
                    parent_id="pf_3",
                    doc_id="doc_fin",
                    parent_index=3,
                    text="Standalone paragraph describing board governance structure.",
                    metadata=meta_plain,
                ),
                ParentChunk(
                    parent_id="pf_4",
                    doc_id="doc_fin",
                    parent_index=4,
                    text="Long-term debt maturities are detailed in the schedule (see Note 14).",
                    metadata=meta_plain,
                ),
                ParentChunk(
                    parent_id="pf_5",
                    doc_id="doc_fin",
                    parent_index=5,
                    text="Note 14 — Debt Maturities: $4.2B due in 2027. " + ("X" * 1500),
                    metadata=meta_plain,
                ),
            ]
        )

        # Unit check on boundary trigger helper
        parents = pstore.get_parents(["pf_1", "pf_3", "pf_4"])
        assert _needs_adaptive_neighbor_window(parents["pf_1"]) is True
        assert _needs_adaptive_neighbor_window(parents["pf_3"]) is False
        assert _needs_adaptive_neighbor_window(parents["pf_4"]) is True

        reranker = RerankerPipeline(
            RerankerConfig(
                enabled=False,
                neighbor_window=0,
                adaptive_neighbor_window=True,
                max_hydrated_chars=1200,
                final_top_k=3,
                max_chunks_per_doc=3,
            ),
            parent_store=pstore,
        )
        cands = [
            {
                "child_id": "cf_1",
                "parent_id": "pf_1",
                "doc_id": "doc_fin",
                "child_text": "| Cloud Services | $59,300 |",
                "score": 0.9,
                "metadata": meta_cont,
            },
            {
                "child_id": "cf_3",
                "parent_id": "pf_3",
                "doc_id": "doc_fin",
                "child_text": "Standalone paragraph describing board governance structure.",
                "score": 0.8,
                "metadata": meta_plain,
            },
            {
                "child_id": "cf_4",
                "parent_id": "pf_4",
                "doc_id": "doc_fin",
                "child_text": "Long-term debt maturities (see Note 14).",
                "score": 0.7,
                "metadata": meta_plain,
            },
        ]

        hits, _ = reranker.rerank_and_hydrate("Cloud Services revenue", cands, apply_rerank=False)
        by_pid = {h.parent_id: h for h in hits}

        # pf_1 expanded +/-1 to pull both table header (pf_0) and footnote (pf_2)
        assert "HEADER_CONTEXT" in by_pid["pf_1"].parent_text
        assert "FOOTNOTE_CONTEXT" in by_pid["pf_1"].parent_text
        assert by_pid["pf_1"].stage_scores.get("adaptive_neighbor_expanded") == 1.0

        # pf_3 is a standalone narrative chunk -> NOT expanded
        assert (
            by_pid["pf_3"].parent_text
            == "Standalone paragraph describing board governance structure."
        )
        assert "adaptive_neighbor_expanded" not in by_pid["pf_3"].stage_scores

        # pf_4 ("see Note 14") expanded to pull Note 14 from pf_5, strictly bounded <= max_hydrated_chars
        assert "Note 14 — Debt Maturities" in by_pid["pf_4"].parent_text
        assert len(by_pid["pf_4"].parent_text) <= 1200
        assert by_pid["pf_4"].stage_scores.get("adaptive_neighbor_expanded") == 1.0
    finally:
        pstore.close()
