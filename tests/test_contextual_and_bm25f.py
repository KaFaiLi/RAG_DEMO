"""Unit tests for WS3: contextual retrieval BM25F fix, table synopses, bigrams, scales & CJK."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from src.chunking.parent_child import ParentChildChunker
from src.config import load_config
from src.embedding.contextual import ContextualEnricher, build_document_skeleton
from src.indexing.bm25 import (
    BM25SparseEncoder,
    hash_term,
    strip_citation_prefix,
    tokenize_for_bm25,
    tokenize_for_bm25_detailed,
)
from src.preprocessing.image_processor import VISION_FINANCE_PROMPT
from src.schemas import DocumentMetadata, RawDocument


def test_contextual_enricher_preserves_citation_prefix_and_uses_doc_skeleton(
    tmp_path: Path,
) -> None:
    doc = RawDocument(
        doc_id="msft_10k",
        content=(
            "# Microsoft FY25 Form 10-K\n\n"
            "All dollar amounts in millions, except per share data.\n\n"
            "## Consolidated Income Statements\n\n"
            "| Metric | FY24 | FY25 |\n| --- | --- | --- |\n| Revenue | 245,122 | 281,724 |\n"
        ),
        metadata=DocumentMetadata(
            doc_id="msft_10k",
            title="Microsoft FY25 10-K",
            company="Microsoft",
            doc_type="10k_financials",
            fiscal_period="FY25",
            source_path="msft_10k.xlsx",
            file_format="xlsx",
        ),
    )
    skeleton = build_document_skeleton(doc)
    assert "Microsoft FY25 10-K" in skeleton
    assert "million" in skeleton.lower()
    assert "Consolidated Income Statements" in skeleton

    chunker = ParentChildChunker(
        parent_token_size=512,
        child_token_size=128,
        enable_structural_context=True,
        emit_table_synopses=False,
    )
    parents, children = chunker.chunk_document(doc)
    assert len(children) >= 1
    assert children[0].text.startswith("[Microsoft FY25 10-K")
    assert children[0].contextual_header is not None
    assert "Table scale: million" in children[0].contextual_header

    captured: list[str] = []

    def _fake_llm(prompt_val: Any) -> AIMessage:
        captured.append(prompt_val.to_string())
        return AIMessage(
            content="Microsoft FY25 consolidated income statement summary in millions."
        )

    cfg = load_config(overrides={"embedding": {"enable_contextual_enrichment": True}})
    enricher = ContextualEnricher(
        cfg,
        llm=RunnableLambda(_fake_llm),  # type: ignore[arg-type]
        is_mock=False,
        cache_path=tmp_path / "ctx.db",
    )
    try:
        enriched = enricher.enrich_chunks(children, parents, docs=[doc])
        assert captured
        assert "Document Overview:" in captured[0]
        # Citation prefix on line 1 of text stays intact so strip_citation_prefix still works!
        assert enriched[0].text == children[0].text
        assert strip_citation_prefix(enriched[0].text) != enriched[0].text
        assert enriched[0].contextual_header is not None
        assert "consolidated income statement summary" in enriched[0].contextual_header.lower()
        assert enriched[0].embedding_text.startswith(enriched[0].contextual_header)

        # BM25F with context_boost_text stays strictly bounded < k1 + 1 and preserves body dl
        enc = BM25SparseEncoder(k1=1.5, b=0.75)
        vec = enc.encode_document(
            enriched[0].text,
            title_boost_text="Microsoft FY25 10-K",
            title_boost=1.5,
            context_boost_text=enriched[0].contextual_header,
            context_boost=0.7,
        )
        assert all(w < (enc.k1 + 1.0) for w in vec.values())
        assert hash_term("consolidated") in vec
    finally:
        enricher.close()


def test_bm25_written_scales_financial_bigrams_and_hkma_cjk() -> None:
    # Written-out scales & basis points
    scale_toks = tokenize_for_bm25(
        "Cloud revenue hit $59.3 billion as margin rose 250 basis points"
    )
    assert "$59.3b" in scale_toks
    assert "59.3b" in scale_toks
    assert "250bps" in scale_toks
    assert "2.5%" in scale_toks

    # Financial phrase bigrams emitted with kind='bigram' and down-weighted in encode_query
    detailed = tokenize_for_bm25_detailed(
        "Consolidated operating income and credit risk stress test"
    )
    bigram_terms = {tok for tok, kind in detailed if kind == "bigram"}
    assert {"operating_income", "credit_risk", "stress_test"}.issubset(bigram_terms)

    enc = BM25SparseEncoder(query_stem_weight=0.55, query_bigram_weight=0.65)
    qvec = enc.encode_query("operating income")
    assert qvec[hash_term("income")] == pytest.approx(1.0)
    assert qvec[hash_term("operating_income")] == pytest.approx(0.65)

    # HKMA Traditional -> Simplified additions
    assert tokenize_for_bm25("聯繫匯率制度與賬面價值觸發彙總") == tokenize_for_bm25(
        "联系汇率制度与账面价值触发汇总"
    )


def test_table_synopsis_child_and_table_continuation_metadata() -> None:
    rows = "\n".join(
        f"| Business Line Item {i:02d} | {1000 + i * 50:,} | {1200 + i * 60:,} |" for i in range(12)
    )
    doc = RawDocument(
        doc_id="big_sheet",
        content=(
            "## Sheet: Income Statement\n\n"
            "Figures in ($ in millions)\n\n"
            "| Line Item | FY24 | FY25 |\n"
            "| --- | --- | --- |\n"
            f"{rows}\n"
        ),
        metadata=DocumentMetadata(
            doc_id="big_sheet",
            title="Big Sheet",
            company="Apex",
            source_path="big.xlsx",
            file_format="xlsx",
        ),
    )
    chunker = ParentChildChunker(
        parent_token_size=512,
        child_token_size=120,
        enable_structural_context=True,
        emit_table_synopses=True,
    )
    parents, children = chunker.chunk_document(doc)
    synopses = [c for c in children if c.is_synopsis]
    assert len(synopses) >= 1
    assert "Table Summary" in synopses[0].text
    assert "Business Line Item 00" in synopses[0].text
    assert synopses[0].parent_id == parents[0].parent_id

    cont_children = [c for c in children if c.metadata.extra.get("is_table_continuation")]
    assert len(cont_children) >= 1


def test_vision_prompt_uses_structured_template() -> None:
    for heading in (
        "**Visual Type**",
        "**Title & Source**",
        "**Axes, Metrics & Units**",
        "**Extracted Data**",
        "**Key Takeaways**",
    ):
        assert heading in VISION_FINANCE_PROMPT
