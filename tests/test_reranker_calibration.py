"""Offline tests for reranker table preservation, score calibration, tie-breaking & cutoffs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda
from src.config import RerankerConfig, load_config
from src.indexing.parent_store import ParentStore
from src.retrieval.reranker import RerankerPipeline, _RerankBatchResponse, _ScoredItem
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


class _StubRerankLLM:
    """Offline fake structured-output LLM capturing rendered rerank prompts."""

    def __init__(self, response: _RerankBatchResponse | Exception) -> None:
        self.response = response
        self.captured_prompts: list[str] = []

    def with_structured_output(self, _schema: Any) -> RunnableLambda[Any, _RerankBatchResponse]:
        def _invoke(prompt_val: Any) -> _RerankBatchResponse:
            self.captured_prompts.append(prompt_val.to_string())
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

        return RunnableLambda(_invoke)


def test_azure_llm_reranker_untrimmed_table_missing_index_fallback_and_tie_breaking(
    tmp_path: Path,
) -> None:
    """Verify max_passage_chars keeps full tables, missing indices calibrate to [0-10], and ties break on coarse score."""
    pstore = ParentStore(tmp_path / "parents_llm.db")
    try:
        table_rows = [
            f"| Operating Segment Line Item {i:02d} | ${10_000 + i * 111:,} | ${11_000 + i * 123:,} |"
            for i in range(24)
        ]
        long_table = (
            "[Microsoft FY26 10-K | Sheet: Revenue]\n"
            "| Segment | FY25 ($M) | FY26 ($M) |\n"
            "|---|---|---|\n"
            + "\n".join(table_rows)
            + "\n| Consolidated Total Revenue | $245,122 | $281,724 |"
        )
        assert len(long_table) > 1200

        metas = [
            DocumentMetadata(doc_id=f"d{i}", title=f"Doc {i}", source_path=f"d{i}.md")
            for i in range(4)
        ]
        pstore.upsert_documents([_make_raw_doc(f"d{i}", f"Doc {i}") for i in range(4)])
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id=f"p{i}",
                    doc_id=f"d{i}",
                    parent_index=0,
                    text=f"Full parent {i}",
                    metadata=metas[i],
                )
                for i in range(4)
            ]
        )

        # Put lower coarse score (d0) BEFORE higher coarse score (d3) to prove explicit tie-breaking!
        candidates = [
            {
                "child_id": "c0",
                "parent_id": "p0",
                "doc_id": "d0",
                "child_text": long_table,
                "score": 0.015,
                "metadata": metas[0],
            },
            {
                "child_id": "c1",
                "parent_id": "p1",
                "doc_id": "d1",
                "child_text": "Microsoft Consolidated Total Revenue reached $281,724M in FY26.",
                "score": 0.028,
                "metadata": metas[1],
            },
            {
                "child_id": "c2",
                "parent_id": "p2",
                "doc_id": "d2",
                "child_text": "Unrelated warehouse leasing footnote.",
                "score": 0.020,
                "metadata": metas[2],
            },
            {
                "child_id": "c3",
                "parent_id": "p3",
                "doc_id": "d3",
                "child_text": "Summary consolidated revenue table for Microsoft FY26.",
                "score": 0.032,
                "metadata": metas[3],
            },
        ]

        # LLM scores idx 0 & idx 3 as tied 8.0, idx 2 as 3.0, OMITS idx 1, and emits out-of-range idx 99
        stub_llm = _StubRerankLLM(
            _RerankBatchResponse(
                scores=[
                    _ScoredItem(index=0, score=8.0),
                    _ScoredItem(index=2, score=3.0),
                    _ScoredItem(index=3, score=8.0),
                    _ScoredItem(index=99, score=9.5),
                ]
            )
        )
        reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                max_passage_chars=2400,
                final_top_k=4,
                max_chunks_per_doc=1,
            ),
            parent_store=pstore,
            llm=stub_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )

        results, _ = reranker.rerank_and_hydrate(
            "Microsoft Consolidated Total Revenue FY26", candidates
        )
        # 1. Bottom table row past 900 chars reached the LLM untrimmed!
        assert stub_llm.captured_prompts
        assert "Consolidated Total Revenue | $245,122 | $281,724" in stub_llm.captured_prompts[0]
        # 2. Tied 8.0 scores broke deterministically on coarse score: d3 (0.032) ahead of d0 (0.015)
        assert [r.doc_id for r in results[:2]] == ["d3", "d0"]
        # 3. Omitted idx 1 got calibrated [0-10] fallback (>> 0.028 RRF) and beat distractor d2 (3.0)
        assert results[2].doc_id == "d1"
        assert 4.0 <= results[2].score <= 9.0
        assert results[3].doc_id == "d2"
        assert results[0].stage_scores["rerank_calibrated_score"] == pytest.approx(0.8)

        # Empty LLM response delegates cleanly to lexical scorer (calibrated [0-1] score populated)
        empty_llm = _StubRerankLLM(_RerankBatchResponse(scores=[]))
        empty_reranker = RerankerPipeline(
            RerankerConfig(enabled=True, provider="azure_llm", final_top_k=4, max_chunks_per_doc=1),
            parent_store=pstore,
            llm=empty_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        empty_res, _ = empty_reranker.rerank_and_hydrate(
            "Microsoft Consolidated Total Revenue FY26", candidates
        )
        assert len(empty_res) == 4
        assert "rerank_calibrated_score" in empty_res[0].stage_scores

        # LLM exception falls back to coarse order without erroneously pruning via [0-10] cutoff
        boom_llm = _StubRerankLLM(RuntimeError("Azure 503"))
        boom_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                final_top_k=4,
                max_chunks_per_doc=1,
                min_relevance_score=0.5,
                min_keep_top_k=0,
            ),
            parent_store=pstore,
            llm=boom_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        boom_res, _ = boom_reranker.rerank_and_hydrate("Microsoft revenue", candidates)
        assert [r.doc_id for r in boom_res] == ["d0", "d1", "d2", "d3"]
        assert "rerank_calibrated_score" not in boom_res[0].stage_scores
    finally:
        pstore.close()


def test_reranker_calibrated_cutoff_across_providers_abstention_and_eval_guard(
    tmp_path: Path,
) -> None:
    """Verify floor + elbow cutoff across azure_llm, cross_encoder, lexical, hard abstention & top_k>limit guard."""
    yaml_cfg = load_config()
    assert yaml_cfg.reranker.max_passage_chars == 2400
    assert yaml_cfg.reranker.min_relevance_score == pytest.approx(0.18)
    assert yaml_cfg.reranker.score_drop_ratio == pytest.approx(0.65)
    assert yaml_cfg.reranker.min_keep_top_k == 1
    assert yaml_cfg.graph.local_window_chars == 1000

    pstore = ParentStore(tmp_path / "parents_cutoff.db")
    try:
        metas = [
            DocumentMetadata(doc_id=f"doc_{i}", title=f"Doc {i}", source_path=f"doc_{i}.md")
            for i in range(4)
        ]
        pstore.upsert_documents([_make_raw_doc(f"doc_{i}", f"Doc {i}") for i in range(4)])
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id=f"p_{i}",
                    doc_id=f"doc_{i}",
                    parent_index=0,
                    text=f"Parent text {i}",
                    metadata=metas[i],
                )
                for i in range(4)
            ]
        )
        candidates = [
            {
                "child_id": "c_0",
                "parent_id": "p_0",
                "doc_id": "doc_0",
                "child_text": "Microsoft FY26 Q4 cloud revenue reached $59.3B.",
                "score": 0.032,
                "metadata": metas[0],
            },
            {
                "child_id": "c_1",
                "parent_id": "p_1",
                "doc_id": "doc_1",
                "child_text": "BlackRock FY25 AUM reached $11.5T with net inflows.",
                "score": 0.025,
                "metadata": metas[1],
            },
            {
                "child_id": "c_2",
                "parent_id": "p_2",
                "doc_id": "doc_2",
                "child_text": "Generic office facility safety notice.",
                "score": 0.018,
                "metadata": metas[2],
            },
            {
                "child_id": "c_3",
                "parent_id": "p_3",
                "doc_id": "doc_3",
                "child_text": "Parking garage schedule update.",
                "score": 0.012,
                "metadata": metas[3],
            },
        ]

        # 1. Azure LLM comparative query: keeps 9.5 & 4.0 (second entity!), drops 1.5 distractor
        llm_stub = _StubRerankLLM(
            _RerankBatchResponse(
                scores=[
                    _ScoredItem(index=0, score=9.5),
                    _ScoredItem(index=1, score=4.0),
                    _ScoredItem(index=2, score=1.5),
                    _ScoredItem(index=3, score=0.5),
                ]
            )
        )
        llm_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                candidate_limit=4,
                final_top_k=4,
                max_chunks_per_doc=1,
                min_relevance_score=0.18,
                score_drop_ratio=0.65,
                min_keep_top_k=1,
            ),
            parent_store=pstore,
            llm=llm_stub,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        llm_hits, _ = llm_reranker.rerank_and_hydrate(
            "Compare Microsoft FY26 Q4 cloud revenue vs BlackRock FY25 AUM", candidates
        )
        assert [h.doc_id for h in llm_hits] == ["doc_0", "doc_1"]

        # 2. Hard-floor abstention when min_keep_top_k=0 and all candidates are irrelevant
        low_llm = _StubRerankLLM(
            _RerankBatchResponse(
                scores=[
                    _ScoredItem(index=0, score=1.2),
                    _ScoredItem(index=1, score=0.8),
                    _ScoredItem(index=2, score=0.4),
                    _ScoredItem(index=3, score=0.0),
                ]
            )
        )
        abstain_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                candidate_limit=4,
                final_top_k=4,
                max_chunks_per_doc=1,
                min_relevance_score=0.25,
                score_drop_ratio=0.65,
                min_keep_top_k=0,
            ),
            parent_store=pstore,
            llm=low_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        assert abstain_reranker.rerank_and_hydrate("Tesla Q4 revenue", candidates)[0] == []

        # 3. Cross-encoder sigmoid calibration + tie-breaking + extreme negative logit vs overflow
        class _FixedCE:
            def __init__(self, scores: list[float]) -> None:
                self._scores = scores

            def predict(self, _pairs: list[tuple[str, str]]) -> list[float]:
                return list(self._scores)

        ce_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="cross_encoder",
                candidate_limit=3,
                final_top_k=3,
                max_chunks_per_doc=1,
                min_relevance_score=0.18,
                score_drop_ratio=0.65,
                min_keep_top_k=1,
            ),
            parent_store=pstore,
        )
        # sigmoid(+3.0)=0.953, sigmoid(+0.2)=0.550, sigmoid(-3.5)=0.029 -> drops doc_2 & overflow doc_3
        ce_reranker._cross_encoder = _FixedCE([3.0, 0.2, -3.5])
        ce_hits, _ = ce_reranker.rerank_and_hydrate("Microsoft cloud revenue", candidates)
        assert [h.doc_id for h in ce_hits] == ["doc_0", "doc_1"]

        # Extreme negative logit (-150.0) in scored subset must still outrank overflow tail when top_k=10
        ce_reranker._cross_encoder = _FixedCE([1.0, 1.0, -150.0])
        tie_cands = [
            {**candidates[1], "score": 0.010},
            {**candidates[0], "score": 0.040},
            {**candidates[2], "score": 0.020},
            {**candidates[3], "score": 50.0},
        ]
        ce_full, _ = ce_reranker.rerank_and_hydrate("query", tie_cands, top_k=10)
        # Tied logits 1.0 broke on coarse score (doc_0 > doc_1), and -150.0 still beats overflow doc_3
        assert [h.doc_id for h in ce_full] == ["doc_0", "doc_1", "doc_2", "doc_3"]
        assert ce_full[2].score > ce_full[3].score

        # 4. Lexical cutoff prunes zero-overlap distractors at normal top_k,
        #    while top_k > candidate_limit (e.g., top_k=100 eval runs) preserves full recall list!
        lex_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="lexical",
                candidate_limit=3,
                final_top_k=3,
                max_chunks_per_doc=1,
                min_relevance_score=0.18,
                score_drop_ratio=0.65,
                min_keep_top_k=1,
            ),
            parent_store=pstore,
        )
        pruned_lex, _ = lex_reranker.rerank_and_hydrate(
            "Microsoft FY26 Q4 cloud revenue", candidates, top_k=3
        )
        assert [h.doc_id for h in pruned_lex] == ["doc_0"]

        eval_lex, _ = lex_reranker.rerank_and_hydrate(
            "Microsoft FY26 Q4 cloud revenue", candidates, top_k=100
        )
        assert len(eval_lex) == 4

        forced_lex, _ = lex_reranker.rerank_and_hydrate(
            "Microsoft FY26 Q4 cloud revenue",
            candidates,
            top_k=100,
            apply_relevance_cutoff=True,
        )
        assert [h.doc_id for h in forced_lex] == ["doc_0"]
    finally:
        pstore.close()
