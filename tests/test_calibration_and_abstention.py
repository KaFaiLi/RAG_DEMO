"""Offline tests for Platt score calibration, calibration metrics & decoupled abstention."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda
from src.config import RerankerConfig, load_config
from src.indexing.parent_store import ParentStore
from src.retrieval.calibration import (
    DEFAULT_RISK_COVERAGE_THRESHOLDS,
    PlattCalibrator,
    compute_auroc,
    compute_brier_score,
    compute_calibration_metrics,
    compute_ece,
    compute_pr_auc,
    compute_risk_coverage_curve,
    fit_platt_calibrator,
    load_calibrator_for_provider,
)
from src.retrieval.reranker import RerankerPipeline, _RerankBatchResponse, _ScoredItem
from src.schemas import DocumentMetadata, ParentChunk, RawDocument, RetrievalResult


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
    """Offline fake structured-output LLM returning predetermined scores."""

    def __init__(self, response: _RerankBatchResponse) -> None:
        self.response = response

    def with_structured_output(self, _schema: Any) -> RunnableLambda[Any, _RerankBatchResponse]:
        return RunnableLambda(lambda _prompt_val: self.response)


def test_platt_calibrator_improves_ece_brier_and_preserves_monotonicity() -> None:
    # Over-confident / shifted synthetic scores: negatives cluster near 0.45-0.65, positives 0.72-0.95
    neg_scores = [0.42 + 0.01 * i for i in range(25)]
    pos_scores = [0.70 + 0.01 * i for i in range(25)]
    scores = neg_scores + pos_scores
    labels = [0] * len(neg_scores) + [1] * len(pos_scores)

    cal = fit_platt_calibrator(scores, labels, provider="lexical")
    assert cal.provider == "lexical"
    assert cal.fitted_on_n == 50
    assert cal.scale > 0.0
    assert cal.ece_before is not None
    assert cal.ece_after is not None
    assert cal.brier_before is not None
    assert cal.brier_after is not None
    assert cal.ece_after < cal.ece_before
    assert cal.brier_after < cal.brier_before

    # Predictions are strictly bounded in [0, 1] and monotonically non-decreasing
    grid = [i / 20.0 for i in range(21)]
    preds = cal.predict_many(grid)
    assert all(0.0 <= p <= 1.0 for p in preds)
    assert all(preds[i] <= preds[i + 1] for i in range(len(preds) - 1))
    assert cal.predict_one(0.95) > 0.85
    assert cal.predict_one(0.45) < 0.25

    # Linearly separable dataset converges without exploding weights
    sep_cal = fit_platt_calibrator(
        [0.05, 0.10, 0.15, 0.85, 0.90, 0.95],
        [0, 0, 0, 1, 1, 1],
        provider="azure_llm",
    )
    assert math.isfinite(sep_cal.scale)
    assert math.isfinite(sep_cal.bias)
    assert sep_cal.scale > 0.0
    assert sep_cal.predict_one(0.10) < 0.30
    assert sep_cal.predict_one(0.90) > 0.70

    # Degenerate inverted noise cannot produce negative slope (monotonicity constraint: scale >= 0)
    inv_cal = fit_platt_calibrator(
        [0.1, 0.2, 0.8, 0.9],
        [1, 1, 0, 0],
        provider="generic",
    )
    assert inv_cal.scale == 0.0
    assert inv_cal.predict_one(0.1) == pytest.approx(inv_cal.predict_one(0.9))
    assert inv_cal.predict_one(0.5) == pytest.approx(0.5, abs=1e-6)


def test_platt_calibrator_degenerate_edge_cases_and_numerical_stability() -> None:
    empty = fit_platt_calibrator([], [], provider="lexical")
    assert empty.scale == 1.0
    assert empty.bias == 0.0
    assert empty.fitted_on_n == 0
    assert empty.ece_before is None
    assert empty.ece_after is None

    # All-positive single class -> Laplace prior (N+1)/(N+2)
    all_pos = fit_platt_calibrator([0.1, 0.5, 0.9], [1, 1, 1], provider="lexical")
    assert all_pos.scale == 0.0
    assert all_pos.predict_one(0.1) == pytest.approx(4.0 / 5.0, abs=1e-6)
    assert all_pos.predict_one(0.9) == pytest.approx(4.0 / 5.0, abs=1e-6)

    # All-negative single class -> Laplace prior 1/(N+2)
    all_neg = fit_platt_calibrator([0.1, 0.5, 0.9], [0, 0, 0], provider="lexical")
    assert all_neg.scale == 0.0
    assert all_neg.predict_one(0.9) == pytest.approx(1.0 / 5.0, abs=1e-6)

    # Constant scores with mixed classes -> prior-calibrated constant improving ECE
    const_cal = fit_platt_calibrator([0.9, 0.9, 0.9, 0.9], [1, 0, 0, 0], provider="lexical")
    assert const_cal.scale == 0.0
    assert const_cal.ece_before is not None
    assert const_cal.ece_after is not None
    assert const_cal.ece_after < const_cal.ece_before

    # Extreme values do not overflow
    cal = PlattCalibrator(provider="cross_encoder", scale=10.0, bias=-2.0)
    assert cal.predict_one(1e6) == 1.0
    assert cal.predict_one(-1e6) == 0.0

    with pytest.raises(ValueError, match="equal length"):
        fit_platt_calibrator([0.1, 0.2], [1])


def test_platt_calibrator_json_roundtrip_and_bundle_loading(tmp_path: Path) -> None:
    cal_lex = fit_platt_calibrator(
        [0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
        [0, 0, 0, 1, 1, 1],
        provider="lexical",
    )
    single_path = tmp_path / "nested" / "lexical_cal.json"
    cal_lex.save(single_path)
    loaded = PlattCalibrator.load(single_path)
    assert loaded == cal_lex

    # Single-object file loading by provider
    assert load_calibrator_for_provider(single_path, "lexical") == cal_lex
    assert load_calibrator_for_provider(single_path, "azure_llm") is None

    # Generic single-object file matches any provider
    generic_path = tmp_path / "generic_cal.json"
    PlattCalibrator(provider="generic", scale=5.0, bias=-2.0).save(generic_path)
    loaded_generic = load_calibrator_for_provider(generic_path, "cross_encoder")
    assert loaded_generic is not None
    assert loaded_generic.provider == "generic"
    assert loaded_generic.scale == pytest.approx(5.0)

    # Multi-provider bundle JSON (direct provider keys + generic fallback)
    bundle_path = tmp_path / "bundle_cal.json"
    bundle_payload = {
        "lexical": cal_lex.model_dump(mode="json"),
        "azure_llm": {"scale": 6.0, "bias": -3.0, "fitted_on_n": 40},
        "generic": {"provider": "generic", "scale": 4.0, "bias": -2.0},
    }
    bundle_path.write_text(json.dumps(bundle_payload, indent=2), encoding="utf-8")

    b_lex = load_calibrator_for_provider(bundle_path, "lexical")
    b_llm = load_calibrator_for_provider(bundle_path, "azure_llm")
    b_ce = load_calibrator_for_provider(bundle_path, "cross_encoder")
    assert b_lex == cal_lex
    assert b_llm is not None
    assert b_llm.provider == "azure_llm"
    assert b_llm.scale == pytest.approx(6.0)
    assert b_ce is not None
    assert b_ce.provider == "generic"

    # Missing file and invalid JSON return None cleanly
    assert load_calibrator_for_provider(tmp_path / "does_not_exist.json", "lexical") is None
    bad_path = tmp_path / "bad.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    assert load_calibrator_for_provider(bad_path, "lexical") is None


def test_calibration_metrics_ece_brier_auroc_pr_auc_and_ties() -> None:
    # Empty cases
    assert compute_ece([], []) == 0.0
    assert compute_brier_score([], []) == 0.0
    assert compute_auroc([], []) is None
    assert compute_pr_auc([], []) is None

    # Perfect calibration & Brier
    assert compute_ece([0.0, 1.0], [0, 1]) == pytest.approx(0.0)
    assert compute_brier_score([0.0, 1.0], [0, 1]) == pytest.approx(0.0)
    assert compute_ece([0.2, 0.8], [0, 1], n_bins=5) == pytest.approx(0.2)
    assert compute_brier_score([0.2, 0.8], [0, 1]) == pytest.approx(0.04)

    # AUROC exact values including ties & permutation invariance on tied scores
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert compute_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)
    assert compute_auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)
    assert compute_auroc([0.2, 0.5, 0.5, 0.8], [0, 0, 1, 1]) == pytest.approx(0.875)
    assert compute_auroc([0.2, 0.5, 0.5, 0.8], [0, 1, 0, 1]) == pytest.approx(0.875)
    assert compute_auroc([0.2, 0.8], [1, 1]) is None
    assert compute_auroc([0.2, 0.8], [0, 0]) is None

    # PR-AUC exact values including tie safety (order-invariant on tied blocks)
    assert compute_pr_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert compute_pr_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)
    assert compute_pr_auc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == pytest.approx(0.5)
    # Distinct scores [0.9(1), 0.5(1,0), 0.1(0)]:
    # at 0.9: tp=1, tot=1, P=1.0, dR=0.5; at 0.5: tp=2, tot=3, P=2/3, dR=0.5 => AP = 5/6
    assert compute_pr_auc([0.9, 0.5, 0.5, 0.1], [1, 0, 1, 0]) == pytest.approx(5.0 / 6.0)
    assert compute_pr_auc([0.9, 0.5, 0.5, 0.1], [1, 1, 0, 0]) == pytest.approx(5.0 / 6.0)
    assert compute_pr_auc([0.2, 0.8], [0, 0]) is None


def test_risk_coverage_curve_optimal_threshold_and_aggregator() -> None:
    assert compute_risk_coverage_curve([], []) == ([], None)

    # Cleanly separable answerables [0.55, 0.80] vs unanswerables [0.10, 0.15]
    top1 = [0.10, 0.15, 0.55, 0.80]
    ans = [False, False, True, True]
    curve, opt = compute_risk_coverage_curve(top1, ans)
    assert [p.threshold for p in curve] == list(DEFAULT_RISK_COVERAGE_THRESHOLDS)
    # Optimal midpoint strictly between max unanswerable (0.15) and min answerable (0.55)
    assert opt == pytest.approx(0.35)

    by_t = {round(p.threshold, 2): p for p in curve}
    assert by_t[0.0].coverage == pytest.approx(1.0)
    assert by_t[0.0].selective_risk == pytest.approx(0.5)
    assert by_t[0.3].coverage == pytest.approx(0.5)
    assert by_t[0.3].answerable_recall == pytest.approx(1.0)
    assert by_t[0.3].unanswerable_rejection == pytest.approx(1.0)
    assert by_t[0.3].selective_risk == pytest.approx(0.0)
    assert by_t[1.0].coverage == pytest.approx(0.0)
    assert by_t[1.0].selective_risk == pytest.approx(0.0)

    # Tie-breaking favors higher answerable_recall:
    # unans=[0.1, 0.4], ans=[0.3, 0.8] -> t=0.2 (J=0.5, rec=1.0) beats t=0.6 (J=0.5, rec=0.5)
    _, tie_opt = compute_risk_coverage_curve([0.1, 0.3, 0.4, 0.8], [False, True, False, True])
    assert tie_opt == pytest.approx(0.2)

    # Single-class queries yield optimal_threshold=None
    only_ans_curve, only_ans_opt = compute_risk_coverage_curve([0.5, 0.9], [True, True])
    assert len(only_ans_curve) == 11
    assert only_ans_opt is None
    assert only_ans_curve[0].unanswerable_rejection == pytest.approx(1.0)

    # Aggregator convenience function
    assert compute_calibration_metrics(hit_scores=[], hit_labels=[]) is None
    agg = compute_calibration_metrics(
        hit_scores=[0.1, 0.2, 0.8, 0.9],
        hit_labels=[0, 0, 1, 1],
        top1_scores=top1,
        is_answerable=ans,
    )
    assert agg is not None
    assert agg.n_scored_hits == 4
    assert agg.hit_auroc == pytest.approx(1.0)
    assert agg.hit_pr_auc == pytest.approx(1.0)
    assert agg.answerability_auroc == pytest.approx(1.0)
    assert agg.optimal_abstention_threshold == pytest.approx(0.35)
    assert len(agg.risk_coverage_curve) == 11


def test_decoupled_abstention_score_floor_in_rerank_and_serving_cutoff(tmp_path: Path) -> None:
    yaml_cfg = load_config()
    assert yaml_cfg.reranker.abstention_score_floor == pytest.approx(0.20)
    assert yaml_cfg.reranker.calibration_path is None

    pstore = ParentStore(tmp_path / "parents_abstain.db")
    try:
        metas = [
            DocumentMetadata(doc_id=f"doc_{i}", title=f"Doc {i}", source_path=f"doc_{i}.md")
            for i in range(3)
        ]
        pstore.upsert_documents([_make_raw_doc(f"doc_{i}", f"Doc {i}") for i in range(3)])
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id=f"p_{i}",
                    doc_id=f"doc_{i}",
                    parent_index=0,
                    text=f"Full parent text {i}",
                    metadata=metas[i],
                )
                for i in range(3)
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
                "child_text": "Generic office facility maintenance memo.",
                "score": 0.025,
                "metadata": metas[1],
            },
            {
                "child_id": "c_2",
                "parent_id": "p_2",
                "doc_id": "doc_2",
                "child_text": "Parking garage schedule notice.",
                "score": 0.018,
                "metadata": metas[2],
            },
        ]

        # 1. Irrelevant query with top1_cal=0.15 abstains EVEN WHEN min_keep_top_k=1!
        low_llm = _StubRerankLLM(
            _RerankBatchResponse(
                scores=[
                    _ScoredItem(index=0, score=1.5),
                    _ScoredItem(index=1, score=1.0),
                    _ScoredItem(index=2, score=0.5),
                ]
            )
        )
        reranker_low = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                candidate_limit=3,
                final_top_k=3,
                max_chunks_per_doc=1,
                abstention_score_floor=0.25,
                min_relevance_score=0.18,
                score_drop_ratio=0.65,
                min_keep_top_k=1,
            ),
            parent_store=pstore,
            llm=low_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        abstained_hits, _ = reranker_low.rerank_and_hydrate(
            "Tesla robotaxi gross margin Q3 2028", candidates
        )
        assert abstained_hits == []

        # Same check via apply_serving_cutoff on un-cut top_k=100 results
        uncut_low, _ = reranker_low.rerank_and_hydrate(
            "Tesla robotaxi gross margin Q3 2028", candidates, top_k=100
        )
        assert len(uncut_low) == 3
        assert uncut_low[0].stage_scores["rerank_calibrated_score"] == pytest.approx(0.15)
        assert reranker_low.apply_serving_cutoff(uncut_low, top_k=3) == []
        # Explicit abstention_score_floor override to 0.0 preserves min_keep_top_k=1
        kept_no_abstain = reranker_low.apply_serving_cutoff(
            uncut_low, top_k=3, abstention_score_floor=0.0
        )
        assert [h.doc_id for h in kept_no_abstain] == ["doc_0"]

        # 2. abstention_score_floor alone (with min_relevance_score=0 and score_drop_ratio=0)
        #    still triggers abstention in _select_and_hydrate & apply_serving_cutoff!
        abstain_only = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                candidate_limit=3,
                final_top_k=3,
                max_chunks_per_doc=1,
                abstention_score_floor=0.25,
                min_relevance_score=0.0,
                score_drop_ratio=0.0,
                min_keep_top_k=1,
            ),
            parent_store=pstore,
            llm=low_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        assert abstain_only.rerank_and_hydrate("Tesla robotaxi", candidates)[0] == []
        assert abstain_only.apply_serving_cutoff(uncut_low, top_k=3) == []

        # 3. Relevant query (top1_cal=0.80, distractor=0.10): keeps top-1, drops distractor
        good_llm = _StubRerankLLM(
            _RerankBatchResponse(
                scores=[
                    _ScoredItem(index=0, score=8.0),
                    _ScoredItem(index=1, score=1.0),
                    _ScoredItem(index=2, score=0.5),
                ]
            )
        )
        reranker_good = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="azure_llm",
                candidate_limit=3,
                final_top_k=3,
                max_chunks_per_doc=1,
                abstention_score_floor=0.25,
                min_relevance_score=0.18,
                score_drop_ratio=0.65,
                min_keep_top_k=1,
            ),
            parent_store=pstore,
            llm=good_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
        )
        good_hits, _ = reranker_good.rerank_and_hydrate(
            "Microsoft FY26 Q4 cloud revenue", candidates
        )
        assert [h.doc_id for h in good_hits] == ["doc_0"]

        uncut_good, _ = reranker_good.rerank_and_hydrate(
            "Microsoft FY26 Q4 cloud revenue", candidates, top_k=100
        )
        serving_good = reranker_good.apply_serving_cutoff(uncut_good, top_k=3)
        assert [h.doc_id for h in serving_good] == ["doc_0"]

        # 4. Lexical reranker separates unanswerable zero/weak-overlap queries (< 0.20)
        #    from real answerable hits (> 0.45), enabling decoupled abstention in mock mode!
        lex_reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="lexical",
                candidate_limit=3,
                final_top_k=3,
                max_chunks_per_doc=1,
                abstention_score_floor=0.20,
                min_relevance_score=0.18,
                score_drop_ratio=0.65,
                min_keep_top_k=1,
            ),
            parent_store=pstore,
        )
        lex_unans_uncut, _ = lex_reranker.rerank_and_hydrate(
            "SpaceX Starship orbital payload pricing FY27", candidates, top_k=100
        )
        assert lex_unans_uncut[0].stage_scores["rerank_calibrated_score"] < 0.20
        assert (
            lex_reranker.rerank_and_hydrate(
                "SpaceX Starship orbital payload pricing FY27", candidates
            )[0]
            == []
        )
        assert lex_reranker.apply_serving_cutoff(lex_unans_uncut, top_k=3) == []

        lex_ans_hits, _ = lex_reranker.rerank_and_hydrate(
            "Microsoft FY26 Q4 cloud revenue", candidates
        )
        assert [h.doc_id for h in lex_ans_hits] == ["doc_0"]
        assert lex_ans_hits[0].stage_scores["rerank_calibrated_score"] > 0.45

        # 5. Unreranked hits (missing rerank_calibrated_score) are never spuriously abstained
        unreranked = [
            RetrievalResult(
                child_id="c_0",
                parent_id="p_0",
                doc_id="doc_0",
                parent_text="text",
                score=0.03,
                source="hybrid_rrf",
                metadata=metas[0],
            )
        ]
        assert len(reranker_good.apply_serving_cutoff(unreranked, top_k=3)) == 1
    finally:
        pstore.close()


def test_reranker_pipeline_with_injected_and_file_loaded_platt_calibrator(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "parents_platt.db")
    try:
        meta = DocumentMetadata(doc_id="d0", title="Doc 0", source_path="d0.md")
        pstore.upsert_documents([_make_raw_doc("d0", "Doc 0")])
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id="p0",
                    doc_id="d0",
                    parent_index=0,
                    text="Microsoft FY26 Q4 cloud revenue reached $59.3B.",
                    metadata=meta,
                )
            ]
        )
        cands = [
            {
                "child_id": "c0",
                "parent_id": "p0",
                "doc_id": "d0",
                "child_text": "Microsoft FY26 Q4 cloud revenue reached $59.3B.",
                "score": 0.032,
                "metadata": meta,
            }
        ]

        # 1. Injected PlattCalibrator adjusts azure_llm rerank_calibrated_score
        cal_llm = PlattCalibrator(provider="azure_llm", scale=6.0, bias=-3.0)
        stub_llm = _StubRerankLLM(_RerankBatchResponse(scores=[_ScoredItem(index=0, score=8.0)]))
        rr_injected = RerankerPipeline(
            RerankerConfig(enabled=True, provider="azure_llm", final_top_k=1),
            parent_store=pstore,
            llm=stub_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
            calibrator=cal_llm,
        )
        hits_inj, _ = rr_injected.rerank_and_hydrate("Microsoft cloud revenue", cands)
        expected_p = cal_llm.predict_one(0.8)
        assert hits_inj[0].stage_scores["rerank_calibrated_score"] == pytest.approx(
            expected_p, abs=1e-5
        )
        assert abs(expected_p - 0.8) > 0.05  # actually transformed away from raw 0.8

        # 2. Mismatched provider calibrator is ignored (keeps default raw / 10.0 = 0.8)
        rr_mismatch = RerankerPipeline(
            RerankerConfig(enabled=True, provider="azure_llm", final_top_k=1),
            parent_store=pstore,
            llm=stub_llm,  # type: ignore[arg-type]
            is_mock_llm=False,
            calibrator=PlattCalibrator(provider="lexical", scale=6.0, bias=-3.0),
        )
        hits_mis, _ = rr_mismatch.rerank_and_hydrate("Microsoft cloud revenue", cands)
        assert hits_mis[0].stage_scores["rerank_calibrated_score"] == pytest.approx(0.8)

        # 3. File-loaded multi-provider calibrator via config.calibration_path for lexical provider
        bundle_path = tmp_path / "calibrators.json"
        cal_lex = PlattCalibrator(provider="lexical", scale=8.0, bias=-5.0)
        bundle_path.write_text(
            json.dumps({"lexical": cal_lex.model_dump(mode="json")}),
            encoding="utf-8",
        )
        rr_base_lex = RerankerPipeline(
            RerankerConfig(enabled=True, provider="lexical", final_top_k=1),
            parent_store=pstore,
        )
        base_hits, _ = rr_base_lex.rerank_and_hydrate("Microsoft cloud revenue", cands)
        base_cal = base_hits[0].stage_scores["rerank_calibrated_score"]

        rr_file_lex = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="lexical",
                final_top_k=1,
                calibration_path=str(bundle_path),
            ),
            parent_store=pstore,
        )
        file_hits, _ = rr_file_lex.rerank_and_hydrate("Microsoft cloud revenue", cands)
        assert file_hits[0].stage_scores["rerank_calibrated_score"] == pytest.approx(
            cal_lex.predict_one(base_cal), abs=1e-4
        )

        # 4. Missing calibration_path falls back cleanly without raising
        rr_missing = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="lexical",
                final_top_k=1,
                calibration_path=str(tmp_path / "nonexistent.json"),
            ),
            parent_store=pstore,
        )
        assert rr_missing._calibrator is None
        missing_hits, _ = rr_missing.rerank_and_hydrate("Microsoft cloud revenue", cands)
        assert missing_hits[0].stage_scores["rerank_calibrated_score"] == pytest.approx(
            base_cal, abs=1e-5
        )
    finally:
        pstore.close()
