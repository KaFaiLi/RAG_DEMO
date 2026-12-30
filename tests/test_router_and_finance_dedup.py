"""Offline unit tests for calibrated QueryComplexityRouter & finance-aware MinHashDeduplicator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from langchain_core.runnables import RunnableLambda
from src.agent.router import (
    ROUTE_CLASSES,
    QueryComplexityRouter,
    RouterWeights,
    extract_route_features,
    fit_router_weights,
)
from src.config import PROJECT_ROOT, AppConfig, load_config
from src.evaluation.metrics import load_golden_dataset
from src.indexing.entity_registry import CompanyEntityRegistry
from src.preprocessing.deduplicator import MinHashDeduplicator, _shingle
from src.schemas import DocumentMetadata, GenerationRoute, RawDocument, RouteDecision


def _make_config(
    *,
    router_agentic_threshold: float = 0.55,
    router_llm_uncertainty_margin: float = 0.18,
    graph_enabled: bool = True,
    enable_communities: bool = True,
) -> AppConfig:
    return load_config(
        overrides={
            "agent": {
                "routing_mode": "auto",
                "router_agentic_threshold": router_agentic_threshold,
                "router_llm_uncertainty_margin": router_llm_uncertainty_margin,
            },
            "graph": {
                "enabled": graph_enabled,
                "enable_communities": enable_communities,
            },
        }
    )


def _load_registry(cfg: AppConfig) -> CompanyEntityRegistry:
    return CompanyEntityRegistry.from_yaml(cfg.resolve_path(cfg.project.company_aliases_path))


class _CountingStructuredLLM:
    """Minimal stub implementing ``with_structured_output`` to count tie-breaker calls."""

    def __init__(self, decision: RouteDecision | None = None, *, fail: bool = False) -> None:
        self.calls: int = 0
        self._decision = decision or RouteDecision(
            route="fast_rag",
            reason="LLM tie-breaker selected fast_rag.",
            confidence=0.81,
        )
        self._fail = fail

    def with_structured_output(self, _schema: type[RouteDecision]) -> RunnableLambda[Any, Any]:
        def _invoke(_prompt_value: Any) -> RouteDecision:
            self.calls += 1
            if self._fail:
                msg = "simulated tie-breaker outage"
                raise RuntimeError(msg)
            return self._decision

        return RunnableLambda(_invoke)


# ---------------------------------------------------------------------------
# 1. Calibrated QueryComplexityRouter
# ---------------------------------------------------------------------------


def test_router_probabilities_sum_to_one_and_mask_disabled_global() -> None:
    cfg = _make_config(graph_enabled=True, enable_communities=True)
    registry = _load_registry(cfg)
    router = QueryComplexityRouter(cfg, entity_registry=registry, is_mock=True)

    for query in (
        "What was Microsoft FY26 Q4 total revenue?",
        "Compare Microsoft FY25 and FY26 Q4 cloud revenue growth %",
        "Summarize overall themes across all regulatory documents",
    ):
        dec = router.route(query)
        assert set(dec.probabilities.keys()) == set(ROUTE_CLASSES)
        assert sum(dec.probabilities.values()) == pytest.approx(1.0, abs=1e-3)
        assert dec.confidence == pytest.approx(dec.probabilities[dec.route], abs=1e-4)
        assert all(0.0 <= p <= 1.0 for p in dec.probabilities.values())

    # With graph communities disabled, global_map_reduce probability is masked to 0.0
    cfg_no_global = _make_config(graph_enabled=True, enable_communities=False)
    router_no_global = QueryComplexityRouter(cfg_no_global, entity_registry=registry, is_mock=True)
    dec_disabled = router_no_global.route("Summarize overall themes across all documents")
    assert dec_disabled.probabilities["global_map_reduce"] == 0.0
    assert sum(dec_disabled.probabilities.values()) == pytest.approx(1.0, abs=1e-3)
    assert dec_disabled.route == "agentic"


@pytest.mark.parametrize(
    ("query", "expected_route"),
    [
        # Passive source mentions MUST stay fast_rag
        ("What did the Q4 earnings slide say about Microsoft Cloud revenue?", "fast_rag"),
        ("What LCR threshold was cited in the treasury email?", "fast_rag"),
        ("What did slide 2 report for gross margin?", "fast_rag"),
        ("According to the note, what was the RPO?", "fast_rag"),
        ("What revenue was reported in the board deck?", "fast_rag"),
        ("What was total revenue in the segment workbook?", "fast_rag"),
        ("HKMA Exchange Fund Balance Sheet Monetary Base Backing Assets", "fast_rag"),
        ("Apex Cloud Services FY25 AI Platform and Infrastructure Compute revenue", "fast_rag"),
        # Active analytical / comparative / calc / multi-entity / multi-period / tool -> agentic
        ("Compare Microsoft and Apple FY24 operating margins", "agentic"),
        ("Calculate Microsoft FY26 Q4 annualized revenue run-rate", "agentic"),
        ("What share of Hong Kong Monetary Base is EFBN?", "agentic"),
        ("Inspect the Excel sheet for Microsoft FY24 consolidated income statement", "agentic"),
        ("How does the subprime mortgage crisis flowchart illustrate contagion?", "agentic"),
        ("Trace across HKMA SPM LM-1 and JPMorgan repo limits for multi-hop exposure", "agentic"),
        ("Compare FY25 Q4 and FY26 Q4 Microsoft Cloud operating income", "agentic"),
        ("Apex Cloud Holdings Note 12 RPO and Note 15 FX sensitivity", "agentic"),
        # Corpus-wide thematic aggregation -> global_map_reduce
        (
            "Summarize overall themes and systemic risks across all regulatory documents",
            "global_map_reduce",
        ),
        ("What are the macro trends across the corpus for bank liquidity?", "global_map_reduce"),
    ],
)
def test_router_separates_passive_sources_from_active_agentic_and_global(
    query: str,
    expected_route: GenerationRoute,
) -> None:
    cfg = _make_config()
    router = QueryComplexityRouter(cfg, entity_registry=_load_registry(cfg), is_mock=True)
    decision = router.route(query)
    assert decision.route == expected_route, (query, decision)


def test_router_cost_sensitive_threshold_shifts_boundary() -> None:
    # Multi-clause query without strong calc/compare cues sits near the decision boundary (~0.58)
    boundary_query = "What was Microsoft FY26 Q4 revenue; also list operating income?"
    registry = _load_registry(_make_config())

    strict_router = QueryComplexityRouter(
        _make_config(router_agentic_threshold=0.70),
        entity_registry=registry,
        is_mock=True,
    )
    permissive_router = QueryComplexityRouter(
        _make_config(router_agentic_threshold=0.40),
        entity_registry=registry,
        is_mock=True,
    )

    dec_strict = strict_router.route(boundary_query)
    dec_perm = permissive_router.route(boundary_query)
    assert dec_strict.probabilities == dec_perm.probabilities
    assert dec_strict.route == "fast_rag"
    assert dec_perm.route == "agentic"


def test_router_uncertainty_gated_llm_tie_breaker() -> None:
    cfg = _make_config(router_llm_uncertainty_margin=0.18)
    registry = _load_registry(cfg)
    stub_llm = _CountingStructuredLLM(
        RouteDecision(
            route="fast_rag",
            reason="LLM resolved ambiguous multi-clause query as fast_rag.",
            confidence=0.77,
        )
    )
    router = QueryComplexityRouter(
        cfg,
        entity_registry=registry,
        llm=stub_llm,  # type: ignore[arg-type]
        is_mock=False,
    )

    # 1. Confident fast_rag & confident agentic queries bypass LLM tie-breaker (0 calls)
    dec_fast = router.route("What was Microsoft FY26 Q4 total revenue?")
    assert dec_fast.route == "fast_rag"
    dec_agentic = router.route("Compare Microsoft FY25 and FY26 revenue growth %")
    assert dec_agentic.route == "agentic"
    assert stub_llm.calls == 0

    # 2. Ambiguous multi-clause query has top-2 margin < 0.18 -> triggers LLM tie-breaker once
    ambiguous_query = "What was Microsoft FY26 Q4 revenue; also list operating income?"
    features = extract_route_features(ambiguous_query, entity_registry=registry)
    probs = router._score_route_probabilities(features)
    top_two = sorted(probs.values(), reverse=True)[:2]
    assert (top_two[0] - top_two[1]) < cfg.agent.router_llm_uncertainty_margin

    dec_tie = router.route(ambiguous_query)
    assert stub_llm.calls == 1
    assert dec_tie.route == "fast_rag"
    assert sum(dec_tie.probabilities.values()) == pytest.approx(1.0, abs=1e-3)

    # 3. Failing LLM tie-breaker gracefully falls back to calibrated linear decision
    failing_llm = _CountingStructuredLLM(fail=True)
    router_fallback = QueryComplexityRouter(
        cfg,
        entity_registry=registry,
        llm=failing_llm,  # type: ignore[arg-type]
        is_mock=False,
    )
    dec_fb = router_fallback.route(ambiguous_query)
    assert failing_llm.calls == 1
    assert dec_fb.route == "agentic"


def test_fit_router_weights_multinomial_logistic_regression() -> None:
    cfg = _make_config()
    registry = _load_registry(cfg)
    labeled: list[tuple[str, GenerationRoute]] = [
        ("What was Microsoft FY26 Q4 revenue?", "fast_rag"),
        ("What was BlackRock FY25 AUM?", "fast_rag"),
        ("What LCR threshold was cited in the treasury email?", "fast_rag"),
        ("What did the Q4 earnings slide say about Azure?", "fast_rag"),
        ("HKMA Exchange Fund Balance Sheet monetary base", "fast_rag"),
        ("Federal Reserve 2026 DFAST CET1 capital ratio", "fast_rag"),
        ("Compare Microsoft and Apple FY24 operating income", "agentic"),
        ("Calculate YoY revenue growth % from FY25 to FY26", "agentic"),
        ("Inspect the Excel sheet for Visa Form 10-K revenue", "agentic"),
        ("What share of Microsoft revenue came from Cloud?", "agentic"),
        ("Explain the relationship between DFAST CET1 and repo limits", "agentic"),
        ("Microsoft FY25 and FY26 Q4 gross margin comparison", "agentic"),
        ("Summarize overall themes across all regulatory documents", "global_map_reduce"),
        ("What are the common themes across the corpus?", "global_map_reduce"),
        ("Broad trends across all indexed corporate filings", "global_map_reduce"),
    ]

    fitted_a = fit_router_weights(labeled, entity_registry=registry, l2=0.5, lr=0.25, max_iter=300)
    fitted_b = fit_router_weights(labeled, entity_registry=registry, l2=0.5, lr=0.25, max_iter=300)
    assert isinstance(fitted_a, RouterWeights)
    assert fitted_a == fitted_b  # Deterministic fit

    w_mat, b_vec = fitted_a.as_arrays()
    assert w_mat.shape == (3, 9)
    assert b_vec.shape == (3,)
    assert np.all(np.isfinite(w_mat))
    assert np.all(np.isfinite(b_vec))

    fitted_router = QueryComplexityRouter(
        cfg,
        entity_registry=registry,
        is_mock=True,
        weights=fitted_a,
    )
    correct = sum(1 for q, exp in labeled if fitted_router.route(q).route == exp)
    assert correct / len(labeled) >= 0.93


def test_router_accuracy_on_ci_golden_dataset() -> None:
    cfg = _make_config()
    registry = _load_registry(cfg)
    router = QueryComplexityRouter(cfg, entity_registry=registry, is_mock=True)
    queries = load_golden_dataset(PROJECT_ROOT / "data" / "eval" / "ci_golden.jsonl")
    scored = [q for q in queries if q.expected_route is not None]
    assert len(scored) >= 30
    correct = sum(1 for q in scored if router.route(q.query).route == q.expected_route)
    accuracy = correct / len(scored)
    assert accuracy >= 0.94, (
        f"Expected ci_golden RouteAcc >= 0.94, got {accuracy:.4f} ({correct}/{len(scored)})"
    )


# ---------------------------------------------------------------------------
# 2. Finance-Aware MinHashDeduplicator
# ---------------------------------------------------------------------------


def _make_doc(
    doc_id: str,
    content: str,
    *,
    fiscal_period: str | None = None,
) -> RawDocument:
    return RawDocument(
        doc_id=doc_id,
        content=content,
        metadata=DocumentMetadata(
            doc_id=doc_id,
            title=doc_id,
            source_path=f"{doc_id}.txt",
            fiscal_period=fiscal_period,
        ),
    )


def test_mixed_en_cjk_shingling_detects_bilingual_near_duplicate() -> None:
    doc_a = (
        "HKMA Circular 2026: 香港金融管理局要求本地註冊認可機構維持充足的流動性覆蓋比率，"
        "並定期進行高質量流動資產壓力測試與現金流錯配監察以確保銀行體系穩健運作。"
    )
    doc_b = (
        "HKMA Circular 2026: 香港金融管理局要求本地註冊認可機構維持充足的流動性覆蓋比率，"
        "並定期進行高質量流動資產壓力測試與現金流錯配監察以確保銀行體系穩健運作及合規。"
    )
    shingles_a = _shingle(doc_a)
    assert "hkma circular 2026" in shingles_a
    assert "香港金" in shingles_a
    assert "流動性" in shingles_a

    dedup = MinHashDeduplicator(jaccard_threshold=0.80, num_perm=128, finance_aware=True)
    kept, report = dedup.deduplicate_documents(
        [_make_doc("hkma_zh_1", doc_a), _make_doc("hkma_zh_2", doc_b)]
    )
    assert [d.doc_id for d in kept] == ["hkma_zh_1"]
    assert report.dropped_ids == ["hkma_zh_2"]
    assert report.vetoed_pairs == []


def test_finance_dedup_vetoes_distinct_fiscal_periods_and_handles_multi_candidate() -> None:
    boilerplate = (
        "Microsoft Corporation reported strong quarterly cloud revenue and operating income "
        "driven by enterprise artificial intelligence adoption across intelligent cloud, "
        "productivity and business processes, and more personal computing segments globally, "
        "while maintaining disciplined capital allocation, datacenter investment, and free cash flow "
        "generation across commercial bookings and enterprise agreements in {period}."
    )
    doc_q1 = _make_doc(
        "msft_fy26_q1", boilerplate.format(period="FY26 Q1"), fiscal_period="FY26 Q1"
    )
    doc_q4 = _make_doc(
        "msft_fy26_q4", boilerplate.format(period="FY26 Q4"), fiscal_period="FY26 Q4"
    )
    # True near-duplicate of Q4 should STILL be dropped even though Q1 is also in LSH!
    doc_q4_dup = _make_doc(
        "msft_fy26_q4_copy",
        boilerplate.format(period="FY26 Q4") + " Press release copy.",
        fiscal_period="FY26 Q4",
    )

    dedup = MinHashDeduplicator(jaccard_threshold=0.80, num_perm=128, finance_aware=True)
    kept, report = dedup.deduplicate_documents([doc_q1, doc_q4, doc_q4_dup])
    assert [d.doc_id for d in kept] == ["msft_fy26_q1", "msft_fy26_q4"]
    assert report.dropped_ids == ["msft_fy26_q4_copy"]
    assert len(report.vetoed_pairs) == 1
    veto = report.vetoed_pairs[0]
    assert veto["kept_id"] == "msft_fy26_q1"
    assert veto["candidate_id"] == "msft_fy26_q4"
    assert veto["reason"] == "distinct_fiscal_periods"
    assert veto["kept_periods"] == ["2026-Q1"]
    assert veto["candidate_periods"] == ["2026-Q4"]

    # Disabling finance_aware collapses Q4 into Q1 as a pure lexical near-duplicate
    plain_dedup = MinHashDeduplicator(jaccard_threshold=0.80, num_perm=128, finance_aware=False)
    kept_plain, report_plain = plain_dedup.deduplicate_documents([doc_q1, doc_q4])
    assert [d.doc_id for d in kept_plain] == ["msft_fy26_q1"]
    assert report_plain.dropped_ids == ["msft_fy26_q4"]
    assert report_plain.vetoed_pairs == []


def test_finance_dedup_vetoes_distinct_numeric_fingerprints_on_identical_template() -> None:
    template = (
        "Regulatory Capital and Liquidity Adequacy Return Summary Statement for Authorized Institution. "
        "This standardized supervisory filing reports consolidated Tier 1 capital, risk weighted assets, "
        "liquidity coverage ratio, net stable funding ratio, leverage ratio, and total loan book under "
        "prudential reporting rules with standardized audit attestation and board governance signoff. "
        "Management certifies that all regulatory capital components, high quality liquid assets, "
        "stress testing buffers, counterparty credit risk weights, operational risk capital charges, "
        "and intragroup liquidity transfers have been prepared in strict accordance with banking "
        "supervisory policy manual requirements and reconciled against audited general ledger accounts. "
        "The board risk committee has reviewed all capital adequacy projections, contingency funding "
        "plans, collateral valuation haircuts, concentration limits, and internal capital adequacy "
        "assessment methodologies prior to electronic submission to the supervisory authority portal. "
        "External auditors confirmed that disclosure controls, data lineage documentation, and model "
        "validation governance remain fully compliant with prudential supervisory reporting standards. "
        "All quarterly submissions must include management signoff, reconciliation schedules, "
        "variance commentary, treasury desk liquidity coverage stress buffers, market risk capital "
        "charge breakdowns, interest rate risk in the banking book sensitivity disclosures, and "
        "leverage ratio exposure measures calculated in accordance with Basel framework guidelines. "
        "Reported Summary Figures: "
        "CET1 capital {cet1}; RWA {rwa}; CET1 ratio {cet1_ratio}; LCR {lcr}; "
        "NSFR {nsfr}; deposits {deposits}; operating profit {profit}."
    )
    bank_a = _make_doc(
        "bank_a_return",
        template.format(
            cet1="$48.2 billion",
            rwa="$330.4 billion",
            cet1_ratio="14.6%",
            lcr="176.4%",
            nsfr="142.8%",
            deposits="$512.0 billion",
            profit="$11.4 billion",
        ),
    )
    bank_b = _make_doc(
        "bank_b_return",
        template.format(
            cet1="$19.5 billion",
            rwa="$145.0 billion",
            cet1_ratio="13.4%",
            lcr="152.1%",
            nsfr="124.5%",
            deposits="$228.7 billion",
            profit="$4.2 billion",
        ),
    )
    bank_a_dup = _make_doc(
        "bank_a_return_dup",
        template.format(
            cet1="$48.2 billion",
            rwa="$330.4 billion",
            cet1_ratio="14.6%",
            lcr="176.4%",
            nsfr="142.8%",
            deposits="$512.0 billion",
            profit="$11.4 billion",
        )
        + " Duplicate export.",
    )

    dedup = MinHashDeduplicator(
        jaccard_threshold=0.75,
        num_perm=128,
        finance_aware=True,
        numeric_min_jaccard=0.50,
    )
    kept, report = dedup.deduplicate_documents([bank_a, bank_b, bank_a_dup])
    assert [d.doc_id for d in kept] == ["bank_a_return", "bank_b_return"]
    assert report.dropped_ids == ["bank_a_return_dup"]
    assert len(report.vetoed_pairs) == 1
    veto = report.vetoed_pairs[0]
    assert veto["kept_id"] == "bank_a_return"
    assert veto["candidate_id"] == "bank_b_return"
    assert veto["reason"] == "distinct_numeric_fingerprint"
    assert veto["numeric_jaccard"] < 0.50

    # With finance_aware=False, bank_b is dropped as a boilerplate template duplicate
    plain_dedup = MinHashDeduplicator(jaccard_threshold=0.75, num_perm=128, finance_aware=False)
    kept_plain, report_plain = plain_dedup.deduplicate_documents([bank_a, bank_b])
    assert [d.doc_id for d in kept_plain] == ["bank_a_return"]
    assert report_plain.dropped_ids == ["bank_b_return"]
    assert report_plain.vetoed_pairs == []


def test_finance_dedup_still_drops_non_numeric_prose_duplicates() -> None:
    prose = (
        "The audit and risk assurance committee oversees internal financial controls, external auditor "
        "independence, operational resilience testing, cybersecurity incident response readiness, "
        "and regulatory compliance reporting across all locally incorporated banking subsidiaries "
        "in accordance with board approved governance frameworks and supervisory policy expectations."
    )
    d1 = _make_doc("policy_v1", prose)
    d2 = _make_doc("policy_v2", prose + " Board approved.")
    dedup = MinHashDeduplicator(jaccard_threshold=0.80, num_perm=128, finance_aware=True)
    kept, report = dedup.deduplicate_documents([d1, d2])
    assert [d.doc_id for d in kept] == ["policy_v1"]
    assert report.dropped_ids == ["policy_v2"]
    assert report.vetoed_pairs == []
