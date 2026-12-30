"""Offline unit & integration tests for P2a: scoped scale-aware verifier & implicit-math router."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from src.agent.evidence import EvidenceLedger
from src.agent.rag_agent import AgenticRAGOrchestrator
from src.agent.router import QueryComplexityRouter, extract_distinct_fiscal_periods
from src.agent.verifier import verify_response
from src.numeric import detect_table_unit_scales, extract_parsed_numbers, numbers_match
from src.pipeline import EnterpriseRAGPipeline

from tests.test_agentic_rag import (
    _make_agent_test_config,
    _ScriptedToolChatModel,
    _seed_multitenant_pipeline,
)


def test_numeric_table_unit_header_detection_and_prose_guard() -> None:
    # Explicit financial table unit headers must be detected
    assert detect_table_unit_scales("Consolidated Income Statement (In millions)") == [
        ("million", 1e6)
    ]
    assert detect_table_unit_scales("(in millions, except per share amounts)") == [("million", 1e6)]
    assert detect_table_unit_scales("Balance Sheet ($ in billions)") == [("billion", 1e9)]
    assert detect_table_unit_scales("Monetary Base (HK$ million)") == [("million", 1e6)]
    assert detect_table_unit_scales("Exchange Fund (HK$'000)") == [("thousand", 1e3)]
    assert detect_table_unit_scales("| Metric | Value ($000s) |") == [("thousand", 1e3)]
    assert detect_table_unit_scales("Units: $B") == [("billion", 1e9)]
    assert detect_table_unit_scales("All dollar amounts in thousands.") == [("thousand", 1e3)]
    assert detect_table_unit_scales("資產負債表 (單位：百萬港元)") == [("million", 1e6)]
    assert detect_table_unit_scales("財務摘要 (億元)") == [("hundred_million", 1e8)]

    # Narrative prose and parenthetical dollar figures must NOT trigger false table scales
    for prose in (
        "Microsoft Cloud revenue was $59.3 billion in FY26 Q4.",
        "Net loss was ($12.4 billion) due to restructuring.",
        "Used by millions of developers worldwide.",
        "In millions of households, adoption increased rapidly.",
        "Operating income rose (up $5.2 million YoY).",
    ):
        assert detect_table_unit_scales(prose) == [], prose


def test_verifier_scale_unit_grounding_and_table_header_conversions() -> None:
    # 1. Prose evidence without table unit header: strict scale & unit enforcement
    prose_ledger = EvidenceLedger()
    prose_ledger.register_custom(
        doc_id="msft_q4",
        citation="[msft_q4.docx | FY26 Q4]",
        excerpt="Microsoft Cloud revenue was $59.3 billion in FY26 Q4, with credit spread at 250 bps.",
        source_tool="search_financial_documents",
    )

    for valid_ans in (
        "Microsoft Cloud revenue was $59.3 billion [E1].",
        "Microsoft Cloud revenue reached $59,300 million [E1].",
        "Microsoft Cloud revenue reached $59.3B [E1].",
        "營收達 $593億 [E1]。",
        "Credit spread stood at 2.5% [E1].",
    ):
        rep = verify_response(valid_ans, prose_ledger)
        assert rep.passed is True, (valid_ans, rep.issues)

    for wrong_ans, expected_tok in (
        ("Microsoft Cloud revenue was $59.3 million [E1].", "$59.3 million"),
        ("Microsoft Cloud margin was 59.3% [E1].", "59.3%"),
        ("Microsoft Cloud revenue was $59.3 [E1].", "$59.3"),
    ):
        rep = verify_response(wrong_ans, prose_ledger)
        assert rep.passed is False, wrong_ans
        assert expected_tok in rep.unverified_numbers
        assert any("Scale/unit mismatch" in iss for iss in rep.issues), rep.issues

    # 2. SEC 10-K table with (In millions, except per share data)
    table_ledger = EvidenceLedger()
    table_ledger.register_custom(
        doc_id="msft_10k",
        citation="[msft_10k.xlsx | Sheet: Income Statement]",
        excerpt=(
            "Consolidated Statements of Income (In millions, except per share data)\n"
            "| Line Item | FY25 | FY26 |\n"
            "| Total Revenue | 76,441 | 90,000 |\n"
            "| Microsoft Cloud | 46,700 | 59,300 |\n"
            "| Diluted EPS | $2.95 | $3.46 |"
        ),
        source_tool="inspect_excel_sheet",
    )

    ok_table = verify_response(
        "FY25 revenue was $76,441 million ($76.44 billion), FY26 Cloud was $59.3 billion, "
        "and diluted EPS was $3.46 [E1].",
        table_ledger,
    )
    assert ok_table.passed is True, ok_table.issues

    wrong_table_scale = verify_response(
        "FY26 Cloud revenue was $59,300 billion [E1].",
        table_ledger,
    )
    assert wrong_table_scale.passed is False
    assert "$59,300 billion" in wrong_table_scale.unverified_numbers
    assert any("Scale/unit mismatch" in iss for iss in wrong_table_scale.issues)

    wrong_table_million = verify_response(
        "FY26 Cloud revenue was $59.3 million [E1].",
        table_ledger,
    )
    assert wrong_table_million.passed is False
    assert "$59.3 million" in wrong_table_million.unverified_numbers

    # 3. HKMA table with (HK$'000)
    hkma_ledger = EvidenceLedger()
    hkma_ledger.register_custom(
        doc_id="hkma_msb",
        citation="[hkma_msb.xlsx | Sheet: Monetary Base]",
        excerpt="Hong Kong Monetary Base (HK$'000)\n| EFBN | 1,250,000 |",
        source_tool="inspect_excel_sheet",
    )
    assert verify_response("EFBN totaled HK$1.25 billion [E1].", hkma_ledger).passed is True
    assert verify_response("EFBN totaled HK$1,250 million [E1].", hkma_ledger).passed is True
    bad_hkma = verify_response("EFBN totaled HK$1,250 billion [E1].", hkma_ledger)
    assert bad_hkma.passed is False
    assert "HK$1,250 billion" in bad_hkma.unverified_numbers


def test_verifier_sentence_and_clause_scoped_citation_attribution() -> None:
    ledger = EvidenceLedger()
    ledger.register_custom(
        doc_id="msft_fy26",
        citation="[msft_fy26.docx | FY26 Q4]",
        excerpt="Microsoft FY26 Q4 total revenue was $90.0 billion.",
        source_tool="search_financial_documents",
    )
    ledger.register_custom(
        doc_id="msft_fy25",
        citation="[msft_fy25.docx | FY25 Q4]",
        excerpt="Microsoft FY25 Q4 total revenue was $76.3 billion.",
        source_tool="search_financial_documents",
    )

    # 1. Correctly attributed across two sentences -> PASS
    good_two = verify_response(
        "Microsoft FY26 Q4 revenue reached $90.0 billion [E1]. "
        "In the prior year period, FY25 Q4 revenue was $76.3 billion [E2].",
        ledger,
    )
    assert good_two.passed is True, good_two.issues

    # 2. Swapped attribution across two sentences -> FAIL with actionable misattribution issue
    swapped_two = verify_response(
        "Microsoft FY26 Q4 revenue reached $76.3 billion [E1]. "
        "In the prior year period, FY25 Q4 revenue was $90.0 billion [E2].",
        ledger,
    )
    assert swapped_two.passed is False
    assert "$76.3 billion" in swapped_two.unverified_numbers
    assert "$90.0 billion" in swapped_two.unverified_numbers
    assert any("Citation misattribution" in iss and "E2" in iss for iss in swapped_two.issues)
    assert any("Citation misattribution" in iss and "E1" in iss for iss in swapped_two.issues)

    # 3. Single sentence with two clauses — correctly attributed vs swapped
    good_inline = verify_response(
        "Microsoft FY26 revenue was $90.0 billion [E1], whereas FY25 revenue was $76.3 billion [E2].",
        ledger,
    )
    assert good_inline.passed is True, good_inline.issues

    swapped_inline = verify_response(
        "Microsoft FY26 revenue was $76.3 billion [E1], whereas FY25 revenue was $90.0 billion [E2].",
        ledger,
    )
    assert swapped_inline.passed is False
    assert any("Citation misattribution" in iss for iss in swapped_inline.issues)

    # 4. Lead-in citation style — correctly attributed vs swapped
    good_lead = verify_response(
        "Per [E1], FY26 revenue was $90.0 billion, while per [E2], FY25 revenue was $76.3 billion.",
        ledger,
    )
    assert good_lead.passed is True, good_lead.issues

    swapped_lead = verify_response(
        "Per [E1], FY26 revenue was $76.3 billion, while per [E2], FY25 revenue was $90.0 billion.",
        ledger,
    )
    assert swapped_lead.passed is False
    assert any("Citation misattribution" in iss for iss in swapped_lead.issues)

    # 5. Markdown table in answer with per-cell citations & unit header ($M)
    good_md_table = verify_response(
        "| Metric ($M) | FY25 | FY26 |\n"
        "| --- | --- | --- |\n"
        "| Revenue | 76,300 [E2] | 90,000 [E1] |",
        ledger,
    )
    assert good_md_table.passed is True, good_md_table.issues

    swapped_md_table = verify_response(
        "| Metric ($M) | FY25 | FY26 |\n"
        "| --- | --- | --- |\n"
        "| Revenue | 76,300 [E1] | 90,000 [E2] |",
        ledger,
    )
    assert swapped_md_table.passed is False
    assert any("Citation misattribution" in iss for iss in swapped_md_table.issues)


def test_verifier_financial_segmentation_abbreviations_and_bullet_inheritance() -> None:
    ledger = EvidenceLedger()
    ledger.register_custom(
        doc_id="msft_10k",
        citation="[msft_10k.docx | FY26 Q4]",
        excerpt="Microsoft Corp. reported U.S. GAAP revenue of $59.3 billion in FY26 Q4.",
        source_tool="search_financial_documents",
    )
    ledger.register_calculation(
        expression="59.3 / 90.0 * 100",
        result="65.888889",
        label="Cloud share",
    )

    # Abbreviations (vs., Inc., Corp., Ltd., U.S., No. 1, e.g., i.e.), decimals, identifiers
    tricky = verify_response(
        "Per Form 10-K Note 14 (Item 7, Pillar 2, July 29, 2026), Microsoft Corp. "
        "(vs. Acme Inc. and Beta Ltd., e.g., U.S. No. 1 cloud vendor, i.e., hyperscaler) "
        "posted $59.3 billion [E1], representing 65.89% of total [C1].",
        ledger,
    )
    assert tricky.passed is True, tricky.issues

    # Multi-sentence bullet where citation sits at end of bullet (FastCitedSynthesizer format)
    bullet_ans = (
        "Grounded findings:\n"
        "- Microsoft Corp. reported $59.3 billion in U.S. GAAP revenue. "
        "Management highlighted strong enterprise momentum. [E1]"
    )
    assert verify_response(bullet_ans, ledger).passed is True

    # Multi-sentence lead-in paragraph where citation sits in sentence 1
    lead_para = (
        "As noted in [E1], Microsoft Corp. delivered strong quarterly results. "
        "Segment revenue reached $59.3 billion."
    )
    assert verify_response(lead_para, ledger).passed is True

    # Period followed immediately by trailing [E1] citation
    after_period = "Microsoft Cloud revenue was $59.3 billion. [E1] Share reached 65.9%. [C1]"
    assert verify_response(after_period, ledger).passed is True

    # CJK sentence segmentation
    cjk_ans = "微软云营收达到 $593億 [E1]。占总营收比重为 65.9% [C1]。"
    assert verify_response(cjk_ans, ledger).passed is True


def test_verifier_calculator_grounding_ratio_bps_and_label_scales() -> None:
    ledger = EvidenceLedger()
    ledger.register_custom(
        doc_id="msft_q4",
        citation="[msft_q4.docx | FY26 Q4]",
        excerpt="Revenue was $90.0 billion and Cloud revenue was $59.3 billion. Margin rose from 9.5% to 12.1%.",
        source_tool="search_financial_documents",
    )
    # C1: raw ratio (0.6589 -> grounds 65.9%)
    ledger.register_calculation(expression="59.3 / 90.0", result="0.658889", label="Cloud share")
    # C2: unitless percentage-point delta (2.6 -> grounds 2.6 percentage points AND 260 bps)
    ledger.register_calculation(expression="12.1 - 9.5", result="2.6", label="Margin change")
    # C3: explicit bps label (250 -> grounds 250 bps AND 2.5%, rejects $250 billion)
    ledger.register_calculation(expression="2.5 * 100", result="250", label="Credit spread (bps)")
    # C4: explicit currency/scale label (13.7 in $B -> grounds $13.7B and $13,700M, rejects $13.7M & 13.7%)
    ledger.register_calculation(expression="90.0 - 76.3", result="13.7", label="Revenue delta ($B)")

    assert (
        verify_response(
            "Cloud represented 65.9% of revenue [C1] based on $59.3B of $90.0B [E1].",
            ledger,
        ).passed
        is True
    )
    assert (
        verify_response(
            "Operating margin expanded by 2.6 percentage points (260 bps) [C2] from 9.5% to 12.1% [E1].",
            ledger,
        ).passed
        is True
    )
    assert (
        verify_response(
            "Credit spread was 250 bps (2.5%) [C3], while revenue rose $13.7 billion ($13,700 million) [C4] [E1].",
            ledger,
        ).passed
        is True
    )

    # Wrong unit against bps-labeled [C3]
    bad_bps = verify_response("Credit spread was $250 billion [C3] [E1].", ledger)
    assert bad_bps.passed is False
    assert "$250 billion" in bad_bps.unverified_numbers

    # Wrong scale & wrong unit against ($B)-labeled [C4]
    bad_scale_calc = verify_response("Revenue increased by $13.7 million [C4] [E1].", ledger)
    assert bad_scale_calc.passed is False
    assert "$13.7 million" in bad_scale_calc.unverified_numbers
    assert any("Scale/unit mismatch" in iss for iss in bad_scale_calc.issues)

    bad_pct_calc = verify_response("Revenue increased by 13.7% [C4] [E1].", ledger)
    assert bad_pct_calc.passed is False
    assert "13.7%" in bad_pct_calc.unverified_numbers


def test_orchestrator_repair_loop_catches_and_fixes_scale_mismatch(tmp_path: Path) -> None:
    pipeline = _seed_multitenant_pipeline(tmp_path, max_repair_attempts=1)
    try:
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_financial_documents",
                        "args": {"query": "Microsoft FY26 Q4 revenue"},
                        "id": "call_scale_1",
                    }
                ],
            ),
            # Draft emits wrong scale ($90.0 million instead of $90.0 billion)
            AIMessage(content="Microsoft FY26 Q4 revenue reached $90.0 million [E1]."),
            # Repair pass fixes scale to $90.0 billion
            AIMessage(content="Microsoft FY26 Q4 revenue reached $90.0 billion [E1]."),
        ]
        pipeline.chat_llm = _ScriptedToolChatModel(script=script)
        orchestrator = AgenticRAGOrchestrator(pipeline)
        orchestrator.is_mock = False

        resp = orchestrator.run("Verify Microsoft FY26 Q4 revenue scale", mode_override="agentic")
        assert resp.trace.repair_attempts == 1
        assert resp.verification.passed is True
        assert "$90.0 billion" in resp.answer
    finally:
        pipeline.close()


@pytest.mark.parametrize(
    ("query", "expected_route"),
    [
        # Terse implicit-math queries -> agentic
        ("What share of Microsoft FY26 Q4 revenue came from Microsoft Cloud?", "agentic"),
        ("What percentage of Hong Kong Monetary Base is EFBN?", "agentic"),
        ("What is the spread between Tier 1 and CET1 capital?", "agentic"),
        ("What portion of revenue came from Azure?", "agentic"),
        ("What proportion of assets are HQLA?", "agentic"),
        ("Contribution of Cloud to Microsoft total revenue", "agentic"),
        ("What is Microsoft's revenue multiple?", "agentic"),
        ("Microsoft FY26 Q4 revenue per-share", "agentic"),
        ("What was the delta in Microsoft operating margin?", "agentic"),
        ("Microsoft revenue change from FY25 to FY26", "agentic"),
        ("微软FY26 Q4云业务收入占比是多少？", "agentic"),
        # Multi-period queries -> agentic
        ("Microsoft FY25 and FY26 Q4 cloud margin", "agentic"),
        ("Microsoft Q3 and Q4 FY26 cloud revenue", "agentic"),
        ("HKMA exchange fund balance in 2024 and 2025", "agentic"),
        ("Revenue in H1 2025 and H2 2025", "agentic"),
        ("June 2025 and June 2026 banking conditions", "agentic"),
        ("Microsoft FY1999 and FY2000 revenue", "agentic"),
        ("2025年和2026年营收", "agentic"),
        # Genuine single-fact lookups -> MUST remain fast_rag
        ("What was Microsoft FY26 Q4 total revenue?", "fast_rag"),
        ("What was Microsoft Q4 FY26 revenue?", "fast_rag"),
        ("What was Microsoft FY26 Q4 diluted earnings per share?", "fast_rag"),
        ("Summarize HKMA SPM OR-2 operational resilience tolerance", "fast_rag"),
        ("HKMA Banking Ordinance 1995 compliance in 2026", "fast_rag"),
        ("What was HKMA Exchange Fund balance in FY2025/26?", "fast_rag"),
        ("Federal Reserve Supervision and Regulation Report June 2026", "fast_rag"),
        ("Federal Reserve 2026 DFAST CET1 capital ratio", "fast_rag"),
        ("Microsoft FY26 share buyback authorization", "fast_rag"),
    ],
)
def test_router_implicit_math_and_multi_period_routing(
    tmp_path: Path,
    query: str,
    expected_route: str,
) -> None:
    cfg = _make_agent_test_config(tmp_path)
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=False)
    try:
        router = QueryComplexityRouter(cfg, entity_registry=pipeline.entity_registry, is_mock=True)
        decision = router.route(query)
        assert decision.route == expected_route, (query, decision)
    finally:
        pipeline.close()


def test_extract_distinct_fiscal_periods_normalization_and_statute_guard() -> None:
    assert extract_distinct_fiscal_periods("Microsoft FY26 Q4 revenue") == {"2026-Q4"}
    assert extract_distinct_fiscal_periods("Microsoft Q4 FY2026 revenue") == {"2026-Q4"}
    assert extract_distinct_fiscal_periods("In 2026, Microsoft FY26 Q4 revenue") == {"2026-Q4"}
    assert extract_distinct_fiscal_periods("HKMA Exchange Fund FY2025/26") == {"2025/26"}
    assert extract_distinct_fiscal_periods("Banking Ordinance 1995 compliance in 2026") == {"2026"}
    assert extract_distinct_fiscal_periods("Microsoft FY25 and FY26 Q4 margin") == {
        "2025",
        "2026-Q4",
    }
    assert extract_distinct_fiscal_periods("Microsoft FY1999 and FY2000 revenue") == {
        "1999",
        "2000",
    }


def test_numbers_match_direct_unit_and_scale_invariants() -> None:
    c_bill = extract_parsed_numbers("$59.3 billion")[0]
    c_mill = extract_parsed_numbers("$59.3 million")[0]
    e_tbl = extract_parsed_numbers("59,300")[0]
    assert numbers_match(c_bill, e_tbl, evidence_table_scales=[("million", 1e6)]) is True
    assert numbers_match(c_mill, e_tbl, evidence_table_scales=[("million", 1e6)]) is False
    assert c_bill.normalized_value == pytest.approx(59.3e9)
