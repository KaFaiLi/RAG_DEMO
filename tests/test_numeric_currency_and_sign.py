"""Offline unit & verifier tests for currency-code and sign-aware financial numeric verification."""

from __future__ import annotations

import pytest
from src.agent.evidence import EvidenceLedger
from src.agent.verifier import verify_response
from src.config import PROJECT_ROOT
from src.evaluation.agent_metrics import (
    evaluate_verifier_suite,
    load_verifier_cases,
    match_expected_number,
    parse_expected_number,
    score_agent_item,
)
from src.numeric import (
    _classify_currency,
    currencies_compatible,
    detect_negative_polarity,
    detect_table_currencies,
    extract_parsed_numbers,
    numbers_match,
    signs_compatible,
)
from src.schemas import AgentTrace, AnalystResponse, EvidenceItem, ExpectedNumber, GoldenQuery


def test_classify_currency_and_extract_parsed_numbers_codes() -> None:
    assert _classify_currency("US$") == "USD"
    assert _classify_currency("USD") == "USD"
    assert _classify_currency("HK$") == "HKD"
    assert _classify_currency("HKD") == "HKD"
    assert _classify_currency("S$") == "SGD"
    assert _classify_currency("SGD") == "SGD"
    assert _classify_currency("C$") == "CAD"
    assert _classify_currency("CAD") == "CAD"
    assert _classify_currency("A$") == "AUD"
    assert _classify_currency("AUD") == "AUD"
    assert _classify_currency("NT$") == "TWD"
    assert _classify_currency("TWD") == "TWD"
    assert _classify_currency("€") == "EUR"
    assert _classify_currency("EUR") == "EUR"
    assert _classify_currency("£") == "GBP"
    assert _classify_currency("GBP") == "GBP"
    assert _classify_currency("RMB") == "CNY"
    assert _classify_currency("CNY") == "CNY"
    assert _classify_currency("¥") == "JPY_OR_CNY"
    assert _classify_currency("JPY") == "JPY"
    assert _classify_currency("$") == "DOLLAR_GENERIC"
    assert _classify_currency(None, "百萬港元") == "HKD"
    assert _classify_currency(None, "美元") == "USD"
    assert _classify_currency(None, "人民幣") == "CNY"
    assert _classify_currency(None, "人民币") == "CNY"
    assert _classify_currency("$", "USD") == "USD"
    assert _classify_currency("¥", "JPY") == "JPY"

    samples = [
        ("US$59.3B", "USD", 59.3e9),
        ("USD 59.3 billion", "USD", 59.3e9),
        ("HK$120.5B", "HKD", 120.5e9),
        ("HKD 120.5 billion", "HKD", 120.5e9),
        ("120.5 billion HKD", "HKD", 120.5e9),
        ("S$12.4M", "SGD", 12.4e6),
        ("C$8.5M", "CAD", 8.5e6),
        ("A$9.2B", "AUD", 9.2e9),
        ("NT$300M", "TWD", 300e6),
        ("€40.6B", "EUR", 40.6e9),
        ("EUR 40.6 billion", "EUR", 40.6e9),
        ("£40.6B", "GBP", 40.6e9),
        ("GBP 40.6 billion", "GBP", 40.6e9),
        ("RMB 100M", "CNY", 100e6),
        ("CNY 100M", "CNY", 100e6),
        ("¥100M", "JPY_OR_CNY", 100e6),
        ("JPY 100M", "JPY", 100e6),
        ("$31.06B", "DOLLAR_GENERIC", 31.06e9),
        ("593億港元", "HKD", 59.3e9),
        ("100億元人民幣", "CNY", 10e9),
        ("59.3 billion US dollars", "USD", 59.3e9),
    ]
    for raw, exp_ccy, exp_norm in samples:
        parsed = extract_parsed_numbers(raw)
        assert len(parsed) == 1, (raw, parsed)
        assert parsed[0].currency_code == exp_ccy, raw
        assert parsed[0].unit == "currency", raw
        assert parsed[0].normalized_value == pytest.approx(exp_norm), raw

    # Calendar year before spelled-out currency stays plain non-currency integer
    year_toks = extract_parsed_numbers("Measured in constant 2025 U.S. dollars.")
    assert len(year_toks) == 1
    assert year_toks[0].unit == "none"
    assert year_toks[0].currency_code is None

    # Inline parenthetical equivalent stays positive; standalone accounting parens stay negative
    equiv = extract_parsed_numbers("FY25 revenue was $76,441 million ($76.44 billion).")
    assert len(equiv) == 2
    assert equiv[0].raw_value > 0
    assert equiv[1].raw_value > 0

    acct_loss = extract_parsed_numbers("Other income (expense), net was ($1,646M).")
    assert len(acct_loss) == 1
    assert acct_loss[0].raw_value == pytest.approx(-1646.0)
    assert acct_loss[0].currency_code == "DOLLAR_GENERIC"

    # Ranges and arithmetic subtraction stay positive on right operand
    rng = extract_parsed_numbers("Guidance range is $10B - $20B and margin 10% - 15%.")
    assert [t.raw_value for t in rng] == pytest.approx([10.0, 20.0, 10.0, 15.0])


def test_detect_table_currencies_headers_and_prose_guard() -> None:
    assert detect_table_currencies("Income Statement USD ($)") == ["USD"]
    assert detect_table_currencies("(in millions of US dollars)") == ["USD"]
    assert detect_table_currencies("(USD $ in millions)") == ["USD"]
    assert detect_table_currencies("(HK$ in millions)") == ["HKD"]
    assert detect_table_currencies("(HKD millions)") == ["HKD"]
    assert detect_table_currencies("(GBP thousands)") == ["GBP"]
    assert detect_table_currencies("(EUR billions)") == ["EUR"]
    assert detect_table_currencies("(£ in millions)") == ["GBP"]
    assert detect_table_currencies("(人民幣億元)") == ["CNY"]
    assert detect_table_currencies("(港元)") == ["HKD"]
    assert detect_table_currencies("(美元)") == ["USD"]
    assert detect_table_currencies("($ in millions)") == ["DOLLAR_GENERIC"]
    assert detect_table_currencies("Units: HK$M") == ["HKD"]
    assert detect_table_currencies("Currency: EUR") == ["EUR"]
    assert detect_table_currencies("CNY (¥)") == ["CNY"]
    assert detect_table_currencies("資產負債表 (單位：百萬港元)") == ["HKD"]

    # Ordinary prose & numeric parentheticals must not trigger false table currencies
    for prose in (
        "Microsoft Cloud revenue was US$59.3 billion in FY26 Q4.",
        "Net loss was ($12.4 billion) due to restructuring.",
        "Consolidated Income Statement (In millions, except per share data)",
        "Used by millions of developers worldwide.",
        "Operating income rose (up $5.2 million YoY).",
    ):
        assert detect_table_currencies(prose) == [], prose


def test_currencies_compatible_rules_and_table_inheritance() -> None:
    # Plain table numbers under ($ in millions) match $31.06B
    assert (
        currencies_compatible(
            "DOLLAR_GENERIC",
            None,
            evidence_table_currencies=["DOLLAR_GENERIC"],
        )
        is True
    )
    # Concrete FX mismatches fail
    assert currencies_compatible("HKD", "USD") is False
    assert currencies_compatible("EUR", "GBP") is False
    assert currencies_compatible("GBP", "DOLLAR_GENERIC") is False
    assert currencies_compatible("EUR", "DOLLAR_GENERIC") is False
    # Table-scoped concrete USD rejects HKD
    assert (
        currencies_compatible(
            "HKD",
            None,
            evidence_table_currencies=["USD"],
        )
        is False
    )
    # Table-scoped concrete USD refines generic "$" on evidence side to USD, rejecting HKD
    assert (
        currencies_compatible(
            "HKD",
            "DOLLAR_GENERIC",
            evidence_table_currencies=["USD"],
        )
        is False
    )
    # Generic dollar compatible with concrete dollars when no conflicting table currency
    assert currencies_compatible("DOLLAR_GENERIC", "USD") is True
    assert currencies_compatible("DOLLAR_GENERIC", "HKD") is True
    # JPY_OR_CNY compatible with CNY and JPY, incompatible with others
    assert currencies_compatible("CNY", "JPY_OR_CNY") is True
    assert currencies_compatible("JPY", "JPY_OR_CNY") is True
    assert currencies_compatible("JPY", "CNY") is False
    for other in ("USD", "HKD", "EUR", "GBP", "DOLLAR_GENERIC"):
        assert currencies_compatible("JPY_OR_CNY", other) is False
    # Untyped plain numbers without table currency remain compatible
    assert currencies_compatible(None, "USD") is True
    assert currencies_compatible("USD", None) is True
    assert currencies_compatible(None, None, evidence_table_currencies=["USD"]) is True
    # Multi-currency table accepts listed currencies and rejects unlisted ones
    assert currencies_compatible("EUR", None, evidence_table_currencies=["USD", "EUR"]) is True
    assert currencies_compatible("GBP", None, evidence_table_currencies=["USD", "EUR"]) is False


def test_negative_polarity_and_signs_compatible_english_and_cjk() -> None:
    def _neg_for(text: str, target_sub: str) -> bool:
        idx = text.index(target_sub)
        return detect_negative_polarity(text, idx, idx + len(target_sub))

    # True negative polarity cues (English & CJK)
    for sent, tok in (
        ("Company recorded a net loss of $1,646M in FY25.", "$1,646M"),
        ("Operating margin declined 2.5% year-over-year.", "2.5%"),
        ("Revenue decreased by 18% YoY.", "18%"),
        ("Net outflow of $5.0B occurred in Q3.", "$5.0B"),
        ("Impairment charge of $1.2B was recognized.", "$1.2B"),
        ("Goodwill write-down of $450M reduced earnings.", "$450M"),
        ("Capital depletion of 180 bps under severe stress.", "180 bps"),
        ("Liquidity shortfall of $2.0B was identified.", "$2.0B"),
        ("Margin compression of 150 bps weighed on profit.", "150 bps"),
        ("A 2.5% decline in operating margin was reported.", "2.5%"),
        ("The segment posted a $1,646M net loss.", "$1,646M"),
        ("Revenue was $90.0B, down 18% YoY.", "18%"),
        ("Q4 revenue was 18% lower than prior year.", "18%"),
        ("本季淨虧損 16.46億港元。", "16.46億港元"),
        ("营业利润率下降 2.5%。", "2.5%"),
        ("季度资金净流出 50亿元。", "50亿元"),
        ("收入減少 18%。", "18%"),
    ):
        assert _neg_for(sent, tok) is True, (sent, tok)

    # Non-negative guards: expenses, positive clauses, endpoints after "to", bipolar headers, negations
    for sent, tok in (
        ("R&D expense was $29,510M in FY24.", "$29,510M"),
        ("Operating costs were $12.3B.", "$12.3B"),
        ("Operating margin grew by 18% YoY.", "18%"),
        ("Revenue was $90.0B, down 18% YoY.", "$90.0B"),
        ("Revenue was $90.0B while operating loss was $1.6B.", "$90.0B"),
        ("Aggregate CET1 fell 2.6 percentage points to a minimum of 10.2%.", "10.2%"),
        ("Gross margin edged down one percentage point to 69%.", "69%"),
        ("Division net income (loss) was $1,646M in FY25.", "$1,646M"),
        ("Assets retained value with no loss above 5%.", "5%"),
        ("Net loss of $1.6B on revenue of $90.0B.", "$90.0B"),
    ):
        assert _neg_for(sent, tok) is False, (sent, tok)

    # signs_compatible: zero values always compatible; opposite signs fail
    pos = extract_parsed_numbers("$1,646M")[0]
    neg = extract_parsed_numbers("($1,646M)")[0]
    zero_neg = extract_parsed_numbers("-$0.00")[0]
    zero_pos = extract_parsed_numbers("$0.00")[0]
    assert signs_compatible(pos, neg, claim_neg_ctx=True) is True
    assert signs_compatible(pos, neg, claim_neg_ctx=False) is False
    assert signs_compatible(zero_neg, zero_pos) is True

    # numbers_match integration for currency & sign
    hkd_tok = extract_parsed_numbers("HK$31.06B")[0]
    usd_tbl_tok = extract_parsed_numbers("31,060")[0]
    assert (
        numbers_match(
            hkd_tok,
            usd_tbl_tok,
            evidence_table_scales=[("million", 1e6)],
            evidence_table_currencies=["USD"],
        )
        is False
    )
    usd_tok = extract_parsed_numbers("$31.06B")[0]
    assert (
        numbers_match(
            usd_tok,
            usd_tbl_tok,
            evidence_table_scales=[("million", 1e6)],
            evidence_table_currencies=["USD"],
        )
        is True
    )
    cny_tok = extract_parsed_numbers("CNY 100M")[0]
    yen_tok = extract_parsed_numbers("¥100M")[0]
    assert numbers_match(cny_tok, yen_tok) is True


def test_verifier_currency_and_sign_diagnostics_and_table_propagation() -> None:
    # 1. FX currency mismatch emits explicit "Currency mismatch" issue
    fx_ledger = EvidenceLedger()
    fx_ledger.register_custom(
        doc_id="msft",
        citation="[msft.md]",
        excerpt="Microsoft Cloud revenue was US$59.3B in FY26 Q4.",
        source_tool="search_financial_documents",
    )
    rep_fx = verify_response("Microsoft Cloud revenue was HK$59.3B [E1].", fx_ledger)
    assert rep_fx.passed is False
    assert "HK$59.3B" in rep_fx.unverified_numbers
    assert any("Currency mismatch in clause citing [E1]" in iss for iss in rep_fx.issues), (
        rep_fx.issues
    )

    # 2. Table-inherited currency mismatch (USD table vs HK$ claim)
    tbl_ledger = EvidenceLedger()
    tbl_ledger.register_custom(
        doc_id="apex",
        citation="[apex.xlsx | Sheet: Income Statement (USD $ in millions)]",
        excerpt="(USD $ in millions)\n| Line Item | FY25 |\n| Cloud Services | 31,060 |",
        source_tool="inspect_excel_sheet",
    )
    assert verify_response("Cloud Services revenue was US$31.06B [E1].", tbl_ledger).passed is True
    assert verify_response("Cloud Services revenue was $31.06B [E1].", tbl_ledger).passed is True
    rep_tbl_bad = verify_response("Cloud Services revenue was HK$31.06B [E1].", tbl_ledger)
    assert rep_tbl_bad.passed is False
    assert any("Currency mismatch" in iss for iss in rep_tbl_bad.issues), rep_tbl_bad.issues

    # 3. Markdown answer table with currency header conflicting with evidence currency
    md_bad = verify_response(
        "| Metric (HK$M) | FY25 | Source |\n|---|---|---|\n| Cloud Revenue | 59,300 | [E1] |",
        fx_ledger,
    )
    assert md_bad.passed is False
    assert any("Currency mismatch" in iss for iss in md_bad.issues), md_bad.issues

    # 4. Sign mismatch emits explicit "Sign mismatch" issue (evidence negative vs positive claim)
    sign_ledger = EvidenceLedger()
    sign_ledger.register_custom(
        doc_id="fin",
        citation="[fin.md]",
        excerpt="Other income (expense), net was ($1,646M). Operating margin declined 18%.",
        source_tool="search_financial_documents",
    )
    assert (
        verify_response(
            "Other income recorded a net loss of $1,646M and operating margin fell 18% [E1].",
            sign_ledger,
        ).passed
        is True
    )
    rep_gain = verify_response("The company reported net income of $1,646M [E1].", sign_ledger)
    assert rep_gain.passed is False
    assert any("Sign mismatch in clause citing [E1]" in iss for iss in rep_gain.issues), (
        rep_gain.issues
    )

    rep_grow = verify_response("Operating margin grew 18% [E1].", sign_ledger)
    assert rep_grow.passed is False
    assert any("Sign mismatch in clause citing [E1]" in iss for iss in rep_grow.issues), (
        rep_grow.issues
    )

    # 5. Citation misattribution respects currency across multiple evidence items
    dual_ledger = EvidenceLedger()
    dual_ledger.register_custom(
        doc_id="us_doc",
        citation="[us.md]",
        excerpt="US subsidiary revenue was US$59.3B.",
        source_tool="search_financial_documents",
    )
    dual_ledger.register_custom(
        doc_id="hk_doc",
        citation="[hk.md]",
        excerpt="HK subsidiary revenue was HK$59.3B.",
        source_tool="search_financial_documents",
    )
    rep_swap = verify_response("HK subsidiary revenue was HK$59.3B [E1].", dual_ledger)
    assert rep_swap.passed is False
    assert any("Citation misattribution" in iss and "E2" in iss for iss in rep_swap.issues), (
        rep_swap.issues
    )

    # 6. Calculator sign & currency checks
    calc_ledger = EvidenceLedger()
    calc_ledger.register_custom(
        doc_id="ops",
        citation="[ops.md]",
        excerpt="Margin changed from 41.5% to 39.0%. HK revenue changed from HK$50.0B to HK$36.3B.",
        source_tool="search_financial_documents",
    )
    calc_ledger.register_calculation(
        expression="39.0 - 41.5",
        result="-2.5",
        label="Margin change (%)",
    )
    calc_ledger.register_calculation(
        expression="50.0 - 36.3",
        result="13.7",
        label="Revenue decline (HK$B)",
    )

    assert (
        verify_response(
            "Operating margin declined 2.5% [C1] from 41.5% to 39.0% [E1].",
            calc_ledger,
        ).passed
        is True
    )
    rep_calc_sign = verify_response(
        "Operating margin grew 2.5% [C1] from 41.5% to 39.0% [E1].",
        calc_ledger,
    )
    assert rep_calc_sign.passed is False
    assert any("Sign mismatch" in iss for iss in rep_calc_sign.issues), rep_calc_sign.issues

    # Label with negative polarity + HK$ currency
    assert verify_response("HK revenue declined HK$13.7B [C2] [E1].", calc_ledger).passed is True
    rep_calc_ccy = verify_response("HK revenue declined US$13.7B [C2] [E1].", calc_ledger)
    assert rep_calc_ccy.passed is False
    assert any("Currency mismatch" in iss for iss in rep_calc_ccy.issues), rep_calc_ccy.issues

    rep_calc_label_sign = verify_response("HK revenue grew HK$13.7B [C2] [E1].", calc_ledger)
    assert rep_calc_label_sign.passed is False
    assert any("Sign mismatch" in iss for iss in rep_calc_label_sign.issues), (
        rep_calc_label_sign.issues
    )


def test_agent_metrics_expected_number_currency_code_and_sign() -> None:
    parsed_hkd = parse_expected_number("HK$120.5B")
    assert parsed_hkd.currency_code == "HKD"
    assert parsed_hkd.scale == "billion"
    assert parsed_hkd.unit == "currency"

    # Explicit ExpectedNumber.currency_code matching and rejection
    exp_usd = ExpectedNumber(value=59.3, scale="billion", unit="currency", currency_code="USD")
    assert match_expected_number(exp_usd, extract_parsed_numbers("Revenue was US$59.3B.")) is True
    assert match_expected_number(exp_usd, extract_parsed_numbers("Revenue was $59.3B.")) is True
    assert match_expected_number(exp_usd, extract_parsed_numbers("Revenue was HK$59.3B.")) is False
    assert match_expected_number(exp_usd, extract_parsed_numbers("Revenue was €59.3B.")) is False

    # Table-inherited currency in answer_text
    tbl_ans = "(HK$ in millions)\n| Deposits | 45,200 |"
    exp_hkd = ExpectedNumber(value=45.2, scale="billion", unit="currency", currency_code="hkd")
    assert (
        match_expected_number(exp_hkd, extract_parsed_numbers("Deposits reached HK$45.2B.")) is True
    )
    assert (
        match_expected_number(
            ExpectedNumber(value=45200, scale="raw", unit="currency", currency_code="HKD"),
            extract_parsed_numbers(tbl_ans),
            answer_text=tbl_ans,
        )
        is True
    )
    assert (
        match_expected_number(
            ExpectedNumber(value=45200, scale="raw", unit="currency", currency_code="USD"),
            extract_parsed_numbers(tbl_ans),
            answer_text=tbl_ans,
        )
        is False
    )

    # Sign consistency with answer_text negative polarity
    loss_ans = "Other income recorded a net loss of $1,646M [E1]."
    gain_ans = "Other income recorded net income of $1,646M [E1]."
    exp_loss = ExpectedNumber(value=-1646, scale="million", unit="currency", currency_code="USD")
    assert (
        match_expected_number(exp_loss, extract_parsed_numbers(loss_ans), answer_text=loss_ans)
        is True
    )
    assert (
        match_expected_number(exp_loss, extract_parsed_numbers(gain_ans), answer_text=gain_ans)
        is False
    )

    decline_bps_ans = "Operating margin declined 250 bps [E1]."
    expand_bps_ans = "Operating margin expanded 250 bps [E1]."
    assert (
        match_expected_number(
            "-2.5%", extract_parsed_numbers(decline_bps_ans), answer_text=decline_bps_ans
        )
        is True
    )
    assert (
        match_expected_number(
            "-2.5%", extract_parsed_numbers(expand_bps_ans), answer_text=expand_bps_ans
        )
        is False
    )

    # End-to-end score_agent_item checks currency_code and sign
    gq = GoldenQuery(
        query_id="q_ccy_sign",
        query="What were HK revenue and margin change?",
        expected_doc_ids=["hk_doc"],
        expected_numbers=[
            ExpectedNumber(value=120.5, scale="billion", unit="currency", currency_code="HKD"),
            ExpectedNumber(value=-2.5, scale="raw", unit="percent"),
        ],
    )
    ev = EvidenceItem(
        eid="E1",
        doc_id="hk_doc",
        citation="[hk_doc]",
        excerpt="HK revenue was HKD 120.5 billion; margin change was -2.5%.",
        source_tool="search_financial_documents",
    )
    good_resp = AnalystResponse(
        answer="HK revenue was HK$120.5B and margin declined 2.5% [E1].",
        citations=[ev],
        trace=AgentTrace(route="fast_rag"),
    )
    bad_resp = AnalystResponse(
        answer="HK revenue was US$120.5B and margin grew 2.5% [E1].",
        citations=[ev],
        trace=AgentTrace(route="fast_rag"),
    )
    assert score_agent_item(gq, good_resp).numeric_accuracy == pytest.approx(1.0)
    assert score_agent_item(gq, bad_resp).numeric_accuracy == pytest.approx(0.0)


def test_ci_verifier_suite_28_cases_perfect_precision_and_recall() -> None:
    cases = load_verifier_cases(PROJECT_ROOT / "data" / "eval" / "ci_verifier_cases.jsonl")
    assert len(cases) == 28
    case_ids = {c.case_id for c in cases}
    for cid in ("v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28"):
        assert cid in case_ids

    metrics = evaluate_verifier_suite(cases)
    assert metrics.total_cases == 28
    assert metrics.failed_case_ids == []
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0
