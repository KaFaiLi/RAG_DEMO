"""Download real public finance, business & regulatory documents organized by file type.

Directory layout created under ``data/raw/``:
- ``data/raw/xlsx/`` (20 files): Human-readable multi-tab SEC Form 10-K financial workbooks,
  Bank of England PRA Basel 3.1 disclosure templates, BIS Basel III monitoring checks,
  and HM Treasury structured assurance/sanctions datasets.
- ``data/raw/pptx/`` (18 files): U.S. FDIC Money Smart for Small Business training slide decks
  (rich mix of editable text + embedded images on slides) + Microsoft IR earnings decks.
- ``data/raw/docx/`` (18 files): UK HM Treasury OFSI financial sanctions compliance forms &
  governance frameworks (text + tables + embedded images) + Microsoft IR press releases/transcripts.
- ``data/raw/pdf/``  (18 files): Federal Reserve Financial Stability, Supervision & Regulation,
  DFAST Stress Test, and Monetary Policy regulatory reports (text + tables + embedded charts)
  + Apple Consolidated Financial Statements & Berkshire Hathaway letters.
- ``data/raw/msg/``  (18 files): Real binary Outlook OLE2 .msg files with HTML/RTF bodies,
  embedded CID images, Unicode headers, and nested PDF/TXT/MSG attachments.
- ``data/raw/png/``  (18 files): World Bank / IMF / OECD / Our World in Data macroeconomic
  and financial charts.

All downloaded files are verified by magic bytes + SHA-256 and recorded in
``data/raw/manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"


@dataclass(frozen=True)
class CorpusItem:
    filename: str
    url: str
    file_format: str
    category: str
    company: str
    doc_type: str
    doc_date: str
    description: str
    headers: dict[str, str] | None = None
    required: bool = True

    @property
    def relative_path(self) -> str:
        return f"{self.file_format}/{self.filename}"


SEC_HEADERS = {"User-Agent": "EnterpriseFinanceRAGDemo/1.0 (research-demo@example.com)"}
WEB_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

CORPUS_ITEMS: list[CorpusItem] = [
    # ==========================================================================
    # 1. XLSX (20 files): Human-readable multi-tab 10-Ks & structured regulatory workbooks
    # ==========================================================================
    CorpusItem(
        filename="sec_msft_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="Microsoft",
        doc_type="10k_financials",
        doc_date="2024-07-30",
        description="SEC EDGAR Microsoft FY24 Form 10-K multi-tab human-readable financial statements workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_aapl_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="Apple",
        doc_type="10k_financials",
        doc_date="2024-11-01",
        description="SEC EDGAR Apple FY24 Form 10-K multi-tab human-readable financial statements workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_blk_fy23_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/1364742/000095017024019271/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="BlackRock",
        doc_type="10k_financials",
        doc_date="2024-02-23",
        description="SEC EDGAR BlackRock Form 10-K multi-tab asset management financial workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_brk_fy23_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/1067983/000095017024019719/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="Berkshire Hathaway",
        doc_type="10k_financials",
        doc_date="2024-02-26",
        description="SEC EDGAR Berkshire Hathaway Form 10-K multi-tab insurance & holding financial workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_visa_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/1403161/000140316124000058/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="Visa",
        doc_type="10k_financials",
        doc_date="2024-11-13",
        description="SEC EDGAR Visa FY24 Form 10-K multi-tab payments network financial workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_ma_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/1141391/000114139125000011/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="Mastercard",
        doc_type="10k_financials",
        doc_date="2025-02-12",
        description="SEC EDGAR Mastercard FY24 Form 10-K multi-tab payments network financial workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_axp_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/4962/000000496225000016/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="American Express",
        doc_type="10k_financials",
        doc_date="2025-02-07",
        description="SEC EDGAR American Express FY24 Form 10-K multi-tab credit/banking financial workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_schw_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/316709/000031670925000010/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="Charles Schwab",
        doc_type="10k_financials",
        doc_date="2025-02-26",
        description="SEC EDGAR Charles Schwab FY24 Form 10-K multi-tab brokerage & banking workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_spgi_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/64040/000006404025000052/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="S&P Global",
        doc_type="10k_financials",
        doc_date="2025-02-11",
        description="SEC EDGAR S&P Global FY24 Form 10-K multi-tab ratings & market intelligence workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="sec_mco_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/1059556/000105955625000025/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="Moody's",
        doc_type="10k_financials",
        doc_date="2025-02-14",
        description="SEC EDGAR Moody's FY24 Form 10-K multi-tab credit ratings & analytics workbook.",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="boe_basel31_annex1_output_floor_capital_templates.xlsx",
        url="https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/regulatory-reporting/banking/2026/january/annex-i-output-floor-and-capital-summaries-disclosure-templates.xlsx",
        file_format="xlsx",
        category="regulatory_multitab_template",
        company="Bank of England PRA",
        doc_type="regulatory_reporting_template",
        doc_date="2026-01-15",
        description="Bank of England PRA Basel 3.1 Annex I multi-tab Output Floor & Capital Summaries disclosure template.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="boe_basel31_annex19_credit_risk_sa_templates.xlsx",
        url="https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/regulatory-reporting/banking/2026/january/annex-xix-credit-risk-sa-disclosure-templates.xlsx",
        file_format="xlsx",
        category="regulatory_multitab_template",
        company="Bank of England PRA",
        doc_type="regulatory_reporting_template",
        doc_date="2026-01-15",
        description="Bank of England PRA Basel 3.1 Annex XIX Credit Risk Standardized Approach multi-tab template.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="boe_basel31_annex21_credit_risk_irb_templates.xlsx",
        url="https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/regulatory-reporting/banking/2026/january/annex-xxi-credit-risk-irb-disclosure-templates.xlsx",
        file_format="xlsx",
        category="regulatory_multitab_template",
        company="Bank of England PRA",
        doc_type="regulatory_reporting_template",
        doc_date="2026-01-15",
        description="Bank of England PRA Basel 3.1 Annex XXI Credit Risk Internal Ratings-Based (IRB) disclosure template.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="boe_basel31_annex29_market_risk_templates.xlsx",
        url="https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/regulatory-reporting/banking/2026/january/annex-xxix-market-risk-disclosure-templates.xlsx",
        file_format="xlsx",
        category="regulatory_multitab_template",
        company="Bank of England PRA",
        doc_type="regulatory_reporting_template",
        doc_date="2026-01-15",
        description="Bank of England PRA Basel 3.1 Annex XXIX Market Risk Pillar 3 disclosure template.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="boe_branch_returns_template_mar2026.xlsx",
        url="https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/regulatory-reporting/banking/2026/february/branchreturnstemplatev12march2026.xlsx",
        file_format="xlsx",
        category="regulatory_multitab_template",
        company="Bank of England PRA",
        doc_type="regulatory_reporting_template",
        doc_date="2026-02-20",
        description="Bank of England PRA international bank branch supervisory return multi-tab template (v12).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="boe_branch_return_validations_mar2026.xlsx",
        url="https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/regulatory-reporting/banking/2026/february/branch-return-validations-march-2026.xlsx",
        file_format="xlsx",
        category="regulatory_structured_dataset",
        company="Bank of England PRA",
        doc_type="regulatory_validation_dataset",
        doc_date="2026-02-20",
        description="Structured regulatory validation rules dataset for Bank of England PRA branch returns.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="bis_basel3_monitoring_validation_checks.xlsx",
        url="https://www.bis.org/pages/basel-iii-monitoring-and-qis/biiiimplmonichecks-55.xlsx",
        file_format="xlsx",
        category="regulatory_structured_dataset",
        company="BIS Basel Committee",
        doc_type="regulatory_validation_dataset",
        doc_date="2025-09-01",
        description="Official BIS BCBS structured Basel III monitoring QIS validation checks dataset.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_reporting_frozen_assets_template.xlsx",
        url="https://assets.publishing.service.gov.uk/media/6878a4b1a52cca025ef5bd6f/Reporting_Frozen_Assets_Excel.xlsx",
        file_format="xlsx",
        category="regulatory_structured_dataset",
        company="HM Treasury OFSI",
        doc_type="regulatory_reporting_template",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI structured Excel reporting dataset template for frozen assets.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_central_gov_assurance_directory_2026.xlsx",
        url="https://assets.publishing.service.gov.uk/media/6afd76d360771543f4a44e50/Central_Government_s_Assurance_Directory_-_Autumn_26.xlsx",
        file_format="xlsx",
        category="regulatory_structured_dataset",
        company="HM Treasury",
        doc_type="regulatory_validation_dataset",
        doc_date="2026-10-01",
        description="UK HM Treasury structured Central Government Assurance Directory dataset (Autumn 2026).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_giaa_audit_risk_assurance_committee_tool.xlsx",
        url="https://assets.publishing.service.gov.uk/media/68aeed573a052c9c504c8e90/GIAA_ARAC_tool_-_August_25.xlsx",
        file_format="xlsx",
        category="regulatory_multitab_template",
        company="HM Treasury",
        doc_type="regulatory_reporting_template",
        doc_date="2025-08-27",
        description="UK GIAA multi-tab Audit & Risk Assurance Committee governance self-assessment workbook.",
        headers=WEB_HEADERS,
    ),
    # ==========================================================================
    # 2. PPTX (18 files): FDIC regulatory text+image decks (14) + MSFT IR decks (4)
    # ==========================================================================
    CorpusItem(
        filename="fdic_mssb_m01_is_owning_a_business_good_fit.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m1-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart for Small Business Module 1 deck (mix of text + embedded images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m02_planning_for_a_healthy_business.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m2-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart for Small Business Module 2 deck (text + embedded images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m03_organization_types.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m3-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart for Small Business Module 3: Legal & Organizational Structures (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m04_banking_services.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m4-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 4: Banking Products, Services & Deposit Insurance (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m05_financial_management.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m5-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 5: Business Financial Management & Ratios (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m06_recordkeeping.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m6-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 6: Accounting & Regulatory Recordkeeping (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m07_budgeting_financial_statements.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m7-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 7: Budgeting & Financial Statements (46 slides, text + 30 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m08_credit_reporting.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m8-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 8: Business Credit Reporting & Scoring (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m09_risk_management.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m9-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 9: Enterprise Risk Management & Mitigation (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m10_insurance.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m10-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 10: Commercial Insurance & Liability Controls (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m11_tax_planning_reporting.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m11-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 11: Tax Planning & Regulatory Reporting (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m12_managing_cash_flow.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m12-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 12: Liquidity & Managing Cash Flow (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m13_selling_a_business.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m13-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 13: Valuation & Selling a Small Business (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fdic_mssb_m14_succession_planning.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m14-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 14: Governance & Succession Planning (text + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy26_q4_slides.pptx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/SlidesFY26Q4.pptx",
        file_format="pptx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_presentation",
        doc_date="2026-07-29",
        description="Microsoft FY26 Q4 official earnings call slide deck (full-slide visual charts for Vision LLM).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy26_q1_slides.pptx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/SlidesFY26Q1.pptx",
        file_format="pptx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_presentation",
        doc_date="2025-10-29",
        description="Microsoft FY26 Q1 official earnings call slide deck.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy25_q3_slides.pptx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/SlidesFY25Q3.pptx",
        file_format="pptx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_presentation",
        doc_date="2025-04-30",
        description="Microsoft FY25 Q3 official earnings call slide deck.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy25_q2_slides.pptx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/SlidesFY25Q2.pptx",
        file_format="pptx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_presentation",
        doc_date="2025-01-29",
        description="Microsoft FY25 Q2 official earnings call slide deck.",
        headers=WEB_HEADERS,
    ),
    # ==========================================================================
    # 3. DOCX (18 files): HM Treasury OFSI regulatory compliance w/ images (10) + MSFT IR (8)
    # ==========================================================================
    CorpusItem(
        filename="hmt_ofsi_financial_sanctions_suspected_breach_form.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d18d760bf6cedaf5bdec/FS_Suspected_breach_form.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Financial Sanctions Suspected Breach Reporting Form (text + tables + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_licence_application_form.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d309760bf6cedaf5bdf2/Licence-Application.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Financial Sanctions Licence Application Form (text + tables + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_report_frozen_asset_form.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d353a52cca025ef5bde0/Report_frozen_asset.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Frozen Asset Compliance Reporting Form (text + tables + images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_designated_person_reporting.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d29e0263c35f52e4dd49/Designated_Person_reporting_requirement.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Designated Person Reporting Requirement form & regulatory guidance.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_immobilised_asset_report.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d2be7ea20916863638d1/Immobilised_Asset_Report.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Immobilised Sovereign/Central Bank Asset Reporting Form.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_oil_price_cap_breach_form.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d3202bad77c3dae4dd4e/OPC_breach_form.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Oil Price Cap (OPC) Suspected Breach Reporting Form.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_counter_terrorism_breach_form.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d27d2bad77c3dae4dd4a/Counter-terrorism_suspected_breach_reporting_form.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Counter-Terrorism Financial Sanctions Breach Reporting Form.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_exception_credits_frozen_accounts.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d258f5eb08157f3638c4/Complying_with_the_exception-Credits_to_and_transfers_out_of_frozen_accounts_and_relevant_accounts.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Exception Compliance Form: Credits & Transfers of Frozen Accounts.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_framework_central_government_companies.docx",
        url="https://assets.publishing.service.gov.uk/media/62de78b08fa8f564a4e07c98/Template_framework_document_-_Central_government_companies.docx",
        file_format="docx",
        category="regulatory_governance",
        company="HM Treasury",
        doc_type="regulatory_framework",
        doc_date="2022-07-25",
        description="UK HM Treasury Governance & Financial Controls Framework for Central Government Companies.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_framework_public_corporations.docx",
        url="https://assets.publishing.service.gov.uk/media/62de78dcd3bf7f2d7be17c9a/Template_Framework_Document_-_Public_Corporations.docx",
        file_format="docx",
        category="regulatory_governance",
        company="HM Treasury",
        doc_type="regulatory_framework",
        doc_date="2022-07-25",
        description="UK HM Treasury Financial Governance & Risk Framework Document for Public Corporations.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy26_q4_press_release.docx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/PressReleaseFY26Q4.docx",
        file_format="docx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_press_release",
        doc_date="2026-07-29",
        description="Microsoft FY26 Q4 earnings press release in Word format with GAAP/non-GAAP tables.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy26_q4_transcript.docx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/TranscriptFY26Q4.docx",
        file_format="docx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_transcript",
        doc_date="2026-07-29",
        description="Microsoft FY26 Q4 earnings call prepared remarks and analyst Q&A transcript.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy26_q1_press_release.docx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/PressReleaseFY26Q1.docx",
        file_format="docx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_press_release",
        doc_date="2025-10-29",
        description="Microsoft FY26 Q1 earnings press release.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy26_q1_transcript.docx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/TranscriptFY26Q1.docx",
        file_format="docx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_transcript",
        doc_date="2025-10-29",
        description="Microsoft FY26 Q1 earnings call transcript.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy25_q3_press_release.docx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/PressReleaseFY25Q3.docx",
        file_format="docx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_press_release",
        doc_date="2025-04-30",
        description="Microsoft FY25 Q3 earnings press release.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy25_q3_transcript.docx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/TranscriptFY25Q3.docx",
        file_format="docx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_transcript",
        doc_date="2025-04-30",
        description="Microsoft FY25 Q3 earnings call transcript.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy25_q2_press_release.docx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/PressReleaseFY25Q2.docx",
        file_format="docx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_press_release",
        doc_date="2025-01-29",
        description="Microsoft FY25 Q2 earnings press release.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msft_fy24_q4_press_release.docx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/PressReleaseFY24Q4.docx",
        file_format="docx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_press_release",
        doc_date="2024-07-30",
        description="Microsoft FY24 Q4 earnings press release.",
        headers=WEB_HEADERS,
    ),
    # ==========================================================================
    # 4. PDF (18 files): Federal Reserve regulatory reports (15) + Corporate financial PDFs (3)
    # ==========================================================================
    CorpusItem(
        filename="fed_financial_stability_report_2026_11.pdf",
        url="https://www.federalreserve.gov/publications/files/financial-stability-report-20261113.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="financial_stability_report",
        doc_date="2026-11-13",
        description="Federal Reserve November 2026 Financial Stability Report (text + tables + embedded charts).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_financial_stability_report_2026_05.pdf",
        url="https://www.federalreserve.gov/publications/files/financial-stability-report-20260508.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="financial_stability_report",
        doc_date="2026-05-08",
        description="Federal Reserve May 2026 Financial Stability Report (text + tables + embedded charts).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_financial_stability_report_2025_11.pdf",
        url="https://www.federalreserve.gov/publications/files/financial-stability-report-20251107.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="financial_stability_report",
        doc_date="2025-11-07",
        description="Federal Reserve November 2025 Financial Stability Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_financial_stability_report_2025_04.pdf",
        url="https://www.federalreserve.gov/publications/files/financial-stability-report-20250425.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="financial_stability_report",
        doc_date="2025-04-25",
        description="Federal Reserve April 2025 Financial Stability Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_financial_stability_report_2024_11.pdf",
        url="https://www.federalreserve.gov/publications/files/financial-stability-report-20241122.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="financial_stability_report",
        doc_date="2024-11-22",
        description="Federal Reserve November 2024 Financial Stability Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_financial_stability_report_2024_04.pdf",
        url="https://www.federalreserve.gov/publications/files/financial-stability-report-20240419.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="financial_stability_report",
        doc_date="2024-04-19",
        description="Federal Reserve April 2024 Financial Stability Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervision_and_regulation_report_2026_06.pdf",
        url="https://www.federalreserve.gov/publications/files/202606-supervision-and-regulation-report.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="supervision_regulation_report",
        doc_date="2026-06-01",
        description="Federal Reserve June 2026 Supervision and Regulation Report (banking capital, liquidity, exams).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervision_and_regulation_report_2025_12.pdf",
        url="https://www.federalreserve.gov/publications/files/202512-supervision-and-regulation-report.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="supervision_regulation_report",
        doc_date="2025-12-01",
        description="Federal Reserve December 2025 Supervision and Regulation Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervision_and_regulation_report_2024_11.pdf",
        url="https://www.federalreserve.gov/publications/files/202411-supervision-and-regulation-report.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="supervision_regulation_report",
        doc_date="2024-11-01",
        description="Federal Reserve November 2024 Supervision and Regulation Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervision_and_regulation_report_2024_05.pdf",
        url="https://www.federalreserve.gov/publications/files/202405-supervision-and-regulation-report.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="supervision_regulation_report",
        doc_date="2024-05-01",
        description="Federal Reserve May 2024 Supervision and Regulation Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_dfast_stress_test_results_2025.pdf",
        url="https://www.federalreserve.gov/publications/files/2025-dfast-results-20250627.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="stress_test_report",
        doc_date="2025-06-27",
        description="Federal Reserve 2025 Dodd-Frank Act Stress Test (DFAST) Results with bank-by-bank capital tables & charts.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervisory_stress_test_scenarios_2026.pdf",
        url="https://www.federalreserve.gov/publications/files/2026-final-supervisory-stress-test-scenarios-20260204.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="stress_test_report",
        doc_date="2026-02-04",
        description="Federal Reserve 2026 Final Supervisory Stress Test Scenarios (severely adverse macro paths).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervisory_stress_test_scenarios_2025.pdf",
        url="https://www.federalreserve.gov/publications/files/2025-stress-test-scenarios-20250205.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="stress_test_report",
        doc_date="2025-02-05",
        description="Federal Reserve 2025 Supervisory Stress Test Scenarios.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_monetary_policy_report_2026_07.pdf",
        url="https://www.federalreserve.gov/monetarypolicy/files/20260710_mprfullreport.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="monetary_policy_report",
        doc_date="2026-07-10",
        description="Federal Reserve July 2026 Monetary Policy Report to Congress (text + charts + macro tables).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_monetary_policy_report_2025_06.pdf",
        url="https://www.federalreserve.gov/monetarypolicy/files/20250620_mprfullreport.pdf",
        file_format="pdf",
        category="central_bank_regulatory",
        company="Federal Reserve",
        doc_type="monetary_policy_report",
        doc_date="2025-06-20",
        description="Federal Reserve June 2025 Monetary Policy Report to Congress.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="apple_fy25_q4_consolidated_financial_statements.pdf",
        url="https://www.apple.com/newsroom/pdfs/fy2025-q4/FY25_Q4_Consolidated_Financial_Statements.pdf",
        file_format="pdf",
        category="investor_relations",
        company="Apple",
        doc_type="financial_statement_pdf",
        doc_date="2025-10-30",
        description="Apple FY25 Q4 Consolidated Financial Statements PDF.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="berkshire_2025_shareholder_letter.pdf",
        url="https://www.berkshirehathaway.com/letters/2025ltr.pdf",
        file_format="pdf",
        category="shareholder_letter",
        company="Berkshire Hathaway",
        doc_type="shareholder_letter",
        doc_date="2026-02-28",
        description="Berkshire Hathaway 2025 annual letter to shareholders.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="berkshire_2024_shareholder_letter.pdf",
        url="https://www.berkshirehathaway.com/letters/2024ltr.pdf",
        file_format="pdf",
        category="shareholder_letter",
        company="Berkshire Hathaway",
        doc_type="shareholder_letter",
        doc_date="2025-02-22",
        description="Berkshire Hathaway 2024 annual letter to shareholders.",
        headers=WEB_HEADERS,
    ),
    # ==========================================================================
    # 5. MSG (18 files): Real binary Outlook OLE2 .msg files (text + images + attachments)
    # ==========================================================================
    CorpusItem(
        filename="msg_forward_with_attachments_and_images.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/forward%20with%20attachments%20and%20embedded%20images.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Real binary Outlook .msg with forwarded fraud-case chain, attachments, and embedded images.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_html_reply_attachment_image.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/HTML%20mail%20with%20replyto%20and%20attachment%20and%20embedded%20image.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Real binary Outlook .msg with HTML body, reply-to header, attachment, and inline CID image.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_embedded_image.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/embedded%20image.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Real binary Outlook .msg mixing message text with an embedded inline image.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_new_outlook_html_inline_image.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/issue-90-new-outlook-html-inline-image.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Modern Outlook HTML export .msg with inline CID image and rich HTML body.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_rtf_email_with_attachment.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/issue-16-rtf-sample-email-with-attachment.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Outlook .msg with compressed RTF body and file attachment.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_nested_simple_mail.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/nested%20simple%20mail.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Outlook .msg containing a nested .msg email attachment.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_attachments_basic.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/attachments.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Outlook .msg with multiple file attachments.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_x500_dual_address.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/OutlookMessage%20with%20X500%20dual%20address.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Enterprise Exchange X.500 dual-address Outlook .msg with large body/attachments.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_chinese_un_garbled.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/chinese%20message%20un_garbled.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Multilingual CJK Outlook .msg testing UTF-16/CJK parsing and BM25 CJK tokenization.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_unicode_header.msg",
        url="https://raw.githubusercontent.com/TeamMsgExtractor/msg-extractor/master/example-msg-files/unicode-header.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Outlook .msg testing malformed legacy gb2312 RFC 2047 header recovery.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_signed_smime.msg",
        url="https://raw.githubusercontent.com/TeamMsgExtractor/msg-extractor/master/example-msg-files/signed.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="S/MIME digitally signed Outlook .msg fixture.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_test_embedded.msg",
        url="https://raw.githubusercontent.com/TeamMsgExtractor/msg-extractor/master/example-msg-files/test-embedded.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Complex Outlook .msg with embedded media & attachments (2 MB).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_inline_image.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/attachment_msg_inlineImg.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Apache POI HSMF Outlook .msg with text + inline embedded image.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_pdf_attachment.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/attachment_msg_pdf.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Apache POI HSMF Outlook .msg containing a nested PDF attachment for recursive parsing.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_attachment_test.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/attachment_test_msg.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Apache POI HSMF Outlook .msg with document attachments.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_with_attachment_58214.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/58214_with_attachment.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Apache POI HSMF Outlook .msg with attachment extraction test case.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_chinese_traditional.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/chinese-traditional.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Apache POI HSMF Traditional Chinese Outlook .msg fixture.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_outlook_30.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/outlook_30_msg.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Apache POI HSMF Outlook 3.0 corporate message fixture.",
        headers=WEB_HEADERS,
    ),
    # ==========================================================================
    # 6. PNG (18 files): Public World Bank / IMF / OECD / OWID macro & financial charts
    # ==========================================================================
    CorpusItem(
        filename="owid_gdp_per_capita_worldbank.png",
        url="https://ourworldindata.org/grapher/gdp-per-capita-worldbank.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="World Bank GDP per capita chart (PPP constant international $) for Vision/OCR extraction.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_inflation_consumer_prices.png",
        url="https://ourworldindata.org/grapher/inflation-of-consumer-prices.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Annual consumer price inflation (CPI) cross-country chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_government_revenues_share_gdp_imf.png",
        url="https://ourworldindata.org/grapher/government-revenues-as-a-share-of-gdp-imf.png",
        file_format="png",
        category="macroeconomics",
        company="IMF",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="IMF general government revenues as a share of GDP chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_trade_openness.png",
        url="https://ourworldindata.org/grapher/trade-openness.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Global trade openness (imports + exports as % of GDP) chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_fdi_net_inflows_pct_gdp.png",
        url="https://ourworldindata.org/grapher/foreign-direct-investment-net-inflows-of-gdp.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Foreign Direct Investment (FDI) net inflows (% of GDP) chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_real_gdp_growth.png",
        url="https://ourworldindata.org/grapher/real-gdp-growth.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Annual real GDP growth rate chart across major economies.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_unemployment_rate.png",
        url="https://ourworldindata.org/grapher/unemployment-rate.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Unemployment rate (% of total labor force) time-series chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_crude_oil_prices.png",
        url="https://ourworldindata.org/grapher/crude-oil-prices.png",
        file_format="png",
        category="macroeconomics",
        company="Our World in Data",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Historical global crude oil prices chart (nominal & real).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_tax_revenues_share_gdp.png",
        url="https://ourworldindata.org/grapher/tax-revenues-as-a-share-of-gdp-unu-wider.png",
        file_format="png",
        category="macroeconomics",
        company="UNU-WIDER",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Tax revenues as a share of GDP fiscal policy chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_gross_domestic_product.png",
        url="https://ourworldindata.org/grapher/gross-domestic-product.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Total Gross Domestic Product (GDP) comparison chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_government_spending_vs_gdp.png",
        url="https://ourworldindata.org/grapher/government-spending-vs-gdp-per-capita.png",
        file_format="png",
        category="macroeconomics",
        company="IMF",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Government spending vs GDP per capita cross-country scatter chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_social_spending_oecd.png",
        url="https://ourworldindata.org/grapher/social-spending-oecd-longrun.png",
        file_format="png",
        category="macroeconomics",
        company="OECD",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="OECD long-run public social spending (% of GDP) chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_total_gov_expenditure_gdp_wdi.png",
        url="https://ourworldindata.org/grapher/total-gov-expenditure-gdp-wdi.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Total government expenditure as a percentage of GDP (WDI) chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_economic_inequality_gini.png",
        url="https://ourworldindata.org/grapher/economic-inequality-gini-index.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Income inequality Gini index chart across economies.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_labor_share_of_gdp.png",
        url="https://ourworldindata.org/grapher/labor-share-of-gdp.png",
        file_format="png",
        category="macroeconomics",
        company="Our World in Data",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Labor compensation share of GDP macroeconomic trend chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_merchandise_exports_gdp.png",
        url="https://ourworldindata.org/grapher/merchandise-exports-gdp-cepii.png",
        file_format="png",
        category="macroeconomics",
        company="CEPII",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Global merchandise exports as a share of GDP long-run chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_private_investment_in_ai.png",
        url="https://ourworldindata.org/grapher/private-investment-in-artificial-intelligence.png",
        file_format="png",
        category="macroeconomics",
        company="Our World in Data",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Annual global private capital investment in Artificial Intelligence chart.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_co2_emissions_and_gdp.png",
        url="https://ourworldindata.org/grapher/co2-emissions-and-gdp.png",
        file_format="png",
        category="macroeconomics",
        company="Our World in Data",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="ESG / climate-finance decoupling of CO2 emissions and GDP chart.",
        headers=WEB_HEADERS,
    ),
]

_SEC_LOCK = threading.Lock()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_magic_bytes(path: Path, expected_format: str) -> bool:
    head = path.read_bytes()[:16]
    if expected_format in {"xlsx", "pptx", "docx"}:
        return head.startswith(b"PK\x03\x04")
    if expected_format == "pdf":
        return head.startswith(b"%PDF")
    if expected_format == "png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if expected_format == "msg":
        return head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
    return len(head) > 0


def _download_one(
    item: CorpusItem,
    force: bool = False,
) -> tuple[dict[str, object] | None, bool, str]:
    dest_dir = RAW_DIR / item.file_format
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / item.filename

    if dest.exists() and not force and _validate_magic_bytes(dest, item.file_format):
        size = dest.stat().st_size
        sha = _sha256_file(dest)
        entry = {
            **{k: v for k, v in asdict(item).items() if k != "headers"},
            "relative_path": item.relative_path,
            "size_bytes": size,
            "sha256": sha,
            "downloaded_at": datetime.now(UTC).isoformat(),
            "status": "cached",
        }
        return entry, False, f"[SKIP] {item.relative_path} ({size:,} bytes)"

    try:
        # Respect SEC EDGAR's 10 req/sec guideline politely with a tiny serialized pause.
        if "sec.gov" in item.url:
            with _SEC_LOCK:
                time.sleep(0.2)
                with httpx.Client(follow_redirects=True, timeout=90.0) as client:
                    resp = client.get(item.url, headers=item.headers or SEC_HEADERS)
                    resp.raise_for_status()
        else:
            with httpx.Client(follow_redirects=True, timeout=90.0) as client:
                resp = client.get(item.url, headers=item.headers or WEB_HEADERS)
                resp.raise_for_status()

        dest.write_bytes(resp.content)
        if not _validate_magic_bytes(dest, item.file_format):
            dest.unlink(missing_ok=True)
            raise ValueError(
                f"Magic bytes mismatch for {item.file_format} "
                f"(content-type={resp.headers.get('content-type')})"
            )
        size = len(resp.content)
        sha = _sha256_file(dest)
        entry = {
            **{k: v for k, v in asdict(item).items() if k != "headers"},
            "relative_path": item.relative_path,
            "size_bytes": size,
            "sha256": sha,
            "content_type": resp.headers.get("content-type", ""),
            "downloaded_at": datetime.now(UTC).isoformat(),
            "status": "downloaded",
        }
        return entry, False, f"[OK]   {item.relative_path} ({size:,} bytes, sha256={sha[:10]}...)"
    except Exception as exc:
        tag = "ERROR" if item.required else "WARN"
        return None, item.required, f"[{tag}] {item.relative_path}: {exc}"


def _cleanup_legacy_flat_files() -> int:
    """Remove any old flat files directly in data/raw/ (except manifest.json) after subfolder migration."""
    removed = 0
    if not RAW_DIR.exists():
        return 0
    for p in RAW_DIR.iterdir():
        if p.is_file() and p.name != "manifest.json":
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def download_corpus(
    force: bool = False,
    formats: list[str] | None = None,
    concurrency: int = 6,
    clean_flat: bool = True,
) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if clean_flat:
        removed = _cleanup_legacy_flat_files()
        if removed:
            print(f"[CLEAN] Removed {removed} legacy flat file(s) from {RAW_DIR}")

    allowed = {f.lower() for f in formats} if formats else None
    selected = [it for it in CORPUS_ITEMS if allowed is None or it.file_format in allowed]

    entries_by_rel: dict[str, dict[str, object]] = {}
    failures = 0

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        future_map = {pool.submit(_download_one, it, force): it for it in selected}
        for fut in as_completed(future_map):
            item = future_map[fut]
            entry, failed, msg = fut.result()
            print(msg)
            if entry is not None:
                entries_by_rel[item.relative_path] = entry
            if failed:
                failures += 1

    # Preserve deterministic order matching CORPUS_ITEMS
    ordered_entries = [
        entries_by_rel[it.relative_path] for it in selected if it.relative_path in entries_by_rel
    ]
    counts_by_format: dict[str, int] = {}
    total_bytes = 0
    for e in ordered_entries:
        fmt = str(e["file_format"])
        counts_by_format[fmt] = counts_by_format.get(fmt, 0) + 1
        size_raw = e.get("size_bytes", 0)
        total_bytes += size_raw if isinstance(size_raw, int) else int(str(size_raw))

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_files": len(ordered_entries),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "counts_by_format": counts_by_format,
        "folders": {fmt: f"data/raw/{fmt}/" for fmt in sorted(counts_by_format)},
        "files": ordered_entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nManifest written to {MANIFEST_PATH} "
        f"({len(ordered_entries)} files, {manifest['total_size_mb']} MB, "
        f"counts={counts_by_format}, failures={failures})."
    )
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download per-type finance & regulatory corpus.")
    parser.add_argument("--force", action="store_true", help="Re-download existing valid files")
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["xlsx", "pptx", "docx", "pdf", "msg", "png"],
        default=None,
        help="Optional subset of file formats to download",
    )
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()
    return download_corpus(force=args.force, formats=args.formats, concurrency=args.concurrency)


if __name__ == "__main__":
    raise SystemExit(main())
