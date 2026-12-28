"""Download 112 public finance, business & HKMA/Federal Reserve regulatory documents by file type.

Directory layout created under ``data/raw/``:
- ``data/raw/xlsx/`` (20 files): 7 HKMA Monthly Statistical Bulletin banking/Exchange Fund/FX
  liquidity workbooks + 8 human-readable multi-tab SEC Form 10-K workbooks + 5 BoE PRA / BIS
  Basel III / HM Treasury regulatory workbooks.
- ``data/raw/pptx/`` (18 files): 11 U.S. FDIC Money Smart for Small Business decks (text + 24-47
  embedded images each) + 5 UK GOV economic/business decks (native charts & speaker notes) + 2
  Microsoft IR visual-chart decks.
- ``data/raw/docx/`` (18 files): 14 true TEXT+TBL+IMG UK regulatory documents (6 HM Treasury
  governance frameworks, 1 DBT Insolvency framework, 7 HM Treasury OFSI sanctions compliance forms)
  + 4 flagship Microsoft IR press releases & earnings transcripts.
- ``data/raw/pdf/``  (20 files): 10 official HKMA Supervisory Policy Manual (SPM) modules,
  GenAI Consumer Protection circular & Quarterly Bulletin + 8 U.S. Federal Reserve Financial
  Stability, Supervision & Regulation, DFAST 2025/2026 Stress Test, Methodology, Scenarios &
  Monetary Policy reports + Apple Consolidated Statements & Berkshire Hathaway Shareholder Letter.
- ``data/raw/msg/``  (18 files): Real binary Outlook OLE2 .msg files — all with substantial body
  text (140–12,335 chars) and/or multi-image, nested-PDF, S/MIME, X.500, and CJK attachments.
- ``data/raw/png/``  (18 files): 9 varied-layout Wikimedia Commons financial/regulatory diagrams,
  tables & Fed balance-sheet charts (806x453 to 2460x1200) + 9 World Bank/IMF/OWID macro charts.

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
WIKI_HEADERS = {"User-Agent": "EnterpriseFinanceRAGDemo/1.0 (https://github.com/KaFaiLi/RAG_DEMO)"}
WEB_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

CORPUS_ITEMS: list[CorpusItem] = [
    # ==========================================================================
    # 1. XLSX (20 files): 7 HKMA MSB + 8 SEC 10-K multi-tab + 5 Basel/Regulatory
    # ==========================================================================
    CorpusItem(
        filename="hkma_msb_t0307_residential_mortgage_survey.xlsx",
        url="https://www.hkma.gov.hk/media/eng/doc/market-data-and-statistics/monthly-statistical-bulletin/T0307.xlsx",
        file_format="xlsx",
        category="hkma_regulatory_statistics",
        company="HKMA",
        doc_type="central_bank_statistics",
        doc_date="2026-11-30",
        description="HKMA Monthly Statistical Bulletin Table 3.7: Residential Mortgage Survey Results (LTV, delinquency, approvals).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_msb_t0316_quarterly_banking_statistics.xlsx",
        url="https://www.hkma.gov.hk/media/eng/doc/market-data-and-statistics/monthly-statistical-bulletin/T0316.xlsx",
        file_format="xlsx",
        category="hkma_regulatory_statistics",
        company="HKMA",
        doc_type="central_bank_statistics",
        doc_date="2026-11-30",
        description="HKMA Monthly Statistical Bulletin Table 3.16: Authorized Institutions Quarterly Banking Sector Statistics.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_msb_t0401_interbank_transactions.xlsx",
        url="https://www.hkma.gov.hk/media/eng/doc/market-data-and-statistics/monthly-statistical-bulletin/T0401.xlsx",
        file_format="xlsx",
        category="hkma_regulatory_statistics",
        company="HKMA",
        doc_type="central_bank_statistics",
        doc_date="2026-11-30",
        description="HKMA Monthly Statistical Bulletin Table 4.1: Hong Kong Interbank Market Transactions (HIBOR / liquidity).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_msb_t080101_exchange_fund_balance_sheet.xlsx",
        url="https://www.hkma.gov.hk/media/eng/doc/market-data-and-statistics/monthly-statistical-bulletin/T080101.xlsx",
        file_format="xlsx",
        category="hkma_regulatory_statistics",
        company="HKMA",
        doc_type="central_bank_statistics",
        doc_date="2026-11-30",
        description="HKMA Monthly Statistical Bulletin Table 8.1.1: Exchange Fund Balance Sheet.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_msb_t0803_currency_board_account.xlsx",
        url="https://www.hkma.gov.hk/media/eng/doc/market-data-and-statistics/monthly-statistical-bulletin/T0803.xlsx",
        file_format="xlsx",
        category="hkma_regulatory_statistics",
        company="HKMA",
        doc_type="central_bank_statistics",
        doc_date="2026-11-30",
        description="HKMA Monthly Statistical Bulletin Table 8.3: Currency Board Account (Monetary Base & Backing Ratio).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_msb_t0806_fx_liquidity_sdds.xlsx",
        url="https://www.hkma.gov.hk/media/eng/doc/market-data-and-statistics/monthly-statistical-bulletin/T0806.xlsx",
        file_format="xlsx",
        category="hkma_regulatory_statistics",
        company="HKMA",
        doc_type="central_bank_statistics",
        doc_date="2026-11-30",
        description="HKMA Monthly Statistical Bulletin Table 8.6: International Reserves & Foreign Currency Liquidity (IMF SDDS).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_msb_t031204_fps_payment_value.xlsx",
        url="https://www.hkma.gov.hk/media/eng/doc/market-data-and-statistics/monthly-statistical-bulletin/T031204.xlsx",
        file_format="xlsx",
        category="hkma_regulatory_statistics",
        company="HKMA",
        doc_type="central_bank_statistics",
        doc_date="2026-11-30",
        description="HKMA Monthly Statistical Bulletin Table 3.12.4: Faster Payment System (FPS) Real-Time Payment Value.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="sec_msft_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing_human_multitab",
        company="Microsoft",
        doc_type="10k_financials",
        doc_date="2024-07-30",
        description="SEC EDGAR Microsoft FY24 Form 10-K multi-tab human-readable financial workbook.",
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
        description="SEC EDGAR Apple FY24 Form 10-K multi-tab human-readable financial workbook.",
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
        description="SEC EDGAR Berkshire Hathaway Form 10-K multi-tab insurance & holding workbook.",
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
        description="SEC EDGAR Mastercard FY24 Form 10-K multi-tab payments network workbook.",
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
        description="SEC EDGAR American Express FY24 Form 10-K multi-tab credit/banking workbook.",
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
        filename="boe_basel31_annex1_output_floor_capital_templates.xlsx",
        url="https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/regulatory-reporting/banking/2026/january/annex-i-output-floor-and-capital-summaries-disclosure-templates.xlsx",
        file_format="xlsx",
        category="regulatory_multitab_template",
        company="Bank of England PRA",
        doc_type="regulatory_reporting_template",
        doc_date="2026-01-15",
        description="Bank of England PRA Basel 3.1 Annex I multi-tab Output Floor & Capital Summaries template.",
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
        description="Bank of England PRA Basel 3.1 Annex XIX Credit Risk Standardized Approach template.",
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
        filename="hmt_giaa_audit_risk_assurance_committee_tool.xlsx",
        url="https://assets.publishing.service.gov.uk/media/68aeed573a052c9c504c8e90/GIAA_ARAC_tool_-_August_25.xlsx",
        file_format="xlsx",
        category="regulatory_structured_dataset",
        company="HM Treasury",
        doc_type="regulatory_reporting_template",
        doc_date="2025-08-27",
        description="UK GIAA Audit & Risk Assurance Committee workbook containing 8 native Excel charts and 1 image.",
        headers=WEB_HEADERS,
    ),
    # ==========================================================================
    # 2. PPTX (18 files): 11 FDIC + 5 UK GOV (w/ native charts & notes) + 2 MSFT Vision
    # ==========================================================================
    CorpusItem(
        filename="fdic_mssb_m02_planning_for_a_healthy_business.pptx",
        url="https://www.fdic.gov/consumer-resource-center/mssb-m2-pp.pptx",
        file_format="pptx",
        category="regulatory_training_deck",
        company="FDIC",
        doc_type="regulatory_training_deck",
        doc_date="2024-06-01",
        description="U.S. FDIC Money Smart Module 2: Planning for a Healthy Business (37 text slides + 39 images).",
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
        description="U.S. FDIC Money Smart Module 3: Legal & Organizational Structures (31 text slides, 7 tables, 40 images).",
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
        description="U.S. FDIC Money Smart Module 4: Banking Products, Services & Deposit Insurance (46 text slides + 47 images).",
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
        description="U.S. FDIC Money Smart Module 5: Business Financial Management & Ratios (39 text slides, 6 tables, 27 images).",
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
        description="U.S. FDIC Money Smart Module 6: Accounting & Regulatory Recordkeeping (41 text slides + 36 images).",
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
        description="U.S. FDIC Money Smart Module 7: Budgeting & Financial Statements (46 text slides, 15 tables, 30 images).",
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
        description="U.S. FDIC Money Smart Module 8: Business Credit Reporting & Scoring (23 text slides + 24 images).",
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
        description="U.S. FDIC Money Smart Module 9: Enterprise Risk Management & Mitigation (26 text slides + 33 images).",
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
        description="U.S. FDIC Money Smart Module 10: Commercial Insurance & Liability Controls (32 text slides + 31 images).",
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
        description="U.S. FDIC Money Smart Module 11: Tax Planning & Regulatory Reporting (31 text slides + 29 images).",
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
        description="U.S. FDIC Money Smart Module 12: Liquidity & Managing Cash Flow (33 text slides, 4 tables, 25 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="ukgov_creative_industries_economic_estimates.pptx",
        url="https://assets.publishing.service.gov.uk/media/5a7f2e07ed915d74e6228df5/The_Creative_Industries_Economic_Estimates_-_An_Overview.pptx",
        file_format="pptx",
        category="government_economic_deck",
        company="UK Government DCMS",
        doc_type="regulatory_training_deck",
        doc_date="2024-01-01",
        description="UK Government Economic Estimates deck (25 slides, 20 text slides, 4 native PPTX charts, 3 tables, 8 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="ukgov_labour_market_transitions.pptx",
        url="https://assets.publishing.service.gov.uk/media/5de8ee75e5274a06d662b1a9/Query-32-presentation-Transitions-Labour-Market.pptx",
        file_format="pptx",
        category="government_economic_deck",
        company="UK FCDO",
        doc_type="regulatory_training_deck",
        doc_date="2024-01-01",
        description="UK FCDO Labour Market Economic Transitions deck (22 text slides, 10 images, 7 speaker notes).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="ukgov_gender_smart_manufacturing.pptx",
        url="https://assets.publishing.service.gov.uk/media/60acdc1de90e071b54214c2a/Promoting-gender-smart-manufacturing.pptx",
        file_format="pptx",
        category="government_economic_deck",
        company="UK FCDO",
        doc_type="regulatory_training_deck",
        doc_date="2024-01-01",
        description="UK FCDO ESG & Industrial Supply Chain deck (39 slides, 1 native chart, 19 speaker notes, 40 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="ukgov_wow_economic_inclusion_q57.pptx",
        url="https://assets.publishing.service.gov.uk/media/6051c878d3bf7f04528c53e3/WOW-Helpdesk-query-57.pptx",
        file_format="pptx",
        category="government_economic_deck",
        company="UK FCDO",
        doc_type="regulatory_training_deck",
        doc_date="2024-01-01",
        description="UK FCDO Economic Inclusion & Business Value Chains deck (23 text slides, 3 tables, 14 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="ukgov_self_employed_ip_finance.pptx",
        url="https://assets.publishing.service.gov.uk/media/6af1ebe82bbfd6e00e470e6a/Self_employed_creative_presentation_FINAL_291026.pptx",
        file_format="pptx",
        category="government_economic_deck",
        company="UK IPO",
        doc_type="regulatory_training_deck",
        doc_date="2026-10-29",
        description="UK Intellectual Property Office business & IP valuation presentation (9 text slides + 9 images).",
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
        description="Microsoft FY26 Q1 official earnings call slide deck (full-slide visual charts for Vision LLM).",
        headers=WEB_HEADERS,
    ),
    # ==========================================================================
    # 3. DOCX (18 files): 14 TEXT+TBL+IMG regulatory docs + 4 flagship MSFT IR docs
    # ==========================================================================
    CorpusItem(
        filename="hmt_framework_central_government_companies.docx",
        url="https://assets.publishing.service.gov.uk/media/62de78b08fa8f564a4e07c98/Template_framework_document_-_Central_government_companies.docx",
        file_format="docx",
        category="regulatory_governance",
        company="HM Treasury",
        doc_type="regulatory_framework",
        doc_date="2022-07-25",
        description="UK HM Treasury Governance Framework for Central Government Companies (10.8k words, 6 images).",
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
        description="UK HM Treasury Governance & Financial Risk Framework for Public Corporations (8.5k words, 6 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_framework_non_departmental_public_bodies.docx",
        url="https://assets.publishing.service.gov.uk/media/62de789a8fa8f56496f81f02/Template_Framework_Document_-_Non-departmental_public_bodies.docx",
        file_format="docx",
        category="regulatory_governance",
        company="HM Treasury",
        doc_type="regulatory_framework",
        doc_date="2022-07-25",
        description="UK HM Treasury Financial Control Framework for Non-Departmental Public Bodies (6 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_framework_executive_agencies.docx",
        url="https://assets.publishing.service.gov.uk/media/62de78c1d3bf7f2d839ff145/Template_Framework_Document_-_Executive_Agencies.docx",
        file_format="docx",
        category="regulatory_governance",
        company="HM Treasury",
        doc_type="regulatory_framework",
        doc_date="2022-07-25",
        description="UK HM Treasury Financial Governance & Audit Framework for Executive Agencies (6 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_framework_non_ministerial_departments.docx",
        url="https://assets.publishing.service.gov.uk/media/62de78ccd3bf7f2d7be17c99/Template_Framework_Document_-_Non-ministerial_departments.docx",
        file_format="docx",
        category="regulatory_governance",
        company="HM Treasury",
        doc_type="regulatory_framework",
        doc_date="2022-07-25",
        description="UK HM Treasury Governance Framework for Non-Ministerial Departments (6 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_framework_statutory_office_holders.docx",
        url="https://assets.publishing.service.gov.uk/media/62de7912e90e0766aa16b2f2/Template_Framework_Document_-_Statutory_office_holders.docx",
        file_format="docx",
        category="regulatory_governance",
        company="HM Treasury",
        doc_type="regulatory_framework",
        doc_date="2022-07-25",
        description="UK HM Treasury Financial Accountability Framework for Statutory Office Holders (6 images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="dbt_insolvency_service_framework.docx",
        url="https://assets.publishing.service.gov.uk/media/639345f0d3bf7f1a60b478b8/Insolvency_Service_Framework_Document_July_2022.docx",
        file_format="docx",
        category="regulatory_governance",
        company="UK Dept for Business & Trade",
        doc_type="regulatory_framework",
        doc_date="2022-07-01",
        description="UK Department for Business & Trade Insolvency Service Regulatory Framework (text + tables + image).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hmt_ofsi_financial_sanctions_suspected_breach_form.docx",
        url="https://assets.publishing.service.gov.uk/media/6878d18d760bf6cedaf5bdec/FS_Suspected_breach_form.docx",
        file_format="docx",
        category="regulatory_compliance",
        company="HM Treasury OFSI",
        doc_type="sanctions_compliance_form",
        doc_date="2025-07-17",
        description="UK HM Treasury OFSI Financial Sanctions Suspected Breach Form (3.7k words, 65 tables, image).",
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
        description="UK HM Treasury OFSI Financial Sanctions Licence Application Form (3.7k words, 37 tables, 2 images).",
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
        description="UK HM Treasury OFSI Oil Price Cap (OPC) Suspected Breach Form (2.1k words, 41 tables, 2 images).",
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
        description="UK HM Treasury OFSI Counter-Terrorism Sanctions Breach Form (1.8k words, 34 tables, 2 images).",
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
        description="UK HM Treasury OFSI Designated Person Reporting Requirement form (tables + 2 images).",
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
        description="UK HM Treasury OFSI Immobilised Sovereign/Central Bank Asset Report (17 tables + image).",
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
        description="UK HM Treasury OFSI Frozen Asset Compliance Reporting Form (9 tables + 2 images).",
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
    # ==========================================================================
    # 4. PDF (20 files): 10 HKMA + 8 U.S. Federal Reserve + 2 Corporate Finance
    # ==========================================================================
    CorpusItem(
        filename="hkma_spm_ca_g5_supervisory_review_2026.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20261217-8-EN/CA-G-5.pdf",
        file_format="pdf",
        category="hkma_supervisory_policy_manual",
        company="HKMA",
        doc_type="hkma_spm_module",
        doc_date="2026-12-17",
        description="HKMA Supervisory Policy Manual CA-G-5: Supervisory Review Process (Pillar 2 capital framework, Dec 2026).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_spm_ca_g4_irb_validation_2025.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20250718-2-EN/CA-G-4.pdf",
        file_format="pdf",
        category="hkma_supervisory_policy_manual",
        company="HKMA",
        doc_type="hkma_spm_module",
        doc_date="2025-07-18",
        description="HKMA Supervisory Policy Manual CA-G-4: Validating Risk Rating Systems under the IRB Approach.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_spm_cg1_corporate_governance_2025.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20250728-1-EN/CG-1.pdf",
        file_format="pdf",
        category="hkma_supervisory_policy_manual",
        company="HKMA",
        doc_type="hkma_spm_module",
        doc_date="2025-07-28",
        description="HKMA Supervisory Policy Manual CG-1: Corporate Governance of Locally Incorporated Authorized Institutions.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_spm_gs2_transition_planning_2026.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20260820-6-EN/GS-2.pdf",
        file_format="pdf",
        category="hkma_supervisory_policy_manual",
        company="HKMA",
        doc_type="hkma_spm_module",
        doc_date="2026-08-20",
        description="HKMA Supervisory Policy Manual GS-2: Climate Transition Planning (Aug 2026).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_spm_gs1_climate_risk_management.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20211230-2-EN/GS-1.pdf",
        file_format="pdf",
        category="hkma_supervisory_policy_manual",
        company="HKMA",
        doc_type="hkma_spm_module",
        doc_date="2021-12-30",
        description="HKMA Supervisory Policy Manual GS-1: Climate Risk Management for Authorized Institutions.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_spm_or2_operational_resilience.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20220531-2-EN/OR-2.pdf",
        file_format="pdf",
        category="hkma_supervisory_policy_manual",
        company="HKMA",
        doc_type="hkma_spm_module",
        doc_date="2022-05-31",
        description="HKMA Supervisory Policy Manual OR-2: Operational Resilience framework & severe disruption testing.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_spm_lm2_liquidity_risk_controls.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20161125-2-EN/LM-2.pdf",
        file_format="pdf",
        category="hkma_supervisory_policy_manual",
        company="HKMA",
        doc_type="hkma_spm_module",
        doc_date="2016-11-25",
        description="HKMA Supervisory Policy Manual LM-2: Sound Systems and Controls for Liquidity Risk Management.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_spm_aml1_aml_cft_supervision.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20181019-8-EN/AML-1.pdf",
        file_format="pdf",
        category="hkma_supervisory_policy_manual",
        company="HKMA",
        doc_type="hkma_spm_module",
        doc_date="2018-10-19",
        description="HKMA Supervisory Policy Manual AML-1: Supervisory Approach on Anti-Money Laundering and CFT.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_circular_genai_consumer_protection_2024.pdf",
        url="https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20241107-1-EN/20241107-1-EN.pdf",
        file_format="pdf",
        category="hkma_circular",
        company="HKMA",
        doc_type="hkma_circular",
        doc_date="2024-11-07",
        description="HKMA Regulatory Circular on Consumer Protection & Governance in Respect of Use of Generative AI.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="hkma_quarterly_bulletin_2025_09.pdf",
        url="https://www.hkma.gov.hk/media/eng/publication-and-research/quarterly-bulletin/qb202509/fa1.pdf",
        file_format="pdf",
        category="hkma_bulletin",
        company="HKMA",
        doc_type="central_bank_bulletin",
        doc_date="2025-09-30",
        description="Hong Kong Monetary Authority (HKMA) September 2025 Quarterly Bulletin feature article (charts & tables).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_financial_stability_report_2026_11.pdf",
        url="https://www.federalreserve.gov/publications/files/financial-stability-report-20261113.pdf",
        file_format="pdf",
        category="fed_regulatory",
        company="Federal Reserve",
        doc_type="financial_stability_report",
        doc_date="2026-11-13",
        description="U.S. Federal Reserve November 2026 Financial Stability Report (text + tables + 38 vector chart pages).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_financial_stability_report_2025_11.pdf",
        url="https://www.federalreserve.gov/publications/files/financial-stability-report-20251107.pdf",
        file_format="pdf",
        category="fed_regulatory",
        company="Federal Reserve",
        doc_type="financial_stability_report",
        doc_date="2025-11-07",
        description="U.S. Federal Reserve November 2025 Financial Stability Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervision_and_regulation_report_2026_06.pdf",
        url="https://www.federalreserve.gov/publications/files/202606-supervision-and-regulation-report.pdf",
        file_format="pdf",
        category="fed_regulatory",
        company="Federal Reserve",
        doc_type="supervision_regulation_report",
        doc_date="2026-06-01",
        description="U.S. Federal Reserve June 2026 Supervision and Regulation Report.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_dfast_stress_test_results_2026.pdf",
        url="https://www.federalreserve.gov/publications/files/2026-dfast-results-20260624.pdf",
        file_format="pdf",
        category="fed_regulatory",
        company="Federal Reserve",
        doc_type="stress_test_report",
        doc_date="2026-06-24",
        description="U.S. Federal Reserve 2026 Dodd-Frank Act Stress Test (DFAST) Results (CET1 capital tables & charts).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_dfast_stress_test_results_2025.pdf",
        url="https://www.federalreserve.gov/publications/files/2025-dfast-results-20250627.pdf",
        file_format="pdf",
        category="fed_regulatory",
        company="Federal Reserve",
        doc_type="stress_test_report",
        doc_date="2025-06-27",
        description="U.S. Federal Reserve 2025 Dodd-Frank Act Stress Test (DFAST) Results.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervisory_stress_test_methodology_2026.pdf",
        url="https://www.federalreserve.gov/publications/files/2026-february-supervisory-stress-test-methodology.pdf",
        file_format="pdf",
        category="fed_regulatory",
        company="Federal Reserve",
        doc_type="stress_test_report",
        doc_date="2026-02-04",
        description="U.S. Federal Reserve February 2026 Supervisory Stress Test Methodology (loss/PPNR modeling).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_supervisory_stress_test_scenarios_2026.pdf",
        url="https://www.federalreserve.gov/publications/files/2026-final-supervisory-stress-test-scenarios-20260204.pdf",
        file_format="pdf",
        category="fed_regulatory",
        company="Federal Reserve",
        doc_type="stress_test_report",
        doc_date="2026-02-04",
        description="U.S. Federal Reserve 2026 Final Supervisory Stress Test Scenarios.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="fed_monetary_policy_report_2026_07.pdf",
        url="https://www.federalreserve.gov/monetarypolicy/files/20260710_mprfullreport.pdf",
        file_format="pdf",
        category="fed_regulatory",
        company="Federal Reserve",
        doc_type="monetary_policy_report",
        doc_date="2026-07-10",
        description="U.S. Federal Reserve July 2026 Monetary Policy Report to Congress.",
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
    # ==========================================================================
    # 5. MSG (18 files): Substantive OLE2 .msg emails (zero tiny stubs!)
    # ==========================================================================
    CorpusItem(
        filename="msg_forward_with_attachments_and_images.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/forward%20with%20attachments%20and%20embedded%20images.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Forwarded Bosco Fraud Cases email (3,968 chars + 2 embedded PNGs + 2 attachments).",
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
        description="Bosco Fraud Cases email (2,931 chars + 2 file attachments).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_outlook_welcome_11_images.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/no_recipient_address.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Rich HTML Outlook .msg (8,501 chars + 11 embedded JPG images).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_rtf_long_report.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/issue-16-rtf-sample-email.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Long formatted RTF Outlook .msg email (12,335 chars).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_german_order_confirmation.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/bug66335.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Commercial German order confirmation Outlook .msg (5,834 chars, multilingual).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_reply_chain_with_cc.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/simple%20reply%20with%20CC.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Multi-turn business reply email thread with CC recipients (4,428 chars).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_plain_thread_chain.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/plain%20chain.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Multi-reply email chain thread (1,139 chars).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_poi_hac_annual_report.msg",
        url="https://raw.githubusercontent.com/apache/poi/trunk/test-data/hsmf/53784_succeeds.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Apache POI Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="HAC Annual Report corporate distribution email (499 chars).",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="msg_smime_signed_pdf_and_diagram.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/S_MIME%20test%20message%20signed.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="S/MIME digitally signed .msg containing both an embedded architecture PNG and a nested PDF attachment.",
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
        description="Outlook .msg mixing body text (1,349 chars) with an embedded PNG image.",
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
        description="Technical operations Outlook .msg (1,436 chars + 4 inline PNG/JPG screenshots).",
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
        description="RTF Outlook .msg (674 chars) with nested PDF attachment for recursive parsing.",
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
        description="Outlook .msg (1,010 chars) with nested attachment.",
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
        description="Outlook .msg (6,198 chars) verifying malformed legacy gb2312 RFC 2047 header recovery.",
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
        description="Simplified Chinese Outlook .msg (2,520 chars + embedded PNG) testing CJK BM25 & hardened HTML fallback.",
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
        description="Traditional Chinese Outlook .msg (1,293 chars) testing CJK encoding & hardened RTFDE decoding.",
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
        description="Exchange X.500 dual-address Outlook .msg (368 chars + S/MIME + 2 high-res JPGs).",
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
        description="Corporate IT outage notification Outlook .msg (229 chars).",
        headers=WEB_HEADERS,
    ),
    # ==========================================================================
    # 6. PNG (18 files): 9 varied Wikimedia financial/regulatory visuals + 9 OWID charts
    # ==========================================================================
    CorpusItem(
        filename="wm_basel3_at1_capital_requirements.png",
        url="https://upload.wikimedia.org/wikipedia/commons/1/1f/AT1_as_part_of_Basel_III_capital_requirements.png",
        file_format="png",
        category="regulatory_diagram",
        company="BIS Basel Committee",
        doc_type="regulatory_diagram",
        doc_date="2024-01-01",
        description="Basel III capital stack diagram (CET1, AT1, Tier 2 buffers; 2460x1200 high-res visual).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="wm_fed_balance_sheet_composition.png",
        url="https://upload.wikimedia.org/wikipedia/commons/1/1b/Federal_Reserve_balance_sheet.png",
        file_format="png",
        category="central_bank_visual",
        company="Federal Reserve",
        doc_type="macro_chart",
        doc_date="2024-01-01",
        description="Federal Reserve balance sheet assets/liabilities composition chart (1264x436).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="wm_us_fed_balance_sheet_total.png",
        url="https://upload.wikimedia.org/wikipedia/commons/0/08/US_Federal_Reserve_balance_sheet_total.png",
        file_format="png",
        category="central_bank_visual",
        company="Federal Reserve",
        doc_type="macro_chart",
        doc_date="2024-01-01",
        description="U.S. Federal Reserve total balance sheet expansion chart (806x453).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="wm_inflation_indexed_bond_yield.png",
        url="https://upload.wikimedia.org/wikipedia/commons/7/77/Inflation-Indexed_Government_Bond_Yield.png",
        file_format="png",
        category="fixed_income_chart",
        company="Public Market Data",
        doc_type="macro_chart",
        doc_date="2024-01-01",
        description="Inflation-indexed sovereign bond real yield curve chart (1200x808).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="wm_inflation_and_interest_rates.png",
        url="https://upload.wikimedia.org/wikipedia/commons/1/1f/InflationAndInterestRates.png",
        file_format="png",
        category="monetary_policy_chart",
        company="Public Market Data",
        doc_type="macro_chart",
        doc_date="2024-01-01",
        description="Wide panoramic inflation vs central bank policy interest rates chart (2036x686).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="wm_financial_leverage_profit_engine.png",
        url="https://upload.wikimedia.org/wikipedia/commons/b/ba/Financial_Leverage_Profit_Engine.png",
        file_format="png",
        category="corporate_finance_diagram",
        company="Corporate Finance",
        doc_type="regulatory_diagram",
        doc_date="2024-01-01",
        description="Corporate financial leverage & return-on-equity diagram (960x720).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="wm_imf_money_creation_table.png",
        url="https://upload.wikimedia.org/wikipedia/commons/0/04/Loanable_funds%2C_money_multiplier%2C_money_creation_%283_types_of_theories%29_without_almost_forgotten_Credit_Mechanics_%28table_by_IMF_2019%29.png",
        file_format="png",
        category="regulatory_table_image",
        company="IMF",
        doc_type="regulatory_diagram",
        doc_date="2019-01-01",
        description="IMF comparative table image of banking money creation & credit mechanics theories (904x444).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="wm_subprime_crisis_diagram.png",
        url="https://upload.wikimedia.org/wikipedia/commons/1/13/Subprime_Crisis_Diagram_-_X1.png",
        file_format="png",
        category="systemic_risk_diagram",
        company="Systemic Risk",
        doc_type="regulatory_diagram",
        doc_date="2024-01-01",
        description="Subprime mortgage securitization & systemic contagion flowchart diagram (960x720).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="wm_us_macro_economic_panel.png",
        url="https://upload.wikimedia.org/wikipedia/commons/d/d6/Clinton_econ_panel_v1.png",
        file_format="png",
        category="macro_dashboard",
        company="U.S. Macroeconomic Panel",
        doc_type="macro_chart",
        doc_date="2024-01-01",
        description="Multi-panel U.S. macroeconomic dashboard chart (GDP, unemployment, deficit, debt; 1311x738).",
        headers=WIKI_HEADERS,
    ),
    CorpusItem(
        filename="owid_gdp_per_capita_worldbank.png",
        url="https://ourworldindata.org/grapher/gdp-per-capita-worldbank.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="World Bank GDP per capita chart (PPP constant international $).",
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
]

_SEC_LOCK = threading.Lock()
_WIKI_LOCK = threading.Lock()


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
        # Respect SEC EDGAR and Wikimedia rate-limit guidelines politely.
        if "sec.gov" in item.url:
            with _SEC_LOCK:
                time.sleep(0.25)
                with httpx.Client(follow_redirects=True, timeout=90.0) as client:
                    resp = client.get(item.url, headers=item.headers or SEC_HEADERS)
                    resp.raise_for_status()
        elif "wikimedia.org" in item.url:
            with _WIKI_LOCK:
                time.sleep(0.3)
                with httpx.Client(follow_redirects=True, timeout=90.0) as client:
                    resp = client.get(item.url, headers=item.headers or WIKI_HEADERS)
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


def _prune_stale_files(valid_rel_paths: set[str]) -> int:
    """Remove any old/retired raw files not present in the current CORPUS_ITEMS manifest."""
    removed = 0
    if not RAW_DIR.exists():
        return 0
    for p in list(RAW_DIR.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(RAW_DIR).as_posix()
        if rel not in valid_rel_paths:
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def download_corpus(
    force: bool = False,
    formats: list[str] | None = None,
    concurrency: int = 6,
    prune_stale: bool = True,
) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    allowed = {f.lower() for f in formats} if formats else None
    selected = [it for it in CORPUS_ITEMS if allowed is None or it.file_format in allowed]

    if prune_stale and allowed is None:
        removed = _prune_stale_files({it.relative_path for it in selected})
        if removed:
            print(f"[PRUNE] Removed {removed} retired file(s) from {RAW_DIR}")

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

    ordered_entries = [
        entries_by_rel[it.relative_path] for it in selected if it.relative_path in entries_by_rel
    ]
    counts_by_format: dict[str, int] = {}
    total_bytes = 0
    for e in ordered_entries:
        fmt = str(e["file_format"])
        counts_by_format[fmt] = counts_by_format.get(fmt, 0) + 1
        size_val = e.get("size_bytes", 0)
        total_bytes += int(size_val) if isinstance(size_val, int) else 0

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
