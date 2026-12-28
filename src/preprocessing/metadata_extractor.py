"""Metadata extraction via deterministic rules with optional LangChain LLM fallback."""

from __future__ import annotations

import contextlib
import logging
import re
from datetime import date
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from src.schemas import RawDocument

logger = logging.getLogger(__name__)

_ISO_DATE_RE = re.compile(r"\b(20\d{2})[-/_](0[1-9]|1[0-2])[-/_](0[1-9]|[12]\d|3[01])\b")
_US_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),?\s+(20\d{2})\b",
    re.IGNORECASE,
)
_FISCAL_RE = re.compile(
    r"(?<![A-Za-z0-9])(FY[\s_]?(?:20)?\d{2}[\s_]?Q[1-4]|Q[1-4][\s_]?FY[\s_]?(?:20)?\d{2}|FY[\s_]?(?:20)?\d{2})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_DOC_TYPE_RULES: list[tuple[tuple[str, ...], str]] = [
    (("10k", "10-k", "form 10-k"), "10k_financials"),
    (("hkma_spm", "supervisory_policy_manual"), "hkma_spm_module"),
    (("hkma_circular",), "hkma_circular"),
    (("hkma_msb",), "central_bank_statistics"),
    (("financial_stability", "financial stability"), "financial_stability_report"),
    (("supervision_and_regulation", "supervision and regulation"), "supervision_regulation_report"),
    (("dfast", "stress_test", "stress test"), "stress_test_report"),
    (("monetary_policy", "monetary policy"), "monetary_policy_report"),
    (("validation", "checks", "assurance_directory"), "regulatory_validation_dataset"),
    (
        ("basel", "branch_return", "disclosure_template", "arac_tool", "reporting_frozen"),
        "regulatory_reporting_template",
    ),
    (
        (
            "ofsi",
            "sanctions",
            "breach_form",
            "licence_application",
            "frozen_asset",
            "immobilised_asset",
        ),
        "sanctions_compliance_form",
    ),
    (("framework_document", "hmt_framework"), "regulatory_framework"),
    (("mssb", "money_smart", "money smart"), "regulatory_training_deck"),
    (("transcript", "earnings call"), "earnings_transcript"),
    (("press_release", "press release", "earnings release"), "earnings_press_release"),
    (("slides", "presentation", "deck"), "earnings_presentation"),
    (("shareholder", "ltr", "annual letter"), "shareholder_letter"),
    (
        ("consolidated_financial", "financial_statements", "balance sheet"),
        "financial_statement_pdf",
    ),
    (("chart", "gdp", "inflation", "cpi", "owid"), "macro_chart"),
    (("contract", "agreement", "msa"), "contract"),
    (("invoice", "receipt", "billing"), "invoice"),
    (("email", "memo"), "email_memo"),
]

_COMPANY_RULES: list[tuple[tuple[str, ...], str]] = [
    (("msft", "microsoft"), "Microsoft"),
    (("aapl", "apple"), "Apple"),
    (("berkshire", "brk"), "Berkshire Hathaway"),
    (("blk", "blackrock"), "BlackRock"),
    (("visa",), "Visa"),
    (("_ma_", "mastercard"), "Mastercard"),
    (("axp", "american express"), "American Express"),
    (("schw", "schwab"), "Charles Schwab"),
    (("spgi", "s&p global"), "S&P Global"),
    (("mco", "moody"), "Moody's"),
    (("nvda", "nvidia"), "NVIDIA"),
    (("googl", "alphabet", "google"), "Alphabet"),
    (("federalreserve", "fed_"), "Federal Reserve"),
    (("fdic",), "FDIC"),
    (("hkma_", "hong kong monetary"), "HKMA"),
    (("boe_", "bank of england", "prudential regulation authority"), "Bank of England PRA"),
    (("eba_", "european banking"), "European Banking Authority"),
    (("fca_", "financial conduct"), "UK FCA"),
    (("fsoc_",), "U.S. Treasury FSOC"),
    (("dbt_",), "UK Dept for Business & Trade"),
    (("uk_insolvency", "insolvency_service"), "UK Insolvency Service"),
    (("ofsi",), "HM Treasury OFSI"),
    (("hmt_", "hm treasury"), "HM Treasury"),
    (("bis_", "basel committee"), "BIS Basel Committee"),
    (("sec_afr", "securities and exchange commission"), "U.S. SEC"),
    (("worldbank", "world bank", "owid"), "World Bank"),
]


class _LLMMetadataSuggestion(BaseModel):
    title: str | None = Field(default=None, description="Concise document title")
    doc_type: str | None = Field(default=None, description="Document category slug")
    company: str | None = Field(default=None, description="Primary organization name")
    fiscal_period: str | None = Field(default=None, description="e.g., FY26 Q4 or 2025")
    doc_date: str | None = Field(default=None, description="ISO date YYYY-MM-DD if known")


def _extract_date_from_text(text: str) -> date | None:
    if m := _ISO_DATE_RE.search(text):
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    if m := _US_DATE_RE.search(text):
        try:
            month = _MONTHS[m.group(1).lower()]
            return date(int(m.group(3)), month, int(m.group(2)))
        except (ValueError, KeyError):
            pass
    return None


def _normalize_fiscal_period(raw: str) -> str:
    cleaned = re.sub(r"[\s_]+", " ", raw.upper().strip())
    # Normalize "Q4 FY26" -> "FY26 Q4"
    if m := re.match(r"^(Q[1-4])\s*(FY\d{2,4})$", cleaned):
        return f"{m.group(2)} {m.group(1)}"
    return cleaned


def _infer_title(doc: RawDocument) -> str:
    if doc.metadata.email_subject:
        return f"Email: {doc.metadata.email_subject}"
    for line in doc.content.splitlines()[:15]:
        s = line.strip()
        if s.startswith("# "):
            candidate = s[2:].strip()
            if len(candidate) >= 4:
                return candidate[:160]
    if doc.metadata.title and len(doc.metadata.title) >= 4:
        return doc.metadata.title[:160]
    return Path(doc.metadata.source_path).stem.replace("_", " ").title()


def _infer_doc_type(doc: RawDocument) -> str | None:
    if doc.metadata.doc_type:
        return doc.metadata.doc_type
    if doc.metadata.file_format in {"msg", "eml"}:
        return "email_memo"
    haystack = (
        f"{Path(doc.metadata.source_path).name} {doc.metadata.title} {doc.content[:600]}".lower()
    )
    for keywords, label in _DOC_TYPE_RULES:
        if any(kw in haystack for kw in keywords):
            return label
    return f"{doc.metadata.file_format}_document"


def _infer_company(doc: RawDocument) -> str | None:
    if doc.metadata.company:
        return doc.metadata.company
    haystack = (
        f"{Path(doc.metadata.source_path).name} {doc.metadata.title} {doc.content[:500]}".lower()
    )
    for keywords, name in _COMPANY_RULES:
        if any(kw in haystack for kw in keywords):
            return name
    return None


def enrich_metadata(
    doc: RawDocument,
    manifest_date: str | None = None,
    llm: BaseChatModel | None = None,
    use_llm_fallback: bool = False,
) -> RawDocument:
    """Populate normalized metadata fields using regex rules (+ optional LangChain LLM fallback)."""
    meta = doc.metadata
    meta.title = _infer_title(doc)
    meta.doc_type = _infer_doc_type(doc)
    meta.company = _infer_company(doc)

    # Date extraction priority: explicit manifest date -> raw email header -> content text
    if meta.doc_date is None and manifest_date:
        with contextlib.suppress(ValueError):
            meta.doc_date = date.fromisoformat(manifest_date)
    if meta.doc_date is None and meta.extra.get("raw_date_header"):
        meta.doc_date = _extract_date_from_text(str(meta.extra["raw_date_header"]))
    if meta.doc_date is None:
        meta.doc_date = _extract_date_from_text(
            f"{Path(meta.source_path).name} {doc.content[:2500]}"
        )

    # Fiscal period extraction
    if not meta.fiscal_period:
        sample = f"{Path(meta.source_path).name} {meta.title} {doc.content[:1200]}"
        if m := _FISCAL_RE.search(sample):
            meta.fiscal_period = _normalize_fiscal_period(m.group(1))

    # Optional structured LLM fallback when critical metadata fields remain missing
    if use_llm_fallback and llm is not None and (meta.doc_date is None or meta.company is None):
        try:
            structured = llm.with_structured_output(_LLMMetadataSuggestion)
            prompt = (
                "Extract structured metadata from this document header snippet.\n"
                f"Filename: {Path(meta.source_path).name}\n\n{doc.content[:2000]}"
            )
            suggestion = structured.invoke(prompt)
            if isinstance(suggestion, _LLMMetadataSuggestion):
                meta.title = meta.title or suggestion.title or meta.title
                meta.company = meta.company or suggestion.company
                meta.doc_type = meta.doc_type or suggestion.doc_type
                meta.fiscal_period = meta.fiscal_period or suggestion.fiscal_period
                if meta.doc_date is None and suggestion.doc_date:
                    with contextlib.suppress(ValueError):
                        meta.doc_date = date.fromisoformat(suggestion.doc_date)
        except Exception as exc:
            logger.debug("LLM metadata fallback failed for %s: %s", doc.doc_id, exc)

    return doc
