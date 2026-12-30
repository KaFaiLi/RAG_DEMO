"""Metadata extraction via deterministic rules with optional LangChain LLM fallback."""

from __future__ import annotations

import contextlib
import logging
import re
from datetime import date
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from src.chunking.table_splitter import is_separator_line, is_table_line, split_md_row
from src.indexing.entity_registry import CompanyEntityRegistry, match_company
from src.schemas import (
    RawDocument,
    format_fiscal_period_display,
    normalize_fiscal_period_key,
)

logger = logging.getLogger(__name__)

_ISO_DATE_RE = re.compile(r"\b(20\d{2})[-/_](0[1-9]|1[0-2])[-/_](0[1-9]|[12]\d|3[01])\b")
_US_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),?\s+(20\d{2})\b",
    re.IGNORECASE,
)
_FISCAL_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"(?:FY|Fiscal(?:\s+Year)?)[\s_\-'’]?(?:20[0-3]\d|[1-3]\d)[\s_\-]?Q[1-4]"
    r"|Q[1-4][\s_\-]?(?:FY|Fiscal(?:\s+Year)?)[\s_\-'’]?(?:20[0-3]\d|[1-3]\d)"
    r"|[1-4]Q[\s_\-]?FY[\s_\-'’]?(?:20[0-3]\d|[1-3]\d)"
    r"|(?:FY|Fiscal(?:\s+Year)?)[\s_\-'’]?(?:20[0-3]\d|[1-3]\d)[\s_\-]?(?:H[12]|[12]H)"
    r"|(?:H[12]|[12]H)[\s_\-]?(?:FY|Fiscal(?:\s+Year)?)[\s_\-'’]?(?:20[0-3]\d|[1-3]\d)"
    r"|(?:FY|Fiscal(?:\s+Year)?)[\s_\-'’]?(?:20[0-3]\d|[1-3]\d)"
    r"|Q[1-4][\s_\-'’]+(?:20[0-3]\d|[1-3]\d)"
    r"|20[0-3]\d[\s_\-]?Q[1-4]"
    r"|[1-4]Q[\s_\-'’]?(?:20[0-3]\d|[1-3]\d)"
    r"|(?:H[12]|[12]H)[\s_\-'’]?(?:20[0-3]\d|[1-3]\d)"
    r"|20[0-3]\d[\s_\-]?(?:H[12]|[12]H)"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_HEADER_YEAR_RE = re.compile(r"(?<![A-Za-z0-9])(20[0-3]\d)(?![A-Za-z0-9])")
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
    return format_fiscal_period_display(raw)


def _extract_comparative_table_header_periods(
    text: str,
    *,
    primary_period: str | None = None,
) -> list[str]:
    """Extract comparative year columns from Markdown table headers (e.g. ``| Metric | 2025 | 2024 |``)."""
    lines = text.splitlines()
    if len(lines) < 2:
        return []
    use_fy_prefix = bool(primary_period and primary_period.strip().upper().startswith("FY"))
    found: list[str] = []
    for idx in range(len(lines) - 1):
        hdr = lines[idx]
        if not is_table_line(hdr) or is_separator_line(hdr):
            continue
        if not is_separator_line(lines[idx + 1]):
            continue
        header_is_fiscal = use_fy_prefix or "fiscal" in hdr.lower()
        row_years: list[str] = []
        for cell in split_md_row(hdr):
            stripped = cell.strip()
            if not stripped or _FISCAL_RE.search(stripped):
                continue
            for m in _HEADER_YEAR_RE.finditer(stripped):
                yr = m.group(1)
                if yr not in row_years:
                    row_years.append(yr)
        if len(row_years) >= 2:
            for yr in row_years:
                found.append(f"FY{yr[2:]}" if header_is_fiscal else yr)
    return found


def merge_fiscal_periods(
    *groups: list[str] | tuple[str, ...],
    max_periods: int = 24,
) -> list[str]:
    """Deduplicate fiscal periods by normalized key while preserving first-seen order."""
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for raw in group:
            cleaned = raw.strip()
            if not cleaned:
                continue
            key = normalize_fiscal_period_key(cleaned)
            if key is None or key in seen:
                continue
            seen.add(key)
            merged.append(cleaned)
            if len(merged) >= max_periods:
                return merged
    return merged


def extract_fiscal_periods(
    text: str,
    *,
    primary_period: str | None = None,
    max_periods: int = 24,
) -> list[str]:
    """Extract ordered unique canonical fiscal/calendar period labels from text & table headers."""
    if not text:
        return []
    extracted: list[str] = []
    seen: set[str] = set()

    def _add(raw_val: str) -> bool:
        display = _normalize_fiscal_period(raw_val)
        key = normalize_fiscal_period_key(display)
        if key is None or key in seen:
            return False
        seen.add(key)
        extracted.append(display)
        return len(extracted) >= max_periods

    for m in _FISCAL_RE.finditer(text):
        if _add(m.group(1)):
            return extracted

    for tbl_period in _extract_comparative_table_header_periods(
        text, primary_period=primary_period
    ):
        if _add(tbl_period):
            return extracted

    return extracted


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


def _infer_company(
    doc: RawDocument,
    registry: CompanyEntityRegistry | None = None,
) -> str | None:
    if doc.metadata.company:
        return doc.metadata.company
    haystack = (
        f"{Path(doc.metadata.source_path).name} {doc.metadata.title} {doc.content[:500]}".lower()
    )
    return match_company(haystack, registry=registry)


def enrich_metadata(
    doc: RawDocument,
    manifest_date: str | None = None,
    llm: BaseChatModel | None = None,
    use_llm_fallback: bool = False,
    entity_registry: CompanyEntityRegistry | None = None,
) -> RawDocument:
    """Populate normalized metadata fields using regex rules (+ optional LangChain LLM fallback)."""
    meta = doc.metadata
    meta.title = _infer_title(doc)
    meta.doc_type = _infer_doc_type(doc)
    meta.company = _infer_company(doc, registry=entity_registry)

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

    # Fiscal period extraction (primary scalar + multi-valued covered periods)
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
                if not meta.fiscal_period and suggestion.fiscal_period:
                    meta.fiscal_period = _normalize_fiscal_period(suggestion.fiscal_period)
                if meta.doc_date is None and suggestion.doc_date:
                    with contextlib.suppress(ValueError):
                        meta.doc_date = date.fromisoformat(suggestion.doc_date)
        except Exception as exc:
            logger.debug("LLM metadata fallback failed for %s: %s", doc.doc_id, exc)

    doc_periods = extract_fiscal_periods(
        f"{Path(meta.source_path).name}\n{meta.title}\n{doc.content}",
        primary_period=meta.fiscal_period,
    )
    primary_list = [meta.fiscal_period] if meta.fiscal_period else []
    meta.fiscal_periods = merge_fiscal_periods(primary_list, meta.fiscal_periods, doc_periods)

    return doc
