"""Download real, public finance & business documents in multiple complex formats.

Formats covered:
- XLSX: Official SEC EDGAR Form 10-K XBRL Financial_Report.xlsx (MSFT, AAPL)
- PPTX: Official Microsoft Investor Relations earnings slide decks (FY26 Q4 & Q1)
- DOCX: Official Microsoft Investor Relations press releases & earnings call transcript
- PDF:  Apple Consolidated Financial Statements + Berkshire Hathaway Annual Letters
- PNG:  Public World Bank / Our World in Data macroeconomic charts
- MSG:  Real binary Outlook OLE2 .msg files (attachments, HTML/RTF, inline images, Unicode)

All downloaded files are recorded with SHA-256 checksums and provenance in
``data/raw/manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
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


SEC_HEADERS = {"User-Agent": "EnterpriseFinanceRAGDemo/1.0 (research-demo@example.com)"}
WEB_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; EnterpriseFinanceRAGDemo/1.0)"}

CORPUS_ITEMS: list[CorpusItem] = [
    # --- Excel (.xlsx): Official SEC EDGAR 10-K Financial Workbooks ---
    # Note: SEC EDGAR generated Financial_Report.xlsx through FY2024 10-K filings.
    CorpusItem(
        filename="msft_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing",
        company="Microsoft",
        doc_type="10k_financials",
        doc_date="2024-07-30",
        description="Official SEC EDGAR Microsoft FY2024 Form 10-K XBRL multi-sheet Excel workbook (income statement, balance sheet, cash flows, footnotes).",
        headers=SEC_HEADERS,
    ),
    CorpusItem(
        filename="aapl_fy24_10k_financial_report.xlsx",
        url="https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/Financial_Report.xlsx",
        file_format="xlsx",
        category="sec_filing",
        company="Apple",
        doc_type="10k_financials",
        doc_date="2024-11-01",
        description="Official SEC EDGAR Apple FY2024 Form 10-K XBRL multi-sheet Excel workbook.",
        headers=SEC_HEADERS,
    ),
    # --- PowerPoint (.pptx): Official Microsoft IR Earnings Decks (charts + images + notes) ---
    CorpusItem(
        filename="msft_fy26_q4_slides.pptx",
        url="https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/SlidesFY26Q4.pptx",
        file_format="pptx",
        category="investor_relations",
        company="Microsoft",
        doc_type="earnings_presentation",
        doc_date="2026-07-29",
        description="Microsoft FY26 Q4 official earnings call slide deck with native charts, tables, and embedded images.",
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
        description="Microsoft FY26 Q1 official earnings call slide deck for cross-quarter trend comparison.",
        headers=WEB_HEADERS,
    ),
    # --- Word (.docx): Official Microsoft IR Press Releases & Transcript ---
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
        description="Microsoft FY26 Q1 earnings press release for QoQ/YoY comparison and boilerplate dedup testing.",
        headers=WEB_HEADERS,
    ),
    # --- PDF (.pdf): Apple Consolidated Statements + Berkshire Hathaway Annual Letters ---
    CorpusItem(
        filename="apple_fy25_q4_consolidated_financial_statements.pdf",
        url="https://www.apple.com/newsroom/pdfs/fy2025-q4/FY25_Q4_Consolidated_Financial_Statements.pdf",
        file_format="pdf",
        category="investor_relations",
        company="Apple",
        doc_type="financial_statement_pdf",
        doc_date="2025-10-30",
        description="Apple FY25 Q4 official Consolidated Financial Statements PDF with dense tabular financial reports.",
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
    # --- Images (.png): Macroeconomic Financial Charts ---
    CorpusItem(
        filename="worldbank_gdp_per_capita_chart.png",
        url="https://ourworldindata.org/grapher/gdp-per-capita-worldbank.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="World Bank GDP per capita chart (Our World in Data) for OCR & Vision-LLM chart extraction.",
        headers=WEB_HEADERS,
    ),
    CorpusItem(
        filename="owid_inflation_consumer_prices_chart.png",
        url="https://ourworldindata.org/grapher/inflation-of-consumer-prices.png",
        file_format="png",
        category="macroeconomics",
        company="World Bank",
        doc_type="macro_chart",
        doc_date="2026-01-01",
        description="Global consumer price inflation chart (Our World in Data) for visual trend Q&A.",
        headers=WEB_HEADERS,
        required=False,
    ),
    # --- Outlook Email (.msg): Real Binary OLE2 .msg Files with Attachments & Inline Images ---
    CorpusItem(
        filename="msg_forward_with_attachments_and_images.msg",
        url="https://raw.githubusercontent.com/bbottema/outlook-message-parser/master/src/test/resources/test-messages/forward%20with%20attachments%20and%20embedded%20images.msg",
        file_format="msg",
        category="outlook_email_fixture",
        company="Public Test Fixture",
        doc_type="email_memo",
        doc_date="2024-01-01",
        description="Real binary Outlook .msg (from open-source bbottema/outlook-message-parser suite) containing forwarded chain, attachments, and embedded images.",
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
        description="Real binary Outlook .msg containing HTML body, reply-to header, attachment, and inline CID image.",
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
        description="Real binary Outlook .msg (from TeamMsgExtractor/msg-extractor suite) verifying Unicode header decoding.",
        headers=WEB_HEADERS,
    ),
]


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


def download_corpus(force: bool = False) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, object]] = []
    failures = 0

    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        for item in CORPUS_ITEMS:
            dest = RAW_DIR / item.filename
            if dest.exists() and not force and _validate_magic_bytes(dest, item.file_format):
                size = dest.stat().st_size
                sha = _sha256_file(dest)
                print(f"[SKIP] {item.filename} ({size:,} bytes, already valid)")
                manifest_entries.append(
                    {
                        **{k: v for k, v in asdict(item).items() if k != "headers"},
                        "size_bytes": size,
                        "sha256": sha,
                        "downloaded_at": datetime.now(UTC).isoformat(),
                        "status": "cached",
                    }
                )
                continue

            print(f"[GET]  {item.filename} <- {item.url}")
            try:
                resp = client.get(item.url, headers=item.headers or WEB_HEADERS)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
                if not _validate_magic_bytes(dest, item.file_format):
                    dest.unlink(missing_ok=True)
                    raise ValueError(
                        f"Downloaded bytes do not match expected {item.file_format} magic header "
                        f"(content-type={resp.headers.get('content-type')})"
                    )
                size = len(resp.content)
                sha = _sha256_file(dest)
                print(f"[OK]   {item.filename} ({size:,} bytes, sha256={sha[:12]}...)")
                manifest_entries.append(
                    {
                        **{k: v for k, v in asdict(item).items() if k != "headers"},
                        "size_bytes": size,
                        "sha256": sha,
                        "content_type": resp.headers.get("content-type", ""),
                        "downloaded_at": datetime.now(UTC).isoformat(),
                        "status": "downloaded",
                    }
                )
            except Exception as exc:
                tag = "ERROR" if item.required else "WARN"
                print(f"[{tag}] {item.filename}: {exc}")
                if item.required:
                    failures += 1

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_files": len(manifest_entries),
        "files": manifest_entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nManifest written to {MANIFEST_PATH} ({len(manifest_entries)} files, {failures} required failures)."
    )
    return 1 if failures else 0


if __name__ == "__main__":
    force_flag = "--force" in sys.argv[1:]
    raise SystemExit(download_corpus(force=force_flag))
