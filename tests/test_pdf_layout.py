"""Offline tests for generic layout-aware PDF parsing (src/preprocessing/pdf_layout.py)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from PIL import Image, ImageDraw
from src.config import PdfParsingConfig
from src.preprocessing.ocr_parser import parse_pdf_document


def _make_chart_png(width: int = 400, height: int = 300) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 40, 100, 260], fill=(30, 90, 180))
    draw.rectangle([140, 80, 220, 260], fill=(40, 140, 90))
    draw.rectangle([260, 120, 340, 260], fill=(200, 80, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _draw_ruled_table(
    page: Any,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
    fontsize: float = 10.0,
) -> None:
    """Draw a bordered table onto a PyMuPDF page with crisp grid lines and cell text."""
    total_w = sum(col_widths)
    total_h = row_height * len(rows)
    shape = page.new_shape()
    # Horizontal lines
    for r in range(len(rows) + 1):
        y = y0 + r * row_height
        shape.draw_line(pymupdf.Point(x0, y), pymupdf.Point(x0 + total_w, y))
    # Vertical lines
    cx = x0
    for c in range(len(col_widths) + 1):
        shape.draw_line(pymupdf.Point(cx, y0), pymupdf.Point(cx, y0 + total_h))
        if c < len(col_widths):
            cx += col_widths[c]
    shape.finish(color=(0, 0, 0), width=0.8)
    shape.commit()

    for r_idx, row in enumerate(rows):
        cx = x0
        for c_idx, cell in enumerate(row):
            rect = pymupdf.Rect(
                cx + 4,
                y0 + r_idx * row_height + 4,
                cx + col_widths[c_idx] - 4,
                y0 + (r_idx + 1) * row_height - 2,
            )
            page.insert_textbox(rect, cell, fontsize=fontsize, fontname="helv")
            cx += col_widths[c_idx]


def test_pdf_two_column_reading_order_and_headings(tmp_path: Path) -> None:
    pdf_path = tmp_path / "two_col.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Full-width large heading at top
    page.insert_text((50, 60), "Quarterly Market Outlook", fontsize=18, fontname="helv")

    # Left column lines (x = 50..270)
    for i in range(6):
        page.insert_text(
            (50, 120 + i * 24),
            f"LEFT_COL_LINE_{i} discussing earnings momentum.",
            fontsize=10,
            fontname="helv",
        )

    # Right column lines (x = 330..560)
    for i in range(6):
        page.insert_text(
            (330, 120 + i * 24),
            f"RIGHT_COL_LINE_{i} covering fixed income spreads.",
            fontsize=10,
            fontname="helv",
        )

    # Full-width footer paragraph below both columns
    page.insert_text(
        (50, 320),
        "BOTTOM_SPAN_SUMMARY across both equity and credit markets for the full fiscal year.",
        fontsize=10,
        fontname="helv",
    )
    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_pdf_document(pdf_path, "two_col", tmp_path / "imgs")
    assert "### Quarterly Market Outlook" in parsed.content
    # Every left-column line must appear before the first right-column line.
    assert parsed.content.index("LEFT_COL_LINE_5") < parsed.content.index("RIGHT_COL_LINE_0")
    assert parsed.content.index("RIGHT_COL_LINE_5") < parsed.content.index("BOTTOM_SPAN_SUMMARY")
    assert parsed.metadata.extra["pdf_page_kinds"]["digital"] == 1


def test_pdf_ruled_table_deduplicated_against_prose(tmp_path: Path) -> None:
    pdf_path = tmp_path / "ruled_table.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 60), "INTRO_SENTENCE summarizing quarterly segment revenue.", fontsize=11)
    _draw_ruled_table(
        page,
        x0=50,
        y0=100,
        col_widths=[160, 100, 100],
        row_height=28,
        rows=[
            ["Segment", "FY2025", "FY2026"],
            ["Intelligent Cloud", "96,800", "118,450"],
            ["Productivity", "79,200", "88,910"],
        ],
    )
    page.insert_text(
        (50, 240), "OUTRO_SENTENCE noting strong cloud operating leverage.", fontsize=11
    )
    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_pdf_document(pdf_path, "ruled_table", tmp_path / "imgs")
    assert parsed.metadata.has_tables is True
    assert parsed.metadata.extra["pdf_tables_detected"] == 1
    assert "| Segment | FY2025 | FY2026 |" in parsed.content
    # Unique table values must appear ONCE (inside Markdown table, not duplicated as prose).
    assert parsed.content.count("118,450") == 1
    assert parsed.content.count("88,910") == 1
    # Reading order preserved: intro -> table -> outro
    assert (
        parsed.content.index("INTRO_SENTENCE")
        < parsed.content.index("| Segment | FY2025 | FY2026 |")
        < parsed.content.index("OUTRO_SENTENCE")
    )


def test_pdf_borderless_numeric_table_accepted_vs_prose_rejected(tmp_path: Path) -> None:
    # 1) Borderless numeric financial table (aligned columns, no grid lines)
    tbl_pdf = tmp_path / "borderless_num.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 50), "Summary of annual financial metrics (in millions):", fontsize=11)
    rows = [
        ("Metric", "FY2024", "FY2025", "YoY"),
        ("Revenue", "$211,915", "$245,122", "15.7%"),
        ("Operating Inc", "$88,523", "$109,433", "23.6%"),
        ("Net Income", "$72,361", "$88,136", "21.8%"),
    ]
    xs = [50, 200, 310, 420]
    for r_i, r in enumerate(rows):
        y = 100 + r_i * 22
        for x, val in zip(xs, r, strict=False):
            page.insert_text((x, y), val, fontsize=10)
    doc.save(str(tbl_pdf))
    doc.close()

    parsed_num = parse_pdf_document(tbl_pdf, "borderless_num", tmp_path / "imgs1")
    assert parsed_num.metadata.has_tables is True
    assert "| Metric | FY2024 | FY2025 | YoY |" in parsed_num.content
    assert parsed_num.content.count("$245,122") == 1

    # 2) Two-column narrative prose (no numbers) must NOT be falsely classified as a table.
    prose_pdf = tmp_path / "aligned_prose.pdf"
    doc2 = pymupdf.open()
    page2 = doc2.new_page(width=612, height=792)
    left_lines = [
        "Management continues to invest in enterprise cloud infrastructure globally.",
        "Customer adoption of artificial intelligence copilots expanded broadly.",
        "Operating discipline supported resilient margins across product lines.",
        "Capital allocation prioritizes organic innovation and shareholder returns.",
    ]
    right_lines = [
        "Regulatory compliance frameworks remain central to financial governance.",
        "Board oversight covers cybersecurity resilience and operational continuity.",
        "Supply chain diversification mitigates regional manufacturing bottlenecks.",
        "Long term sustainability commitments guide datacenter energy procurement.",
    ]
    for i, (lt, rt) in enumerate(zip(left_lines, right_lines, strict=False)):
        y = 100 + i * 20
        page2.insert_text((40, y), lt, fontsize=9)
        page2.insert_text((320, y), rt, fontsize=9)
    doc2.save(str(prose_pdf))
    doc2.close()

    parsed_prose = parse_pdf_document(prose_pdf, "aligned_prose", tmp_path / "imgs2")
    assert parsed_prose.metadata.has_tables is False
    assert "### Extracted Table" not in parsed_prose.content


def test_pdf_running_headers_footers_and_page_numbers_removed(tmp_path: Path) -> None:
    pdf_path = tmp_path / "running_hf.pdf"
    doc = pymupdf.open()
    for p in range(1, 5):
        page = doc.new_page(width=612, height=792)
        # Top margin (y <= 63)
        page.insert_text((50, 30), "ACME CORP - CONFIDENTIAL ANNUAL REPORT", fontsize=9)
        # Main body
        page.insert_text(
            (50, 200),
            f"UNIQUE_BODY_CONTENT_PAGE_{p} covering core financial operations and liquidity.",
            fontsize=11,
        )
        # Bottom margin (y >= 729)
        page.insert_text((50, 760), f"Page {p} of 4", fontsize=9)
        page.insert_text((350, 760), "Copyright 2026 Acme Holdings", fontsize=9)
    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_pdf_document(pdf_path, "running_hf", tmp_path / "imgs")
    assert "ACME CORP - CONFIDENTIAL ANNUAL REPORT" not in parsed.content
    assert "Copyright 2026 Acme Holdings" not in parsed.content
    assert "Page 2 of 4" not in parsed.content
    assert parsed.metadata.extra["pdf_running_lines_removed"] >= 12
    for p in range(1, 5):
        assert f"UNIQUE_BODY_CONTENT_PAGE_{p}" in parsed.content


def test_pdf_scanned_and_hybrid_pages_rasterized(tmp_path: Path) -> None:
    # 1) Image-only scanned page
    scanned_pdf = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(pymupdf.Rect(50, 50, 560, 740), stream=_make_chart_png(500, 680))
    doc.save(str(scanned_pdf))
    doc.close()

    parsed_scan = parse_pdf_document(scanned_pdf, "scanned", tmp_path / "imgs_scan")
    assert parsed_scan.metadata.extra["pdf_page_kinds"]["scanned"] == 1
    assert len(parsed_scan.images) == 1
    assert parsed_scan.images[0].source_location == "scanned_page_1"
    assert "[IMAGE_REF:" in parsed_scan.content

    # 2) Hybrid page: meaningful text + large chart covering >= 50% of page area
    hybrid_pdf = tmp_path / "hybrid.pdf"
    doc2 = pymupdf.open()
    page2 = doc2.new_page(width=612, height=792)
    page2.insert_text(
        (50, 50),
        "Revenue trajectory accelerated over three consecutive quarters driven by cloud adoption.",
        fontsize=11,
    )
    page2.insert_image(pymupdf.Rect(30, 90, 580, 750), stream=_make_chart_png(550, 660))
    doc2.save(str(hybrid_pdf))
    doc2.close()

    parsed_hyb = parse_pdf_document(hybrid_pdf, "hybrid", tmp_path / "imgs_hyb")
    assert parsed_hyb.metadata.extra["pdf_page_kinds"]["hybrid"] == 1
    assert "Revenue trajectory accelerated" in parsed_hyb.content
    assert any(img.source_location == "page_render_1" for img in parsed_hyb.images)


def test_pdf_cross_page_table_continuation_carries_header(tmp_path: Path) -> None:
    pdf_path = tmp_path / "cross_page_tbl.pdf"
    doc = pymupdf.open()

    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(
        (50, 50), "Schedule of Debt Maturities across upcoming fiscal periods:", fontsize=11
    )
    _draw_ruled_table(
        p1,
        x0=50,
        y0=100,
        col_widths=[160, 120, 120],
        row_height=28,
        rows=[
            ["Facility", "Principal", "Maturity"],
            ["Senior Notes A", "$2,500M", "2027"],
            ["Senior Notes B", "$3,100M", "2028"],
        ],
    )

    p2 = doc.new_page(width=612, height=792)
    # Continuation table at top of page 2 with NO repeated header row
    _draw_ruled_table(
        p2,
        x0=50,
        y0=60,
        col_widths=[160, 120, 120],
        row_height=28,
        rows=[
            ["Senior Notes C", "$4,000M", "2029"],
            ["Senior Notes D", "$5,200M", "2030"],
        ],
    )
    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_pdf_document(pdf_path, "cross_page_tbl", tmp_path / "imgs")
    assert "(continued from page 1)" in parsed.content
    # Page 2 table must inherit the page 1 header row!
    page2_section = parsed.content.split("## Page 2", maxsplit=1)[1]
    assert "| Facility | Principal | Maturity |" in page2_section
    assert "| Senior Notes C | $4,000M | 2029 |" in page2_section


def test_pdf_encrypted_raises_value_error(tmp_path: Path) -> None:
    pdf_path = tmp_path / "secret.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Confidential financial projections.", fontsize=11)
    doc.save(
        str(pdf_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner456",
    )
    doc.close()

    with pytest.raises(ValueError, match="encrypted"):
        parse_pdf_document(pdf_path, "secret", tmp_path / "imgs")


def test_pdf_per_page_fallback_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_path = tmp_path / "fallback.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 60),
        "PAGE_ONE_FALLBACK_TEXT remains readable even when table detection throws an error.",
        fontsize=11,
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 60),
        "PAGE_TWO_CLEAN_TEXT parses normally through the standard layout pipeline.",
        fontsize=11,
    )
    doc.save(str(pdf_path))
    doc.close()

    from src.preprocessing import pdf_layout

    calls = [0]
    orig = pdf_layout._extract_page_tables

    def _boom_on_first(page: Any, options: PdfParsingConfig, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("simulated layout failure")
        return orig(page, options, **kwargs)

    monkeypatch.setattr(pdf_layout, "_extract_page_tables", _boom_on_first)

    parsed = parse_pdf_document(pdf_path, "fallback", tmp_path / "imgs")
    assert parsed.metadata.extra["pdf_fallback_pages"] == [1]
    assert "PAGE_ONE_FALLBACK_TEXT" in parsed.content
    assert "PAGE_TWO_CLEAN_TEXT" in parsed.content


def test_pdf_garbled_encoding_and_vector_chart_classification(tmp_path: Path) -> None:
    # 1) Garbled font encoding (many (cid:N) glyphs) -> drop garbage text & rasterize as scanned
    garbled_pdf = tmp_path / "garbled.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(
        (50, 100),
        "(cid:12)(cid:45)(cid:99)(cid:101)(cid:102)(cid:103)(cid:104)(cid:105)(cid:106) ok",
        fontsize=11,
    )
    doc.save(str(garbled_pdf))
    doc.close()

    parsed_g = parse_pdf_document(garbled_pdf, "garbled", tmp_path / "imgs_g")
    assert parsed_g.metadata.extra["pdf_page_kinds"]["scanned"] == 1
    assert "(cid:12)" not in parsed_g.content
    assert any(img.source_location == "scanned_page_1" for img in parsed_g.images)

    # 2) Vector-drawn chart (dense non-table paths + clean text) -> classified as hybrid
    vec_pdf = tmp_path / "vector_chart.pdf"
    doc2 = pymupdf.open()
    p2 = doc2.new_page(width=612, height=792)
    p2.insert_text(
        (50, 60),
        "Quarterly revenue vector chart illustrating consistent cloud momentum across regions.",
        fontsize=11,
    )
    for i in range(170):
        shape = p2.new_shape()
        x = 50 + (i % 50) * 8
        y = 120 + (i // 50) * 40
        shape.draw_line(pymupdf.Point(x, y), pymupdf.Point(x + 5, y + 25))
        shape.finish(color=(0.2, 0.4, 0.8), width=1.0)
        shape.commit()
    doc2.save(str(vec_pdf))
    doc2.close()

    parsed_v = parse_pdf_document(vec_pdf, "vector_chart", tmp_path / "imgs_v")
    assert parsed_v.metadata.extra["pdf_page_kinds"]["hybrid"] == 1
    assert "Quarterly revenue vector chart" in parsed_v.content
    assert any(img.source_location == "vector_chart_page_1" for img in parsed_v.images)
