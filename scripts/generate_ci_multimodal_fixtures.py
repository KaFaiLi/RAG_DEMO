"""Generate small, deterministic synthetic binary multimodal fixtures for CI eval gate.

Outputs 3 compact (<30 KB) files under ``data/eval/ci_corpus/``:
1. ``ci_fin_report_multipage.pdf`` — 2-page PDF with heading + cross-page Basel III capital table.
2. ``ci_segment_workbook.xlsx`` — 2-sheet Excel workbook with ($ in millions) header & row groups.
3. ``ci_board_deck.pptx`` — 3-slide PowerPoint deck with native bar chart + speaker notes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import openpyxl
import pymupdf
from openpyxl.styles import Font
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches
from src.config import PROJECT_ROOT


def _generate_pdf(out_path: Path) -> None:
    doc = pymupdf.open()
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text((50, 56), "Pacific Rim Bank — Basel III Capital Adequacy Report", fontsize=16)
    page1.insert_text(
        (50, 82),
        "Supervisory Pillar 3 disclosure for fiscal year ended December 31, 2025.",
        fontsize=10,
    )
    page1.insert_text((50, 112), "Regulatory Capital Components (FY25)", fontsize=13)

    headers = ["Capital Component", "Tier", "Amount ($B)", "RWA Ratio (%)"]
    page1_rows = [
        ["Common Equity Tier 1 (CET1)", "Tier 1", "48.2", "14.6%"],
        ["Additional Tier 1 (AT1) Notes", "Tier 1", "6.4", "1.9%"],
        ["Total Tier 1 Capital", "Tier 1", "54.6", "16.5%"],
        ["Subordinated Tier 2 Debt", "Tier 2", "9.8", "3.0%"],
        ["General Loan Loss Reserves", "Tier 2", "2.1", "0.6%"],
        ["Total Regulatory Capital", "Total", "66.5", "20.1%"],
    ]
    page2_rows = [
        ["Capital Conservation Buffer", "Buffer", "8.3", "2.5%"],
        ["Countercyclical Capital Buffer (CCyB)", "Buffer", "3.3", "1.0%"],
        ["Domestic Systemically Important Buffer", "Buffer", "5.0", "1.5%"],
        ["Total Combined Buffer Requirement", "Buffer", "16.6", "5.0%"],
        ["Minimum CET1 + Buffers Threshold", "Threshold", "31.4", "9.5%"],
        ["Excess CET1 Headroom Above Minimum", "Headroom", "16.8", "5.1%"],
    ]

    def _draw_table(
        page: pymupdf.Page,
        top_y: float,
        rows: list[list[str]],
        *,
        include_header: bool,
    ) -> None:
        col_xs = [50.0, 290.0, 380.0, 470.0, 560.0]
        row_h = 26.0
        all_rows = [headers, *rows] if include_header else rows
        y = top_y
        for r_idx, row in enumerate(all_rows):
            for c_idx, cell in enumerate(row):
                rect = pymupdf.Rect(col_xs[c_idx], y, col_xs[c_idx + 1], y + row_h)
                page.draw_rect(rect, color=(0.2, 0.2, 0.2), width=0.6)
                font_sz = 9.5 if (include_header and r_idx == 0) else 9.0
                page.insert_text((col_xs[c_idx] + 5, y + 17), cell, fontsize=font_sz)
            y += row_h

    _draw_table(page1, 130.0, page1_rows, include_header=True)
    page1.insert_text(
        (50, 340),
        "Note: Risk-Weighted Assets (RWA) totaled $330.4B as of 2025-12-31 under IRB.",
        fontsize=9.5,
    )

    page2 = doc.new_page(width=612, height=792)
    page2.insert_text((50, 56), "Capital Buffers and Headroom Continuation", fontsize=13)
    _draw_table(page2, 82.0, page2_rows, include_header=False)
    page2.insert_text(
        (50, 280),
        "Stress test sensitivity indicates CET1 remains above 11.4% under a 250 bps rate shock.",
        fontsize=10,
    )
    doc.save(str(out_path))
    doc.close()


def _generate_xlsx(out_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Income Statement"

    bold = Font(bold=True)
    ws.append(["Apex Cloud Holdings — Segment Income Statement ($ in millions)"])
    ws["A1"].font = bold
    ws.append(["Line Item", "FY24", "FY25", "YoY Change"])
    for cell in ws[2]:
        cell.font = bold

    rows = [
        ("Cloud Services", None, None, None, True),
        ("Infrastructure Compute", 18400, 23920, "30.0%", False),
        ("Managed AI Platform", 4200, 7140, "70.0%", False),
        ("Cloud Services Subtotal", 22600, 31060, "37.4%", True),
        ("Enterprise Licensing", None, None, None, True),
        ("Perpetual Core Licenses", 9500, 9120, "-4.0%", False),
        ("Support & Maintenance", 6800, 7480, "10.0%", False),
        ("Enterprise Licensing Subtotal", 16300, 16600, "1.8%", True),
        ("Total Consolidated Revenue", 38900, 47660, "22.5%", True),
        ("Consolidated Operating Income", 14200, 18587, "30.9%", True),
    ]
    for label, v24, v25, yoy, is_bold in rows:
        ws.append([label, v24, v25, yoy])
        if is_bold:
            for cell in ws[ws.max_row]:
                cell.font = bold

    notes = wb.create_sheet("Notes")
    notes.append(["Note Reference", "Topic", "Disclosure Summary"])
    notes.append(
        [
            "Note 12",
            "Remaining Performance Obligations",
            "Commercial RPO reached $84,500M ($84.5B) at FY25 year-end, with 42% recognized within 12 months.",
        ]
    )
    notes.append(
        [
            "Note 15",
            "Foreign Exchange Sensitivity",
            "A 5% strengthening of USD reduces annual Cloud Services revenue by approximately $620M.",
        ]
    )
    wb.save(str(out_path))
    wb.close()


def _generate_pptx(out_path: Path) -> None:
    prs = Presentation()
    blank_layout = prs.slide_layouts[1]

    # Slide 1: Executive Summary
    s1 = prs.slides.add_slide(blank_layout)
    if s1.shapes.title:
        s1.shapes.title.text = "Apex Cloud Holdings — FY25 Board Margin Review"
    s1.placeholders[1].text = (
        "Consolidated operating margin expanded 250 bps YoY to 39.0% in FY25.\n"
        "AI platform gross margin improved from 61.5% in Q1 to 68.4% in Q4."
    )

    # Slide 2: Native Bar Chart
    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    if s2.shapes.title:
        s2.shapes.title.text = "Quarterly Operating Margin Progression (FY25)"
    chart_data = CategoryChartData()
    chart_data.categories = ["Q1 FY25", "Q2 FY25", "Q3 FY25", "Q4 FY25"]
    chart_data.add_series("Operating Margin (%)", (36.5, 38.1, 39.4, 41.8))
    chart_data.add_series("Cloud Gross Margin (%)", (68.0, 69.2, 70.5, 72.1))
    s2.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(0.8),
        Inches(1.5),
        Inches(8.2),
        Inches(4.5),
        chart_data,
    )

    # Slide 3: Speaker Notes with FX Hedging Details
    s3 = prs.slides.add_slide(blank_layout)
    if s3.shapes.title:
        s3.shapes.title.text = "FY26 Treasury Outlook & FX Hedging"
    s3.placeholders[1].text = (
        "Treasury hedged 75% of EUR and GBP forecasted FY26 operating cash flows.\n"
        "Target liquidity buffer remains $15.0B in cash and short-term Treasuries."
    )
    notes_frame = s3.notes_slide.notes_text_frame
    assert notes_frame is not None
    notes_frame.text = (
        "CFO speaker notes: Unhedged FX headwinds trimmed Q4 FY25 revenue growth by 110 bps. "
        "Board approved expanding the EUR collar notional ceiling to $4.8B for FY26."
    )

    prs.save(str(out_path))


def generate_all(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "ci_fin_report_multipage.pdf"
    xlsx_path = output_dir / "ci_segment_workbook.xlsx"
    pptx_path = output_dir / "ci_board_deck.pptx"
    _generate_pdf(pdf_path)
    _generate_xlsx(xlsx_path)
    _generate_pptx(pptx_path)
    return [pdf_path, xlsx_path, pptx_path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic multimodal CI eval fixtures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "ci_corpus",
    )
    args = parser.parse_args(argv)
    paths = generate_all(args.output_dir)
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
