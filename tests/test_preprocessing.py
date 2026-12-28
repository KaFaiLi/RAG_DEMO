"""Tests for multimodal document parsing, image enhancement, dedup, metadata & QA sampling."""

from __future__ import annotations

import io
import json
from datetime import date
from email.message import EmailMessage
from pathlib import Path

import openpyxl
from docx import Document as DocxDocument
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches
from src.config import load_config
from src.preprocessing.deduplicator import MinHashDeduplicator
from src.preprocessing.image_processor import (
    detect_table_lines,
    enhance_image_for_ocr,
)
from src.preprocessing.metadata_extractor import enrich_metadata
from src.preprocessing.ocr_parser import rows_to_markdown_table
from src.preprocessing.office_parsers import (
    parse_docx_document,
    parse_eml_document,
    parse_msg_document,
    parse_pptx_document,
    parse_xlsx_document,
)
from src.preprocessing.qa_sampler import export_qa_sample
from src.preprocessing.router import parse_single_file
from src.schemas import DocumentMetadata, RawDocument


def _make_png_bytes(width: int = 240, height: int = 160, draw_grid: bool = False) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    if draw_grid:
        for y in (20, 60, 100, 140):
            draw.line([(10, y), (width - 10, y)], fill=(0, 0, 0), width=2)
        for x in (20, 100, 180):
            draw.line([(x, 15), (x, height - 15)], fill=(0, 0, 0), width=2)
    else:
        draw.rectangle([20, 20, width - 20, height - 20], fill=(40, 100, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_rows_to_markdown_table_escapes_pipes_and_pads() -> None:
    md = rows_to_markdown_table([["Metric", "FY25", "FY26"], ["Rev | Total", "100"]])
    assert "| Metric | FY25 | FY26 |" in md
    assert "| --- | --- | --- |" in md
    assert "| Rev \\| Total | 100 |  |" in md


def test_image_table_detection_and_enhancement() -> None:
    grid_img = Image.open(io.BytesIO(_make_png_bytes(draw_grid=True)))
    solid_img = Image.open(io.BytesIO(_make_png_bytes(draw_grid=False)))
    assert detect_table_lines(grid_img) is True
    assert detect_table_lines(solid_img) is False
    enhanced = enhance_image_for_ocr(grid_img)
    assert enhanced.size == (600, 400)  # 240x160 upscaled by 2.5x cap


def test_parse_xlsx_merged_headers_and_windowing(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws_other = wb.active
    ws_other.title = "Appendix Notes"
    ws_other.append(["Note", "Detail"])
    ws_other.append(["1", "General accounting policy"])

    ws_inc = wb.create_sheet("Income Statement")
    ws_inc.append(["Consolidated Income Statement"])
    ws_inc.merge_cells("A1:C1")
    ws_inc.append(["Line Item", "FY25", "FY26"])
    for i in range(10):
        ws_inc.append([f"Item {i}", 100 + i, 120 + i])

    xlsx_path = tmp_path / "sample_10k.xlsx"
    wb.save(xlsx_path)

    doc = parse_xlsx_document(
        path=xlsx_path,
        doc_id="sample_10k",
        images_root=tmp_path / "images",
        max_rows_per_block=4,
        priority_sheets_first=True,
    )
    assert doc.metadata.file_format == "xlsx"
    assert doc.metadata.has_tables is True
    # Priority sheet comes before Appendix
    assert doc.content.index("Sheet: Income Statement") < doc.content.index("Sheet: Appendix Notes")
    # Repeated header across windowed blocks
    assert doc.content.count("| Line Item | FY25 | FY26 |") >= 3


def test_parse_pptx_table_chart_notes_and_image(tmp_path: Path) -> None:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "FY26 Q4 Cloud Highlights"

    tbl_shape = slide.shapes.add_table(2, 2, Inches(0.5), Inches(1.5), Inches(4), Inches(1))
    tbl_shape.table.cell(0, 0).text = "Segment"
    tbl_shape.table.cell(0, 1).text = "Revenue"
    tbl_shape.table.cell(1, 0).text = "Azure"
    tbl_shape.table.cell(1, 1).text = "$100B"

    chart_data = CategoryChartData()
    chart_data.categories = ["FY25", "FY26"]
    chart_data.add_series("Cloud", (46.8, 59.3))
    slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5), Inches(1.5), Inches(4), Inches(3), chart_data
    )

    img_bytes = _make_png_bytes(draw_grid=True)
    slide.shapes.add_picture(
        io.BytesIO(img_bytes), Inches(0.5), Inches(3.2), Inches(2), Inches(1.3)
    )
    slide.notes_slide.notes_text_frame.text = "Management emphasized strong Azure demand."

    pptx_path = tmp_path / "deck.pptx"
    prs.save(str(pptx_path))

    doc = parse_pptx_document(pptx_path, "deck", tmp_path / "images")
    assert "## Slide 1: FY26 Q4 Cloud Highlights" in doc.content
    assert "| Segment | Revenue |" in doc.content
    assert "| Cloud | 46.8 | 59.3 |" in doc.content
    assert "strong Azure demand" in doc.content
    assert doc.metadata.image_count == 1


def test_parse_docx_preserves_paragraph_table_order(tmp_path: Path) -> None:
    d = DocxDocument()
    d.add_heading("Financial Overview", level=1)
    d.add_paragraph("INTRO_MARKER before table.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Quarter"
    tbl.cell(0, 1).text = "EPS"
    tbl.cell(1, 0).text = "Q4"
    tbl.cell(1, 1).text = "4.81"
    d.add_paragraph("OUTRO_MARKER after table.")

    docx_path = tmp_path / "release.docx"
    d.save(str(docx_path))

    doc = parse_docx_document(docx_path, "release", tmp_path / "images")
    i_intro = doc.content.index("INTRO_MARKER")
    i_tbl = doc.content.index("| Quarter | EPS |")
    i_outro = doc.content.index("OUTRO_MARKER")
    assert i_intro < i_tbl < i_outro
    assert "# Financial Overview" in doc.content


def test_parse_eml_recursive_attachment_and_image(tmp_path: Path) -> None:
    msg = EmailMessage()
    msg["Subject"] = "Q4 Treasury Memo"
    msg["From"] = "cfo@example.com"
    msg["To"] = "ir@example.com"
    msg["Date"] = "Wed, 29 Jul 2026 10:00:00 +0000"
    msg.set_content("Please review the attached revenue summary and chart.")
    msg.add_attachment(
        b"Segment,Rev\nCloud,59.3\n",
        maintype="text",
        subtype="csv",
        filename="summary.csv",
    )
    msg.add_attachment(
        _make_png_bytes(width=200, height=150),
        maintype="image",
        subtype="png",
        filename="chart.png",
    )

    eml_path = tmp_path / "memo.eml"
    eml_path.write_bytes(msg.as_bytes())

    cfg = load_config(
        overrides={
            "project": {
                "images_dir": str(tmp_path / "images"),
                "processed_dir": str(tmp_path / "processed"),
            },
            "preprocessing": {"enable_vision_descriptions": False},
        }
    )
    parsed = parse_single_file(eml_path, cfg)
    assert len(parsed) == 2  # email + recursive CSV attachment
    email_doc = parsed[0]
    csv_doc = parsed[1]
    assert email_doc.metadata.email_subject == "Q4 Treasury Memo"
    assert email_doc.metadata.image_count == 1
    assert csv_doc.metadata.parent_email_doc_id == email_doc.doc_id
    assert "| Segment | Rev |" in csv_doc.content

    direct_eml = parse_eml_document(eml_path, "memo_direct", tmp_path / "img2", tmp_path / "att2")
    assert direct_eml.metadata.attachment_count == 1


def test_parse_real_downloaded_msg_fixture(tmp_path: Path) -> None:
    for rel in (
        "data/raw/msg/msg_forward_with_attachments_and_images.msg",
        "data/raw/msg/msg_new_outlook_html_inline_image.msg",
    ):
        sample = Path(rel)
        if not sample.exists():
            continue
        doc = parse_msg_document(
            path=sample,
            doc_id=sample.stem,
            images_root=tmp_path / "images",
            attachments_root=tmp_path / "att",
        )
        assert doc.metadata.file_format == "msg"
        assert doc.metadata.email_subject is not None
        assert len(doc.content) > 50


def test_minhash_deduplicator_drops_near_duplicate() -> None:
    base_text = (
        "Microsoft reported fourth quarter fiscal year 2026 revenue of ninety billion dollars "
        "representing an eighteen percent increase year over year driven by intelligent cloud "
        "and azure artificial intelligence infrastructure expansion across global enterprise customers "
        "with operating income reaching forty billion six hundred million dollars and microsoft cloud "
        "surpassing fifty nine billion dollars while capital expenditures supported global datacenter capacity."
    )
    near_dup = base_text.replace("eighteen percent", "18 percent")
    distinct = (
        "Berkshire Hathaway holds substantial investments in insurance, freight rail, energy utilities, "
        "and marketable equities with conservative capital allocation principles focused on long term value."
    )
    docs = [
        RawDocument(
            doc_id="d1",
            content=base_text,
            metadata=DocumentMetadata(doc_id="d1", title="D1", source_path="d1.txt"),
        ),
        RawDocument(
            doc_id="d2",
            content=near_dup,
            metadata=DocumentMetadata(doc_id="d2", title="D2", source_path="d2.txt"),
        ),
        RawDocument(
            doc_id="d3",
            content=distinct,
            metadata=DocumentMetadata(doc_id="d3", title="D3", source_path="d3.txt"),
        ),
    ]
    dedup = MinHashDeduplicator(jaccard_threshold=0.80, num_perm=128)
    kept, report = dedup.deduplicate_documents(docs)
    assert [d.doc_id for d in kept] == ["d1", "d3"]
    assert report.dropped_ids == ["d2"]


def test_metadata_extraction_and_qa_sampler(tmp_path: Path) -> None:
    doc = RawDocument(
        doc_id="msft_fy26_q4_press_release",
        content="# Microsoft Cloud FY26 Q4 Earnings Release\n\nJuly 29, 2026\n\n| A | B |\n| --- | --- |\n| 1 | 2 |",
        metadata=DocumentMetadata(
            doc_id="msft_fy26_q4_press_release",
            title="",
            source_path="msft_fy26_q4_press_release.docx",
            file_format="docx",
            has_tables=True,
        ),
    )
    enrich_metadata(doc)
    assert doc.metadata.company == "Microsoft"
    assert doc.metadata.doc_type == "earnings_press_release"
    assert doc.metadata.doc_date == date(2026, 7, 29)
    assert doc.metadata.fiscal_period == "FY26 Q4"

    sample_path = tmp_path / "qa_sample.jsonl"
    records = export_qa_sample([doc] * 25, sample_path, sample_ratio=0.05)
    assert len(records) == 2  # ceil(25 * 0.05)
    lines = sample_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["has_tables"] is True


def test_parse_xlsx_wide_columns_multirow_header_single_col_and_formulas(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()

    # 1) Sheet wider than 24 columns (30 cols) with max_columns=64 keeps all 30 cols.
    ws_wide = wb.active
    ws_wide.title = "Wide Metrics"
    ws_wide.append([f"C{i}" for i in range(1, 31)])
    ws_wide.append([i * 10 for i in range(1, 31)])

    # 2) Two-row merged header ("Three Months Ended" over "2025 | 2024")
    ws_multi = wb.create_sheet("Income MultiHeader")
    ws_multi.append(["Consolidated Statement of Operations"])
    ws_multi.merge_cells("A1:E1")
    ws_multi.append(["Line Item", "Three Months Ended", None, "Nine Months Ended", None])
    ws_multi.merge_cells("B2:C2")
    ws_multi.merge_cells("D2:E2")
    ws_multi.append(["", "2025", "2024", "2025", "2024"])
    ws_multi.append(["Revenue", 100, 90, 300, 270])
    ws_multi.append(["Total", "=SUM(B4:B4)", 90, 300, 270])  # uncached formula

    # 3) Single-column sheet should render as plain lines without duplicating rows.
    ws_single = wb.create_sheet("Notes List")
    ws_single.append(["Note 1: Basis of presentation"])
    ws_single.append(["Note 2: Revenue recognition"])
    ws_single.append(["Note 3: Leases"])

    xlsx_path = tmp_path / "complex.xlsx"
    wb.save(xlsx_path)

    doc = parse_xlsx_document(
        path=xlsx_path,
        doc_id="complex_xlsx",
        images_root=tmp_path / "images",
        max_rows_per_block=45,
        max_columns=64,
        priority_sheets_first=True,
    )
    assert "C30" in doc.content
    assert "Three Months Ended 2025" in doc.content
    assert "Nine Months Ended 2024" in doc.content
    assert doc.content.count("Note 1: Basis of presentation") == 1
    assert doc.metadata.extra["uncached_formula_cells"] == 1
    assert doc.metadata.extra["column_truncated_sheets"] == []

    # Verify column cap warning metadata when max_columns < actual width
    doc_capped = parse_xlsx_document(
        path=xlsx_path,
        doc_id="complex_xlsx_cap",
        images_root=tmp_path / "images2",
        max_columns=10,
    )
    assert "Wide Metrics" in doc_capped.metadata.extra["column_truncated_sheets"]


def test_parse_csv_windowing_repeats_header(tmp_path: Path) -> None:
    csv_lines = ["Segment,FY25,FY26"] + [f"Seg{i},{100 + i},{120 + i}" for i in range(1, 26)]
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text("\n".join(csv_lines), encoding="utf-8")

    cfg = load_config(
        overrides={
            "project": {
                "images_dir": str(tmp_path / "images"),
                "processed_dir": str(tmp_path / "processed"),
            },
            "preprocessing": {
                "enable_vision_descriptions": False,
                "max_xlsx_rows_per_chunk_block": 10,
                "max_csv_rows": 100,
            },
        }
    )
    docs = parse_single_file(csv_path, cfg)
    assert len(docs) == 1
    assert docs[0].metadata.has_tables is True
    assert docs[0].content.count("| Segment | FY25 | FY26 |") == 3
    assert "(Rows 11-20 of 25)" in docs[0].content
