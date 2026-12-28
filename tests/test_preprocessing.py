"""Tests for multimodal document parsing, image enhancement, dedup, metadata & QA sampling."""

from __future__ import annotations

import importlib.util
import io
import json
from datetime import date
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from docx import Document as DocxDocument
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.decisions import BaseDecisionModel
from langchain_core.decisions.types import ClassifierResponse, Question, State
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches
from pydantic import Field
from src.cache import VisionDescriptionCache
from src.config import AppConfig, PdfParsingConfig, load_config
from src.llm_factory import (
    DeterministicMockDecisionModel,
    create_chat_llm,
    create_decision_model,
)
from src.pipeline import EnterpriseRAGPipeline
from src.preprocessing.deduplicator import MinHashDeduplicator
from src.preprocessing.image_processor import (
    ImageAnalyzer,
    detect_table_lines,
    enhance_image_for_ocr,
    save_image_asset,
)
from src.preprocessing.metadata_extractor import enrich_metadata
from src.preprocessing.ocr_backends import (
    DeepSeekOCRBackend,
    HttpOCRBackend,
    OCRBackend,
    OCRResult,
    PaddleOCRBackend,
    create_ocr_backend,
    register_ocr_backend,
)
from src.preprocessing.ocr_parser import rows_to_markdown_table
from src.preprocessing.ocr_router import HeuristicDecider, LangChainDecisionsRouter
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
        "data/raw/msg/msg_chinese_un_garbled.msg",
        "data/raw/msg/msg_smime_signed_pdf_and_diagram.msg",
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


def test_parse_pdf_renders_vector_chart_page(tmp_path: Path) -> None:
    import pymupdf
    from src.preprocessing.ocr_parser import parse_pdf_document

    pdf_path = tmp_path / "vector_chart.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (72, 72), "Federal Reserve Vector Chart Page with sufficient text over 40 chars."
    )
    # Draw 70 vector bars/grid lines simulating a central bank vector chart
    for i in range(70):
        x = 60 + (i % 35) * 12
        y = 140 + (i // 35) * 120
        page.draw_rect(pymupdf.Rect(x, y, x + 8, y + 60), color=(0, 0, 0), fill=(0.2, 0.4, 0.8))
    doc.save(pdf_path)
    doc.close()

    parsed = parse_pdf_document(
        path=pdf_path,
        doc_id="vec_chart_test",
        images_root=tmp_path / "images",
        options=PdfParsingConfig(
            render_vector_chart_pages=True,
            vector_chart_min_drawings=50,
            max_vector_pages_per_doc=3,
        ),
    )
    assert parsed.metadata.has_images is True
    assert len(parsed.images) == 1
    assert parsed.images[0].source_location == "vector_chart_page_1"
    assert "[IMAGE_REF:" in parsed.content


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

    # Regression checks: SEC 10-K issuers, DBT framework, and HKMA SPM without manifest overrides
    sec_blk_doc = RawDocument(
        doc_id="sec_blk_fy23_10k_financial_report",
        content="# Consolidated Statements of Income\n\nFY23 10-K financial report.",
        metadata=DocumentMetadata(
            doc_id="sec_blk_fy23_10k_financial_report",
            title="",
            source_path="sec_blk_fy23_10k_financial_report.xlsx",
            file_format="xlsx",
        ),
    )
    enrich_metadata(sec_blk_doc)
    assert sec_blk_doc.metadata.company == "BlackRock"
    assert sec_blk_doc.metadata.doc_type == "10k_financials"

    for fname, expected_company in (
        ("sec_visa_fy24_10k_financial_report.xlsx", "Visa"),
        ("sec_ma_fy24_10k_financial_report.xlsx", "Mastercard"),
        ("sec_axp_fy24_10k_financial_report.xlsx", "American Express"),
        ("sec_schw_fy24_10k_financial_report.xlsx", "Charles Schwab"),
        ("dbt_insolvency_service_framework.docx", "UK Dept for Business & Trade"),
    ):
        probe = RawDocument(
            doc_id=Path(fname).stem,
            content="# Sample Document\n\nRegulatory or financial report text.",
            metadata=DocumentMetadata(
                doc_id=Path(fname).stem,
                title="",
                source_path=fname,
                file_format=Path(fname).suffix.lstrip("."),
            ),
        )
        enrich_metadata(probe)
        assert probe.metadata.company == expected_company

    hkma_doc = RawDocument(
        doc_id="hkma_spm_ca_g5_supervisory_review_2026",
        content=(
            "# Supervisory Policy Manual CA-G-5\n\n"
            "Supervisory Review Process and sound risk management practice."
        ),
        metadata=DocumentMetadata(
            doc_id="hkma_spm_ca_g5_supervisory_review_2026",
            title="",
            source_path="hkma_spm_ca_g5_supervisory_review_2026.pdf",
            file_format="pdf",
        ),
    )
    enrich_metadata(hkma_doc)
    assert hkma_doc.metadata.company == "HKMA"
    assert hkma_doc.metadata.doc_type == "hkma_spm_module"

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


class _StubOCRBackend:
    """Offline stub OCR backend tracking invocation count and returning configurable text."""

    def __init__(
        self,
        text: str = "Invoice #90412 Total: $12,450.00",
        version: str = "stub_ocr:v1",
        mean_confidence: float = 0.96,
        text_area_ratio: float = 0.25,
    ) -> None:
        self._text = text
        self._version = version
        self._mean_confidence = mean_confidence
        self._text_area_ratio = text_area_ratio
        self.calls = 0

    @property
    def version(self) -> str:
        return self._version

    def extract(self, image_bytes: bytes) -> OCRResult:
        self.calls += 1
        return OCRResult(
            text=self._text,
            mean_confidence=self._mean_confidence,
            line_count=len(self._text.splitlines()),
            text_area_ratio=self._text_area_ratio,
            engine_version=self._version,
        )


class _RecordingVisionLLM(BaseChatModel):
    """Offline Vision LLM stub recording prompts sent to it."""

    model_name: str = "stub-vision-llm"
    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "stub-vision-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        prompt_text = ""
        if messages and isinstance(messages[-1].content, list):
            for block in messages[-1].content:
                if isinstance(block, dict) and block.get("type") == "text":
                    prompt_text += str(block.get("text", ""))
        self.prompts.append(prompt_text)
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content="VISION_TRANSCRIPT: Pallet of 12 boxes"))
            ]
        )


class _FailingDecisionModel(BaseDecisionModel):
    model: str = "failing-decisions"

    @property
    def _provider(self) -> str:
        return "mock"

    def _classify(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        raise RuntimeError("Simulated Azure Decisions API timeout")


def test_hybrid_routing_with_langchain_decision_model(tmp_path: Path) -> None:
    asset = save_image_asset(
        data=_make_png_bytes(draw_grid=False),
        out_dir=tmp_path / "imgs",
        parent_doc_id="doc_hybrid",
        source_location="page_1",
        index=0,
    )
    assert asset is not None

    # 1. Decision="ocr" (high confidence) -> OCR only, Vision LLM skipped
    ocr = _StubOCRBackend(text="Clean scanned contract clause 4.2")
    vision = _RecordingVisionLLM(prompts=[])
    decider = LangChainDecisionsRouter(
        decision_model=DeterministicMockDecisionModel(
            default_route="ocr",
            default_category="text_scan",
            default_confidence=0.95,
        ),
        version_label="azure_decisions:gpt-6-luna",
    )
    analyzer = ImageAnalyzer(
        ocr_engine="hybrid",
        vision_llm=vision,
        vision_model_version="gpt-4o",
        ocr_backend=ocr,
        route_decider=decider,
    )
    res_ocr = analyzer.analyze(asset.model_copy())
    assert res_ocr.routing_decision == "ocr"
    assert res_ocr.description == "Clean scanned contract clause 4.2"
    assert ocr.calls == 1
    assert len(vision.prompts) == 0

    # 2. Decision="vision" (inventory_photo) -> skips OCR, runs Vision LLM
    ocr2 = _StubOCRBackend()
    vision2 = _RecordingVisionLLM(prompts=[])
    decider2 = LangChainDecisionsRouter(
        decision_model=DeterministicMockDecisionModel(
            default_route="vision",
            default_category="inventory_photo",
            default_confidence=0.91,
        ),
        version_label="azure_decisions:gpt-6-luna",
    )
    analyzer2 = ImageAnalyzer(
        ocr_engine="hybrid",
        vision_llm=vision2,
        vision_model_version="gpt-4o",
        ocr_backend=ocr2,
        route_decider=decider2,
    )
    res_vis = analyzer2.analyze(asset.model_copy())
    assert res_vis.routing_decision == "vision"
    assert res_vis.image_category == "inventory_photo"
    assert res_vis.description == "VISION_TRANSCRIPT: Pallet of 12 boxes"
    assert ocr2.calls == 0
    assert len(vision2.prompts) == 1

    # 3. Decision="ocr_plus_vision" -> runs OCR then passes OCR text as hint to Vision LLM
    ocr3 = _StubOCRBackend(text="SKU-88421 LOT-2026B")
    vision3 = _RecordingVisionLLM(prompts=[])
    decider3 = LangChainDecisionsRouter(
        decision_model=DeterministicMockDecisionModel(
            default_route="ocr_plus_vision",
            default_category="screenshot",
            default_confidence=0.90,
        ),
        version_label="azure_decisions:gpt-6-luna",
    )
    analyzer3 = ImageAnalyzer(
        ocr_engine="hybrid",
        vision_llm=vision3,
        vision_model_version="gpt-4o",
        ocr_backend=ocr3,
        route_decider=decider3,
    )
    res_both = analyzer3.analyze(asset.model_copy())
    assert res_both.routing_decision == "ocr_plus_vision"
    assert res_both.ocr_text == "SKU-88421 LOT-2026B"
    assert ocr3.calls == 1
    assert len(vision3.prompts) == 1
    assert "SKU-88421 LOT-2026B" in vision3.prompts[0]

    # 4. Decision="skip_decorative" -> skips both OCR and Vision LLM
    ocr4 = _StubOCRBackend()
    vision4 = _RecordingVisionLLM(prompts=[])
    decider4 = LangChainDecisionsRouter(
        decision_model=DeterministicMockDecisionModel(
            default_route="skip_decorative",
            default_category="decorative",
            default_confidence=0.98,
        ),
        version_label="azure_decisions:gpt-6-luna",
    )
    analyzer4 = ImageAnalyzer(
        ocr_engine="hybrid",
        vision_llm=vision4,
        vision_model_version="gpt-4o",
        ocr_backend=ocr4,
        route_decider=decider4,
    )
    res_skip = analyzer4.analyze(asset.model_copy())
    assert res_skip.routing_decision == "skip_decorative"
    assert res_skip.description == "DECORATIVE: decorative"
    assert ocr4.calls == 0
    assert len(vision4.prompts) == 0


def test_hybrid_routing_low_confidence_and_error_fallback(tmp_path: Path) -> None:
    asset = save_image_asset(
        data=_make_png_bytes(draw_grid=False),
        out_dir=tmp_path / "imgs",
        parent_doc_id="doc_fallback",
        source_location="page_1",
        index=0,
    )
    assert asset is not None

    # Low-confidence "ocr" decision escalates to "ocr_plus_vision"
    ocr = _StubOCRBackend(text="Blurry SKU 123")
    vision = _RecordingVisionLLM(prompts=[])
    decider = LangChainDecisionsRouter(
        decision_model=DeterministicMockDecisionModel(
            default_route="ocr",
            default_category="text_scan",
            default_confidence=0.55,
        ),
        min_confidence=0.75,
    )
    analyzer = ImageAnalyzer(
        ocr_engine="hybrid",
        vision_llm=vision,
        vision_model_version="gpt-4o",
        ocr_backend=ocr,
        route_decider=decider,
    )
    res = analyzer.analyze(asset.model_copy())
    assert res.routing_decision == "ocr_plus_vision"
    assert len(vision.prompts) == 1

    # Exception in Decision API falls back cleanly to configured fallback_route
    vision_fb = _RecordingVisionLLM(prompts=[])
    failing_decider = LangChainDecisionsRouter(
        decision_model=_FailingDecisionModel(),
        fallback_route="vision",
    )
    analyzer_fb = ImageAnalyzer(
        ocr_engine="hybrid",
        vision_llm=vision_fb,
        vision_model_version="gpt-4o",
        ocr_backend=_StubOCRBackend(),
        route_decider=failing_decider,
    )
    res_fb = analyzer_fb.analyze(asset.model_copy())
    assert res_fb.routing_decision == "vision"
    assert len(vision_fb.prompts) == 1


def test_pluggable_ocr_backend_registry_and_cache_invalidation(tmp_path: Path) -> None:
    def _custom_factory(cfg: AppConfig) -> OCRBackend:
        return _StubOCRBackend(text="DeepSeek Markdown Output", version="custom_deepseek:v2")

    register_ocr_backend("custom_deepseek_test", _custom_factory)
    cfg = load_config(overrides={"preprocessing": {"ocr_backend": "custom_deepseek_test"}})
    backend = create_ocr_backend(cfg)
    assert backend.version == "custom_deepseek:v2"

    asset = save_image_asset(
        data=_make_png_bytes(draw_grid=False),
        out_dir=tmp_path / "imgs",
        parent_doc_id="doc_cache",
        source_location="page_1",
        index=0,
    )
    assert asset is not None

    cache = VisionDescriptionCache(tmp_path / "vision_cache.db")
    try:
        decider = LangChainDecisionsRouter(
            decision_model=DeterministicMockDecisionModel(
                default_route="ocr", default_confidence=0.95
            ),
            version_label="decisions:v1",
        )
        # First run with backend v1
        analyzer_v1 = ImageAnalyzer(
            ocr_engine="hybrid",
            vision_llm=_RecordingVisionLLM(prompts=[]),
            cache=cache,
            ocr_backend=_StubOCRBackend(text="Old PaddleOCR output", version="paddleocr:v1"),
            route_decider=decider,
        )
        r1 = analyzer_v1.analyze(asset.model_copy())
        assert r1.description == "Old PaddleOCR output"

        # Second run swapping to custom DeepSeek backend -> cache key changes, fresh OCR runs
        analyzer_v2 = ImageAnalyzer(
            ocr_engine="hybrid",
            vision_llm=_RecordingVisionLLM(prompts=[]),
            cache=cache,
            ocr_backend=backend,
            route_decider=decider,
        )
        r2 = analyzer_v2.analyze(asset.model_copy())
        assert r2.description == "DeepSeek Markdown Output"
    finally:
        cache.close()


def test_heuristic_decider_routes_tables_and_clean_scans(tmp_path: Path) -> None:
    grid_asset = save_image_asset(
        data=_make_png_bytes(draw_grid=True),
        out_dir=tmp_path / "imgs",
        parent_doc_id="doc_heur",
        source_location="page_1",
        index=0,
    )
    plain_asset = save_image_asset(
        data=_make_png_bytes(draw_grid=False),
        out_dir=tmp_path / "imgs",
        parent_doc_id="doc_heur",
        source_location="page_2",
        index=1,
    )
    assert grid_asset is not None
    assert plain_asset is not None

    heur = HeuristicDecider(min_ocr_chars=20, min_ocr_confidence=0.85, min_text_area_ratio=0.10)
    d_table = heur.decide(
        b"", grid_asset, ocr_result=OCRResult(text="A" * 50, mean_confidence=0.95)
    )
    assert d_table.route == "ocr_plus_vision"

    d_clean = heur.decide(
        b"",
        plain_asset,
        ocr_result=OCRResult(
            text="Clean paragraph " * 5, mean_confidence=0.94, text_area_ratio=0.3
        ),
    )
    assert d_clean.route == "ocr"

    d_photo = heur.decide(
        b"",
        plain_asset,
        ocr_result=OCRResult(text="BOX", mean_confidence=0.9, text_area_ratio=0.02),
    )
    assert d_photo.route == "vision"


def test_missing_paddleocr_fails_loud_and_hybrid_defaults_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Direct ImageAnalyzer(ocr_engine="hybrid") initializes default PaddleOCRBackend
    direct_analyzer = ImageAnalyzer(ocr_engine="hybrid")
    assert isinstance(direct_analyzer.ocr_backend, PaddleOCRBackend)

    # Missing optional paddleocr extra fails loudly with actionable ImportError
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    cfg = load_config(overrides={"preprocessing": {"ocr_backend": "paddleocr"}})
    with pytest.raises(ImportError, match="uv sync --extra local-ocr"):
        create_ocr_backend(cfg)

    # ImageAnalyzer propagates ImportError from OCRBackend instead of swallowing it
    class _MissingDepOCR:
        @property
        def version(self) -> str:
            return "missing_ocr:v1"

        def extract(self, image_bytes: bytes) -> OCRResult:
            raise ImportError("Install with: uv sync --extra local-ocr")

    asset = save_image_asset(
        data=_make_png_bytes(draw_grid=False),
        out_dir=tmp_path / "imgs",
        parent_doc_id="doc_missing_dep",
        source_location="page_1",
        index=0,
    )
    assert asset is not None

    analyzer = ImageAnalyzer(
        ocr_engine="hybrid",
        vision_llm=_RecordingVisionLLM(prompts=[]),
        ocr_backend=_MissingDepOCR(),
        route_decider=LangChainDecisionsRouter(
            decision_model=DeterministicMockDecisionModel(
                default_route="ocr", default_confidence=0.95
            )
        ),
    )
    with pytest.raises(ImportError, match="local-ocr"):
        analyzer.analyze(asset)


def test_pipeline_lazy_decision_model_init(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}

    def _spy_create_decision_model(
        cfg: AppConfig, decider_type: str | None = None
    ) -> tuple[BaseDecisionModel, str]:
        calls["count"] += 1
        return DeterministicMockDecisionModel(), "spy-decisions"

    monkeypatch.setattr("src.pipeline.create_decision_model", _spy_create_decision_model)
    cfg = load_config(
        overrides={
            "project": {
                "parent_store_path": str(tmp_path / "parent.db"),
                "bm25_stats_path": str(tmp_path / "bm25.json"),
                "parsed_docs_path": str(tmp_path / "parsed.jsonl"),
                "dedup_report_path": str(tmp_path / "dedup.json"),
            },
            "embedding": {"provider": "mock", "cache_path": str(tmp_path / "emb.db")},
            "llm": {"provider": "mock"},
            "reranker": {"provider": "lexical"},
            "vector_store": {"storage_path": str(tmp_path / "qdrant")},
            "preprocessing": {
                "ocr_engine": "hybrid",
                "routing_decider": "azure_decisions",
                "vision_cache_path": str(tmp_path / "vision.db"),
                "qa_sample_path": str(tmp_path / "qa.jsonl"),
            },
        }
    )
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        # Must NOT initialize decision_model eagerly during __init__
        assert calls["count"] == 0
        assert pipe.decision_model is None
    finally:
        pipe.close()


def test_temperature_compat_endpoint_guard_and_placeholder_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Backward-compatible temperature=None (omitted) vs explicit temperature=0.0
    captured_chat_kwargs: list[dict[str, Any]] = []

    class _FakeAzureChat:
        def __init__(self, **kwargs: Any) -> None:
            captured_chat_kwargs.append(kwargs)

    monkeypatch.setattr("src.llm_factory.AzureChatOpenAI", _FakeAzureChat)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/openai/v1")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-secret-key")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-6-luna")
    monkeypatch.setenv("AZURE_OPENAI_USE_ENTRA_ID", "false")
    monkeypatch.delenv("AZURE_OPENAI_DECISIONS_ENDPOINT", raising=False)

    cfg_default = load_config(overrides={"llm": {"provider": "azure"}})
    create_chat_llm(cfg_default)
    assert "temperature" not in captured_chat_kwargs[-1]

    create_chat_llm(cfg_default, temperature=0.2)
    assert captured_chat_kwargs[-1]["temperature"] == 0.2

    # 2. Endpoint suffix guard: do not double /openai/v1 -> /openai/v1/openai/v1
    captured_dec_kwargs: dict[str, Any] = {}

    class _FakeAzureDecisions:
        def __init__(self, **kwargs: Any) -> None:
            captured_dec_kwargs.update(kwargs)

    monkeypatch.setattr(
        "langchain_azure_ai.decisions.AzureAIOpenAIApiDecisionsClassifier",
        _FakeAzureDecisions,
    )
    create_decision_model(cfg_default, decider_type="azure_decisions")
    assert captured_dec_kwargs["endpoint"] == "https://example.openai.azure.com/openai/v1"

    # 3. Placeholder sanitization on DeepSeek / HTTP OCR API keys
    monkeypatch.setenv("DEEPSEEK_OCR_API_KEY", "  your-deepseek-ocr-api-key  ")
    monkeypatch.setenv("OCR_API_URL", "http://localhost:8080/ocr")
    monkeypatch.setenv("OCR_API_KEY", "your-http-ocr-api-key")
    ds_backend = create_ocr_backend(cfg_default, backend_name="deepseek_ocr")
    http_backend = create_ocr_backend(cfg_default, backend_name="http_ocr")
    assert isinstance(ds_backend, DeepSeekOCRBackend)
    assert ds_backend.api_key is None
    assert isinstance(http_backend, HttpOCRBackend)
    assert http_backend.api_key is None
