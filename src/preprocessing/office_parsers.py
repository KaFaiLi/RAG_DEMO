"""Parsers for complex enterprise formats: XLSX, PPTX, DOCX, MSG (Outlook), and EML."""

from __future__ import annotations

import email
import email.policy
import logging
import re
import zipfile
from pathlib import Path
from typing import Any

import extract_msg
import openpyxl
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from markdownify import markdownify as html_to_md
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from src.preprocessing.image_processor import save_image_asset
from src.preprocessing.ocr_parser import rows_to_markdown_table
from src.preprocessing.table_render import render_windowed_lines, render_windowed_table
from src.schemas import AttachmentAsset, DocumentMetadata, ImageAsset, RawDocument

logger = logging.getLogger(__name__)

_PRIORITY_SHEET_KEYWORDS = (
    "cover",
    "summary",
    "income",
    "operations",
    "earnings",
    "balance",
    "cash flow",
    "comprehensive",
    "equity",
    "stockholders",
    "shareholders",
    "segment",
    "revenue",
    "margin",
    "debt",
    "tax",
    "eps",
    "key metrics",
    "highlights",
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp"}


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        if value.is_integer():
            return f"{int(value):,}"
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}" if abs(value) >= 1000 else str(value)
    return " ".join(str(value).split())


def _html_to_clean_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    text = html_to_md(str(soup), heading_style="ATX")
    # Collapse excessive blank lines
    return re.sub(r"\n{3,}", "\n\n", text).strip()


_CORE_STATEMENT_PATTERNS: tuple[tuple[str, ...], ...] = (
    (
        "statements of income",
        "income statements",
        "statements of operations",
        "consolidated statements of op",
    ),
    ("balance sheets", "consolidated balance"),
    ("statements of cash flows", "cash flows statements", "cash flow statements"),
    ("comprehensive income",),
    ("stockholders", "shareholders"),
    ("segment", "disaggregation"),
    ("revenue",),
    ("debt", "borrowings"),
    ("earnings per share", "eps"),
    ("commitments", "contingencies"),
)


def _sheet_priority_score(name: str) -> int:
    lower = name.lower().strip()
    is_detail = any(
        tok in lower
        for tok in ("(detail", "(table", "(parenthetical", "additional info", "policies", "policy")
    )
    # Rank primary financial statements ahead of footnote/detail sheets.
    for idx, patterns in enumerate(_CORE_STATEMENT_PATTERNS):
        if any(p in lower for p in patterns):
            return idx + (30 if is_detail else 0)
    if lower in {"cover page", "cover"}:
        return 10
    if any(kw in lower for kw in _PRIORITY_SHEET_KEYWORDS):
        return 20 + (30 if is_detail else 0)
    return 80


def _extract_zip_media_images(
    zip_path: Path,
    media_prefix: str,
    doc_id: str,
    out_dir: Path,
    seen_hashes: set[str],
    start_idx: int,
    max_images: int,
    min_width: int,
    min_height: int,
) -> list[ImageAsset]:
    assets: list[ImageAsset] = []
    idx = start_idx
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = sorted(n for n in zf.namelist() if n.startswith(media_prefix))
            for name in names:
                if len(assets) >= max_images:
                    break
                ext = Path(name).suffix.lower()
                if ext not in _IMAGE_EXTS:
                    continue
                data = zf.read(name)
                asset = save_image_asset(
                    data=data,
                    out_dir=out_dir,
                    parent_doc_id=doc_id,
                    source_location=Path(name).name,
                    index=idx,
                    min_width=min_width,
                    min_height=min_height,
                )
                if asset and asset.sha256 not in seen_hashes:
                    seen_hashes.add(asset.sha256)
                    assets.append(asset)
                    idx += 1
                elif asset:
                    Path(asset.image_path).unlink(missing_ok=True)
    except Exception as exc:
        logger.debug("ZIP media extraction failed for %s: %s", zip_path.name, exc)
    return assets


def _count_uncached_formulas(
    path: Path, values_wb: Any, sheet_names: list[str], max_rows: int = 1500
) -> int:
    """Count formula cells whose cached value is empty (workbook never recalculated by Excel).

    ``data_only=True`` returns ``None`` for such cells, silently dropping numbers.
    """
    count = 0
    try:
        formulas_wb = openpyxl.load_workbook(str(path), read_only=True, data_only=False)
    except Exception as exc:
        logger.debug("Formula scan skipped for %s: %s", path.name, exc)
        return 0
    try:
        for name in sheet_names:
            ws_f = formulas_wb[name]
            ws_v = values_wb[name]
            for r_idx, row in enumerate(ws_f.iter_rows(max_row=max_rows), start=1):
                for c_idx, cell in enumerate(row, start=1):
                    value = getattr(cell, "value", None)
                    if not (isinstance(value, str) and value.startswith("=")):
                        continue
                    cell_r = getattr(cell, "row", None) or r_idx
                    cell_c = getattr(cell, "column", None) or c_idx
                    if ws_v.cell(cell_r, cell_c).value is None:
                        count += 1
    except Exception as exc:
        logger.debug("Formula scan failed for %s: %s", path.name, exc)
    finally:
        formulas_wb.close()
    if count:
        logger.warning(
            "%s has %d formula cell(s) without cached values; they are indexed as empty. "
            "Open and save the workbook in Excel to cache results.",
            path.name,
            count,
        )
    return count


def parse_xlsx_document(
    path: Path,
    doc_id: str,
    images_root: Path,
    max_rows_per_block: int = 45,
    max_sheets: int = 40,
    max_columns: int = 64,
    priority_sheets_first: bool = True,
    min_image_width: int = 120,
    min_image_height: int = 80,
    max_images_per_doc: int = 12,
    source_url: str | None = None,
) -> RawDocument:
    """Parse multi-sheet Excel workbooks (.xlsx) into Markdown tables with repeated headers."""
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=False)
    try:
        sheet_names = list(wb.sheetnames)
        total_sheets = len(sheet_names)
        if priority_sheets_first:
            sheet_names.sort(key=lambda s: (_sheet_priority_score(s), wb.sheetnames.index(s)))
        selected_sheets = sheet_names[:max_sheets]

        sections: list[str] = [f"# {path.stem.replace('_', ' ').title()}"]
        sections.append(
            f"Workbook `{path.name}` contains {total_sheets} sheet(s). "
            f"Indexed sheets ({len(selected_sheets)}): {', '.join(selected_sheets)}."
        )
        has_tables = False
        truncated_sheets: list[str] = []

        for s_name in selected_sheets:
            ws = wb[s_name]
            # Build lookup map for merged cells so header labels propagate across spanned columns.
            merged_map: dict[tuple[int, int], Any] = {}
            for m_range in ws.merged_cells.ranges:
                top_val = ws.cell(m_range.min_row, m_range.min_col).value
                for r in range(m_range.min_row, min(m_range.max_row, m_range.min_row + 2) + 1):
                    for c in range(m_range.min_col, min(m_range.max_col, m_range.min_col + 12) + 1):
                        if (r, c) != (m_range.min_row, m_range.min_col):
                            merged_map[(r, c)] = top_val

            raw_rows: list[tuple[int, list[str]]] = []
            for r_idx, row in enumerate(ws.iter_rows(values_only=False), start=1):
                # Avoid blowing up memory on malformed million-row trailing blanks
                if r_idx > 1500:
                    break
                vals: list[str] = []
                row_num = r_idx
                for cell in row:
                    # Use real coordinates: iter_rows starts at ws.min_row/min_col, not A1.
                    pos = (getattr(cell, "row", r_idx) or r_idx, getattr(cell, "column", 0) or 0)
                    row_num = pos[0]
                    v = cell.value if cell.value is not None else merged_map.get(pos)
                    vals.append(_format_cell(v))
                if any(vals):
                    raw_rows.append((row_num, vals))

            if not raw_rows:
                continue

            # Trim trailing empty columns across the sheet; cap (loudly) very wide sheets.
            max_col = max(
                (i + 1 for _, r in raw_rows for i, cell in enumerate(r) if cell),
                default=0,
            )
            if max_col == 0:
                continue
            if max_col > max_columns:
                logger.warning(
                    "Sheet '%s' in %s has %d columns; indexing only the first %d",
                    s_name,
                    path.name,
                    max_col,
                    max_columns,
                )
                truncated_sheets.append(s_name)
                max_col = max_columns
            trimmed = [
                (r_idx, r[:max_col] + [""] * max(0, max_col - len(r[:max_col])))
                for r_idx, r in raw_rows
            ]
            heading_base = f"## Sheet: {s_name}"

            # Split merged title banner rows from the main table header row (>=2 *distinct* values)
            banner_lines: list[str] = []
            header_pos: int | None = None
            for i, (_, row_cells) in enumerate(trimmed[:6]):
                distinct_vals = list(dict.fromkeys(c for c in row_cells if c))
                if len(distinct_vals) >= 2:
                    header_pos = i
                    break
                banner_lines.extend(distinct_vals)

            if header_pos is None:
                # No tabular header (single-column lists, notes sheets): plain windowed lines.
                sections.extend(
                    render_windowed_lines(
                        f"{heading_base} [unstructured_list]",
                        [r for _, r in trimmed],
                        max_rows_per_block,
                    )
                )
                continue

            header_r_idx, header_row = trimmed[header_pos]
            header_rows_used = 1
            if header_pos + 1 < len(trimmed):
                next_r_idx, next_row = trimmed[header_pos + 1]
                header_is_merged = any(
                    m.min_row == header_r_idx and (m.max_col > m.min_col or m.max_row > m.min_row)
                    for m in ws.merged_cells.ranges
                )
                if (
                    header_is_merged
                    and next_r_idx == header_r_idx + 1
                    and len({c for c in next_row if c}) >= 2
                ):
                    # Two-level header (e.g. "Three months ended" over "2025 | 2024").
                    header_row = [
                        " ".join(dict.fromkeys(p for p in (top, bottom) if p))
                        for top, bottom in zip(header_row, next_row, strict=False)
                    ]
                    header_rows_used = 2

            data_rows = [r for _, r in trimmed[header_pos + header_rows_used :]]
            if not data_rows:
                md_block = "\n".join([*banner_lines, " | ".join(header_row)])
                sections.append(f"{heading_base}\n\n{md_block}")
                continue

            # Classify sheet layout: human-readable multi-banner/merged report vs structured flat dataset
            sheet_layout = (
                "human_formatted_report"
                if (len(ws.merged_cells.ranges) > 0 or header_pos > 0)
                else "structured_dataset"
            )
            has_tables = True
            sections.extend(
                render_windowed_table(
                    f"{heading_base} [{sheet_layout}]",
                    header_row,
                    data_rows,
                    max_rows_per_block,
                    preamble="\n".join(banner_lines),
                )
            )
        uncached_formulas = _count_uncached_formulas(path, wb, selected_sheets)
    finally:
        wb.close()

    # Extract embedded raster images/charts from xl/media/
    seen_hashes: set[str] = set()
    images = _extract_zip_media_images(
        zip_path=path,
        media_prefix="xl/media/",
        doc_id=doc_id,
        out_dir=images_root / doc_id,
        seen_hashes=seen_hashes,
        start_idx=0,
        max_images=max_images_per_doc,
        min_width=min_image_width,
        min_height=min_image_height,
    )
    if images:
        sections.append(
            "## Embedded Images & Visuals\n\n"
            + "\n".join(f"[IMAGE_REF:{img.image_id}]" for img in images)
        )

    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=path.stem.replace("_", " ").title(),
        source_path=str(path),
        file_format="xlsx",
        source_url=source_url,
        total_sheets=total_sheets,
        has_tables=has_tables,
        has_images=len(images) > 0,
        image_count=len(images),
        extra={
            "indexed_sheets": selected_sheets,
            "uncached_formula_cells": uncached_formulas,
            "column_truncated_sheets": truncated_sheets,
        },
    )
    return RawDocument(
        doc_id=doc_id,
        content="\n\n".join(sections),
        metadata=metadata,
        images=images,
    )


def _extract_pptx_chart_markdown(shape: Any) -> str:
    """Extract categories and series values from a native PowerPoint chart as Markdown."""
    try:
        chart = shape.chart
        title = ""
        if chart.has_title and chart.chart_title.has_text_frame:
            title = chart.chart_title.text_frame.text.strip()
        plot = chart.plots[0]
        categories = [str(c.label) for c in plot.categories] if plot.categories else []
        rows: list[list[str]] = []
        header = ["Series", *categories] if categories else ["Series", "Values"]
        rows.append(header)
        for series in chart.series:
            vals = [_format_cell(v) for v in (series.values or [])]
            if categories and len(vals) == len(categories):
                rows.append([str(series.name or "Series"), *vals])
            else:
                rows.append([str(series.name or "Series"), ", ".join(vals)])
        tbl = rows_to_markdown_table(rows)
        if not tbl:
            return ""
        heading = f"### Chart: {title}" if title else "### Embedded Chart Data"
        return f"{heading}\n{tbl}"
    except Exception:
        return ""


def _walk_pptx_shapes(
    shapes: Any,
    slide_num: int,
    doc_id: str,
    doc_images_dir: Path,
    images: list[ImageAsset],
    seen_hashes: set[str],
    img_counter: list[int],
    max_images: int,
    min_width: int,
    min_height: int,
    texts: list[str],
    tables: list[str],
    charts: list[str],
    image_refs: list[str],
) -> None:
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            _walk_pptx_shapes(
                shape.shapes,
                slide_num,
                doc_id,
                doc_images_dir,
                images,
                seen_hashes,
                img_counter,
                max_images,
                min_width,
                min_height,
                texts,
                tables,
                charts,
                image_refs,
            )
            continue

        if shape.has_text_frame:
            t = shape.text_frame.text.strip()
            if t:
                texts.append(t)

        if shape.has_table:
            tbl_rows = [[c.text.strip() for c in row.cells] for row in shape.table.rows]
            md_tbl = rows_to_markdown_table(tbl_rows)
            if md_tbl:
                tables.append(md_tbl)

        if shape.has_chart:
            chart_md = _extract_pptx_chart_markdown(shape)
            if chart_md:
                charts.append(chart_md)

        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE and len(images) < max_images:
            try:
                blob = shape.image.blob
                asset = save_image_asset(
                    data=blob,
                    out_dir=doc_images_dir,
                    parent_doc_id=doc_id,
                    source_location=f"slide_{slide_num}",
                    index=img_counter[0],
                    min_width=min_width,
                    min_height=min_height,
                )
                if asset and asset.sha256 not in seen_hashes:
                    seen_hashes.add(asset.sha256)
                    images.append(asset)
                    img_counter[0] += 1
                    image_refs.append(f"[IMAGE_REF:{asset.image_id}]")
                elif asset:
                    Path(asset.image_path).unlink(missing_ok=True)
            except Exception:
                continue


def parse_pptx_document(
    path: Path,
    doc_id: str,
    images_root: Path,
    min_image_width: int = 120,
    min_image_height: int = 80,
    max_images_per_doc: int = 12,
    source_url: str | None = None,
) -> RawDocument:
    """Parse PowerPoint decks (.pptx): slides, grouped shapes, tables, native charts, notes, images."""
    prs = Presentation(str(path))
    doc_images_dir = images_root / doc_id
    images: list[ImageAsset] = []
    seen_hashes: set[str] = set()
    img_counter = [0]
    sections: list[str] = []
    has_tables = False
    deck_title = prs.core_properties.title or path.stem.replace("_", " ").title()

    for slide_num, slide in enumerate(prs.slides, start=1):
        slide_title = ""
        if slide.shapes.title and slide.shapes.title.text:
            slide_title = " ".join(slide.shapes.title.text.split())

        texts: list[str] = []
        tables: list[str] = []
        charts: list[str] = []
        image_refs: list[str] = []

        _walk_pptx_shapes(
            slide.shapes,
            slide_num,
            doc_id,
            doc_images_dir,
            images,
            seen_hashes,
            img_counter,
            max_images_per_doc,
            min_image_width,
            min_image_height,
            texts,
            tables,
            charts,
            image_refs,
        )

        # Deduplicate slide title if it also appeared in texts[0]
        if slide_title and texts and texts[0].replace("\n", " ").strip() == slide_title:
            texts = texts[1:]

        if tables or charts:
            has_tables = True

        header = f"## Slide {slide_num}: {slide_title}" if slide_title else f"## Slide {slide_num}"
        parts = [header]
        if texts:
            parts.append("\n\n".join(texts))
        for t_idx, md_tbl in enumerate(tables, start=1):
            parts.append(f"### Slide {slide_num} Table {t_idx}\n{md_tbl}")
        if charts:
            parts.extend(charts)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"### Speaker Notes\n{notes}")
        if image_refs:
            parts.append("\n".join(image_refs))

        sections.append("\n\n".join(parts))

    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=deck_title.strip() or path.stem,
        source_path=str(path),
        file_format="pptx",
        source_url=source_url,
        total_pages=len(prs.slides),
        has_tables=has_tables,
        has_images=len(images) > 0,
        image_count=len(images),
    )
    return RawDocument(
        doc_id=doc_id,
        content="\n\n".join(sections),
        metadata=metadata,
        images=images,
    )


def _docx_table_to_markdown(table: DocxTable) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        # Deduplicate merged horizontal cells that share the same underlying XML element
        seen_tc: set[int] = set()
        cells: list[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tc:
                cells.append("")
            else:
                seen_tc.add(tc_id)
                cells.append(" ".join(cell.text.split()))
        if any(cells):
            rows.append(cells)
    return rows_to_markdown_table(rows)


def parse_docx_document(
    path: Path,
    doc_id: str,
    images_root: Path,
    min_image_width: int = 120,
    min_image_height: int = 80,
    max_images_per_doc: int = 12,
    source_url: str | None = None,
) -> RawDocument:
    """Parse Word documents (.docx) preserving true paragraph/table order, headings, and images."""
    doc = DocxDocument(str(path))
    blocks: list[str] = []
    has_tables = False

    # Walk body children directly so tables remain interleaved at their exact narrative location.
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            para = DocxParagraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading 1" in style_name or style_name == "title":
                blocks.append(f"# {text}")
            elif "heading 2" in style_name:
                blocks.append(f"## {text}")
            elif "heading 3" in style_name:
                blocks.append(f"### {text}")
            elif "heading" in style_name:
                blocks.append(f"#### {text}")
            else:
                blocks.append(text)
        elif child.tag == qn("w:tbl"):
            tbl = DocxTable(child, doc)
            md_tbl = _docx_table_to_markdown(tbl)
            if md_tbl:
                blocks.append(md_tbl)
                has_tables = True

    seen_hashes: set[str] = set()
    images = _extract_zip_media_images(
        zip_path=path,
        media_prefix="word/media/",
        doc_id=doc_id,
        out_dir=images_root / doc_id,
        seen_hashes=seen_hashes,
        start_idx=0,
        max_images=max_images_per_doc,
        min_width=min_image_width,
        min_height=min_image_height,
    )
    if images:
        blocks.append(
            "## Embedded Images\n\n" + "\n".join(f"[IMAGE_REF:{img.image_id}]" for img in images)
        )

    title = (doc.core_properties.title or "").strip()
    if not title:
        title = path.stem.replace("_", " ").title()

    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=title,
        source_path=str(path),
        file_format="docx",
        source_url=source_url,
        has_tables=has_tables,
        has_images=len(images) > 0,
        image_count=len(images),
    )
    return RawDocument(
        doc_id=doc_id,
        content="\n\n".join(blocks),
        metadata=metadata,
        images=images,
    )


def _safe_msg_field(msg: Any, attr: str) -> str:
    """Safely read an ``extract_msg`` header property, tolerating malformed legacy encodings."""
    try:
        val = getattr(msg, attr, None)
        return str(val or "").strip()
    except (UnicodeDecodeError, LookupError, Exception) as exc:
        logger.debug("Fallback for unreadable .msg field '%s': %s", attr, exc)
        # Try raw RFC 822 header dict when available
        try:
            hdr = getattr(msg, "header", None)
            if hdr is not None and attr in {"subject", "to", "cc", "date"}:
                return str(hdr.get(attr.capitalize(), "") or "").strip()
            if hdr is not None and attr == "sender":
                return str(hdr.get("From", "") or "").strip()
        except Exception:
            pass
        return ""


def parse_msg_document(
    path: Path,
    doc_id: str,
    images_root: Path,
    attachments_root: Path,
    min_image_width: int = 80,
    min_image_height: int = 60,
    max_images_per_doc: int = 12,
    source_url: str | None = None,
) -> RawDocument:
    """Parse binary Microsoft Outlook OLE2 .msg files, including HTML/RTF, inline images & attachments."""
    msg = extract_msg.openMsg(str(path))
    images: list[ImageAsset] = []
    attachments: list[AttachmentAsset] = []
    seen_hashes: set[str] = set()
    doc_images_dir = images_root / doc_id
    doc_att_dir = attachments_root / doc_id
    img_idx = 0

    try:
        subject = _safe_msg_field(msg, "subject") or path.stem
        sender = _safe_msg_field(msg, "sender")
        to = _safe_msg_field(msg, "to")
        cc = _safe_msg_field(msg, "cc")
        msg_date = _safe_msg_field(msg, "date")

        body_text = _safe_msg_field(msg, "body")
        if not body_text:
            html_raw: Any = None
            try:
                html_raw = getattr(msg, "htmlBody", None)
            except Exception as exc:
                logger.debug("Unreadable htmlBody in %s: %s", path.name, exc)
            if html_raw:
                html_str = (
                    html_raw.decode("utf-8", errors="replace")
                    if isinstance(html_raw, (bytes, bytearray))
                    else str(html_raw)
                )
                body_text = _html_to_clean_markdown(html_str)
        if not body_text:
            rtf_raw: Any = None
            try:
                rtf_raw = getattr(msg, "rtfBody", None)
            except Exception as exc:
                logger.debug("Unreadable rtfBody in %s: %s", path.name, exc)
            if rtf_raw:
                body_text = (
                    rtf_raw.decode("latin-1", errors="replace")
                    if isinstance(rtf_raw, (bytes, bytearray))
                    else str(rtf_raw)
                )

        att_lines: list[str] = []
        img_refs: list[str] = []

        for att_i, att in enumerate(msg.attachments or []):
            att_name = (
                getattr(att, "longFilename", None)
                or getattr(att, "shortFilename", None)
                or f"attachment_{att_i}"
            )
            att_name = (
                re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", str(att_name)).strip(" ._")
                or f"attachment_{att_i}"
            )
            data = getattr(att, "data", None)
            if not isinstance(data, (bytes, bytearray)):
                # Nested Message attachment (.msg inside .msg)
                if hasattr(data, "body") or hasattr(data, "subject"):
                    nested_subj = getattr(data, "subject", att_name)
                    nested_body = getattr(data, "body", "") or ""
                    att_lines.append(f"- Nested email: **{nested_subj}**\n  {nested_body[:500]}")
                continue

            raw_bytes = bytes(data)
            ext = Path(att_name).suffix.lower()
            is_image = ext in _IMAGE_EXTS or (
                getattr(att, "mimetype", "") or ""
            ).lower().startswith("image/")

            if is_image and len(images) < max_images_per_doc:
                asset = save_image_asset(
                    data=raw_bytes,
                    out_dir=doc_images_dir,
                    parent_doc_id=doc_id,
                    source_location=f"attachment:{att_name}",
                    index=img_idx,
                    min_width=min_image_width,
                    min_height=min_image_height,
                )
                if asset and asset.sha256 not in seen_hashes:
                    seen_hashes.add(asset.sha256)
                    images.append(asset)
                    img_idx += 1
                    img_refs.append(f"[IMAGE_REF:{asset.image_id}]")
                    att_lines.append(
                        f"- Inline/Image attachment: `{att_name}` ({len(raw_bytes):,} bytes)"
                    )
                elif asset:
                    Path(asset.image_path).unlink(missing_ok=True)
            else:
                doc_att_dir.mkdir(parents=True, exist_ok=True)
                saved_path = doc_att_dir / att_name
                saved_path.write_bytes(raw_bytes)
                attachments.append(
                    AttachmentAsset(
                        filename=att_name,
                        saved_path=str(saved_path),
                        content_type=getattr(att, "mimetype", None),
                        size_bytes=len(raw_bytes),
                    )
                )
                att_lines.append(f"- File attachment: `{att_name}` ({len(raw_bytes):,} bytes)")

        header_md = "\n".join(
            [
                f"# Email: {subject}",
                f"- **From**: {sender or 'N/A'}",
                f"- **To**: {to or 'N/A'}",
                f"- **CC**: {cc or 'N/A'}",
                f"- **Date**: {msg_date or 'N/A'}",
                f"- **File**: `{path.name}`",
            ]
        )
        parts = [header_md, "## Message Body\n\n" + (body_text or "(empty body)")]
        if att_lines:
            parts.append("## Attachments\n\n" + "\n".join(att_lines))
        if img_refs:
            parts.append("\n".join(img_refs))
    finally:
        msg.close()

    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=f"Email: {subject}",
        source_path=str(path),
        file_format="msg",
        source_url=source_url,
        email_from=sender or None,
        email_to=to or None,
        email_cc=cc or None,
        email_subject=subject,
        has_images=len(images) > 0,
        image_count=len(images),
        attachment_count=len(attachments),
        extra={"raw_date_header": msg_date},
    )
    return RawDocument(
        doc_id=doc_id,
        content="\n\n".join(parts),
        metadata=metadata,
        images=images,
        attachments=attachments,
    )


def parse_eml_document(
    path: Path,
    doc_id: str,
    images_root: Path,
    attachments_root: Path,
    min_image_width: int = 80,
    min_image_height: int = 60,
    max_images_per_doc: int = 12,
    source_url: str | None = None,
) -> RawDocument:
    """Parse standard RFC 822 / MIME .eml files with inline images and attachments."""
    msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
    subject = str(msg.get("Subject") or path.stem).strip()
    sender = str(msg.get("From") or "").strip()
    to = str(msg.get("To") or "").strip()
    cc = str(msg.get("Cc") or "").strip()
    msg_date = str(msg.get("Date") or "").strip()

    body_text = ""
    images: list[ImageAsset] = []
    attachments: list[AttachmentAsset] = []
    seen_hashes: set[str] = set()
    img_refs: list[str] = []
    att_lines: list[str] = []
    img_idx = 0

    for part in msg.walk():
        ctype = part.get_content_type()
        disp = part.get_content_disposition()
        filename = part.get_filename()

        if disp == "attachment" or (filename and ctype.startswith("image/")):
            payload = part.get_payload(decode=True)
            if not isinstance(payload, bytes) or not payload:
                continue
            safe_name = (
                re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", filename or f"part_{img_idx}").strip(" ._")
                or f"part_{img_idx}"
            )
            if ctype.startswith("image/") and len(images) < max_images_per_doc:
                asset = save_image_asset(
                    data=payload,
                    out_dir=images_root / doc_id,
                    parent_doc_id=doc_id,
                    source_location=f"attachment:{safe_name}",
                    index=img_idx,
                    min_width=min_image_width,
                    min_height=min_image_height,
                )
                if asset and asset.sha256 not in seen_hashes:
                    seen_hashes.add(asset.sha256)
                    images.append(asset)
                    img_idx += 1
                    img_refs.append(f"[IMAGE_REF:{asset.image_id}]")
                    att_lines.append(f"- Image attachment: `{safe_name}` ({len(payload):,} bytes)")
            else:
                doc_att_dir = attachments_root / doc_id
                doc_att_dir.mkdir(parents=True, exist_ok=True)
                saved = doc_att_dir / safe_name
                saved.write_bytes(payload)
                attachments.append(
                    AttachmentAsset(
                        filename=safe_name,
                        saved_path=str(saved),
                        content_type=ctype,
                        size_bytes=len(payload),
                    )
                )
                att_lines.append(f"- File attachment: `{safe_name}` ({len(payload):,} bytes)")
        elif not body_text and ctype == "text/plain":
            body_text = part.get_content()
        elif not body_text and ctype == "text/html":
            body_text = _html_to_clean_markdown(part.get_content())

    parts = [
        "\n".join(
            [
                f"# Email: {subject}",
                f"- **From**: {sender or 'N/A'}",
                f"- **To**: {to or 'N/A'}",
                f"- **CC**: {cc or 'N/A'}",
                f"- **Date**: {msg_date or 'N/A'}",
            ]
        ),
        "## Message Body\n\n" + (body_text.strip() or "(empty body)"),
    ]
    if att_lines:
        parts.append("## Attachments\n\n" + "\n".join(att_lines))
    if img_refs:
        parts.append("\n".join(img_refs))

    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=f"Email: {subject}",
        source_path=str(path),
        file_format="eml",
        source_url=source_url,
        email_from=sender or None,
        email_to=to or None,
        email_cc=cc or None,
        email_subject=subject,
        has_images=len(images) > 0,
        image_count=len(images),
        attachment_count=len(attachments),
        extra={"raw_date_header": msg_date},
    )
    return RawDocument(
        doc_id=doc_id,
        content="\n\n".join(parts),
        metadata=metadata,
        images=images,
        attachments=attachments,
    )
