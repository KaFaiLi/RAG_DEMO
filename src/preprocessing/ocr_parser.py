"""PDF and standalone image parser with table-to-Markdown restoration & scanned-page OCR."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pdfplumber
import pymupdf

from src.preprocessing.image_processor import save_image_asset
from src.schemas import DocumentMetadata, ImageAsset, RawDocument

logger = logging.getLogger(__name__)


def rows_to_markdown_table(rows: Sequence[Sequence[str | None]]) -> str:
    """Convert extracted table cell rows into a clean GitHub-Flavored Markdown table."""
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [" ".join((c or "").split()).replace("|", "\\|") for c in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""

    col_count = max(len(r) for r in cleaned)
    normalized = [r + [""] * (col_count - len(r)) for r in cleaned]
    header = "| " + " | ".join(normalized[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([header, sep, *body])


def parse_pdf_document(
    path: Path,
    doc_id: str,
    images_root: Path,
    min_image_width: int = 120,
    min_image_height: int = 80,
    max_images_per_doc: int = 12,
    render_vector_chart_pages: bool = True,
    vector_chart_min_drawings: int = 60,
    max_vector_pages_per_doc: int = 6,
    source_url: str | None = None,
) -> RawDocument:
    """Parse native and scanned PDFs into structured Markdown preserving tables and images.

    Strategy per page:
    - Extract tables via ``pdfplumber`` and render them as Markdown tables.
    - Extract text via PyMuPDF (``pymupdf``) keeping natural reading layout.
    - Extract embedded raster images to ``images_root/<doc_id>/``.
    - If a page has very little selectable text (< 40 chars), render the full page at 180 DPI
      as an ``ImageAsset`` so Vision LLM / OCR can read scanned tables and text.
    - If ``render_vector_chart_pages`` is enabled and a page contains dense vector graphics
      (``len(get_drawings()) >= vector_chart_min_drawings``, e.g., central bank vector charts),
      rasterize up to ``max_vector_pages_per_doc`` chart pages at 150 DPI for Vision LLM.
    """
    doc_images_dir = images_root / doc_id
    images: list[ImageAsset] = []
    seen_img_hashes: set[str] = set()
    page_blocks: list[str] = []
    has_tables = False
    img_idx = 0
    vector_pages_rendered = 0

    pdf = pymupdf.open(str(path))
    try:
        total_pages = len(pdf)
        pdf_title = (pdf.metadata or {}).get("title") or path.stem.replace("_", " ").title()

        with pdfplumber.open(str(path)) as plumber_pdf:
            for page_index in range(total_pages):
                page_num = page_index + 1
                fitz_page = pdf[page_index]
                page_text = fitz_page.get_text("text").strip()

                # Table extraction via pdfplumber (handles bordered & aligned financial tables)
                md_tables: list[str] = []
                if page_index < len(plumber_pdf.pages):
                    p_page = plumber_pdf.pages[page_index]
                    try:
                        tables = p_page.extract_tables() or []
                    except Exception as exc:
                        logger.debug(
                            "pdfplumber table extract error p.%d of %s: %s",
                            page_num,
                            path.name,
                            exc,
                        )
                        tables = []
                    for tbl in tables:
                        md_tbl = rows_to_markdown_table(tbl)
                        if md_tbl:
                            md_tables.append(md_tbl)
                            has_tables = True

                # Extract embedded images (deduplicated by sha256)
                page_img_notes: list[str] = []
                if len(images) < max_images_per_doc:
                    for img_info in fitz_page.get_images(full=True):
                        if len(images) >= max_images_per_doc:
                            break
                        xref = img_info[0]
                        try:
                            base = pdf.extract_image(xref)
                            img_bytes = base.get("image")
                            if not img_bytes:
                                continue
                            asset = save_image_asset(
                                data=img_bytes,
                                out_dir=doc_images_dir,
                                parent_doc_id=doc_id,
                                source_location=f"page_{page_num}",
                                index=img_idx,
                                min_width=min_image_width,
                                min_height=min_image_height,
                            )
                            if asset and asset.sha256 not in seen_img_hashes:
                                seen_img_hashes.add(asset.sha256)
                                images.append(asset)
                                img_idx += 1
                                page_img_notes.append(f"[IMAGE_REF:{asset.image_id}]")
                            elif asset:
                                Path(asset.image_path).unlink(missing_ok=True)
                        except Exception:
                            continue

                # Scanned page detection: low selectable text triggers full-page rasterization
                if len(page_text) < 40 and len(images) < max_images_per_doc:
                    pix = fitz_page.get_pixmap(dpi=180)
                    asset = save_image_asset(
                        data=pix.tobytes("png"),
                        out_dir=doc_images_dir,
                        parent_doc_id=doc_id,
                        source_location=f"scanned_page_{page_num}",
                        index=img_idx,
                        min_width=min_image_width,
                        min_height=min_image_height,
                    )
                    if asset:
                        images.append(asset)
                        img_idx += 1
                        page_img_notes.append(f"[IMAGE_REF:{asset.image_id}]")
                elif (
                    render_vector_chart_pages
                    and not page_img_notes
                    and vector_pages_rendered < max_vector_pages_per_doc
                    and len(images) < max_images_per_doc
                ):
                    try:
                        drawing_count = len(fitz_page.get_drawings())
                    except Exception:
                        drawing_count = 0
                    if drawing_count >= vector_chart_min_drawings:
                        pix = fitz_page.get_pixmap(dpi=150)
                        asset = save_image_asset(
                            data=pix.tobytes("png"),
                            out_dir=doc_images_dir,
                            parent_doc_id=doc_id,
                            source_location=f"vector_chart_page_{page_num}",
                            index=img_idx,
                            min_width=min_image_width,
                            min_height=min_image_height,
                        )
                        if asset and asset.sha256 not in seen_img_hashes:
                            seen_img_hashes.add(asset.sha256)
                            images.append(asset)
                            img_idx += 1
                            vector_pages_rendered += 1
                            page_img_notes.append(f"[IMAGE_REF:{asset.image_id}]")
                        elif asset:
                            Path(asset.image_path).unlink(missing_ok=True)

                parts = [f"## Page {page_num}"]
                if page_text:
                    parts.append(page_text)
                for t_idx, md_tbl in enumerate(md_tables, start=1):
                    parts.append(f"### Extracted Table {page_num}.{t_idx}\n{md_tbl}")
                if page_img_notes:
                    parts.append("\n".join(page_img_notes))
                page_blocks.append("\n\n".join(parts))
    finally:
        pdf.close()

    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=pdf_title.strip() or path.stem,
        source_path=str(path),
        file_format="pdf",
        source_url=source_url,
        total_pages=total_pages,
        has_tables=has_tables,
        has_images=len(images) > 0,
        image_count=len(images),
    )
    return RawDocument(
        doc_id=doc_id,
        content="\n\n".join(page_blocks),
        metadata=metadata,
        images=images,
    )


def parse_image_document(
    path: Path,
    doc_id: str,
    images_root: Path,
    source_url: str | None = None,
) -> RawDocument:
    """Wrap a standalone chart/scan image (.png/.jpg/.webp/.tiff) as a ``RawDocument``."""
    raw_bytes = path.read_bytes()
    doc_images_dir = images_root / doc_id
    asset = save_image_asset(
        data=raw_bytes,
        out_dir=doc_images_dir,
        parent_doc_id=doc_id,
        source_location="standalone_image",
        index=0,
        min_width=16,
        min_height=16,
    )
    images = [asset] if asset else []
    title = path.stem.replace("_", " ").replace("-", " ").title()
    placeholder = f"# {title}\n\nStandalone visual financial document (`{path.name}`).\n\n" + (
        f"[IMAGE_REF:{asset.image_id}]" if asset else ""
    )
    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=title,
        source_path=str(path),
        file_format=path.suffix.lstrip(".").lower(),
        source_url=source_url,
        has_tables=bool(asset and asset.table_detected),
        has_images=len(images) > 0,
        image_count=len(images),
    )
    return RawDocument(
        doc_id=doc_id,
        content=placeholder,
        metadata=metadata,
        images=images,
    )
