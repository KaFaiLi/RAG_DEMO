"""PDF and standalone image parser with table-to-Markdown restoration & scanned-page OCR."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from src.config import PdfParsingConfig
from src.preprocessing.image_processor import save_image_asset
from src.preprocessing.pdf_layout import extract_pdf_layout
from src.schemas import DocumentMetadata, RawDocument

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
    source_url: str | None = None,
    options: PdfParsingConfig | None = None,
) -> RawDocument:
    """Parse digital, scanned, hybrid, and multi-column PDFs into structured Markdown.

    Uses PyMuPDF's unified coordinate space (``src.preprocessing.pdf_layout``) for text,
    tables, images, and vector drawings so tables are de-duplicated against prose and every
    element is emitted in natural reading order.
    """
    cfg = options or PdfParsingConfig()
    result = extract_pdf_layout(
        path=path,
        doc_id=doc_id,
        images_root=images_root,
        options=cfg,
        rows_to_markdown_table_fn=rows_to_markdown_table,
        min_image_width=min_image_width,
        min_image_height=min_image_height,
        max_images_per_doc=max_images_per_doc,
    )

    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=result.pdf_title,
        source_path=str(path),
        file_format="pdf",
        source_url=source_url,
        total_pages=result.total_pages,
        has_tables=result.has_tables,
        has_images=len(result.images) > 0,
        image_count=len(result.images),
        extra={
            "pdf_page_kinds": result.page_kinds,
            "pdf_tables_detected": result.tables_detected,
            "pdf_running_lines_removed": result.running_lines_removed,
            "pdf_fallback_pages": result.fallback_pages,
        },
    )
    return RawDocument(
        doc_id=doc_id,
        content="\n\n".join(result.page_blocks),
        metadata=metadata,
        images=result.images,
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
