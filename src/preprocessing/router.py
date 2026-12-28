"""Unified document parser router handling PDF, XLSX, PPTX, DOCX, MSG, EML, Images, and text."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
from pathlib import Path
from typing import Any

from src.config import AppConfig
from src.preprocessing.image_processor import ImageAnalyzer
from src.preprocessing.ocr_parser import (
    parse_image_document,
    parse_pdf_document,
)
from src.preprocessing.office_parsers import (
    parse_docx_document,
    parse_eml_document,
    parse_msg_document,
    parse_pptx_document,
    parse_xlsx_document,
)
from src.preprocessing.table_render import render_windowed_lines, render_windowed_table
from src.schemas import DocumentMetadata, RawDocument

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".xlsx",
    ".xlsm",
    ".pptx",
    ".docx",
    ".msg",
    ".eml",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".tiff",
    ".bmp",
    ".md",
    ".txt",
    ".csv",
}


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_doc_id(path: Path, prefix: str = "") -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in path.stem).strip("_")
    slug = "_".join(part for part in slug.split("_") if part)[:96]
    if prefix:
        return f"{prefix}__{slug}"
    return slug or hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]


def _load_manifest_map(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = data.get("files", [])
        mapping: dict[str, dict[str, Any]] = {}
        for e in entries:
            if e.get("relative_path"):
                mapping[str(e["relative_path"]).replace("\\", "/")] = e
            if e.get("filename"):
                mapping[str(e["filename"])] = e
        return mapping
    except Exception as exc:
        logger.warning("Failed to read manifest %s: %s", manifest_path, exc)
        return {}


def _parse_text_or_csv(
    path: Path,
    doc_id: str,
    source_url: str | None = None,
    max_rows_per_block: int = 45,
    max_csv_rows: int = 1000,
) -> RawDocument:
    ext = path.suffix.lstrip(".").lower()
    raw = path.read_text(encoding="utf-8", errors="replace")
    title = path.stem.replace("_", " ").title()
    has_tables = False
    extra: dict[str, Any] = {}
    if ext == "csv":
        reader = csv.reader(io.StringIO(raw))
        non_empty = [r for r in reader if any(c.strip() for c in r)]
        total_rows = len(non_empty)
        capped = non_empty[: max(1, max_csv_rows)]
        if total_rows > len(capped):
            logger.warning(
                "CSV %s has %d non-empty rows; indexing only the first %d",
                path.name,
                total_rows,
                len(capped),
            )
            extra["csv_truncated_rows"] = total_rows - len(capped)
        if not capped:
            content = raw
        else:
            max_col = max(len(r) for r in capped)
            if max_col >= 2 and len(capped) >= 2:
                header_row = [c.strip() for c in capped[0]]
                data_rows = [[c.strip() for c in r] for r in capped[1:]]
                sections = render_windowed_table(
                    f"## Sheet: {path.stem} [structured_dataset]",
                    header_row,
                    data_rows,
                    max_rows=max_rows_per_block,
                )
                content = f"# {title}\n\n" + "\n\n".join(sections)
                has_tables = True
            else:
                sections = render_windowed_lines(
                    f"## Sheet: {path.stem} [unstructured_list]",
                    [[c.strip() for c in r] for r in capped],
                    max_rows=max_rows_per_block,
                )
                content = f"# {title}\n\n" + "\n\n".join(sections)
    else:
        content = raw

    metadata = DocumentMetadata(
        doc_id=doc_id,
        title=title,
        source_path=str(path),
        file_format=ext,
        source_url=source_url,
        has_tables=has_tables,
        extra=extra,
    )
    return RawDocument(doc_id=doc_id, content=content, metadata=metadata)


def _enrich_doc_with_vision(
    doc: RawDocument,
    analyzer: ImageAnalyzer | None,
    max_images: int,
) -> RawDocument:
    """Replace ``[IMAGE_REF:<id>]`` markers with Vision/OCR descriptions inline."""
    if not doc.images:
        return doc

    analyzed_blocks: list[str] = []
    content = doc.content
    context_hint = f"{doc.metadata.title} ({doc.metadata.file_format})"

    for asset in doc.images[:max_images]:
        if analyzer is not None and analyzer.ocr_engine != "none":
            analyzer.analyze(asset, context_hint=context_hint)
        marker = f"[IMAGE_REF:{asset.image_id}]"
        if asset.description:
            replacement = (
                f"\n> **Visual Content ({asset.source_location} | "
                f"{asset.width}x{asset.height} | model={asset.vision_model or 'ocr'}):**\n"
                + "\n".join(f"> {line}" for line in asset.description.splitlines())
                + "\n"
            )
            if marker in content:
                content = content.replace(marker, replacement)
            else:
                analyzed_blocks.append(replacement)
        else:
            # Keep compact metadata reference even when Vision/OCR is disabled
            fallback = (
                f"[Extracted Image: {asset.source_location} | {asset.width}x{asset.height}px | "
                f"table_detected={asset.table_detected} | file={Path(asset.image_path).name}]"
            )
            if marker in content:
                content = content.replace(marker, fallback)

    if analyzed_blocks:
        content = content + "\n\n## Visual & Chart Transcripts\n\n" + "\n\n".join(analyzed_blocks)

    doc.content = content
    return doc


def parse_single_file(
    path: Path,
    config: AppConfig,
    analyzer: ImageAnalyzer | None = None,
    manifest_entry: dict[str, Any] | None = None,
    parent_email_doc_id: str | None = None,
    doc_id_override: str | None = None,
    _depth: int = 0,
) -> list[RawDocument]:
    """Parse one file (and recursively any non-image email attachments) into ``RawDocument``s."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        logger.debug("Skipping unsupported file extension: %s", path.name)
        return []

    doc_id = doc_id_override or make_doc_id(path, prefix=parent_email_doc_id or "")
    images_root = config.resolve_path(config.project.images_dir)
    attachments_root = config.resolve_path(config.project.processed_dir) / "attachments"
    prep = config.preprocessing
    source_url = (
        str(manifest_entry["url"]) if manifest_entry and manifest_entry.get("url") else None
    )

    if ext == ".pdf":
        doc = parse_pdf_document(
            path=path,
            doc_id=doc_id,
            images_root=images_root,
            min_image_width=prep.min_image_width,
            min_image_height=prep.min_image_height,
            max_images_per_doc=prep.max_images_per_doc,
            source_url=source_url,
            options=prep.pdf,
        )
    elif ext in {".xlsx", ".xlsm"}:
        doc = parse_xlsx_document(
            path=path,
            doc_id=doc_id,
            images_root=images_root,
            max_rows_per_block=prep.max_xlsx_rows_per_chunk_block,
            max_sheets=prep.max_xlsx_sheets_per_workbook,
            max_columns=prep.max_xlsx_columns,
            priority_sheets_first=prep.excel_priority_sheets_first,
            min_image_width=prep.min_image_width,
            min_image_height=prep.min_image_height,
            max_images_per_doc=prep.max_images_per_doc,
            source_url=source_url,
        )
    elif ext == ".pptx":
        doc = parse_pptx_document(
            path=path,
            doc_id=doc_id,
            images_root=images_root,
            min_image_width=prep.min_image_width,
            min_image_height=prep.min_image_height,
            max_images_per_doc=prep.max_images_per_doc,
            source_url=source_url,
        )
    elif ext == ".docx":
        doc = parse_docx_document(
            path=path,
            doc_id=doc_id,
            images_root=images_root,
            min_image_width=prep.min_image_width,
            min_image_height=prep.min_image_height,
            max_images_per_doc=prep.max_images_per_doc,
            source_url=source_url,
        )
    elif ext == ".msg":
        doc = parse_msg_document(
            path=path,
            doc_id=doc_id,
            images_root=images_root,
            attachments_root=attachments_root,
            min_image_width=min(80, prep.min_image_width),
            min_image_height=min(60, prep.min_image_height),
            max_images_per_doc=prep.max_images_per_doc,
            source_url=source_url,
        )
    elif ext == ".eml":
        doc = parse_eml_document(
            path=path,
            doc_id=doc_id,
            images_root=images_root,
            attachments_root=attachments_root,
            min_image_width=min(80, prep.min_image_width),
            min_image_height=min(60, prep.min_image_height),
            max_images_per_doc=prep.max_images_per_doc,
            source_url=source_url,
        )
    elif ext in {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"}:
        doc = parse_image_document(
            path=path,
            doc_id=doc_id,
            images_root=images_root,
            source_url=source_url,
        )
    else:
        doc = _parse_text_or_csv(
            path,
            doc_id=doc_id,
            source_url=source_url,
            max_rows_per_block=prep.max_xlsx_rows_per_chunk_block,
            max_csv_rows=prep.max_csv_rows,
        )

    doc.metadata.doc_hash = compute_file_sha256(path)
    if parent_email_doc_id:
        doc.metadata.parent_email_doc_id = parent_email_doc_id
    if manifest_entry:
        doc.metadata.company = manifest_entry.get("company") or doc.metadata.company
        doc.metadata.doc_type = manifest_entry.get("doc_type") or doc.metadata.doc_type
        doc.metadata.category = manifest_entry.get("category") or doc.metadata.category
        if manifest_entry.get("description"):
            doc.metadata.extra["manifest_description"] = manifest_entry["description"]

    if prep.enable_vision_descriptions:
        doc = _enrich_doc_with_vision(doc, analyzer=analyzer, max_images=prep.max_images_per_doc)
    else:
        doc = _enrich_doc_with_vision(doc, analyzer=None, max_images=prep.max_images_per_doc)

    results = [doc]

    # Recursively parse extracted email file attachments (depth-capped to prevent loops)
    if _depth < 2 and doc.attachments:
        for att in doc.attachments:
            att_path = Path(att.saved_path)
            if att_path.exists() and att_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    nested_docs = parse_single_file(
                        path=att_path,
                        config=config,
                        analyzer=analyzer,
                        parent_email_doc_id=doc.doc_id,
                        _depth=_depth + 1,
                    )
                    if nested_docs:
                        att.nested_doc_id = nested_docs[0].doc_id
                        results.extend(nested_docs)
                except Exception as exc:
                    logger.warning(
                        "Failed parsing email attachment %s from %s: %s",
                        att.filename,
                        doc.doc_id,
                        exc,
                    )

    return results


def discover_files(raw_dir: Path, limit: int | None = None) -> list[Path]:
    """Deterministically discover supported document files under ``raw_dir``."""
    files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return files[:limit] if limit is not None else files


def resolve_doc_ids_for_files(
    files: list[Path],
    raw_dir: Path,
    existing_owners: dict[str, str] | None = None,
) -> dict[str, str]:
    """Assign deterministic ``doc_id`` per relative file path, disambiguating collisions.

    Non-colliding files keep their exact ``make_doc_id(path)`` slug (aligned with golden eval);
    files sharing a stem across subdirectories or extensions get ``{slug}__{sha256(rel)[:8]}``.
    """
    owners = existing_owners or {}
    rel_and_base: list[tuple[str, str]] = []
    base_counts: dict[str, int] = {}

    for path in files:
        try:
            rel_key = path.relative_to(raw_dir).as_posix()
        except ValueError:
            rel_key = path.name
        base_id = make_doc_id(path)
        rel_and_base.append((rel_key, base_id))
        base_counts[base_id] = base_counts.get(base_id, 0) + 1

    resolved: dict[str, str] = {}
    for rel_key, base_id in rel_and_base:
        owner = owners.get(base_id)
        collides_with_batch = base_counts[base_id] > 1
        collides_with_existing = owner is not None and owner != rel_key
        if collides_with_batch or collides_with_existing:
            suffix = hashlib.sha256(rel_key.encode("utf-8")).hexdigest()[:8]
            disambiguated = f"{base_id}__{suffix}"
            logger.warning(
                "doc_id collision on '%s' for '%s'; disambiguated to '%s'",
                base_id,
                rel_key,
                disambiguated,
            )
            resolved[rel_key] = disambiguated
        else:
            resolved[rel_key] = base_id
    return resolved


def parse_files(
    files: list[Path],
    raw_dir: Path,
    config: AppConfig,
    analyzer: ImageAnalyzer | None = None,
    doc_id_overrides: dict[str, str] | None = None,
) -> tuple[list[RawDocument], dict[str, list[str]], list[str]]:
    """Parse an explicit file list and return ``(docs, rel_path_to_doc_ids, failed_rel_paths)``."""
    manifest_map = _load_manifest_map(config.resolve_path(config.project.manifest_path))
    id_map = (
        doc_id_overrides
        if doc_id_overrides is not None
        else resolve_doc_ids_for_files(files, raw_dir)
    )
    all_docs: list[RawDocument] = []
    source_to_doc_ids: dict[str, list[str]] = {}
    failed_rel_paths: list[str] = []

    for path in files:
        try:
            rel_key = path.relative_to(raw_dir).as_posix()
        except ValueError:
            rel_key = path.name
        logger.info("Parsing [%s] %s", path.suffix.lstrip(".").lower(), rel_key)
        try:
            manifest_entry = manifest_map.get(rel_key) or manifest_map.get(path.name)
            docs = parse_single_file(
                path=path,
                config=config,
                analyzer=analyzer,
                manifest_entry=manifest_entry,
                doc_id_override=id_map.get(rel_key),
            )
            all_docs.extend(docs)
            source_to_doc_ids[rel_key] = [d.doc_id for d in docs]
        except Exception as exc:
            logger.exception("Failed to parse %s: %s", rel_key, exc)
            failed_rel_paths.append(rel_key)
    return all_docs, source_to_doc_ids, failed_rel_paths


def parse_directory(
    raw_dir: Path,
    config: AppConfig,
    analyzer: ImageAnalyzer | None = None,
    limit: int | None = None,
) -> list[RawDocument]:
    """Parse all supported documents under ``raw_dir`` deterministically."""
    files = discover_files(raw_dir, limit=limit)
    docs, _source_map, _failed = parse_files(files, raw_dir, config=config, analyzer=analyzer)
    return docs
