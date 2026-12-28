"""Export a 5% QA sample prioritizing tables, images, and substantive paragraphs."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from src.schemas import RawDocument


def _priority_score(doc: RawDocument) -> float:
    score = 0.0
    if doc.metadata.has_tables or "| --- |" in doc.content:
        score += 3.0
    if doc.metadata.has_images:
        score += 2.0
    if doc.metadata.file_format in {"xlsx", "pptx", "msg"}:
        score += 1.0
    # Slightly favor substantive documents over tiny boilerplate stubs
    score += min(1.5, len(doc.content) / 4000.0)
    return score


def export_qa_sample(
    docs: list[RawDocument],
    output_path: str | Path,
    sample_ratio: float = 0.05,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Export at least 1 (or ``ceil(ratio * N)``) prioritized documents to JSONL for human QA."""
    if not docs:
        return []

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    target_count = max(1, math.ceil(len(docs) * sample_ratio))

    rng = random.Random(seed)
    # Weighted priority shuffle: high-complexity docs appear first while preserving randomness.
    ranked = sorted(
        docs,
        key=lambda d: _priority_score(d) + rng.random() * 2.0,
        reverse=True,
    )
    selected = ranked[:target_count]

    records: list[dict[str, object]] = []
    with out.open("w", encoding="utf-8") as f:
        for doc in selected:
            preview = doc.content[:2500]
            record: dict[str, object] = {
                "doc_id": doc.doc_id,
                "title": doc.metadata.title,
                "file_format": doc.metadata.file_format,
                "company": doc.metadata.company,
                "doc_type": doc.metadata.doc_type,
                "has_tables": doc.metadata.has_tables,
                "has_images": doc.metadata.has_images,
                "image_count": doc.metadata.image_count,
                "attachment_count": doc.metadata.attachment_count,
                "content_length_chars": len(doc.content),
                "content_preview": preview,
                "qa_status": "pending_review",
            }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return records
