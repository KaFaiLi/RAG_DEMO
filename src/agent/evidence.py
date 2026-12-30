"""Session-scoped EvidenceLedger and immutable ACL/scope filter merging for Agentic RAG."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.indexing.entity_registry import (
    CompanyEntityRegistry,
    company_aliases_for,
    normalize_filter_value,
)
from src.indexing.vector_store import normalize_fiscal_period_key
from src.retrieval.graph_search import matches_retrieval_filter
from src.schemas import (
    CalculationRecord,
    DocumentMetadata,
    EvidenceItem,
    RetrievalFilter,
    RetrievalResult,
)

if TYPE_CHECKING:
    from src.pipeline import EnterpriseRAGPipeline


def _format_int_span(values: list[int], singular: str, plural: str) -> str:
    """Format single, contiguous, or sparse container numbers (e.g. ``Slides 4–6`` / ``Slides 4, 6``)."""
    nums = sorted(set(values))
    if not nums:
        return ""
    if len(nums) == 1:
        return f"{singular} {nums[0]}"
    if nums == list(range(nums[0], nums[-1] + 1)):
        return f"{plural} {nums[0]}–{nums[-1]}"
    if len(nums) <= 4:
        return f"{plural} {', '.join(str(n) for n in nums)}"
    return f"{plural} {nums[0]}–{nums[-1]}"


def _format_sheet_span(sheets: list[str]) -> str:
    unique = list(dict.fromkeys(s.strip() for s in sheets if s.strip()))
    if not unique:
        return ""
    if len(unique) == 1:
        return f"Sheet: {unique[0]}"
    if len(unique) <= 3:
        return f"Sheets: {', '.join(unique)}"
    return f"Sheets: {unique[0]}, {unique[1]} (+{len(unique) - 2} more)"


def _extract_int_locations(
    scalar: int | None,
    extra: dict[str, Any],
    list_key: str,
    range_key: str,
) -> list[int]:
    raw_list = extra.get(list_key)
    if isinstance(raw_list, list):
        nums = [int(v) for v in raw_list if isinstance(v, int)]
        if nums:
            return list(dict.fromkeys(nums))
    raw_range = extra.get(range_key)
    if (
        isinstance(raw_range, (list, tuple))
        and len(raw_range) == 2
        and isinstance(raw_range[0], int)
        and isinstance(raw_range[1], int)
    ):
        lo, hi = int(raw_range[0]), int(raw_range[1])
        if lo <= hi and (hi - lo) <= 100:
            return list(range(lo, hi + 1))
        return [lo, hi]
    return [scalar] if scalar is not None else []


def _extract_sheet_locations(scalar: str | None, extra: dict[str, Any]) -> list[str]:
    raw_list = extra.get("sheets")
    if isinstance(raw_list, list):
        names = [str(v).strip() for v in raw_list if str(v).strip()]
        if names:
            return list(dict.fromkeys(names))
    return [scalar.strip()] if scalar and scalar.strip() else []


def _format_citation_from_parts(
    source_path: str,
    fiscal_period: str | None,
    sheets: list[str],
    slides: list[int],
    pages: list[int],
    section: str | None,
) -> str:
    fname = Path(source_path).name
    parts = [fname]
    if fiscal_period:
        parts.append(fiscal_period)
    if sheets:
        parts.append(_format_sheet_span(sheets))
    elif slides:
        parts.append(_format_int_span(slides, "Slide", "Slides"))
    elif pages:
        parts.append(_format_int_span(pages, "Page", "Pages"))
    elif section:
        parts.append(section[:50])
    return "[" + " | ".join(parts) + "]"


def format_citation(meta: DocumentMetadata) -> str:
    """Build a canonical human-readable bracket citation from ``DocumentMetadata``."""
    extra = meta.extra if isinstance(meta.extra, dict) else {}
    sheets = _extract_sheet_locations(meta.sheet_name, extra)
    slides = _extract_int_locations(meta.slide_num, extra, "slides", "slide_range")
    pages = _extract_int_locations(meta.page_num, extra, "pages", "page_range")
    return _format_citation_from_parts(
        source_path=meta.source_path,
        fiscal_period=meta.fiscal_period,
        sheets=sheets,
        slides=slides,
        pages=pages,
        section=meta.section,
    )


class EvidenceLedger:
    """Thread-safe per-run store mapping ``[E#]`` and ``[C#]`` IDs to retrieved evidence."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[EvidenceItem] = []
        self._by_eid: dict[str, EvidenceItem] = {}
        self._dedup_to_eid: dict[str, str] = {}
        self._calcs: list[CalculationRecord] = []
        self._calcs_by_id: dict[str, CalculationRecord] = {}

    def register_retrieval_hit(
        self,
        hit: RetrievalResult,
        *,
        source_tool: str = "search_financial_documents",
        parent_index: int | None = None,
    ) -> tuple[EvidenceItem, bool]:
        """Register a ``RetrievalResult``, deduplicating identical ``parent_id``s while merging spans."""
        meta = hit.metadata
        extra = meta.extra if isinstance(meta.extra, dict) else {}
        hit_sheets = _extract_sheet_locations(meta.sheet_name, extra)
        hit_slides = _extract_int_locations(meta.slide_num, extra, "slides", "slide_range")
        hit_pages = _extract_int_locations(meta.page_num, extra, "pages", "page_range")
        hit_periods = list(meta.fiscal_periods) or (
            [meta.fiscal_period] if meta.fiscal_period else []
        )
        citation = format_citation(meta)
        dedup_key = f"parent:{hit.parent_id}" if hit.parent_id else f"doc:{hit.doc_id}:{citation}"

        with self._lock:
            if dedup_key in self._dedup_to_eid:
                eid = self._dedup_to_eid[dedup_key]
                existing = self._by_eid[eid]
                merged_meta = dict(existing.metadata)

                prev_sheets = _extract_sheet_locations(
                    str(merged_meta.get("sheet_name") or "") or None, merged_meta
                )
                prev_slides = _extract_int_locations(
                    merged_meta.get("slide_num")
                    if isinstance(merged_meta.get("slide_num"), int)
                    else None,
                    merged_meta,
                    "slides",
                    "slide_range",
                )
                prev_pages = _extract_int_locations(
                    merged_meta.get("page_num")
                    if isinstance(merged_meta.get("page_num"), int)
                    else None,
                    merged_meta,
                    "pages",
                    "page_range",
                )

                merged_sheets = list(dict.fromkeys([*prev_sheets, *hit_sheets]))
                merged_slides = sorted({*prev_slides, *hit_slides})
                merged_pages = sorted({*prev_pages, *hit_pages})

                prev_periods = [
                    str(p)
                    for p in (merged_meta.get("fiscal_periods") or [])
                    if isinstance(p, str) and p.strip()
                ]
                seen_fp_keys: set[str] = set()
                merged_periods: list[str] = []
                for p in [*prev_periods, *hit_periods]:
                    k = normalize_fiscal_period_key(p)
                    if k is not None and k not in seen_fp_keys:
                        seen_fp_keys.add(k)
                        merged_periods.append(p)

                if merged_sheets:
                    merged_meta["sheets"] = merged_sheets
                    merged_meta["sheet_name"] = merged_sheets[0]
                if merged_slides:
                    merged_meta["slides"] = merged_slides
                    merged_meta["slide_num"] = merged_slides[0]
                    if len(merged_slides) > 1:
                        merged_meta["slide_range"] = [merged_slides[0], merged_slides[-1]]
                if merged_pages:
                    merged_meta["pages"] = merged_pages
                    merged_meta["page_num"] = merged_pages[0]
                    if len(merged_pages) > 1:
                        merged_meta["page_range"] = [merged_pages[0], merged_pages[-1]]
                if merged_periods:
                    merged_meta["fiscal_periods"] = merged_periods

                merged_citation = _format_citation_from_parts(
                    source_path=str(merged_meta.get("source_path") or meta.source_path),
                    fiscal_period=(
                        str(merged_meta["fiscal_period"])
                        if merged_meta.get("fiscal_period")
                        else meta.fiscal_period
                    ),
                    sheets=merged_sheets,
                    slides=merged_slides,
                    pages=merged_pages,
                    section=(
                        str(merged_meta["section"]) if merged_meta.get("section") else meta.section
                    ),
                )
                if merged_citation != existing.citation or merged_meta != existing.metadata:
                    updated = existing.model_copy(
                        update={"citation": merged_citation, "metadata": merged_meta}
                    )
                    self._by_eid[eid] = updated
                    for idx, it in enumerate(self._items):
                        if it.eid == eid:
                            self._items[idx] = updated
                            break
                    return updated, True
                return existing, True

        item_meta: dict[str, Any] = {
            "source_path": meta.source_path,
            "file_format": meta.file_format,
            "company": meta.company,
            "doc_type": meta.doc_type,
            "fiscal_period": meta.fiscal_period,
            "fiscal_periods": hit_periods,
            "sheet_name": meta.sheet_name,
            "slide_num": meta.slide_num,
            "page_num": meta.page_num,
            "section": meta.section,
        }
        if hit_sheets:
            item_meta["sheets"] = hit_sheets
        if hit_slides:
            item_meta["slides"] = hit_slides
            if len(hit_slides) > 1:
                item_meta["slide_range"] = [min(hit_slides), max(hit_slides)]
        if hit_pages:
            item_meta["pages"] = hit_pages
            if len(hit_pages) > 1:
                item_meta["page_range"] = [min(hit_pages), max(hit_pages)]

        return self.register_custom(
            doc_id=hit.doc_id,
            citation=citation,
            excerpt=hit.parent_text,
            source_tool=source_tool,
            parent_id=hit.parent_id,
            parent_index=parent_index,
            score=hit.score,
            metadata=item_meta,
            dedup_key=dedup_key,
        )

    def register_custom(
        self,
        *,
        doc_id: str,
        citation: str,
        excerpt: str,
        source_tool: str,
        parent_id: str = "",
        parent_index: int | None = None,
        score: float | None = None,
        metadata: dict[str, Any] | None = None,
        dedup_key: str | None = None,
    ) -> tuple[EvidenceItem, bool]:
        """Register an arbitrary evidence block (chunk, Excel slice, image Q&A, community)."""
        with self._lock:
            if dedup_key and dedup_key in self._dedup_to_eid:
                existing = self._by_eid[self._dedup_to_eid[dedup_key]]
                return existing, True
            eid = f"E{len(self._items) + 1}"
            item = EvidenceItem(
                eid=eid,
                doc_id=doc_id,
                parent_id=parent_id,
                parent_index=parent_index,
                citation=citation,
                excerpt=excerpt,
                source_tool=source_tool,
                score=score,
                metadata=dict(metadata) if metadata else {},
            )
            self._items.append(item)
            self._by_eid[eid] = item
            if dedup_key:
                self._dedup_to_eid[dedup_key] = eid
            return item, False

    def register_calculation(
        self,
        *,
        expression: str,
        result: str,
        label: str = "",
    ) -> CalculationRecord:
        """Record a deterministic AST calculation as ``[C#]``."""
        with self._lock:
            calc_id = f"C{len(self._calcs) + 1}"
            rec = CalculationRecord(
                calc_id=calc_id,
                expression=expression,
                result=result,
                label=label,
            )
            self._calcs.append(rec)
            self._calcs_by_id[calc_id] = rec
            return rec

    def get(self, eid: str) -> EvidenceItem | None:
        with self._lock:
            return self._by_eid.get(eid)

    def get_calculation(self, calc_id: str) -> CalculationRecord | None:
        with self._lock:
            return self._calcs_by_id.get(calc_id)

    def items(self) -> list[EvidenceItem]:
        with self._lock:
            return list(self._items)

    def calculations(self) -> list[CalculationRecord]:
        with self._lock:
            return list(self._calcs)

    def doc_ids_consulted(self) -> list[str]:
        with self._lock:
            return list(dict.fromkeys(i.doc_id for i in self._items if i.doc_id))

    def valid_eids(self) -> set[str]:
        with self._lock:
            return set(self._by_eid.keys())

    def valid_calc_ids(self) -> set[str]:
        with self._lock:
            return set(self._calcs_by_id.keys())


def _intersect_normalized(
    locked: list[str] | None,
    requested: list[str] | None,
    *,
    normalizer: Any = normalize_filter_value,
) -> tuple[list[str] | None, bool]:
    if not locked:
        return (list(requested) if requested else None), False
    if not requested:
        return list(locked), False
    locked_norm = {n for v in locked if (n := normalizer(v)) is not None}
    kept = [v for v in requested if normalizer(v) in locked_norm]
    if not kept:
        return None, True
    return kept, False


def _intersect_companies(
    locked: list[str] | None,
    requested: list[str] | None,
    entity_registry: CompanyEntityRegistry | None,
) -> tuple[list[str] | None, bool]:
    if not locked:
        return (list(requested) if requested else None), False
    if not requested:
        return list(locked), False
    locked_aliases: set[str] = set()
    for comp in locked:
        locked_aliases.update(company_aliases_for(comp, registry=entity_registry))
        norm = normalize_filter_value(comp)
        if norm:
            locked_aliases.add(norm)
    kept: list[str] = []
    for req in requested:
        req_aliases = set(company_aliases_for(req, registry=entity_registry))
        norm = normalize_filter_value(req)
        if norm:
            req_aliases.add(norm)
        if req_aliases & locked_aliases:
            kept.append(req)
    if not kept:
        return None, True
    return kept, False


def merge_security_filter(
    security_filter: RetrievalFilter | None,
    requested_filter: RetrievalFilter | None,
    *,
    entity_registry: CompanyEntityRegistry | None = None,
) -> tuple[RetrievalFilter | None, bool]:
    """Intersect an immutable ``security_filter`` with an LLM-requested ``RetrievalFilter``.

    Returns ``(merged_filter, impossible)``. When ``impossible`` is ``True``, the requested
    filter is disjoint from the caller's security scope and tools must return 0 results.
    """
    if security_filter is None or security_filter.is_empty():
        if requested_filter is None or requested_filter.is_empty():
            return None, False
        return requested_filter, False

    if requested_filter is None or requested_filter.is_empty():
        return security_filter.model_copy(deep=True), False

    # Security fields are always locked to security_filter (LLM can never override or widen).
    tenant_id = security_filter.tenant_id
    acl_groups = list(security_filter.acl_groups) if security_filter.acl_groups else None
    sensitivities = list(security_filter.sensitivities) if security_filter.sensitivities else None

    doc_types, imp = _intersect_normalized(security_filter.doc_types, requested_filter.doc_types)
    if imp:
        return None, True

    file_formats, imp = _intersect_normalized(
        security_filter.file_formats,
        requested_filter.file_formats,
        normalizer=lambda v: v.strip().lower() if v and v.strip() else None,
    )
    if imp:
        return None, True

    companies, imp = _intersect_companies(
        security_filter.companies, requested_filter.companies, entity_registry
    )
    if imp:
        return None, True

    fiscal_periods, imp = _intersect_normalized(
        security_filter.fiscal_periods,
        requested_filter.fiscal_periods,
        normalizer=normalize_fiscal_period_key,
    )
    if imp:
        return None, True

    doc_ids: list[str] | None
    if security_filter.doc_ids and requested_filter.doc_ids:
        allowed_set = set(security_filter.doc_ids)
        doc_ids = [d for d in requested_filter.doc_ids if d in allowed_set]
        if not doc_ids:
            return None, True
    elif security_filter.doc_ids:
        doc_ids = list(security_filter.doc_ids)
    elif requested_filter.doc_ids:
        doc_ids = list(requested_filter.doc_ids)
    else:
        doc_ids = None

    date_from = security_filter.date_from
    if requested_filter.date_from is not None:
        date_from = (
            max(date_from, requested_filter.date_from)
            if date_from is not None
            else requested_filter.date_from
        )

    date_to = security_filter.date_to
    if requested_filter.date_to is not None:
        date_to = (
            min(date_to, requested_filter.date_to)
            if date_to is not None
            else requested_filter.date_to
        )

    if date_from is not None and date_to is not None and date_from > date_to:
        return None, True

    has_tables = security_filter.has_tables
    if requested_filter.has_tables is not None:
        if has_tables is not None and has_tables != requested_filter.has_tables:
            return None, True
        has_tables = requested_filter.has_tables

    has_images = security_filter.has_images
    if requested_filter.has_images is not None:
        if has_images is not None and has_images != requested_filter.has_images:
            return None, True
        has_images = requested_filter.has_images

    merged = RetrievalFilter(
        doc_types=doc_types,
        file_formats=file_formats,
        companies=companies,
        fiscal_periods=fiscal_periods,
        date_from=date_from,
        date_to=date_to,
        doc_ids=doc_ids,
        has_tables=has_tables,
        has_images=has_images,
        tenant_id=tenant_id,
        acl_groups=acl_groups,
        sensitivities=sensitivities,
    )
    return (None if merged.is_empty() else merged), False


def allowed_doc_ids_for_filter(
    pipeline: EnterpriseRAGPipeline,
    security_filter: RetrievalFilter | None,
) -> set[str] | None:
    """Resolve the allowed ``doc_id`` set under ``security_filter``, or ``None`` if unrestricted."""
    if security_filter is None or security_filter.is_empty():
        return None
    meta_map = pipeline.parent_store.get_document_metadata()
    return {
        did
        for did, meta in meta_map.items()
        if matches_retrieval_filter(
            meta,
            security_filter,
            entity_registry=pipeline.entity_registry,
        )
    }
