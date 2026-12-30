"""Local (PPR multi-hop subgraph) & Global (Louvain community) GraphRAG retrieval."""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from src.chunking.table_splitter import (
    RowGroupStack,
    classify_table_row,
    is_separator_line,
    is_table_line,
)
from src.config import GraphConfig
from src.embedding.embedder import CachedBatchEmbedder
from src.graph.canonicalizer import EntityCanonicalizer
from src.graph.protocol import GraphStore
from src.indexing.bm25 import tokenize_for_bm25
from src.indexing.entity_registry import (
    CompanyEntityRegistry,
    company_aliases_for,
    normalize_filter_value,
)
from src.indexing.protocol import ParentStoreProtocol
from src.indexing.vector_store import normalize_fiscal_period_key
from src.retrieval.query_analyzer import analyze_query
from src.schemas import (
    DocumentMetadata,
    GraphCommunity,
    GraphContext,
    RetrievalFilter,
    SearchTrace,
)

_HIGH_SIGNAL_RELATION_TYPES: frozenset[str] = frozenset(
    {
        "ISSUED_GUIDANCE_ON",
        "GOVERNS",
        "REGULATES",
        "SUPERVISES_RISK",
        "ATTACHED_TO",
        "SENT_EMAIL",
        "SENT_TO",
        "SUBSIDIARY_OF",
        "OWNED_BY",
        "ACQUIRED",
        "EXECUTIVE_OF",
    }
)


def _entity_idf_weight(doc_count: int, total_docs: int, power: float) -> float:
    """Compute smooth bounded entity IDF weight in ``[0.25, 4.0]``."""
    n_docs = max(1, total_docs)
    df = max(1, min(n_docs, doc_count))
    base = math.log(1.0 + (n_docs + 1.0) / (df + 1.0)) / math.log(2.0)
    return max(0.25, min(4.0, base**power))


def _node_degree(graph: nx.Graph, node: Any) -> int:
    """Return unweighted node degree as a plain ``int``."""
    return len(graph[node]) + (1 if graph.has_edge(node, node) else 0)


_WS_RE = re.compile(r"\s+")
_CITATION_HEADER_RE = re.compile(r"^(\[[^\n]{1,200}\])\n")
_LONE_HEADING_RE = re.compile(r"^#{1,3}\s+\S[^\n]*$")
_HARD_MARKER_RE = re.compile(r"^#{1,2}\s+\S")
_PAGE_RE = re.compile(r"^#{1,3}\s+Page\s+(\d+)\b", re.IGNORECASE)
_SLIDE_RE = re.compile(r"^#{1,3}\s+Slide\s+(\d+)\b", re.IGNORECASE)
_SHEET_RE = re.compile(r"^#{1,3}\s+Sheet:\s*([^\n(\[]+)", re.IGNORECASE)
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$")
_CAPTION_RE = re.compile(
    r"^(Slide\s+\d+\s+Table\s+\d+|Extracted Table\s+[\d.]+|Chart:|Embedded Chart Data|"
    r"Speaker Notes)",
    re.IGNORECASE,
)


@dataclass
class _SpannedBlock:
    """Prose or table block carrying exact character offsets into ``body``."""

    kind: str  # "prose" | "table"
    lines: list[str] = field(default_factory=list)
    line_spans: list[tuple[int, int]] = field(default_factory=list)
    header: str | None = None
    header_span: tuple[int, int] | None = None
    separator: str | None = None


def _segment_blocks_with_spans(text: str) -> list[_SpannedBlock]:
    """Segment ``text`` into prose and table blocks while tracking exact line char offsets."""
    raw_lines = text.splitlines(keepends=True)
    line_records: list[tuple[str, int, int]] = []
    pos = 0
    for raw_ln in raw_lines:
        clean_ln = raw_ln.rstrip("\r\n")
        line_records.append((clean_ln, pos, pos + len(clean_ln)))
        pos += len(raw_ln)

    blocks: list[_SpannedBlock] = []
    i = 0
    n = len(line_records)
    while i < n:
        line, l_start, l_end = line_records[i]
        if is_table_line(line):
            block = _SpannedBlock(kind="table")
            if (
                i + 1 < n
                and is_separator_line(line_records[i + 1][0])
                and not is_separator_line(line)
            ):
                block.header = line
                block.header_span = (l_start, l_end)
                block.separator = line_records[i + 1][0]
                i += 2
            while i < n and is_table_line(line_records[i][0]):
                ln_t, s_pos, e_pos = line_records[i]
                block.lines.append(ln_t)
                block.line_spans.append((s_pos, e_pos))
                i += 1
            blocks.append(block)
            continue
        if blocks and blocks[-1].kind == "prose":
            blocks[-1].lines.append(line)
            blocks[-1].line_spans.append((l_start, l_end))
        else:
            blocks.append(_SpannedBlock(kind="prose", lines=[line], line_spans=[(l_start, l_end)]))
        i += 1
    return [b for b in blocks if b.kind == "table" or "\n".join(b.lines).strip()]


def _split_long_prose_with_spans(
    paragraph: str,
    base_start: int,
    budget: int,
) -> list[tuple[str, int, int]]:
    """Split an oversized prose paragraph into overlapping windows <= ``budget`` chars with spans."""
    if len(paragraph) <= budget:
        return [(paragraph, base_start, base_start + len(paragraph))]

    windows: list[tuple[str, int, int]] = []
    stride = max(80, budget // 2)
    n = len(paragraph)
    start = 0
    while start < n:
        end = min(n, start + budget)
        if end < n:
            min_cut = start + int(budget * 0.75)
            cut = -1
            for delim in ("\n", ". ", "。", "！", "？", "; ", " "):
                pos = paragraph.rfind(delim, min_cut, end)
                if pos != -1:
                    cut = pos + len(delim)
                    break
            if cut > start:
                end = cut
        raw_slice = paragraph[start:end]
        lead_ws = len(raw_slice) - len(raw_slice.lstrip())
        chunk = raw_slice.strip()
        if chunk:
            c_start = base_start + start + lead_ws
            windows.append((chunk, c_start, c_start + len(chunk)))
        if end >= n:
            break
        start = max(start + 1, min(end, start + stride))
    return windows


def _extract_prose_windows_with_spans(
    block: _SpannedBlock,
    budget: int,
) -> list[tuple[str, int, int]]:
    """Build contiguous prose candidate windows <= ``budget`` chars, tracking exact char spans."""
    raw_paras: list[tuple[str, int, int]] = []
    cur_lines: list[str] = []
    cur_start: int | None = None
    cur_end: int = 0

    for ln, (l_start, l_end) in zip(block.lines, block.line_spans, strict=True):
        if not ln.strip():
            if cur_lines and cur_start is not None:
                joined = "\n".join(cur_lines).strip()
                if joined:
                    raw_paras.append((joined, cur_start, cur_end))
                cur_lines = []
                cur_start = None
            continue
        if cur_start is None:
            cur_start = l_start
        cur_lines.append(ln)
        cur_end = l_end
    if cur_lines and cur_start is not None:
        joined = "\n".join(cur_lines).strip()
        if joined:
            raw_paras.append((joined, cur_start, cur_end))

    merged: list[tuple[str, int, int]] = []
    pending_heading: list[tuple[str, int, int]] = []
    for para, p_start, p_end in raw_paras:
        if _LONE_HEADING_RE.match(para):
            pending_heading.append((para, p_start, p_end))
            continue
        if pending_heading:
            para = "\n".join([*(h for h, _, _ in pending_heading), para])
            p_start = pending_heading[0][1]
            pending_heading = []
        merged.append((para, p_start, p_end))
    if pending_heading:
        merged.append(
            (
                "\n".join(h for h, _, _ in pending_heading),
                pending_heading[0][1],
                pending_heading[-1][2],
            )
        )

    units: list[tuple[str, int, int]] = []
    for para, p_start, _p_end in merged:
        units.extend(_split_long_prose_with_spans(para, p_start, budget))

    if not units:
        return []

    windows: list[tuple[str, int, int]] = []
    num_units = len(units)
    for start in range(num_units):
        acc = units[start][0]
        win_start = units[start][1]
        win_end = units[start][2]
        end = start + 1
        while end < num_units and len(acc) + 2 + len(units[end][0]) <= budget:
            acc = f"{acc}\n\n{units[end][0]}"
            win_end = units[end][2]
            end += 1
        windows.append((acc, win_start, win_end))
        if end >= num_units:
            break
    return windows


def _extract_table_windows_with_spans(
    block: _SpannedBlock,
    budget: int,
) -> list[tuple[str, int, int]]:
    """Build Markdown table row-windows <= ``budget`` chars with column & row-group headers."""
    head_prefix = ""
    if block.header:
        sep = block.separator or "|---|"
        head = f"{block.header}\n{sep}"
        max_head = max(40, budget // 2)
        if len(head) > max_head:
            short_hdr = f"{block.header[: max(20, max_head - 12)].rstrip()} …|"
            head = f"{short_hdr}\n|---|"
        head_prefix = f"{head}\n"

    if not block.lines:
        if head_prefix:
            h_start, h_end = block.header_span or (0, 0)
            return [(head_prefix.rstrip("\n")[:budget], h_start, h_end)]
        return []

    row_budget = max(40, budget - len(head_prefix))
    max_group_chars = max(0, min(row_budget // 3, budget // 4))

    # Precompute active row-group breadcrumb prefix for every data row index.
    row_stack = RowGroupStack(max_depth=2)
    active_prefix_at: list[list[str]] = []
    for row in block.lines:
        kind, style_rank, clean_label = classify_table_row(row)
        active_prefix_at.append(row_stack.preview_prefix(kind, style_rank, clean_label))
        row_stack.advance(row, kind, style_rank, clean_label)

    windows: list[tuple[str, int, int]] = []
    num_rows = len(block.lines)
    start = 0
    while start < num_rows:
        prefix_rows: list[str] = []
        if start > 0 and max_group_chars > 0:
            cands = [r for r in active_prefix_at[start] if r != block.lines[start]]
            while cands:
                cand_len = sum(len(r) + 1 for r in cands)
                if cand_len <= max_group_chars and cand_len + len(block.lines[start]) <= row_budget:
                    prefix_rows = cands
                    break
                cands.pop(0)

        prefix_str = ("\n".join(prefix_rows) + "\n") if prefix_rows else ""
        avail_budget = max(20, row_budget - len(prefix_str))
        rows: list[str] = []
        used = 0
        end = start
        while end < num_rows:
            row = block.lines[end]
            add_len = len(row) if not rows else len(row) + 1
            if rows and used + add_len > avail_budget:
                break
            if not rows and len(row) > avail_budget:
                rows.append(row[:avail_budget])
                end += 1
                break
            rows.append(row)
            used += add_len
            end += 1
        win_start = block.line_spans[start][0]
        win_end = block.line_spans[max(start, end - 1)][1]
        windows.append((f"{head_prefix}{prefix_str}" + "\n".join(rows), win_start, win_end))
        if end >= num_rows:
            break
        span = end - start
        start = max(start + 1, end - (span // 3))
    return windows


def select_focused_passage_window_with_span(
    text: str,
    query: str,
    anchor_terms: Sequence[str] = (),
    max_chars: int = 1000,
    *,
    precomputed_query_tokens: AbstractSet[str] | None = None,
    precomputed_query_lower: str | None = None,
) -> tuple[str, int, int]:
    """Select the best query/anchor-overlap window and its exact ``(start, end)`` span in ``text``."""
    if not text or len(text) <= max_chars:
        return text, 0, len(text)

    citation_header = ""
    body = text
    body_offset = 0
    match = _CITATION_HEADER_RE.match(text)
    if match is not None:
        citation_header = match.group(1)
        body_offset = match.end()
        body = text[body_offset:]

    overhead = len(citation_header) + 1 if citation_header else 0
    body_budget = max(120, max_chars - overhead)

    candidates: list[tuple[str, int, int]] = []
    for block in _segment_blocks_with_spans(body):
        raw_cands = (
            _extract_table_windows_with_spans(block, body_budget)
            if block.kind == "table"
            else _extract_prose_windows_with_spans(block, body_budget)
        )
        for win_text, w_start, w_end in raw_cands:
            candidates.append((win_text, body_offset + w_start, body_offset + w_end))

    if not candidates:
        return text[:max_chars], 0, min(len(text), max_chars)

    q_tokens = (
        precomputed_query_tokens
        if precomputed_query_tokens is not None
        else frozenset(tokenize_for_bm25(query))
    )
    q_lower = (
        precomputed_query_lower
        if precomputed_query_lower is not None
        else _WS_RE.sub(" ", query.lower()).strip()
    )
    a_tokens = (
        frozenset(tokenize_for_bm25(" ".join(anchor_terms))) - q_tokens
        if anchor_terms
        else frozenset()
    )

    best_window, best_start, best_end = candidates[0]
    best_key = (-1.0, 0)
    for idx, (window, w_start, w_end) in enumerate(candidates):
        w_tokens = set(tokenize_for_bm25(window))
        q_overlap = (len(q_tokens & w_tokens) / len(q_tokens)) if q_tokens else 0.0
        a_overlap = (len(a_tokens & w_tokens) / len(a_tokens)) if a_tokens else 0.0
        exact_bonus = 0.25 if (q_lower and q_lower in _WS_RE.sub(" ", window.lower())) else 0.0
        score = q_overlap + 0.5 * a_overlap + exact_bonus
        key = (score, -idx)
        if key > best_key:
            best_key = key
            best_window = window
            best_start = w_start
            best_end = w_end

    assembled = f"{citation_header}\n{best_window}" if citation_header else best_window
    return assembled[:max_chars], best_start, best_end


def select_focused_passage_window(
    text: str,
    query: str,
    anchor_terms: Sequence[str] = (),
    max_chars: int = 1000,
    *,
    precomputed_query_tokens: AbstractSet[str] | None = None,
    precomputed_query_lower: str | None = None,
) -> str:
    """Select the highest query/anchor-overlap ~256-token window from a ParentChunk.

    Preserves any leading ``[citation]`` header and Markdown table column/row-group headers so
    graph-discovered parents match Qdrant ``ChildChunk`` length during reranking while
    full parent context continues to hydrate from ``ParentStore`` afterwards.
    """
    window, _start, _end = select_focused_passage_window_with_span(
        text,
        query,
        anchor_terms=anchor_terms,
        max_chars=max_chars,
        precomputed_query_tokens=precomputed_query_tokens,
        precomputed_query_lower=precomputed_query_lower,
    )
    return window


def _resolve_focused_window_metadata(
    parent_text: str,
    win_start: int,
    win_end: int,
    base_meta: DocumentMetadata,
) -> DocumentMetadata:
    """Resolve the exact slide/page/sheet container(s) overlapped by ``[win_start, win_end]``."""
    if not parent_text or win_end <= win_start:
        return base_meta

    intervals: list[tuple[int, int, int | None, int | None, str | None, str | None]] = []
    cur_page = base_meta.page_num
    cur_slide = base_meta.slide_num
    cur_sheet = base_meta.sheet_name
    cur_section = base_meta.section
    cur_start = 0
    last_sub: str | None = None
    saw_marker = False

    pos = 0
    for raw_ln in parent_text.splitlines(keepends=True):
        ln = raw_ln.rstrip("\r\n")
        if _HARD_MARKER_RE.match(ln):
            if pos > cur_start:
                intervals.append((cur_start, pos, cur_page, cur_slide, cur_sheet, cur_section))
            cur_start = pos
            saw_marker = True
            if m := _PAGE_RE.match(ln):
                cur_page = int(m.group(1))
                cur_section = last_sub or cur_section or ln.lstrip("#").strip()[:140]
            else:
                if m := _SLIDE_RE.match(ln):
                    cur_slide = int(m.group(1))
                if m := _SHEET_RE.match(ln):
                    cur_sheet = m.group(1).strip()[:120]
                if m := _HEADING_RE.match(ln):
                    cur_section = m.group(1).strip()[:140]
                last_sub = None
        elif ln.startswith("### ") and not _CAPTION_RE.match(ln[4:].strip()):
            last_sub = ln[4:].strip()[:140]
        pos += len(raw_ln)

    if pos > cur_start:
        intervals.append((cur_start, pos, cur_page, cur_slide, cur_sheet, cur_section))

    if not saw_marker or not intervals:
        return base_meta

    hit_ivs = [iv for iv in intervals if iv[1] > win_start and iv[0] < win_end]
    if not hit_ivs:
        return base_meta

    pages = list(dict.fromkeys(iv[2] for iv in hit_ivs if iv[2] is not None))
    slides = list(dict.fromkeys(iv[3] for iv in hit_ivs if iv[3] is not None))
    sheets = list(dict.fromkeys(iv[4] for iv in hit_ivs if iv[4] is not None))
    first_sec = next((iv[5] for iv in hit_ivs if iv[5]), base_meta.section)

    extra = dict(base_meta.extra)
    if len(pages) > 1:
        extra["pages"] = pages
        extra["page_range"] = [min(pages), max(pages)]
    elif len(pages) == 1:
        extra.pop("pages", None)
        extra.pop("page_range", None)

    if len(slides) > 1:
        extra["slides"] = slides
        extra["slide_range"] = [min(slides), max(slides)]
    elif len(slides) == 1:
        extra.pop("slides", None)
        extra.pop("slide_range", None)

    if len(sheets) > 1:
        extra["sheets"] = sheets
    elif len(sheets) == 1:
        extra.pop("sheets", None)

    return base_meta.model_copy(
        update={
            "page_num": pages[0] if pages else base_meta.page_num,
            "slide_num": slides[0] if slides else base_meta.slide_num,
            "sheet_name": sheets[0] if sheets else base_meta.sheet_name,
            "section": first_sec,
            "extra": extra,
        }
    )


def matches_retrieval_filter(
    meta: DocumentMetadata,
    flt: RetrievalFilter | None,
    *,
    entity_registry: CompanyEntityRegistry | None = None,
) -> bool:
    """Evaluate ``RetrievalFilter`` against ``DocumentMetadata`` identically to Qdrant pre-filters."""
    if flt is None or flt.is_empty():
        return True
    if flt.tenant_id is not None:
        want_tenant = normalize_filter_value(flt.tenant_id)
        if want_tenant is not None and normalize_filter_value(meta.tenant_id) != want_tenant:
            return False
    if flt.acl_groups:
        want_acls = {v for g in flt.acl_groups if (v := normalize_filter_value(g)) is not None}
        doc_acls = {v for g in meta.acl_groups if (v := normalize_filter_value(g)) is not None}
        if want_acls and not (want_acls & doc_acls):
            return False
    if flt.sensitivities:
        want_sens = {v for s in flt.sensitivities if (v := normalize_filter_value(s)) is not None}
        if want_sens and normalize_filter_value(meta.sensitivity) not in want_sens:
            return False
    if flt.doc_types:
        want_types = {v for dt in flt.doc_types if (v := normalize_filter_value(dt)) is not None}
        if want_types and normalize_filter_value(meta.doc_type) not in want_types:
            return False
    if flt.file_formats:
        want_fmts = {f.strip().lower() for f in flt.file_formats if f.strip()}
        if want_fmts and meta.file_format.strip().lower() not in want_fmts:
            return False
    if flt.companies:
        want_comps = {v for c in flt.companies if (v := normalize_filter_value(c)) is not None}
        doc_aliases = set(company_aliases_for(meta.company, registry=entity_registry))
        if want_comps and not (want_comps & doc_aliases):
            return False
    if flt.fiscal_periods:
        want_fps = {
            v for fp in flt.fiscal_periods if (v := normalize_fiscal_period_key(fp)) is not None
        }
        doc_fps = {
            v
            for fp in (meta.fiscal_period, *meta.fiscal_periods)
            if (v := normalize_fiscal_period_key(fp)) is not None
        }
        if want_fps and not (want_fps & doc_fps):
            return False
    if flt.doc_ids and meta.doc_id not in set(flt.doc_ids):
        return False
    if flt.has_tables is not None and meta.has_tables != flt.has_tables:
        return False
    if flt.has_images is not None and meta.has_images != flt.has_images:
        return False
    if flt.date_from is not None and (meta.doc_date is None or meta.doc_date < flt.date_from):
        return False
    return not (flt.date_to is not None and (meta.doc_date is None or meta.doc_date > flt.date_to))


class GraphSearcher:
    """Local PPR subgraph retriever & Global community retriever grounded in ParentStore."""

    def __init__(
        self,
        config: GraphConfig,
        graph_store: GraphStore,
        parent_store: ParentStoreProtocol,
        embedder: CachedBatchEmbedder | None = None,
        canonicalizer: EntityCanonicalizer | None = None,
        entity_registry: CompanyEntityRegistry | None = None,
    ) -> None:
        self.config = config
        self.graph_store = graph_store
        self.parent_store = parent_store
        self.embedder = embedder
        self.entity_registry = entity_registry
        self.canonicalizer = canonicalizer or EntityCanonicalizer(entity_registry=entity_registry)
        self._cached_rev: int = -1
        self._cached_nx: nx.Graph | None = None

    def _relation_type_multiplier(self, relation_type: str) -> float:
        if relation_type == "CO_MENTIONED_WITH":
            return float(self.config.co_mention_edge_weight_factor)
        if relation_type in _HIGH_SIGNAL_RELATION_TYPES:
            return 1.25
        return 1.0

    def _resolve_allowed_doc_ids(self, filters: RetrievalFilter | None) -> set[str] | None:
        if filters is None or filters.is_empty():
            return None
        doc_meta_map = self.parent_store.get_document_metadata()
        return {
            doc_id
            for doc_id, meta in doc_meta_map.items()
            if matches_retrieval_filter(meta, filters, entity_registry=self.entity_registry)
        }

    def _edge_numerator(
        self,
        edata: dict[str, Any],
        *,
        allowed_doc_ids: AbstractSet[str] | None = None,
        query_periods: AbstractSet[str] | None = None,
    ) -> tuple[float, bool]:
        """Compute relation- and temporally-weighted edge numerator."""
        edge_relations = edata.get("edge_relations")
        if edge_relations:
            total = 0.0
            kept = False
            q_periods = query_periods or frozenset()
            for entry in edge_relations:
                _rid = entry[0]
                rtype = entry[1]
                doc_w_map = entry[2]
                raw_w = entry[3]
                doc_p_map: dict[str, AbstractSet[str]] = entry[4] if len(entry) >= 5 else {}

                if allowed_doc_ids is not None:
                    if doc_w_map:
                        scoped_items = [
                            (did, float(w))
                            for did, w in doc_w_map.items()
                            if did in allowed_doc_ids
                        ]
                        w_scope = sum(w for _, w in scoped_items)
                        scoped_docs = [did for did, _ in scoped_items]
                    else:
                        edge_docs = edata.get("doc_ids")
                        w_scope = (
                            float(raw_w)
                            if (edge_docs and bool(set(edge_docs) & set(allowed_doc_ids)))
                            else 0.0
                        )
                        scoped_docs = list(edge_docs or ())
                else:
                    w_scope = (
                        sum(float(w) for w in doc_w_map.values()) if doc_w_map else float(raw_w)
                    )
                    scoped_docs = list(doc_w_map.keys()) if doc_w_map else []

                if w_scope > 0.0:
                    kept = True
                    temporal_mult = 1.0
                    if q_periods and doc_p_map:
                        edge_periods: set[str] = set()
                        for did in scoped_docs:
                            for raw_p in doc_p_map.get(did, ()):
                                norm_p = normalize_fiscal_period_key(raw_p)
                                if norm_p is not None:
                                    edge_periods.add(norm_p)
                        if edge_periods:
                            if edge_periods & set(q_periods):
                                temporal_mult = self.config.temporal_edge_boost
                            else:
                                temporal_mult = self.config.temporal_edge_decay
                    total += (
                        self._relation_type_multiplier(str(rtype))
                        * temporal_mult
                        * math.log1p(w_scope)
                    )
            return total, kept

        # Fallback for custom mock GraphStores without ``edge_relations``
        if allowed_doc_ids is not None and "doc_ids" in edata:
            edge_docs = edata.get("doc_ids") or frozenset()
            if not (set(edge_docs) & set(allowed_doc_ids)):
                return 0.0, False
        raw_w = max(0.0, float(edata.get("weight", 1.0)))
        if raw_w <= 0.0:
            return 0.0, False
        rtypes = edata.get("relation_types")
        tau = max(self._relation_type_multiplier(str(rt)) for rt in rtypes) if rtypes else 1.0
        return tau * math.log1p(raw_w), True

    def _annotate_full_graph(self, graph: nx.Graph) -> None:
        raw_total = graph.graph.get("total_docs")
        if isinstance(raw_total, int) and raw_total > 0:
            total_docs = raw_total
        else:
            all_doc_ids: set[str] = set()
            max_dc = 1
            for _nid, ndata in graph.nodes(data=True):
                ndocs = ndata.get("doc_ids")
                if ndocs:
                    all_doc_ids.update(ndocs)
                dc = ndata.get("doc_count")
                if isinstance(dc, int) and dc > max_dc:
                    max_dc = dc
            total_docs = max(len(all_doc_ids), max_dc, 1)

        power = self.config.ppr_entity_idf_power
        for _nid, ndata in graph.nodes(data=True):
            raw_dc = ndata.get("doc_count")
            ndocs = ndata.get("doc_ids")
            if isinstance(raw_dc, int) and raw_dc > 0:
                dc = raw_dc
            elif ndocs:
                dc = len(ndocs)
            else:
                dc = 1
            ndata["idf_weight"] = _entity_idf_weight(dc, total_docs, power)

        beta = self.config.ppr_hub_degree_penalty
        for u, v, edata in graph.edges(data=True):
            num, _kept = self._edge_numerator(edata, allowed_doc_ids=None)
            du = _node_degree(graph, u)
            dv = _node_degree(graph, v)
            hub_denom = (math.log(math.e + du) * math.log(math.e + dv)) ** (beta / 2.0)
            edata["ppr_weight"] = max(1e-6, num / hub_denom)

    def _project_filtered_graph(
        self,
        full_g: nx.Graph,
        allowed_doc_ids: AbstractSet[str],
    ) -> nx.Graph:
        active_g = nx.Graph()
        active_doc_ids: set[str] = set()

        for nid, ndata in full_g.nodes(data=True):
            node_docs = ndata.get("doc_ids") or frozenset()
            scoped_docs = frozenset(did for did in node_docs if did in allowed_doc_ids)
            if not scoped_docs:
                continue
            active_doc_ids.update(scoped_docs)
            copied = dict(ndata)
            copied["doc_ids"] = scoped_docs
            copied["doc_count"] = len(scoped_docs)
            active_g.add_node(nid, **copied)

        edge_numerators: dict[tuple[Any, Any], float] = {}
        for u, v, edata in full_g.edges(data=True):
            if u not in active_g or v not in active_g:
                continue
            num, kept = self._edge_numerator(edata, allowed_doc_ids=allowed_doc_ids)
            if not kept or num <= 0.0:
                continue
            edge_docs = edata.get("doc_ids") or frozenset()
            scoped_edocs = frozenset(did for did in edge_docs if did in allowed_doc_ids)
            active_doc_ids.update(scoped_edocs)
            copied_e = dict(edata)
            if scoped_edocs:
                copied_e["doc_ids"] = scoped_edocs
            active_g.add_edge(u, v, **copied_e)
            edge_numerators[(u, v)] = num

        n_scope = max(1, len(active_doc_ids))
        active_g.graph["total_docs"] = n_scope
        power = self.config.ppr_entity_idf_power
        for _nid, ndata in active_g.nodes(data=True):
            df = max(1, int(ndata.get("doc_count", 1)))
            ndata["idf_weight"] = _entity_idf_weight(df, n_scope, power)

        beta = self.config.ppr_hub_degree_penalty
        for u, v, edata in active_g.edges(data=True):
            du = _node_degree(active_g, u)
            dv = _node_degree(active_g, v)
            hub_denom = (math.log(math.e + du) * math.log(math.e + dv)) ** (beta / 2.0)
            num = edge_numerators.get((u, v), edge_numerators.get((v, u), 0.0))
            edata["ppr_weight"] = max(1e-6, num / hub_denom)

        return active_g

    def _get_nx_graph(self) -> nx.Graph:
        rev = self.graph_store.revision
        if self._cached_nx is None or self._cached_rev != rev:
            # Exclude FISCAL_PERIOD from multi-hop traversal so shared years don't form noisy hubs
            graph = self.graph_store.export_networkx(exclude_types={"FISCAL_PERIOD"})
            self._annotate_full_graph(graph)
            self._cached_nx = graph
            self._cached_rev = rev
        return self._cached_nx

    def _resolve_anchors(
        self,
        query: str,
        query_vector: list[float] | None,
        *,
        allowed_doc_ids: AbstractSet[str] | None = None,
        active_g: nx.Graph | None = None,
    ) -> list[tuple[str, float]]:
        anchor_scores: dict[str, float] = {}

        # 1. Exact deterministic gazetteer mentions in query
        for ent, _surface in self.canonicalizer.extract_catalog_mentions(query):
            if ent.entity_type == "FISCAL_PERIOD":
                continue
            if allowed_doc_ids is not None:
                if active_g is not None:
                    if ent.entity_id not in active_g:
                        continue
                elif not self.graph_store.get_entities(
                    [ent.entity_id], allowed_doc_ids=allowed_doc_ids
                ):
                    continue
            elif self.graph_store.get_entity(ent.entity_id) is None:
                continue
            anchor_scores[ent.entity_id] = max(anchor_scores.get(ent.entity_id, 0.0), 1.5)

        # 2. Hybrid FTS5 + dense entity resolution in SQLiteGraphStore
        resolved = self.graph_store.resolve_entities(
            query=query,
            query_vector=query_vector,
            top_k=self.config.max_anchor_entities,
            allowed_doc_ids=allowed_doc_ids,
        )
        for ent, sc in resolved:
            if ent.entity_type == "FISCAL_PERIOD":
                continue
            anchor_scores[ent.entity_id] = anchor_scores.get(ent.entity_id, 0.0) + sc

        return sorted(anchor_scores.items(), key=lambda kv: kv[1], reverse=True)[
            : self.config.max_anchor_entities
        ]

    def search_local(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        top_k: int | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[dict[str, Any]], GraphContext, SearchTrace]:
        """Run local multi-hop PPR graph retrieval and project hits onto provenance ParentChunks."""
        t0 = time.perf_counter()
        trace = SearchTrace(raw_query=query)
        limit = top_k if top_k is not None else self.config.graph_coarse_top_k

        if not self.config.enabled:
            trace.timings_ms["graph_ms"] = 0.0
            return [], GraphContext(), trace

        allowed_doc_ids = self._resolve_allowed_doc_ids(filters)
        if allowed_doc_ids is not None and not allowed_doc_ids:
            trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return [], GraphContext(), trace

        full_g = self._get_nx_graph()
        active_g = (
            self._project_filtered_graph(full_g, allowed_doc_ids)
            if allowed_doc_ids is not None
            else full_g
        )

        q_vec = precomputed_query_vector
        if q_vec is None and self.config.enable_entity_embeddings and self.embedder is not None:
            q_vec = self.embedder.embed_query(query)

        anchors = self._resolve_anchors(
            query,
            q_vec,
            allowed_doc_ids=allowed_doc_ids,
            active_g=active_g,
        )
        if not anchors:
            trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return [], GraphContext(), trace

        anchor_ids = [eid for eid, _ in anchors]
        trace.graph_entities = anchor_ids
        trace.effective_weights["graph_anchor_score"] = round(float(anchors[0][1]), 4)

        query_periods = frozenset(analyze_query(query, self.entity_registry).fiscal_periods)

        def _idf_w(eid: str) -> float:
            if eid in active_g:
                val = active_g.nodes[eid].get("idf_weight")
                if isinstance(val, (int, float)):
                    return float(val)
            return 1.0

        # Build bounded ego-subgraph around anchors & run Personalized PageRank
        ego_nodes: set[str] = set()
        hop_fallback_scores: dict[str, float] = {}
        for aid, asc in anchors:
            aid_idf = _idf_w(aid)
            if aid in active_g:
                lengths = nx.single_source_shortest_path_length(
                    active_g, aid, cutoff=max(1, self.config.max_hops)
                )
                for n, dist in lengths.items():
                    nid = str(n)
                    ego_nodes.add(nid)
                    hop_fallback_scores[nid] = hop_fallback_scores.get(nid, 0.0) + (
                        asc * aid_idf * (0.5 ** int(dist))
                    )
            else:
                ego_nodes.add(aid)
                hop_fallback_scores[aid] = hop_fallback_scores.get(aid, 0.0) + asc * aid_idf

        node_scores: dict[str, float] = {}
        subg_view = active_g.subgraph(ego_nodes)
        if query_periods and subg_view.number_of_edges() > 0:
            # Copy ego-subgraph only when applying query-specific temporal edge weights
            subg = nx.Graph()
            for n, ndata in subg_view.nodes(data=True):
                subg.add_node(n, **ndata)
            beta = self.config.ppr_hub_degree_penalty
            for u, v, edata in subg_view.edges(data=True):
                num, kept = self._edge_numerator(
                    edata,
                    allowed_doc_ids=allowed_doc_ids,
                    query_periods=query_periods,
                )
                if not kept or num <= 0.0:
                    continue
                du = _node_degree(active_g, u)
                dv = _node_degree(active_g, v)
                hub_denom = (math.log(math.e + du) * math.log(math.e + dv)) ** (beta / 2.0)
                subg.add_edge(u, v, ppr_weight=max(1e-6, num / hub_denom))
        else:
            subg = subg_view
        if subg.number_of_nodes() > 0 and subg.number_of_edges() > 0:
            weighted_subg_anchors = [(eid, sc * _idf_w(eid)) for eid, sc in anchors if eid in subg]
            total_anchor_w = sum(w for _, w in weighted_subg_anchors)
            if total_anchor_w > 0.0:
                pers = {eid: (w / total_anchor_w) for eid, w in weighted_subg_anchors}
                try:
                    ppr = nx.pagerank(
                        subg,
                        alpha=self.config.ppr_alpha,
                        personalization=pers,
                        weight="ppr_weight",
                        max_iter=200,
                        tol=1e-4,
                    )
                    for nid, ppr_val in ppr.items():
                        node_scores[str(nid)] = float(ppr_val)
                except Exception:
                    node_scores.update(hop_fallback_scores)
            else:
                node_scores.update(hop_fallback_scores)
        else:
            node_scores.update(hop_fallback_scores)

        # Ensure anchors stay prioritized even in disconnected components
        weighted_anchors = [(eid, sc * _idf_w(eid)) for eid, sc in anchors]
        total_prior_w = sum(w for _, w in weighted_anchors)
        if total_prior_w > 0.0:
            for eid, w in weighted_anchors:
                node_scores[eid] = node_scores.get(eid, 0.0) + 0.15 * (w / total_prior_w)

        ranked_node_ids = [
            eid
            for eid, _ in sorted(node_scores.items(), key=lambda kv: kv[1], reverse=True)[
                : self.config.max_subgraph_entities
            ]
        ]

        sub_ents, sub_rels = self.graph_store.get_neighbors(
            anchor_ids,
            hops=self.config.max_hops,
            max_edges=self.config.max_subgraph_edges,
            allowed_doc_ids=allowed_doc_ids,
        )
        ranked_ent_map = self.graph_store.get_entities(
            ranked_node_ids,
            allowed_doc_ids=allowed_doc_ids,
        )
        anchor_ents = [ranked_ent_map[eid] for eid in anchor_ids if eid in ranked_ent_map]
        all_ent_map = {e.entity_id: e for e in [*ranked_ent_map.values(), *sub_ents]}
        all_sub_ents = list(all_ent_map.values())
        graph_ctx = GraphContext(
            anchor_entities=anchor_ents,
            subgraph_entities=all_sub_ents[: self.config.max_subgraph_entities],
            relations=sub_rels,
        )

        # Project entity PPR scores + connecting edge evidence onto provenance (doc_id, parent_id)
        parent_scores: dict[str, float] = {}
        parent_entity_hits: dict[str, set[str]] = {}
        provenance_rows = self.graph_store.get_provenance_for_entities(
            ranked_node_ids,
            allowed_doc_ids=allowed_doc_ids,
        )
        for eid, _did, pid, conf in provenance_rows:
            if pid.endswith("::doc"):
                continue
            contribution = node_scores.get(eid, 0.0) * _idf_w(eid) * conf
            parent_scores[pid] = parent_scores.get(pid, 0.0) + contribution
            parent_entity_hits.setdefault(pid, set()).add(eid)

        # Boost parents that directly witness traversed edges between subgraph entities
        ranked_set = set(ranked_node_ids)
        for rel in sub_rels:
            if rel.source_id in ranked_set and rel.target_id in ranked_set:
                src_mass = node_scores.get(rel.source_id, 0.0) * _idf_w(rel.source_id)
                dst_mass = node_scores.get(rel.target_id, 0.0) * _idf_w(rel.target_id)
                edge_bonus = (
                    0.5
                    * (src_mass + dst_mass)
                    * self._relation_type_multiplier(rel.relation_type)
                    * min(3.0, math.log1p(max(0.0, rel.weight)))
                )
                for pid in rel.parent_ids:
                    if pid.endswith("::doc"):
                        continue
                    parent_scores[pid] = parent_scores.get(pid, 0.0) + edge_bonus
                    parent_entity_hits.setdefault(pid, set()).update([rel.source_id, rel.target_id])

        # Specificity-weighted multi-entity bridge bonus rewards parents connecting rare nodes
        for pid, hit_set in parent_entity_hits.items():
            if len(hit_set) >= 2:
                avg_idf = sum(_idf_w(e) for e in hit_set) / len(hit_set)
                parent_scores[pid] *= 1.0 + 0.15 * min(5.0, (len(hit_set) - 1) * min(2.0, avg_idf))

        if not parent_scores:
            trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return [], graph_ctx, trace

        # Hydrate candidates from ParentStore & apply RetrievalFilter
        slice_cap = (
            max(limit * 4, 200)
            if (filters is not None and filters.fiscal_periods)
            else max(limit * 3, 120)
        )
        ordered_pids = [
            pid
            for pid, _ in sorted(parent_scores.items(), key=lambda kv: kv[1], reverse=True)[
                :slice_cap
            ]
        ]
        parent_map = self.parent_store.get_parents(ordered_pids)

        query_tokens = frozenset(tokenize_for_bm25(query))
        query_lower = _WS_RE.sub(" ", query.lower()).strip()

        candidates: list[dict[str, Any]] = []
        for pid in ordered_pids:
            pchunk = parent_map.get(pid)
            if pchunk is None:
                continue
            if not matches_retrieval_filter(
                pchunk.metadata, filters, entity_registry=self.entity_registry
            ):
                continue
            sc = round(parent_scores[pid], 6)
            matched_eids = parent_entity_hits.get(pid, set())
            anchor_terms: list[str] = []
            for eid in matched_eids:
                ent = all_ent_map.get(eid)
                if ent is not None:
                    anchor_terms.append(ent.name)
                    anchor_terms.extend(ent.aliases[:3])
            focused_text, win_start, win_end = select_focused_passage_window_with_span(
                pchunk.text,
                query,
                anchor_terms=anchor_terms,
                max_chars=self.config.local_window_chars,
                precomputed_query_tokens=query_tokens,
                precomputed_query_lower=query_lower,
            )
            window_meta = _resolve_focused_window_metadata(
                pchunk.text, win_start, win_end, pchunk.metadata
            )
            candidates.append(
                {
                    "child_id": f"graph::{pid}",
                    "parent_id": pid,
                    "doc_id": pchunk.doc_id,
                    "child_text": focused_text,
                    "score": sc,
                    "source": "graph_local",
                    "metadata": window_meta,
                    "stage_scores": {
                        "graph_score": sc,
                        "graph_matched_entities": float(len(matched_eids)),
                    },
                }
            )
            if len(candidates) >= limit:
                break

        trace.graph_top10 = [str(c["doc_id"]) for c in candidates[:10]]
        trace.graph_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in candidates))
        trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return candidates, graph_ctx, trace

    async def asearch_local(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        top_k: int | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[dict[str, Any]], GraphContext, SearchTrace]:
        """Async wrapper embedding query off the event loop before running local graph search."""
        q_vec = precomputed_query_vector
        if q_vec is None and self.config.enable_entity_embeddings and self.embedder is not None:
            q_vec = await self.embedder.aembed_query(query)
        return await asyncio.to_thread(
            self.search_local,
            query,
            filters,
            top_k,
            q_vec,
        )

    def _sanitize_community_for_scope(
        self,
        comm: GraphCommunity,
        prov: list[tuple[str, str, str, float]],
        allowed_doc_ids: AbstractSet[str],
    ) -> GraphCommunity | None:
        """Restrict a mixed-scope community to in-scope docs/entities without leaking metadata."""
        if comm.doc_ids and set(comm.doc_ids) <= allowed_doc_ids:
            return comm

        in_scope_doc_set = {did for did in comm.doc_ids if did in allowed_doc_ids}
        for _eid, did, _pid, _conf in prov:
            if did in allowed_doc_ids:
                in_scope_doc_set.add(did)
        scoped_doc_ids = [did for did in comm.doc_ids if did in in_scope_doc_set]
        for _eid, did, _pid, _conf in prov:
            if did in in_scope_doc_set and did not in scoped_doc_ids:
                scoped_doc_ids.append(did)
        if not scoped_doc_ids:
            return None

        eid_scores: dict[str, float] = {}
        for eid, did, _pid, conf in prov:
            if did in allowed_doc_ids:
                eid_scores[eid] = eid_scores.get(eid, 0.0) + conf
        in_scope_eids = set(eid_scores)
        scoped_entity_ids = [eid for eid in comm.entity_ids if eid in in_scope_eids]
        if not scoped_entity_ids:
            return None

        ranked_eids = sorted(
            scoped_entity_ids,
            key=lambda eid: eid_scores.get(eid, 0.0),
            reverse=True,
        )
        ent_map = self.graph_store.get_entities(
            ranked_eids[:12],
            allowed_doc_ids=allowed_doc_ids,
        )
        scoped_top_names = [ent_map[eid].name for eid in ranked_eids if eid in ent_map][:6]
        if not scoped_top_names:
            scoped_top_names = ranked_eids[:6]
        safe_title = ", ".join(scoped_top_names[:3]) if scoped_top_names else "Scoped Cluster"
        safe_summary = (
            f"Scoped cluster covering {', '.join(scoped_top_names)} "
            f"across {len(scoped_doc_ids)} in-scope document(s)."
        )
        return comm.model_copy(
            update={
                "title": safe_title,
                "summary": safe_summary,
                "entity_ids": scoped_entity_ids,
                "top_entities": scoped_top_names,
                "doc_ids": scoped_doc_ids,
                "size": len(scoped_entity_ids),
            }
        )

    def search_global(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        level: int | None = 0,
        top_k: int | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[dict[str, Any]], GraphContext, SearchTrace]:
        """Search hierarchical Louvain community summaries for corpus-wide thematic queries."""
        t0 = time.perf_counter()
        trace = SearchTrace(raw_query=query)
        limit = top_k if top_k is not None else self.config.global_top_communities

        if not self.config.enabled or not self.config.enable_communities:
            trace.timings_ms["graph_ms"] = 0.0
            return [], GraphContext(), trace

        allowed_doc_ids = self._resolve_allowed_doc_ids(filters)
        if allowed_doc_ids is not None and not allowed_doc_ids:
            trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return [], GraphContext(), trace

        q_vec = precomputed_query_vector
        if q_vec is None and self.config.enable_entity_embeddings and self.embedder is not None:
            q_vec = self.embedder.embed_query(query)

        comm_hits = self.graph_store.search_communities(
            query=query,
            level=level,
            query_vector=q_vec,
            top_k=max(limit * 2, 10),
            allowed_doc_ids=allowed_doc_ids,
        )
        if not comm_hits and level is not None:
            comm_hits = self.graph_store.search_communities(
                query=query,
                level=None,
                query_vector=q_vec,
                top_k=max(limit * 2, 10),
                allowed_doc_ids=allowed_doc_ids,
            )

        # Resolve representative provenance ParentChunks for each matched community
        query_tokens = frozenset(tokenize_for_bm25(query))
        query_lower = _WS_RE.sub(" ", query.lower()).strip()
        parent_budget = max(300, self.config.local_window_chars)

        candidates: list[dict[str, Any]] = []
        resolved_comms: list[GraphCommunity] = []
        seen_parents: set[str] = set()
        for comm, score in comm_hits:
            prov = self.graph_store.get_provenance_for_entities(
                comm.entity_ids,
                allowed_doc_ids=allowed_doc_ids,
            )
            if allowed_doc_ids is not None:
                sanitized = self._sanitize_community_for_scope(comm, prov, allowed_doc_ids)
                if sanitized is None:
                    continue
                effective_comm = sanitized
            else:
                effective_comm = comm

            parent_counts: dict[str, float] = {}
            for _eid, _did, pid, conf in prov:
                if pid.endswith("::doc"):
                    continue
                parent_counts[pid] = parent_counts.get(pid, 0.0) + conf

            ranked_pids = [
                pid for pid, _ in sorted(parent_counts.items(), key=lambda kv: kv[1], reverse=True)
            ]
            parent_map = self.parent_store.get_parents(ranked_pids[:12])
            chosen_parent = None
            for pid in ranked_pids[:12]:
                pchunk = parent_map.get(pid)
                if pchunk is None or pid in seen_parents:
                    continue
                if not matches_retrieval_filter(
                    pchunk.metadata, filters, entity_registry=self.entity_registry
                ):
                    continue
                chosen_parent = pchunk
                break

            if chosen_parent is not None:
                seen_parents.add(chosen_parent.parent_id)
                resolved_comms.append(effective_comm)
                prefix = f"[Graph Community: {effective_comm.title}] {effective_comm.summary}\n\n"
                focused_parent, win_start, win_end = select_focused_passage_window_with_span(
                    chosen_parent.text,
                    query,
                    anchor_terms=effective_comm.top_entities,
                    max_chars=parent_budget,
                    precomputed_query_tokens=query_tokens,
                    precomputed_query_lower=query_lower,
                )
                window_meta = _resolve_focused_window_metadata(
                    chosen_parent.text, win_start, win_end, chosen_parent.metadata
                )
                candidates.append(
                    {
                        "child_id": f"community::{effective_comm.community_id}",
                        "parent_id": chosen_parent.parent_id,
                        "doc_id": chosen_parent.doc_id,
                        "child_text": prefix + focused_parent,
                        "score": round(score, 6),
                        "source": "graph_global",
                        "metadata": window_meta,
                        "stage_scores": {"community_score": round(score, 6)},
                    }
                )
            elif allowed_doc_ids is None:
                # Synthetic community-level candidate when no parent matched (unfiltered only)
                resolved_comms.append(effective_comm)
                doc_id = (
                    effective_comm.doc_ids[0]
                    if effective_comm.doc_ids
                    else effective_comm.community_id
                )
                candidates.append(
                    {
                        "child_id": f"community::{effective_comm.community_id}",
                        "parent_id": "",
                        "doc_id": doc_id,
                        "child_text": (
                            f"[Graph Community: {effective_comm.title}] {effective_comm.summary}"
                        ),
                        "score": round(score, 6),
                        "source": "graph_global",
                        "metadata": DocumentMetadata(
                            doc_id=doc_id,
                            title=effective_comm.title,
                            source_path=f"graph://{effective_comm.community_id}",
                            file_format="graph_community",
                        ),
                        "stage_scores": {"community_score": round(score, 6)},
                    }
                )
            if len(candidates) >= limit:
                break

        graph_ctx = GraphContext(communities=resolved_comms[:limit])
        trace.graph_top10 = [str(c["doc_id"]) for c in candidates[:10]]
        trace.graph_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in candidates))
        trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return candidates, graph_ctx, trace

    async def asearch_global(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        level: int | None = 0,
        top_k: int | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[dict[str, Any]], GraphContext, SearchTrace]:
        q_vec = precomputed_query_vector
        if q_vec is None and self.config.enable_entity_embeddings and self.embedder is not None:
            q_vec = await self.embedder.aembed_query(query)
        return await asyncio.to_thread(
            self.search_global,
            query,
            filters,
            level,
            top_k,
            q_vec,
        )
