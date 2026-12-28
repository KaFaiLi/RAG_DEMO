"""Generic layout-aware PDF parser built on a single PyMuPDF coordinate space.

Handles digital, scanned, broken-encoding (garbled), hybrid image/infographic, and
vector-chart pages; ruled and validated borderless tables with text de-duplication;
external table headers and cross-page table continuations; multi-column XY-cut reading
order; running header/footer and page-number stripping; font-size heading detection
(emitted as ``### `` so ``## Page N`` stays the hard page boundary); dehyphenation;
in-flow embedded images; encrypted PDF detection; and per-page fallback resilience.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pymupdf

from src.config import PdfParsingConfig
from src.preprocessing.image_processor import save_image_asset
from src.schemas import ImageAsset

logger = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]  # (x0, y0, x1, y1)
PageKind = Literal["digital", "scanned", "hybrid"]

_CID_RE = re.compile(r"\(cid:\d+\)")
_DIGIT_RE = re.compile(r"\d+")
_PAGE_NUM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\d{1,5}$"),
    re.compile(r"^[-–—•·]\s*\d{1,5}\s*[-–—•·]$"),
    re.compile(r"^page\s+\d{1,5}(\s*(of|/)\s*\d{1,5})?$", re.IGNORECASE),
    re.compile(r"^\d{1,5}\s*/\s*\d{1,5}$"),
    re.compile(r"^p\.\s*\d{1,5}$", re.IGNORECASE),
)
_NUMERIC_CELL_RE = re.compile(r"(\d|[$€£¥%]|^\(\s*\d[\d,.]*\s*\)$)")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


@dataclass
class TextLine:
    """Single extracted text line with font & geometry metrics."""

    bbox: BBox
    text: str
    weighted_size: float
    max_size: float
    is_bold: bool
    char_count: int


@dataclass
class ExtractedTable:
    """Validated table extracted from a single PDF page."""

    bbox: BBox
    rows: list[list[str]]
    col_count: int
    strategy: str
    continued_from_page: int | None = None


@dataclass
class LayoutElement:
    """Ordered layout unit inside a page (line, table, or embedded image)."""

    kind: Literal["line", "table", "image"]
    bbox: BBox
    line: TextLine | None = None
    table: ExtractedTable | None = None
    image_ref: str = ""


@dataclass
class PdfLayoutResult:
    """Full structured extraction result for one PDF file."""

    page_blocks: list[str]
    images: list[ImageAsset]
    total_pages: int
    pdf_title: str
    has_tables: bool
    page_kinds: dict[str, int] = field(
        default_factory=lambda: {"digital": 0, "scanned": 0, "hybrid": 0}
    )
    tables_detected: int = 0
    running_lines_removed: int = 0
    fallback_pages: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Geometry & text helpers
# ---------------------------------------------------------------------------


def _bbox_area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _bbox_intersection_area(a: BBox, b: BBox) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _point_in_bbox(px: float, py: float, b: BBox, tol: float = 2.0) -> bool:
    return (b[0] - tol) <= px <= (b[2] + tol) and (b[1] - tol) <= py <= (b[3] + tol)


def _union_area(rects: list[BBox], clip: BBox) -> float:
    """Exact area of the union of axis-aligned rectangles clipped to ``clip`` (sweep-line)."""
    clipped: list[BBox] = []
    for r in rects:
        x0 = max(r[0], clip[0])
        y0 = max(r[1], clip[1])
        x1 = min(r[2], clip[2])
        y1 = min(r[3], clip[3])
        if x1 > x0 and y1 > y0:
            clipped.append((x0, y0, x1, y1))
    if not clipped:
        return 0.0

    xs = sorted({x for r in clipped for x in (r[0], r[2])})
    area = 0.0
    for i in range(len(xs) - 1):
        lx, rx = xs[i], xs[i + 1]
        dx = rx - lx
        if dx <= 0:
            continue
        ys = sorted((r[1], r[3]) for r in clipped if r[0] <= lx and r[2] >= rx)
        if not ys:
            continue
        cur_y0, cur_y1 = ys[0]
        dy = 0.0
        for y0, y1 in ys[1:]:
            if y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                dy += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        dy += cur_y1 - cur_y0
        area += dx * dy
    return area


def _normalize_running_line(text: str) -> str:
    compact = " ".join(text.split()).strip().lower()
    return _DIGIT_RE.sub("#", compact)


def _is_page_number_line(text: str) -> bool:
    compact = " ".join(text.split()).strip()
    return any(p.match(compact) for p in _PAGE_NUM_PATTERNS)


def _compute_garbled_ratio(lines: list[TextLine]) -> tuple[int, int, float]:
    """Return ``(alnum_chars, non_ws_chars, garbled_ratio)`` across page lines."""
    full = "\n".join(ln.text for ln in lines)
    cid_matches = _CID_RE.findall(full)
    cid_char_len = sum(len(m) for m in cid_matches)
    cleaned = _CID_RE.sub("", full)

    non_ws = 0
    alnum = 0
    garbled = cid_char_len
    for ch in cleaned:
        if ch.isspace():
            continue
        non_ws += 1
        code = ord(ch)
        if (
            ch == "\ufffd"
            or code < 32
            or 0xE000 <= code <= 0xF8FF
            or 0xF0000 <= code <= 0xFFFFD
            or 0x100000 <= code <= 0x10FFFD
        ):
            garbled += 1
        elif ch.isalnum():
            alnum += 1

    total_non_ws = non_ws + cid_char_len
    ratio = (garbled / total_non_ws) if total_non_ws > 0 else 0.0
    return alnum, total_non_ws, ratio


# ---------------------------------------------------------------------------
# Pass 1: text lines, body font size & running headers/footers
# ---------------------------------------------------------------------------


def _extract_page_lines(page: Any, dehyphenate: bool) -> list[TextLine]:
    flags = int(pymupdf.TEXTFLAGS_DICT)
    if dehyphenate:
        flags |= int(pymupdf.TEXT_DEHYPHENATE)
    else:
        flags &= ~int(pymupdf.TEXT_DEHYPHENATE)

    raw_dict = page.get_text("dict", flags=flags)
    lines: list[TextLine] = []
    for block in raw_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            pieces: list[str] = []
            size_weight = 0.0
            total_chars = 0
            max_size = 0.0
            bold_chars = 0
            for sp in spans:
                t = str(sp.get("text", ""))
                if not t:
                    continue
                pieces.append(t)
                stripped_len = len(t.strip())
                sz = float(sp.get("size", 10.0) or 10.0)
                if stripped_len > 0:
                    size_weight += sz * stripped_len
                    total_chars += stripped_len
                    if sz > max_size:
                        max_size = sz
                    sp_flags = int(sp.get("flags", 0) or 0)
                    font_name = str(sp.get("font", "") or "").lower()
                    if (sp_flags & 16) or "bold" in font_name or "black" in font_name:
                        bold_chars += stripped_len
            joined = " ".join("".join(pieces).split()).strip()
            if not joined or total_chars == 0:
                continue
            lb = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
            bbox: BBox = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))
            lines.append(
                TextLine(
                    bbox=bbox,
                    text=joined,
                    weighted_size=size_weight / total_chars,
                    max_size=max_size,
                    is_bold=(bold_chars / total_chars) >= 0.7,
                    char_count=total_chars,
                )
            )
    return lines


def _estimate_body_font_size(all_page_lines: list[list[TextLine]]) -> float:
    """Char-weighted mode of font sizes (rounded to 0.5pt) across the document."""
    buckets: Counter[float] = Counter()
    for lines in all_page_lines:
        for ln in lines:
            rounded = round(ln.weighted_size * 2.0) / 2.0
            buckets[rounded] += ln.char_count
    if not buckets:
        return 10.0
    return float(buckets.most_common(1)[0][0])


def _detect_running_headers(
    all_page_lines: list[list[TextLine]],
    page_heights: list[float],
    options: PdfParsingConfig,
) -> set[tuple[str, str]]:
    """Identify normalized lines that repeat in top/bottom margins across pages."""
    total_pages = len(all_page_lines)
    if not options.remove_running_headers or total_pages < 3:
        return set()

    margin = options.running_header_margin_ratio
    min_pages = max(2, math.ceil(total_pages * options.running_header_min_page_ratio))
    page_hits: Counter[tuple[str, str]] = Counter()

    for lines, height in zip(all_page_lines, page_heights, strict=False):
        if height <= 0:
            continue
        seen_on_page: set[tuple[str, str]] = set()
        top_cut = height * margin
        bot_cut = height * (1.0 - margin)
        for ln in lines:
            band: str | None = None
            if ln.bbox[1] <= top_cut:
                band = "top"
            elif ln.bbox[3] >= bot_cut:
                band = "bottom"
            if band is None:
                continue
            norm = _normalize_running_line(ln.text)
            if norm and len(norm) <= 140:
                seen_on_page.add((band, norm))
        for key in seen_on_page:
            page_hits[key] += 1

    return {key for key, count in page_hits.items() if count >= min_pages}


def _strip_running_lines(
    lines: list[TextLine],
    page_height: float,
    running_keys: set[tuple[str, str]],
    options: PdfParsingConfig,
) -> tuple[list[TextLine], int]:
    if not options.remove_running_headers or page_height <= 0:
        return lines, 0

    margin = options.running_header_margin_ratio
    top_cut = page_height * margin
    bot_cut = page_height * (1.0 - margin)
    kept: list[TextLine] = []
    removed = 0
    for ln in lines:
        band: str | None = None
        if ln.bbox[1] <= top_cut:
            band = "top"
        elif ln.bbox[3] >= bot_cut:
            band = "bottom"
        if band is not None:
            norm = _normalize_running_line(ln.text)
            if (band, norm) in running_keys or _is_page_number_line(ln.text):
                removed += 1
                continue
        kept.append(ln)
    return kept, removed


# ---------------------------------------------------------------------------
# Table extraction, validation & cross-page continuation
# ---------------------------------------------------------------------------


def _clean_table_rows(raw_rows: list[list[Any]]) -> list[list[str]]:
    cleaned: list[list[str]] = []
    for row in raw_rows:
        cells = [" ".join(str(c or "").split()).strip() for c in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return []
    col_count = max(len(r) for r in cleaned)
    normalized = [r + [""] * (col_count - len(r)) for r in cleaned]
    # Drop completely empty columns
    keep_cols = [c for c in range(col_count) if any(r[c] for r in normalized)]
    if not keep_cols:
        return []
    return [[r[c] for c in keep_cols] for r in normalized]


def _rows_similar(a: list[str], b: list[str]) -> bool:
    if len(a) != len(b):
        return False
    na = [" ".join(c.lower().split()) for c in a]
    nb = [" ".join(c.lower().split()) for c in b]
    matches = sum(1 for x, y in zip(na, nb, strict=False) if x == y)
    return matches >= max(1, math.ceil(len(a) * 0.7))


def _validate_table(rows: list[list[str]], strategy: str) -> bool:
    """Filter out false-positive tables (boxed prose, aligned text columns, etc.)."""
    if len(rows) < 2:
        return False
    col_count = len(rows[0])
    if col_count < 2:
        return False

    total_cells = len(rows) * col_count
    non_empty = [c for r in rows for c in r if c]
    if not non_empty:
        return False
    fill_ratio = len(non_empty) / total_cells
    avg_len = sum(len(c) for c in non_empty) / len(non_empty)

    if strategy == "text":
        # Strict validation for borderless tables to avoid eating multi-column prose.
        if fill_ratio < 0.50:
            return False
        if avg_len > 40.0:
            return False
        data_cells = [c for r in rows[1:] for c in r if c] or non_empty
        numeric_cells = sum(1 for c in data_cells if _NUMERIC_CELL_RE.search(c))
        return (numeric_cells / len(data_cells)) >= 0.30

    # Ruled tables ("lines") have explicit borders, so allow text-heavy tables (e.g. specs),
    # while still rejecting decorative single-column/huge-prose callout boxes.
    if fill_ratio < 0.30:
        return False
    return avg_len <= 180.0


def _convert_pymupdf_table(tab: Any, strategy: str) -> ExtractedTable | None:
    try:
        raw_rows = tab.extract() or []
    except Exception:
        return None
    if not raw_rows:
        return None

    bbox_raw = getattr(tab, "bbox", None)
    if not bbox_raw or len(bbox_raw) != 4:
        return None
    bbox: BBox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))

    # Handle header located outside the top border of the table box.
    header = getattr(tab, "header", None)
    if header is not None and getattr(header, "external", False):
        names = getattr(header, "names", None) or []
        ext_row = [" ".join(str(n or "").split()).strip() for n in names]
        if any(ext_row):
            cleaned_existing = _clean_table_rows(raw_rows)
            if not cleaned_existing or not _rows_similar(ext_row, cleaned_existing[0]):
                raw_rows = [ext_row, *raw_rows]
            h_bbox = getattr(header, "bbox", None)
            if h_bbox and len(h_bbox) == 4:
                bbox = (
                    min(bbox[0], float(h_bbox[0])),
                    min(bbox[1], float(h_bbox[1])),
                    max(bbox[2], float(h_bbox[2])),
                    max(bbox[3], float(h_bbox[3])),
                )

    rows = _clean_table_rows(raw_rows)
    if not _validate_table(rows, strategy):
        return None

    return ExtractedTable(
        bbox=bbox,
        rows=rows,
        col_count=len(rows[0]),
        strategy=strategy,
    )


def _has_borderless_table_candidates(
    lines: list[TextLine], accepted_tables: list[ExtractedTable]
) -> bool:
    """Fast O(L) pre-screen before running ``find_tables(strategy='text')``.

    A valid borderless table (per ``_validate_table``) must have >=2 rows, >=2 columns,
    and >=30% numeric cells. Pure prose pages fail this check in <0.1ms.
    """
    remaining = [
        ln
        for ln in lines
        if not any(
            _point_in_bbox(
                (ln.bbox[0] + ln.bbox[2]) / 2.0,
                (ln.bbox[1] + ln.bbox[3]) / 2.0,
                t.bbox,
            )
            for t in accepted_tables
        )
    ]
    if len(remaining) < 2:
        return False

    # Group lines into ~6pt horizontal bands (same visual row).
    bands: dict[int, list[TextLine]] = {}
    for ln in remaining:
        band_id = round(((ln.bbox[1] + ln.bbox[3]) / 2.0) / 6.0)
        bands.setdefault(band_id, []).append(ln)

    tabular_rows = 0
    for band_lines in bands.values():
        has_num = any(_NUMERIC_CELL_RE.search(ln.text) for ln in band_lines)
        if not has_num:
            continue
        if len(band_lines) >= 2:
            tabular_rows += 1
        else:
            # Single-line spaced/tabbed numeric row (e.g. "Revenue   $100   $120")
            num_tokens = sum(
                1 for tok in band_lines[0].text.split() if _NUMERIC_CELL_RE.search(tok)
            )
            if num_tokens >= 2 and len(band_lines[0].text) <= 140:
                tabular_rows += 1
        if tabular_rows >= 2:
            return True
    return False


def _extract_page_tables(
    page: Any,
    options: PdfParsingConfig,
    lines: list[TextLine] | None = None,
    drawings: list[dict[str, Any]] | None = None,
) -> list[ExtractedTable]:
    strategy = options.table_strategy
    if strategy == "none":
        return []

    accepted: list[ExtractedTable] = []

    def run_strategy(strat: str) -> None:
        try:
            kwargs: dict[str, Any] = {
                "vertical_strategy": strat,
                "horizontal_strategy": strat,
                "use_layout": False,
            }
            if drawings is not None:
                kwargs["paths"] = drawings
            finder = page.find_tables(**kwargs)
            candidates = list(getattr(finder, "tables", None) or [])
        except Exception as exc:
            logger.debug("find_tables(%s) failed: %s", strat, exc)
            return
        for tab in candidates:
            converted = _convert_pymupdf_table(tab, strat)
            if converted is None:
                continue
            cand_area = _bbox_area(converted.bbox)
            if cand_area <= 0:
                continue
            # Avoid duplicating an already-accepted table region.
            overlaps = any(
                _bbox_intersection_area(converted.bbox, prev.bbox) / cand_area >= 0.30
                for prev in accepted
            )
            if not overlaps:
                accepted.append(converted)

    has_enough_lines = drawings is None or sum(len(d.get("items", ())) for d in drawings) >= 4
    if strategy == "lines":
        if has_enough_lines:
            run_strategy("lines")
    elif strategy == "text":
        run_strategy("text")
    else:  # "auto": ruled tables first, then strictly validated borderless tables
        if has_enough_lines:
            run_strategy("lines")
        if lines is None or _has_borderless_table_candidates(lines, accepted):
            run_strategy("text")

    return accepted


# ---------------------------------------------------------------------------
# Multi-column XY-cut reading order & paragraph/heading assembly
# ---------------------------------------------------------------------------


def _find_vertical_gutter(elements: list[LayoutElement]) -> float | None:
    """Find a vertical gutter splitting ``elements`` into left/right columns, or ``None``.

    Elements whose bbox crosses the gutter act as horizontal band dividers (full-width
    headings, centered titles, wide tables), so we allow crossing elements as long as the
    remaining non-crossing elements clearly form 2+ vertically overlapping columns.
    """
    if len(elements) < 4:
        return None

    min_x = min(e.bbox[0] for e in elements)
    max_x = max(e.bbox[2] for e in elements)
    span_w = max_x - min_x
    if span_w <= 60.0:
        return None

    # Candidate x-coordinates in the middle band [22%, 78%] of content width.
    lo_x = min_x + 0.22 * span_w
    hi_x = min_x + 0.78 * span_w
    min_gutter_w = max(8.0, 0.015 * span_w)

    # Filter out wide elements (>58% of content width) when searching for a column gutter.
    narrow = [e for e in elements if (e.bbox[2] - e.bbox[0]) <= 0.58 * span_w]
    if len(narrow) < 4:
        return None

    # Project narrow element x-intervals and find empty gaps inside [lo_x, hi_x].
    intervals = sorted((e.bbox[0], e.bbox[2]) for e in narrow)
    merged: list[tuple[float, float]] = [intervals[0]]
    for x0, x1 in intervals[1:]:
        if x0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], x1))
        else:
            merged.append((x0, x1))

    best_gx: float | None = None
    best_score = -1.0
    for i in range(len(merged) - 1):
        gap_l, gap_r = merged[i][1], merged[i + 1][0]
        gap_w = gap_r - gap_l
        if gap_w < min_gutter_w:
            continue
        gx = (gap_l + gap_r) / 2.0
        if not (lo_x <= gx <= hi_x):
            continue

        left = [e for e in narrow if e.bbox[2] <= gx + 1.0]
        right = [e for e in narrow if e.bbox[0] >= gx - 1.0]
        if len(left) < 2 or len(right) < 2:
            continue

        # Require real vertical overlap between left and right sides so staggered single-column
        # blocks are not falsely treated as two columns.
        l_y0, l_y1 = min(e.bbox[1] for e in left), max(e.bbox[3] for e in left)
        r_y0, r_y1 = min(e.bbox[1] for e in right), max(e.bbox[3] for e in right)
        overlap_y = min(l_y1, r_y1) - max(l_y0, r_y0)
        union_y = max(l_y1, r_y1) - min(l_y0, r_y0)
        if union_y <= 0 or overlap_y <= 0:
            continue
        if (overlap_y / union_y) < 0.25:
            continue

        # Score favors balanced columns and clean wide gutters.
        score = min(len(left), len(right)) * (1.0 + min(gap_w / span_w, 0.2))
        if score > best_score:
            best_score = score
            best_gx = gx

    return best_gx


def _order_elements(
    elements: list[LayoutElement], multi_column: bool, _depth: int = 0
) -> list[LayoutElement]:
    """Order page elements in natural reading order (XY-cut for multi-column pages)."""
    if len(elements) <= 1:
        return list(elements)
    if not multi_column or _depth >= 4:
        return sorted(elements, key=lambda e: (round(e.bbox[1], 1), round(e.bbox[0], 1)))

    gx = _find_vertical_gutter(elements)
    if gx is None:
        return sorted(elements, key=lambda e: (round(e.bbox[1], 1), round(e.bbox[0], 1)))

    # Elements crossing the gutter act as horizontal band dividers.
    dividers = sorted(
        [e for e in elements if e.bbox[0] < gx - 1.0 and e.bbox[2] > gx + 1.0],
        key=lambda e: (e.bbox[1], e.bbox[0]),
    )
    non_dividers = [e for e in elements if not (e.bbox[0] < gx - 1.0 and e.bbox[2] > gx + 1.0)]

    def order_band(band: list[LayoutElement]) -> list[LayoutElement]:
        if not band:
            return []
        left = [e for e in band if ((e.bbox[0] + e.bbox[2]) / 2.0) < gx]
        right = [e for e in band if ((e.bbox[0] + e.bbox[2]) / 2.0) >= gx]
        return _order_elements(left, multi_column=True, _depth=_depth + 1) + _order_elements(
            right, multi_column=True, _depth=_depth + 1
        )

    if not dividers:
        return order_band(non_dividers)

    # Partition non_dividers into vertical bands relative to the dividers.
    ordered: list[LayoutElement] = []
    remaining = list(non_dividers)
    for div in dividers:
        div_mid_y = (div.bbox[1] + div.bbox[3]) / 2.0
        above = [e for e in remaining if ((e.bbox[1] + e.bbox[3]) / 2.0) < div_mid_y]
        remaining = [e for e in remaining if ((e.bbox[1] + e.bbox[3]) / 2.0) >= div_mid_y]
        ordered.extend(order_band(above))
        ordered.append(div)
    ordered.extend(order_band(remaining))
    return ordered


def _is_heading_line(
    line: TextLine,
    body_font_size: float,
    options: PdfParsingConfig,
    prev_line: TextLine | None,
    next_line: TextLine | None,
) -> bool:
    if not options.detect_headings:
        return False
    text = line.text.strip()
    if len(text) < 2 or len(text) > 120:
        return False
    if not any(ch.isalnum() for ch in text):
        return False
    # Reject lines that look like normal full sentences ending in punctuation.
    if text.endswith((".", ",", ";", "。", "，", "；")) and len(text) > 50:
        return False

    # Clear font-size jump over body text.
    if line.weighted_size >= body_font_size * options.heading_size_ratio:
        return True

    # Standalone short bold line separated vertically from neighbors.
    if line.is_bold and len(text) <= 80 and not text.endswith((".", "。", ",", ";")):
        line_h = max(4.0, line.bbox[3] - line.bbox[1])
        gap_before = (line.bbox[1] - prev_line.bbox[3]) if prev_line is not None else line_h * 2
        gap_after = (next_line.bbox[1] - line.bbox[3]) if next_line is not None else line_h * 2
        if gap_before >= line_h * 0.45 or gap_after >= line_h * 0.45:
            return True
    return False


def _join_line_texts(prev_text: str, next_text: str, dehyphenate: bool) -> str:
    if (
        dehyphenate
        and prev_text.endswith("-")
        and len(prev_text) >= 2
        and prev_text[-2].isalpha()
        and next_text
        and next_text[0].islower()
    ):
        return prev_text[:-1] + next_text
    if prev_text and next_text and _CJK_RE.search(prev_text[-1]) and _CJK_RE.search(next_text[0]):
        return prev_text + next_text
    return f"{prev_text} {next_text}"


def _flush_text_buf(
    buf: list[TextLine], blocks: list[str], dehyphenate: bool, prefix: str = ""
) -> None:
    if not buf:
        return
    combined = buf[0].text
    for nxt in buf[1:]:
        combined = _join_line_texts(combined, nxt.text, dehyphenate)
    blocks.append(f"{prefix}{combined}")
    buf.clear()


def _render_ordered_elements(
    ordered: list[LayoutElement],
    page_num: int,
    body_font_size: float,
    options: PdfParsingConfig,
    rows_to_markdown_table_fn: Any,
) -> tuple[list[str], int]:
    """Turn ordered page elements into Markdown blocks (headings, paragraphs, tables, images)."""
    blocks: list[str] = []
    table_idx = 0

    i = 0
    n = len(ordered)
    while i < n:
        el = ordered[i]
        if el.kind == "table" and el.table is not None:
            table_idx += 1
            md_tbl = rows_to_markdown_table_fn(el.table.rows)
            if md_tbl:
                suffix = (
                    f" (continued from page {el.table.continued_from_page})"
                    if el.table.continued_from_page is not None
                    else ""
                )
                blocks.append(f"### Extracted Table {page_num}.{table_idx}{suffix}\n{md_tbl}")
            i += 1
            continue

        if el.kind == "image":
            if el.image_ref:
                blocks.append(el.image_ref)
            i += 1
            continue

        # Contiguous run of TextLine elements -> headings + paragraphs.
        run: list[TextLine] = []
        while i < n and ordered[i].kind == "line" and ordered[i].line is not None:
            line_obj = ordered[i].line
            if line_obj is not None:
                run.append(line_obj)
            i += 1

        para_buf: list[TextLine] = []
        heading_buf: list[TextLine] = []

        for idx, ln in enumerate(run):
            prev_ln = run[idx - 1] if idx > 0 else None
            next_ln = run[idx + 1] if idx + 1 < len(run) else None
            if _is_heading_line(ln, body_font_size, options, prev_ln, next_ln):
                _flush_text_buf(para_buf, blocks, options.dehyphenate)
                if heading_buf:
                    prev_h = heading_buf[-1]
                    same_style = abs(ln.weighted_size - prev_h.weighted_size) <= 1.0
                    h_size = max(4.0, prev_h.bbox[3] - prev_h.bbox[1])
                    close_y = -2.0 <= (ln.bbox[1] - prev_h.bbox[3]) <= h_size * 0.9
                    if not (same_style and close_y):
                        _flush_text_buf(heading_buf, blocks, options.dehyphenate, prefix="### ")
                heading_buf.append(ln)
            else:
                _flush_text_buf(heading_buf, blocks, options.dehyphenate, prefix="### ")
                if para_buf:
                    prev_p = para_buf[-1]
                    line_h = max(
                        4.0,
                        prev_p.bbox[3] - prev_p.bbox[1],
                        ln.bbox[3] - ln.bbox[1],
                    )
                    gap_y = ln.bbox[1] - prev_p.bbox[3]
                    # Break paragraph on large vertical gap or column jump (next line is above prev).
                    if gap_y > line_h * 0.75 or gap_y < -line_h * 1.5:
                        _flush_text_buf(para_buf, blocks, options.dehyphenate)
                para_buf.append(ln)
        _flush_text_buf(heading_buf, blocks, options.dehyphenate, prefix="### ")
        _flush_text_buf(para_buf, blocks, options.dehyphenate)

    return blocks, table_idx


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def extract_pdf_layout(
    path: Path,
    doc_id: str,
    images_root: Path,
    options: PdfParsingConfig,
    rows_to_markdown_table_fn: Any,
    min_image_width: int = 120,
    min_image_height: int = 80,
    max_images_per_doc: int = 12,
) -> PdfLayoutResult:
    """Parse any PDF using PyMuPDF's single coordinate space with layout-aware reconstruction."""
    doc_images_dir = images_root / doc_id
    images: list[ImageAsset] = []
    seen_img_hashes: set[str] = set()
    page_blocks: list[str] = []
    page_kinds: dict[str, int] = {"digital": 0, "scanned": 0, "hybrid": 0}
    total_tables = 0
    total_running_removed = 0
    fallback_pages: list[int] = []
    vector_pages_rendered = 0
    has_tables = False

    pdf = pymupdf.open(str(path))
    try:
        if pdf.needs_pass and not pdf.authenticate(""):
            raise ValueError(f"PDF '{path.name}' is encrypted and requires a password to read.")

        total_pages = len(pdf)
        pdf_title = (pdf.metadata or {}).get("title") or path.stem.replace("_", " ").title()

        # Pass 1: collect text lines & page dimensions across the whole document for
        # body font estimation and cross-page running header/footer detection.
        all_lines: list[list[TextLine]] = []
        page_heights: list[float] = []
        for idx in range(total_pages):
            pg = pdf[idx]
            page_heights.append(float(pg.rect.height))
            try:
                all_lines.append(_extract_page_lines(pg, dehyphenate=options.dehyphenate))
            except Exception as exc:
                logger.debug("Pre-pass line extract failed p.%d of %s: %s", idx + 1, path.name, exc)
                all_lines.append([])

        body_font_size = _estimate_body_font_size(all_lines)
        running_keys = _detect_running_headers(all_lines, page_heights, options)

        # Cross-page table continuation state: (page_num, header_row, col_count)
        prev_page_trailing_table: tuple[int, list[str], int] | None = None

        for page_index in range(total_pages):
            page_num = page_index + 1
            page = pdf[page_index]
            try:
                page_rect: BBox = (
                    float(page.rect.x0),
                    float(page.rect.y0),
                    float(page.rect.x1),
                    float(page.rect.y1),
                )
                page_area = max(1.0, _bbox_area(page_rect))

                # 1. Strip running headers/footers & page numbers
                lines, removed_cnt = _strip_running_lines(
                    all_lines[page_index], page_heights[page_index], running_keys, options
                )
                total_running_removed += removed_cnt

                # 2. Assess text quality FIRST (scanned or broken font encoding?)
                # Running this before embedded image extraction prevents saving a duplicate
                # orphaned `page_N` image alongside `scanned_page_N` on image-only scanned PDFs.
                alnum_chars, non_ws_chars, garbled_ratio = _compute_garbled_ratio(lines)
                is_garbled = non_ws_chars > 0 and garbled_ratio > options.max_garbled_ratio
                is_scanned = alnum_chars < options.min_text_chars or is_garbled

                if is_scanned:
                    page_kinds["scanned"] += 1
                    prev_page_trailing_table = None
                    parts = [f"## Page {page_num}"]
                    if len(images) < max_images_per_doc:
                        pix = page.get_pixmap(dpi=options.raster_dpi)
                        asset = save_image_asset(
                            data=pix.tobytes("png"),
                            out_dir=doc_images_dir,
                            parent_doc_id=doc_id,
                            source_location=f"scanned_page_{page_num}",
                            index=len(images),
                            min_width=min_image_width,
                            min_height=min_image_height,
                        )
                        if asset and asset.sha256 not in seen_img_hashes:
                            seen_img_hashes.add(asset.sha256)
                            images.append(asset)
                            parts.append(f"[IMAGE_REF:{asset.image_id}]")
                        elif asset:
                            Path(asset.image_path).unlink(missing_ok=True)
                    page_blocks.append("\n\n".join(parts))
                    continue

                # 3. Extract embedded raster images + their page positions
                img_elements: list[LayoutElement] = []
                img_bboxes: list[BBox] = []
                seen_xrefs_on_page: set[int] = set()
                try:
                    img_infos = page.get_image_info(xrefs=True) or []
                except Exception:
                    img_infos = []

                for info in img_infos:
                    ib = info.get("bbox")
                    if ib and len(ib) == 4:
                        img_bbox: BBox = (
                            float(ib[0]),
                            float(ib[1]),
                            float(ib[2]),
                            float(ib[3]),
                        )
                        img_bboxes.append(img_bbox)
                    else:
                        img_bbox = page_rect

                    xref = int(info.get("xref", 0) or 0)
                    if xref <= 0 or xref in seen_xrefs_on_page or len(images) >= max_images_per_doc:
                        continue
                    seen_xrefs_on_page.add(xref)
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
                            index=len(images),
                            min_width=min_image_width,
                            min_height=min_image_height,
                        )
                        if asset and asset.sha256 not in seen_img_hashes:
                            seen_img_hashes.add(asset.sha256)
                            images.append(asset)
                            img_elements.append(
                                LayoutElement(
                                    kind="image",
                                    bbox=img_bbox,
                                    image_ref=f"[IMAGE_REF:{asset.image_id}]",
                                )
                            )
                        elif asset:
                            Path(asset.image_path).unlink(missing_ok=True)
                    except Exception:
                        continue

                # 4. Fetch vector drawings once per page, then detect & validate tables
                try:
                    drawings: list[dict[str, Any]] = list(page.get_drawings() or [])
                except Exception:
                    drawings = []
                tables = _extract_page_tables(page, options, lines=lines, drawings=drawings)
                if tables:
                    has_tables = True
                    total_tables += len(tables)

                # 5. Deduplicate text lines that sit inside accepted table boxes
                prose_lines: list[TextLine] = []
                for ln in lines:
                    cx = (ln.bbox[0] + ln.bbox[2]) / 2.0
                    cy = (ln.bbox[1] + ln.bbox[3]) / 2.0
                    if any(_point_in_bbox(cx, cy, t.bbox) for t in tables):
                        continue
                    prose_lines.append(ln)

                # 6. Check hybrid criteria (dominant raster images or dense vector charts)
                img_coverage = _union_area(img_bboxes, page_rect) / page_area
                non_table_drawings = 0
                for drawing in drawings:
                    dr = drawing.get("rect")
                    if dr is not None:
                        dcx = (float(dr.x0) + float(dr.x1)) / 2.0
                        dcy = (float(dr.y0) + float(dr.y1)) / 2.0
                        if any(_point_in_bbox(dcx, dcy, t.bbox, tol=4.0) for t in tables):
                            continue
                    non_table_drawings += 1

                is_image_hybrid = img_coverage >= options.image_coverage_raster_ratio
                is_vector_chart = (
                    options.render_vector_chart_pages
                    and vector_pages_rendered < options.max_vector_pages_per_doc
                    and non_table_drawings >= options.vector_chart_min_drawings
                )
                is_hybrid = is_image_hybrid or is_vector_chart
                page_kinds["hybrid" if is_hybrid else "digital"] += 1

                # 7. Order lines, tables, and embedded images via XY-cut
                elements: list[LayoutElement] = [
                    *(LayoutElement(kind="line", bbox=ln.bbox, line=ln) for ln in prose_lines),
                    *(LayoutElement(kind="table", bbox=t.bbox, table=t) for t in tables),
                    *img_elements,
                ]
                ordered = _order_elements(elements, multi_column=options.multi_column)

                # 8. Cross-page table continuation: carry header onto continued table
                if options.merge_cross_page_tables and prev_page_trailing_table is not None:
                    prev_pg, prev_hdr, prev_cols = prev_page_trailing_table
                    first_content = next((e for e in ordered if e.kind != "image"), None)
                    if (
                        first_content is not None
                        and first_content.kind == "table"
                        and first_content.table is not None
                        and first_content.table.col_count == prev_cols
                        and not _rows_similar(first_content.table.rows[0], prev_hdr)
                    ):
                        first_content.table.rows = [list(prev_hdr), *first_content.table.rows]
                        first_content.table.continued_from_page = prev_pg

                # Update trailing table state for next page
                last_content = next((e for e in reversed(ordered) if e.kind != "image"), None)
                if (
                    last_content is not None
                    and last_content.kind == "table"
                    and last_content.table is not None
                ):
                    prev_page_trailing_table = (
                        page_num,
                        list(last_content.table.rows[0]),
                        last_content.table.col_count,
                    )
                else:
                    prev_page_trailing_table = None

                # 9. Render Markdown blocks in reading order
                rendered, _ = _render_ordered_elements(
                    ordered=ordered,
                    page_num=page_num,
                    body_font_size=body_font_size,
                    options=options,
                    rows_to_markdown_table_fn=rows_to_markdown_table_fn,
                )

                # Hybrid pages also get a full-page raster for Vision/OCR (charts/infographics).
                if is_hybrid and len(images) < max_images_per_doc:
                    # Vector-chart pages (central-bank style charts) vs image-dominated pages.
                    render_tag = "page_render" if is_image_hybrid else "vector_chart_page"
                    pix = page.get_pixmap(dpi=options.raster_dpi)
                    asset = save_image_asset(
                        data=pix.tobytes("png"),
                        out_dir=doc_images_dir,
                        parent_doc_id=doc_id,
                        source_location=f"{render_tag}_{page_num}",
                        index=len(images),
                        min_width=min_image_width,
                        min_height=min_image_height,
                    )
                    if asset and asset.sha256 not in seen_img_hashes:
                        seen_img_hashes.add(asset.sha256)
                        images.append(asset)
                        rendered.append(f"[IMAGE_REF:{asset.image_id}]")
                        if not is_image_hybrid:
                            vector_pages_rendered += 1
                    elif asset:
                        Path(asset.image_path).unlink(missing_ok=True)

                page_blocks.append("\n\n".join([f"## Page {page_num}", *rendered]))
            except Exception as exc:
                logger.warning(
                    "Layout extraction failed on p.%d of %s (%s); falling back to plain text.",
                    page_num,
                    path.name,
                    exc,
                )
                fallback_pages.append(page_num)
                prev_page_trailing_table = None
                try:
                    fb_text = str(page.get_text("text", sort=True) or "").strip()
                except Exception:
                    fb_text = ""
                parts = [f"## Page {page_num}"]
                if fb_text:
                    parts.append(fb_text)
                page_blocks.append("\n\n".join(parts))
    finally:
        pdf.close()

    return PdfLayoutResult(
        page_blocks=page_blocks,
        images=images,
        total_pages=total_pages,
        pdf_title=pdf_title.strip() or path.stem,
        has_tables=has_tables,
        page_kinds=page_kinds,
        tables_detected=total_tables,
        running_lines_removed=total_running_removed,
        fallback_pages=fallback_pages,
    )
