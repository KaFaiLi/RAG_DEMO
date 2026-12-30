"""Structure- and table-aware Parent-Child chunker with token bounds and exact citations.

Algorithm
---------
1. **Sections**: the document is cut at hard structural markers (``# ``/``## `` headings,
   which include ``## Page N``, ``## Slide N`` and ``## Sheet: X`` emitted by the parsers).
   Every section knows its exact page/slide/sheet/section location.
2. **Tiny-section merge**: heading-only fragments are prepended to the next section; other
   sections below ``min_chunk_tokens`` are appended to the previous one.
3. **Parents** (~``parent_token_size``, no overlap): consecutive sections are packed greedily.
   Oversized sections are split table-aware (rows only, header repeated) or by the recursive
   prose splitter. Parents may hold several small slides/pages/sheets for richer context.
4. **Children** (~``child_token_size``, prose overlap ``child_overlap_ratio``) are produced
   *per section piece*, so a child never spans two slides/pages/sheets. Each child carries
   its own location metadata and its own ``### `` sub-heading label, and is prefixed with a
   short citation header for contextual retrieval.
5. **No silent truncation**: every splitter ends with a character-level fallback, so text is
   re-split rather than cut. Truncation only remains as a logged last-resort guard for the
   embedding model's hard limit.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.chunking.table_splitter import split_structured_text
from src.preprocessing.metadata_extractor import extract_fiscal_periods, merge_fiscal_periods
from src.schemas import ChildChunk, DocumentMetadata, ParentChunk, RawDocument

logger = logging.getLogger(__name__)

DEFAULT_SEPARATORS: list[str] = [
    "\n# ",
    "\n## ",
    "\n### ",
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    " ",
    "",
]

_HARD_MARKER_RE = re.compile(r"^#{1,2}\s+\S")
_PAGE_RE = re.compile(r"^#{1,3}\s+Page\s+(\d+)\b", re.IGNORECASE)
_SLIDE_RE = re.compile(r"^#{1,3}\s+Slide\s+(\d+)\b", re.IGNORECASE)
_SHEET_RE = re.compile(r"^#{1,3}\s+Sheet:\s*([^\n(\[]+)", re.IGNORECASE)
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)
_SUBHEADING_RE = re.compile(r"^###\s+(.+)$", re.MULTILINE)
# Table captions emitted by parsers are not meaningful section labels.
_CAPTION_RE = re.compile(
    r"^(Slide\s+\d+\s+Table\s+\d+|Extracted Table\s+[\d.]+|Chart:|Embedded Chart Data|"
    r"Speaker Notes)",
    re.IGNORECASE,
)


class TokenCounter:
    """Fast ``tiktoken`` token counter matching OpenAI / Azure OpenAI tokenizers."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._enc = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._enc.encode(text, disallowed_special=()))

    def truncate(self, text: str, max_tokens: int) -> str:
        tokens = self._enc.encode(text, disallowed_special=())
        if len(tokens) <= max_tokens:
            return text
        return self._enc.decode(tokens[:max_tokens])


@dataclass
class Section:
    """A run of text between hard structural markers with its exact location."""

    text: str
    section: str | None
    page_num: int | None
    slide_num: int | None
    sheet_name: str | None
    heading_only: bool = False


def _stable_chunk_id(prefix: str, doc_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"{doc_id}_{prefix}_{index:04d}_{digest}"


def _build_citation_header(meta: DocumentMetadata) -> str:
    """Short context prefix prepended to children for stronger cross-document retrieval."""
    parts = [meta.title]
    if meta.company and meta.company.lower() not in meta.title.lower():
        parts.append(meta.company)
    if meta.fiscal_period and meta.fiscal_period.lower() not in meta.title.lower():
        parts.append(meta.fiscal_period)
    if meta.sheet_name:
        parts.append(f"Sheet: {meta.sheet_name}")
    elif meta.slide_num is not None:
        parts.append(f"Slide {meta.slide_num}")
    elif meta.page_num is not None:
        parts.append(f"Page {meta.page_num}")
    elif meta.section:
        parts.append(meta.section)
    return " | ".join(p for p in parts if p)


def _last_subheading(text: str) -> str | None:
    labels = [h.strip() for h in _SUBHEADING_RE.findall(text) if not _CAPTION_RE.match(h)]
    return labels[-1][:140] if labels else None


def _first_subheading(text: str) -> str | None:
    labels = [h.strip() for h in _SUBHEADING_RE.findall(text) if not _CAPTION_RE.match(h)]
    return labels[0][:140] if labels else None


def _chunk_fiscal_periods(
    doc_meta: DocumentMetadata,
    text: str,
    section: str | None = None,
) -> list[str]:
    """Combine document primary period with chunk-local periods (preserving caller overrides)."""
    sample = f"{section}\n{text}" if section else text
    local_periods = extract_fiscal_periods(sample, primary_period=doc_meta.fiscal_period)
    if doc_meta.fiscal_period:
        return merge_fiscal_periods([doc_meta.fiscal_period], local_periods)
    if local_periods:
        return local_periods
    return list(doc_meta.fiscal_periods)


def _parent_container_extra(
    base_extra: dict[str, object],
    pages: list[int],
    slides: list[int],
    sheets: list[str],
) -> dict[str, object]:
    """Attach multi-container span metadata only when a packed parent spans >1 container."""
    extra = {
        k: v
        for k, v in base_extra.items()
        if k not in {"pages", "page_range", "slides", "slide_range", "sheets"}
    }
    if len(pages) > 1:
        extra["pages"] = pages
        extra["page_range"] = [min(pages), max(pages)]
    if len(slides) > 1:
        extra["slides"] = slides
        extra["slide_range"] = [min(slides), max(slides)]
    if len(sheets) > 1:
        extra["sheets"] = sheets
    return extra


class ParentChildChunker:
    """Split ``RawDocument`` objects into linked ``ParentChunk`` and ``ChildChunk`` lists."""

    def __init__(
        self,
        parent_token_size: int = 1024,
        parent_max_token_size: int = 1200,
        child_token_size: int = 256,
        child_overlap_ratio: float = 0.15,
        embedding_max_tokens: int = 8191,
        tiktoken_encoding: str = "cl100k_base",
        separators: list[str] | None = None,
        min_chunk_tokens: int = 24,
        table_aware: bool = True,
        table_row_overlap: int = 0,
        preserve_table_row_groups: bool = True,
    ) -> None:
        if not (0.0 <= child_overlap_ratio < 0.5):
            raise ValueError("child_overlap_ratio must be in [0.0, 0.5)")

        self.parent_token_size = parent_token_size
        self.parent_max_token_size = max(parent_token_size, parent_max_token_size)
        self.child_token_size = min(child_token_size, embedding_max_tokens)
        self.child_overlap_tokens = max(1, round(self.child_token_size * child_overlap_ratio))
        self.embedding_max_tokens = embedding_max_tokens
        self.min_chunk_tokens = max(0, min_chunk_tokens)
        self.table_aware = table_aware
        self.table_row_overlap = max(0, table_row_overlap)
        self.preserve_table_row_groups = preserve_table_row_groups
        seps = list(separators or DEFAULT_SEPARATORS)
        if "" not in seps:
            seps.append("")  # character-level fallback => never truncate, always re-split
        self.separators = seps
        self.token_counter = TokenCounter(tiktoken_encoding)
        self._splitters: dict[tuple[int, int], RecursiveCharacterTextSplitter] = {}

    # ------------------------------------------------------------------ splitting helpers
    def _prose_splitter(self, size: int, overlap: int) -> RecursiveCharacterTextSplitter:
        key = (size, overlap)
        if key not in self._splitters:
            self._splitters[key] = RecursiveCharacterTextSplitter(
                chunk_size=size,
                chunk_overlap=min(overlap, max(0, size - 1)),
                length_function=self.token_counter.count,
                separators=self.separators,
                keep_separator=True,
                is_separator_regex=False,
            )
        return self._splitters[key]

    def _split(self, text: str, budget: int, overlap: int) -> list[str]:
        def split_prose(t: str, size: int) -> list[str]:
            return self._prose_splitter(size, overlap if size == budget else 0).split_text(t)

        return split_structured_text(
            text,
            budget=budget,
            count=self.token_counter.count,
            truncate=self.token_counter.truncate,
            split_prose=split_prose,
            table_aware=self.table_aware,
            row_overlap=self.table_row_overlap,
            preserve_row_groups=self.preserve_table_row_groups,
        )

    # ------------------------------------------------------------------ sections
    def _split_sections(self, text: str, base: DocumentMetadata) -> list[Section]:
        sections: list[Section] = []
        section, page, slide, sheet = base.section, base.page_num, base.slide_num, base.sheet_name
        current: list[str] = []
        cur_loc = (section, page, slide, sheet)
        last_sub: str | None = None

        def flush() -> None:
            body = "\n".join(current).strip()
            if body:
                non_heading = [ln for ln in body.split("\n") if ln.strip() and ln[:1] != "#"]
                sections.append(Section(body, *cur_loc, heading_only=not non_heading))

        for line in text.split("\n"):
            if _HARD_MARKER_RE.match(line):
                flush()
                current = []
                if m := _PAGE_RE.match(line):
                    page = int(m.group(1))
                    # Pages are layout units, not topics: keep the running heading label.
                    section = last_sub or section or line.lstrip("#").strip()[:140]
                else:
                    if m := _SLIDE_RE.match(line):
                        slide = int(m.group(1))
                    if m := _SHEET_RE.match(line):
                        sheet = m.group(1).strip()[:120]
                    if m := _HEADING_RE.match(line):
                        section = m.group(1).strip()[:140]
                    last_sub = None
                cur_loc = (section, page, slide, sheet)
            elif line.startswith("### ") and not _CAPTION_RE.match(line[4:].strip()):
                last_sub = line[4:].strip()[:140]
            current.append(line)
        flush()
        return self._merge_tiny_sections(sections)

    @staticmethod
    def _is_bare_location_marker(text: str) -> bool:
        """True if text is solely a bare ``## Page N`` / ``## Slide N`` / ``## Sheet:`` marker."""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) != 1:
            return False
        ln = lines[0]
        return bool(
            re.match(r"^#{1,3}\s+Page\s+\d+\s*$", ln, re.IGNORECASE)
            or re.match(r"^#{1,3}\s+Slide\s+\d+\s*$", ln, re.IGNORECASE)
        )

    @staticmethod
    def _same_container(a: Section, b: Section) -> bool:
        return (a.page_num, a.slide_num, a.sheet_name) == (
            b.page_num,
            b.slide_num,
            b.sheet_name,
        )

    def _merge_tiny_sections(self, sections: list[Section]) -> list[Section]:
        merged: list[Section] = []
        pending_prefix: list[Section] = []
        for sec in sections:
            if sec.heading_only and self._is_bare_location_marker(sec.text):
                # Empty page/slide marker with zero content — drop so it does not pollute neighbors.
                continue
            if pending_prefix:
                # Attach pending topic headings only when they belong to the same container
                # (or had no container yet, e.g. document-level `# Title` before `## Sheet:`).
                same_or_doc_level = all(
                    self._same_container(p, sec)
                    or (p.page_num is None and p.slide_num is None and p.sheet_name is None)
                    for p in pending_prefix
                )
                if same_or_doc_level:
                    sec.text = "\n\n".join([*(p.text for p in pending_prefix), sec.text])
                else:
                    merged.extend(pending_prefix)
                pending_prefix = []
            if sec.heading_only:
                # A lone heading belongs to the content that follows it (if same container).
                pending_prefix.append(sec)
                continue
            if (
                merged
                and self._same_container(merged[-1], sec)
                and self.token_counter.count(sec.text) < self.min_chunk_tokens
            ):
                merged[-1].text = f"{merged[-1].text}\n\n{sec.text}"
                continue
            merged.append(sec)
        if pending_prefix:
            for p in pending_prefix:
                if merged and self._same_container(merged[-1], p):
                    merged[-1].text = f"{merged[-1].text}\n\n{p.text}"
                else:
                    merged.append(p)
        if not merged and sections:
            last = sections[-1]
            merged.append(
                Section(last.text, last.section, last.page_num, last.slide_num, last.sheet_name)
            )
        return merged

    # ------------------------------------------------------------------ public API
    def chunk_document(self, doc: RawDocument) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Chunk one ``RawDocument`` into linked ``ParentChunk`` and ``ChildChunk`` objects."""
        if not doc.content.strip():
            return [], []

        # 1) Sections -> section pieces that each fit inside one parent.
        pieces: list[Section] = []
        for sec in self._split_sections(doc.content, doc.metadata):
            for text in self._split(sec.text, self.parent_token_size, overlap=0):
                pieces.append(
                    Section(text, sec.section, sec.page_num, sec.slide_num, sec.sheet_name)
                )

        # 2) Greedy parent packing (parents may span several small slides/pages/sheets).
        groups: list[list[Section]] = []
        group_tokens = 0
        for piece in pieces:
            tokens = self.token_counter.count(piece.text) + 2
            if groups and group_tokens + tokens <= self.parent_token_size:
                groups[-1].append(piece)
                group_tokens += tokens
            else:
                groups.append([piece])
                group_tokens = tokens

        # Absorb a tiny trailing group into the previous parent if within parent_max_token_size.
        if len(groups) >= 2:
            last_text = "\n\n".join(p.text for p in groups[-1])
            prev_text = "\n\n".join(p.text for p in groups[-2])
            if (
                self.token_counter.count(last_text) < self.min_chunk_tokens
                and self.token_counter.count(f"{prev_text}\n\n{last_text}")
                <= self.parent_max_token_size
            ):
                groups[-2].extend(groups.pop())

        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        child_idx = 0
        for p_idx, group in enumerate(groups):
            p_text = "\n\n".join(piece.text for piece in group)
            first = group[0]
            pages = list(dict.fromkeys(s.page_num for s in group if s.page_num is not None))
            slides = list(dict.fromkeys(s.slide_num for s in group if s.slide_num is not None))
            sheets = list(dict.fromkeys(s.sheet_name for s in group if s.sheet_name is not None))
            p_extra = _parent_container_extra(doc.metadata.extra, pages, slides, sheets)
            p_periods = _chunk_fiscal_periods(doc.metadata, p_text, first.section)
            p_meta = doc.metadata.model_copy(
                update={
                    "section": first.section,
                    "page_num": pages[0] if pages else first.page_num,
                    "slide_num": slides[0] if slides else first.slide_num,
                    "sheet_name": sheets[0] if sheets else first.sheet_name,
                    "fiscal_periods": p_periods,
                    "extra": p_extra,
                }
            )
            parent_id = _stable_chunk_id("p", doc.doc_id, p_idx, p_text)
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc.doc_id,
                    parent_index=p_idx,
                    text=p_text,
                    token_count=self.token_counter.count(p_text),
                    metadata=p_meta,
                )
            )

            # 3) Children per section piece => exact location metadata per child.
            for piece in group:
                running_label = piece.section
                for c_text in self._split(
                    piece.text, self.child_token_size, self.child_overlap_tokens
                ):
                    label = _first_subheading(c_text) or running_label
                    running_label = _last_subheading(c_text) or running_label
                    c_periods = _chunk_fiscal_periods(doc.metadata, c_text, label)
                    c_meta = doc.metadata.model_copy(
                        update={
                            "section": label,
                            "page_num": piece.page_num,
                            "slide_num": piece.slide_num,
                            "sheet_name": piece.sheet_name,
                            "fiscal_periods": c_periods,
                        }
                    )
                    children.append(
                        self._make_child(doc.doc_id, parent_id, child_idx, c_text, c_meta)
                    )
                    child_idx += 1

        return parents, children

    def _make_child(
        self, doc_id: str, parent_id: str, index: int, body: str, meta: DocumentMetadata
    ) -> ChildChunk:
        ctx_prefix = _build_citation_header(meta)
        text = f"[{ctx_prefix}]\n{body}" if ctx_prefix else body
        tokens = self.token_counter.count(text)
        if tokens > self.embedding_max_tokens:
            text = body
            tokens = self.token_counter.count(text)
        if tokens > self.embedding_max_tokens:  # last-resort guard; should be unreachable
            logger.warning(
                "Child %s of %s truncated from %d to %d tokens",
                index,
                doc_id,
                tokens,
                self.embedding_max_tokens,
            )
            text = self.token_counter.truncate(text, self.embedding_max_tokens)
            tokens = self.token_counter.count(text)
        return ChildChunk(
            child_id=_stable_chunk_id("c", doc_id, index, text),
            parent_id=parent_id,
            doc_id=doc_id,
            text=text,
            token_count=tokens,
            metadata=meta,
        )

    def chunk_documents(
        self, docs: list[RawDocument]
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        all_parents: list[ParentChunk] = []
        all_children: list[ChildChunk] = []
        for doc in docs:
            p, c = self.chunk_document(doc)
            all_parents.extend(p)
            all_children.extend(c)
        return all_parents, all_children

    @staticmethod
    def to_langchain_documents(chunks: list[ChildChunk]) -> list[Document]:
        """Convert ``ChildChunk`` objects to standard LangChain ``Document`` objects."""
        return [
            Document(
                page_content=ch.text,
                metadata={
                    "child_id": ch.child_id,
                    "parent_id": ch.parent_id,
                    "doc_id": ch.doc_id,
                    **ch.metadata.model_dump(mode="json"),
                },
            )
            for ch in chunks
        ]
