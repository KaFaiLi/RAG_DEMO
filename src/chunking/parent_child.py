"""LangChain Parent-Child semantic chunker with token bounds, overlap & section citations.

Uses ``langchain_text_splitters.RecursiveCharacterTextSplitter`` backed by ``tiktoken``
for both Parent (~1024 tokens, max 1200) and Child (~256 tokens, 10–20% overlap) splits,
preserving Markdown heading/page/slide/sheet provenance on every chunk.
"""

from __future__ import annotations

import hashlib
import re

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.schemas import ChildChunk, DocumentMetadata, ParentChunk, RawDocument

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
]

_PAGE_RE = re.compile(r"^#{1,3}\s+Page\s+(\d+)\b", re.IGNORECASE | re.MULTILINE)
_SLIDE_RE = re.compile(r"^#{1,3}\s+Slide\s+(\d+)\b", re.IGNORECASE | re.MULTILINE)
_SHEET_RE = re.compile(r"^#{1,3}\s+Sheet:\s*([^\n(\[]+)", re.IGNORECASE | re.MULTILINE)
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)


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


def _extract_location_hints(
    text: str,
    base_meta: DocumentMetadata,
    last_section: str | None,
    last_page: int | None,
    last_slide: int | None,
    last_sheet: str | None,
) -> tuple[str | None, int | None, int | None, str | None]:
    section = last_section
    page_num = last_page
    slide_num = last_slide
    sheet_name = last_sheet

    if headings := _HEADING_RE.findall(text):
        section = headings[0].strip()[:140]
    if pages := _PAGE_RE.findall(text):
        page_num = int(pages[0])
    if slides := _SLIDE_RE.findall(text):
        slide_num = int(slides[0])
    if sheets := _SHEET_RE.findall(text):
        sheet_name = sheets[0].strip()[:120]

    # Fall back to doc-level fields
    return (
        section or base_meta.section,
        page_num if page_num is not None else base_meta.page_num,
        slide_num if slide_num is not None else base_meta.slide_num,
        sheet_name or base_meta.sheet_name,
    )


def _stable_chunk_id(prefix: str, doc_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"{doc_id}_{prefix}_{index:04d}_{digest}"


def _build_citation_header(meta: DocumentMetadata) -> str:
    """Short context prefix optionally prepended for stronger cross-document retrieval."""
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
    ) -> None:
        if not (0.0 <= child_overlap_ratio < 0.5):
            raise ValueError("child_overlap_ratio must be in [0.0, 0.5)")

        self.parent_token_size = parent_token_size
        self.parent_max_token_size = max(parent_token_size, parent_max_token_size)
        self.child_token_size = min(child_token_size, embedding_max_tokens)
        self.child_overlap_tokens = max(1, round(self.child_token_size * child_overlap_ratio))
        self.embedding_max_tokens = embedding_max_tokens
        self.separators = separators or DEFAULT_SEPARATORS
        self.token_counter = TokenCounter(tiktoken_encoding)

        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.parent_token_size,
            chunk_overlap=0,
            length_function=self.token_counter.count,
            separators=self.separators,
            keep_separator=True,
            is_separator_regex=False,
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.child_token_size,
            chunk_overlap=self.child_overlap_tokens,
            length_function=self.token_counter.count,
            separators=self.separators,
            keep_separator=True,
            is_separator_regex=False,
        )

    def _split_document_sections(self, text: str) -> list[str]:
        """Pre-split at top-level Markdown headings while keeping tables intact inside parents."""
        pieces = self._parent_splitter.split_text(text)
        # Hard-cap any runaway parent exceeding parent_max_token_size (e.g., unbroken token soup)
        bounded: list[str] = []
        for p in pieces:
            p_clean = p.strip()
            if not p_clean:
                continue
            if self.token_counter.count(p_clean) > self.parent_max_token_size:
                # Re-split oversized block cleanly at newline/sentence boundaries
                sub_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.parent_token_size,
                    chunk_overlap=0,
                    length_function=self.token_counter.count,
                    separators=["\n", "。", ". ", " ", ""],
                    keep_separator=True,
                )
                for sub in sub_splitter.split_text(p_clean):
                    sub_clean = sub.strip()
                    if sub_clean:
                        bounded.append(
                            self.token_counter.truncate(sub_clean, self.parent_max_token_size)
                        )
            else:
                bounded.append(p_clean)
        return bounded

    def _split_children_bounded(self, parent_text: str) -> list[str]:
        raw_children = self._child_splitter.split_text(parent_text)
        results: list[str] = []
        for ch in raw_children:
            text = ch.strip()
            if not text:
                continue
            tok_count = self.token_counter.count(text)
            if tok_count > self.embedding_max_tokens:
                text = self.token_counter.truncate(text, self.embedding_max_tokens)
            elif tok_count > self.child_token_size + max(16, self.child_overlap_tokens):
                # Safety guard against pathological unspaced strings
                text = self.token_counter.truncate(text, self.child_token_size)
            results.append(text)
        return results

    def chunk_document(self, doc: RawDocument) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Chunk one ``RawDocument`` into linked ``ParentChunk`` and ``ChildChunk`` objects."""
        if not doc.content.strip():
            return [], []

        parent_texts = self._split_document_sections(doc.content)
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []

        last_section: str | None = doc.metadata.section
        last_page: int | None = doc.metadata.page_num
        last_slide: int | None = doc.metadata.slide_num
        last_sheet: str | None = doc.metadata.sheet_name
        child_global_idx = 0

        for p_idx, p_text in enumerate(parent_texts):
            last_section, last_page, last_slide, last_sheet = _extract_location_hints(
                p_text, doc.metadata, last_section, last_page, last_slide, last_sheet
            )
            p_meta = doc.metadata.model_copy(
                update={
                    "section": last_section,
                    "page_num": last_page,
                    "slide_num": last_slide,
                    "sheet_name": last_sheet,
                }
            )
            parent_id = _stable_chunk_id("p", doc.doc_id, p_idx, p_text)
            p_tokens = self.token_counter.count(p_text)
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc.doc_id,
                    text=p_text,
                    token_count=p_tokens,
                    metadata=p_meta,
                )
            )

            # Contextual header boosts retrieval for multi-sheet XLSX & multi-slide PPTX tables.
            ctx_prefix = _build_citation_header(p_meta)
            child_texts = self._split_children_bounded(p_text)
            for c_text in child_texts:
                # Attach contextual prefix only when it stays well below embedding_max_tokens
                enriched_text = f"[{ctx_prefix}]\n{c_text}" if ctx_prefix else c_text
                c_tokens = self.token_counter.count(enriched_text)
                if c_tokens > self.embedding_max_tokens:
                    enriched_text = c_text
                    c_tokens = self.token_counter.count(enriched_text)

                assert c_tokens <= self.embedding_max_tokens, (
                    f"Child chunk exceeded embedding max tokens: {c_tokens} > {self.embedding_max_tokens}"
                )
                child_id = _stable_chunk_id("c", doc.doc_id, child_global_idx, enriched_text)
                child_global_idx += 1
                children.append(
                    ChildChunk(
                        child_id=child_id,
                        parent_id=parent_id,
                        doc_id=doc.doc_id,
                        text=enriched_text,
                        token_count=c_tokens,
                        metadata=p_meta.model_copy(),
                    )
                )

        return parents, children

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
