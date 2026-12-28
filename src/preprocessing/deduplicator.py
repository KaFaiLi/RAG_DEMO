"""MinHash + LSH near-duplicate removal using ``datasketch``."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from datasketch import MinHash, MinHashLSH

from src.schemas import ChildChunk, DedupReport, RawDocument

logger = logging.getLogger(__name__)


def _shingle(text: str, k: int = 3) -> set[str]:
    """Build word n-gram shingles (with character fallback for CJK/short text)."""
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    if not normalized:
        return set()
    words = normalized.split(" ")
    if len(words) >= k:
        return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}
    # Fallback to character shingles for short or CJK-heavy text without spaces
    compact = normalized.replace(" ", "")
    ck = min(3, len(compact))
    if ck == 0:
        return set()
    return {compact[i : i + ck] for i in range(len(compact) - ck + 1)}


def _build_minhash(text: str, num_perm: int) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    shingles = _shingle(text)
    if not shingles:
        mh.update(b"__empty__")
        return mh
    for s in shingles:
        mh.update(s.encode("utf-8"))
    return mh


class MinHashDeduplicator:
    """Near-duplicate remover backed by MinHash + LSH (Jaccard >= threshold)."""

    def __init__(self, jaccard_threshold: float = 0.85, num_perm: int = 128) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.num_perm = num_perm

    def _deduplicate_items(self, items: Sequence[tuple[str, str]]) -> tuple[set[str], DedupReport]:
        """Accepts ``[(item_id, text), ...]`` and returns ``(kept_ids, report)``."""
        lsh = MinHashLSH(threshold=self.jaccard_threshold, num_perm=self.num_perm)
        signatures: dict[str, MinHash] = {}
        kept_ids: set[str] = set()
        dropped_ids: list[str] = []
        duplicate_pairs: list[dict[str, object]] = []

        for item_id, text in items:
            if not text.strip():
                dropped_ids.append(item_id)
                continue
            mh = _build_minhash(text, self.num_perm)
            candidates = lsh.query(mh)
            matched_id: str | None = None
            best_sim = 0.0
            for cand_id in candidates:
                sim = mh.jaccard(signatures[cand_id])
                if sim >= self.jaccard_threshold and sim > best_sim:
                    best_sim = sim
                    matched_id = cand_id

            if matched_id is not None:
                dropped_ids.append(item_id)
                duplicate_pairs.append(
                    {
                        "dropped_id": item_id,
                        "kept_id": matched_id,
                        "estimated_jaccard": round(best_sim, 4),
                    }
                )
                logger.info(
                    "Dedup dropped %s (Jaccard %.3f >= %.2f with %s)",
                    item_id,
                    best_sim,
                    self.jaccard_threshold,
                    matched_id,
                )
                continue

            lsh.insert(item_id, mh)
            signatures[item_id] = mh
            kept_ids.add(item_id)

        report = DedupReport(
            total_input=len(items),
            total_kept=len(kept_ids),
            total_dropped=len(dropped_ids),
            jaccard_threshold=self.jaccard_threshold,
            dropped_ids=dropped_ids,
            duplicate_pairs=duplicate_pairs,
        )
        return kept_ids, report

    def deduplicate_documents(
        self, docs: list[RawDocument]
    ) -> tuple[list[RawDocument], DedupReport]:
        kept_ids, report = self._deduplicate_items([(d.doc_id, d.content) for d in docs])
        kept_docs = [d for d in docs if d.doc_id in kept_ids]
        return kept_docs, report

    def deduplicate_chunks(self, chunks: list[ChildChunk]) -> tuple[list[ChildChunk], DedupReport]:
        kept_ids, report = self._deduplicate_items([(c.child_id, c.text) for c in chunks])
        kept_chunks = [c for c in chunks if c.child_id in kept_ids]
        return kept_chunks, report
