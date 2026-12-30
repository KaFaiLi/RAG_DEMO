"""Finance-aware MinHash + LSH near-duplicate removal using ``datasketch``."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from datasketch import MinHash, MinHashLSH

from src.numeric import extract_parsed_numbers, is_substantive_financial_number
from src.retrieval.query_analyzer import extract_distinct_fiscal_periods
from src.schemas import (
    ChildChunk,
    DedupReport,
    DocumentMetadata,
    RawDocument,
    normalize_fiscal_period_key,
)

logger = logging.getLogger(__name__)

_LATIN_WORD_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_META_FY_SUB_RE = re.compile(r"^(?:fy(\d{2}|\d{4})|(\d{4}))\s+(q[1-4]|h[12])$")
_META_FY_ONLY_RE = re.compile(r"^fy(\d{2}|\d{4})$")
_META_SPLIT_FY_RE = re.compile(r"^(?:fy\s*)?(\d{2}|\d{4})/(\d{2})$")
_SUB_PERIOD_YEAR_RE = re.compile(r"^(\d{4})-(?:Q[1-4]|H[12]|\d{2})$")
_MIN_NUMERIC_FINGERPRINTS = 5


def _shingle(text: str, k: int = 3) -> set[str]:
    """Build bilingual word + CJK character shingles so mixed EN/ZH docs fingerprint cleanly."""
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    if not normalized:
        return set()

    shingles: set[str] = set()
    latin_words = _LATIN_WORD_RE.findall(normalized)
    if len(latin_words) >= k:
        shingles.update(" ".join(latin_words[i : i + k]) for i in range(len(latin_words) - k + 1))

    for run in _CJK_RUN_RE.findall(normalized):
        if len(run) < 3:
            shingles.add(run)
        else:
            shingles.update(run[i : i + 3] for i in range(len(run) - 2))

    if shingles:
        return shingles

    # Fallback to character shingles for very short or non-Latin/non-CJK strings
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


def _expand_year(raw: str) -> str:
    if len(raw) == 4:
        return raw
    val = int(raw)
    return f"19{val:02d}" if val >= 90 else f"20{val:02d}"


def _canonicalize_metadata_period(raw: str) -> str | None:
    key = normalize_fiscal_period_key(raw)
    if key is None:
        return None
    if m := _META_FY_SUB_RE.match(key):
        yr = _expand_year(m.group(1) or m.group(2))
        return f"{yr}-{m.group(3).upper()}"
    if m := _META_FY_ONLY_RE.match(key):
        return _expand_year(m.group(1))
    if m := _META_SPLIT_FY_RE.match(key):
        return f"{_expand_year(m.group(1))}/{m.group(2)}"
    if re.fullmatch(r"q[1-4]|h[12]", key):
        return key.upper()
    return key


def _extract_period_set(text: str, metadata: DocumentMetadata | None = None) -> set[str]:
    """Extract unified canonical fiscal/temporal period keys from text and optional metadata."""
    periods: set[str] = set(extract_distinct_fiscal_periods(text))
    explicit_meta_years: set[str] = set()
    if metadata is not None:
        raw_items = (
            [metadata.fiscal_period, *metadata.fiscal_periods]
            if metadata.fiscal_period
            else list(metadata.fiscal_periods)
        )
        for item in raw_items:
            if not item:
                continue
            canon = _canonicalize_metadata_period(item)
            if canon is not None:
                periods.add(canon)
                if re.fullmatch(r"\d{4}", canon):
                    explicit_meta_years.add(canon)

    # Drop subsumed bare calendar years when a more specific sub-period of that year is present
    # (unless the metadata explicitly declares the bare full-year period).
    sub_years = {m.group(1) for tok in periods if (m := _SUB_PERIOD_YEAR_RE.match(tok)) is not None}
    for yr in sub_years:
        if yr not in explicit_meta_years:
            periods.discard(yr)
    return periods


def _extract_numeric_fingerprints(text: str) -> set[str]:
    """Extract canonical 3-sig-fig fingerprints of substantive financial figures."""
    fingerprints: set[str] = set()
    for parsed in extract_parsed_numbers(text):
        if not is_substantive_financial_number(parsed, text):
            continue
        norm_val = 0.0 if parsed.normalized_value == 0.0 else parsed.normalized_value
        fingerprints.add(f"{parsed.unit}:{norm_val:.3g}")
    return fingerprints


class MinHashDeduplicator:
    """Near-duplicate remover backed by MinHash + LSH with optional finance-safety vetoes."""

    def __init__(
        self,
        jaccard_threshold: float = 0.85,
        num_perm: int = 128,
        finance_aware: bool = True,
        numeric_min_jaccard: float = 0.50,
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.num_perm = num_perm
        self.finance_aware = finance_aware
        self.numeric_min_jaccard = numeric_min_jaccard

    def _deduplicate_items(
        self,
        items: Sequence[tuple[str, str]],
        metadata_by_id: dict[str, DocumentMetadata] | None = None,
    ) -> tuple[set[str], DedupReport]:
        """Accepts ``[(item_id, text), ...]`` and returns ``(kept_ids, report)``."""
        lsh = MinHashLSH(threshold=self.jaccard_threshold, num_perm=self.num_perm)
        signatures: dict[str, MinHash] = {}
        period_sets: dict[str, set[str]] = {}
        numeric_sets: dict[str, set[str]] = {}
        kept_ids: set[str] = set()
        dropped_ids: list[str] = []
        duplicate_pairs: list[dict[str, Any]] = []
        vetoed_pairs: list[dict[str, Any]] = []

        for item_id, text in items:
            if not text.strip():
                dropped_ids.append(item_id)
                continue
            mh = _build_minhash(text, self.num_perm)
            candidates = lsh.query(mh)

            scored_candidates: list[tuple[float, str]] = []
            for cand_id in candidates:
                sim = mh.jaccard(signatures[cand_id])
                if sim >= self.jaccard_threshold:
                    scored_candidates.append((sim, cand_id))
            scored_candidates.sort(key=lambda pair: (-pair[0], pair[1]))

            cand_periods: set[str] | None = None
            cand_nums: set[str] | None = None
            if self.finance_aware and scored_candidates:
                meta = metadata_by_id.get(item_id) if metadata_by_id else None
                cand_periods = _extract_period_set(text, meta)
                cand_nums = _extract_numeric_fingerprints(text)

            matched_id: str | None = None
            best_sim = 0.0
            for sim, cand_id in scored_candidates:
                if self.finance_aware:
                    kept_periods = period_sets[cand_id]
                    if cand_periods and kept_periods and kept_periods.isdisjoint(cand_periods):
                        vetoed_pairs.append(
                            {
                                "kept_id": cand_id,
                                "candidate_id": item_id,
                                "estimated_jaccard": round(sim, 4),
                                "reason": "distinct_fiscal_periods",
                                "kept_periods": sorted(kept_periods),
                                "candidate_periods": sorted(cand_periods),
                            }
                        )
                        logger.info(
                            "Dedup vetoed %s vs %s (Jaccard %.3f): distinct fiscal periods %s vs %s",
                            item_id,
                            cand_id,
                            sim,
                            sorted(cand_periods),
                            sorted(kept_periods),
                        )
                        continue

                    kept_nums = numeric_sets[cand_id]
                    if (
                        cand_nums is not None
                        and len(kept_nums) >= _MIN_NUMERIC_FINGERPRINTS
                        and len(cand_nums) >= _MIN_NUMERIC_FINGERPRINTS
                    ):
                        union_len = len(kept_nums | cand_nums)
                        num_jaccard = (
                            len(kept_nums & cand_nums) / union_len if union_len > 0 else 1.0
                        )
                        if num_jaccard < self.numeric_min_jaccard:
                            vetoed_pairs.append(
                                {
                                    "kept_id": cand_id,
                                    "candidate_id": item_id,
                                    "estimated_jaccard": round(sim, 4),
                                    "reason": "distinct_numeric_fingerprint",
                                    "numeric_jaccard": round(num_jaccard, 4),
                                }
                            )
                            logger.info(
                                "Dedup vetoed %s vs %s (Jaccard %.3f): numeric Jaccard %.3f < %.2f",
                                item_id,
                                cand_id,
                                sim,
                                num_jaccard,
                                self.numeric_min_jaccard,
                            )
                            continue

                matched_id = cand_id
                best_sim = sim
                break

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
            if self.finance_aware:
                meta = metadata_by_id.get(item_id) if metadata_by_id else None
                period_sets[item_id] = (
                    cand_periods if cand_periods is not None else _extract_period_set(text, meta)
                )
                numeric_sets[item_id] = (
                    cand_nums if cand_nums is not None else _extract_numeric_fingerprints(text)
                )
            kept_ids.add(item_id)

        report = DedupReport(
            total_input=len(items),
            total_kept=len(kept_ids),
            total_dropped=len(dropped_ids),
            jaccard_threshold=self.jaccard_threshold,
            dropped_ids=dropped_ids,
            duplicate_pairs=duplicate_pairs,
            vetoed_pairs=vetoed_pairs,
        )
        return kept_ids, report

    def deduplicate_documents(
        self, docs: list[RawDocument]
    ) -> tuple[list[RawDocument], DedupReport]:
        metadata_by_id = {d.doc_id: d.metadata for d in docs}
        kept_ids, report = self._deduplicate_items(
            [(d.doc_id, d.content) for d in docs],
            metadata_by_id=metadata_by_id,
        )
        kept_docs = [d for d in docs if d.doc_id in kept_ids]
        return kept_docs, report

    def deduplicate_chunks(self, chunks: list[ChildChunk]) -> tuple[list[ChildChunk], DedupReport]:
        metadata_by_id = {c.child_id: c.metadata for c in chunks}
        kept_ids, report = self._deduplicate_items(
            [(c.child_id, c.text) for c in chunks],
            metadata_by_id=metadata_by_id,
        )
        kept_chunks = [c for c in chunks if c.child_id in kept_ids]
        return kept_chunks, report
