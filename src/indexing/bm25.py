"""Persisted BM25 sparse vector encoder supporting English financial tokens & CJK bigrams."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

_EN_TOKEN_RE = re.compile(r"\$?\d+(?:[.,]\d+)?%?|[a-z0-9][a-z0-9_.\-/]*")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "are",
        "was",
        "were",
        "from",
        "have",
        "has",
        "had",
        "not",
        "but",
        "its",
        "our",
        "their",
        "which",
        "will",
        "would",
        "been",
        "also",
        "into",
        "than",
        "more",
        "about",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize mixed English/financial/CJK text into lexical terms for BM25."""
    lower = text.lower()
    tokens: list[str] = []
    for m in _EN_TOKEN_RE.findall(lower):
        cleaned = m.strip("._-/")
        if len(cleaned) >= 2 and cleaned not in _STOPWORDS:
            tokens.append(cleaned)
    for seq in _CJK_SEQ_RE.findall(text):
        if len(seq) == 1:
            tokens.append(seq)
        else:
            for i in range(len(seq) - 1):
                tokens.append(seq[i : i + 2])
    return tokens


class BM25SparseEncoder:
    """Exact vocabulary-indexed BM25 encoder producing Qdrant-compatible sparse vectors.

    Persists ``vocab``, ``doc_freq``, ``num_docs``, and ``avg_doc_len`` as JSON so
    online queries compute exact IDF-weighted sparse vectors aligned with the index.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.doc_freq: dict[str, int] = {}
        self.num_docs: int = 0
        self.avg_doc_len: float = 1.0

    def fit(self, corpus_texts: list[str]) -> BM25SparseEncoder:
        self.vocab = {}
        self.doc_freq = {}
        total_len = 0
        self.num_docs = len(corpus_texts)

        for text in corpus_texts:
            tokens = tokenize_for_bm25(text)
            total_len += len(tokens)
            for term in set(tokens):
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
                if term not in self.vocab:
                    self.vocab[term] = len(self.vocab)

        self.avg_doc_len = (total_len / self.num_docs) if self.num_docs > 0 else 1.0
        return self

    def _idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def encode_document(self, text: str) -> dict[int, float]:
        """Compute BM25 document weights ``{token_id: weight}``."""
        tokens = tokenize_for_bm25(text)
        if not tokens:
            return {}
        dl = len(tokens)
        tf_counts = Counter(tokens)
        norm_denom_const = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-6, self.avg_doc_len)))
        vec: dict[int, float] = {}
        for term, tf in tf_counts.items():
            idx = self.vocab.get(term)
            if idx is None:
                continue
            weight = self._idf(term) * ((tf * (self.k1 + 1.0)) / (tf + norm_denom_const))
            if weight > 0.0:
                vec[idx] = round(weight, 5)
        return vec

    def encode_query(self, query: str) -> dict[int, float]:
        """Compute BM25 query term weights (duplicate query terms gently boosted)."""
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return {}
        tf_counts = Counter(tokens)
        vec: dict[int, float] = {}
        for term, tf in tf_counts.items():
            idx = self.vocab.get(term)
            if idx is None:
                continue
            weight = self._idf(term) * (1.0 + math.log(tf))
            if weight > 0.0:
                vec[idx] = round(weight, 5)
        return vec

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "num_docs": self.num_docs,
            "avg_doc_len": self.avg_doc_len,
            "vocab": self.vocab,
            "doc_freq": self.doc_freq,
        }
        out.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BM25SparseEncoder:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        enc = cls(k1=float(raw["k1"]), b=float(raw["b"]))
        enc.num_docs = int(raw["num_docs"])
        enc.avg_doc_len = float(raw["avg_doc_len"])
        enc.vocab = {str(k): int(v) for k, v in raw["vocab"].items()}
        enc.doc_freq = {str(k): int(v) for k, v in raw["doc_freq"].items()}
        return enc
