"""Cached multi-threaded batch embedder wrapping LangChain ``Embeddings``."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_core.embeddings import Embeddings
from tenacity import retry, stop_after_attempt, wait_exponential

from src.cache import EmbeddingCache, make_text_cache_key

logger = logging.getLogger(__name__)


class CachedBatchEmbedder:
    """Embed texts through a LangChain ``Embeddings`` object with SQLite caching.

    Workflow:
    1. Build deterministic keys ``sha256(normalized_text):model_version``.
    2. Look up all keys in ``EmbeddingCache``.
    3. Send only cache misses in batches (threaded) to ``embeddings.embed_documents``.
    4. Immediately persist newly computed vectors to cache.
    """

    def __init__(
        self,
        embeddings: Embeddings,
        cache: EmbeddingCache,
        model_version: str,
        batch_size: int = 32,
        max_concurrency: int = 4,
    ) -> None:
        self.embeddings = embeddings
        self.cache = cache
        self.model_version = model_version
        self.batch_size = max(1, batch_size)
        self.max_concurrency = max(1, max_concurrency)

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        reraise=True,
    )
    def _embed_batch_with_retry(self, texts: list[str]) -> list[list[float]]:
        return self.embeddings.embed_documents(texts)

    def embed_texts(self, texts: list[str]) -> tuple[list[list[float]], dict[str, int]]:
        """Embed a list of texts with deduplication inside the batch and persistent cache.

        Returns ``(vectors, stats)`` where ``stats`` reports hits, misses, and API calls.
        """
        if not texts:
            return [], {"total": 0, "cache_hits": 0, "cache_misses": 0, "api_batches": 0}

        keys = [make_text_cache_key(t, self.model_version) for t in texts]
        cached = self.cache.get_many(list(set(keys)))

        # Deduplicate misses within this call so identical chunks aren't embedded twice.
        miss_map: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in cached and key not in miss_map:
                miss_map[key] = text

        hit_count = sum(1 for k in keys if k in cached)
        miss_keys = list(miss_map.keys())
        miss_texts = [miss_map[k] for k in miss_keys]
        api_batches = 0

        if miss_texts:
            batches: list[tuple[list[str], list[str]]] = [
                (
                    miss_keys[i : i + self.batch_size],
                    miss_texts[i : i + self.batch_size],
                )
                for i in range(0, len(miss_texts), self.batch_size)
            ]
            api_batches = len(batches)
            logger.info(
                "Embedding cache: %d hits, %d unique misses across %d batch(es) [model=%s]",
                hit_count,
                len(miss_texts),
                api_batches,
                self.model_version,
            )

            if self.max_concurrency == 1 or len(batches) == 1:
                for b_keys, b_texts in batches:
                    vecs = self._embed_batch_with_retry(b_texts)
                    batch_dict = dict(zip(b_keys, vecs, strict=True))
                    self.cache.set_many(batch_dict, self.model_version)
                    cached.update(batch_dict)
            else:
                with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
                    future_to_keys = {
                        pool.submit(self._embed_batch_with_retry, b_texts): b_keys
                        for b_keys, b_texts in batches
                    }
                    for future in as_completed(future_to_keys):
                        b_keys = future_to_keys[future]
                        vecs = future.result()
                        batch_dict = dict(zip(b_keys, vecs, strict=True))
                        self.cache.set_many(batch_dict, self.model_version)
                        cached.update(batch_dict)
        else:
            logger.info(
                "Embedding cache: 100%% hit (%d texts) [model=%s]",
                len(texts),
                self.model_version,
            )

        ordered_vectors = [cached[k] for k in keys]
        stats = {
            "total": len(texts),
            "cache_hits": hit_count,
            "cache_misses": len(miss_texts),
            "api_batches": api_batches,
        }
        return ordered_vectors, stats

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query (cached under the same key namespace)."""
        key = make_text_cache_key(query, self.model_version)
        hit = self.cache.get_many([key])
        if key in hit:
            return hit[key]
        vec = self.embeddings.embed_query(query)
        self.cache.set_many({key: vec}, self.model_version)
        return vec
