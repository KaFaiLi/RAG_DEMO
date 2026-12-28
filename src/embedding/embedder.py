"""Cached async & sync batch embedder wrapping LangChain ``Embeddings``."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal

import openai
import tiktoken
from langchain_core.embeddings import Embeddings

from src.cache import EmbeddingCache, make_text_cache_key

logger = logging.getLogger(__name__)

TRANSIENT_EMBEDDING_ERRORS: tuple[type[BaseException], ...] = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


def get_tiktoken_encoding(encoding_name: str = "cl100k_base") -> tiktoken.Encoding:
    """Load a ``tiktoken`` encoding with safe fallback to ``cl100k_base``."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except KeyError:
        logger.warning("Unknown tiktoken encoding '%s'; falling back to cl100k_base", encoding_name)
        return tiktoken.get_encoding("cl100k_base")


def prepare_embedding_text(
    text: str,
    *,
    role: Literal["doc", "query"],
    document_instruction: str,
    query_instruction: str,
    max_tokens: int,
    encoding: tiktoken.Encoding,
) -> str:
    """Guard blank/oversized inputs and apply optional role-specific instructions."""
    cleaned = text.strip()
    if not cleaned:
        logger.warning("Blank/whitespace-only %s input passed to embedder; using '[empty]'", role)
        cleaned = "[empty]"

    instruction = query_instruction if role == "query" else document_instruction
    if instruction.strip():
        cleaned = f"{instruction.strip()}\n{cleaned}"

    tokens = encoding.encode(cleaned, disallowed_special=())
    if len(tokens) > max_tokens:
        logger.warning(
            "Truncating oversized %s input from %d tokens to max_tokens=%d",
            role,
            len(tokens),
            max_tokens,
        )
        cleaned = encoding.decode(tokens[:max_tokens])
    return cleaned


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Parse HTTP ``Retry-After`` header (numeric seconds or HTTP-date) if present."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if not raw_str:
        return None
    try:
        val = float(raw_str)
        return val if math.isfinite(val) and val >= 0.0 else None
    except ValueError:
        try:
            dt = parsedate_to_datetime(raw_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return max(0.0, (dt - datetime.now(UTC)).total_seconds())
        except Exception:
            return None


class _SyncRateLimitGate:
    """Thread-safe shared cooldown gate triggered on HTTP 429 rate-limit responses."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resume_at: float = 0.0

    def trigger(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        target = time.monotonic() + seconds
        with self._lock:
            if target > self._resume_at:
                self._resume_at = target

    def wait_if_needed(self) -> None:
        while True:
            with self._lock:
                remaining = self._resume_at - time.monotonic()
            if remaining <= 0.0:
                return
            time.sleep(remaining)


class _AsyncRateLimitGate:
    """Event-loop-agnostic shared cooldown gate for async embedding workers."""

    def __init__(self) -> None:
        self._resume_at: float = 0.0

    def trigger(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        target = time.monotonic() + seconds
        if target > self._resume_at:
            self._resume_at = target

    async def wait_if_needed(self) -> None:
        while True:
            remaining = self._resume_at - time.monotonic()
            if remaining <= 0.0:
                return
            await asyncio.sleep(remaining)


class CachedBatchEmbedder:
    """Embed documents and queries through LangChain ``Embeddings`` with SQLite v2 caching.

    Features:
    - Role-namespaced cache keys (``doc`` vs ``query``) with intra-call deduplication.
    - Native async concurrency (``asyncio.Semaphore`` + ``aembed_documents``/``aembed_query``)
      plus matching sync thread-pool execution.
    - Token-budget-aware batching enforcing both ``batch_size`` and ``max_tokens_per_batch``.
    - Single transient-only retry layer (429 / timeout / connection / 5xx) with jittered
      exponential backoff, ``Retry-After`` header support, and a shared 429 cooldown gate.
    - Fast-fail on 4xx client errors, with recursive batch bisection on ``BadRequestError``
      so valid sibling items persist to cache while isolating the offending input.
    """

    def __init__(
        self,
        embeddings: Embeddings,
        cache: EmbeddingCache,
        model_version: str,
        batch_size: int = 32,
        max_tokens_per_batch: int = 24000,
        max_concurrency: int = 4,
        max_tokens: int = 8191,
        expected_dims: int | None = None,
        max_retries: int = 4,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 30.0,
        rate_limit_cooldown_seconds: float = 2.0,
        query_instruction: str = "",
        document_instruction: str = "",
        tiktoken_encoding: str = "cl100k_base",
    ) -> None:
        self.embeddings = embeddings
        self.cache = cache
        self.model_version = model_version
        self.batch_size = max(1, batch_size)
        self.max_tokens_per_batch = max(1, max_tokens_per_batch)
        self.max_concurrency = max(1, max_concurrency)
        self.max_tokens = max(1, max_tokens)
        self.expected_dims = expected_dims
        self.max_retries = max(0, max_retries)
        self.retry_base_seconds = max(0.0, retry_base_seconds)
        self.retry_max_seconds = max(0.0, retry_max_seconds)
        self.rate_limit_cooldown_seconds = max(0.0, rate_limit_cooldown_seconds)
        self.query_instruction = query_instruction
        self.document_instruction = document_instruction
        self._encoding = get_tiktoken_encoding(tiktoken_encoding)
        self._sync_rate_limit_gate = _SyncRateLimitGate()
        self._async_rate_limit_gate = _AsyncRateLimitGate()

    def _prepare_text(self, text: str, role: Literal["doc", "query"]) -> str:
        return prepare_embedding_text(
            text,
            role=role,
            document_instruction=self.document_instruction,
            query_instruction=self.query_instruction,
            max_tokens=self.max_tokens,
            encoding=self._encoding,
        )

    def _build_batches(
        self,
        items: list[tuple[str, str]],
    ) -> list[tuple[list[str], list[str]]]:
        """Group ``(cache_key, prepared_text)`` pairs honoring item-count & token budgets."""
        batches: list[tuple[list[str], list[str]]] = []
        cur_keys: list[str] = []
        cur_texts: list[str] = []
        cur_tokens = 0

        for key, text in items:
            tok_len = len(self._encoding.encode(text, disallowed_special=()))
            if cur_keys and (
                len(cur_keys) >= self.batch_size
                or (cur_tokens + tok_len) > self.max_tokens_per_batch
            ):
                batches.append((cur_keys, cur_texts))
                cur_keys = []
                cur_texts = []
                cur_tokens = 0

            cur_keys.append(key)
            cur_texts.append(text)
            cur_tokens += tok_len

        if cur_keys:
            batches.append((cur_keys, cur_texts))
        return batches

    def _validate_vectors(
        self,
        vectors: list[list[float]],
        expected_count: int,
    ) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise ValueError(
                f"Embedding provider returned {len(vectors)} vector(s), expected {expected_count}"
            )
        validated: list[list[float]] = []
        for idx, vec in enumerate(vectors):
            validated.append(self._validate_single_vector(vec, label=f"batch[{idx}]"))
        return validated

    def _validate_single_vector(self, vec: list[float], label: str = "query") -> list[float]:
        if not vec:
            raise ValueError(f"Embedding provider returned an empty vector for {label}")
        if self.expected_dims is not None and len(vec) != self.expected_dims:
            raise ValueError(
                f"Embedding vector dim mismatch for {label}: "
                f"got {len(vec)}, expected {self.expected_dims}"
            )
        out: list[float] = []
        for v in vec:
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(
                    f"Embedding provider returned non-finite value ({v!r}) for {label}"
                )
            out.append(fv)
        return out

    def _compute_retry_delay(self, failed_attempt: int, exc: BaseException) -> float:
        exp = min(self.retry_max_seconds, self.retry_base_seconds * (2 ** (failed_attempt - 1)))
        jittered = (0.5 * exp) + random.uniform(0.0, 0.5 * exp)
        retry_after = _extract_retry_after_seconds(exc)
        if retry_after is not None:
            return max(retry_after, jittered)
        return jittered

    def _call_embed_batch_sync(self, texts: list[str]) -> list[list[float]]:
        total_attempts = self.max_retries + 1
        for attempt in range(1, total_attempts + 1):
            self._sync_rate_limit_gate.wait_if_needed()
            try:
                raw_vecs = self.embeddings.embed_documents(texts)
                return self._validate_vectors(raw_vecs, expected_count=len(texts))
            except TRANSIENT_EMBEDDING_ERRORS as exc:
                if isinstance(exc, openai.RateLimitError):
                    retry_after = _extract_retry_after_seconds(exc)
                    cooldown = max(self.rate_limit_cooldown_seconds, retry_after or 0.0)
                    self._sync_rate_limit_gate.trigger(cooldown)
                if attempt >= total_attempts:
                    raise
                delay = self._compute_retry_delay(attempt, exc)
                logger.warning(
                    "Transient embedding error (%s) on attempt %d/%d; retrying in %.2fs",
                    type(exc).__name__,
                    attempt,
                    total_attempts,
                    delay,
                )
                if delay > 0.0:
                    time.sleep(delay)
        raise RuntimeError("Unreachable embedding retry loop exit")

    async def _call_embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        total_attempts = self.max_retries + 1
        for attempt in range(1, total_attempts + 1):
            await self._async_rate_limit_gate.wait_if_needed()
            try:
                raw_vecs = await self.embeddings.aembed_documents(texts)
                return self._validate_vectors(raw_vecs, expected_count=len(texts))
            except TRANSIENT_EMBEDDING_ERRORS as exc:
                if isinstance(exc, openai.RateLimitError):
                    retry_after = _extract_retry_after_seconds(exc)
                    cooldown = max(self.rate_limit_cooldown_seconds, retry_after or 0.0)
                    self._async_rate_limit_gate.trigger(cooldown)
                if attempt >= total_attempts:
                    raise
                delay = self._compute_retry_delay(attempt, exc)
                logger.warning(
                    "Transient async embedding error (%s) on attempt %d/%d; retrying in %.2fs",
                    type(exc).__name__,
                    attempt,
                    total_attempts,
                    delay,
                )
                if delay > 0.0:
                    await asyncio.sleep(delay)
        raise RuntimeError("Unreachable async embedding retry loop exit")

    def _call_embed_query_sync(self, text: str) -> list[float]:
        total_attempts = self.max_retries + 1
        for attempt in range(1, total_attempts + 1):
            self._sync_rate_limit_gate.wait_if_needed()
            try:
                raw_vec = self.embeddings.embed_query(text)
                return self._validate_single_vector(raw_vec, label="query")
            except TRANSIENT_EMBEDDING_ERRORS as exc:
                if isinstance(exc, openai.RateLimitError):
                    retry_after = _extract_retry_after_seconds(exc)
                    cooldown = max(self.rate_limit_cooldown_seconds, retry_after or 0.0)
                    self._sync_rate_limit_gate.trigger(cooldown)
                if attempt >= total_attempts:
                    raise
                delay = self._compute_retry_delay(attempt, exc)
                logger.warning(
                    "Transient query embedding error (%s) on attempt %d/%d; retrying in %.2fs",
                    type(exc).__name__,
                    attempt,
                    total_attempts,
                    delay,
                )
                if delay > 0.0:
                    time.sleep(delay)
        raise RuntimeError("Unreachable query embedding retry loop exit")

    async def _call_embed_query_async(self, text: str) -> list[float]:
        total_attempts = self.max_retries + 1
        for attempt in range(1, total_attempts + 1):
            await self._async_rate_limit_gate.wait_if_needed()
            try:
                raw_vec = await self.embeddings.aembed_query(text)
                return self._validate_single_vector(raw_vec, label="query")
            except TRANSIENT_EMBEDDING_ERRORS as exc:
                if isinstance(exc, openai.RateLimitError):
                    retry_after = _extract_retry_after_seconds(exc)
                    cooldown = max(self.rate_limit_cooldown_seconds, retry_after or 0.0)
                    self._async_rate_limit_gate.trigger(cooldown)
                if attempt >= total_attempts:
                    raise
                delay = self._compute_retry_delay(attempt, exc)
                logger.warning(
                    "Transient async query embedding error (%s) on attempt %d/%d; "
                    "retrying in %.2fs",
                    type(exc).__name__,
                    attempt,
                    total_attempts,
                    delay,
                )
                if delay > 0.0:
                    await asyncio.sleep(delay)
        raise RuntimeError("Unreachable async query embedding retry loop exit")

    def _embed_batch_with_bisect_sync(
        self,
        b_keys: list[str],
        b_texts: list[str],
    ) -> dict[str, list[float]]:
        try:
            vecs = self._call_embed_batch_sync(b_texts)
            batch_dict = dict(zip(b_keys, vecs, strict=True))
            self.cache.set_many(batch_dict, self.model_version)
            return batch_dict
        except openai.BadRequestError as exc:
            if len(b_texts) <= 1:
                logger.error(
                    "Embedding BadRequestError isolated to single item key='%s' (preview=%r)",
                    b_keys[0],
                    b_texts[0][:120],
                )
                raise
            mid = len(b_texts) // 2
            logger.warning(
                "BadRequestError on batch of %d items; bisecting into %d + %d to isolate poison input",
                len(b_texts),
                mid,
                len(b_texts) - mid,
            )
            first_error: openai.BadRequestError | None = None
            merged: dict[str, list[float]] = {}
            for sub_keys, sub_texts in (
                (b_keys[:mid], b_texts[:mid]),
                (b_keys[mid:], b_texts[mid:]),
            ):
                try:
                    merged.update(self._embed_batch_with_bisect_sync(sub_keys, sub_texts))
                except openai.BadRequestError as sub_exc:
                    if first_error is None:
                        first_error = sub_exc
            if first_error is not None:
                raise first_error from exc
            return merged

    async def _embed_batch_with_bisect_async(
        self,
        b_keys: list[str],
        b_texts: list[str],
    ) -> dict[str, list[float]]:
        try:
            vecs = await self._call_embed_batch_async(b_texts)
            batch_dict = dict(zip(b_keys, vecs, strict=True))
            await asyncio.to_thread(self.cache.set_many, batch_dict, self.model_version)
            return batch_dict
        except openai.BadRequestError as exc:
            if len(b_texts) <= 1:
                logger.error(
                    "Async embedding BadRequestError isolated to single item key='%s' (preview=%r)",
                    b_keys[0],
                    b_texts[0][:120],
                )
                raise
            mid = len(b_texts) // 2
            logger.warning(
                "Async BadRequestError on batch of %d items; bisecting into %d + %d "
                "to isolate poison input",
                len(b_texts),
                mid,
                len(b_texts) - mid,
            )
            first_error: openai.BadRequestError | None = None
            merged: dict[str, list[float]] = {}
            for sub_keys, sub_texts in (
                (b_keys[:mid], b_texts[:mid]),
                (b_keys[mid:], b_texts[mid:]),
            ):
                try:
                    merged.update(await self._embed_batch_with_bisect_async(sub_keys, sub_texts))
                except openai.BadRequestError as sub_exc:
                    if first_error is None:
                        first_error = sub_exc
            if first_error is not None:
                raise first_error from exc
            return merged

    def embed_texts(
        self,
        texts: list[str],
        *,
        role: Literal["doc", "query"] = "doc",
    ) -> tuple[list[list[float]], dict[str, int]]:
        """Synchronously embed texts with deduplication, token-budget batching, and cache."""
        if not texts:
            return [], {"total": 0, "cache_hits": 0, "cache_misses": 0, "api_batches": 0}

        keys = [make_text_cache_key(t, self.model_version, role=role) for t in texts]
        cached = self.cache.get_many(list(dict.fromkeys(keys)), expected_dims=self.expected_dims)

        miss_items: list[tuple[str, str]] = []
        seen_misses: set[str] = set()
        for key, text in zip(keys, texts, strict=True):
            if key not in cached and key not in seen_misses:
                seen_misses.add(key)
                miss_items.append((key, self._prepare_text(text, role=role)))

        hit_count = sum(1 for k in keys if k in cached)
        api_batches = 0

        if miss_items:
            batches = self._build_batches(miss_items)
            api_batches = len(batches)
            logger.info(
                "Sync embedding cache [%s]: %d hits, %d unique misses across %d batch(es) [model=%s]",
                role,
                hit_count,
                len(miss_items),
                api_batches,
                self.model_version,
            )

            if self.max_concurrency == 1 or len(batches) == 1:
                for b_keys, b_texts in batches:
                    cached.update(self._embed_batch_with_bisect_sync(b_keys, b_texts))
            else:
                pool = ThreadPoolExecutor(max_workers=self.max_concurrency)
                failed = False
                try:
                    futures = [
                        pool.submit(self._embed_batch_with_bisect_sync, b_keys, b_texts)
                        for b_keys, b_texts in batches
                    ]
                    for future in as_completed(futures):
                        cached.update(future.result())
                except BaseException:
                    failed = True
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                finally:
                    if not failed:
                        pool.shutdown(wait=True)
        else:
            logger.info(
                "Sync embedding cache [%s]: 100%% hit (%d texts) [model=%s]",
                role,
                len(texts),
                self.model_version,
            )

        ordered_vectors = [cached[k] for k in keys]
        stats = {
            "total": len(texts),
            "cache_hits": hit_count,
            "cache_misses": len(miss_items),
            "api_batches": api_batches,
        }
        return ordered_vectors, stats

    async def aembed_texts(
        self,
        texts: list[str],
        *,
        role: Literal["doc", "query"] = "doc",
    ) -> tuple[list[list[float]], dict[str, int]]:
        """Asynchronously embed texts with bounded concurrency and non-blocking SQLite cache."""
        if not texts:
            return [], {"total": 0, "cache_hits": 0, "cache_misses": 0, "api_batches": 0}

        keys = [make_text_cache_key(t, self.model_version, role=role) for t in texts]
        cached = await asyncio.to_thread(
            self.cache.get_many,
            list(dict.fromkeys(keys)),
            self.expected_dims,
        )

        miss_items: list[tuple[str, str]] = []
        seen_misses: set[str] = set()
        for key, text in zip(keys, texts, strict=True):
            if key not in cached and key not in seen_misses:
                seen_misses.add(key)
                miss_items.append((key, self._prepare_text(text, role=role)))

        hit_count = sum(1 for k in keys if k in cached)
        api_batches = 0

        if miss_items:
            batches = self._build_batches(miss_items)
            api_batches = len(batches)
            logger.info(
                "Async embedding cache [%s]: %d hits, %d unique misses across %d batch(es) "
                "[model=%s, concurrency=%d]",
                role,
                hit_count,
                len(miss_items),
                api_batches,
                self.model_version,
                self.max_concurrency,
            )

            semaphore = asyncio.Semaphore(self.max_concurrency)

            async def _run_batch(b_keys: list[str], b_texts: list[str]) -> dict[str, list[float]]:
                async with semaphore:
                    return await self._embed_batch_with_bisect_async(b_keys, b_texts)

            tasks = [asyncio.create_task(_run_batch(bk, bt)) for bk, bt in batches]
            try:
                for completed in asyncio.as_completed(tasks):
                    batch_dict = await completed
                    cached.update(batch_dict)
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        else:
            logger.info(
                "Async embedding cache [%s]: 100%% hit (%d texts) [model=%s]",
                role,
                len(texts),
                self.model_version,
            )

        ordered_vectors = [cached[k] for k in keys]
        stats = {
            "total": len(texts),
            "cache_hits": hit_count,
            "cache_misses": len(miss_items),
            "api_batches": api_batches,
        }
        return ordered_vectors, stats

    def embed_query(self, query: str) -> list[float]:
        """Synchronously embed a single query under the ``query`` cache namespace."""
        key = make_text_cache_key(query, self.model_version, role="query")
        hit = self.cache.get_many([key], expected_dims=self.expected_dims)
        if key in hit:
            return hit[key]
        prepared = self._prepare_text(query, role="query")
        vec = self._call_embed_query_sync(prepared)
        self.cache.set_many({key: vec}, self.model_version)
        return vec

    async def aembed_query(self, query: str) -> list[float]:
        """Asynchronously embed a single query under the ``query`` cache namespace."""
        key = make_text_cache_key(query, self.model_version, role="query")
        hit = await asyncio.to_thread(self.cache.get_many, [key], self.expected_dims)
        if key in hit:
            return hit[key]
        prepared = self._prepare_text(query, role="query")
        vec = await self._call_embed_query_async(prepared)
        await asyncio.to_thread(self.cache.set_many, {key: vec}, self.model_version)
        return vec

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        """Embed multiple queries in a single deduplicated batched call."""
        if not queries:
            return []
        if len(queries) == 1:
            return [self.embed_query(queries[0])]
        vectors, _ = self.embed_texts(queries, role="query")
        return vectors

    async def aembed_queries(self, queries: list[str]) -> list[list[float]]:
        """Asynchronously embed multiple queries in a single deduplicated batched call."""
        if not queries:
            return []
        if len(queries) == 1:
            return [await self.aembed_query(queries[0])]
        vectors, _ = await self.aembed_texts(queries, role="query")
        return vectors
