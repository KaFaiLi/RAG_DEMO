"""Offline Azure OpenAI v1 Batch API embedder (strictly ``/v1/embeddings``, 24h SLA)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import tempfile
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from src.cache import EmbeddingCache, make_text_cache_key
from src.embedding.embedder import (
    CachedBatchEmbedder,
    get_tiktoken_encoding,
    prepare_embedding_text,
)
from src.schemas import EmbeddingBatchState

logger = logging.getLogger(__name__)

AZURE_BATCH_EMBEDDINGS_ENDPOINT: Literal["/v1/embeddings"] = "/v1/embeddings"
AZURE_BATCH_COMPLETION_WINDOW: Literal["24h"] = "24h"
_TERMINAL_FAILURE_STATUSES = {"failed", "expired", "cancelled"}


class BatchPendingError(RuntimeError):
    """Raised when an Azure OpenAI Batch API job is still running when polling times out."""

    def __init__(self, message: str, batch_ids: list[str], state_path: Path) -> None:
        super().__init__(message)
        self.batch_ids = list(batch_ids)
        self.state_path = Path(state_path)


def _read_content_sync(content_obj: Any) -> str:
    if isinstance(content_obj, str):
        return content_obj
    if isinstance(content_obj, bytes):
        return content_obj.decode("utf-8")
    text_attr = getattr(content_obj, "text", None)
    if isinstance(text_attr, str):
        return text_attr
    read_fn = getattr(content_obj, "read", None)
    if callable(read_fn):
        raw = read_fn()
        return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    return str(content_obj)


async def _read_content_async(content_obj: Any) -> str:
    if isinstance(content_obj, str):
        return content_obj
    if isinstance(content_obj, bytes):
        return content_obj.decode("utf-8")
    text_attr = getattr(content_obj, "text", None)
    if isinstance(text_attr, str):
        return text_attr
    aread_fn = getattr(content_obj, "aread", None)
    if callable(aread_fn):
        raw = await aread_fn()
        return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    read_fn = getattr(content_obj, "read", None)
    if callable(read_fn):
        raw = read_fn()
        return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    return str(content_obj)


class AzureBatchEmbedder:
    """Offline document embedder backed by Azure OpenAI v1 Batch API (``/v1/embeddings``).

    Never used for online query retrieval. Checks ``EmbeddingCache`` and deduplicates first,
    optionally falls back to ``CachedBatchEmbedder`` below ``min_misses``, persists atomic
    job state for crash/timeout recovery via ``--resume-batch``, and immediately writes all
    valid returned vectors to SQLite before surfacing any partial batch errors.
    """

    def __init__(
        self,
        *,
        sync_client: Any | None = None,
        async_client: Any | None = None,
        deployment: str,
        model_name: str,
        model_version: str,
        expected_dims: int,
        cache: EmbeddingCache,
        state_path: Path,
        fallback_embedder: CachedBatchEmbedder | None = None,
        poll_interval_seconds: float = 15.0,
        timeout_seconds: float = 3600.0,
        min_misses: int = 250,
        max_inputs_per_file: int = 50000,
        max_tokens: int = 8191,
        document_instruction: str = "",
        tiktoken_encoding: str = "cl100k_base",
        sleep_fn: Callable[[float], None] | None = None,
        async_sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._sync_client = sync_client
        self._async_client = async_client
        self.deployment = deployment
        self.model_name = model_name
        self.model_version = model_version
        self.expected_dims = expected_dims
        self.cache = cache
        self.state_path = Path(state_path)
        self.fallback_embedder = fallback_embedder
        self.poll_interval_seconds = max(0.0, poll_interval_seconds)
        self.timeout_seconds = max(0.0, timeout_seconds)
        self.min_misses = max(0, min_misses)
        self.max_inputs_per_file = max(1, max_inputs_per_file)
        self.max_tokens = max(1, max_tokens)
        self.document_instruction = document_instruction
        self._encoding = get_tiktoken_encoding(tiktoken_encoding)
        self._sleep_fn: Callable[[float], None] = sleep_fn or time.sleep
        self._async_sleep_fn: Callable[[float], Awaitable[None]] = async_sleep_fn or asyncio.sleep
        self._clock_fn: Callable[[], float] = clock_fn or time.monotonic

    def _build_jsonl_shards(
        self,
        miss_items: list[tuple[str, str]],
    ) -> tuple[list[bytes], dict[str, str]]:
        """Build UTF-8 JSONL shard payloads targeting strictly ``/v1/embeddings``."""
        include_dimensions = (
            "text-embedding-3" in self.model_name or "text-embedding-3" in self.deployment
        )
        shards: list[bytes] = []
        custom_id_to_cache_key: dict[str, str] = {}

        global_idx = 0
        for shard_start in range(0, len(miss_items), self.max_inputs_per_file):
            shard_slice = miss_items[shard_start : shard_start + self.max_inputs_per_file]
            lines: list[str] = []
            for cache_key, raw_text in shard_slice:
                prepared = prepare_embedding_text(
                    raw_text,
                    role="doc",
                    document_instruction=self.document_instruction,
                    query_instruction="",
                    max_tokens=self.max_tokens,
                    encoding=self._encoding,
                )
                custom_id = f"emb_{global_idx:06d}"
                global_idx += 1
                custom_id_to_cache_key[custom_id] = cache_key

                body: dict[str, Any] = {
                    "model": self.deployment,
                    "input": prepared,
                    "encoding_format": "float",
                }
                if include_dimensions:
                    body["dimensions"] = self.expected_dims

                record = {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": AZURE_BATCH_EMBEDDINGS_ENDPOINT,
                    "body": body,
                }
                lines.append(json.dumps(record, ensure_ascii=False))
            shards.append(("\n".join(lines) + "\n").encode("utf-8"))

        return shards, custom_id_to_cache_key

    def _save_state(self, state: EmbeddingBatchState) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        state.updated_at = datetime.now(UTC).isoformat()
        tmp_path = self.state_path.with_name(f"{self.state_path.name}.tmp")
        tmp_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(self.state_path)

    def _load_and_validate_resume_state(self, resume_batch_id: str) -> EmbeddingBatchState:
        if not self.state_path.exists():
            raise FileNotFoundError(
                f"Cannot resume batch '{resume_batch_id}': state file '{self.state_path}' not found."
            )
        state = EmbeddingBatchState.model_validate_json(self.state_path.read_text(encoding="utf-8"))
        if resume_batch_id not in state.batch_ids:
            raise ValueError(
                f"Batch ID '{resume_batch_id}' is not tracked in '{self.state_path}' "
                f"(tracked batch_ids={state.batch_ids})."
            )
        if state.endpoint != AZURE_BATCH_EMBEDDINGS_ENDPOINT:
            raise ValueError(
                f"Unsupported batch endpoint '{state.endpoint}' in '{self.state_path}'; "
                f"expected '{AZURE_BATCH_EMBEDDINGS_ENDPOINT}'."
            )
        if state.model_version != self.model_version or state.expected_dims != self.expected_dims:
            raise ValueError(
                f"Batch state mismatch: state has model_version='{state.model_version}' "
                f"(dims={state.expected_dims}), current config has "
                f"model_version='{self.model_version}' (dims={self.expected_dims})."
            )
        return state

    def _parse_output_jsonl(
        self,
        raw_jsonl: str,
        custom_id_to_cache_key: dict[str, str],
    ) -> tuple[dict[str, list[float]], list[str]]:
        valid_vectors: dict[str, list[float]] = {}
        errors: list[str] = []

        for line_no, raw_line in enumerate(raw_jsonl.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"output line {line_no}: invalid JSON ({exc})")
                continue

            custom_id = str(item.get("custom_id", f"line_{line_no}"))
            if item.get("error") is not None:
                errors.append(f"{custom_id}: {item['error']}")
                continue

            response = item.get("response") or {}
            status_code = response.get("status_code")
            if status_code != 200:
                body_err = (response.get("body") or {}).get("error")
                errors.append(f"{custom_id}: HTTP {status_code} ({body_err})")
                continue

            body = response.get("body") or {}
            data = body.get("data") or []
            if not isinstance(data, list) or not data or "embedding" not in data[0]:
                errors.append(f"{custom_id}: missing response.body.data[0].embedding")
                continue

            raw_vec = data[0]["embedding"]
            if not isinstance(raw_vec, list) or len(raw_vec) != self.expected_dims:
                got_len = len(raw_vec) if isinstance(raw_vec, list) else type(raw_vec).__name__
                errors.append(
                    f"{custom_id}: invalid embedding dim (got {got_len}, "
                    f"expected {self.expected_dims})"
                )
                continue

            floats: list[float] = []
            finite_ok = True
            for val in raw_vec:
                fv = float(val)
                if not math.isfinite(fv):
                    finite_ok = False
                    break
                floats.append(fv)
            if not finite_ok:
                errors.append(f"{custom_id}: embedding contains non-finite value (NaN/Inf)")
                continue

            cache_key = custom_id_to_cache_key.get(custom_id)
            if cache_key is None:
                logger.warning("Ignoring unknown custom_id '%s' in batch output", custom_id)
                continue
            valid_vectors[cache_key] = floats

        return valid_vectors, errors

    @staticmethod
    def _parse_error_jsonl(raw_jsonl: str) -> list[str]:
        parsed: list[str] = []
        for line_no, raw_line in enumerate(raw_jsonl.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                parsed.append(f"error line {line_no}: {line[:200]}")
                continue
            custom_id = str(item.get("custom_id", f"line_{line_no}"))
            err = item.get("error")
            if err is None:
                resp = item.get("response") or {}
                err = (resp.get("body") or {}).get("error") or f"HTTP {resp.get('status_code')}"
            parsed.append(f"{custom_id}: {err}")
        return parsed

    def _require_sync_client(self) -> Any:
        if self._sync_client is None:
            raise RuntimeError(
                "AzureBatchEmbedder has no sync_client configured for embed_texts()."
            )
        return self._sync_client

    def _submit_shards_sync(
        self,
        shards: list[bytes],
        custom_id_to_cache_key: dict[str, str],
    ) -> EmbeddingBatchState:
        client = self._require_sync_client()
        input_file_ids: list[str] = []
        batch_ids: list[str] = []

        with tempfile.TemporaryDirectory(prefix="azure_embed_batch_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx, payload in enumerate(shards):
                shard_path = tmp_root / f"embeddings_shard_{idx:03d}.jsonl"
                shard_path.write_bytes(payload)
                with shard_path.open("rb") as fh:
                    uploaded = client.files.create(file=fh, purpose="batch")
                input_file_id = str(uploaded.id)
                input_file_ids.append(input_file_id)

                batch = client.batches.create(
                    input_file_id=input_file_id,
                    endpoint=AZURE_BATCH_EMBEDDINGS_ENDPOINT,
                    completion_window=AZURE_BATCH_COMPLETION_WINDOW,
                )
                batch_ids.append(str(batch.id))

        state = EmbeddingBatchState(
            batch_ids=batch_ids,
            input_file_ids=input_file_ids,
            model_version=self.model_version,
            expected_dims=self.expected_dims,
            endpoint=AZURE_BATCH_EMBEDDINGS_ENDPOINT,
            deployment=self.deployment,
            custom_id_to_cache_key=custom_id_to_cache_key,
            status="submitted",
        )
        self._save_state(state)
        logger.info(
            "Submitted %d Azure OpenAI v1 Batch job(s) (%d unique inputs): %s",
            len(batch_ids),
            len(custom_id_to_cache_key),
            batch_ids,
        )
        return state

    async def _submit_shards_async(
        self,
        shards: list[bytes],
        custom_id_to_cache_key: dict[str, str],
    ) -> EmbeddingBatchState:
        if self._async_client is None:
            return await asyncio.to_thread(self._submit_shards_sync, shards, custom_id_to_cache_key)

        client = self._async_client
        input_file_ids: list[str] = []
        batch_ids: list[str] = []

        with tempfile.TemporaryDirectory(prefix="azure_embed_batch_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx, payload in enumerate(shards):
                shard_path = tmp_root / f"embeddings_shard_{idx:03d}.jsonl"
                shard_path.write_bytes(payload)
                with shard_path.open("rb") as fh:
                    uploaded = await client.files.create(file=fh, purpose="batch")
                input_file_id = str(uploaded.id)
                input_file_ids.append(input_file_id)

                batch = await client.batches.create(
                    input_file_id=input_file_id,
                    endpoint=AZURE_BATCH_EMBEDDINGS_ENDPOINT,
                    completion_window=AZURE_BATCH_COMPLETION_WINDOW,
                )
                batch_ids.append(str(batch.id))

        state = EmbeddingBatchState(
            batch_ids=batch_ids,
            input_file_ids=input_file_ids,
            model_version=self.model_version,
            expected_dims=self.expected_dims,
            endpoint=AZURE_BATCH_EMBEDDINGS_ENDPOINT,
            deployment=self.deployment,
            custom_id_to_cache_key=custom_id_to_cache_key,
            status="submitted",
        )
        await asyncio.to_thread(self._save_state, state)
        logger.info(
            "Submitted %d async Azure OpenAI v1 Batch job(s) (%d unique inputs): %s",
            len(batch_ids),
            len(custom_id_to_cache_key),
            batch_ids,
        )
        return state

    def _poll_until_complete_sync(self, state: EmbeddingBatchState) -> EmbeddingBatchState:
        client = self._require_sync_client()
        start = self._clock_fn()
        simulated_elapsed = 0.0
        completed: set[str] = set()

        while True:
            for bid in state.batch_ids:
                if bid in completed:
                    continue
                batch_obj = client.batches.retrieve(bid)
                status = str(getattr(batch_obj, "status", "unknown"))
                out_id = getattr(batch_obj, "output_file_id", None)
                err_id = getattr(batch_obj, "error_file_id", None)
                if out_id:
                    state.output_file_ids[bid] = str(out_id)
                if err_id:
                    state.error_file_ids[bid] = str(err_id)

                if status == "completed":
                    completed.add(bid)
                elif status in _TERMINAL_FAILURE_STATUSES:
                    state.status = status
                    self._save_state(state)
                    if out_id:
                        raw_out = _read_content_sync(client.files.content(str(out_id)))
                        partial_vecs, _ = self._parse_output_jsonl(
                            raw_out, state.custom_id_to_cache_key
                        )
                        if partial_vecs:
                            self.cache.set_many(partial_vecs, self.model_version)
                    batch_errors = getattr(batch_obj, "errors", None)
                    raise RuntimeError(
                        f"Azure Batch job '{bid}' terminated with status='{status}' "
                        f"(errors={batch_errors!r})."
                    )

            if len(completed) == len(state.batch_ids):
                state.status = "completed"
                self._save_state(state)
                return state

            elapsed = max(self._clock_fn() - start, simulated_elapsed)
            if elapsed >= self.timeout_seconds:
                state.status = "pending"
                self._save_state(state)
                raise BatchPendingError(
                    f"Azure OpenAI Batch job(s) {state.batch_ids} still in progress after "
                    f"{elapsed:.1f}s. Resume with: "
                    f"--embedding-mode azure_batch --resume-batch {state.batch_ids[0]}",
                    batch_ids=state.batch_ids,
                    state_path=self.state_path,
                )

            wait_s = min(self.poll_interval_seconds, max(0.0, self.timeout_seconds - elapsed))
            self._sleep_fn(wait_s)
            simulated_elapsed += wait_s if wait_s > 0.0 else max(self.poll_interval_seconds, 1.0)

    async def _poll_until_complete_async(self, state: EmbeddingBatchState) -> EmbeddingBatchState:
        if self._async_client is None:
            return await asyncio.to_thread(self._poll_until_complete_sync, state)

        client = self._async_client
        start = self._clock_fn()
        simulated_elapsed = 0.0
        completed: set[str] = set()

        while True:
            for bid in state.batch_ids:
                if bid in completed:
                    continue
                batch_obj = await client.batches.retrieve(bid)
                status = str(getattr(batch_obj, "status", "unknown"))
                out_id = getattr(batch_obj, "output_file_id", None)
                err_id = getattr(batch_obj, "error_file_id", None)
                if out_id:
                    state.output_file_ids[bid] = str(out_id)
                if err_id:
                    state.error_file_ids[bid] = str(err_id)

                if status == "completed":
                    completed.add(bid)
                elif status in _TERMINAL_FAILURE_STATUSES:
                    state.status = status
                    await asyncio.to_thread(self._save_state, state)
                    if out_id:
                        raw_out = await _read_content_async(await client.files.content(str(out_id)))
                        partial_vecs, _ = self._parse_output_jsonl(
                            raw_out, state.custom_id_to_cache_key
                        )
                        if partial_vecs:
                            await asyncio.to_thread(
                                self.cache.set_many, partial_vecs, self.model_version
                            )
                    batch_errors = getattr(batch_obj, "errors", None)
                    raise RuntimeError(
                        f"Azure Batch job '{bid}' terminated with status='{status}' "
                        f"(errors={batch_errors!r})."
                    )

            if len(completed) == len(state.batch_ids):
                state.status = "completed"
                await asyncio.to_thread(self._save_state, state)
                return state

            elapsed = max(self._clock_fn() - start, simulated_elapsed)
            if elapsed >= self.timeout_seconds:
                state.status = "pending"
                await asyncio.to_thread(self._save_state, state)
                raise BatchPendingError(
                    f"Azure OpenAI Batch job(s) {state.batch_ids} still in progress after "
                    f"{elapsed:.1f}s. Resume with: "
                    f"--embedding-mode azure_batch --resume-batch {state.batch_ids[0]}",
                    batch_ids=state.batch_ids,
                    state_path=self.state_path,
                )

            wait_s = min(self.poll_interval_seconds, max(0.0, self.timeout_seconds - elapsed))
            await self._async_sleep_fn(wait_s)
            simulated_elapsed += wait_s if wait_s > 0.0 else max(self.poll_interval_seconds, 1.0)

    def _download_and_persist_sync(
        self,
        state: EmbeddingBatchState,
        cached: dict[str, list[float]],
        required_keys: list[str],
    ) -> None:
        client = self._require_sync_client()
        valid_vectors: dict[str, list[float]] = {}
        errors: list[str] = []

        for bid in state.batch_ids:
            out_file_id = state.output_file_ids.get(bid)
            if out_file_id:
                raw_out = _read_content_sync(client.files.content(out_file_id))
                vecs, parse_errs = self._parse_output_jsonl(raw_out, state.custom_id_to_cache_key)
                valid_vectors.update(vecs)
                errors.extend(parse_errs)

        # Persist all valid vectors immediately before handling partial/error files.
        if valid_vectors:
            self.cache.set_many(valid_vectors, self.model_version)
            cached.update(valid_vectors)

        for bid in state.batch_ids:
            err_file_id = state.error_file_ids.get(bid)
            if err_file_id:
                raw_err = _read_content_sync(client.files.content(err_file_id))
                err_lines = self._parse_error_jsonl(raw_err)
                if err_lines:
                    logger.warning(
                        "Azure Batch '%s' reported %d error line(s) in error_file_id='%s'",
                        bid,
                        len(err_lines),
                        err_file_id,
                    )
                    errors.extend(err_lines)

        missing_keys = [k for k in dict.fromkeys(required_keys) if k not in cached]
        if errors or missing_keys:
            failed_count = max(len(errors), len(missing_keys))
            sample = "; ".join(errors[:5]) if errors else f"{len(missing_keys)} missing key(s)"
            logger.error(
                "Azure Batch embedding failed for %d item(s) (%d valid vectors persisted): %s",
                failed_count,
                len(valid_vectors),
                sample,
            )
            raise RuntimeError(
                f"Azure Batch embedding encountered {failed_count} failed item(s) "
                f"({len(valid_vectors)} valid vector(s) were persisted to cache). "
                f"Sample errors: {sample}"
            )

    async def _download_and_persist_async(
        self,
        state: EmbeddingBatchState,
        cached: dict[str, list[float]],
        required_keys: list[str],
    ) -> None:
        if self._async_client is None:
            await asyncio.to_thread(self._download_and_persist_sync, state, cached, required_keys)
            return

        client = self._async_client
        valid_vectors: dict[str, list[float]] = {}
        errors: list[str] = []

        for bid in state.batch_ids:
            out_file_id = state.output_file_ids.get(bid)
            if out_file_id:
                raw_out = await _read_content_async(await client.files.content(out_file_id))
                vecs, parse_errs = self._parse_output_jsonl(raw_out, state.custom_id_to_cache_key)
                valid_vectors.update(vecs)
                errors.extend(parse_errs)

        if valid_vectors:
            await asyncio.to_thread(self.cache.set_many, valid_vectors, self.model_version)
            cached.update(valid_vectors)

        for bid in state.batch_ids:
            err_file_id = state.error_file_ids.get(bid)
            if err_file_id:
                raw_err = await _read_content_async(await client.files.content(err_file_id))
                err_lines = self._parse_error_jsonl(raw_err)
                if err_lines:
                    logger.warning(
                        "Azure Batch '%s' reported %d error line(s) in error_file_id='%s'",
                        bid,
                        len(err_lines),
                        err_file_id,
                    )
                    errors.extend(err_lines)

        missing_keys = [k for k in dict.fromkeys(required_keys) if k not in cached]
        if errors or missing_keys:
            failed_count = max(len(errors), len(missing_keys))
            sample = "; ".join(errors[:5]) if errors else f"{len(missing_keys)} missing key(s)"
            logger.error(
                "Async Azure Batch embedding failed for %d item(s) (%d valid vectors persisted): %s",
                failed_count,
                len(valid_vectors),
                sample,
            )
            raise RuntimeError(
                f"Azure Batch embedding encountered {failed_count} failed item(s) "
                f"({len(valid_vectors)} valid vector(s) were persisted to cache). "
                f"Sample errors: {sample}"
            )

    def embed_texts(
        self,
        texts: list[str],
        *,
        resume_batch_id: str | None = None,
    ) -> tuple[list[list[float]], dict[str, Any]]:
        """Synchronously embed document texts using Azure OpenAI v1 Batch API."""
        if not texts:
            return [], {
                "total": 0,
                "cache_hits": 0,
                "cache_misses": 0,
                "api_batches": 0,
                "mode": "azure_batch",
            }

        keys = [make_text_cache_key(t, self.model_version, role="doc") for t in texts]
        cached = self.cache.get_many(list(dict.fromkeys(keys)), expected_dims=self.expected_dims)

        miss_items: list[tuple[str, str]] = []
        seen_misses: set[str] = set()
        for key, text in zip(keys, texts, strict=True):
            if key not in cached and key not in seen_misses:
                seen_misses.add(key)
                miss_items.append((key, text))

        hit_count = sum(1 for k in keys if k in cached)
        if not miss_items:
            logger.info(
                "Azure Batch embedder: 100%% cache hit (%d texts) [model=%s]",
                len(texts),
                self.model_version,
            )
            return [cached[k] for k in keys], {
                "total": len(texts),
                "cache_hits": hit_count,
                "cache_misses": 0,
                "api_batches": 0,
                "mode": "azure_batch",
            }

        if (
            resume_batch_id is None
            and len(miss_items) < self.min_misses
            and self.fallback_embedder is not None
        ):
            logger.info(
                "Azure Batch unique misses (%d) < min_misses (%d); falling back to real-time embedder",
                len(miss_items),
                self.min_misses,
            )
            return self.fallback_embedder.embed_texts(texts)

        if resume_batch_id is not None:
            state = self._load_and_validate_resume_state(resume_batch_id)
        else:
            shards, custom_id_to_cache_key = self._build_jsonl_shards(miss_items)
            state = self._submit_shards_sync(shards, custom_id_to_cache_key)

        state = self._poll_until_complete_sync(state)
        self._download_and_persist_sync(state, cached, keys)

        return [cached[k] for k in keys], {
            "total": len(texts),
            "cache_hits": hit_count,
            "cache_misses": len(miss_items),
            "api_batches": len(state.batch_ids),
            "batch_ids": list(state.batch_ids),
            "mode": "azure_batch",
        }

    async def aembed_texts(
        self,
        texts: list[str],
        *,
        resume_batch_id: str | None = None,
    ) -> tuple[list[list[float]], dict[str, Any]]:
        """Asynchronously embed document texts using Azure OpenAI v1 Batch API."""
        if not texts:
            return [], {
                "total": 0,
                "cache_hits": 0,
                "cache_misses": 0,
                "api_batches": 0,
                "mode": "azure_batch",
            }

        keys = [make_text_cache_key(t, self.model_version, role="doc") for t in texts]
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
                miss_items.append((key, text))

        hit_count = sum(1 for k in keys if k in cached)
        if not miss_items:
            logger.info(
                "Async Azure Batch embedder: 100%% cache hit (%d texts) [model=%s]",
                len(texts),
                self.model_version,
            )
            return [cached[k] for k in keys], {
                "total": len(texts),
                "cache_hits": hit_count,
                "cache_misses": 0,
                "api_batches": 0,
                "mode": "azure_batch",
            }

        if (
            resume_batch_id is None
            and len(miss_items) < self.min_misses
            and self.fallback_embedder is not None
        ):
            logger.info(
                "Async Azure Batch unique misses (%d) < min_misses (%d); "
                "falling back to async real-time embedder",
                len(miss_items),
                self.min_misses,
            )
            return await self.fallback_embedder.aembed_texts(texts)

        if resume_batch_id is not None:
            state = await asyncio.to_thread(self._load_and_validate_resume_state, resume_batch_id)
        else:
            shards, custom_id_to_cache_key = self._build_jsonl_shards(miss_items)
            state = await self._submit_shards_async(shards, custom_id_to_cache_key)

        state = await self._poll_until_complete_async(state)
        await self._download_and_persist_async(state, cached, keys)

        return [cached[k] for k in keys], {
            "total": len(texts),
            "cache_hits": hit_count,
            "cache_misses": len(miss_items),
            "api_batches": len(state.batch_ids),
            "batch_ids": list(state.batch_ids),
            "mode": "azure_batch",
        }

    def close(self) -> None:
        if self._sync_client is not None:
            close_fn = getattr(self._sync_client, "close", None)
            if callable(close_fn):
                close_fn()
            self._sync_client = None

    async def aclose(self) -> None:
        if self._async_client is not None:
            close_fn = getattr(self._async_client, "close", None)
            if callable(close_fn):
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res
            self._async_client = None
        self.close()
