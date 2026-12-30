"""Factories for LangChain Azure OpenAI chat, vision, and embedding models.

Supports:
- Primary production mode (``provider="azure"``): uses ``AzureChatOpenAI`` and
  ``AzureOpenAIEmbeddings`` from ``langchain-openai`` configured via ``.env``.
  Supports both API key auth and optional Entra ID (``AZURE_OPENAI_USE_ENTRA_ID=true``).
- Offline/CI mode (``provider="mock"``): deterministic hash embeddings and a
  lightweight LangChain ``BaseChatModel`` so unit tests and dry-run pipelines
  execute without network credentials.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.decisions import BaseDecisionModel
from langchain_core.decisions.types import (
    Answer,
    Choice,
    ChoiceAnswer,
    ClassifierResponse,
    Noul,
    NoulAnswer,
    Question,
    State,
)
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_openai.decisions import OpenAIClassifier
from openai import AsyncOpenAI, OpenAI
from pydantic import SecretStr

from src.config import AppConfig


class AzureConfigError(RuntimeError):
    """Raised when Azure OpenAI environment variables are missing or placeholder values."""


def _clean_env(name: str) -> str | None:
    val = os.getenv(name)
    if val is None:
        return None
    val = val.strip()
    if not val or "YOUR-RESOURCE-NAME" in val or val == "your-azure-openai-api-key-here":
        return None
    return val


def _use_entra_id() -> bool:
    return (_clean_env("AZURE_OPENAI_USE_ENTRA_ID") or "false").lower() in {
        "1",
        "true",
        "yes",
    }


def _get_azure_common_kwargs(config: AppConfig) -> dict[str, Any]:
    endpoint = _clean_env("AZURE_OPENAI_ENDPOINT")
    api_version = _clean_env("AZURE_OPENAI_API_VERSION") or config.azure_openai.api_version_default
    missing: list[str] = []
    if not endpoint:
        missing.append("AZURE_OPENAI_ENDPOINT")

    kwargs: dict[str, Any] = {
        "azure_endpoint": endpoint,
        "api_version": api_version,
        "max_retries": config.azure_openai.max_retries,
        "timeout": config.azure_openai.timeout_seconds,
    }

    if _use_entra_id():
        try:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
        except ImportError as exc:
            raise AzureConfigError(
                "AZURE_OPENAI_USE_ENTRA_ID=true requires azure-identity. "
                "Install it with: uv sync --extra azure-identity"
            ) from exc
        kwargs["azure_ad_token_provider"] = get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
        )
    else:
        api_key = _clean_env("AZURE_OPENAI_API_KEY")
        if not api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        else:
            kwargs["api_key"] = SecretStr(api_key)

    if missing:
        raise AzureConfigError(
            "Missing required Azure OpenAI environment variable(s): "
            f"{', '.join(missing)}. "
            "Copy .env.example to .env and fill in your Azure OpenAI endpoint, API key, "
            "and deployment names (or run with --provider mock for offline testing)."
        )
    return kwargs


class DeterministicMockEmbeddings(Embeddings):
    """Deterministic feature-hash dense embeddings for offline CI/testing only."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9$%.]+|[\u4e00-\u9fff]", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        # Add unigrams and bigrams so topical overlap yields high cosine similarity.
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class DeterministicMockChatModel(BaseChatModel):
    """Minimal offline chat model compatible with LangChain pipelines and tests."""

    model_name: str = "mock-chat"

    @property
    def _llm_type(self) -> str:
        return "deterministic-mock-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_text = ""
        if messages:
            content = messages[-1].content
            last_text = content if isinstance(content, str) else str(content)
        reply = f"[MOCK LLM RESPONSE] Processed query: {last_text[:200]}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


class DeterministicMockDecisionModel(BaseDecisionModel):
    """Offline deterministic LangChain ``BaseDecisionModel`` for unit tests and CI."""

    model: str = "mock-decisions"
    default_route: str = "ocr"
    default_category: str = "text_scan"
    default_confidence: float = 0.92
    default_noul: float = 0.25

    @property
    def _provider(self) -> str:
        return "mock"

    def _classify(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        answers: dict[str, Answer] = {}
        for q_name, question in questions.items():
            if isinstance(question, Choice):
                criteria = question.criteria
                keys = list(criteria.keys())
                if q_name == "route" and self.default_route in keys:
                    chosen = self.default_route
                elif q_name == "image_category" and self.default_category in keys:
                    chosen = self.default_category
                else:
                    chosen = keys[0]
                remaining = max(0.0, 1.0 - self.default_confidence)
                other_count = max(1, len(keys) - 1)
                probs = {
                    k: (self.default_confidence if k == chosen else remaining / other_count)
                    for k in keys
                }
                answers[q_name] = ChoiceAnswer(
                    type="choice",
                    choice=chosen,
                    probabilities=probs,
                    confidence=self.default_confidence,
                )
            elif isinstance(question, Noul):
                answers[q_name] = NoulAnswer(type="noul", noul=self.default_noul)
        return ClassifierResponse(model=self.model, answers=answers)


def create_decision_model(
    config: AppConfig,
    decider_type: str | None = None,
) -> tuple[BaseDecisionModel, str]:
    """Create a LangChain ``BaseDecisionModel`` (Azure Decisions API, OpenAI, or mock).

    Returns ``(decision_model, version_string)``.
    """
    selected = decider_type or config.preprocessing.routing_decider
    if config.llm.provider == "mock":
        return DeterministicMockDecisionModel(), "mock-decisions-v1"

    if selected == "openai_decisions":
        api_key = _clean_env("OPENAI_API_KEY")
        if not api_key:
            raise AzureConfigError("Missing OPENAI_API_KEY for routing_decider='openai_decisions'.")
        base_url = _clean_env("OPENAI_BASE_URL")
        model_name = _clean_env("OPENAI_DECISIONS_MODEL") or config.llm.decisions_model_name
        kwargs: dict[str, Any] = {
            "model": model_name,
            "api_key": SecretStr(api_key),
            "timeout": float(config.azure_openai.timeout_seconds),
            "max_retries": config.azure_openai.max_retries,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAIClassifier(**kwargs), f"openai_decisions:{model_name}"

    # Default: Azure Foundry / Azure OpenAI Decisions API (/openai/v1/decisions)
    from langchain_azure_ai.decisions import AzureAIOpenAIApiDecisionsClassifier

    decisions_endpoint = _clean_env("AZURE_OPENAI_DECISIONS_ENDPOINT")
    if not decisions_endpoint:
        raw_endpoint = _clean_env("AZURE_OPENAI_ENDPOINT")
        if not raw_endpoint:
            raise AzureConfigError(
                "Missing AZURE_OPENAI_ENDPOINT (or AZURE_OPENAI_DECISIONS_ENDPOINT) "
                "for Azure Decisions API."
            )
        base = raw_endpoint.rstrip("/")
        decisions_endpoint = base if base.endswith("/openai/v1") else f"{base}/openai/v1"

    deployment = _clean_env("AZURE_OPENAI_DECISIONS_DEPLOYMENT") or config.llm.decisions_model_name

    credential: Any
    if _use_entra_id():
        try:
            from azure.identity import DefaultAzureCredential
        except ImportError as exc:
            raise AzureConfigError(
                "AZURE_OPENAI_USE_ENTRA_ID=true requires azure-identity. "
                "Install it with: uv sync --extra azure-identity"
            ) from exc
        credential = DefaultAzureCredential()
    else:
        api_key = _clean_env("AZURE_OPENAI_API_KEY")
        if not api_key:
            raise AzureConfigError(
                "Missing AZURE_OPENAI_API_KEY for Azure Decisions API "
                "(or set AZURE_OPENAI_USE_ENTRA_ID=true)."
            )
        credential = api_key

    classifier: BaseDecisionModel = AzureAIOpenAIApiDecisionsClassifier(
        model=deployment,
        endpoint=decisions_endpoint,
        credential=credential,
        timeout=float(config.azure_openai.timeout_seconds),
        max_retries=config.azure_openai.max_retries,
    )
    return classifier, f"azure_decisions:{deployment}"


def create_chat_llm(
    config: AppConfig,
    role: str = "chat",
    temperature: float | None = None,
) -> BaseChatModel:
    """Create a LangChain chat model (``AzureChatOpenAI`` or offline mock).

    Args:
        config: Loaded ``AppConfig``.
        role: ``"chat"`` | ``"fast"`` | ``"vision"``.
        temperature: Optional sampling temperature override. When ``None`` (and
            ``config.azure_openai.temperature`` is ``None``), ``temperature`` is
            omitted so fixed-temperature deployments (e.g., ``gpt-6-luna``, ``o1``/``o3``)
            use their model default.
    """
    if config.llm.provider == "mock":
        return DeterministicMockChatModel(model_name=f"mock-{role}")

    common = _get_azure_common_kwargs(config)
    deployment_map = {
        "chat": (
            _clean_env("AZURE_OPENAI_CHAT_DEPLOYMENT") or config.llm.model_name,
            "AZURE_OPENAI_CHAT_DEPLOYMENT",
        ),
        "fast": (
            _clean_env("AZURE_OPENAI_FAST_CHAT_DEPLOYMENT")
            or _clean_env("AZURE_OPENAI_CHAT_DEPLOYMENT")
            or config.llm.fast_model_name,
            "AZURE_OPENAI_FAST_CHAT_DEPLOYMENT",
        ),
        "vision": (
            _clean_env("AZURE_OPENAI_VISION_DEPLOYMENT")
            or _clean_env("AZURE_OPENAI_CHAT_DEPLOYMENT")
            or config.llm.vision_model_name,
            "AZURE_OPENAI_VISION_DEPLOYMENT",
        ),
    }
    deployment, _ = deployment_map[role]
    temp = config.azure_openai.temperature if temperature is None else temperature
    effort = _clean_env("AZURE_OPENAI_REASONING_EFFORT") or config.azure_openai.reasoning_effort

    chat_kwargs: dict[str, Any] = {"azure_deployment": deployment, **common}
    if temp is not None:
        chat_kwargs["temperature"] = temp
    if effort is not None:
        chat_kwargs["reasoning_effort"] = effort

    return AzureChatOpenAI(**chat_kwargs)


def build_embedding_model_version(config: AppConfig) -> str:
    """Build a canonical embedding ``model_version`` shared by real-time and Batch API paths."""
    if config.embedding.provider == "mock":
        return f"mock-hash-v1-{config.embedding.mock_dimensions}d"
    dims = config.embedding.active_dimensions
    base = f"azure:{config.embedding.model_name}:{dims}"
    if config.embedding.query_instruction or config.embedding.document_instruction:
        instr_payload = (
            f"q={config.embedding.query_instruction}\nd={config.embedding.document_instruction}"
        )
        instr_hash = hashlib.sha256(instr_payload.encode("utf-8")).hexdigest()[:8]
        return f"{base}:instr-{instr_hash}"
    return base


def _resolve_azure_v1_base_url() -> str:
    """Resolve ``AZURE_OPENAI_ENDPOINT`` to an Azure OpenAI v1 base URL ending in ``/openai/v1/``."""
    raw_endpoint = _clean_env("AZURE_OPENAI_ENDPOINT")
    if not raw_endpoint:
        raise AzureConfigError(
            "Missing required Azure OpenAI environment variable(s): AZURE_OPENAI_ENDPOINT. "
            "Copy .env.example to .env and configure your Azure OpenAI endpoint."
        )
    base = raw_endpoint.rstrip("/")
    if base.endswith("/openai/v1"):
        return f"{base}/"
    return f"{base}/openai/v1/"


def _resolve_azure_batch_deployment() -> str:
    """Resolve the Azure OpenAI Batch deployment name with fallback to embedding deployment."""
    deployment = _clean_env("AZURE_OPENAI_EMBEDDING_BATCH_DEPLOYMENT") or _clean_env(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    )
    if not deployment:
        raise AzureConfigError(
            "Missing AZURE_OPENAI_EMBEDDING_BATCH_DEPLOYMENT (and fallback "
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT) in environment / .env."
        )
    return deployment


def _get_entra_id_token_provider() -> Callable[[], str]:
    try:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    except ImportError as exc:
        raise AzureConfigError(
            "AZURE_OPENAI_USE_ENTRA_ID=true requires azure-identity. "
            "Install it with: uv sync --extra azure-identity"
        ) from exc
    provider: Callable[[], str] = get_bearer_token_provider(
        DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )
    return provider


def _resolve_azure_v1_sync_api_key() -> str | Callable[[], str]:
    if _use_entra_id():
        return _get_entra_id_token_provider()

    api_key = _clean_env("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise AzureConfigError(
            "Missing required Azure OpenAI environment variable(s): AZURE_OPENAI_API_KEY. "
            "Copy .env.example to .env and configure your API key (or set "
            "AZURE_OPENAI_USE_ENTRA_ID=true)."
        )
    return api_key


def _resolve_azure_v1_async_api_key() -> str | Callable[[], Awaitable[str]]:
    if _use_entra_id():
        sync_provider = _get_entra_id_token_provider()

        async def _async_token_provider() -> str:
            return await asyncio.to_thread(sync_provider)

        return _async_token_provider

    api_key = _clean_env("AZURE_OPENAI_API_KEY")
    if not api_key:
        raise AzureConfigError(
            "Missing required Azure OpenAI environment variable(s): AZURE_OPENAI_API_KEY. "
            "Copy .env.example to .env and configure your API key (or set "
            "AZURE_OPENAI_USE_ENTRA_ID=true)."
        )
    return api_key


def create_embeddings(config: AppConfig) -> tuple[Embeddings, str]:
    """Create a LangChain embeddings instance and return ``(embeddings, model_version)``."""
    model_version = build_embedding_model_version(config)
    if config.embedding.provider == "mock":
        dims = config.embedding.mock_dimensions
        return DeterministicMockEmbeddings(dimensions=dims), model_version

    common = _get_azure_common_kwargs(config)
    # Single retry layer lives inside CachedBatchEmbedder; disable SDK-level retries here.
    common["max_retries"] = 0
    deployment = _clean_env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    if not deployment:
        raise AzureConfigError(
            "Missing AZURE_OPENAI_EMBEDDING_DEPLOYMENT in environment / .env "
            "(e.g., text-embedding-3-large)."
        )

    dims = config.embedding.active_dimensions
    kwargs: dict[str, Any] = {
        "azure_deployment": deployment,
        "model": config.embedding.model_name,
        "chunk_size": config.embedding.batch_size,
        **common,
    }
    # Pass dimensions only for text-embedding-3-* models where custom dims are supported.
    if "text-embedding-3" in config.embedding.model_name or "text-embedding-3" in deployment:
        kwargs["dimensions"] = dims

    return AzureOpenAIEmbeddings(**kwargs), model_version


def create_azure_v1_batch_client(config: AppConfig) -> tuple[OpenAI, str, str]:
    """Create a sync OpenAI v1 client targeting Azure ``/openai/v1/`` for Batch embeddings.

    Returns ``(client, batch_deployment, canonical_model_version)``.
    """
    base_url = _resolve_azure_v1_base_url()
    api_key = _resolve_azure_v1_sync_api_key()
    deployment = _resolve_azure_batch_deployment()
    model_version = build_embedding_model_version(config)
    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=float(config.azure_openai.timeout_seconds),
        max_retries=config.azure_openai.max_retries,
    )
    return client, deployment, model_version


def create_async_azure_v1_batch_client(config: AppConfig) -> tuple[AsyncOpenAI, str, str]:
    """Create an async OpenAI v1 client targeting Azure ``/openai/v1/`` for Batch embeddings.

    Returns ``(client, batch_deployment, canonical_model_version)``.
    """
    base_url = _resolve_azure_v1_base_url()
    api_key = _resolve_azure_v1_async_api_key()
    deployment = _resolve_azure_batch_deployment()
    model_version = build_embedding_model_version(config)
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=float(config.azure_openai.timeout_seconds),
        max_retries=config.azure_openai.max_retries,
    )
    return client, deployment, model_version
