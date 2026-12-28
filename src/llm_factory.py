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

import hashlib
import math
import os
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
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


def create_chat_llm(
    config: AppConfig,
    role: str = "chat",
    temperature: float | None = None,
) -> BaseChatModel:
    """Create a LangChain chat model (``AzureChatOpenAI`` or offline mock).

    Args:
        config: Loaded ``AppConfig``.
        role: ``"chat"`` | ``"fast"`` | ``"vision"``.
        temperature: Override default sampling temperature.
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

    return AzureChatOpenAI(
        azure_deployment=deployment,
        temperature=temp,
        **common,
    )


def create_embeddings(config: AppConfig) -> tuple[Embeddings, str]:
    """Create a LangChain embeddings instance and return ``(embeddings, model_version)``."""
    if config.embedding.provider == "mock":
        dims = config.embedding.mock_dimensions
        return DeterministicMockEmbeddings(dimensions=dims), f"mock-hash-v1-{dims}d"

    common = _get_azure_common_kwargs(config)
    deployment = _clean_env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    if not deployment:
        raise AzureConfigError(
            "Missing AZURE_OPENAI_EMBEDDING_DEPLOYMENT in environment / .env "
            "(e.g., text-embedding-3-large)."
        )

    dims = config.embedding.active_dimensions
    model_version = f"azure:{deployment}:{dims}"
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
