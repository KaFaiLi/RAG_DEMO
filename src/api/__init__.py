"""OpenAI-compatible FastAPI server exposing Enterprise Finance RAG to Open WebUI."""

from __future__ import annotations

from src.api.server import RAG_MODELS, create_app

__all__ = ["RAG_MODELS", "create_app"]
