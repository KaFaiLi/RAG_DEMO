"""Launch the OpenAI-compatible FastAPI server for Open WebUI and external chat clients."""

from __future__ import annotations

import argparse
import logging
from typing import Any

import uvicorn
from src.api.server import create_app
from src.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run OpenAI-compatible FastAPI server for Open WebUI."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--host", type=str, default=None, help="Bind host (default from config)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from config)")
    parser.add_argument("--provider", choices=["azure", "mock"], default=None)
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional Bearer API key (overrides api.api_key / RAG_API_KEY)",
    )
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["embedding"] = {"provider": args.provider}
        overrides["llm"] = {"provider": args.provider}
        if args.provider == "mock":
            overrides["reranker"] = {"provider": "lexical"}

    api_overrides: dict[str, Any] = {}
    if args.host is not None:
        api_overrides["host"] = args.host
    if args.port is not None:
        api_overrides["port"] = args.port
    if args.api_key is not None:
        api_overrides["api_key"] = args.api_key
    if api_overrides:
        overrides["api"] = api_overrides

    config = load_config(config_path=args.config, overrides=overrides or None)
    app = create_app(config)
    uvicorn.run(
        app,
        host=config.api.host,
        port=config.api.port,
        log_level=args.log_level.lower(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
