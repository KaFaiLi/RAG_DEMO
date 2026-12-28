"""Pluggable OCR backend protocol, built-in adapters, and factory registry.

Swapping OCR models (e.g., PaddleOCR -> DeepSeek-OCR -> custom HTTP OCR service)
only requires changing ``preprocessing.ocr_backend`` in ``config/config.yaml``
or registering a custom backend via ``register_ocr_backend()``.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import logging
import os
from collections.abc import Callable
from typing import Any, Protocol

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel

from src.config import AppConfig

logger = logging.getLogger(__name__)

_DEEPSEEK_OCR_PROMPT = (
    "Extract all text, numbers, and tables from this image verbatim in clean Markdown. "
    "Preserve table structure using GitHub-Flavored Markdown tables. Do not add commentary."
)


class OCRResult(BaseModel):
    """Structured output returned by any ``OCRBackend`` implementation."""

    text: str = ""
    mean_confidence: float | None = None
    line_count: int = 0
    text_area_ratio: float | None = None
    engine_version: str = ""


class OCRBackend(Protocol):
    """Protocol implemented by all pluggable OCR backends."""

    @property
    def version(self) -> str:
        """Stable version identifier included in cache keys."""
        ...

    def extract(self, image_bytes: bytes) -> OCRResult:
        """Extract text and optional confidence/layout stats from PNG/JPEG image bytes."""
        ...


class PaddleOCRBackend:
    """Local PaddleOCR backend supporting PaddleOCR v3 (PP-OCRv5) and v2 fallback."""

    def __init__(self, lang: str = "ch", use_angle_cls: bool = True) -> None:
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self._ocr: Any = None
        self._is_v3: bool = False

    @property
    def version(self) -> str:
        return f"paddleocr:{self.lang}"

    def _get_engine(self) -> Any:
        if self._ocr is None:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise ImportError(
                    "PaddleOCR backend requires the optional 'local-ocr' extra. "
                    "Install it with: uv sync --extra local-ocr"
                ) from exc

            if hasattr(PaddleOCR, "predict"):
                self._is_v3 = True
                self._ocr = PaddleOCR(
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=self.use_angle_cls,
                    lang=self.lang,
                    enable_mkldnn=False,
                )
            else:
                self._is_v3 = False
                self._ocr = PaddleOCR(
                    use_angle_cls=self.use_angle_cls,
                    lang=self.lang,
                    enable_mkldnn=False,
                )
        return self._ocr

    @staticmethod
    def _poly_area(poly: Any) -> float:
        try:
            pts = list(poly)
            if len(pts) < 4:
                return 0.0
            xs = [float(pt[0]) for pt in pts]
            ys = [float(pt[1]) for pt in pts]
            return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
        except (TypeError, ValueError, IndexError):
            return 0.0

    def extract(self, image_bytes: bytes) -> OCRResult:
        ocr = self._get_engine()
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            arr = np.asarray(rgb)

        lines: list[str] = []
        confidences: list[float] = []
        text_area = 0.0

        if self._is_v3:
            results = ocr.predict(arr)
            for item in results or []:
                rec_texts = (
                    item.get("rec_texts")
                    if isinstance(item, dict)
                    else getattr(item, "rec_texts", None)
                )
                rec_scores = (
                    item.get("rec_scores")
                    if isinstance(item, dict)
                    else getattr(item, "rec_scores", None)
                )
                rec_polys = (
                    item.get("rec_polys")
                    if isinstance(item, dict)
                    else getattr(item, "rec_polys", None)
                )
                if rec_texts is None and hasattr(item, "res") and isinstance(item.res, dict):
                    rec_texts = item.res.get("rec_texts")
                    rec_scores = item.res.get("rec_scores")
                    rec_polys = item.res.get("rec_polys")
                for idx, raw_text in enumerate(rec_texts or []):
                    line_text = str(raw_text).strip()
                    if line_text:
                        lines.append(line_text)
                    if rec_scores is not None and idx < len(rec_scores):
                        confidences.append(float(rec_scores[idx]))
                    if rec_polys is not None and idx < len(rec_polys):
                        text_area += self._poly_area(rec_polys[idx])
        else:
            raw = ocr.ocr(arr, cls=self.use_angle_cls)
            for page in raw or []:
                for entry in page or []:
                    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                        continue
                    box, text_info = entry[0], entry[1]
                    if isinstance(text_info, (list, tuple)) and text_info:
                        line_text = str(text_info[0]).strip()
                        if line_text:
                            lines.append(line_text)
                        if len(text_info) >= 2 and isinstance(text_info[1], (int, float)):
                            confidences.append(float(text_info[1]))
                    text_area += self._poly_area(box)

        total_area = float(max(1, w * h))
        mean_conf = (sum(confidences) / len(confidences)) if confidences else None
        area_ratio = min(1.0, text_area / total_area) if lines else 0.0

        return OCRResult(
            text="\n".join(lines).strip(),
            mean_confidence=round(mean_conf, 4) if mean_conf is not None else None,
            line_count=len(lines),
            text_area_ratio=round(area_ratio, 4),
            engine_version=self.version,
        )


class DeepSeekOCRBackend:
    """OpenAI-compatible Vision/OCR endpoint backend (e.g., DeepSeek-OCR via vLLM/SGLang)."""

    def __init__(
        self,
        base_url: str,
        model: str = "deepseek-ocr",
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    @property
    def version(self) -> str:
        return f"deepseek_ocr:{self.model}"

    def extract(self, image_bytes: bytes) -> OCRResult:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _DEEPSEEK_OCR_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "").strip()

        lines = [ln for ln in content.splitlines() if ln.strip()]
        return OCRResult(
            text=content,
            mean_confidence=None,
            line_count=len(lines),
            text_area_ratio=None,
            engine_version=self.version,
        )


class HttpOCRBackend:
    """Generic REST OCR backend (e.g., Docling Serve, Azure Document Intelligence, custom API)."""

    def __init__(
        self,
        api_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        version_label: str = "http_ocr",
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._version_label = version_label

    @property
    def version(self) -> str:
        return self._version_label

    def extract(self, image_bytes: bytes) -> OCRResult:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        resp = httpx.post(
            self.api_url,
            json={"image_base64": b64, "mime_type": "image/png"},
            headers=headers,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        text = str(data.get("text") or data.get("markdown") or "").strip()
        raw_conf = data.get("mean_confidence", data.get("confidence"))
        mean_conf = float(raw_conf) if isinstance(raw_conf, (int, float)) else None
        raw_ratio = data.get("text_area_ratio")
        area_ratio = float(raw_ratio) if isinstance(raw_ratio, (int, float)) else None
        line_count = int(
            data.get("line_count", len([ln for ln in text.splitlines() if ln.strip()]))
        )

        return OCRResult(
            text=text,
            mean_confidence=mean_conf,
            line_count=line_count,
            text_area_ratio=area_ratio,
            engine_version=str(data.get("engine_version") or self.version),
        )


OCRBackendFactory = Callable[[AppConfig], OCRBackend]


_PLACEHOLDER_VALUES = {
    "your-deepseek-ocr-api-key",
    "your-http-ocr-api-key",
    "your-azure-openai-api-key-here",
}


def _clean_env_value(name: str) -> str | None:
    val = os.getenv(name)
    if val is None:
        return None
    cleaned = val.strip()
    if not cleaned or cleaned in _PLACEHOLDER_VALUES or "YOUR-RESOURCE-NAME" in cleaned:
        return None
    return cleaned


def _build_paddle_backend(config: AppConfig) -> OCRBackend:
    if importlib.util.find_spec("paddleocr") is None:
        raise ImportError(
            "ocr_backend='paddleocr' requires the optional 'local-ocr' extra. "
            "Install it with: uv sync --extra local-ocr"
        )
    return PaddleOCRBackend()


def _build_deepseek_backend(config: AppConfig) -> OCRBackend:
    base_url = (
        _clean_env_value("DEEPSEEK_OCR_BASE_URL")
        or config.preprocessing.ocr_api_url
        or "http://localhost:8000/v1"
    )
    model = _clean_env_value("DEEPSEEK_OCR_MODEL") or config.preprocessing.ocr_model_name
    api_key = _clean_env_value("DEEPSEEK_OCR_API_KEY")
    return DeepSeekOCRBackend(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_seconds=float(config.azure_openai.timeout_seconds),
    )


def _build_http_backend(config: AppConfig) -> OCRBackend:
    api_url = _clean_env_value("OCR_API_URL") or config.preprocessing.ocr_api_url
    if not api_url:
        raise ValueError(
            "ocr_backend='http_ocr' requires preprocessing.ocr_api_url or OCR_API_URL env var."
        )
    api_key = _clean_env_value("OCR_API_KEY")
    return HttpOCRBackend(
        api_url=api_url,
        api_key=api_key,
        timeout_seconds=float(config.azure_openai.timeout_seconds),
    )


_OCR_BACKEND_REGISTRY: dict[str, OCRBackendFactory] = {
    "paddleocr": _build_paddle_backend,
    "deepseek_ocr": _build_deepseek_backend,
    "http_ocr": _build_http_backend,
}


def register_ocr_backend(name: str, factory: OCRBackendFactory) -> None:
    """Register a custom OCR backend factory under ``name``."""
    _OCR_BACKEND_REGISTRY[name.strip().lower()] = factory


def list_ocr_backends() -> list[str]:
    """Return all registered OCR backend names."""
    return sorted(_OCR_BACKEND_REGISTRY.keys())


def create_ocr_backend(
    config: AppConfig,
    backend_name: str | None = None,
) -> OCRBackend:
    """Instantiate the configured ``OCRBackend`` from the registry."""
    key = (backend_name or config.preprocessing.ocr_backend).strip().lower()
    factory = _OCR_BACKEND_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(list_ocr_backends())
        raise ValueError(f"Unknown OCR backend '{key}'. Registered backends: {available}")
    return factory(config)
