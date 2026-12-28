"""Image enhancement, table-line detection, and LangChain Vision-LLM / OCR description."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.cache import VisionDescriptionCache, make_image_cache_key
from src.schemas import ImageAsset

logger = logging.getLogger(__name__)

VISION_FINANCE_PROMPT = (
    "You are a financial document analysis assistant. Carefully inspect this image extracted "
    "from a corporate finance or business document (it may be a chart, graph, slide visual, "
    "scanned financial table, diagram, or email attachment).\n"
    "1. Classify the visual type (e.g., bar/line chart, financial table, diagram, screenshot, logo).\n"
    "2. Transcribe ALL visible numbers, labels, titles, axis units, legends, dates, footnotes, "
    "and key percentages verbatim. If it contains a table, format it as a Markdown table.\n"
    "3. Summarize the main financial/business takeaway in 2-3 concise sentences.\n"
    "If the image is purely decorative (e.g., stock photo or simple logo with no data), reply "
    "with 'DECORATIVE: <brief description>'."
)


def compute_image_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_image_bytes(data: bytes) -> tuple[int, int, str] | None:
    """Validate image bytes and return ``(width, height, format_lower)`` or None if unreadable."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
            fmt = (img.format or "png").lower()
            return w, h, fmt
    except Exception:
        return None


def _count_thin_runs(mask: np.ndarray, max_thickness: int = 8) -> int:
    """Count contiguous True runs of thickness <= ``max_thickness`` (lines, not solid blocks)."""
    runs = 0
    in_run = False
    run_len = 0
    for val in mask:
        if val:
            if not in_run:
                in_run = True
                run_len = 1
            else:
                run_len += 1
        elif in_run:
            if run_len <= max_thickness:
                runs += 1
            in_run = False
            run_len = 0
    if in_run and run_len <= max_thickness:
        runs += 1
    return runs


def detect_table_lines(img: Image.Image) -> bool:
    """Lightweight NumPy heuristic detecting thin orthogonal grid lines typical of tables."""
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    if h < 60 or w < 100:
        return False
    # Dark edge/line pixels; ignore solid dark rectangles by counting only thin line runs.
    dark = gray < 180
    h_mask = dark.mean(axis=1) > 0.55
    v_mask = dark.mean(axis=0) > 0.55
    h_lines = _count_thin_runs(h_mask, max_thickness=8)
    v_lines = _count_thin_runs(v_mask, max_thickness=8)
    return h_lines >= 3 and v_lines >= 2


def enhance_image_for_ocr(img: Image.Image) -> Image.Image:
    """Upscale low-res images, normalize contrast, and sharpen text edges before OCR/Vision."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    # Upscale small charts/scans so tiny axis/table digits stay legible.
    if max(w, h) < 1000:
        scale = min(2.5, 1200 / max(1, max(w, h)))
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    rgb = ImageOps.autocontrast(rgb, cutoff=1)
    rgb = ImageEnhance.Contrast(rgb).enhance(1.25)
    rgb = rgb.filter(ImageFilter.SHARPEN)
    return rgb


def save_image_asset(
    data: bytes,
    out_dir: Path,
    parent_doc_id: str,
    source_location: str,
    index: int,
    min_width: int = 120,
    min_height: int = 80,
) -> ImageAsset | None:
    """Validate, filter tiny icons, save image as PNG, and build an ``ImageAsset``."""
    info = inspect_image_bytes(data)
    if info is None:
        return None
    w, h, _fmt = info
    if w < min_width or h < min_height:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    digest = compute_image_sha256(data)
    image_id = f"{parent_doc_id}_img_{index:03d}_{digest[:8]}"
    out_path = out_dir / f"{image_id}.png"

    try:
        with Image.open(io.BytesIO(data)) as img:
            has_table = detect_table_lines(img)
            # Cap oversized raw images to keep payload & disk usage reasonable.
            if max(img.size) > 2048:
                img.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            normalized = img.convert("RGBA") if img.mode in {"P", "LA", "RGBA"} else img
            normalized.convert("RGB").save(out_path, format="PNG", optimize=True)
    except Exception as exc:
        logger.debug(
            "Skipping unreadable image in %s (%s): %s", parent_doc_id, source_location, exc
        )
        return None

    return ImageAsset(
        image_id=image_id,
        parent_doc_id=parent_doc_id,
        image_path=str(out_path),
        source_location=source_location,
        width=w,
        height=h,
        sha256=digest,
        table_detected=has_table,
    )


class ImageAnalyzer:
    """Analyze extracted/standalone images via cached LangChain Vision LLM or optional PaddleOCR."""

    def __init__(
        self,
        ocr_engine: str = "azure_vision",
        vision_llm: BaseChatModel | None = None,
        vision_model_version: str = "azure:gpt-4o",
        cache: VisionDescriptionCache | None = None,
        enhance_for_ocr: bool = True,
    ) -> None:
        self.ocr_engine = ocr_engine
        self.vision_llm = vision_llm
        self.vision_model_version = vision_model_version
        self.cache = cache
        self.enhance_for_ocr = enhance_for_ocr
        self._paddle_ocr: Any = None

    def _get_paddle_ocr(self) -> Any:
        if self._paddle_ocr is None:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            self._paddle_ocr = PaddleOCR(use_angle_cls=True, lang="ch")
        return self._paddle_ocr

    def _run_paddle_ocr(self, image_path: Path) -> str:
        ocr = self._get_paddle_ocr()
        img: Image.Image = Image.open(image_path)
        if self.enhance_for_ocr:
            img = enhance_image_for_ocr(img)
        arr = np.asarray(img)
        result = ocr.ocr(arr, cls=True)
        lines: list[str] = []
        for page in result or []:
            for line in page or []:
                if len(line) >= 2 and isinstance(line[1], (list, tuple)) and line[1]:
                    lines.append(str(line[1][0]))
        return "\n".join(lines).strip()

    def _run_vision_llm(self, image_bytes: bytes, context_hint: str) -> str:
        if self.vision_llm is None:
            return ""
        b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = VISION_FINANCE_PROMPT
        if context_hint:
            prompt = f"{prompt}\n\nDocument context: {context_hint}"
        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
                },
            ]
        )
        response = self.vision_llm.invoke([msg])
        content = response.content
        return content.strip() if isinstance(content, str) else str(content).strip()

    def analyze(self, asset: ImageAsset, context_hint: str = "") -> ImageAsset:
        """Populate ``description`` / ``ocr_text`` on an ``ImageAsset`` using cache when available."""
        path = Path(asset.image_path)
        if not path.exists() or self.ocr_engine == "none":
            return asset

        raw_bytes = path.read_bytes()
        cache_key = make_image_cache_key(
            raw_bytes, f"{self.ocr_engine}:{self.vision_model_version}"
        )
        if self.cache is not None and (cached_desc := self.cache.get(cache_key)) is not None:
            asset.description = cached_desc
            asset.vision_model = f"{self.ocr_engine}:{self.vision_model_version}"
            return asset

        try:
            if self.ocr_engine == "paddleocr":
                text = self._run_paddle_ocr(path)
                asset.ocr_text = text
                asset.description = text or None
                asset.vision_model = "paddleocr"
            elif self.ocr_engine == "azure_vision" and self.vision_llm is not None:
                if self.enhance_for_ocr:
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        enhanced = enhance_image_for_ocr(im)
                        buf = io.BytesIO()
                        enhanced.save(buf, format="PNG")
                        payload = buf.getvalue()
                else:
                    payload = raw_bytes
                desc = self._run_vision_llm(payload, context_hint=context_hint)
                asset.description = desc or None
                asset.vision_model = self.vision_model_version
            else:
                return asset

            if self.cache is not None and asset.description:
                self.cache.set(cache_key, asset.description, asset.vision_model or self.ocr_engine)
        except Exception as exc:
            logger.warning("Image analysis failed for %s: %s", asset.image_path, exc)

        return asset
