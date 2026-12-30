"""Image enhancement, table-line detection, and LangChain Vision-LLM / OCR description."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
from pathlib import Path

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.cache import VisionDescriptionCache, make_image_cache_key
from src.preprocessing.ocr_backends import OCRBackend, OCRResult, PaddleOCRBackend
from src.preprocessing.ocr_router import HeuristicDecider, RouteDecider
from src.schemas import ImageAsset

logger = logging.getLogger(__name__)

VISION_PROMPT_VERSION = "v2"

VISION_FINANCE_PROMPT = (
    "You are a financial document analysis assistant. Carefully inspect this image extracted "
    "from a corporate finance or regulatory document (chart, graph, slide visual, scanned table, "
    "diagram, or email attachment).\n"
    "If the image is purely decorative (e.g., stock photo or simple logo with no data), reply "
    "ONLY with 'DECORATIVE: <brief description>'.\n"
    "Otherwise respond using this exact structured Markdown template:\n"
    "**Visual Type**: <bar chart | line chart | financial table | diagram | slide | dashboard>\n"
    "**Title & Source**: <exact title, entity/regulator, date or fiscal period if shown>\n"
    "**Axes, Metrics & Units**: <x-axis, y-axis, currency/scale units, legend labels>\n"
    "**Extracted Data**:\n"
    "<Markdown table or bulleted key values transcribing ALL visible numbers, percentages, dates, "
    "and footnotes verbatim>\n"
    "**Key Takeaways**: <2-3 concise factual sentences summarizing trend direction and extremes>"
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
    """Analyze extracted/standalone images via hybrid Decision routing, Vision LLM, or OCR."""

    def __init__(
        self,
        ocr_engine: str = "azure_vision",
        vision_llm: BaseChatModel | None = None,
        vision_model_version: str = "azure:gpt-4o",
        cache: VisionDescriptionCache | None = None,
        enhance_for_ocr: bool = True,
        ocr_backend: OCRBackend | None = None,
        route_decider: RouteDecider | None = None,
    ) -> None:
        self.ocr_engine = ocr_engine
        self.vision_llm = vision_llm
        self.vision_model_version = vision_model_version
        self.cache = cache
        self.enhance_for_ocr = enhance_for_ocr
        self.ocr_backend: OCRBackend | None = ocr_backend
        if self.ocr_backend is None and self.ocr_engine in {"paddleocr", "hybrid"}:
            self.ocr_backend = PaddleOCRBackend()
        self.route_decider: RouteDecider | None = route_decider
        self.route_counts: dict[str, int] = {}

    def _prepare_payload(self, raw_bytes: bytes) -> bytes:
        if not self.enhance_for_ocr:
            return raw_bytes
        with Image.open(io.BytesIO(raw_bytes)) as im:
            enhanced = enhance_image_for_ocr(im)
            buf = io.BytesIO()
            enhanced.save(buf, format="PNG")
            return buf.getvalue()

    def _run_ocr(self, payload: bytes) -> OCRResult | None:
        if self.ocr_backend is None:
            return None
        try:
            return self.ocr_backend.extract(payload)
        except ImportError:
            raise
        except Exception as exc:
            logger.warning("OCR backend '%s' failed: %s", self.ocr_backend.version, exc)
            return None

    def _run_vision_llm(
        self,
        image_bytes: bytes,
        context_hint: str,
        ocr_hint: str | None = None,
    ) -> str:
        if self.vision_llm is None:
            return ""
        b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = VISION_FINANCE_PROMPT
        if context_hint:
            prompt = f"{prompt}\n\nDocument context: {context_hint}"
        if ocr_hint:
            prompt = (
                f"{prompt}\n\nOCR transcript extracted from this image "
                "(use this to verify exact numbers, SKUs, serial codes, and labels):\n"
                f"{ocr_hint[:3000]}"
            )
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

    def _cache_version_tag(self) -> str:
        ocr_ver = self.ocr_backend.version if self.ocr_backend is not None else "no_ocr"
        if self.ocr_engine == "hybrid":
            decider_ver = (
                self.route_decider.version if self.route_decider is not None else "no_decider"
            )
            return f"hybrid:{decider_ver}:{ocr_ver}:{self.vision_model_version}:{VISION_PROMPT_VERSION}"
        if self.ocr_engine == "paddleocr":
            return f"ocr:{ocr_ver}"
        return f"{self.ocr_engine}:{self.vision_model_version}:{VISION_PROMPT_VERSION}"

    def _record_route(self, route: str) -> None:
        self.route_counts[route] = self.route_counts.get(route, 0) + 1

    def _analyze_hybrid(
        self,
        asset: ImageAsset,
        raw_bytes: bytes,
        payload: bytes,
        context_hint: str,
    ) -> None:
        decider = self.route_decider or HeuristicDecider()
        pre_ocr: OCRResult | None = None

        # Heuristic decider inspects OCR signals first; Decision API/Model classifies image directly.
        if isinstance(decider, HeuristicDecider):
            pre_ocr = self._run_ocr(payload)

        decision = decider.decide(
            raw_bytes,
            asset,
            context_hint=context_hint,
            ocr_result=pre_ocr,
        )
        asset.routing_decision = decision.route
        asset.image_category = decision.image_category
        asset.routing_confidence = decision.confidence
        self._record_route(decision.route)

        if decision.route == "skip_decorative":
            asset.description = f"DECORATIVE: {decision.image_category}"
            asset.vision_model = f"decisions:{decider.version}"
            return

        if decision.route == "ocr":
            ocr_res = pre_ocr if pre_ocr is not None else self._run_ocr(payload)
            if ocr_res is not None and ocr_res.text:
                asset.ocr_text = ocr_res.text
                asset.ocr_confidence = ocr_res.mean_confidence
                asset.description = ocr_res.text
                asset.vision_model = ocr_res.engine_version or (
                    self.ocr_backend.version if self.ocr_backend else "ocr"
                )
                return
            # Graceful fallback to Vision LLM when OCR yields no text or fails.
            if self.vision_llm is not None:
                desc = self._run_vision_llm(payload, context_hint=context_hint)
                asset.description = desc or None
                asset.vision_model = self.vision_model_version
            return

        if decision.route == "vision":
            desc = self._run_vision_llm(payload, context_hint=context_hint)
            asset.description = desc or None
            asset.vision_model = self.vision_model_version
            return

        # route == "ocr_plus_vision": ground Vision LLM with exact OCR text when available.
        ocr_res = pre_ocr if pre_ocr is not None else self._run_ocr(payload)
        ocr_hint = ocr_res.text if (ocr_res is not None and ocr_res.text) else None
        if ocr_res is not None:
            asset.ocr_text = ocr_res.text or None
            asset.ocr_confidence = ocr_res.mean_confidence
        desc = self._run_vision_llm(payload, context_hint=context_hint, ocr_hint=ocr_hint)
        if desc:
            asset.description = desc
            ocr_ver = (
                ocr_res.engine_version
                if ocr_res and ocr_res.engine_version
                else (self.ocr_backend.version if self.ocr_backend else "no_ocr")
            )
            asset.vision_model = f"{ocr_ver}+{self.vision_model_version}"
        elif ocr_hint:
            asset.description = ocr_hint
            asset.vision_model = (
                ocr_res.engine_version if ocr_res and ocr_res.engine_version else "ocr"
            )

    def analyze(self, asset: ImageAsset, context_hint: str = "") -> ImageAsset:
        """Populate ``description`` / ``ocr_text`` on an ``ImageAsset`` using cache when available."""
        path = Path(asset.image_path)
        if not path.exists() or self.ocr_engine == "none":
            return asset

        raw_bytes = path.read_bytes()
        version_tag = self._cache_version_tag()
        cache_key = make_image_cache_key(raw_bytes, version_tag)
        if self.cache is not None and (cached_desc := self.cache.get(cache_key)) is not None:
            asset.description = cached_desc
            asset.vision_model = version_tag
            self._record_route("cache_hit")
            return asset

        try:
            payload = self._prepare_payload(raw_bytes)
            if self.ocr_engine == "hybrid":
                self._analyze_hybrid(asset, raw_bytes, payload, context_hint)
            elif self.ocr_engine == "paddleocr":
                ocr_res = self._run_ocr(payload)
                if ocr_res is not None:
                    asset.ocr_text = ocr_res.text
                    asset.ocr_confidence = ocr_res.mean_confidence
                    asset.description = ocr_res.text or None
                    asset.vision_model = ocr_res.engine_version or "paddleocr"
                    asset.routing_decision = "ocr"
                    self._record_route("ocr")
            elif self.ocr_engine == "azure_vision" and self.vision_llm is not None:
                desc = self._run_vision_llm(payload, context_hint=context_hint)
                asset.description = desc or None
                asset.vision_model = self.vision_model_version
                asset.routing_decision = "vision"
                self._record_route("vision")
            else:
                return asset

            if self.cache is not None and asset.description:
                self.cache.set(cache_key, asset.description, asset.vision_model or version_tag)
        except ImportError:
            raise
        except Exception as exc:
            logger.warning("Image analysis failed for %s: %s", asset.image_path, exc)

        return asset
