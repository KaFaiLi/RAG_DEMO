"""Automatic per-image OCR vs. Vision LLM routing powered by LangChain Decision Models.

Supports:
- Azure OpenAI Decisions API (``AzureAIOpenAIApiDecisionsClassifier`` via ``langchain-azure-ai``)
- OpenAI Decisions API (``OpenAIClassifier`` via ``langchain-openai``)
- Offline ``HeuristicDecider`` fallback using layout/OCR signals
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Literal, Protocol

from langchain_core.decisions import BaseDecisionModel
from langchain_core.decisions.types import Choice, Noul, Question
from langchain_core.messages import HumanMessage
from PIL import Image
from pydantic import BaseModel

from src.config import AppConfig
from src.preprocessing.ocr_backends import OCRResult
from src.schemas import ImageAsset

logger = logging.getLogger(__name__)

RouteName = Literal["ocr", "vision", "ocr_plus_vision", "skip_decorative"]
FallbackRouteName = Literal["ocr", "vision", "ocr_plus_vision"]

_VALID_ROUTES: set[str] = {"ocr", "vision", "ocr_plus_vision", "skip_decorative"}

_ROUTING_QUESTIONS: dict[str, Question] = {
    "route": Choice(
        instructions=(
            "Select the best extraction pipeline for this image from a corporate or "
            "operational document."
        ),
        criteria={
            "ocr": (
                "Clean text-dominant scan, contract, memo, or simple receipt where "
                "standard character-level OCR is sufficient."
            ),
            "vision": (
                "Physical proof-of-inventory photo, warehouse/equipment scene, diagram, "
                "or chart with minimal text where a Vision LLM is needed."
            ),
            "ocr_plus_vision": (
                "Structured financial table, ERP/UI screenshot, dashboard, or physical "
                "photo containing critical serial numbers, SKUs, or dense figures that "
                "benefit from both exact OCR and Vision LLM understanding."
            ),
            "skip_decorative": (
                "Purely decorative logo, icon, divider, or stock image with no "
                "business or financial data."
            ),
        },
    ),
    "image_category": Choice(
        instructions="Classify the primary visual category of this image.",
        criteria={
            "text_scan": "Scanned prose page, letter, contract, or memo.",
            "table": "Financial statement or structured data table.",
            "screenshot": "Application, ERP, email, or dashboard UI screenshot.",
            "chart": "Bar, line, pie chart, or business diagram.",
            "inventory_photo": "Photo of physical goods, shelves, equipment, or delivery proof.",
            "decorative": "Logo, icon, banner, or decorative graphic.",
        },
    ),
    "needs_exact_ocr": Noul(
        instructions=(
            "Does this image contain dense numbers, serial numbers, SKUs, or fine text "
            "where exact character-level OCR transcription is important?"
        )
    ),
}


class RouteDecision(BaseModel):
    """Structured routing decision for a single ``ImageAsset``."""

    route: RouteName
    image_category: str = "unknown"
    confidence: float = 1.0
    needs_exact_ocr: float = 0.0
    reason: str = ""


class RouteDecider(Protocol):
    """Protocol implemented by all image routing deciders."""

    @property
    def version(self) -> str:
        """Stable version identifier included in cache keys."""
        ...

    def decide(
        self,
        image_bytes: bytes,
        asset: ImageAsset,
        context_hint: str = "",
        ocr_result: OCRResult | None = None,
    ) -> RouteDecision:
        """Choose the extraction route for ``asset``."""
        ...


def _make_thumbnail_data_url(image_bytes: bytes, max_side: int = 512) -> str:
    """Create a compact PNG data URL for low-latency decision classification."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            if max(rgb.size) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", optimize=True)
            payload = buf.getvalue()
    except Exception:
        payload = image_bytes
    b64 = base64.b64encode(payload).decode("ascii")
    return f"data:image/png;base64,{b64}"


class LangChainDecisionsRouter:
    """Route images using a LangChain ``BaseDecisionModel`` (Azure Decisions API / OpenAI)."""

    def __init__(
        self,
        decision_model: BaseDecisionModel,
        version_label: str = "langchain_decisions",
        min_confidence: float = 0.75,
        fallback_route: FallbackRouteName = "vision",
        thumbnail_max_side: int = 512,
    ) -> None:
        self.decision_model = decision_model
        self._version_label = version_label
        self.min_confidence = min_confidence
        self.fallback_route = fallback_route
        self.thumbnail_max_side = thumbnail_max_side

    @property
    def version(self) -> str:
        return self._version_label

    def decide(
        self,
        image_bytes: bytes,
        asset: ImageAsset,
        context_hint: str = "",
        ocr_result: OCRResult | None = None,
    ) -> RouteDecision:
        data_url = _make_thumbnail_data_url(image_bytes, max_side=self.thumbnail_max_side)
        meta_lines = [
            f"Source location: {asset.source_location or 'unknown'}",
            f"Dimensions: {asset.width}x{asset.height}px",
            f"Table grid lines detected: {asset.table_detected}",
        ]
        if context_hint:
            meta_lines.append(f"Document context: {context_hint}")

        state = HumanMessage(
            content=[
                {"type": "text", "text": "\n".join(meta_lines)},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        )

        try:
            response = self.decision_model.invoke({"state": state, "questions": _ROUTING_QUESTIONS})
            route_ans = response.choices.get("route")
            cat_ans = response.choices.get("image_category")
            exact_ans = response.nouls.get("needs_exact_ocr")

            raw_route = route_ans.choice if route_ans is not None else self.fallback_route
            route: RouteName = (
                raw_route if raw_route in _VALID_ROUTES else self.fallback_route  # type: ignore[assignment]
            )
            confidence = (
                float(route_ans.confidence)
                if route_ans is not None and route_ans.confidence is not None
                else 1.0
            )
            category = cat_ans.choice if cat_ans is not None else "unknown"
            needs_exact = float(exact_ans.noul) if exact_ans is not None else 0.0
            reason = f"decisions:{category}"

            # Confidence-aware safeguard: escalate uncertain OCR-only decisions.
            if route == "ocr" and confidence < self.min_confidence:
                route = "ocr_plus_vision"
                reason = f"escalated_low_conf({confidence:.2f}<{self.min_confidence:.2f})"
            elif (
                route == "ocr"
                and category in {"table", "screenshot", "inventory_photo"}
                and needs_exact >= 0.70
            ):
                route = "ocr_plus_vision"
                reason = f"escalated_structured({category})"

            return RouteDecision(
                route=route,
                image_category=category,
                confidence=round(confidence, 4),
                needs_exact_ocr=round(needs_exact, 4),
                reason=reason,
            )
        except Exception as exc:
            logger.warning(
                "Decision model failed for %s (%s); using fallback route '%s'",
                asset.image_id,
                exc,
                self.fallback_route,
            )
            return RouteDecision(
                route=self.fallback_route,
                image_category="unknown",
                confidence=0.0,
                needs_exact_ocr=0.0,
                reason=f"fallback:{type(exc).__name__}",
            )


class HeuristicDecider:
    """Offline zero-cost decider using ``table_detected`` and OCR confidence/density."""

    def __init__(
        self,
        min_ocr_chars: int = 40,
        min_ocr_confidence: float = 0.85,
        min_text_area_ratio: float = 0.08,
    ) -> None:
        self.min_ocr_chars = min_ocr_chars
        self.min_ocr_confidence = min_ocr_confidence
        self.min_text_area_ratio = min_text_area_ratio

    @property
    def version(self) -> str:
        return "heuristic-v1"

    def decide(
        self,
        image_bytes: bytes,
        asset: ImageAsset,
        context_hint: str = "",
        ocr_result: OCRResult | None = None,
    ) -> RouteDecision:
        if asset.table_detected:
            return RouteDecision(
                route="ocr_plus_vision",
                image_category="table",
                confidence=1.0,
                needs_exact_ocr=1.0,
                reason="heuristic:table_detected",
            )

        if ocr_result is None:
            return RouteDecision(
                route="vision",
                image_category="unknown",
                confidence=0.5,
                reason="heuristic:no_ocr_result",
            )

        text_len = len(ocr_result.text.strip())
        if text_len < self.min_ocr_chars:
            return RouteDecision(
                route="vision",
                image_category="inventory_photo",
                confidence=0.85,
                needs_exact_ocr=0.2,
                reason=f"heuristic:low_text({text_len}<{self.min_ocr_chars})",
            )

        if (
            ocr_result.mean_confidence is not None
            and ocr_result.mean_confidence < self.min_ocr_confidence
        ):
            return RouteDecision(
                route="ocr_plus_vision",
                image_category="screenshot",
                confidence=ocr_result.mean_confidence,
                needs_exact_ocr=0.8,
                reason=(
                    f"heuristic:low_ocr_conf("
                    f"{ocr_result.mean_confidence:.2f}<{self.min_ocr_confidence:.2f})"
                ),
            )

        if (
            ocr_result.text_area_ratio is not None
            and ocr_result.text_area_ratio < self.min_text_area_ratio
        ):
            return RouteDecision(
                route="ocr_plus_vision",
                image_category="inventory_photo",
                confidence=0.8,
                needs_exact_ocr=0.7,
                reason=(
                    f"heuristic:low_text_area("
                    f"{ocr_result.text_area_ratio:.2f}<{self.min_text_area_ratio:.2f})"
                ),
            )

        return RouteDecision(
            route="ocr",
            image_category="text_scan",
            confidence=ocr_result.mean_confidence or 0.9,
            needs_exact_ocr=0.9,
            reason="heuristic:clean_text_scan",
        )


def create_route_decider(
    config: AppConfig,
    decision_model: BaseDecisionModel | None = None,
    decider_version: str = "",
) -> RouteDecider:
    """Create the configured ``RouteDecider``."""
    prep = config.preprocessing
    if prep.routing_decider == "heuristic" or decision_model is None:
        return HeuristicDecider(
            min_ocr_chars=prep.hybrid_min_ocr_chars,
            min_ocr_confidence=prep.hybrid_min_ocr_confidence,
            min_text_area_ratio=prep.hybrid_min_text_area_ratio,
        )

    return LangChainDecisionsRouter(
        decision_model=decision_model,
        version_label=decider_version or prep.routing_decider,
        min_confidence=prep.decision_min_confidence,
        fallback_route=prep.decision_fallback_route,
    )
