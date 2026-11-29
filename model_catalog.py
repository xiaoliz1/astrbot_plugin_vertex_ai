"""Vertex AI Gemini model catalog and thinking configuration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VertexModelInfo:
    """Metadata for a Vertex AI Gemini model."""

    id: str
    display_name: str
    max_context_tokens: int = 1_048_576
    max_output_tokens: int = 65_536
    supports_thinking_level: bool = False
    supports_thinking_budget: bool = True
    supports_google_search: bool = True
    modalities: tuple[str, ...] = ("text", "image", "audio", "tool_use")


DEFAULT_VERTEX_MODELS: tuple[VertexModelInfo, ...] = (
    VertexModelInfo(
        id="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        max_context_tokens=1_048_576,
        max_output_tokens=65_536,
        supports_thinking_level=True,
        supports_thinking_budget=False,
    ),
    VertexModelInfo(
        id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        max_context_tokens=1_048_576,
        max_output_tokens=65_536,
        supports_thinking_level=True,
        supports_thinking_budget=False,
    ),
    VertexModelInfo(
        id="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        max_context_tokens=1_048_576,
        max_output_tokens=65_536,
        supports_thinking_level=True,
        supports_thinking_budget=False,
    ),
    VertexModelInfo(
        id="gemini-4-neon",
        display_name="Gemini 4 Neon",
        max_context_tokens=1_048_576,
        max_output_tokens=65_536,
        supports_thinking_level=True,
        supports_thinking_budget=False,
    ),
    VertexModelInfo(
        id="gemini-4-argon",
        display_name="Gemini 4 Argon",
        max_context_tokens=1_048_576,
        max_output_tokens=65_536,
        supports_thinking_level=True,
        supports_thinking_budget=False,
    ),
    VertexModelInfo(
        id="gemini-2.5-flash",
        display_name="Gemini 2.5 Flash (Legacy)",
        max_context_tokens=1_048_576,
        max_output_tokens=65_536,
        supports_thinking_level=False,
        supports_thinking_budget=True,
    ),
    VertexModelInfo(
        id="gemini-2.5-pro",
        display_name="Gemini 2.5 Pro (Legacy)",
        max_context_tokens=1_048_576,
        max_output_tokens=65_536,
        supports_thinking_level=False,
        supports_thinking_budget=True,
    ),
)


class ModelCatalog:
    """Maintains built-in and user-configured Vertex AI model metadata."""

    def __init__(self, extra_models: list[str] | None = None) -> None:
        self._models: dict[str, VertexModelInfo] = {
            item.id: item for item in DEFAULT_VERTEX_MODELS
        }
        for model_id in extra_models or []:
            self.register_custom(model_id)

    def register_custom(self, model_id: str) -> VertexModelInfo:
        normalized = normalize_model_id(model_id)
        if normalized not in self._models:
            is_v3_plus = normalized.startswith(("gemini-3", "gemini-4"))
            self._models[normalized] = VertexModelInfo(
                id=normalized,
                display_name=normalized,
                supports_thinking_level=is_v3_plus,
                supports_thinking_budget=not is_v3_plus and "2.5" in normalized,
            )
        return self._models[normalized]

    def get(self, model_id: str) -> VertexModelInfo:
        normalized = normalize_model_id(model_id)
        return self._models.get(normalized) or self.register_custom(normalized)

    def list_models(self) -> list[VertexModelInfo]:
        return list(self._models.values())


def normalize_model_id(model_id: str) -> str:
    """Strip optional Vertex AI publisher/model path prefixes."""

    value = (model_id or "").strip()
    if not value:
        return "gemini-2.5-flash"
    if "/models/" in value:
        value = value.rsplit("/models/", 1)[-1]
    elif value.startswith("models/"):
        value = value[len("models/") :]
    return value.strip() or "gemini-2.5-flash"


def build_thinking_config(
    model_info: VertexModelInfo,
    *,
    thinking_mode: str = "auto",
    thinking_budget: int = -1,
) -> dict[str, Any] | None:
    """Build Vertex AI ``generationConfig.thinkingConfig`` for the target model.

    Always keeps ``includeThoughts`` disabled so hidden chain-of-thought is not
    leaked into end-user chat responses.
    """

    mode = (thinking_mode or "auto").strip().lower()

    if model_info.supports_thinking_level:
        level_map = {
            "off": "MINIMAL",
            "low": "LOW",
            "medium": "MEDIUM",
            "high": "HIGH",
        }
        if mode == "auto":
            return None
        level = level_map.get(mode)
        if not level:
            return None
        return {"thinkingLevel": level, "includeThoughts": False}

    if model_info.supports_thinking_budget:
        if isinstance(thinking_budget, int) and thinking_budget >= 0:
            return {"thinkingBudget": thinking_budget, "includeThoughts": False}
        if mode == "auto":
            return None
        budget_map = {
            "off": 0,
            "low": 1024,
            "medium": 8192,
            "high": 24576,
        }
        budget = budget_map.get(mode)
        if budget is None:
            return None
        # Gemini 2.5 Pro cannot disable thinking completely (budget=0 fails).
        if budget == 0 and "pro" in model_info.id.lower():
            budget = 128
        return {"thinkingBudget": budget, "includeThoughts": False}

    return None
