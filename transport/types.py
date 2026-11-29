"""Typed data structures for Vertex AI requests, responses, and usage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class VertexUsage:
    """Server-reported Vertex AI token usage from ``usageMetadata``."""

    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def from_metadata(cls, value: Any) -> VertexUsage | None:
        if not isinstance(value, dict):
            return None

        def _int(name: str) -> int | None:
            item = value.get(name)
            return item if isinstance(item, int) and not isinstance(item, bool) and item >= 0 else None

        prompt_tokens = _int("promptTokenCount")
        cached_tokens = _int("cachedContentTokenCount")
        candidates_tokens = _int("candidatesTokenCount")
        thoughts_tokens = _int("thoughtsTokenCount")
        total_tokens = _int("totalTokenCount")

        if all(
            item is None
            for item in (
                prompt_tokens,
                cached_tokens,
                candidates_tokens,
                thoughts_tokens,
                total_tokens,
            )
        ):
            return None

        # Vertex AI reports candidatesTokenCount separately from thoughtsTokenCount.
        output_total = candidates_tokens
        if output_total is not None and thoughts_tokens is not None:
            output_total = candidates_tokens + thoughts_tokens
        elif output_total is None and thoughts_tokens is not None:
            output_total = thoughts_tokens

        return cls(
            input_tokens=prompt_tokens,
            cached_input_tokens=cached_tokens or 0,
            output_tokens=output_total,
            reasoning_tokens=thoughts_tokens or 0,
            total_tokens=total_tokens,
        )

    def to_dict(self) -> dict[str, int | None]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class VertexToolCall:
    """One structured function call returned by Vertex AI Gemini."""

    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    thought_signature: str | None = None


@dataclass
class VertexResponse:
    """Accumulated state for a single Vertex AI generateContent / SSE turn."""

    text: str = ""
    tool_calls: list[VertexToolCall] = field(default_factory=list)
    thought_signatures: list[str] = field(default_factory=list)
    finish_reason: str | None = None
    usage: VertexUsage | None = None
    grounding_urls: list[str] = field(default_factory=list)
