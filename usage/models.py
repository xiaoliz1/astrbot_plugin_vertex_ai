"""Data models for local Vertex AI token usage tracking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UsageRecord:
    """One recorded Vertex AI turn with server-reported token counts."""

    ts: float
    day: str
    model: str
    auth_mode: str
    session_hash: str
    status: str
    latency_ms: int
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
