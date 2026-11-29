"""Async usage tracking service with timezone-aware daily windows."""

from __future__ import annotations

import asyncio
import hashlib
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .models import UsageRecord
from .storage import UsageStorage

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]


def _resolve_tz(tz_name: str) -> Any:
    if ZoneInfo is not None:
        try:
            return ZoneInfo(tz_name)
        except Exception:
            pass
    # Fallback to UTC+8 when tzdata is not installed on Windows
    if tz_name in {"Asia/Shanghai", "Asia/Chongqing", "Asia/Hong_Kong", "Asia/Taipei"}:
        return timezone(timedelta(hours=8))
    return timezone.utc


class UsageService:
    """Records and summarizes server-reported Vertex AI token usage."""

    def __init__(
        self,
        db_path: Path,
        *,
        timezone_name: str = "Asia/Shanghai",
        retention_days: int = 365,
    ) -> None:
        self.storage = UsageStorage(db_path)
        self.timezone_name = timezone_name or "Asia/Shanghai"
        self.retention_days = max(0, int(retention_days))
        self._last_prune_day: str | None = None

    def update_config(self, *, timezone_name: str, retention_days: int) -> None:
        self.timezone_name = timezone_name or "Asia/Shanghai"
        self.retention_days = max(0, int(retention_days))

    def _today(self) -> datetime:
        return datetime.now(_resolve_tz(self.timezone_name))

    @staticmethod
    def _hash_session(session_key: str) -> str:
        return hashlib.sha256((session_key or "unknown").encode("utf-8")).hexdigest()[:12]

    async def record_turn(
        self,
        *,
        model: str,
        auth_mode: str,
        session_key: str,
        status: str,
        latency_ms: int,
        usage: dict[str, int | None] | None,
    ) -> None:
        now = self._today()
        day = now.strftime("%Y-%m-%d")
        usage_dict = usage or {}
        record = UsageRecord(
            ts=time.time(),
            day=day,
            model=model,
            auth_mode=auth_mode,
            session_hash=self._hash_session(session_key),
            status=status,
            latency_ms=max(0, int(latency_ms)),
            input_tokens=usage_dict.get("input_tokens"),
            cached_input_tokens=usage_dict.get("cached_input_tokens"),
            output_tokens=usage_dict.get("output_tokens"),
            reasoning_tokens=usage_dict.get("reasoning_tokens"),
            total_tokens=usage_dict.get("total_tokens"),
        )
        await asyncio.to_thread(self.storage.insert, record)
        if self.retention_days > 0 and self._last_prune_day != day:
            self._last_prune_day = day
            cutoff = (now - timedelta(days=self.retention_days)).strftime("%Y-%m-%d")
            await asyncio.to_thread(self.storage.prune_older_than, cutoff)

    async def summary(self, days: int = 30) -> dict[str, Any]:
        days = max(1, min(3660, int(days)))
        now = self._today()
        end_day = now.strftime("%Y-%m-%d")
        start_day = (now - timedelta(days=days - 1)).strftime("%Y-%m-%d")
        today_agg = await asyncio.to_thread(self.storage.aggregate_window, end_day, end_day)
        window_agg = await asyncio.to_thread(self.storage.aggregate_window, start_day, end_day)
        return {
            "timezone": self.timezone_name,
            "days": days,
            "startDate": start_day,
            "endDate": end_day,
            "today": today_agg,
            "window": window_agg,
        }

    async def daily(self, days: int = 30) -> list[dict[str, Any]]:
        days = max(1, min(3660, int(days)))
        now = self._today()
        end_day = now.strftime("%Y-%m-%d")
        start_day = (now - timedelta(days=days - 1)).strftime("%Y-%m-%d")
        return await asyncio.to_thread(self.storage.daily_series, start_day, end_day)

    async def by_model(self, days: int = 30) -> list[dict[str, Any]]:
        days = max(1, min(3660, int(days)))
        now = self._today()
        end_day = now.strftime("%Y-%m-%d")
        start_day = (now - timedelta(days=days - 1)).strftime("%Y-%m-%d")
        return await asyncio.to_thread(self.storage.by_model, start_day, end_day)

    async def recent_turns(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(200, int(limit)))
        return await asyncio.to_thread(self.storage.recent_turns, limit)

    async def reset(self) -> int:
        return await asyncio.to_thread(self.storage.reset)
