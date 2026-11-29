"""SQLite storage backend for Vertex AI local token usage."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .models import UsageRecord

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS vertex_usage_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    day TEXT NOT NULL,
    model TEXT NOT NULL,
    auth_mode TEXT NOT NULL,
    session_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    input_tokens INTEGER,
    cached_input_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_tokens INTEGER,
    total_tokens INTEGER
);
CREATE INDEX IF NOT EXISTS idx_vertex_usage_day ON vertex_usage_turns(day);
CREATE INDEX IF NOT EXISTS idx_vertex_usage_ts ON vertex_usage_turns(ts DESC);
"""


class UsageStorage:
    """Synchronous SQLite repository (called via asyncio.to_thread from UsageService)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def insert(self, record: UsageRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vertex_usage_turns (
                    ts, day, model, auth_mode, session_hash, status, latency_ms,
                    input_tokens, cached_input_tokens, output_tokens, reasoning_tokens, total_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.ts,
                    record.day,
                    record.model,
                    record.auth_mode,
                    record.session_hash,
                    record.status,
                    record.latency_ms,
                    record.input_tokens,
                    record.cached_input_tokens,
                    record.output_tokens,
                    record.reasoning_tokens,
                    record.total_tokens,
                ),
            )

    def aggregate_window(self, start_day: str, end_day: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS requests,
                    SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_requests,
                    SUM(input_tokens) AS input_tokens,
                    SUM(cached_input_tokens) AS cached_input_tokens,
                    SUM(output_tokens) AS output_tokens,
                    SUM(reasoning_tokens) AS reasoning_tokens,
                    SUM(total_tokens) AS total_tokens,
                    AVG(latency_ms) AS avg_latency_ms
                FROM vertex_usage_turns
                WHERE day >= ? AND day <= ?
                """,
                (start_day, end_day),
            ).fetchone()
        if row is None:
            return {
                "requests": 0,
                "ok_requests": 0,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "avg_latency_ms": 0,
            }
        input_t = row["input_tokens"] or 0
        cached_t = row["cached_input_tokens"] or 0
        return {
            "requests": int(row["requests"] or 0),
            "ok_requests": int(row["ok_requests"] or 0),
            "input_tokens": int(input_t),
            "cached_input_tokens": int(cached_t),
            "output_tokens": int(row["output_tokens"] or 0),
            "reasoning_tokens": int(row["reasoning_tokens"] or 0),
            "total_tokens": int(row["total_tokens"] or 0),
            "avg_latency_ms": int(round(row["avg_latency_ms"] or 0)),
            "cache_ratio": round(cached_t / input_t, 4) if input_t > 0 else 0.0,
        }

    def daily_series(self, start_day: str, end_day: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    day,
                    COUNT(*) AS requests,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(cached_input_tokens), 0) AS cached_input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM vertex_usage_turns
                WHERE day >= ? AND day <= ?
                GROUP BY day
                ORDER BY day ASC
                """,
                (start_day, end_day),
            ).fetchall()
        return [dict(row) for row in rows]

    def by_model(self, start_day: str, end_day: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    model,
                    COUNT(*) AS requests,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(cached_input_tokens), 0) AS cached_input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM vertex_usage_turns
                WHERE day >= ? AND day <= ?
                GROUP BY model
                ORDER BY total_tokens DESC, requests DESC
                """,
                (start_day, end_day),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_turns(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    ts, day, model, auth_mode, session_hash, status, latency_ms,
                    input_tokens, cached_input_tokens, output_tokens, reasoning_tokens, total_tokens
                FROM vertex_usage_turns
                ORDER BY ts DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def prune_older_than(self, cutoff_day: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM vertex_usage_turns WHERE day < ?", (cutoff_day,))
            return int(cur.rowcount or 0)

    def reset(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM vertex_usage_turns")
            return int(cur.rowcount or 0)
