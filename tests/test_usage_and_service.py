from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from astrbot_plugin_vertex_ai.usage.service import UsageService
from astrbot_plugin_vertex_ai.vertex_service import VertexAIService


class TestUsageAndService(unittest.TestCase):
    def test_usage_record_and_summary(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                svc = UsageService(Path(tmp) / "usage.db")
                await svc.record_turn(
                    model="gemini-2.5-flash",
                    auth_mode="express_api_key",
                    session_key="group:12345",
                    status="ok",
                    latency_ms=420,
                    usage={
                        "input_tokens": 200,
                        "cached_input_tokens": 50,
                        "output_tokens": 60,
                        "reasoning_tokens": 10,
                        "total_tokens": 260,
                    },
                )
                summary = await svc.summary(30)
                self.assertEqual(summary["today"]["requests"], 1)
                self.assertEqual(summary["today"]["total_tokens"], 260)
                self.assertAlmostEqual(summary["today"]["cache_ratio"], 0.25)

                by_model = await svc.by_model(30)
                self.assertEqual(len(by_model), 1)
                self.assertEqual(by_model[0]["model"], "gemini-2.5-flash")

                turns = await svc.recent_turns(5)
                self.assertEqual(len(turns), 1)
                # Ensure session key is hashed, not stored in plaintext
                self.assertNotEqual(turns[0]["session_hash"], "group:12345")

                deleted = await svc.reset()
                self.assertEqual(deleted, 1)

        asyncio.run(_run())

    def test_vertex_service_status_does_not_leak_api_key(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                secret_key = "AQ.Ab8RN6SuperSecretApiKeyDoNotLeak"
                service = VertexAIService(
                    Path(tmp),
                    {
                        "auth_mode": "express_api_key",
                        "api_key": secret_key,
                        "default_model": "gemini-2.5-pro",
                    },
                )
                await service.initialize()
                st = await service.status()
                self.assertTrue(st["auth"]["configured"])
                self.assertNotIn(secret_key, str(st))
                await service.close()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
