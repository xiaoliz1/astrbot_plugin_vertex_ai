from __future__ import annotations

import asyncio
import sys
import unittest
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from astrbot_plugin_vertex_ai.agent_provider import (
    _astrbot_token_usage,
    _collect_provider_response,
    _normalize_request_inputs,
    _stream_provider_responses,
)


async def _fake_text_events() -> AsyncGenerator[dict[str, Any], None]:
    yield {"kind": "delta", "text": "你好"}
    yield {"kind": "delta", "text": "，世界"}
    yield {
        "kind": "final",
        "text": "你好，世界",
        "usage": {
            "input_tokens": 100,
            "cached_input_tokens": 25,
            "output_tokens": 20,
            "total_tokens": 120,
        },
    }


async def _fake_tool_events() -> AsyncGenerator[dict[str, Any], None]:
    yield {
        "kind": "tool_call",
        "tool_calls": [
            {"call_id": "vertex_call_1", "name": "get_time", "arguments": {"tz": "UTC"}}
        ],
        "reasoning_signature": '{"type":"vertex_thought_signatures","signatures":["s1"]}',
        "usage": {"input_tokens": 50, "cached_input_tokens": 0, "output_tokens": 10},
    }


class TestAgentProvider(unittest.TestCase):
    def test_normalize_request_inputs_deduplicates_latest_user_prompt(self) -> None:
        prompt, contexts = _normalize_request_inputs(
            prompt="hello",
            contexts=[
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "hello"},
            ],
        )
        self.assertEqual(prompt, "hello")
        self.assertEqual(len(contexts), 2)

    def test_stream_provider_responses_emits_chunks_and_terminal(self) -> None:
        async def _run() -> list[Any]:
            return [r async for r in _stream_provider_responses(_fake_text_events())]

        responses = asyncio.run(_run())
        self.assertEqual(len(responses), 3)
        self.assertTrue(responses[0].is_chunk)
        self.assertEqual(responses[0].completion_text, "你好")
        self.assertFalse(responses[-1].is_chunk)
        self.assertEqual(responses[-1].completion_text, "你好，世界")
        self.assertEqual(responses[-1].usage.input_other, 75)
        self.assertEqual(responses[-1].usage.input_cached, 25)
        self.assertEqual(responses[-1].usage.output, 20)

    def test_collect_provider_response_preserves_tool_calls(self) -> None:
        resp = asyncio.run(_collect_provider_response(_fake_tool_events()))
        self.assertEqual(resp.role, "tool")
        self.assertEqual(resp.tools_call_name, ["get_time"])
        self.assertEqual(resp.tools_call_args, [{"tz": "UTC"}])
        self.assertEqual(resp.tools_call_ids, ["vertex_call_1"])
        self.assertIn("vertex_thought_signatures", resp.reasoning_signature or "")

    def test_token_usage_mapping(self) -> None:
        u = _astrbot_token_usage({"input_tokens": 80, "cached_input_tokens": 30, "output_tokens": 12})
        self.assertIsNotNone(u)
        assert u is not None
        self.assertEqual(u.input_other, 50)
        self.assertEqual(u.input_cached, 30)
        self.assertEqual(u.output, 12)


if __name__ == "__main__":
    unittest.main()
