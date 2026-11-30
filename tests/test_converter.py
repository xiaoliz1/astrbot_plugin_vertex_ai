from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from astrbot_plugin_vertex_ai.model_catalog import ModelCatalog
from astrbot_plugin_vertex_ai.transport.converter import (
    astrbot_tools_to_vertex,
    build_generate_content_request,
    build_vertex_contents,
    encode_thought_signatures,
)


class _DummyToolSet:
    def openai_schema(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Query weather for a city",
                    "parameters": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "city": {"type": ["string", "null"], "description": "City name"},
                            "days": {"type": "integer", "default": 1},
                        },
                        "required": ["city"],
                    },
                },
            }
        ]


class TestConverter(unittest.TestCase):
    def test_system_prompt_and_role_merging(self) -> None:
        sys_inst, contents = build_vertex_contents(
            system_prompt="You are a helpful bot.",
            contexts=[
                {"role": "system", "content": "Always answer in Chinese."},
                {"role": "user", "content": "Hi"},
                {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "I am good!"},
            ],
            prompt="What is 1+1?",
        )
        self.assertIn("You are a helpful bot.", sys_inst)
        self.assertIn("Always answer in Chinese.", sys_inst)
        self.assertEqual([c["role"] for c in contents], ["user", "model", "user"])
        self.assertEqual(len(contents[0]["parts"]), 2)
        self.assertEqual(contents[-1]["parts"][0]["text"], "What is 1+1?")

    def test_tool_calls_and_thought_signature_roundtrip(self) -> None:
        sig_payload = encode_thought_signatures(["sig_abc_123"])
        self.assertIsNotNone(sig_payload)
        _, contents = build_vertex_contents(
            contexts=[
                {"role": "user", "content": "Weather in Tokyo?"},
                {
                    "role": "assistant",
                    "content": [{"type": "think", "encrypted": sig_payload}],
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": json.dumps({"city": "Tokyo"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": json.dumps({"temp_c": 22}),
                },
            ]
        )
        self.assertEqual(len(contents), 3)
        model_part = contents[1]["parts"][0]
        self.assertEqual(model_part["functionCall"]["name"], "get_weather")
        self.assertEqual(model_part["thoughtSignature"], "sig_abc_123")
        tool_resp = contents[2]["parts"][0]["functionResponse"]
        self.assertEqual(tool_resp["name"], "get_weather")
        self.assertEqual(tool_resp["response"], {"temp_c": 22})

    def test_tool_schema_sanitization_and_request_building(self) -> None:
        decls = astrbot_tools_to_vertex(_DummyToolSet())
        self.assertEqual(len(decls), 1)
        params = decls[0]["parameters"]
        self.assertNotIn("$schema", params)
        self.assertNotIn("additionalProperties", params)
        self.assertEqual(params["type"], "OBJECT")
        self.assertTrue(params["properties"]["city"]["nullable"])
        self.assertEqual(params["properties"]["city"]["type"], "STRING")

        catalog = ModelCatalog()
        req = build_generate_content_request(
            model_info=catalog.get("gemini-2.5-flash"),
            system_instruction="Be concise",
            contents=[{"role": "user", "parts": [{"text": "Hello"}]}],
            function_declarations=decls,
            tool_choice="required",
            thinking_mode="low",
            enable_google_search=True,  # should be skipped when function_declarations present
            safety_threshold="BLOCK_NONE",
        )
        self.assertEqual(req["toolConfig"]["functionCallingConfig"]["mode"], "ANY")
        self.assertEqual(len(req["tools"]), 1)
        self.assertIn("functionDeclarations", req["tools"][0])
        self.assertEqual(req["generationConfig"]["thinkingConfig"]["thinkingBudget"], 1024)
        self.assertFalse(req["generationConfig"]["thinkingConfig"]["includeThoughts"])
        self.assertEqual(len(req["safetySettings"]), 5)

    def test_local_image_inlining_and_deduplication(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            img_path.write_bytes(png_bytes)
            _, contents = build_vertex_contents(
                contexts=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": str(img_path)}},
                        ],
                    }
                ],
                image_urls=[str(img_path)],
            )
            inline_parts = [
                p for c in contents for p in c["parts"] if "inlineData" in p
            ]
            # Deduplicated to 1 copy
            self.assertEqual(len(inline_parts), 1)
            self.assertEqual(inline_parts[0]["inlineData"]["mimeType"], "image/png")
            self.assertEqual(
                base64.b64decode(inline_parts[0]["inlineData"]["data"]),
                png_bytes,
            )

    def test_trailing_and_leading_model_turns_are_normalized(self) -> None:
        _, contents = build_vertex_contents(
            contexts=[
                {"role": "assistant", "content": "orphan leading reply"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "trailing reply"},
            ],
            prompt="",
        )
        self.assertEqual(contents[0]["role"], "user")
        self.assertEqual(contents[-1]["role"], "user")

    def test_trailing_orphan_function_call_model_turn_is_dropped(self) -> None:
        _, contents = build_vertex_contents(
            contexts=[
                {"role": "user", "content": "search google"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_orphan",
                            "type": "function",
                            "function": {"name": "web_search", "arguments": "{}"},
                        }
                    ],
                },
            ],
            prompt="",
        )
        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[-1]["role"], "user")
        self.assertEqual(contents[-1]["parts"][0]["text"], "search google")


if __name__ == "__main__":
    unittest.main()
