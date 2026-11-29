from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from astrbot_plugin_vertex_ai.transport.auth import VertexAuthConfig, VertexAuthenticator
from astrbot_plugin_vertex_ai.transport.client import parse_vertex_chunk
from astrbot_plugin_vertex_ai.transport.types import VertexResponse
from astrbot_plugin_vertex_ai.vertex_errors import VertexAuthError, redact_secrets, safe_error


class TestTransportAndAuth(unittest.TestCase):
    def test_express_mode_endpoint_url(self) -> None:
        auth = VertexAuthenticator(
            VertexAuthConfig(auth_mode="express_api_key", api_key="AQ.Ab8RN6TESTKEY1234567890")
        )
        url = auth.build_endpoint_url("gemini-2.5-flash", stream=True)
        self.assertEqual(
            url,
            "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
        )

    def test_standard_global_and_regional_endpoint_urls(self) -> None:
        auth_global = VertexAuthenticator(
            VertexAuthConfig(auth_mode="adc", project_id="demo-proj", location="global")
        )
        self.assertEqual(
            auth_global.build_endpoint_url("gemini-3-flash-preview", stream=False),
            "https://aiplatform.googleapis.com/v1/projects/demo-proj/locations/global/publishers/google/models/gemini-3-flash-preview:generateContent",
        )

        auth_regional = VertexAuthenticator(
            VertexAuthConfig(auth_mode="adc", project_id="demo-proj", location="us-central1")
        )
        self.assertEqual(
            auth_regional.build_endpoint_url("gemini-2.5-pro", stream=True),
            "https://us-central1-aiplatform.googleapis.com/v1/projects/demo-proj/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        )

    def test_missing_project_id_raises_auth_error(self) -> None:
        auth = VertexAuthenticator(VertexAuthConfig(auth_mode="service_account", project_id=""))
        with self.assertRaises(VertexAuthError):
            auth.build_endpoint_url("gemini-2.5-flash")

    def test_parse_vertex_chunk_text_thoughts_tools_and_usage(self) -> None:
        acc = VertexResponse()
        events_1 = parse_vertex_chunk(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": "Hello "},
                            ],
                        }
                    }
                ]
            },
            acc,
        )
        self.assertEqual(events_1, [{"kind": "delta", "text": "Hello "}])
        self.assertEqual(acc.text, "Hello ")

        parse_vertex_chunk(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {"name": "search", "args": {"q": "astrbot"}},
                                    "thoughtSignature": "sig_xyz",
                                }
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "cachedContentTokenCount": 40,
                    "candidatesTokenCount": 30,
                    "thoughtsTokenCount": 15,
                    "totalTokenCount": 165,
                },
            },
            acc,
        )
        self.assertEqual(len(acc.tool_calls), 1)
        self.assertEqual(acc.tool_calls[0].name, "search")
        self.assertEqual(acc.thought_signatures, ["sig_xyz"])
        self.assertIsNotNone(acc.usage)
        assert acc.usage is not None
        self.assertEqual(acc.usage.input_tokens, 120)
        self.assertEqual(acc.usage.cached_input_tokens, 40)
        self.assertEqual(acc.usage.output_tokens, 45)
        self.assertEqual(acc.usage.reasoning_tokens, 15)
        self.assertEqual(acc.usage.total_tokens, 165)

    def test_secret_redaction(self) -> None:
        raw = (
            "Failed with x-goog-api-key: AQ.Ab8RN6SuperSecretKeyValue123456 "
            "and Bearer ya29.a0ARrdaM_SuperSecretOAuthTokenValue12345"
        )
        cleaned = redact_secrets(raw)
        self.assertNotIn("SuperSecretKeyValue", cleaned)
        self.assertNotIn("SuperSecretOAuthTokenValue", cleaned)
        self.assertIn("[REDACTED", cleaned)
        self.assertLessEqual(len(safe_error("x" * 1000, max_len=100)), 100)


if __name__ == "__main__":
    unittest.main()
