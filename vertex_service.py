"""Core orchestration service for Vertex AI authentication, inference, and usage."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from . import __version__
from .model_catalog import ModelCatalog, VertexModelInfo, normalize_model_id
from .transport.auth import VertexAuthConfig, VertexAuthenticator
from .transport.client import VertexTransportClient
from .transport.converter import build_generate_content_request, build_vertex_contents
from .usage.service import UsageService
from .vertex_errors import safe_error


class VertexAIService:
    """Manages Vertex AI credentials, model selection, concurrency, and local usage."""

    def __init__(
        self,
        data_dir: Path,
        config: dict[str, Any],
        *,
        logger: Any = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.logger = logger

        self.catalog = ModelCatalog()
        self.authenticator = VertexAuthenticator(self._build_auth_config())
        self.client = VertexTransportClient(
            self.authenticator,
            proxy=str(self.config.get("proxy", "") or ""),
            use_system_proxy=bool(self.config.get("use_system_proxy", True)),
            timeout=float(self.config.get("request_timeout", 180) or 180),
            max_retries=int(self.config.get("max_retries", 2) or 2),
        )
        self.usage = UsageService(
            self.data_dir / "usage.db",
            timezone_name=str(self.config.get("usage_timezone", "Asia/Shanghai") or "Asia/Shanghai"),
            retention_days=int(self.config.get("usage_retention_days", 365) or 365),
        )
        max_conc = max(1, int(self.config.get("max_concurrent_requests", 4) or 4))
        self._semaphore = asyncio.Semaphore(max_conc)

    def _build_auth_config(self) -> VertexAuthConfig:
        return VertexAuthConfig(
            auth_mode=str(self.config.get("auth_mode", "express_api_key") or "express_api_key"),
            api_key=str(self.config.get("api_key", "") or ""),
            project_id=str(self.config.get("project_id", "") or ""),
            location=str(self.config.get("location", "global") or "global"),
            service_account_json_path=str(self.config.get("service_account_json_path", "") or ""),
            service_account_json_inline=str(
                self.config.get("service_account_json_inline", "") or ""
            ),
        )

    @property
    def default_model(self) -> str:
        return normalize_model_id(
            str(self.config.get("default_model", "gemini-2.5-flash") or "gemini-2.5-flash")
        )

    async def initialize(self) -> None:
        self.catalog.register_custom(self.default_model)

    async def apply_config_update(self) -> None:
        self.authenticator.update_config(self._build_auth_config())
        self.catalog.register_custom(self.default_model)
        await self.client.reconfigure(
            proxy=str(self.config.get("proxy", "") or ""),
            use_system_proxy=bool(self.config.get("use_system_proxy", True)),
            timeout=float(self.config.get("request_timeout", 180) or 180),
            max_retries=int(self.config.get("max_retries", 2) or 2),
        )
        self.usage.update_config(
            timezone_name=str(self.config.get("usage_timezone", "Asia/Shanghai") or "Asia/Shanghai"),
            retention_days=int(self.config.get("usage_retention_days", 365) or 365),
        )

    def set_default_model(self, model_id: str) -> str:
        normalized = normalize_model_id(model_id)
        self.catalog.register_custom(normalized)
        save_config = getattr(self.config, "save_config", None)
        if callable(save_config):
            save_config({"default_model": normalized})
        else:
            self.config["default_model"] = normalized
        return normalized

    def set_thinking_mode(self, mode: str) -> str:
        save_config = getattr(self.config, "save_config", None)
        if callable(save_config):
            save_config({"thinking_mode": mode})
        else:
            self.config["thinking_mode"] = mode
        return mode

    def list_models(self) -> list[VertexModelInfo]:
        self.catalog.register_custom(self.default_model)
        return self.catalog.list_models()

    async def status(self) -> dict[str, Any]:
        auth_summary = self.authenticator.status_summary()
        today_summary = await self.usage.summary(1)
        return {
            "pluginVersion": __version__,
            "auth": auth_summary,
            "defaultModel": self.default_model,
            "thinkingMode": str(self.config.get("thinking_mode", "auto") or "auto"),
            "thinkingBudget": int(self.config.get("thinking_budget", -1)),
            "enableGoogleSearch": bool(self.config.get("enable_google_search", False)),
            "safetyThreshold": str(self.config.get("safety_threshold", "DEFAULT") or "DEFAULT"),
            "streaming": bool(self.config.get("streaming", True)),
            "proxyConfigured": bool(str(self.config.get("proxy", "") or "").strip()),
            "useSystemProxy": bool(self.config.get("use_system_proxy", True)),
            "todayUsage": today_summary["today"],
        }

    async def test_connection(self, model: str | None = None) -> dict[str, Any]:
        """Verify credentials and send a minimal health-check request to Vertex AI."""

        model_id = normalize_model_id(model or self.default_model)
        model_info = self.catalog.get(model_id)
        payload = build_generate_content_request(
            model_info=model_info,
            system_instruction="",
            contents=[{"role": "user", "parts": [{"text": "Reply with OK."}]}],
            thinking_mode="auto",
            request_options={"max_output_tokens": 64, "temperature": 0.0},
        )
        started = time.monotonic()
        reply_text = ""
        usage_dict: dict[str, int | None] | None = None
        async for event in self.client.stream_generate_content(
            model_id=model_id,
            payload=payload,
            streaming=False,
            max_retries=0,
        ):
            if event.get("kind") == "final":
                reply_text = str(event.get("text", "")).strip()
                usage_dict = event.get("usage")
        latency_ms = int((time.monotonic() - started) * 1000)
        return {
            "ok": True,
            "model": model_id,
            "authMode": self.authenticator.config.auth_mode,
            "latencyMs": latency_ms,
            "reply": reply_text[:100],
            "usage": usage_dict,
        }

    async def stream_turn(
        self,
        *,
        session_key: str,
        prompt: str | None = None,
        contexts: list[Any] | None = None,
        system_prompt: str | None = None,
        extra_user_content_parts: list[Any] | None = None,
        image_urls: list[str] | None = None,
        audio_urls: list[str] | None = None,
        tool_calls_result: Any = None,
        model: str | None = None,
        function_declarations: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        request_max_retries: int | None = None,
        abort_signal: Any = None,
        request_options: dict[str, Any] | None = None,
        streaming: bool | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Execute one Vertex AI generation turn and record server-reported usage."""

        resolved_model = normalize_model_id(
            self.default_model if not model or model == "auto" else model
        )
        model_info = self.catalog.get(resolved_model)

        system_instruction, contents = build_vertex_contents(
            contexts=contexts,
            prompt=prompt,
            system_prompt=system_prompt,
            extra_user_content_parts=extra_user_content_parts,
            image_urls=image_urls,
            audio_urls=audio_urls,
            tool_calls_result=tool_calls_result,
        )
        payload = build_generate_content_request(
            model_info=model_info,
            system_instruction=system_instruction,
            contents=contents,
            function_declarations=function_declarations,
            tool_choice=tool_choice,
            thinking_mode=str(self.config.get("thinking_mode", "auto") or "auto"),
            thinking_budget=int(self.config.get("thinking_budget", -1)),
            enable_google_search=bool(self.config.get("enable_google_search", False)),
            safety_threshold=str(self.config.get("safety_threshold", "DEFAULT") or "DEFAULT"),
            request_options=request_options,
        )
        use_streaming = (
            bool(self.config.get("streaming", True)) if streaming is None else bool(streaming)
        )

        started = time.monotonic()
        terminal_usage: dict[str, int | None] | None = None
        status = "ok"

        async with self._semaphore:
            try:
                async for event in self.client.stream_generate_content(
                    model_id=resolved_model,
                    payload=payload,
                    streaming=use_streaming,
                    max_retries=request_max_retries,
                    abort_signal=abort_signal,
                ):
                    if event.get("kind") in {"final", "tool_call"}:
                        terminal_usage = event.get("usage")
                    yield event
            except Exception as exc:
                status = "error"
                if self.logger:
                    self.logger.warning(
                        "Vertex AI turn failed (model=%s): %s",
                        resolved_model,
                        safe_error(exc),
                    )
                raise
            finally:
                latency_ms = int((time.monotonic() - started) * 1000)
                try:
                    await self.usage.record_turn(
                        model=resolved_model,
                        auth_mode=self.authenticator.config.auth_mode,
                        session_key=session_key,
                        status=status,
                        latency_ms=latency_ms,
                        usage=terminal_usage,
                    )
                except Exception:
                    pass

    async def close(self) -> None:
        await self.client.close()
