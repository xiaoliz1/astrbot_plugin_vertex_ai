"""AstrBot plugin entry point for Google Cloud Vertex AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .agent_provider import bind_service, release_service
from .vertex_errors import safe_error
from .vertex_service import VertexAIService

try:
    from astrbot.api import logger
    from astrbot.api.event import AstrMessageEvent, filter
    from astrbot.api.star import Context, Star
    from astrbot.api.web import request as web_request
    from astrbot.core.utils.astrbot_path import get_astrbot_plugin_data_path
except ImportError:  # pragma: no cover
    logger = None
    AstrMessageEvent = Any  # type: ignore[misc,assignment]
    Context = Any  # type: ignore[misc,assignment]
    Star = object  # type: ignore[misc,assignment]
    filter = None
    web_request = None
    get_astrbot_plugin_data_path = lambda: Path("data/plugin_data")  # type: ignore[assignment]


def _data_dir() -> Path:
    return Path(get_astrbot_plugin_data_path()) / "astrbot_plugin_vertex_ai"


CONFIG_DEFAULTS: dict[str, Any] = {
    "auth_mode": "express_api_key",
    "api_key": "",
    "project_id": "",
    "location": "global",
    "service_account_json_path": "",
    "service_account_json_inline": "",
    "default_model": "gemini-2.5-flash",
    "thinking_mode": "auto",
    "thinking_budget": -1,
    "enable_google_search": False,
    "safety_threshold": "DEFAULT",
    "proxy": "",
    "use_system_proxy": True,
    "streaming": True,
    "max_concurrent_requests": 4,
    "request_timeout": 180,
    "max_retries": 2,
    "usage_timezone": "Asia/Shanghai",
    "usage_retention_days": 365,
}

CONFIG_RANGES: dict[str, tuple[int, int]] = {
    "thinking_budget": (-1, 65536),
    "max_concurrent_requests": (1, 64),
    "request_timeout": (10, 1800),
    "max_retries": (0, 5),
    "usage_retention_days": (0, 3650),
}

_SECRET_FIELDS = {"api_key", "service_account_json_inline"}


class VertexAIPlugin(Star):
    """AstrBot Vertex AI Provider, WebUI management API, and /vertex commands."""

    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context)
        self.config = config if isinstance(config, dict) else {}
        self.service = VertexAIService(_data_dir(), self.config, logger=logger)
        bind_service(self.service)

    async def initialize(self) -> None:
        config = self.context.get_config()
        providers = config.setdefault("provider", [])
        if not isinstance(providers, list):
            providers = []
            config["provider"] = providers

        provider_sources = config.get("provider_sources", [])
        has_current_source = isinstance(provider_sources, list) and any(
            isinstance(item, dict) and item.get("type") == "vertex_ai"
            for item in provider_sources
        )

        provider_id = "vertex_ai"
        if not has_current_source and not any(
            isinstance(item, dict) and item.get("id") == provider_id for item in providers
        ):
            providers.append(
                {
                    "id": provider_id,
                    "provider": "Google Vertex AI",
                    "type": "vertex_ai",
                    "provider_type": "chat_completion",
                    "enable": True,
                    "key": ["vertex-ai-plugin-managed"],
                    "model": self.service.default_model,
                }
            )
            save_config = getattr(config, "save_config", None)
            if callable(save_config):
                save_config()
            if logger:
                logger.info("Google Vertex AI provider configuration added: %s", provider_id)

        web_prefix = "/astrbot_plugin_vertex_ai"
        self.context.register_web_api(
            f"{web_prefix}/status",
            self._web_status,
            ["GET"],
            "Read non-secret Vertex AI plugin status",
        )
        self.context.register_web_api(
            f"{web_prefix}/test",
            self._web_test,
            ["POST"],
            "Run a live Vertex AI connectivity test",
        )
        self.context.register_web_api(
            f"{web_prefix}/models",
            self._web_models,
            ["GET"],
            "List configured Vertex AI Gemini models",
        )
        self.context.register_web_api(
            f"{web_prefix}/config",
            self._web_config,
            ["GET", "POST"],
            "Read or update Vertex AI plugin settings",
        )
        self.context.register_web_api(
            f"{web_prefix}/usage/summary",
            self._web_usage_summary,
            ["GET"],
            "Read local Vertex AI token usage summary",
        )
        self.context.register_web_api(
            f"{web_prefix}/usage/daily",
            self._web_usage_daily,
            ["GET"],
            "Read local daily Vertex AI token usage",
        )
        self.context.register_web_api(
            f"{web_prefix}/usage/models",
            self._web_usage_models,
            ["GET"],
            "Read local Vertex AI token usage grouped by model",
        )
        self.context.register_web_api(
            f"{web_prefix}/usage/turns",
            self._web_usage_turns,
            ["GET"],
            "Read recent redacted Vertex AI turns",
        )
        self.context.register_web_api(
            f"{web_prefix}/usage/reset",
            self._web_usage_reset,
            ["POST"],
            "Reset local Vertex AI usage database",
        )
        await self.service.initialize()

    @staticmethod
    def _web_ok(data: Any) -> dict[str, Any]:
        return {"status": "ok", "data": data}

    @staticmethod
    def _web_error(exc: Exception) -> dict[str, Any]:
        if logger:
            logger.warning("Vertex AI WebUI request failed: %s", safe_error(exc))
        return {"status": "error", "message": safe_error(exc), "data": {}}

    @staticmethod
    def _query_int(name: str, default: int) -> int:
        if web_request is None:
            return default
        query = getattr(web_request, "query", None) or getattr(web_request, "query_params", None)
        value = query.get(name) if hasattr(query, "get") else None
        try:
            return int(value) if value is not None else default
        except (TypeError, ValueError):
            return default

    def _safe_config_snapshot(self) -> dict[str, Any]:
        snapshot: dict[str, Any] = {}
        for key, default in CONFIG_DEFAULTS.items():
            if key in _SECRET_FIELDS:
                snapshot[key] = ""
            else:
                snapshot[key] = self.config.get(key, default)
        snapshot["hasApiKey"] = bool(str(self.config.get("api_key", "") or "").strip())
        snapshot["hasServiceAccountInline"] = bool(
            str(self.config.get("service_account_json_inline", "") or "").strip()
        )
        return snapshot

    @staticmethod
    def _validate_config_payload(payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise TypeError("设置数据必须是 JSON 对象。")
        values: dict[str, Any] = {}
        for key, value in payload.items():
            if key not in CONFIG_DEFAULTS:
                continue
            if key == "auth_mode":
                if value not in {"express_api_key", "service_account", "adc"}:
                    raise ValueError("auth_mode 只能是 express_api_key、service_account 或 adc。")
                values[key] = value
            elif key == "thinking_mode":
                if value not in {"auto", "off", "low", "medium", "high"}:
                    raise ValueError("thinking_mode 只能是 auto、off、low、medium 或 high。")
                values[key] = value
            elif key == "safety_threshold":
                if value not in {
                    "DEFAULT",
                    "OFF",
                    "BLOCK_NONE",
                    "BLOCK_ONLY_HIGH",
                    "BLOCK_MEDIUM_AND_ABOVE",
                }:
                    raise ValueError("不支持的 safety_threshold 选项。")
                values[key] = value
            elif key == "proxy":
                if not isinstance(value, str) or len(value.strip()) > 512:
                    raise ValueError("代理地址必须是 512 个字符以内的文本。")
                proxy = value.strip()
                if proxy:
                    parsed = urlsplit(proxy)
                    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                        raise ValueError("代理地址必须是 http:// 或 https:// 开头。")
                    if parsed.username or parsed.password:
                        raise ValueError("代理地址中不能包含用户名或密码。")
                values[key] = proxy
            elif key in _SECRET_FIELDS:
                # Empty string on WebUI save means "keep existing secret unchanged"
                if isinstance(value, str) and value.strip():
                    values[key] = value.strip()
            elif key in {"use_system_proxy", "streaming", "enable_google_search"}:
                if not isinstance(value, bool):
                    raise ValueError(f"{key} 必须是布尔值。")
                values[key] = value
            elif key in CONFIG_RANGES:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{key} 必须是整数。")
                low, high = CONFIG_RANGES[key]
                if not low <= value <= high:
                    raise ValueError(f"{key} 必须在 {low} 到 {high} 之间。")
                values[key] = value
            else:
                if not isinstance(value, str) or len(value.strip()) > 512:
                    raise ValueError(f"{key} 必须是 512 个字符以内的文本。")
                values[key] = value.strip()
        return values

    async def _web_status(self) -> dict[str, Any]:
        try:
            return self._web_ok(await self.service.status())
        except Exception as exc:
            return self._web_error(exc)

    async def _web_test(self) -> dict[str, Any]:
        try:
            model: str | None = None
            if web_request is not None:
                body = await web_request.json({})
                if isinstance(body, dict) and isinstance(body.get("model"), str):
                    model = body["model"].strip() or None
            return self._web_ok(await self.service.test_connection(model=model))
        except Exception as exc:
            return self._web_error(exc)

    async def _web_models(self) -> dict[str, Any]:
        try:
            models = self.service.list_models()
            return self._web_ok(
                {
                    "models": [
                        {
                            "id": item.id,
                            "displayName": item.display_name,
                            "maxContextTokens": item.max_context_tokens,
                            "supportsThinkingLevel": item.supports_thinking_level,
                            "supportsThinkingBudget": item.supports_thinking_budget,
                        }
                        for item in models
                    ],
                    "selectedModel": self.service.default_model,
                }
            )
        except Exception as exc:
            return self._web_error(exc)

    async def _web_config(self) -> dict[str, Any]:
        try:
            if web_request is not None and getattr(web_request, "method", "GET") == "POST":
                body = await web_request.json({})
                if isinstance(body, dict) and body.get("config") is not None:
                    values = self._validate_config_payload(body.get("config"))
                    if values:
                        save_config = getattr(self.config, "save_config", None)
                        if callable(save_config):
                            save_config(values)
                        else:
                            self.config.update(values)
                        await self.service.apply_config_update()
            return self._web_ok({"config": self._safe_config_snapshot()})
        except Exception as exc:
            return self._web_error(exc)

    async def _web_usage_summary(self) -> dict[str, Any]:
        try:
            return self._web_ok(await self.service.usage.summary(self._query_int("days", 30)))
        except Exception as exc:
            return self._web_error(exc)

    async def _web_usage_daily(self) -> dict[str, Any]:
        try:
            days = max(1, min(3660, self._query_int("days", 90)))
            return self._web_ok({"days": days, "daily": await self.service.usage.daily(days)})
        except Exception as exc:
            return self._web_error(exc)

    async def _web_usage_models(self) -> dict[str, Any]:
        try:
            days = max(1, min(3660, self._query_int("days", 30)))
            return self._web_ok({"days": days, "models": await self.service.usage.by_model(days)})
        except Exception as exc:
            return self._web_error(exc)

    async def _web_usage_turns(self) -> dict[str, Any]:
        try:
            limit = max(1, min(200, self._query_int("limit", 20)))
            return self._web_ok({"turns": await self.service.usage.recent_turns(limit)})
        except Exception as exc:
            return self._web_error(exc)

    async def _web_usage_reset(self) -> dict[str, Any]:
        try:
            deleted = await self.service.usage.reset()
            return self._web_ok({"deleted": deleted})
        except Exception as exc:
            return self._web_error(exc)

    async def terminate(self) -> None:
        try:
            await self.service.close()
        finally:
            release_service(self.service)

    @staticmethod
    def _fmt(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)

    if filter is not None:

        @filter.command_group("vertex")
        def vertex(self):
            """Google Cloud Vertex AI 管理命令。"""

        @vertex.command("status")
        async def vertex_status(self, event: AstrMessageEvent):
            try:
                yield event.plain_result(
                    "Google Vertex AI 状态：\n" + self._fmt(await self.service.status())
                )
            except Exception as exc:
                yield event.plain_result(f"状态读取失败：{safe_error(exc)}")

        @vertex.command("test")
        @filter.permission_type(filter.PermissionType.ADMIN)
        async def vertex_test(self, event: AstrMessageEvent):
            try:
                result = await self.service.test_connection()
                yield event.plain_result(
                    f"Vertex AI 连接测试成功！\n"
                    f"- 模型：{result['model']}\n"
                    f"- 鉴权模式：{result['authMode']}\n"
                    f"- 延迟：{result['latencyMs']} ms\n"
                    f"- 回复：{result['reply']}"
                )
            except Exception as exc:
                yield event.plain_result(f"Vertex AI 连接测试失败：{safe_error(exc)}")

        @vertex.command("models")
        async def vertex_models(self, event: AstrMessageEvent):
            lines = [
                f"- {m.id} ({m.display_name})"
                + (" [当前]" if m.id == self.service.default_model else "")
                for m in self.service.list_models()
            ]
            yield event.plain_result("可用 Vertex AI 模型：\n" + "\n".join(lines))

        @vertex.command("model")
        @filter.permission_type(filter.PermissionType.ADMIN)
        async def vertex_model(self, event: AstrMessageEvent, model_id: str):
            selected = self.service.set_default_model(model_id)
            yield event.plain_result(f"已将 Vertex AI 默认模型切换为：{selected}")

        @vertex.command("thinking")
        @filter.permission_type(filter.PermissionType.ADMIN)
        async def vertex_thinking(self, event: AstrMessageEvent, mode: str):
            mode = (mode or "").strip().lower()
            if mode not in {"auto", "off", "low", "medium", "high"}:
                yield event.plain_result("thinking 只能是 auto、off、low、medium 或 high。")
                return
            self.service.set_thinking_mode(mode)
            yield event.plain_result(f"已设置 Vertex AI 思考模式：{mode}")

        @vertex.command("usage")
        async def vertex_usage(self, event: AstrMessageEvent, period: str = "30d"):
            value = str(period or "30d").lower()
            if value == "reset":
                checker = getattr(event, "is_admin", None)
                if not callable(checker) or not checker():
                    yield event.plain_result("/vertex usage reset 仅管理员可用。")
                    return
                deleted = await self.service.usage.reset()
                yield event.plain_result(f"已清空本地 Vertex AI Usage 记录（共删除 {deleted} 条）。")
                return

            days = 30
            if value == "today":
                days = 1
            elif value.endswith("d") and value[:-1].isdigit():
                days = max(1, min(3660, int(value[:-1])))

            summary = await self.service.usage.summary(days)
            window = summary["today"] if value == "today" else summary["window"]
            lines = [
                f"Google Vertex AI 本地 Usage（{summary['startDate']} ~ {summary['endDate']}）",
                f"- 请求数：{window['requests']}（成功 {window['ok_requests']}）",
                f"- 总 Token：{window['total_tokens']}",
                f"- 输入 Token：{window['input_tokens']}（缓存命中 {window['cached_input_tokens']}，命中率 {window['cache_ratio']*100:.1f}%）",
                f"- 输出 Token：{window['output_tokens']}（其中思考 {window['reasoning_tokens']}）",
                f"- 平均延迟：{window['avg_latency_ms']} ms",
            ]
            yield event.plain_result("\n".join(lines))
