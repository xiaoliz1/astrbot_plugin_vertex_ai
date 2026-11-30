"""Thin AstrBot Provider adapter for Google Cloud Vertex AI."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from .transport.converter import astrbot_tools_to_vertex, content_text
from .vertex_errors import VertexCapabilityError, VertexTransportError
from .vertex_service import VertexAIService

try:
    from astrbot.api.provider import Provider
    from astrbot.core.agent.message import ContentPart, Message
    from astrbot.core.agent.tool import ToolSet
    from astrbot.core.provider.entities import LLMResponse
    from astrbot.core.provider.entities import TokenUsage as AstrBotTokenUsage
    from astrbot.core.provider.register import (
        provider_cls_map,
        provider_registry,
        register_provider_adapter,
    )

    _ASTRBOT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ASTRBOT_AVAILABLE = False

    class AstrBotTokenUsage:  # type: ignore[no-redef]
        def __init__(self, input_other: int = 0, input_cached: int = 0, output: int = 0) -> None:
            self.input_other = input_other
            self.input_cached = input_cached
            self.output = output

    class LLMResponse:  # type: ignore[no-redef]
        """Lightweight contract double used in host-free unit tests."""

        def __init__(
            self,
            role: str,
            completion_text: str | None = None,
            tools_call_args: list[dict[str, Any]] | None = None,
            tools_call_name: list[str] | None = None,
            tools_call_ids: list[str] | None = None,
            reasoning_signature: str | None = None,
            is_chunk: bool = False,
            usage: AstrBotTokenUsage | None = None,
        ) -> None:
            self.role = role
            self.completion_text = completion_text or ""
            self.tools_call_args = tools_call_args or []
            self.tools_call_name = tools_call_name or []
            self.tools_call_ids = tools_call_ids or []
            self.reasoning_signature = reasoning_signature
            self.is_chunk = is_chunk
            self.usage = usage


_SERVICE: VertexAIService | None = None
_GLOBAL_SERVICE_ATTR = "_astrbot_plugin_vertex_ai_service"
_PROVIDER_TYPE_NAME = "vertex_ai"
_SUPPORTED_MODALITIES = ("text", "image", "audio", "tool_use")
_SUPPORTED_REQUEST_OPTIONS = {
    "temperature",
    "top_p",
    "max_tokens",
    "max_output_tokens",
    "response_format",
    "stop",
}


def bind_service(service: VertexAIService) -> None:
    global _SERVICE
    _SERVICE = service
    setattr(sys, _GLOBAL_SERVICE_ATTR, service)


def unbind_service(service: VertexAIService) -> None:
    global _SERVICE
    if _SERVICE is service:
        _SERVICE = None
    if getattr(sys, _GLOBAL_SERVICE_ATTR, None) is service:
        setattr(sys, _GLOBAL_SERVICE_ATTR, None)


def get_active_service() -> VertexAIService | None:
    """Resolve the active service even if AstrBot hot-reloaded the plugin module."""

    return _SERVICE or getattr(sys, _GLOBAL_SERVICE_ATTR, None)


def unregister_provider_adapter(expected_cls: type | None = None) -> None:
    """Remove only this plugin's provider registration on reload/unload."""

    if not _ASTRBOT_AVAILABLE:
        return

    def owned(metadata: Any) -> bool:
        cls = getattr(metadata, "cls_type", None)
        module = getattr(cls, "__module__", "")
        return (
            getattr(metadata, "type", None) == _PROVIDER_TYPE_NAME
            and module == __name__
            and (expected_cls is None or cls is expected_cls)
        )

    if owned(provider_cls_map.get(_PROVIDER_TYPE_NAME)):
        provider_cls_map.pop(_PROVIDER_TYPE_NAME, None)
    provider_registry[:] = [meta for meta in provider_registry if not owned(meta)]


def release_service(service: VertexAIService) -> None:
    if _SERVICE is service:
        unregister_provider_adapter(globals().get("VertexAIProvider"))
        unbind_service(service)


def _astrbot_token_usage(value: Any) -> AstrBotTokenUsage | None:
    if not isinstance(value, dict):
        return None

    def _token(name: str) -> int | None:
        item = value.get(name)
        return item if isinstance(item, int) and not isinstance(item, bool) and item >= 0 else None

    input_tokens = _token("input_tokens")
    cached_tokens = _token("cached_input_tokens")
    output_tokens = _token("output_tokens")
    if input_tokens is None and cached_tokens is None and output_tokens is None:
        return None

    cached = (
        min(cached_tokens or 0, input_tokens)
        if input_tokens is not None
        else (cached_tokens or 0)
    )
    return AstrBotTokenUsage(
        input_other=max(0, (input_tokens or 0) - cached),
        input_cached=cached,
        output=output_tokens or 0,
    )


def _normalize_request_options(kwargs: dict[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for key, lower, upper in (("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0)):
        value = kwargs.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise VertexCapabilityError(f"{key} 必须是数字")
        if not lower <= float(value) <= upper:
            raise VertexCapabilityError(f"{key} 必须位于 {lower:g} 到 {upper:g} 之间")
        options[key] = float(value)

    max_tokens = kwargs.get("max_output_tokens")
    alias_tokens = kwargs.get("max_tokens")
    max_tokens = max_tokens if max_tokens is not None else alias_tokens
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise VertexCapabilityError("max_output_tokens 必须是正整数")
        options["max_output_tokens"] = max_tokens

    stop = kwargs.get("stop")
    if isinstance(stop, str) and stop:
        options["stop"] = [stop]
    elif isinstance(stop, list) and stop:
        options["stop"] = [str(item) for item in stop if isinstance(item, str) and item]

    response_format = kwargs.get("response_format")
    if isinstance(response_format, dict):
        kind = response_format.get("type")
        if kind == "json_object":
            options["response_mime_type"] = "application/json"
        elif kind == "json_schema" and isinstance(response_format.get("json_schema"), dict):
            options["response_mime_type"] = "application/json"
            schema = response_format["json_schema"].get("schema")
            if isinstance(schema, dict):
                options["response_schema"] = schema

    return options


def _ensure_supported_modalities(provider_config: dict[str, Any]) -> list[str]:
    configured = provider_config.get("modalities")
    values = (
        [str(item) for item in configured if isinstance(item, str)]
        if isinstance(configured, list)
        else []
    )
    for modality in _SUPPORTED_MODALITIES:
        if modality not in values:
            values.append(modality)
    provider_config["modalities"] = values
    return values


def _resolve_session_id(session_id: str | None, kwargs: dict[str, Any]) -> str | None:
    conversation_id = kwargs.pop("conversation_id", None)
    if session_id is not None and session_id.strip():
        return session_id.strip()
    if isinstance(conversation_id, str) and conversation_id.strip():
        return conversation_id.strip()
    return session_id


def _conversation_key(session_id: str | None) -> str:
    key = (session_id or "").strip()
    return key or f"__astrbot_ephemeral__:{uuid.uuid4().hex}"


def _has_non_text_content(content: Any) -> bool:
    parts = [content] if isinstance(content, dict) else (content if isinstance(content, list) else [])
    for part in parts:
        value = part.model_dump() if hasattr(part, "model_dump") else part
        if isinstance(value, dict) and value.get("type") not in {"text", "input_text", "output_text"}:
            return True
    return False


def _normalize_request_inputs(
    prompt: str | None,
    contexts: list[Any] | None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Avoid duplicating the latest user message when AstrBot passes it in both contexts and prompt."""

    plain = [
        item.model_dump() if hasattr(item, "model_dump") else item
        for item in (contexts or [])
        if isinstance(item, dict) or hasattr(item, "model_dump")
    ]
    latest = (prompt or "").strip()
    if plain and isinstance(plain[-1], dict) and plain[-1].get("role") == "user":
        content = plain[-1].get("content")
        candidate = content_text(content).strip()
        if _has_non_text_content(content):
            if not latest or latest == candidate:
                latest = None
        else:
            if not latest:
                latest = candidate
            if candidate and candidate == latest:
                plain.pop()
    return latest or None, plain


async def _stream_provider_responses(
    events: AsyncGenerator[dict[str, Any], None],
) -> AsyncGenerator[LLMResponse, None]:
    """Translate Vertex AI service events into AstrBot LLMResponse chunks + terminal response."""

    accumulated_text: list[str] = []
    final_text = ""
    emitted_text = False
    reasoning_signature: str | None = None
    terminal_usage: AstrBotTokenUsage | None = None
    saw_tool_call = False

    async for event in events:
        kind = event.get("kind")
        sig = event.get("reasoning_signature")
        if isinstance(sig, str) and sig:
            reasoning_signature = sig

        if kind == "delta":
            text = str(event.get("text", ""))
            if text:
                accumulated_text.append(text)
                emitted_text = True
                yield LLMResponse(role="assistant", completion_text=text, is_chunk=True)

        elif kind == "tool_call":
            terminal_usage = _astrbot_token_usage(event.get("usage"))
            calls = event.get("tool_calls") if isinstance(event.get("tool_calls"), list) else []
            args: list[dict[str, Any]] = []
            names: list[str] = []
            ids: list[str] = []
            for call in calls:
                if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                    continue
                raw = call.get("arguments", {})
                if isinstance(raw, str):
                    try:
                        value = json.loads(raw)
                    except ValueError:
                        value = {}
                else:
                    value = raw
                args.append(value if isinstance(value, dict) else {})
                names.append(call["name"])
                ids.append(str(call.get("call_id", "")))
            if names:
                saw_tool_call = True
                yield LLMResponse(
                    role="tool",
                    tools_call_args=args,
                    tools_call_name=names,
                    tools_call_ids=ids,
                    reasoning_signature=reasoning_signature,
                    is_chunk=False,
                    usage=terminal_usage,
                )

        elif kind == "final":
            final_text = str(event.get("text", ""))
            terminal_usage = _astrbot_token_usage(event.get("usage"))
            if final_text and not emitted_text:
                yield LLMResponse(role="assistant", completion_text=final_text, is_chunk=True)

    if saw_tool_call:
        return

    completed_text = final_text or "".join(accumulated_text)
    if not completed_text.strip():
        raise VertexTransportError("Vertex AI 返回了空白响应（可能触发了安全过滤或模型输出为空）")

    yield LLMResponse(
        role="assistant",
        completion_text=completed_text,
        reasoning_signature=reasoning_signature,
        is_chunk=False,
        usage=terminal_usage,
    )


async def _collect_provider_response(
    events: AsyncGenerator[dict[str, Any], None],
) -> LLMResponse:
    terminal: LLMResponse | None = None
    async for response in _stream_provider_responses(events):
        if not response.is_chunk:
            terminal = response
    if terminal is None:
        raise VertexTransportError("Vertex AI 未返回终态响应")
    return terminal


if _ASTRBOT_AVAILABLE:
    unregister_provider_adapter()

    @register_provider_adapter(
        _PROVIDER_TYPE_NAME,
        "Google Cloud Vertex AI native Gemini provider (Express API Key / Service Account / ADC)",
        default_config_tmpl={
            "type": _PROVIDER_TYPE_NAME,
            "id": _PROVIDER_TYPE_NAME,
            "provider": "Google Vertex AI",
            "provider_type": "chat_completion",
            "enable": False,
            "key": ["vertex-ai-plugin-managed"],
            "model": "gemini-3.8-flash",
            "reasoning": True,
            "max_context_tokens": 1048576,
            "modalities": ["text", "image", "audio", "tool_use"],
        },
        provider_display_name="Google Vertex AI",
    )
    class VertexAIProvider(Provider):
        def __init__(self, provider_config: dict, provider_settings: dict) -> None:
            super().__init__(provider_config, provider_settings)
            self.provider_config["reasoning"] = True
            if not isinstance(self.provider_config.get("max_context_tokens"), int) or (
                self.provider_config["max_context_tokens"] <= 0
            ):
                self.provider_config["max_context_tokens"] = 1048576
            _ensure_supported_modalities(self.provider_config)
            self.model_name = str(provider_config.get("model", "auto") or "auto")

        @staticmethod
        def _service() -> VertexAIService:
            svc = get_active_service()
            if svc is None:
                raise RuntimeError("Vertex AI 插件尚未完成初始化")
            return svc

        def get_current_key(self) -> str:
            return "vertex-ai-plugin-managed"

        def set_key(self, key: str) -> None:
            del key

        async def test(self, timeout: float = 30.0) -> None:
            await asyncio.wait_for(
                self._service().test_connection(
                    model=None if self.model_name == "auto" else self.model_name
                ),
                timeout=timeout,
            )

        async def get_models(self) -> list[str]:
            return [item.id for item in self._service().list_models()]

        async def text_chat(
            self,
            prompt: str | None = None,
            session_id: str | None = None,
            image_urls: list[str] | None = None,
            audio_urls: list[str] | None = None,
            func_tool: ToolSet | None = None,
            contexts: list[Message] | list[dict] | None = None,
            system_prompt: str | None = None,
            tool_calls_result: Any = None,
            model: str | None = None,
            extra_user_content_parts: list[ContentPart] | None = None,
            tool_choice: str = "auto",
            request_max_retries: int | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            session_id = _resolve_session_id(session_id, kwargs)
            abort_signal = kwargs.pop("abort_signal", None)
            request_options = _normalize_request_options(kwargs)
            function_declarations = astrbot_tools_to_vertex(func_tool)
            latest_prompt, historical_contexts = _normalize_request_inputs(prompt, contexts)
            events = self._service().stream_turn(
                session_key=_conversation_key(session_id),
                prompt=latest_prompt,
                contexts=historical_contexts,
                system_prompt=system_prompt,
                extra_user_content_parts=extra_user_content_parts,
                image_urls=image_urls,
                audio_urls=audio_urls,
                tool_calls_result=tool_calls_result,
                model=model or self.model_name,
                function_declarations=function_declarations,
                tool_choice=tool_choice,
                request_max_retries=request_max_retries,
                abort_signal=abort_signal,
                request_options=request_options,
                streaming=False,
            )
            return await _collect_provider_response(events)

        async def text_chat_stream(
            self,
            prompt: str | None = None,
            session_id: str | None = None,
            image_urls: list[str] | None = None,
            audio_urls: list[str] | None = None,
            func_tool: ToolSet | None = None,
            contexts: list[Message] | list[dict] | None = None,
            system_prompt: str | None = None,
            tool_calls_result: Any = None,
            model: str | None = None,
            extra_user_content_parts: list[ContentPart] | None = None,
            tool_choice: str = "auto",
            request_max_retries: int | None = None,
            **kwargs: Any,
        ) -> AsyncGenerator[LLMResponse, None]:
            session_id = _resolve_session_id(session_id, kwargs)
            abort_signal = kwargs.pop("abort_signal", None)
            request_options = _normalize_request_options(kwargs)
            function_declarations = astrbot_tools_to_vertex(func_tool)
            latest_prompt, historical_contexts = _normalize_request_inputs(prompt, contexts)
            events = self._service().stream_turn(
                session_key=_conversation_key(session_id),
                prompt=latest_prompt,
                contexts=historical_contexts,
                system_prompt=system_prompt,
                extra_user_content_parts=extra_user_content_parts,
                image_urls=image_urls,
                audio_urls=audio_urls,
                tool_calls_result=tool_calls_result,
                model=model or self.model_name,
                function_declarations=function_declarations,
                tool_choice=tool_choice,
                request_max_retries=request_max_retries,
                abort_signal=abort_signal,
                request_options=request_options,
            )
            async for response in _stream_provider_responses(events):
                yield response

else:  # pragma: no cover
    VertexAIProvider = None  # type: ignore[assignment,misc]
