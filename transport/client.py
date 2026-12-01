"""Async HTTP/SSE transport client for Google Cloud Vertex AI."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from .. import __version__
from ..vertex_errors import VertexAuthError, VertexTransportError, safe_error
from .auth import VertexAuthenticator
from .converter import encode_thought_signatures
from .types import VertexResponse, VertexToolCall, VertexUsage

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _extract_error_message(status_code: int, body_text: str) -> tuple[str, str | None]:
    error_status: str | None = None
    detail = body_text.strip()
    try:
        parsed = json.loads(body_text)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            parsed = parsed[0]
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            err = parsed["error"]
            detail = str(err.get("message") or detail)
            error_status = str(err.get("status") or "") or None
    except ValueError:
        pass

    hint = ""
    if status_code in {401, 403}:
        hint = "（请检查 Vertex AI API Key / 服务账号权限、AI Platform API 是否已启用，以及不要混用 AI Studio Key）"
    elif status_code == 404:
        hint = "（模型不存在或当前 location 不可用，建议将 location 设为 global 或检查模型 ID）"
    elif status_code == 429:
        hint = "（Vertex AI 配额或速率超限，请稍后重试或检查 GCP 配额）"

    return f"Vertex AI HTTP {status_code}: {safe_error(detail)}{hint}", error_status


def parse_vertex_chunk(
    chunk: dict[str, Any],
    accumulator: VertexResponse,
) -> list[dict[str, Any]]:
    """Consume one Vertex AI JSON chunk and return incremental service events."""

    events: list[dict[str, Any]] = []
    usage = VertexUsage.from_metadata(chunk.get("usageMetadata"))
    if usage is not None:
        accumulator.usage = usage

    candidates = chunk.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return events

    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    finish_reason = candidate.get("finishReason")
    if isinstance(finish_reason, str) and finish_reason:
        accumulator.finish_reason = finish_reason

    grounding = candidate.get("groundingMetadata")
    if isinstance(grounding, dict):
        chunks_meta = grounding.get("groundingChunks")
        if isinstance(chunks_meta, list):
            for item in chunks_meta:
                web = item.get("web") if isinstance(item, dict) else None
                uri = web.get("uri") if isinstance(web, dict) else None
                if isinstance(uri, str) and uri and uri not in accumulator.grounding_urls:
                    accumulator.grounding_urls.append(uri)

    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return events

    for part in parts:
        if not isinstance(part, dict):
            continue
        sig = part.get("thoughtSignature")
        if isinstance(sig, str) and sig and sig not in accumulator.thought_signatures:
            accumulator.thought_signatures.append(sig)

        # Skip hidden thinking text parts so internal reasoning never leaks to chat
        if part.get("thought") is True:
            continue

        text = part.get("text")
        if isinstance(text, str) and text:
            accumulator.text += text
            events.append({"kind": "delta", "text": text})

        fc = part.get("functionCall")
        if isinstance(fc, dict) and isinstance(fc.get("name"), str) and fc["name"].strip():
            args = fc.get("args")
            call = VertexToolCall(
                call_id=f"vertex_call_{uuid.uuid4().hex[:12]}",
                name=fc["name"].strip(),
                arguments=args if isinstance(args, dict) else {},
                thought_signature=sig if isinstance(sig, str) and sig else None,
            )
            accumulator.tool_calls.append(call)

    return events


class VertexTransportClient:
    """Async HTTP/SSE client talking directly to Google Cloud Vertex AI."""

    def __init__(
        self,
        authenticator: VertexAuthenticator,
        *,
        proxy: str = "",
        use_system_proxy: bool = True,
        timeout: float = 180.0,
        max_retries: int = 2,
    ) -> None:
        self.authenticator = authenticator
        self.proxy = proxy.strip()
        self.use_system_proxy = use_system_proxy
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self._client: Any = None

    def _build_http_client(self) -> Any:
        try:
            import httpx
        except ImportError as exc:
            raise VertexTransportError(
                "缺少 httpx 依赖，请运行 `pip install httpx` 或重启 AstrBot 安装依赖。"
            ) from exc

        kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(
                connect=20.0,
                read=self.timeout,
                write=30.0,
                pool=20.0,
            ),
            "trust_env": self.use_system_proxy,
        }
        if self.proxy:
            kwargs["proxy"] = self.proxy
        return httpx.AsyncClient(**kwargs)

    def _ensure_client(self) -> Any:
        if self._client is None:
            self._client = self._build_http_client()
        return self._client

    async def reconfigure(
        self,
        *,
        proxy: str | None = None,
        use_system_proxy: bool | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        if proxy is not None:
            self.proxy = proxy.strip()
        if use_system_proxy is not None:
            self.use_system_proxy = bool(use_system_proxy)
        if timeout is not None:
            self.timeout = float(timeout)
        if max_retries is not None:
            self.max_retries = max(0, int(max_retries))
        await self.close()

    async def close(self) -> None:
        if self._client is not None:
            client = self._client
            self._client = None
            await client.aclose()

    @staticmethod
    def _is_aborted(abort_signal: Any) -> bool:
        if abort_signal is None:
            return False
        is_set = getattr(abort_signal, "is_set", None)
        if callable(is_set):
            return bool(is_set())
        return bool(getattr(abort_signal, "aborted", False))

    async def stream_generate_content(
        self,
        *,
        model_id: str,
        payload: dict[str, Any],
        streaming: bool = True,
        max_retries: int | None = None,
        abort_signal: Any = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Send a request to Vertex AI and yield delta / tool_call / final events."""

        retries = self.max_retries if max_retries is None else max(0, int(max_retries))
        attempt = 0

        # Final wire-level invariant: Vertex AI strictly forbids contents starting
        # or ending with a model turn.
        contents = payload.get("contents")
        if isinstance(contents, list):
            if contents and isinstance(contents[0], dict) and contents[0].get("role") == "model":
                contents.insert(0, {"role": "user", "parts": [{"text": "(上下文继续)"}]})
            while contents and isinstance(contents[-1], dict) and contents[-1].get("role") == "model":
                tail_parts = [
                    p for p in contents[-1].get("parts", []) if isinstance(p, dict) and "functionCall" not in p
                ]
                if tail_parts:
                    contents[-1]["parts"] = tail_parts
                    contents.append({"role": "user", "parts": [{"text": "请继续。"}]})
                    break
                contents.pop()
            if not contents:
                contents.append({"role": "user", "parts": [{"text": "Hello"}]})

        roles_summary = ",".join(
            str(item.get("role", "?"))
            for item in (payload.get("contents") or [])[-6:]
            if isinstance(item, dict)
        )

        while True:
            if self._is_aborted(abort_signal):
                raise asyncio.CancelledError("Vertex AI request aborted")

            headers = await self.authenticator.get_headers()
            url = self.authenticator.build_endpoint_url(model_id, stream=streaming)
            client = self._ensure_client()
            accumulator = VertexResponse()
            emitted_any = False

            try:
                if streaming:
                    async with client.stream("POST", url, headers=headers, json=payload) as resp:
                        if resp.status_code >= 400:
                            body = (await resp.aread()).decode("utf-8", errors="replace")
                            msg, err_status = _extract_error_message(resp.status_code, body)
                            if resp.status_code == 400:
                                msg = f"{msg} [v{__version__} roles={roles_summary}]"
                            if resp.status_code in {401, 403}:
                                raise VertexAuthError(msg)
                            raise VertexTransportError(
                                msg,
                                status_code=resp.status_code,
                                retryable=resp.status_code in _RETRYABLE_STATUS_CODES,
                                error_status=err_status,
                            )

                        data_lines: list[str] = []
                        async for raw_line in resp.aiter_lines():
                            if self._is_aborted(abort_signal):
                                raise asyncio.CancelledError("Vertex AI request aborted")
                            line = raw_line.rstrip("\r\n")
                            if not line:
                                if data_lines:
                                    raw_json = "\n".join(data_lines).strip()
                                    data_lines.clear()
                                    if raw_json and raw_json != "[DONE]":
                                        chunk = json.loads(raw_json)
                                        if isinstance(chunk, dict):
                                            for event in parse_vertex_chunk(chunk, accumulator):
                                                emitted_any = True
                                                yield event
                                continue
                            if line.startswith("data:"):
                                data_lines.append(line[5:].lstrip())
                        if data_lines:
                            raw_json = "\n".join(data_lines).strip()
                            if raw_json and raw_json != "[DONE]":
                                chunk = json.loads(raw_json)
                                if isinstance(chunk, dict):
                                    for event in parse_vertex_chunk(chunk, accumulator):
                                        emitted_any = True
                                        yield event
                else:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code >= 400:
                        msg, err_status = _extract_error_message(resp.status_code, resp.text)
                        if resp.status_code == 400:
                            msg = f"{msg} [v{__version__} roles={roles_summary}]"
                        if resp.status_code in {401, 403}:
                            raise VertexAuthError(msg)
                        raise VertexTransportError(
                            msg,
                            status_code=resp.status_code,
                            retryable=resp.status_code in _RETRYABLE_STATUS_CODES,
                            error_status=err_status,
                        )
                    chunk = resp.json()
                    if isinstance(chunk, dict):
                        for event in parse_vertex_chunk(chunk, accumulator):
                            emitted_any = True
                            yield event

                # Emit terminal event
                reasoning_sig = encode_thought_signatures(accumulator.thought_signatures)
                usage_dict = accumulator.usage.to_dict() if accumulator.usage else None

                if accumulator.tool_calls:
                    yield {
                        "kind": "tool_call",
                        "tool_calls": [
                            {
                                "call_id": call.call_id,
                                "name": call.name,
                                "arguments": call.arguments,
                            }
                            for call in accumulator.tool_calls
                        ],
                        "reasoning_signature": reasoning_sig,
                        "usage": usage_dict,
                        "finish_reason": accumulator.finish_reason,
                    }
                    return

                yield {
                    "kind": "final",
                    "text": accumulator.text,
                    "reasoning_signature": reasoning_sig,
                    "usage": usage_dict,
                    "finish_reason": accumulator.finish_reason,
                    "grounding_urls": list(accumulator.grounding_urls),
                }
                return

            except VertexAuthError:
                raise
            except VertexTransportError as exc:
                if not exc.retryable or emitted_any or attempt >= retries:
                    raise
                attempt += 1
                await asyncio.sleep(min(8.0, 0.8 * (2 ** (attempt - 1))))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if emitted_any or attempt >= retries:
                    raise VertexTransportError(
                        f"Vertex AI 网络或流式传输异常：{safe_error(exc)}",
                        retryable=True,
                    ) from exc
                attempt += 1
                await asyncio.sleep(min(8.0, 0.8 * (2 ** (attempt - 1))))
