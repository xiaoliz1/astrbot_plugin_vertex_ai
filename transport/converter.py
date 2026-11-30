"""Converters between AstrBot messages/tools and Vertex AI Gemini REST payloads."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from ..model_catalog import VertexModelInfo, build_thinking_config

_THOUGHT_SIG_TYPE = "vertex_thought_signatures"
_MAX_INLINE_BYTES = 20 * 1024 * 1024
_DATA_URI_RE = re.compile(
    r"^data:([a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+);base64,([A-Za-z0-9+/=\r\n]+)$",
    re.IGNORECASE,
)

_SAFETY_CATEGORIES = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
    "HARM_CATEGORY_CIVIC_INTEGRITY",
)


def _as_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    for method_name in ("model_dump_for_context", "model_dump"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                dumped = method()
            except Exception:
                return None
            return dumped if isinstance(dumped, dict) else None
    return None


def content_text(value: Any) -> str:
    """Extract plain visible text from strings, dicts, or AstrBot content parts."""

    if isinstance(value, str):
        return value
    value_dict = _as_dict(value)
    if value_dict is not None:
        text = value_dict.get("text")
        return text if isinstance(text, str) else ""
    if isinstance(value, list):
        return "".join(content_text(item) for item in value)
    return ""


def _safe_label(value: Any, default: str = "附件") -> str:
    if not isinstance(value, str):
        return default
    label = " ".join(value.split()).strip()
    return label[:256] or default


def _media_ref(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if not isinstance(value, dict):
        return None
    for key in ("url", "data", "image_url", "audio_url", "file_url"):
        candidate = value.get(key)
        if isinstance(candidate, dict):
            candidate = candidate.get("url") or candidate.get("data")
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _local_path(value: str) -> Path | None:
    parsed = urlsplit(value)
    if parsed.scheme in {"http", "https", "data", "gs"}:
        return None
    if parsed.scheme == "file":
        if parsed.netloc not in {"", "localhost"}:
            return None
        path_value = unquote(parsed.path)
        if len(path_value) >= 3 and path_value[0] == "/" and path_value[2] == ":":
            path_value = path_value[1:]
        return Path(path_value)
    if parsed.scheme and not (len(parsed.scheme) == 1 and value[1:3] in {":\\", ":/"}):
        return None
    return Path(value)


def _detect_mime(payload: bytes, filename: str, fallback: str) -> str:
    signatures = (
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
        (b"%PDF-", "application/pdf"),
        (b"ID3", "audio/mpeg"),
        (b"OggS", "audio/ogg"),
        (b"fLaC", "audio/flac"),
    )
    for sig, mime in signatures:
        if payload.startswith(sig):
            return mime
    if payload.startswith(b"RIFF") and len(payload) >= 12:
        if payload[8:12] == b"WEBP":
            return "image/webp"
        if payload[8:12] == b"WAVE":
            return "audio/wav"
    guessed = mimetypes.guess_type(filename)[0]
    return guessed or fallback


def _media_to_vertex_part(ref: str, *, default_mime: str = "image/jpeg") -> dict[str, Any] | None:
    """Convert a data URI, URL, gs:// URI, or local path into a Vertex AI Part."""

    ref = ref.strip()
    if not ref:
        return None

    match = _DATA_URI_RE.fullmatch(ref)
    if match:
        mime_type = match.group(1).lower()
        b64_data = re.sub(r"\s+", "", match.group(2))
        return {"inlineData": {"mimeType": mime_type, "data": b64_data}}

    if ref.startswith(("http://", "https://", "gs://")):
        guessed = mimetypes.guess_type(urlsplit(ref).path)[0] or default_mime
        return {"fileData": {"mimeType": guessed, "fileUri": ref}}

    path = _local_path(ref)
    if path is None:
        return None
    try:
        if not path.is_file() or path.stat().st_size > _MAX_INLINE_BYTES:
            return None
        payload = path.read_bytes()
    except (OSError, ValueError):
        return None
    if not payload:
        return None
    mime_type = _detect_mime(payload, path.name, default_mime)
    encoded = base64.b64encode(payload).decode("ascii")
    return {"inlineData": {"mimeType": mime_type, "data": encoded}}


def _attachment_marker(part: dict[str, Any]) -> str | None:
    part_type = str(part.get("type") or "").lower()
    if part_type in {"reply", "quote", "quoted_message"}:
        quoted = part.get("message_str") or part.get("text") or part.get("content")
        if isinstance(quoted, str) and quoted.strip():
            return f"[引用消息]\n{quoted.strip()[:4000]}"
        return "[引用消息]"
    if part_type in {"file", "input_file", "file_url", "file_attachment", "document"}:
        name = part.get("filename") or part.get("file_name") or part.get("name") or part.get("title")
        return f"[文件附件：{_safe_label(name)}]"
    if part_type in {"video", "input_video", "video_url"}:
        name = part.get("filename") or part.get("file_name") or part.get("name")
        return f"[视频附件：{_safe_label(name)}]"
    if part_type in {"at", "mention"}:
        target = part.get("name") or part.get("qq") or part.get("target")
        return f"[@{_safe_label(target, '成员')}]"
    if part_type in {"face", "emoji", "sticker"}:
        label = part.get("name") or part.get("id") or part.get("face_id")
        return f"[表情：{_safe_label(label)}]"
    if part_type in {"location", "geo"}:
        label = part.get("title") or part.get("address") or part.get("name")
        return f"[位置：{_safe_label(label)}]"
    if part_type in {"forward", "forward_message", "node"}:
        return "[转发消息]"
    text = part.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()[:4000]
    return None


def _extract_thought_signatures(content: Any) -> list[str]:
    """Recover opaque Gemini thoughtSignatures persisted by AstrBot."""

    items = content if isinstance(content, list) else [content]
    signatures: list[str] = []
    for raw in items:
        part = _as_dict(raw)
        if not part or part.get("type") != "think":
            continue
        encrypted = part.get("encrypted")
        if not isinstance(encrypted, str):
            continue
        try:
            state = json.loads(encrypted)
        except (TypeError, ValueError):
            continue
        if isinstance(state, dict) and state.get("type") == _THOUGHT_SIG_TYPE:
            sigs = state.get("signatures")
            if isinstance(sigs, list):
                signatures.extend(s for s in sigs if isinstance(s, str) and s)
    return signatures


def encode_thought_signatures(signatures: list[str]) -> str | None:
    """Serialize opaque Gemini thoughtSignatures into AstrBot's reasoning_signature."""

    cleaned = [s for s in signatures if isinstance(s, str) and s]
    if not cleaned:
        return None
    return json.dumps({"type": _THOUGHT_SIG_TYPE, "signatures": cleaned}, ensure_ascii=False)


def _content_to_vertex_parts(value: Any, *, allow_media: bool = True) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"text": value}] if value else []

    value_dict = _as_dict(value)
    if value_dict is not None:
        value = [value_dict]
    if not isinstance(value, list):
        return []

    parts: list[dict[str, Any]] = []
    for raw_part in value:
        part = _as_dict(raw_part)
        if part is None:
            continue
        part_type = str(part.get("type") or "").lower()
        if part_type in {"think", "reasoning"}:
            continue
        if part_type in {"text", "input_text", "output_text"}:
            text = part.get("text")
            if isinstance(text, str) and text:
                parts.append({"text": text})
            continue
        if allow_media and part_type in {"image", "image_url", "input_image", "local_image", "localimage"}:
            ref = _media_ref(part.get("image_url") or part.get("url") or part)
            if ref:
                media_part = _media_to_vertex_part(ref, default_mime="image/jpeg")
                if media_part:
                    parts.append(media_part)
                    continue
        if allow_media and part_type in {"audio", "audio_url", "input_audio", "record", "voice"}:
            ref = _media_ref(part.get("audio_url") or part.get("url") or part)
            if ref:
                media_part = _media_to_vertex_part(ref, default_mime="audio/mpeg")
                if media_part:
                    parts.append(media_part)
                    continue
        marker = _attachment_marker(part)
        if marker:
            parts.append({"text": marker})
    return parts


def _tool_result_messages(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    entries = value if isinstance(value, list) else [value]
    result: list[dict[str, Any]] = []
    for entry in entries:
        converter = getattr(entry, "to_openai_messages", None)
        if callable(converter):
            try:
                messages = converter()
            except Exception:
                messages = []
            if isinstance(messages, list):
                result.extend(m for m in messages if isinstance(m, dict))
            continue
        if isinstance(entry, dict) and entry.get("role") in {"assistant", "tool"}:
            result.append(entry)
    return result


def _parse_tool_calls(
    tool_calls: Any,
    thought_signatures: list[str],
    call_id_to_name: dict[str, str],
) -> list[dict[str, Any]]:
    if not isinstance(tool_calls, list):
        return []
    parts: list[dict[str, Any]] = []
    for idx, call in enumerate(tool_calls):
        call_dict = _as_dict(call)
        if call_dict is None:
            continue
        function = call_dict.get("function") if isinstance(call_dict.get("function"), dict) else call_dict
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        call_id = call_dict.get("id") or call_dict.get("call_id")
        if isinstance(call_id, str) and call_id:
            call_id_to_name[call_id] = name
        raw_args = function.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except ValueError:
                args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        part: dict[str, Any] = {
            "functionCall": {
                "name": name,
                "args": args if isinstance(args, dict) else {},
            }
        }
        if idx < len(thought_signatures):
            part["thoughtSignature"] = thought_signatures[idx]
        elif thought_signatures and idx == 0:
            part["thoughtSignature"] = thought_signatures[0]
        parts.append(part)
    return parts


def _parse_tool_response_value(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        stripped = content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                pass
        return {"result": content}
    text = content_text(content)
    if text:
        return {"result": text}
    return {"result": "" if content is None else str(content)}


def _merge_consecutive_roles(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for item in contents:
        parts = item.get("parts")
        if not parts:
            continue
        if merged and merged[-1]["role"] == item["role"]:
            merged[-1]["parts"].extend(parts)
        else:
            merged.append({"role": item["role"], "parts": list(parts)})
    return merged


def _deduplicate_media(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for content in reversed(contents):
        kept_parts: list[dict[str, Any]] = []
        for part in reversed(content.get("parts", [])):
            media_key: str | None = None
            if "inlineData" in part and isinstance(part["inlineData"], dict):
                data = str(part["inlineData"].get("data", ""))
                mime = str(part["inlineData"].get("mimeType", ""))
                if data:
                    media_key = f"inline:{mime}:{hashlib.sha256(data.encode('ascii', 'ignore')).hexdigest()}"
            elif "fileData" in part and isinstance(part["fileData"], dict):
                uri = str(part["fileData"].get("fileUri", ""))
                if uri:
                    media_key = f"file:{uri}"
            if media_key:
                if media_key in seen:
                    continue
                seen.add(media_key)
            kept_parts.append(part)
        kept_parts.reverse()
        if kept_parts:
            normalized.append({"role": content["role"], "parts": kept_parts})
    normalized.reverse()
    return normalized


def build_vertex_contents(
    *,
    contexts: list[Any] | None = None,
    prompt: str | None = None,
    system_prompt: str | None = None,
    extra_user_content_parts: list[Any] | None = None,
    image_urls: list[str] | None = None,
    audio_urls: list[str] | None = None,
    tool_calls_result: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Convert AstrBot conversation inputs into (system_instruction, vertex_contents)."""

    system_chunks: list[str] = []
    if system_prompt and system_prompt.strip():
        system_chunks.append(system_prompt.strip())

    raw_contents: list[dict[str, Any]] = []
    call_id_to_name: dict[str, str] = {}

    for raw_msg in contexts or []:
        msg = _as_dict(raw_msg)
        if msg is None:
            continue
        role = msg.get("role")
        if role in {"system", "developer"}:
            sys_text = content_text(msg.get("content")).strip()
            if sys_text and sys_text not in system_chunks:
                system_chunks.append(sys_text)
            continue

        if role == "user":
            parts = _content_to_vertex_parts(msg.get("content"), allow_media=True)
            if parts:
                raw_contents.append({"role": "user", "parts": parts})
            continue

        if role == "assistant":
            thought_sigs = _extract_thought_signatures(msg.get("content"))
            parts = _content_to_vertex_parts(msg.get("content"), allow_media=False)
            parts.extend(_parse_tool_calls(msg.get("tool_calls"), thought_sigs, call_id_to_name))
            if parts:
                raw_contents.append({"role": "model", "parts": parts})
            continue

        if role in {"tool", "function"}:
            call_id = str(msg.get("tool_call_id") or "")
            fn_name = str(msg.get("name") or call_id_to_name.get(call_id) or "tool")
            response_obj = _parse_tool_response_value(msg.get("content"))
            raw_contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": fn_name,
                                "response": response_obj,
                            }
                        }
                    ],
                }
            )

    # Latest user turn (prompt + extra parts + explicit image_urls / audio_urls)
    latest_parts: list[dict[str, Any]] = []
    if prompt and prompt.strip():
        latest_parts.append({"text": prompt})
    if extra_user_content_parts:
        latest_parts.extend(_content_to_vertex_parts(extra_user_content_parts, allow_media=True))
    for url in image_urls or []:
        if isinstance(url, str) and url.strip():
            media = _media_to_vertex_part(url, default_mime="image/jpeg")
            if media:
                latest_parts.append(media)
            else:
                latest_parts.append({"text": "[图片附件]"})
    for url in audio_urls or []:
        if isinstance(url, str) and url.strip():
            media = _media_to_vertex_part(url, default_mime="audio/mpeg")
            if media:
                latest_parts.append(media)
            else:
                latest_parts.append({"text": "[音频附件]"})

    if latest_parts:
        raw_contents.append({"role": "user", "parts": latest_parts})

    # Append explicit tool_calls_result if AstrBot supplied it outside contexts
    for msg in _tool_result_messages(tool_calls_result):
        role = msg.get("role")
        if role == "assistant":
            parts = _parse_tool_calls(msg.get("tool_calls"), [], call_id_to_name)
            if parts:
                raw_contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            fn_name = str(msg.get("name") or call_id_to_name.get(call_id) or "tool")
            response_obj = _parse_tool_response_value(msg.get("content"))
            raw_contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": fn_name,
                                "response": response_obj,
                            }
                        }
                    ],
                }
            )

    contents = _merge_consecutive_roles(_deduplicate_media(raw_contents))

    # Vertex AI requires the conversation to start with a user turn.
    if contents and contents[0]["role"] == "model":
        contents.insert(0, {"role": "user", "parts": [{"text": "(上下文继续)"}]})

    # Vertex AI strictly rejects requests ending with a model turn (HTTP 400).
    # If an orphan assistant/model turn is at the tail (e.g. empty prompt,
    # unfulfilled functionCall, or continuation call), sanitize it so the
    # request always terminates on a valid user turn.
    if contents and contents[-1]["role"] == "model":
        tail_parts = [
            part for part in contents[-1].get("parts", []) if "functionCall" not in part
        ]
        if tail_parts:
            contents[-1]["parts"] = tail_parts
            contents.append({"role": "user", "parts": [{"text": "请继续。"}]})
        else:
            contents.pop()
            if contents and contents[-1]["role"] == "model":
                contents.append({"role": "user", "parts": [{"text": "请继续。"}]})

    if not contents:
        contents = [{"role": "user", "parts": [{"text": "Hello"}]}]

    return "\n\n".join(system_chunks), contents


def _sanitize_json_schema(schema: Any) -> dict[str, Any]:
    """Recursively strip OpenAI-only JSON Schema keys rejected by Vertex AI."""

    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    allowed_keys = {
        "type",
        "format",
        "description",
        "nullable",
        "enum",
        "items",
        "properties",
        "required",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
    }
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in allowed_keys or value is None:
            continue
        if key == "type":
            if isinstance(value, list):
                non_null = [t for t in value if t != "null"]
                cleaned["type"] = str(non_null[0] if non_null else "string").upper()
                if "null" in value:
                    cleaned["nullable"] = True
            else:
                cleaned["type"] = str(value).upper()
        elif key == "properties" and isinstance(value, dict):
            cleaned["properties"] = {
                str(prop_name): _sanitize_json_schema(prop_val)
                for prop_name, prop_val in value.items()
                if isinstance(prop_val, dict)
            }
        elif key == "items" and isinstance(value, dict):
            cleaned["items"] = _sanitize_json_schema(value)
        elif key == "required" and isinstance(value, list):
            cleaned["required"] = [str(item) for item in value if isinstance(item, str)]
        elif key == "enum" and isinstance(value, list):
            cleaned["enum"] = [str(item) for item in value]
        else:
            cleaned[key] = value

    if "type" not in cleaned:
        cleaned["type"] = "OBJECT" if "properties" in cleaned else "STRING"
    return cleaned


def astrbot_tools_to_vertex(tools: Any) -> list[dict[str, Any]]:
    """Convert AstrBot ToolSet / OpenAI function schemas to Vertex AI functionDeclarations."""

    if tools is None:
        return []
    try:
        source = tools.openai_schema()
    except AttributeError:
        source = tools if isinstance(tools, list) else []

    declarations: list[dict[str, Any]] = []
    for item in source:
        if not isinstance(item, dict):
            continue
        function = item.get("function") if isinstance(item.get("function"), dict) else item
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        decl: dict[str, Any] = {
            "name": name.strip(),
            "description": str(function.get("description") or ""),
        }
        params = function.get("parameters")
        if isinstance(params, dict):
            sanitized = _sanitize_json_schema(params)
            if sanitized.get("properties"):
                decl["parameters"] = sanitized
        declarations.append(decl)
    return declarations


def build_generate_content_request(
    *,
    model_info: VertexModelInfo,
    system_instruction: str,
    contents: list[dict[str, Any]],
    function_declarations: list[dict[str, Any]] | None = None,
    tool_choice: str = "auto",
    thinking_mode: str = "auto",
    thinking_budget: int = -1,
    enable_google_search: bool = False,
    safety_threshold: str = "DEFAULT",
    request_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a complete Vertex AI ``generateContent`` / ``streamGenerateContent`` JSON body."""

    payload: dict[str, Any] = {"contents": contents}

    if system_instruction and system_instruction.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_instruction.strip()}]}

    generation_config: dict[str, Any] = {}
    opts = request_options or {}
    if "temperature" in opts:
        generation_config["temperature"] = float(opts["temperature"])
    if "top_p" in opts:
        generation_config["topP"] = float(opts["top_p"])
    if "max_output_tokens" in opts:
        generation_config["maxOutputTokens"] = int(opts["max_output_tokens"])
    if "stop" in opts and isinstance(opts["stop"], list) and opts["stop"]:
        generation_config["stopSequences"] = [str(s) for s in opts["stop"][:5]]
    if "response_mime_type" in opts:
        generation_config["responseMimeType"] = str(opts["response_mime_type"])
    if "response_schema" in opts:
        generation_config["responseSchema"] = _sanitize_json_schema(opts["response_schema"])

    thinking_cfg = build_thinking_config(
        model_info,
        thinking_mode=thinking_mode,
        thinking_budget=thinking_budget,
    )
    if thinking_cfg is not None:
        generation_config["thinkingConfig"] = thinking_cfg

    if generation_config:
        payload["generationConfig"] = generation_config

    tools_list: list[dict[str, Any]] = []
    if function_declarations:
        tools_list.append({"functionDeclarations": function_declarations})
        mode_map = {"auto": "AUTO", "required": "ANY", "none": "NONE"}
        fc_mode = mode_map.get((tool_choice or "auto").lower(), "AUTO")
        payload["toolConfig"] = {"functionCallingConfig": {"mode": fc_mode}}
    elif enable_google_search and model_info.supports_google_search:
        tools_list.append({"googleSearch": {}})

    if tools_list:
        payload["tools"] = tools_list

    threshold = (safety_threshold or "DEFAULT").strip().upper()
    if threshold and threshold != "DEFAULT":
        payload["safetySettings"] = [
            {"category": category, "threshold": threshold}
            for category in _SAFETY_CATEGORIES
        ]

    return payload
