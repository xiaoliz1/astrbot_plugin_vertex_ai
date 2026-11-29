"""Vertex AI authentication supporting Express API Key, Service Account JSON, and ADC."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..vertex_errors import VertexAuthError

_CLOUD_PLATFORM_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)


@dataclass(frozen=True)
class VertexAuthConfig:
    """Normalized Vertex AI authentication configuration."""

    auth_mode: str = "express_api_key"
    api_key: str = ""
    project_id: str = ""
    location: str = "global"
    service_account_json_path: str = ""
    service_account_json_inline: str = ""

    def resolved_location(self) -> str:
        loc = (self.location or "global").strip()
        return loc or "global"


class VertexAuthenticator:
    """Builds Vertex AI endpoint URLs and authentication headers."""

    def __init__(self, config: VertexAuthConfig) -> None:
        self.config = config
        self._credentials: Any = None
        self._resolved_project_id: str | None = None
        self._lock = asyncio.Lock()

    def update_config(self, config: VertexAuthConfig) -> None:
        self.config = config
        self._credentials = None
        self._resolved_project_id = None

    def _effective_project_id(self) -> str:
        project = (self.config.project_id or "").strip()
        if project:
            return project
        if self._resolved_project_id:
            return self._resolved_project_id
        for env_name in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT", "GCP_PROJECT"):
            env_val = os.environ.get(env_name, "").strip()
            if env_val:
                return env_val
        return ""

    def build_endpoint_url(self, model_id: str, *, stream: bool = True) -> str:
        """Construct the Vertex AI REST endpoint URL for the active auth mode."""

        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        mode = self.config.auth_mode

        if mode == "express_api_key":
            return (
                f"https://aiplatform.googleapis.com/v1/publishers/google/"
                f"models/{model_id}:{action}"
            )

        project = self._effective_project_id()
        if not project:
            raise VertexAuthError(
                "Vertex AI 缺少 project_id。请在插件设置中填写 Google Cloud Project ID，"
                "或使用包含 project_id 的服务账号 JSON。"
            )
        location = self.config.resolved_location()
        if location == "global":
            host = "https://aiplatform.googleapis.com"
        else:
            host = f"https://{location}-aiplatform.googleapis.com"
        return (
            f"{host}/v1/projects/{project}/locations/{location}/"
            f"publishers/google/models/{model_id}:{action}"
        )

    def _load_oauth_credentials_sync(self) -> tuple[Any, str | None]:
        try:
            import google.auth
            from google.auth.transport.requests import Request
            from google.oauth2 import service_account
        except ImportError as exc:
            raise VertexAuthError(
                "当前鉴权模式需要 google-auth 依赖。请运行 `pip install google-auth` 或重启 AstrBot 安装依赖。"
            ) from exc

        mode = self.config.auth_mode
        project_id: str | None = None

        if mode == "service_account":
            info: dict[str, Any] | None = None
            inline = (self.config.service_account_json_inline or "").strip()
            path_str = (self.config.service_account_json_path or "").strip()
            if inline:
                try:
                    info = json.loads(inline)
                except ValueError as exc:
                    raise VertexAuthError("service_account_json_inline 不是有效的 JSON 格式。") from exc
            elif path_str:
                path = Path(path_str)
                if not path.is_file():
                    raise VertexAuthError(f"找不到服务账号密钥文件：{path_str}")
                try:
                    info = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise VertexAuthError(f"无法读取或解析服务账号密钥文件：{path_str}") from exc
            else:
                raise VertexAuthError(
                    "已选择 service_account 模式，请填写 service_account_json_path 或 service_account_json_inline。"
                )

            if not isinstance(info, dict) or not info.get("private_key") or not info.get("client_email"):
                raise VertexAuthError("服务账号 JSON 缺少必要字段（client_email / private_key）。")
            project_id = str(info.get("project_id") or "").strip() or None
            creds = service_account.Credentials.from_service_account_info(
                info,
                scopes=list(_CLOUD_PLATFORM_SCOPES),
            )
        elif mode == "adc":
            try:
                creds, detected_project = google.auth.default(scopes=list(_CLOUD_PLATFORM_SCOPES))
            except Exception as exc:
                raise VertexAuthError(
                    "ADC 凭证加载失败。请配置 GOOGLE_APPLICATION_CREDENTIALS 环境变量，"
                    "或在运行环境中执行 `gcloud auth application-default login`。"
                ) from exc
            project_id = str(detected_project or "").strip() or None
        else:
            raise VertexAuthError(f"不支持的 Vertex AI 鉴权模式：{mode}")

        if not creds.valid or not creds.token:
            creds.refresh(Request())
        return creds, project_id

    def _refresh_token_sync(self) -> str:
        from google.auth.transport.requests import Request

        if self._credentials is None:
            creds, detected_project = self._load_oauth_credentials_sync()
            self._credentials = creds
            if detected_project:
                self._resolved_project_id = detected_project
        elif not self._credentials.valid or not self._credentials.token:
            self._credentials.refresh(Request())

        token = getattr(self._credentials, "token", None)
        if not isinstance(token, str) or not token:
            raise VertexAuthError("未能从 Google Cloud 凭证获取有效的 Access Token。")
        return token

    async def get_headers(self) -> dict[str, str]:
        """Return HTTP headers containing the active Vertex AI credentials."""

        mode = self.config.auth_mode
        if mode == "express_api_key":
            api_key = (self.config.api_key or "").strip()
            if not api_key:
                raise VertexAuthError(
                    "未配置 Vertex AI API Key。请在插件设置或 WebUI 中填写 api_key。"
                )
            return {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            }

        async with self._lock:
            token = await asyncio.to_thread(self._refresh_token_sync)
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }

    def status_summary(self) -> dict[str, Any]:
        """Return a non-secret summary suitable for status commands and WebUI."""

        mode = self.config.auth_mode
        configured = False
        detail = ""
        if mode == "express_api_key":
            key = (self.config.api_key or "").strip()
            configured = bool(key)
            detail = f"API Key 已配置（长度 {len(key)}）" if configured else "未配置 Vertex AI API Key"
        elif mode == "service_account":
            has_inline = bool((self.config.service_account_json_inline or "").strip())
            path_str = (self.config.service_account_json_path or "").strip()
            has_file = bool(path_str and Path(path_str).is_file())
            configured = has_inline or has_file
            if has_inline:
                detail = "已配置内联 Service Account JSON"
            elif has_file:
                detail = f"已配置 Service Account 文件：{Path(path_str).name}"
            else:
                detail = "未配置有效的 Service Account JSON"
        elif mode == "adc":
            env_cred = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
            configured = bool(self._effective_project_id())
            detail = (
                f"ADC（GOOGLE_APPLICATION_CREDENTIALS={Path(env_cred).name}）"
                if env_cred
                else "ADC（系统默认凭据 / gcloud / GCE Metadata）"
            )

        return {
            "authMode": mode,
            "configured": configured,
            "projectId": self._effective_project_id() or ("(Express Mode)" if mode == "express_api_key" else ""),
            "location": "(Express Mode)" if mode == "express_api_key" else self.config.resolved_location(),
            "detail": detail,
        }
