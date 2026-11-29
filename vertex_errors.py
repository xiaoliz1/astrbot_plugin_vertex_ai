"""Error hierarchy and secret redaction for the Vertex AI AstrBot plugin."""

from __future__ import annotations

import re


class VertexPluginError(RuntimeError):
    """Base error for Vertex AI plugin failures."""


class VertexAuthError(VertexPluginError):
    """Raised when Vertex AI credentials or API keys are missing or invalid."""


class VertexCapabilityError(VertexPluginError):
    """Raised when a requested option or payload is unsupported."""


class VertexTransportError(VertexPluginError):
    """Raised on Vertex AI HTTP/SSE transport or API errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        error_status: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.error_status = error_status


_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Google API keys (AIza...) and Vertex Express keys (AQ.Ab8RN...)
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAQ\.[0-9A-Za-z\-_\.]{20,}\b"), "[REDACTED_API_KEY]"),
    # OAuth2 Bearer tokens (ya29....)
    (re.compile(r"\bya29\.[0-9A-Za-z\-_\.]{20,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?i)(Bearer\s+)[0-9A-Za-z\-_\.~+/=]{16,}"), r"\1[REDACTED_TOKEN]"),
    # Query string key=...
    (re.compile(r"(?i)([?&](?:key|api_key|access_token)=)[^&\s]+"), r"\1[REDACTED]"),
    # Header x-goog-api-key: ...
    (re.compile(r"(?i)(x-goog-api-key\s*[:=]\s*)[^\s,;\"']+"), r"\1[REDACTED]"),
    # PEM private keys inside service account JSON
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Inline JSON private_key field
    (
        re.compile(r'("private_key"\s*:\s*")([^"]+)(")'),
        r"\1[REDACTED_PRIVATE_KEY]\3",
    ),
)


def redact_secrets(text: str) -> str:
    """Strip API keys, OAuth tokens, and service-account private keys from text."""

    result = text
    for pattern, replacement in _REDACTION_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def safe_error(exc: BaseException | str, *, max_len: int = 400) -> str:
    """Return a concise, secret-redacted error message safe for chat and WebUI."""

    raw = str(exc).strip() or exc.__class__.__name__
    redacted = redact_secrets(raw)
    single_line = " ".join(redacted.splitlines()).strip()
    if len(single_line) > max_len:
        return single_line[: max_len - 3] + "..."
    return single_line
