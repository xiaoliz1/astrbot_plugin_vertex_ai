"""Vertex AI HTTP/SSE transport package."""

from .auth import VertexAuthConfig, VertexAuthenticator
from .client import VertexTransportClient
from .converter import (
    astrbot_tools_to_vertex,
    build_generate_content_request,
    build_vertex_contents,
)
from .types import VertexResponse, VertexToolCall, VertexUsage

__all__ = [
    "VertexAuthConfig",
    "VertexAuthenticator",
    "VertexResponse",
    "VertexToolCall",
    "VertexTransportClient",
    "VertexUsage",
    "astrbot_tools_to_vertex",
    "build_generate_content_request",
    "build_vertex_contents",
]
