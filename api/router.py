"""Single Vercel serverless ASGI entrypoint for all RetinaCare FastAPI routes."""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qsl, urlencode

from backend.main import app as _backend_app

_REWRITE_QUERY_PARAM = "__vc_api_path"


class VercelApiPathMiddleware:
    """Restores multi-segment ``/api/...`` paths forwarded via Vercel rewrites."""

    def __init__(self, asgi_app: Any) -> None:
        self._asgi_app = asgi_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        """Normalize rewritten ``/api/router?__vc_api_path=...`` ASGI scopes."""
        if scope.get("type") in ("http", "websocket"):
            raw_query = scope.get("query_string", b"")
            if isinstance(raw_query, bytes) and _REWRITE_QUERY_PARAM.encode("ascii") in raw_query:
                decoded_query = raw_query.decode("latin-1")
                remaining_params: list[tuple[str, str]] = []
                forwarded_path: str | None = None

                for key, value in parse_qsl(decoded_query, keep_blank_values=True):
                    if key == _REWRITE_QUERY_PARAM:
                        forwarded_path = value
                    else:
                        remaining_params.append((key, value))

                if forwarded_path is not None:
                    trimmed = forwarded_path.lstrip("/")
                    restored_path = f"/api/{trimmed}" if trimmed else "/api"
                    updated_scope = dict(scope)
                    updated_scope["path"] = restored_path
                    updated_scope["raw_path"] = restored_path.encode("utf-8")
                    updated_scope["query_string"] = urlencode(remaining_params).encode("ascii")
                    scope = updated_scope

        await self._asgi_app(scope, receive, send)


app = VercelApiPathMiddleware(_backend_app)
