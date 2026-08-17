"""Optional FastAPI HTTP layer for the search service.

Exposes a small REST surface with pagination:

* ``POST /documents``       - index documents (batched)
* ``DELETE /documents``     - delete documents by id
* ``POST /search``          - hybrid/semantic/keyword search (paginated)
* ``GET  /stats``           - index statistics

FastAPI is an optional dependency.  Importing this module without it installed
raises :class:`~brain_search.exceptions.ConfigurationError` only when
:func:`create_app` is called, so the rest of the package remains importable.
"""

from __future__ import annotations

from typing import Any

from .config import SearchConfig
from .exceptions import ConfigurationError, SearchError
from .factory import build_service
from .service import SearchService

try:  # pragma: no cover - exercised only when fastapi is present
    from fastapi import FastAPI, HTTPException, Request  # type: ignore

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    _HAS_FASTAPI = False
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]


def create_app(
    service: SearchService | None = None,
    *,
    config: SearchConfig | None = None,
) -> Any:
    """Build and return a FastAPI application.

    Raises :class:`ConfigurationError` if FastAPI is not installed.
    """
    if not _HAS_FASTAPI:
        raise ConfigurationError(
            "fastapi is not installed. Install it with `pip install fastapi` "
            "to use the HTTP layer."
        )
    svc = service or build_service(config or SearchConfig())
    app = FastAPI(title="brain-search", version="1.0.0")
    app.state.service = svc  # type: ignore[attr-defined]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return svc.handle_stats()

    @app.post("/documents")
    async def index_documents(request: Request) -> dict[str, Any]:
        payload = await request.json()
        try:
            return svc.handle_index(payload)
        except SearchError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/documents")
    async def delete_documents(request: Request) -> dict[str, Any]:
        payload = await request.json()
        try:
            return svc.handle_delete(payload)
        except SearchError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/search")
    async def search(request: Request) -> dict[str, Any]:
        payload = await request.json()
        try:
            return svc.handle_search(payload)
        except SearchError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


__all__ = ["create_app", "_HAS_FASTAPI"]
