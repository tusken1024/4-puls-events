"""Application web FastAPI : assemble les routes.

Lancement : ``uv run puls serve`` (voir ``main.py``), puis
  - http://127.0.0.1:8000/docs   documentation interactive (générée par FastAPI)
  - POST http://127.0.0.1:8000/ask
  - POST http://127.0.0.1:8000/rebuild
  - GET  http://127.0.0.1:8000/metadata
  - GET  http://127.0.0.1:8000/health
"""

from __future__ import annotations

from fastapi import FastAPI

from puls_events.service import ChatbotService, IndexingService, MetadataService
from puls_events.web import ChatbotRoute, IndexRoute, MetadataRoute


def create_app(
    chatbot_service: ChatbotService,
    indexing_service: IndexingService,
    metadata_service: MetadataService,
) -> FastAPI:
    """Crée l'application FastAPI avec les services injectés."""
    app = FastAPI(
        title="Puls",
        description="Chatbot RAG sur les événements culturels en Essonne",
    )
    app.include_router(ChatbotRoute(chatbot_service).router)
    app.include_router(IndexRoute(indexing_service).router)
    app.include_router(MetadataRoute(metadata_service).router)

    @app.get("/health", tags=["supervision"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
