"""Application web FastAPI : assemble les routes.

Lancement : ``uv run puls serve`` (voir ``main.py``), puis
  - http://127.0.0.1:8000/docs   documentation interactive (générée par FastAPI)
  - POST http://127.0.0.1:8000/ask
  - GET  http://127.0.0.1:8000/health
"""

from __future__ import annotations

from fastapi import FastAPI

from puls_events.web import ChatbotRoute
from puls_events.service import ChatbotService


def create_app(chatbot_service: ChatbotService) -> FastAPI:
    """Crée l'application FastAPI avec le service injecté."""
    app = FastAPI(
        title="Puls",
        description="Chatbot RAG sur les événements culturels en Essonne",
    )
    app.include_router(ChatbotRoute(chatbot_service).router)

    @app.get("/health", tags=["supervision"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
