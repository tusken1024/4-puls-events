"""Application web FastAPI : assemble les contrôleurs.

Lancement : ``uv run 4-puls-events serve`` (voir ``main.py``), puis
  - http://127.0.0.1:8000/docs   documentation interactive (générée par FastAPI)
  - POST http://127.0.0.1:8000/ask
  - GET  http://127.0.0.1:8000/health
"""

from __future__ import annotations

from fastapi import FastAPI

from puls_events.controller import ChatbotController
from puls_events.service import ChatbotService


def create_app(chatbot_service: ChatbotService) -> FastAPI:
    """Crée l'application avec le service reçu en paramètre.

    Le service est passé en paramètre (et non créé ici) : les tests peuvent
    ainsi fournir un chatbot assemblé avec des faux, sans LLM ni base réelle.
    """
    app = FastAPI(
        title="Puls-Events",
        description="Chatbot RAG sur les événements culturels en Essonne",
    )
    app.include_router(ChatbotController(chatbot_service).router)

    # Route de santé : permet de vérifier que le serveur répond (supervision, Docker).
    @app.get("/health", tags=["supervision"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
