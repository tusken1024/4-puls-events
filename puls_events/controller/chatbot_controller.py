"""Contrôleur web du chatbot : expose ``ChatbotService.ask`` en HTTP.

    POST /ask   {"question": "..."}   →   {"answer": "...", "sources": [...]}

Le contrôleur ne contient aucune logique métier : il valide la requête,
appelle le service et renvoie sa réponse, convertie en JSON par FastAPI.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from puls_events.model import ChatbotAnswer
from puls_events.service import ChatbotService


class AskRequest(BaseModel):
    """Corps de la requête ``POST /ask``.

    ``BaseModel`` (bibliothèque Pydantic) valide le JSON reçu : si
    ``question`` manque, n'est pas une chaîne ou est vide, FastAPI répond
    automatiquement ``422 Unprocessable Entity`` avec le détail de l'erreur,
    sans appeler la méthode du contrôleur.
    """

    question: str = Field(min_length=1, examples=["Un concert de jazz ce week-end ?"])


class ChatbotController:
    """Routes HTTP du chatbot, regroupées dans un ``APIRouter``."""

    def __init__(self, chatbot_service: ChatbotService) -> None:
        self._chatbot_service = chatbot_service

        # Un APIRouter est un groupe de routes, ajouté ensuite à l'application
        # (voir ``puls_events/api.py``).
        self.router = APIRouter(tags=["chatbot"])
        # ``response_model`` décrit le JSON renvoyé : FastAPI s'en sert pour
        # convertir ``ChatbotAnswer`` en JSON et pour la documentation /docs.
        self.router.add_api_route("/ask", self.ask, methods=["POST"], response_model=ChatbotAnswer)

    # Méthode « def » et non « async def » : ``ChatbotService.ask`` est
    # bloquant (attente de la réponse du LLM). FastAPI exécute alors la
    # méthode dans un thread séparé, ce qui laisse le serveur répondre aux
    # autres requêtes pendant l'attente. Un « async def » qui appelle du code
    # bloquant bloquerait au contraire tout le serveur.
    def ask(self, request: AskRequest) -> ChatbotAnswer:
        """Pose une question au chatbot et renvoie sa réponse avec les événements sources."""
        try:
            return self._chatbot_service.ask(request.question)
        except ValueError as error:
            # Question composée uniquement d'espaces : refusée par le service.
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
