"""Routes web du chatbot : exposent ``ChatbotService.ask`` en HTTP.

    POST /ask   {"question": "..."}   →   {"answer": "...", "sources": [...]}

La route ne contient aucune logique métier : elle valide la requête,
appelle le service et renvoie sa réponse, convertie en JSON par FastAPI.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from puls_events.model import ChatbotAnswer
from puls_events.service import ChatbotService


class AskRequest(BaseModel):
    """Corps de la requête ``POST /ask``, validé par Pydantic.

    Question absente, vide ou faite uniquement de blancs → erreur ``422``.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, examples=["Un concert de jazz ce week-end ?"])


class ChatbotRoute:
    """Routes HTTP du chatbot, regroupées dans un ``APIRouter``."""

    def __init__(self, chatbot_service: ChatbotService) -> None:
        self._chatbot_service = chatbot_service

        self.router = APIRouter(tags=["chatbot"])
        self.router.add_api_route("/ask", self.ask, methods=["POST"], response_model=ChatbotAnswer)

    def ask(self, request: AskRequest) -> ChatbotAnswer:
        """Pose une question au chatbot et renvoie sa réponse avec les événements sources."""
        return self._chatbot_service.ask(request.question)
