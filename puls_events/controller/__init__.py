"""Couche CONTROLLER : expose les services en HTTP (API REST avec FastAPI).

  - ``ChatbotController`` : ``POST /ask`` → ``ChatbotService.ask``
"""

from puls_events.controller.chatbot_controller import AskRequest, ChatbotController

__all__ = ["AskRequest", "ChatbotController"]
