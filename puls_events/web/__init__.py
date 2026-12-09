"""Couche WEB : expose les services en HTTP (API REST avec FastAPI).

  - ``ChatbotRoute`` : ``POST /ask`` → ``ChatbotService.ask``

« Route » est le vocabulaire de FastAPI pour un point d'entrée HTTP.
"""

from puls_events.web.chatbot_route import AskRequest, ChatbotRoute

__all__ = ["AskRequest", "ChatbotRoute"]
