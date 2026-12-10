"""Couche WEB : expose les services en HTTP (API REST avec FastAPI).

  - ``ChatbotRoute`` : ``POST /ask`` → ``ChatbotService.ask``
  - ``IndexRoute``    : ``POST /rebuild``  → ``IndexingService.index_all``
  - ``MetadataRoute`` : ``GET /metadata``  → ``MetadataService.get_metadata``

« Route » est le vocabulaire de FastAPI pour un point d'entrée HTTP.
"""

from puls_events.web.chatbot_route import AskRequest, ChatbotRoute
from puls_events.web.index_route import IndexRoute
from puls_events.web.metadata_route import MetadataRoute

__all__ = ["AskRequest", "ChatbotRoute", "IndexRoute", "MetadataRoute"]
