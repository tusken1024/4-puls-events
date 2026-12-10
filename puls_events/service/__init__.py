"""Couche SERVICE : orchestration des autres couches.

  - ``IndexingService`` : source → chunks → vecteurs → base vectorielle
  - ``SearchService``   : question → chunks les plus proches
  - ``ChatbotService``  : question → recherche → réponse rédigée par le LLM (RAG)
  - ``MetadataService`` : configuration du RAG et nombre de chunks indexés
"""

from puls_events.service.chatbot_service import ChatbotService
from puls_events.service.indexing_service import IndexingInProgressError, IndexingReport, IndexingService
from puls_events.service.metadata_service import MetadataService
from puls_events.service.search_service import SearchService

__all__ = [
    "ChatbotService",
    "IndexingInProgressError",
    "IndexingReport",
    "IndexingService",
    "MetadataService",
    "SearchService",
]
