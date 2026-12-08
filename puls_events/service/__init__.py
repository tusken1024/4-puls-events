"""Couche SERVICE : orchestration des autres couches.

  - ``IndexingService`` : source → chunks → vecteurs → base vectorielle
  - ``SearchService``   : question → chunks les plus proches
  - ``ChatbotService``  : question → réponse du LLM (passe-plat, sans recherche)
"""

from puls_events.service.chatbot_service import ChatbotService
from puls_events.service.indexing_service import IndexingReport, IndexingService
from puls_events.service.search_service import SearchService

__all__ = ["ChatbotService", "IndexingReport", "IndexingService", "SearchService"]
