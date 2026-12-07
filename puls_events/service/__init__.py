"""Couche SERVICE : orchestration des autres couches.

  - ``IndexingService`` : source → chunks → vecteurs → base vectorielle
  - ``SearchService``   : question → chunks les plus proches
  - ``ChatbotService``  : question → chunks les plus proches → réponse du LLM (RAG)
  - ``EvaluationService`` : questions de test → réponses du chatbot → scores
"""

from puls_events.service.chatbot_service import ChatbotAnswer, ChatbotService
from puls_events.service.evaluation_service import EvaluationService
from puls_events.service.indexing_service import IndexingReport, IndexingService
from puls_events.service.search_service import SearchService

__all__ = ["ChatbotAnswer", "ChatbotService", "EvaluationService", "IndexingReport", "IndexingService", "SearchService"]
