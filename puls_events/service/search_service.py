"""Service de RECHERCHE : question en texte → chunks les plus pertinents.

C'est la partie « Retrieval » du RAG. L'étape suivante (génération de la
réponse par un LLM) s'appuiera sur ce service.
"""

from __future__ import annotations

import logging

from puls_events.embedding import Embedder
from puls_events.model import SearchResult
from puls_events.storage import VectorStore

DEFAULT_TOP_K = 5

# Un logger par module, nommé d'après le module (``__name__``), par exemple
# « puls_events.service.chatbot_service » : il apparaît dans chaque ligne de log.
logger = logging.getLogger(__name__)


class SearchService:
    """Recherche sémantique dans la base vectorielle."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def search(self, question: str, k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """La question est vectorisée avec le MÊME modèle que les chunks, puis comparée."""
        if not question.strip():
            raise ValueError("la question est vide")

        query_vector = self._embedder.embed_query(question)
        results = self._store.search(query_vector, k)

        # DEBUG : détail utile pour régler la recherche, masqué par défaut (LOG_LEVEL=INFO).
        for result in results:
            logger.debug("Score %.3f : %s", result.score, result.chunk.metadata.get("title"))
        return results
