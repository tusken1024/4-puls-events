"""Service de RECHERCHE : question en texte → chunks les plus pertinents.

>>> Équivalent Spring : ``@Service SearchService`` (en Spring AI :
>>> ``vectorStore.similaritySearch(query)``).

C'est la partie « Retrieval » du RAG. L'étape suivante (génération de la
réponse par un LLM) s'appuiera sur ce service.
"""

from __future__ import annotations

from puls_events.embedding import Embedder
from puls_events.model import SearchResult
from puls_events.storage import VectorStore

DEFAULT_TOP_K = 5


class SearchService:
    """Recherche sémantique dans la base vectorielle."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def search(self, question: str, k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """La question est vectorisée avec le MÊME modèle que les chunks, puis comparée."""
        if not question.strip():
            raise ValueError("la question est vide")
        return self._store.search(self._embedder.embed_query(question), k)
