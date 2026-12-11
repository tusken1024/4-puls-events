"""Service de RECHERCHE : question en texte → chunks les plus pertinents.

C'est la partie « Retrieval » du RAG.

Avec une période (« ce week-end »…), la base renvoie d'abord
``DATE_FILTER_CANDIDATES`` chunks proches de la question ; seuls ceux dont
l'événement a lieu pendant la période sont gardés. Le test se fait sur la
première et la dernière date de l'événement (métadonnées du chunk).
"""

from __future__ import annotations

import logging
from datetime import date, datetime

from puls_events.embedding import Embedder
from puls_events.model import Chunk, Period, SearchResult
from puls_events.storage import VectorStore

DEFAULT_TOP_K = 5
DATE_FILTER_CANDIDATES = 10  # chunks demandés à la base avant le filtre par période

logger = logging.getLogger(__name__)


class SearchService:
    """Recherche sémantique dans la base vectorielle, filtrée par période si besoin."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def search(self, question: str, k: int = DEFAULT_TOP_K, period: Period | None = None) -> list[SearchResult]:
        """La question est vectorisée avec le MÊME modèle que les chunks, puis comparée."""
        if not question.strip():
            raise ValueError("la question est vide")

        query_vector = self._embedder.embed_query(question)
        if period is None:
            results = self._store.search(query_vector, k)
        else:
            candidates = self._store.search(query_vector, max(k, DATE_FILTER_CANDIDATES))
            results = []
            for candidate in candidates:
                if happens_during(candidate.chunk, period):
                    results.append(candidate)
            results = results[:k]
            logger.info("Période %s : %s chunks gardés sur %s", period.describe(), len(results), len(candidates))

        for result in results:
            logger.debug("Score %.3f : %s", result.score, result.chunk.metadata.get("title"))
        return results


def happens_during(chunk: Chunk, period: Period) -> bool:
    """Vrai si l'événement du chunk a lieu pendant la période ; faux si ses dates sont inconnues."""
    first_day = _to_date(chunk.metadata.get("firstdate_begin"))
    last_day = _to_date(chunk.metadata.get("lastdate_end"))
    if first_day is None or last_day is None:
        return False
    return period.overlaps(first_day, last_day)


def _to_date(value: str | None) -> date | None:
    """``"2026-06-13T07:00:00+00:00"`` → ``date(2026, 6, 13)`` ; ``None`` si absente."""
    if not value:
        return None
    return datetime.fromisoformat(value).date()
