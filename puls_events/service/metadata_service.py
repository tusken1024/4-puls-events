"""Service de MÉTADONNÉES : décrit le système (configuration et contenu de la base)."""

from __future__ import annotations

from datetime import date

from puls_events.model import SystemMetadata
from puls_events.service.search_service import DEFAULT_TOP_K
from puls_events.storage import VectorStore


class MetadataService:
    """Renvoie la configuration du RAG et le nombre de chunks indexés."""

    def __init__(
        self,
        store: VectorStore,
        *,
        department: str,
        period_start: date,
        period_end: date,
        events_source: str,
        vector_store: str,
        embedder: str,
        llm: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._store = store
        self._department = department
        self._period_start = period_start
        self._period_end = period_end
        self._events_source = events_source
        self._vector_store = vector_store
        self._embedder = embedder
        self._llm = llm
        self._top_k = top_k

    def get_metadata(self) -> SystemMetadata:
        """Le nombre de chunks est lu dans la base à chaque appel (il change après un ``/rebuild``)."""
        return SystemMetadata(
            department=self._department,
            period_start=self._period_start,
            period_end=self._period_end,
            events_source=self._events_source,
            vector_store=self._vector_store,
            embedder=self._embedder,
            llm=self._llm,
            top_k=self._top_k,
            chunks=self._store.count(),
        )
