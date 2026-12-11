"""Service d'INDEXATION :
orchestre les couches extraction → découpage → vectorisation → stockage.

Le service reçoit ses 4 dépendances dans son constructeur et ne connaît QUE
leurs interfaces : c'est la configuration(``puls_events/config.py``) qui
choisit les implémentations.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from puls_events.chunking import Chunker
from puls_events.embedding import Embedder
from puls_events.extraction import AgendaEventSource
from puls_events.model import Chunk
from puls_events.storage import VectorStore

DEFAULT_BATCH_SIZE = 64  # nombre de chunks vectorisés par appel à l'API d'embedding

logger = logging.getLogger(__name__)


class IndexingInProgressError(RuntimeError):
    """Une indexation est déjà en cours : on n'en lance pas une deuxième."""


@dataclass(frozen=True)
class IndexingReport:
    """Bilan d'une indexation : nombre d'événements lus et de chunks stockés."""

    events: int
    chunks: int


class IndexingService:
    """Réindexe tous les événements de la source dans la base vectorielle."""

    def __init__(
        self,
        source: AgendaEventSource,
        chunker: Chunker,
        embedder: Embedder,
        store: VectorStore,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._source = source
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._batch_size = batch_size
        # Une seule indexation à la fois : l'API peut recevoir deux ``/rebuild``
        # en même temps, traités dans deux threads différents.
        self._lock = threading.Lock()

    def chunk_count(self) -> int:
        """Nombre de chunks déjà présents dans la base."""
        return self._store.count()

    def index_all(self) -> IndexingReport:
        """Vide la base, puis lit, découpe, vectorise et stocke tous les événements.

        Les chunks sont traités par LOTS (``batch_size``) :
          - un seul appel à l'API d'embedding par lot, au lieu d'un par chunk
          - l'utilisation mémoire reste limitée : grâce au streaming de la source

        Lève ``IndexingInProgressError`` si une indexation est déjà en cours.
        """
        # blocking=False : prend le verrou s'il est libre, sinon renvoie False sans attendre.
        if not self._lock.acquire(blocking=False):
            raise IndexingInProgressError("une indexation est déjà en cours")
        try:
            return self._index_all()
        finally:
            self._lock.release()  # libéré même si l'indexation échoue

    def _index_all(self) -> IndexingReport:
        logger.info("Début de l'indexation complète : la base est vidée")
        start = time.perf_counter()
        self._store.clear()  # réindexation complète : on repart de zéro

        event_count = 0
        chunk_count = 0
        batch: list[Chunk] = []
        for event in self._source.fetch_events():
            event_count += 1
            event_chunks = self._chunker.chunk(event)
            batch.extend(event_chunks)

            # Lot plein : on le vectorise, on le stocke, puis on repart d'un lot vide.
            if len(batch) >= self._batch_size:
                chunk_count += self._embed_and_store(batch)
                batch = []
                logger.info("%s événements lus, %s chunks indexés", event_count, chunk_count)

        # Dernier lot, incomplet (s'il reste des chunks).
        if batch:
            chunk_count += self._embed_and_store(batch)

        duration = time.perf_counter() - start
        logger.info("Indexation terminée : %s événements, %s chunks en %.1f s", event_count, chunk_count, duration)
        return IndexingReport(events=event_count, chunks=chunk_count)

    def _embed_and_store(self, chunks: list[Chunk]) -> int:
        """Vectorise un lot de chunks, le stocke et renvoie le nombre de chunks."""
        texts = []
        for chunk in chunks:
            texts.append(chunk.text)

        logger.debug("Vectorisation d'un lot de %s chunks", len(texts))
        vectors = self._embedder.embed_documents(texts)
        self._store.add(chunks, vectors)
        return len(chunks)
