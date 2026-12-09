"""Service d'INDEXATION : orchestre les couches extraction → découpage → vectorisation → stockage.

Le service reçoit ses 4 dépendances dans son constructeur et ne connaît QUE
leurs interfaces : il ne sait pas si les événements viennent du web ou d'un
fichier, ni si la base est FAISS ou PostgreSQL. C'est la configuration
(``puls_events/config.py``) qui choisit les implémentations.

Pas d'interface pour le service lui-même : une seule implémentation est prévue.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from puls_events.chunking import Chunker
from puls_events.embedding import Embedder
from puls_events.extraction import AgendaEventSource
from puls_events.model import Chunk
from puls_events.storage import VectorStore

DEFAULT_BATCH_SIZE = 64  # nombre de chunks vectorisés par appel à l'API d'embedding

# Un logger par module, nommé d'après le module (``__name__``) :
# ≈ ``private static final Logger log = LoggerFactory.getLogger(Xxx.class);``
logger = logging.getLogger(__name__)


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

    def index_all(self) -> IndexingReport:
        """Vide la base, puis lit, découpe, vectorise et stocke tous les événements.

        Les chunks sont traités par LOTS (``batch_size``) :
          - un seul appel à l'API d'embedding par lot, au lieu d'un par chunk ;
          - la mémoire reste limitée : grâce au générateur de la source, on ne
            charge jamais tous les événements d'un coup.
        """
        logger.info("Début de l'indexation complète : la base est vidée")
        # perf_counter() ≈ System.nanoTime(), mais en secondes (float).
        start = time.perf_counter()
        self._store.clear()  # réindexation complète : on repart de zéro

        event_count = 0
        chunk_count = 0
        batch: list[Chunk] = []
        for event in self._source.fetch_events():
            event_count += 1  # Python n'a pas d'opérateur ++
            event_chunks = self._chunker.chunk(event)
            batch.extend(event_chunks)  # ajoute les chunks de l'événement au lot

            # Lot plein : on le vectorise, on le stocke, puis on repart d'un lot vide.
            if len(batch) >= self._batch_size:
                chunk_count += self._embed_and_store(batch)
                batch = []
                # %s = paramètres du message, comme les {} de SLF4J : le texte
                # n'est construit que si le niveau INFO est actif.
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
        vectors = self._embedder.embed_documents(texts)  # un vecteur par texte
        self._store.add(chunks, vectors)
        return len(chunks)
