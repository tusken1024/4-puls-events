"""Service d'INDEXATION : orchestre les couches extraction → découpage → vectorisation → stockage.

>>> Équivalent Spring :
>>>
>>>     @Service
>>>     public class IndexingService {
>>>         private final AgendaEventSource source;
>>>         private final Chunker chunker;
>>>         private final Embedder embedder;
>>>         private final VectorStore store;
>>>         // constructeur avec injection des 4 interfaces
>>>     }

Le service ne connaît QUE des interfaces : il ne sait pas si les événements
viennent du web ou d'un fichier, ni si la base est FAISS ou PostgreSQL. C'est
la configuration (``puls_events/config.py``) qui choisit les implémentations.

Pas d'interface pour le service lui-même : une seule implémentation est
prévue (même pratique qu'un ``@Service`` sans interface en Spring).
"""

from __future__ import annotations

from dataclasses import dataclass

from puls_events.chunking import Chunker
from puls_events.embedding import Embedder
from puls_events.extraction import AgendaEventSource
from puls_events.model import Chunk
from puls_events.storage import VectorStore

DEFAULT_BATCH_SIZE = 64  # nombre de chunks vectorisés par appel à l'API d'embedding


@dataclass(frozen=True)
class IndexingReport:
    """Bilan d'une indexation (≈ un petit DTO de retour)."""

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
        self._store.clear()  # réindexation complète : on repart de zéro

        event_count = 0
        chunk_count = 0
        batch: list[Chunk] = []
        for event in self._source.fetch_events():
            event_count += 1  # Python n'a pas d'opérateur ++
            batch.extend(self._chunker.chunk(event))
            if len(batch) >= self._batch_size:
                chunk_count += self._embed_and_store(batch)
                batch = []
        if batch:  # dernier lot, incomplet
            chunk_count += self._embed_and_store(batch)

        return IndexingReport(events=event_count, chunks=chunk_count)

    def _embed_and_store(self, chunks: list[Chunk]) -> int:
        vectors = self._embedder.embed_documents([c.text for c in chunks])
        self._store.add(chunks, vectors)
        return len(chunks)
