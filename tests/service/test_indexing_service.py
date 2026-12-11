"""Tests de ``IndexingService``.

Dépendances externes remplacées par des faux (``tests/fakes.py``) ; seul le
découpeur est le vrai.
"""

import pytest

from puls_events.chunking import RecursiveTextChunker
from puls_events.extraction import AgendaEventSource
from puls_events.model import AgendaEvent
from puls_events.service import IndexingInProgressError, IndexingReport, IndexingService
from tests.fakes import FakeAgendaEventSource, FakeEmbedder, FakeVectorStore


def events(n: int) -> list[AgendaEvent]:
    """n événements de test, d'uid "0", "1", … ; chacun donne un seul chunk."""
    result = []
    for i in range(n):  # i = 0, 1, …, n-1
        result.append(AgendaEvent.from_record({"uid": str(i), "title_fr": f"Événement {i}"}))
    return result


def make_service(source_events, store=None, batch_size=64):
    """Assemble le service avec des faux, comme config.py le fait avec les vrais."""
    source = FakeAgendaEventSource(source_events)
    if store is None:
        store = FakeVectorStore()
    embedder = FakeEmbedder()
    chunker = RecursiveTextChunker()  # vrai découpeur : rapide et sans réseau
    service = IndexingService(
        source=source,
        chunker=chunker,
        embedder=embedder,
        store=store,
        batch_size=batch_size,
    )
    return service, embedder, store


def test_index_all_stores_every_chunk_with_its_vector():
    service, embedder, store = make_service(events(3))

    report = service.index_all()

    assert report == IndexingReport(events=3, chunks=3)
    assert len(store.chunks) == 3
    assert store.chunks[0].id == "0-0"
    assert store.chunks[1].id == "1-0"
    assert store.chunks[2].id == "2-0"

    # Chaque vecteur stocké est bien celui du texte du chunk correspondant
    assert len(store.vectors) == 3
    for i in range(3):
        expected_vector = embedder._vector(store.chunks[i].text)
        assert store.vectors[i] == expected_vector


def test_index_all_clears_store_first():
    store = FakeVectorStore()
    service, _, _ = make_service(events(2), store=store)

    service.index_all()
    service.index_all()  # deuxième indexation : pas de doublons

    assert store.clear_calls == 2
    assert len(store.chunks) == 2


def test_chunks_are_embedded_in_batches():
    service, embedder, store = make_service(events(5), batch_size=2)

    service.index_all()

    # 5 chunks par lots de 2 → 3 appels, de 2, 2 et 1 textes
    assert len(embedder.document_calls) == 3
    assert len(embedder.document_calls[0]) == 2
    assert len(embedder.document_calls[1]) == 2
    assert len(embedder.document_calls[2]) == 1
    assert store.add_calls == 3


def test_empty_source():
    service, embedder, store = make_service([])

    report = service.index_all()

    assert report == IndexingReport(events=0, chunks=0)
    assert embedder.document_calls == []  # aucun appel inutile à l'API
    assert store.add_calls == 0


def test_index_all_refuses_a_second_run_in_parallel():
    service, _, store = make_service(events(2))
    service._lock.acquire()  # simule une indexation en cours dans un autre thread

    with pytest.raises(IndexingInProgressError):
        service.index_all()

    service._lock.release()
    assert store.clear_calls == 0  # la base n'a pas été vidée


def test_index_all_can_run_again_after_a_run():
    service, _, _ = make_service(events(2))

    service.index_all()
    report = service.index_all()

    assert report == IndexingReport(events=2, chunks=2)


class FailingSource(AgendaEventSource):
    """Source indisponible (API en panne, fichier absent…)."""

    def fetch_events(self):
        raise OSError("source indisponible")


def test_index_all_releases_the_lock_after_a_failure():
    service = IndexingService(FailingSource(), RecursiveTextChunker(), FakeEmbedder(), FakeVectorStore())

    with pytest.raises(OSError, match="source indisponible"):
        service.index_all()
    # Deuxième essai : la même erreur, et non « indexation déjà en cours ».
    with pytest.raises(OSError, match="source indisponible"):
        service.index_all()


def test_chunk_count_reads_the_store():
    service, _, _ = make_service(events(3))
    assert service.chunk_count() == 0

    service.index_all()

    assert service.chunk_count() == 3
