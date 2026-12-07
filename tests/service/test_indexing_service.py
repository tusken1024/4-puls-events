"""Tests de ``IndexingService``.

Les dépendances externes (source, embedder, base) sont remplacées par des
faux (``tests/fakes.py``), passés au constructeur du service. Seul le
découpeur est le vrai : il est rapide et n'utilise pas le réseau.
"""

from puls_events.chunking import RecursiveTextChunker
from puls_events.model import AgendaEvent
from puls_events.service import IndexingReport, IndexingService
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
    # Renvoie 3 valeurs (un tuple) ; l'appelant les récupère dans 3 variables.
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
    # ``_`` : nom conventionnel d'une variable dont on ignore la valeur.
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
