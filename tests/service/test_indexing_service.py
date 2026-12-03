"""Tests de ``IndexingService`` : toutes ses dépendances sont des faux.

>>> Équivalent Spring : un test unitaire de ``@Service`` avec des ``@Mock``
>>> injectés dans le constructeur (``@InjectMocks``), sans contexte Spring.
"""

from puls_events.chunking import RecursiveTextChunker
from puls_events.model import AgendaEvent
from puls_events.service import IndexingReport, IndexingService
from tests.fakes import FakeAgendaEventSource, FakeEmbedder, FakeVectorStore


def events(n: int) -> list[AgendaEvent]:
    return [AgendaEvent.from_record({"uid": str(i), "title_fr": f"Événement {i}"}) for i in range(n)]


def make_service(source_events, store=None, batch_size=64):
    """Assemble le service avec des faux (≈ ce que fait config.py avec les vrais)."""
    store = store or FakeVectorStore()
    embedder = FakeEmbedder()
    service = IndexingService(
        source=FakeAgendaEventSource(source_events),
        chunker=RecursiveTextChunker(),  # vrai découpeur : rapide et sans réseau
        embedder=embedder,
        store=store,
        batch_size=batch_size,
    )
    return service, embedder, store


def test_index_all_stores_every_chunk_with_its_vector():
    service, embedder, store = make_service(events(3))

    report = service.index_all()

    assert report == IndexingReport(events=3, chunks=3)
    assert [c.id for c in store.chunks] == ["0-0", "1-0", "2-0"]
    # Chaque vecteur stocké est bien celui du texte du chunk correspondant
    assert store.vectors == [embedder._vector(c.text) for c in store.chunks]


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

    # 5 chunks par lots de 2 → appels de 2, 2 et 1 textes
    assert [len(call) for call in embedder.document_calls] == [2, 2, 1]
    assert store.add_calls == 3


def test_empty_source():
    service, embedder, store = make_service([])

    assert service.index_all() == IndexingReport(events=0, chunks=0)
    assert embedder.document_calls == []  # aucun appel inutile à l'API
    assert store.add_calls == 0
