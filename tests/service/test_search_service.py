"""Tests de ``SearchService``."""

import pytest

from puls_events.chunking import RecursiveTextChunker
from puls_events.model import AgendaEvent, Chunk, SearchResult
from puls_events.service import IndexingService, SearchService
from puls_events.storage import FaissVectorStore
from tests.fakes import FakeAgendaEventSource, FakeEmbedder, FakeVectorStore


def test_search_embeds_question_and_queries_store():
    expected = [SearchResult(Chunk("a-0", "a", "Concert"), 0.9)]
    embedder = FakeEmbedder()
    store = FakeVectorStore(search_results=expected)

    results = SearchService(embedder, store).search("concert de jazz", k=3)

    assert results == expected
    assert embedder.query_calls == ["concert de jazz"]
    assert store.search_calls == [(embedder._vector("concert de jazz"), 3)]


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_is_rejected(question):
    with pytest.raises(ValueError, match="vide"):
        SearchService(FakeEmbedder(), FakeVectorStore()).search(question)


def test_index_then_search_end_to_end_with_faiss():
    """Scénario complet sans réseau : vrai découpeur + vraie base FAISS en mémoire.

    ≈ un test d'intégration « slice » Spring : plusieurs vraies couches
    assemblées, seul le service externe (Mistral) est remplacé par un faux.
    """
    events = [
        AgendaEvent.from_record({"uid": "1", "title_fr": "Concert de jazz", "location_city": "Évry"}),
        AgendaEvent.from_record({"uid": "2", "title_fr": "Exposition de peinture", "location_city": "Brunoy"}),
        AgendaEvent.from_record({"uid": "3", "title_fr": "Atelier de poterie", "location_city": "Massy"}),
    ]
    embedder = FakeEmbedder(dimension=64)
    store = FaissVectorStore(embedder.dimension())  # en mémoire

    IndexingService(FakeAgendaEventSource(events), RecursiveTextChunker(), embedder, store).index_all()
    results = SearchService(embedder, store).search("un concert de jazz ?", k=2)

    assert results[0].chunk.metadata["title"] == "Concert de jazz"
    assert results[0].score > results[1].score
