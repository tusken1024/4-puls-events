"""Tests de ``SearchService``."""

from datetime import date

import pytest

from puls_events.chunking import RecursiveTextChunker
from puls_events.model import AgendaEvent, Chunk, Period, SearchResult
from puls_events.service import IndexingService, SearchService
from puls_events.service.search_service import DATE_FILTER_CANDIDATES, happens_during
from puls_events.storage import FaissVectorStore
from tests.fakes import FakeAgendaEventSource, FakeEmbedder, FakeVectorStore


def test_search_embeds_question_and_queries_store():
    expected = [SearchResult(Chunk("a-0", "a", "Concert"), 0.9)]
    embedder = FakeEmbedder()
    store = FakeVectorStore(search_results=expected)

    service = SearchService(embedder, store)

    results = service.search("concert de jazz", k=3)

    assert results == expected
    # La question a été vectorisée…
    assert embedder.query_calls == ["concert de jazz"]
    # … puis son vecteur envoyé à la base, avec k
    question_vector = embedder._vector("concert de jazz")
    assert store.search_calls == [(question_vector, 3)]


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_is_rejected(question):
    service = SearchService(FakeEmbedder(), FakeVectorStore())

    with pytest.raises(ValueError, match="vide"):
        service.search(question)


def test_index_then_search_end_to_end_with_faiss():
    """Scénario complet sans réseau : vrai découpeur + vraie base FAISS en mémoire.

    Plusieurs vraies couches sont assemblées ; seuls la source et le modèle
    d'embedding (qui utiliseraient le réseau) sont remplacés par des faux.
    """
    events = [
        AgendaEvent.from_record({"uid": "1", "title_fr": "Concert de jazz", "location_city": "Évry"}),
        AgendaEvent.from_record({"uid": "2", "title_fr": "Exposition de peinture", "location_city": "Brunoy"}),
        AgendaEvent.from_record({"uid": "3", "title_fr": "Atelier de poterie", "location_city": "Massy"}),
    ]
    embedder = FakeEmbedder(dimension=64)
    store = FaissVectorStore(embedder.dimension())  # en mémoire

    indexing_service = IndexingService(FakeAgendaEventSource(events), RecursiveTextChunker(), embedder, store)
    search_service = SearchService(embedder, store)

    indexing_service.index_all()
    results = search_service.search("un concert de jazz ?", k=2)

    assert results[0].chunk.metadata["title"] == "Concert de jazz"
    assert results[0].score > results[1].score


WEEKEND = Period(date(2026, 12, 12), date(2026, 12, 13))


def dated(uid: str, first: str, last: str, score: float) -> SearchResult:
    """Résultat dont l'événement a lieu du ``first`` au ``last`` (dates ISO, comme dans les métadonnées)."""
    metadata = {"title": uid, "firstdate_begin": f"{first}T19:00:00+00:00", "lastdate_end": f"{last}T21:00:00+00:00"}
    return SearchResult(Chunk(f"{uid}-0", uid, uid, metadata=metadata), score)


def test_period_keeps_only_events_of_the_period():
    store = FakeVectorStore(
        search_results=[
            dated("lundi", "2026-12-14", "2026-12-14", 0.9),  # après le week-end
            dated("samedi", "2026-12-12", "2026-12-12", 0.8),
            dated("expo", "2026-10-01", "2027-01-31", 0.7),  # englobe le week-end
            dated("juin", "2026-06-13", "2026-06-13", 0.6),  # passé
        ]
    )

    results = SearchService(FakeEmbedder(), store).search("jazz ce week-end", period=WEEKEND)

    titles = [result.chunk.event_uid for result in results]
    assert titles == ["samedi", "expo"]  # ordre de similarité conservé


def test_period_asks_more_candidates_then_keeps_k():
    store = FakeVectorStore(search_results=[dated(f"e{i}", "2026-12-12", "2026-12-12", 1 - i / 100) for i in range(12)])

    results = SearchService(FakeEmbedder(), store).search("jazz", k=3, period=WEEKEND)

    assert store.search_calls[0][1] == DATE_FILTER_CANDIDATES  # 10 candidats demandés à la base
    assert len(results) == 3


def test_without_period_the_store_receives_k():
    store = FakeVectorStore()

    SearchService(FakeEmbedder(), store).search("jazz", k=5)

    assert store.search_calls[0][1] == 5


def test_happens_during_is_false_when_dates_are_unknown():
    assert happens_during(Chunk("a-0", "a", "texte"), WEEKEND) is False
    assert happens_during(dated("samedi", "2026-12-12", "2026-12-12", 0.8).chunk, WEEKEND) is True
