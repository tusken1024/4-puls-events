"""Tests de la route ``POST /rebuild`` : vraies requêtes HTTP, sans réseau.

L'application ne contient que cette route ; le service d'indexation est le
vrai, assemblé avec des faux (source, embedder, base).
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from puls_events.chunking import RecursiveTextChunker
from puls_events.model import AgendaEvent
from puls_events.service import IndexingService
from puls_events.web import IndexRoute
from tests.fakes import FakeAgendaEventSource, FakeEmbedder, FakeVectorStore

EVENTS = [
    AgendaEvent.from_record({"uid": "1", "title_fr": "Concert de jazz"}),
    AgendaEvent.from_record({"uid": "2", "title_fr": "Exposition de peinture"}),
]


def create_client() -> tuple[TestClient, IndexingService, FakeVectorStore]:
    store = FakeVectorStore()
    indexing_service = IndexingService(FakeAgendaEventSource(EVENTS), RecursiveTextChunker(), FakeEmbedder(), store)
    app = FastAPI()
    app.include_router(IndexRoute(indexing_service).router)
    return TestClient(app), indexing_service, store


def test_rebuild_reindexes_and_returns_report():
    client, _, store = create_client()

    response = client.post("/rebuild")

    assert response.status_code == 200
    assert response.json() == {"events": 2, "chunks": 2}
    assert store.clear_calls == 1  # la base a été vidée avant
    assert len(store.chunks) == 2


def test_rebuild_while_another_is_running_returns_409():
    client, indexing_service, store = create_client()
    indexing_service._lock.acquire()  # simule un /rebuild en cours

    response = client.post("/rebuild")

    indexing_service._lock.release()
    assert response.status_code == 409
    assert response.json() == {"detail": "une indexation est déjà en cours"}
    assert store.clear_calls == 0


def test_get_is_not_allowed():
    client, _, _ = create_client()

    assert client.get("/rebuild").status_code == 405


def test_openapi_documentation_describes_rebuild():
    client, _, _ = create_client()

    schema = client.get("/openapi.json").json()

    assert "409" in schema["paths"]["/rebuild"]["post"]["responses"]
    assert "IndexingReport" in schema["components"]["schemas"]
