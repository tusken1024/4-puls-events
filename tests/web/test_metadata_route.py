"""Tests de la route ``GET /metadata`` : vraies requêtes HTTP, sans réseau.

L'application ne contient que cette route ; le service de métadonnées est le
vrai, avec une fausse base.
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from puls_events.model import Chunk
from puls_events.web import MetadataRoute
from tests.fakes import FakeVectorStore, make_metadata_service


def create_client(store: FakeVectorStore) -> TestClient:
    app = FastAPI()
    app.include_router(MetadataRoute(make_metadata_service(store)).router)
    return TestClient(app)


def test_metadata_returns_configuration_and_chunk_count():
    store = FakeVectorStore()
    store.add([Chunk("a-0", "a", "texte"), Chunk("b-0", "b", "texte")], [[1.0], [1.0]])

    response = create_client(store).get("/metadata")

    assert response.status_code == 200
    assert response.json() == {
        "department": "Essonne",
        "period_start": "2026-06-01",
        "period_end": "2027-06-30",
        "events_source": "file",
        "vector_store": "faiss",
        "embedder": "ollama/bge-m3",
        "llm": "ollama/qwen2.5:7b",
        "top_k": 5,
        "chunks": 2,
    }


def test_post_is_not_allowed():
    response = create_client(FakeVectorStore()).post("/metadata")

    assert response.status_code == 405


def test_openapi_documentation_describes_metadata():
    schema = create_client(FakeVectorStore()).get("/openapi.json").json()

    assert "get" in schema["paths"]["/metadata"]
    assert "SystemMetadata" in schema["components"]["schemas"]
