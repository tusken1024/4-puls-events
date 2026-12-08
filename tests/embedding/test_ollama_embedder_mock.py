"""Tests UNITAIRES de ``OllamaEmbedder``.

Un faux modèle LangChain (``FakeRecordingEmbeddings``) remplace le serveur Ollama :
aucun appel réseau. Le test sur le vrai serveur est dans
``test_ollama_embedder_integration.py``.
"""

from puls_events.embedding import Embedder, OllamaEmbedder
from tests.fakes import FakeRecordingEmbeddings


def test_is_an_embedder():
    assert issubclass(OllamaEmbedder, Embedder)


def test_dimension_defaults_to_bge_m3():
    embedder = OllamaEmbedder(client=FakeRecordingEmbeddings())

    assert embedder.dimension() == 1024


def test_dimension_is_configurable():
    embedder = OllamaEmbedder(model="nomic-embed-text", dimension=768, client=FakeRecordingEmbeddings())

    assert embedder.dimension() == 768


def test_embed_documents_delegates_to_langchain_client():
    client = FakeRecordingEmbeddings()
    embedder = OllamaEmbedder(client=client)

    vectors = embedder.embed_documents(["abc", "de"])

    assert vectors == [[3.0, 1.0], [2.0, 1.0]]
    assert client.calls == [("documents", ["abc", "de"])]


def test_embed_query_delegates_to_langchain_client():
    client = FakeRecordingEmbeddings()
    embedder = OllamaEmbedder(client=client)

    vector = embedder.embed_query("jazz")

    assert vector == [4.0, 0.0]
    assert client.calls == [("query", "jazz")]


def test_empty_list_does_not_call_server():
    client = FakeRecordingEmbeddings()
    embedder = OllamaEmbedder(client=client)

    vectors = embedder.embed_documents([])

    assert vectors == []
    assert client.calls == []


def test_construction_does_not_contact_server():
    # Port où rien n'écoute : la construction doit quand même réussir, car
    # OllamaEmbeddings ne contacte le serveur qu'au premier embed.
    embedder = OllamaEmbedder(base_url="http://localhost:1")

    assert embedder.dimension() == 1024
