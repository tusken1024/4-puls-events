"""Tests UNITAIRES de ``MistralEmbedder``.

Un faux modèle LangChain (``FakeRecordingEmbeddings``) remplace l'API Mistral :
aucun appel réseau. Le test sur la vraie API est dans
``test_mistral_embedder_integration.py``.
"""

from puls_events.embedding import MISTRAL_EMBED_DIMENSION, Embedder, MistralEmbedder
from tests.fakes import FakeRecordingEmbeddings


def test_is_an_embedder():
    assert issubclass(MistralEmbedder, Embedder)


def test_dimension_is_mistral_embed_size():
    embedder = MistralEmbedder(api_key="fausse-cle")

    assert embedder.dimension() == MISTRAL_EMBED_DIMENSION
    assert MISTRAL_EMBED_DIMENSION == 1024


def test_embed_documents_delegates_to_langchain_client():
    client = FakeRecordingEmbeddings()
    embedder = MistralEmbedder(api_key="fausse-cle", client=client)

    vectors = embedder.embed_documents(["abc", "de"])

    assert vectors == [[3.0, 1.0], [2.0, 1.0]]
    assert client.calls == [("documents", ["abc", "de"])]


def test_embed_query_delegates_to_langchain_client():
    client = FakeRecordingEmbeddings()
    embedder = MistralEmbedder(api_key="fausse-cle", client=client)

    vector = embedder.embed_query("Quels concerts ?")

    assert vector == [16.0, 0.0]  # 16 = nombre de caractères de la question
    assert client.calls == [("query", "Quels concerts ?")]


def test_empty_list_does_not_call_api():
    client = FakeRecordingEmbeddings()
    embedder = MistralEmbedder(api_key="fausse-cle", client=client)

    vectors = embedder.embed_documents([])

    assert vectors == []
    assert client.calls == []


def test_construction_does_not_create_the_real_client():
    # Construire l'objet ne doit faire aucun accès réseau : le vrai client
    # LangChain n'est créé qu'au premier embed (voir _get_client).
    embedder = MistralEmbedder(api_key="fausse-cle")

    # ``_client`` commence par « _ » : attribut privé par convention.
    # Le lire dans un test est toléré.
    assert embedder._client is None
