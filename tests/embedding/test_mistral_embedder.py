"""Tests de ``MistralEmbedder``.

Unitaires : un faux modèle LangChain remplace l'API Mistral (≈ un mock du
client HTTP). Intégration : appel réel à l'API, si une clé est configurée.
"""

import os

import pytest
from dotenv import load_dotenv

from puls_events.embedding import MISTRAL_EMBED_DIMENSION, Embedder, MistralEmbedder
from tests.fakes import RecordingEmbeddings


def test_is_an_embedder():
    assert issubclass(MistralEmbedder, Embedder)


def test_dimension_is_mistral_embed_size():
    assert MistralEmbedder(api_key="fausse-cle").dimension() == MISTRAL_EMBED_DIMENSION == 1024


def test_embed_documents_delegates_to_langchain_client():
    client = RecordingEmbeddings()
    embedder = MistralEmbedder(api_key="fausse-cle", client=client)

    vectors = embedder.embed_documents(["abc", "de"])

    assert vectors == [[3.0, 1.0], [2.0, 1.0]]
    assert client.calls == [("documents", ["abc", "de"])]


def test_embed_query_delegates_to_langchain_client():
    client = RecordingEmbeddings()
    embedder = MistralEmbedder(api_key="fausse-cle", client=client)

    assert embedder.embed_query("Quels concerts ?") == [16.0, 0.0]  # 16 caractères
    assert client.calls == [("query", "Quels concerts ?")]


def test_empty_list_does_not_call_api():
    client = RecordingEmbeddings()
    assert MistralEmbedder(api_key="fausse-cle", client=client).embed_documents([]) == []
    assert client.calls == []


def test_construction_does_not_create_the_real_client():
    # Construire l'objet ne doit faire aucun accès réseau : le vrai client
    # LangChain n'est créé qu'au premier embed (voir _get_client).
    embedder = MistralEmbedder(api_key="fausse-cle")
    assert embedder._client is None  # accès à un attribut « privé » : toléré en test


# =============================================================================
# Intégration : vraie API Mistral
# =============================================================================

# load_dotenv() lit le fichier .env et remplit os.environ
# (≈ Spring qui charge application.properties + variables d'environnement).
load_dotenv()
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")


@pytest.mark.integration
# skipif ≈ ``@EnabledIfEnvironmentVariable`` de JUnit 5 : test ignoré sans clé.
@pytest.mark.skipif(not MISTRAL_API_KEY, reason="MISTRAL_API_KEY absente du .env")
def test_real_mistral_api():
    embedder = MistralEmbedder(api_key=MISTRAL_API_KEY)

    vectors = embedder.embed_documents(["Concert de jazz à Évry", "Exposition de peinture à Brunoy"])
    query = embedder.embed_query("musique")

    assert len(vectors) == 2
    assert all(len(v) == 1024 for v in vectors)
    assert len(query) == 1024
