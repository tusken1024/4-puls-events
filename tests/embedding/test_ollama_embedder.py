"""Tests de ``OllamaEmbedder``.

Unitaires : un faux modèle LangChain remplace le serveur Ollama.
Intégration : appel réel au serveur Ollama local, avec le modèle bge-m3.
"""

import json
import math
import urllib.request

import pytest

from puls_events.embedding import Embedder, OllamaEmbedder
from tests.fakes import RecordingEmbeddings


def test_is_an_embedder():
    assert issubclass(OllamaEmbedder, Embedder)


def test_dimension_defaults_to_bge_m3_and_is_configurable():
    assert OllamaEmbedder(client=RecordingEmbeddings()).dimension() == 1024
    assert OllamaEmbedder(model="nomic-embed-text", dimension=768, client=RecordingEmbeddings()).dimension() == 768


def test_embed_documents_delegates_to_langchain_client():
    client = RecordingEmbeddings()

    vectors = OllamaEmbedder(client=client).embed_documents(["abc", "de"])

    assert vectors == [[3.0, 1.0], [2.0, 1.0]]
    assert client.calls == [("documents", ["abc", "de"])]


def test_embed_query_delegates_to_langchain_client():
    client = RecordingEmbeddings()
    assert OllamaEmbedder(client=client).embed_query("jazz") == [4.0, 0.0]
    assert client.calls == [("query", "jazz")]


def test_empty_list_does_not_call_server():
    client = RecordingEmbeddings()
    assert OllamaEmbedder(client=client).embed_documents([]) == []
    assert client.calls == []


def test_construction_does_not_contact_server():
    # Port où rien n'écoute : la construction doit quand même réussir, car
    # OllamaEmbeddings ne contacte le serveur qu'au premier embed.
    embedder = OllamaEmbedder(base_url="http://localhost:1")
    assert embedder.dimension() == 1024


# =============================================================================
# Intégration : vrai serveur Ollama local
# =============================================================================

OLLAMA_URL = "http://localhost:11434"


def bge_m3_available() -> bool:
    """Vrai si le serveur Ollama répond ET que bge-m3 est installé."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as response:
            models = json.load(response)["models"]
    except OSError:  # serveur arrêté, connexion refusée… (≈ IOException)
        return False
    return any(m["name"].startswith("bge-m3") for m in models)


def cosine(a: list[float], b: list[float]) -> float:
    """Similarité cosinus de deux vecteurs (math.hypot(*v) = longueur du vecteur)."""
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


@pytest.mark.integration
@pytest.mark.skipif(not bge_m3_available(), reason="Ollama arrêté ou bge-m3 non installé (ollama pull bge-m3)")
def test_real_ollama_bge_m3():
    embedder = OllamaEmbedder()

    jazz, peinture = embedder.embed_documents(["Concert de jazz à Évry", "Exposition de peinture à Brunoy"])
    question = embedder.embed_query("Où écouter de la musique ?")

    assert len(jazz) == len(peinture) == len(question) == embedder.dimension()
    # Recherche sémantique : la question sur la musique est plus proche du concert,
    # alors qu'aucun mot n'est commun (« musique » ≠ « jazz », « concert »).
    assert cosine(question, jazz) > cosine(question, peinture)
