"""Test d'INTÉGRATION de ``OllamaEmbedder`` : appel réel au serveur Ollama local.

Requiert Ollama démarré avec le modèle bge-m3 (``ollama pull bge-m3``) : sinon
le test est ignoré. Exclu par défaut ; lancement explicite :
``uv run pytest -m integration -v``.

Les tests unitaires (sans serveur) sont dans ``test_ollama_embedder_mock.py``.
"""

import json
import math
import urllib.request

import pytest

from puls_events.embedding import OllamaEmbedder

OLLAMA_URL = "http://localhost:11434"


def bge_m3_available() -> bool:
    """Vrai si le serveur Ollama répond ET que bge-m3 est installé."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as response:
            models = json.load(response)["models"]
    except OSError:  # serveur arrêté, connexion refusée…
        return False

    for model in models:
        if model["name"].startswith("bge-m3"):
            return True
    return False


def cosine(a: list[float], b: list[float]) -> float:
    """Similarité cosinus de deux vecteurs : proche de 1 = sens proche."""
    dot_product = 0.0
    for i in range(len(a)):
        dot_product += a[i] * b[i]
    # math.hypot(*a) = longueur du vecteur a (racine de la somme des carrés).
    # L'étoile « * » passe chaque élément de la liste comme un argument séparé.
    return dot_product / (math.hypot(*a) * math.hypot(*b))


@pytest.mark.integration
@pytest.mark.skipif(not bge_m3_available(), reason="Ollama arrêté ou bge-m3 non installé (ollama pull bge-m3)")
def test_real_ollama_bge_m3():
    embedder = OllamaEmbedder()

    vectors = embedder.embed_documents(["Concert de jazz à Évry", "Exposition de peinture à Brunoy"])
    jazz = vectors[0]
    peinture = vectors[1]
    question = embedder.embed_query("Où écouter de la musique ?")

    assert len(jazz) == embedder.dimension()
    assert len(peinture) == embedder.dimension()
    assert len(question) == embedder.dimension()
    # Recherche sémantique : la question sur la musique est plus proche du concert,
    # alors qu'aucun mot n'est commun (« musique » ≠ « jazz », « concert »).
    assert cosine(question, jazz) > cosine(question, peinture)
