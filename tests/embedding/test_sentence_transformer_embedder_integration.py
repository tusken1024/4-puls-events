"""Test d'INTÉGRATION de ``SentenceTransformerEmbedder`` : vrai modèle.

Le modèle est téléchargé depuis Hugging Face (réseau requis la première fois,
~470 Mo, puis lu depuis le cache). Exclu par défaut ; lancement explicite :
``uv run pytest -m integration -v``.

Les tests unitaires (sans modèle) sont dans
``test_sentence_transformer_embedder_mock.py``.
"""

import math

import pytest

from puls_events.embedding import SentenceTransformerEmbedder

# Petit modèle multilingue (vecteurs de 384 nombres) pour garder un test
# rapide ; le modèle de l'application (bge-m3) pèse ~2 Go.
SMALL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def dot(a: list[float], b: list[float]) -> float:
    """Produit scalaire : somme des produits terme à terme."""
    result = 0.0
    for i in range(len(a)):
        result += a[i] * b[i]
    return result


@pytest.mark.integration
def test_real_sentence_transformer():
    embedder = SentenceTransformerEmbedder(model_name=SMALL_MODEL, dimension=384)

    vectors = embedder.embed_documents(["Concert de jazz à Évry", "Exposition de peinture à Brunoy"])
    jazz = vectors[0]
    peinture = vectors[1]
    question = embedder.embed_query("Où écouter de la musique ?")

    assert len(jazz) == 384
    assert len(peinture) == 384
    assert len(question) == 384

    # Vecteurs normalisés : leur longueur vaut 1 (à l'arrondi près).
    # math.hypot(*question) = longueur du vecteur (racine de la somme des carrés).
    assert math.isclose(math.hypot(*question), 1.0, rel_tol=1e-4)

    # Pour des vecteurs de longueur 1, le produit scalaire EST la similarité
    # cosinus. Recherche sémantique : la question sur la musique est plus
    # proche du concert que de l'exposition.
    assert dot(question, jazz) > dot(question, peinture)
