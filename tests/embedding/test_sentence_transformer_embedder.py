"""Tests de ``SentenceTransformerEmbedder``.

Unitaires : un faux modèle remplace le vrai ``SentenceTransformer`` (aucun
téléchargement, PyTorch n'est même pas chargé).
Intégration : vrai modèle téléchargé depuis Hugging Face (réseau requis la
première fois, ~470 Mo, puis lu depuis le cache).
"""

import math

import numpy as np
import pytest

from puls_events.embedding import Embedder, SentenceTransformerEmbedder


class FakeSentenceTransformer:
    """Faux modèle Sentence Transformers (≈ un stub Mockito écrit à la main).

    Renvoie des tableaux numpy, comme le vrai modèle, et trace les appels
    dans ``self.calls`` (≈ ArgumentCaptor).
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, object, bool]] = []

    def encode_document(self, texts, normalize_embeddings=False):
        self.calls.append(("documents", texts, normalize_embeddings))
        return np.array([[float(len(t)), 1.0] for t in texts])

    def encode_query(self, text, normalize_embeddings=False):
        self.calls.append(("query", text, normalize_embeddings))
        return np.array([float(len(text)), 0.0])


def test_is_an_embedder():
    assert issubclass(SentenceTransformerEmbedder, Embedder)


def test_dimension_defaults_to_bge_m3_and_is_configurable():
    assert SentenceTransformerEmbedder().dimension() == 1024
    assert SentenceTransformerEmbedder(model_name="petit-modele", dimension=384).dimension() == 384


def test_embed_documents_returns_python_lists_and_normalizes():
    model = FakeSentenceTransformer()

    vectors = SentenceTransformerEmbedder(model=model).embed_documents(["abc", "de"])

    # Le tableau numpy est converti en list[list[float]] (type de l'interface)
    assert vectors == [[3.0, 1.0], [2.0, 1.0]]
    assert type(vectors) is list and type(vectors[0]) is list
    assert model.calls == [("documents", ["abc", "de"], True)]


def test_embed_query_returns_python_list_and_normalizes():
    model = FakeSentenceTransformer()

    vector = SentenceTransformerEmbedder(model=model).embed_query("jazz")

    assert vector == [4.0, 0.0]
    assert type(vector) is list
    assert model.calls == [("query", "jazz", True)]


def test_empty_list_does_not_use_model():
    model = FakeSentenceTransformer()
    assert SentenceTransformerEmbedder(model=model).embed_documents([]) == []
    assert model.calls == []


def test_construction_does_not_load_the_model():
    # Construire l'objet ne télécharge rien : le vrai modèle n'est chargé
    # qu'au premier embed (voir _get_model).
    embedder = SentenceTransformerEmbedder(model_name="modele/qui-n-existe-pas")
    assert embedder._model is None  # accès à un attribut « privé » : toléré en test


def test_wrong_dimension_fails_when_model_is_loaded(monkeypatch):
    # On remplace la vraie classe SentenceTransformer par une fausse qui
    # annonce 384 (≈ Mockito.mockConstruction), pour ne rien télécharger.
    class SmallModel:
        def __init__(self, name):
            self.name = name

        def get_embedding_dimension(self):
            return 384

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", SmallModel)
    embedder = SentenceTransformerEmbedder(model_name="petit-modele", dimension=1024)

    with pytest.raises(ValueError, match="dimension 384.*SENTENCE_TRANSFORMER_DIMENSION vaut 1024"):
        embedder.embed_query("jazz")


# =============================================================================
# Intégration : vrai modèle Sentence Transformers
# =============================================================================

# Petit modèle multilingue (384 nombres) pour garder un test rapide ; le modèle
# de l'application (bge-m3) pèse ~2 Go.
SMALL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@pytest.mark.integration
def test_real_sentence_transformer():
    embedder = SentenceTransformerEmbedder(model_name=SMALL_MODEL, dimension=384)

    jazz, peinture = embedder.embed_documents(["Concert de jazz à Évry", "Exposition de peinture à Brunoy"])
    question = embedder.embed_query("Où écouter de la musique ?")

    assert len(jazz) == len(peinture) == len(question) == 384
    # Vecteurs normalisés : longueur 1, le produit scalaire EST la similarité cosinus
    assert math.isclose(math.hypot(*question), 1.0, rel_tol=1e-4)

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    # Recherche sémantique : la question sur la musique est plus proche du concert
    assert dot(question, jazz) > dot(question, peinture)
