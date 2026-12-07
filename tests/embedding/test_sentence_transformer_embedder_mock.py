"""Tests UNITAIRES de ``SentenceTransformerEmbedder``.

Un faux modèle remplace le vrai ``SentenceTransformer`` : aucun téléchargement.
Le test avec un vrai modèle est dans
``test_sentence_transformer_embedder_integration.py``.
"""

import numpy as np
import pytest

from puls_events.embedding import Embedder, SentenceTransformerEmbedder


class FakeSentenceTransformer:
    """Faux modèle Sentence Transformers, écrit à la main pour les tests.

    Il renvoie des tableaux numpy, comme le vrai modèle, et garde la trace
    de chaque appel dans ``self.calls`` pour que les tests puissent la vérifier.
    """

    def __init__(self) -> None:
        self.calls = []

    def encode_document(self, texts, normalize_embeddings=False):
        self.calls.append(("documents", texts, normalize_embeddings))
        # Un vecteur [longueur du texte, 1.0] par texte : facile à vérifier.
        rows = []
        for text in texts:
            rows.append([float(len(text)), 1.0])
        return np.array(rows)

    def encode_query(self, text, normalize_embeddings=False):
        self.calls.append(("query", text, normalize_embeddings))
        return np.array([float(len(text)), 0.0])


def test_is_an_embedder():
    assert issubclass(SentenceTransformerEmbedder, Embedder)


def test_dimension_defaults_to_bge_m3():
    embedder = SentenceTransformerEmbedder()

    assert embedder.dimension() == 1024


def test_dimension_is_configurable():
    embedder = SentenceTransformerEmbedder(model_name="petit-modele", dimension=384)

    assert embedder.dimension() == 384


def test_embed_documents_returns_python_lists_and_normalizes():
    model = FakeSentenceTransformer()
    embedder = SentenceTransformerEmbedder(model=model)

    vectors = embedder.embed_documents(["abc", "de"])

    assert vectors == [[3.0, 1.0], [2.0, 1.0]]
    # Le tableau numpy a bien été converti en listes Python (type de l'interface)
    assert isinstance(vectors, list)
    assert isinstance(vectors[0], list)
    # normalize_embeddings=True a bien été demandé au modèle
    assert model.calls == [("documents", ["abc", "de"], True)]


def test_embed_query_returns_python_list_and_normalizes():
    model = FakeSentenceTransformer()
    embedder = SentenceTransformerEmbedder(model=model)

    vector = embedder.embed_query("jazz")

    assert vector == [4.0, 0.0]
    assert isinstance(vector, list)
    assert model.calls == [("query", "jazz", True)]


def test_empty_list_does_not_use_model():
    model = FakeSentenceTransformer()
    embedder = SentenceTransformerEmbedder(model=model)

    vectors = embedder.embed_documents([])

    assert vectors == []
    assert model.calls == []


def test_construction_does_not_load_the_model():
    # Construire l'objet ne télécharge rien : le vrai modèle n'est chargé
    # qu'au premier embed (voir _get_model).
    embedder = SentenceTransformerEmbedder(model_name="modele/qui-n-existe-pas")

    # ``_model`` commence par « _ » : attribut privé par convention.
    # Le lire dans un test est toléré.
    assert embedder._model is None


class SmallModel:
    """Faux SentenceTransformer qui annonce des vecteurs de 384 nombres."""

    def __init__(self, name):
        self.name = name

    def get_embedding_dimension(self):
        return 384


def test_wrong_dimension_fails_when_model_is_loaded(monkeypatch):
    # monkeypatch (fixture pytest) remplace, le temps du test seulement, la
    # vraie classe SentenceTransformer par SmallModel : rien n'est téléchargé.
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", SmallModel)
    embedder = SentenceTransformerEmbedder(model_name="petit-modele", dimension=1024)

    # pytest.raises : le test réussit seulement si ValueError est levée,
    # avec un message qui correspond à ``match`` (expression régulière).
    with pytest.raises(ValueError, match="dimension 384.*SENTENCE_TRANSFORMER_DIMENSION vaut 1024"):
        embedder.embed_query("jazz")
