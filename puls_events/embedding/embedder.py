"""Interface de la couche VECTORISATION (embedding) : texte → vecteur.

Un *embedding* est une liste de nombres (un vecteur) qui représente le SENS
d'un texte. Deux textes au sens proche ont des vecteurs proches : c'est ce qui
permet la recherche « sémantique » dans la base vectorielle.

En Python, un vecteur est simplement une ``list[float]`` : les librairies
(FAISS, numpy) la convertissent elles-mêmes au moment du calcul.

Trois implémentations : ``MistralEmbedder`` (API Mistral), ``OllamaEmbedder``
(serveur Ollama local) et ``SentenceTransformerEmbedder`` (modèle chargé dans
le programme Python). Le choix se fait par ``EMBEDDER`` dans la configuration.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class Embedder(ABC):
    """Transforme des textes en vecteurs de taille fixe."""

    @abstractmethod
    def dimension(self) -> int:
        """Taille des vecteurs produits (1024 pour mistral-embed et bge-m3).

        Les bases vectorielles en ont besoin pour créer leur index ou leur colonne.
        """

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Un vecteur par texte, dans le même ordre (utilisé à l'indexation)."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Vecteur d'une question (utilisé à la recherche)."""
