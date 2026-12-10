"""Implémentation de ``Embedder`` avec le modèle ``mistral-embed`` de Mistral AI.

La classe adapte ``MistralAIEmbeddings`` (LangChain) à notre interface ``Embedder``
et lui délègue les appels HTTP, le batching et les retries.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from puls_events.embedding.embedder import Embedder

MISTRAL_EMBED_MODEL = "mistral-embed"
MISTRAL_EMBED_DIMENSION = 1024  # taille fixe des vecteurs produits par mistral-embed


class MistralEmbedder(Embedder):
    """Vectorise des textes via l'API Mistral."""

    def __init__(
        self,
        api_key: str,
        model: str = MISTRAL_EMBED_MODEL,
        # Pour les tests : un faux modèle LangChain à la place du vrai.
        client: Embeddings | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._client = client

    def dimension(self) -> int:
        return MISTRAL_EMBED_DIMENSION

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []  # évite un appel réseau inutile
        return self._get_client().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._get_client().embed_query(text)

    def _get_client(self) -> Embeddings:
        """Crée le client LangChain au premier usage seulement (lazy initialization).

        Le constructeur de ``MistralAIEmbeddings`` télécharge un
        tokenizer depuis HuggingFace (accès réseau). Le créer tout de suite
        rendrait la construction de l'application lente et dépendante du
        réseau, même pour une commande qui ne vectorise rien.
        """
        if self._client is None:
            # Import local : la librairie n'est chargée qu'au premier usage.
            from langchain_mistralai import MistralAIEmbeddings

            self._client = MistralAIEmbeddings(model=self._model, api_key=self._api_key)
        return self._client
