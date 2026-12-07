"""Implémentation de ``Embedder`` avec le modèle ``mistral-embed`` de Mistral AI.

On s'appuie sur ``MistralAIEmbeddings`` de LangChain (package
``langchain-mistralai``), qui gère pour nous l'appel HTTP, le découpage en lots
et les nouvelles tentatives en cas d'erreur. L'objet LangChain reste CACHÉ dans
cette classe : le reste de l'application ne connaît que l'interface Embedder.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings  # interface LangChain des modèles d'embedding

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
        """Crée le client LangChain au premier usage seulement (lazy loading).

        Au premier appel, ``self._client`` vaut None : on crée le client et on
        le garde dans ``self._client``. Aux appels suivants, on réutilise le
        même client.

        Pourquoi ? Le constructeur de ``MistralAIEmbeddings`` télécharge un
        tokenizer depuis HuggingFace (accès réseau). Le créer tout de suite
        rendrait la construction de l'application lente et dépendante du
        réseau, même pour une commande qui ne vectorise rien.
        """
        if self._client is None:
            # Import placé DANS la méthode (et non en haut du fichier) : la
            # librairie n'est chargée que si on en a vraiment besoin.
            from langchain_mistralai import MistralAIEmbeddings

            # Le paramètre s'appelle ``api_key`` (alias de ``mistral_api_key``).
            self._client = MistralAIEmbeddings(model=self._model, api_key=self._api_key)
        return self._client
