"""Implémentation de ``Embedder`` avec un modèle LOCAL servi par Ollama.

>>> Équivalent Spring AI : ``OllamaEmbeddingModel``.
>>>
>>>     @Component
>>>     public class OllamaEmbedder implements Embedder { ... }

Ollama fait tourner des modèles sur la machine (http://localhost:11434) :
gratuit, sans clé API, et aucune donnée n'est envoyée à l'extérieur. Modèle par
défaut : ``bge-m3`` (multilingue, vecteurs de 1024 nombres, ~1,2 Go), à
installer une fois avec ``ollama pull bge-m3``.

Seuls les modèles d'EMBEDDING conviennent (capacité « embedding » dans
``ollama list`` / ``/api/tags``) : un modèle de chat comme ``qwen2.5`` est refusé
par le serveur.

Comme pour Mistral, on passe par la classe LangChain ``OllamaEmbeddings``
(package ``langchain-ollama``), cachée derrière notre interface.

Attention, troncature silencieuse : un texte qui dépasse la fenêtre du modèle
(2048 tokens mesurés avec bge-m3 sur ce poste) est COUPÉ sans erreur, et la fin
n'est pas prise en compte dans le vecteur. Nos chunks font au plus ~400 tokens :
c'est le découpage (couche chunking) qui nous protège.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from puls_events.embedding.embedder import Embedder

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "bge-m3"
DEFAULT_OLLAMA_DIMENSION = 1024  # taille des vecteurs de bge-m3


class OllamaEmbedder(Embedder):
    """Vectorise des textes avec un modèle Ollama local."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        # La dimension dépend du modèle choisi (bge-m3 : 1024, nomic-embed-text :
        # 768…) : elle est donc configurable. Une valeur fausse est détectée
        # dès le premier ``VectorStore.add`` (ValueError sur la dimension).
        dimension: int = DEFAULT_OLLAMA_DIMENSION,
        # Pour les tests : un faux modèle LangChain à la place du vrai.
        client: Embeddings | None = None,
    ) -> None:
        self._dimension = dimension
        # Contrairement à MistralAIEmbeddings, la construction d'OllamaEmbeddings
        # ne fait aucun appel réseau : on peut le créer tout de suite.
        self._client = client or OllamaEmbeddings(model=model, base_url=base_url)

    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []  # évite un appel inutile au serveur
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)
