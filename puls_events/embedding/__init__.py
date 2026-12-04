"""Couche VECTORISATION : transformer des textes en vecteurs.

  - ``Embedder``         : l'interface
  - ``MistralEmbedder``  : implémentation API Mistral (mistral-embed, clé payante)
  - ``OllamaEmbedder``   : implémentation locale Ollama (bge-m3 par défaut, gratuit)
  - ``SentenceTransformerEmbedder`` : modèle chargé dans le process Python
    (bibliothèque Sentence Transformers, bge-m3 par défaut, gratuit)
"""

from puls_events.embedding.embedder import Embedder
from puls_events.embedding.mistral_embedder import MISTRAL_EMBED_DIMENSION, MistralEmbedder
from puls_events.embedding.ollama_embedder import OllamaEmbedder
from puls_events.embedding.sentence_transformer_embedder import SentenceTransformerEmbedder

__all__ = ["MISTRAL_EMBED_DIMENSION", "Embedder", "MistralEmbedder", "OllamaEmbedder", "SentenceTransformerEmbedder"]
