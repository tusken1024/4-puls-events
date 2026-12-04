"""Implémentation de ``Embedder`` avec la bibliothèque Sentence Transformers.

>>> Équivalent Spring AI : ``TransformersEmbeddingModel`` (modèle ONNX exécuté
>>> DANS la JVM, sans serveur externe).
>>>
>>>     @Component
>>>     public class SentenceTransformerEmbedder implements Embedder { ... }

Différence avec les deux autres implémentations :

  - ``MistralEmbedder``  : appel HTTP à une API distante (≈ ``RestTemplate``) ;
  - ``OllamaEmbedder``   : appel HTTP à un serveur local (un autre process) ;
  - ``SentenceTransformerEmbedder`` : le modèle tourne DANS notre process
    Python, comme une simple librairie (≈ une dépendance Maven). Aucun serveur
    à lancer, aucune clé.

Le modèle est téléchargé depuis Hugging Face au premier usage, puis gardé en
cache dans ``~/.cache/huggingface`` (≈ le dépôt local ``~/.m2`` de Maven).
Il utilise la carte graphique (CUDA) si elle est disponible, sinon le CPU.

Modèle par défaut : ``BAAI/bge-m3`` (multilingue, vecteurs de 1024 nombres),
le même modèle que celui servi par Ollama. Les vecteurs ne sont pas pour autant
garantis identiques entre les deux outils : changer d'``EMBEDDER`` oblige
toujours à réindexer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from puls_events.embedding.embedder import Embedder

# ``TYPE_CHECKING`` vaut False à l'exécution : cet import ne sert qu'à l'éditeur
# et aux vérificateurs de types. Il évite de charger PyTorch (plusieurs
# secondes) au simple import du module.
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_SENTENCE_TRANSFORMER_MODEL = "BAAI/bge-m3"
DEFAULT_SENTENCE_TRANSFORMER_DIMENSION = 1024  # taille des vecteurs de bge-m3


class SentenceTransformerEmbedder(Embedder):
    """Vectorise des textes avec un modèle Sentence Transformers chargé en mémoire."""

    def __init__(
        self,
        model_name: str = DEFAULT_SENTENCE_TRANSFORMER_MODEL,
        # La dimension dépend du modèle (bge-m3 : 1024,
        # paraphrase-multilingual-MiniLM-L12-v2 : 384…). Elle est déclarée ici
        # parce que la base vectorielle en a besoin AVANT tout chargement du
        # modèle ; elle est vérifiée au chargement (voir _get_model).
        dimension: int = DEFAULT_SENTENCE_TRANSFORMER_DIMENSION,
        # Pour les tests : un faux modèle à la place du vrai.
        model: SentenceTransformer | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._model = model

    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []  # évite de charger le modèle pour rien
        # encode_document (et encode_query plus bas) ajoute tout seul le
        # préfixe attendu par certains modèles (ex. « passage: » pour e5).
        # normalize_embeddings=True : vecteurs de longueur 1, prêts pour la
        # similarité cosinus (les bases vectorielles normalisent aussi, sans risque).
        vectors = self._get_model().encode_document(texts, normalize_embeddings=True)
        # Le modèle renvoie un tableau numpy ; .tolist() le convertit en
        # list[list[float]], le type promis par l'interface.
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._get_model().encode_query(text, normalize_embeddings=True).tolist()

    def _get_model(self) -> SentenceTransformer:
        """Charge le modèle au premier usage seulement (≈ ``@Lazy``).

        Pourquoi ? Charger le modèle importe PyTorch, peut télécharger plusieurs
        Go et occupe la mémoire de la carte graphique. Une commande qui ne
        vectorise rien, ou un test unitaire, ne doit pas payer ce coût.
        """
        if self._model is None:
            # Import local : PyTorch n'est chargé que si on en a besoin.
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self._model_name)
            actual = model.get_embedding_dimension()
            if actual != self._dimension:
                # Échec immédiat avec un message clair, plutôt qu'une erreur
                # de dimension plus loin dans la base vectorielle.
                raise ValueError(
                    f"le modèle {self._model_name!r} produit des vecteurs de dimension {actual}, "
                    f"mais SENTENCE_TRANSFORMER_DIMENSION vaut {self._dimension}"
                )
            self._model = model
        return self._model
