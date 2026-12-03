"""Interface de la couche STOCKAGE : la base vectorielle.

>>> Équivalent Spring AI : l'interface ``VectorStore`` (implémentations
>>> ``PgVectorStore``, ``RedisVectorStore``…), ou en Spring Data classique un
>>> ``Repository`` avec plusieurs implémentations.
>>>
>>>     public interface VectorStore {
>>>         void add(List<Chunk> chunks, List<float[]> vectors);
>>>         List<SearchResult> search(float[] queryVector, int k);
>>>         int count();
>>>         void clear();
>>>     }

Deux implémentations interchangeables :
  - ``FaissVectorStore``    : index FAISS en mémoire, sauvegardé dans des fichiers ;
  - ``PostgresVectorStore`` : table PostgreSQL avec l'extension pgvector.

Le CONTRAT (identique pour les deux, vérifié par
``tests/storage/test_vector_store_contract.py``) :
  - ``score`` = similarité cosinus (1 = identique) ; résultats du plus proche
    au plus lointain ;
  - ``add`` lève ``ValueError`` si les listes n'ont pas la même taille, si un
    vecteur n'a pas la bonne dimension, ou si un id existe déjà. Dans ce cas,
    RIEN n'est ajouté (tout ou rien, comme une transaction).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from puls_events.model import Chunk, SearchResult


class VectorStore(ABC):
    """Stocke des chunks avec leur vecteur et retrouve les plus proches d'une question."""

    @abstractmethod
    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Ajoute les chunks ; ``vectors[i]`` est le vecteur de ``chunks[i]``."""

    @abstractmethod
    def search(self, query_vector: list[float], k: int = 5) -> list[SearchResult]:
        """Les ``k`` chunks les plus proches du vecteur de la question."""

    @abstractmethod
    def count(self) -> int:
        """Nombre de chunks stockés."""

    @abstractmethod
    def clear(self) -> None:
        """Supprime tous les chunks (avant une réindexation complète)."""


# Validation commune aux deux implémentations (fonction du module, ≈ méthode
# ``static`` d'une classe utilitaire). Appelée au début de chaque ``add``.
#
# Approche Python : en Java on aurait peut-être une classe abstraite
# ``AbstractVectorStore`` (template method). Ici une simple fonction partagée
# suffit et garde l'interface « pure ».
def check_add_arguments(chunks: list[Chunk], vectors: list[list[float]], dimension: int) -> None:
    """Lève ``ValueError`` si les arguments de ``add`` sont incohérents."""
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks mais {len(vectors)} vecteurs")
    for chunk, vector in zip(chunks, vectors):  # zip ≈ parcourir deux listes en parallèle
        if len(vector) != dimension:
            raise ValueError(f"vecteur de dimension {len(vector)} pour {chunk.id}, attendu {dimension}")
    ids = [c.id for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("ids de chunks en double dans le même ajout")
