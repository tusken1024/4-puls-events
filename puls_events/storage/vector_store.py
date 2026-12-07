"""Interface de la couche STOCKAGE : la base vectorielle.

Une base vectorielle enregistre des chunks avec leur vecteur, puis retrouve
les chunks dont le vecteur est le plus proche de celui d'une question.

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


# Validation commune aux deux implémentations, appelée au début de chaque
# ``add``. Une simple fonction du module suffit : pas besoin de classe.
def check_add_arguments(chunks: list[Chunk], vectors: list[list[float]], dimension: int) -> None:
    """Lève ``ValueError`` si les arguments de ``add`` sont incohérents."""
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks mais {len(vectors)} vecteurs")

    # zip(a, b) parcourt les deux listes en parallèle : (chunks[0], vectors[0]),
    # (chunks[1], vectors[1]), etc.
    for chunk, vector in zip(chunks, vectors):
        if len(vector) != dimension:
            raise ValueError(f"vecteur de dimension {len(vector)} pour {chunk.id}, attendu {dimension}")

    # Un set (ensemble) ne contient jamais deux fois la même valeur : on s'en
    # sert pour repérer les ids déjà vus.
    seen_ids = set()
    for chunk in chunks:
        if chunk.id in seen_ids:
            raise ValueError("ids de chunks en double dans le même ajout")
        seen_ids.add(chunk.id)
