"""Modèle : un résultat de recherche sémantique.

Produit par la couche storage (``VectorStore.search``) et renvoyé par la
couche service (``SearchService.search``).
"""

from __future__ import annotations

from dataclasses import dataclass

from puls_events.model.chunk import Chunk


@dataclass(frozen=True)
class SearchResult:
    """Un résultat de recherche : le chunk trouvé et son score de similarité.

    ``score`` = similarité cosinus, entre -1 et 1 : plus c'est proche de 1,
    plus le chunk ressemble à la question.
    """

    chunk: Chunk
    score: float
