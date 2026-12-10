"""Modèle : un morceau de texte (chunk) prêt à être vectorisé et stocké.

Un chunk = un texte + des métadonnées. Il est produit par la couche découpage
(``chunking``), vectorisé par ``embedding`` puis enregistré par ``storage``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """Un morceau d'événement."""

    id: str  # identifiant unique du chunk : "<uid de l'événement>-<numéro>"
    event_uid: str  # uid de l'AgendaEvent d'origine
    text: str  # le texte qui sera vectorisé
    # Métadonnées affichables dans une réponse (titre, ville, URL, dates…).
    metadata: dict[str, Any] = field(default_factory=dict)
