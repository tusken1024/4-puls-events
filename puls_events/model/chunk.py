"""Modèle : un morceau de texte (chunk) prêt à être vectorisé et stocké.

Un chunk = un texte + des métadonnées. Il est produit par la couche découpage
(``chunking``), vectorisé par ``embedding`` puis enregistré par ``storage``.

Pourquoi découper ? Un modèle d'embedding transforme un texte en UN vecteur.
Plus le texte est long, plus ce vecteur est « moyen » et moins la recherche est
précise. On découpe donc chaque événement en morceaux de taille raisonnable.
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
    # Valeurs simples uniquement (str, int, float, bool) pour rester
    # sérialisables en JSON (fichier FAISS, colonne JSONB PostgreSQL).
    #
    # Piège classique : en Python, une valeur par défaut est évaluée UNE SEULE
    # FOIS, à la définition. Dans une classe normale,
    # ``def __init__(self, metadata={})`` partagerait donc le même dict entre
    # toutes les instances : modifier l'un modifierait les autres.
    # Pour éviter ce piège, ``@dataclass`` REFUSE ``metadata: dict = {}`` : la
    # classe lève ``ValueError`` dès sa définition. ``field(default_factory=dict)``
    # appelle ``dict()`` à chaque construction et crée donc un nouveau dict par
    # instance.
    metadata: dict[str, Any] = field(default_factory=dict)
