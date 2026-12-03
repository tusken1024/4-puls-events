"""Modèle : un morceau de texte (chunk) prêt à être vectorisé et stocké.

>>> Équivalent Spring AI : la classe ``org.springframework.ai.document.Document``
>>> (un texte + des métadonnées), produite par un ``TextSplitter``.

Pourquoi découper ? Un modèle d'embedding transforme un texte en UN vecteur.
Plus le texte est long, plus ce vecteur est « moyen » et moins la recherche est
précise. On découpe donc chaque événement en morceaux de taille raisonnable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """Un morceau d'événement.

    ≈ ``record Chunk(String id, String eventUid, String text, Map<String, Object> metadata)``
    """

    id: str  # identifiant unique du chunk : "<uid de l'événement>-<numéro>"
    event_uid: str  # événement d'origine (≈ clé étrangère vers AgendaEvent)
    text: str  # le texte qui sera vectorisé
    # Métadonnées affichables dans une réponse (titre, ville, URL, dates…).
    # Valeurs simples uniquement (str, int, float, bool) pour rester
    # sérialisables en JSON (fichier FAISS, colonne JSONB PostgreSQL).
    #
    # Approche Python : on n'écrit PAS ``metadata: dict = {}``. Une valeur par
    # défaut est évaluée UNE SEULE FOIS : le même dict serait partagé par toutes
    # les instances (un peu comme un champ ``static``). ``field(default_factory=dict)``
    # crée un nouveau dict à chaque construction (≈ ``new HashMap<>()``).
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    """Un résultat de recherche : le chunk trouvé et son score de similarité.

    ``score`` = similarité cosinus, entre -1 et 1 : plus c'est proche de 1,
    plus le chunk ressemble à la question. Les deux bases (FAISS, PostgreSQL)
    renvoient le même type de score, pour être interchangeables.
    """

    chunk: Chunk
    score: float
