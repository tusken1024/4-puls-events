"""Modèle : le bilan chiffré d'une évaluation du chatbot."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationSummary:
    """Moyennes calculées sur toutes les questions de test."""

    case_count: int
    mean_similarity: float  # moyenne des similarités (0 à 1)
    exact_match_rate: float  # part des réponses identiques à la référence (0 à 1)
    # Part des questions où un événement attendu est retrouvé, calculée sur les
    # seules questions qui attendent un événement. None s'il n'y en a aucune.
    retrieval_hit_rate: float | None
