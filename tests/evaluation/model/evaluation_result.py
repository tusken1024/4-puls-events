"""Modèle : le résultat du chatbot sur une question de test."""

from __future__ import annotations

from dataclasses import dataclass

from tests.evaluation.model.evaluation_case import EvaluationCase


@dataclass(frozen=True)
class EvaluationResult:
    """Réponse du chatbot à une question de test, et ses scores."""

    case: EvaluationCase
    answer: str  # réponse du chatbot
    similarity: float  # similarité cosinus réponse ↔ réponse de référence (1 = même sens)
    exact_match: bool  # mêmes mots, à la casse, aux accents et à la ponctuation près
