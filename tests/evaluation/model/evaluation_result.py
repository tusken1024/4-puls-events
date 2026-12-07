"""Modèle : le résultat du chatbot sur une question de test."""

from __future__ import annotations

from dataclasses import dataclass

from tests.evaluation.model.evaluation_case import EvaluationCase


@dataclass(frozen=True)
class EvaluationResult:
    """Réponse du chatbot à une question de test, et ses scores."""

    case: EvaluationCase
    answer: str  # réponse du chatbot
    source_event_uids: list[str]  # événements donnés au LLM comme contexte
    similarity: float  # similarité cosinus réponse ↔ réponse de référence (1 = même sens)
    exact_match: bool  # mêmes mots, à la casse, aux accents et à la ponctuation près
    # Un événement attendu est-il parmi les sources ? None si la question
    # n'attend aucun événement (non applicable).
    expected_event_found: bool | None
