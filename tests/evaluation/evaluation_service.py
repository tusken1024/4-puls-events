"""Service d'ÉVALUATION : pose chaque question de test au chatbot et note la réponse.

Pour chaque question du jeu de test :
  1. le chatbot répond, comme pour un utilisateur ;
  2. sa réponse est comparée à la réponse annotée par un humain (voir
     ``metrics.py``).
"""

from __future__ import annotations

from puls_events.embedding import Embedder
from puls_events.service import ChatbotService
from tests.evaluation.metrics import exact_match, semantic_similarity
from tests.evaluation.model import EvaluationCase, EvaluationResult


class EvaluationService:
    """Évalue le chatbot sur des questions dont la réponse attendue est connue."""

    def __init__(self, chatbot_service: ChatbotService, embedder: Embedder) -> None:
        self._chatbot_service = chatbot_service
        # Modèle d'embedding qui sert à mesurer la similarité de sens.
        self._embedder = embedder

    def evaluate(self, cases: list[EvaluationCase]) -> list[EvaluationResult]:
        results = []
        for case in cases:
            results.append(self._evaluate_case(case))
        return results

    def _evaluate_case(self, case: EvaluationCase) -> EvaluationResult:
        answer = self._chatbot_service.ask(case.question)
        return EvaluationResult(
            case=case,
            answer=answer,
            similarity=semantic_similarity(self._embedder, answer, case.reference_answer),
            exact_match=exact_match(answer, case.reference_answer),
        )
