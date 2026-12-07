"""Service d'ÉVALUATION : pose chaque question de test au chatbot et note la réponse.

Pour chaque question du jeu de test :
  1. le chatbot répond (recherche + LLM), comme pour un utilisateur ;
  2. sa réponse est comparée à la réponse annotée par un humain (voir
     ``puls_events/evaluation/metrics.py``).
"""

from __future__ import annotations

from puls_events.embedding import Embedder
from puls_events.evaluation.metrics import exact_match, expected_event_found, semantic_similarity
from puls_events.model import EvaluationCase, EvaluationResult
from puls_events.service.chatbot_service import DEFAULT_TOP_K, ChatbotService


class EvaluationService:
    """Évalue le chatbot sur des questions dont la réponse attendue est connue."""

    def __init__(self, chatbot_service: ChatbotService, embedder: Embedder) -> None:
        self._chatbot_service = chatbot_service
        # Le même modèle d'embedding que la recherche, pour la similarité de sens.
        self._embedder = embedder

    def evaluate(self, cases: list[EvaluationCase], k: int = DEFAULT_TOP_K) -> list[EvaluationResult]:
        results = []
        for case in cases:
            results.append(self._evaluate_case(case, k))
        return results

    def _evaluate_case(self, case: EvaluationCase, k: int) -> EvaluationResult:
        chatbot_answer = self._chatbot_service.ask(case.question, k=k)

        source_event_uids = []
        for source in chatbot_answer.sources:
            source_event_uids.append(source.chunk.event_uid)

        return EvaluationResult(
            case=case,
            answer=chatbot_answer.answer,
            source_event_uids=source_event_uids,
            similarity=semantic_similarity(self._embedder, chatbot_answer.answer, case.reference_answer),
            exact_match=exact_match(chatbot_answer.answer, case.reference_answer),
            expected_event_found=expected_event_found(case.expected_event_uids, source_event_uids),
        )
