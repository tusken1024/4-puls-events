"""Tests UNITAIRES de ``EvaluationService`` : faux chatbot et faux embedder."""

import pytest

from puls_events.model import Chunk, SearchResult
from puls_events.service import ChatbotAnswer
from tests.evaluation.evaluation_service import EvaluationService
from tests.evaluation.model import EvaluationCase
from tests.fakes import FakeEmbedder


class FakeChatbotService:
    """Faux chatbot : réponses fixées à l'avance, par question."""

    def __init__(self, answers):
        self.answers = answers  # dict question → ChatbotAnswer
        self.calls = []

    def ask(self, question, k):
        self.calls.append((question, k))
        return self.answers[question]


def source(event_uid):
    return SearchResult(Chunk(f"{event_uid}-0", event_uid, "texte"), 0.8)


def test_evaluate_scores_each_case():
    cases = [
        EvaluationCase("jazz", "Du jazz ?", "Concert de jazz à Massy", ["1"]),
        EvaluationCase("hors-sujet", "Le Japon ?", "Aucun événement", []),
    ]
    chatbot = FakeChatbotService(
        {
            "Du jazz ?": ChatbotAnswer(answer="Concert de jazz à Massy", sources=[source("1"), source("2")]),
            "Le Japon ?": ChatbotAnswer(answer="Je ne sais pas", sources=[]),
        }
    )
    service = EvaluationService(chatbot, FakeEmbedder())

    results = service.evaluate(cases, k=3)

    assert chatbot.calls == [("Du jazz ?", 3), ("Le Japon ?", 3)]
    assert len(results) == 2

    jazz = results[0]
    assert jazz.case == cases[0]
    assert jazz.answer == "Concert de jazz à Massy"
    assert jazz.source_event_uids == ["1", "2"]
    assert jazz.similarity == pytest.approx(1.0)  # même texte que la référence
    assert jazz.exact_match is True
    assert jazz.expected_event_found is True

    off_topic = results[1]
    assert off_topic.similarity < 1.0
    assert off_topic.exact_match is False
    assert off_topic.expected_event_found is None  # aucun événement attendu
