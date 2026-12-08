"""Tests UNITAIRES de ``EvaluationService`` : faux chatbot et faux embedder."""

import pytest

from tests.evaluation.evaluation_service import EvaluationService
from tests.evaluation.model import EvaluationCase
from tests.fakes import FakeEmbedder


class FakeChatbotService:
    """Faux chatbot : réponses fixées à l'avance, par question."""

    def __init__(self, answers):
        self.answers = answers  # dict question → réponse
        self.questions = []

    def ask(self, question):
        self.questions.append(question)
        return self.answers[question]


def test_evaluate_scores_each_case():
    cases = [
        EvaluationCase("jazz", "Du jazz ?", "Concert de jazz à Massy", ["1"]),
        EvaluationCase("hors-sujet", "Le Japon ?", "Aucun événement", []),
    ]
    chatbot = FakeChatbotService(
        {
            "Du jazz ?": "Concert de jazz à Massy",
            "Le Japon ?": "Je ne sais pas",
        }
    )
    service = EvaluationService(chatbot, FakeEmbedder())

    results = service.evaluate(cases)

    assert chatbot.questions == ["Du jazz ?", "Le Japon ?"]
    assert len(results) == 2

    jazz = results[0]
    assert jazz.case == cases[0]
    assert jazz.answer == "Concert de jazz à Massy"
    assert jazz.similarity == pytest.approx(1.0)  # même texte que la référence
    assert jazz.exact_match is True

    off_topic = results[1]
    assert off_topic.similarity < 1.0
    assert off_topic.exact_match is False
