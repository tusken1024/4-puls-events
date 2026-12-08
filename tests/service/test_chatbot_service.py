"""Tests UNITAIRES de ``ChatbotService`` : faux LLM, aucun appel réseau.

On vérifie que la question part telle quelle vers le LLM et que sa réponse
revient telle quelle. Le test avec un vrai LLM est dans
``test_chatbot_service_integration.py``.
"""

import pytest

from puls_events.service import ChatbotService
from tests.fakes import FakeRecordingChatModel


def test_ask_returns_llm_answer():
    chat_model = FakeRecordingChatModel(responses=["Bonjour !"])
    chatbot = ChatbotService(chat_model)

    answer = chatbot.ask("Salut ?")

    assert answer == "Bonjour !"


def test_ask_sends_question_unchanged_to_llm():
    chat_model = FakeRecordingChatModel(responses=["..."])
    chatbot = ChatbotService(chat_model)

    chatbot.ask("Un concert de jazz ce week-end ?")

    # Passe-plat : aucun prompt système, aucun contexte ajouté.
    assert chat_model.prompts == ["Un concert de jazz ce week-end ?"]


def test_each_question_gets_its_own_answer():
    chat_model = FakeRecordingChatModel(responses=["réponse 1", "réponse 2"])
    chatbot = ChatbotService(chat_model)

    assert chatbot.ask("question 1") == "réponse 1"
    assert chatbot.ask("question 2") == "réponse 2"
    assert chat_model.prompts == ["question 1", "question 2"]


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_is_rejected_without_calling_llm(question):
    chat_model = FakeRecordingChatModel(responses=["..."])
    chatbot = ChatbotService(chat_model)

    with pytest.raises(ValueError, match="vide"):
        chatbot.ask(question)

    assert chat_model.prompts == []  # le LLM n'a pas été appelé
