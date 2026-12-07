"""Tests UNITAIRES de ``ChatbotService`` : faux embedder, fausse base et faux LLM.

Aucun appel réseau : on vérifie le contexte envoyé au LLM, le filtrage des
événements et la réponse renvoyée. Le test avec un vrai LLM est dans
``test_chatbot_service_integration.py``.
"""

from datetime import date

import pytest

from puls_events.model import Chunk, SearchResult
from puls_events.service import ChatbotAnswer, ChatbotService, SearchService
from puls_events.service.chatbot_service import (
    NO_RESULT_ANSWER,
    NO_UPCOMING_ANSWER,
    build_context,
    format_french_date,
    keep_upcoming_events,
)
from tests.fakes import FakeEmbedder, FakeVectorStore, RecordingChatModel

TODAY = date(2026, 12, 7)  # un lundi


def result(event_uid: str, last_day: str, score: float = 0.9, chunk_index: int = 0) -> SearchResult:
    """Résultat de recherche de test pour un événement qui se termine le ``last_day``."""
    metadata = {
        "title": f"Événement {event_uid}",
        "url": f"https://openagenda.com/{event_uid}",
        "firstdate_begin": f"{last_day}T18:00:00+00:00",
        "lastdate_end": f"{last_day}T20:00:00+00:00",
    }
    chunk = Chunk(
        id=f"{event_uid}-{chunk_index}", event_uid=event_uid, text=f"Titre : Événement {event_uid}", metadata=metadata
    )
    return SearchResult(chunk=chunk, score=score)


def make_chatbot(search_results, llm_answer="Je vous recommande l'événement 1."):
    """Assemble le chatbot avec des faux ; renvoie aussi les faux pour les vérifications."""
    store = FakeVectorStore(search_results=search_results)
    chat_model = RecordingChatModel(responses=[llm_answer])
    search_service = SearchService(FakeEmbedder(), store)
    chatbot = ChatbotService(search_service, chat_model, today=TODAY)
    return chatbot, store, chat_model


# --- ask -------------------------------------------------------------------


def test_ask_returns_llm_answer_and_sources():
    upcoming = result("1", "2026-12-13")
    chatbot, _, _ = make_chatbot([upcoming])

    answer = chatbot.ask("un concert ce week-end ?")

    assert answer == ChatbotAnswer(answer="Je vous recommande l'événement 1.", sources=[upcoming])


def test_ask_sends_date_context_and_question_to_llm():
    chatbot, _, chat_model = make_chatbot([result("1", "2026-12-13")])

    chatbot.ask("un concert ce week-end ?")

    assert len(chat_model.prompts) == 1  # un seul appel au LLM
    prompt = chat_model.prompts[0]
    assert "Nous sommes le lundi 07/12/2026" in prompt
    assert "Titre : Événement 1" in prompt
    assert "Période : du 2026-12-13 au 2026-12-13" in prompt
    assert "Lien : https://openagenda.com/1" in prompt
    assert "Question : un concert ce week-end ?" in prompt


def test_ask_searches_more_candidates_than_k():
    # Beaucoup d'événements passés : la base est interrogée avec k * 10.
    chatbot, store, _ = make_chatbot([result("1", "2026-12-13")])

    chatbot.ask("concert", k=3)

    assert len(store.search_calls) == 1
    _query_vector, asked_k = store.search_calls[0]
    assert asked_k == 30


def test_ask_does_not_give_past_events_to_llm():
    past = result("ancien", "2026-06-21")
    upcoming = result("futur", "2026-12-13")
    chatbot, _, chat_model = make_chatbot([past, upcoming])

    answer = chatbot.ask("concert")

    assert answer.sources == [upcoming]
    assert "Événement ancien" not in chat_model.prompts[0]


def test_ask_with_only_past_events_does_not_call_llm():
    chatbot, _, chat_model = make_chatbot([result("ancien", "2026-06-21")])

    answer = chatbot.ask("concert")

    assert answer == ChatbotAnswer(answer=NO_UPCOMING_ANSWER, sources=[])
    assert chat_model.prompts == []


def test_ask_with_empty_store_does_not_call_llm():
    chatbot, _, chat_model = make_chatbot([])

    answer = chatbot.ask("concert")

    assert answer == ChatbotAnswer(answer=NO_RESULT_ANSWER, sources=[])
    assert chat_model.prompts == []


@pytest.mark.parametrize("question", ["", "   "])
def test_ask_rejects_empty_question(question):
    chatbot, _, _ = make_chatbot([result("1", "2026-12-13")])

    with pytest.raises(ValueError, match="vide"):
        chatbot.ask(question)


# --- keep_upcoming_events --------------------------------------------------


def test_keep_upcoming_events_keeps_today_and_future():
    ends_today = result("aujourdhui", "2026-12-07")
    ended_yesterday = result("hier", "2026-12-06")
    future = result("futur", "2027-01-15")

    kept = keep_upcoming_events([ends_today, ended_yesterday, future], TODAY, k=5)

    assert kept == [ends_today, future]


def test_keep_upcoming_events_keeps_one_chunk_per_event():
    first_chunk = result("1", "2026-12-13", chunk_index=0)
    second_chunk = result("1", "2026-12-13", chunk_index=1)
    other = result("2", "2026-12-13")

    kept = keep_upcoming_events([first_chunk, second_chunk, other], TODAY, k=5)

    assert kept == [first_chunk, other]


def test_keep_upcoming_events_stops_at_k():
    results = [result("1", "2026-12-13"), result("2", "2026-12-13"), result("3", "2026-12-13")]

    kept = keep_upcoming_events(results, TODAY, k=2)

    assert len(kept) == 2
    assert kept[0].chunk.event_uid == "1"
    assert kept[1].chunk.event_uid == "2"


def test_keep_upcoming_events_keeps_event_without_date():
    chunk = Chunk(id="x-0", event_uid="x", text="Sans date", metadata={})
    no_date = SearchResult(chunk=chunk, score=0.5)

    kept = keep_upcoming_events([no_date], TODAY, k=5)

    assert kept == [no_date]


# --- build_context et format_french_date -----------------------------------


def test_build_context_numbers_events_and_adds_period_and_link():
    context = build_context([result("1", "2026-12-13"), result("2", "2027-01-15")])

    expected = (
        "[1]\nTitre : Événement 1\nPériode : du 2026-12-13 au 2026-12-13\nLien : https://openagenda.com/1"
        "\n\n"
        "[2]\nTitre : Événement 2\nPériode : du 2027-01-15 au 2027-01-15\nLien : https://openagenda.com/2"
    )
    assert context == expected


def test_build_context_skips_missing_period_and_link():
    chunk = Chunk(id="x-0", event_uid="x", text="Titre : Sans date", metadata={})

    context = build_context([SearchResult(chunk=chunk, score=0.5)])

    assert context == "[1]\nTitre : Sans date"


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 7), "lundi 07/12/2026"),
        (date(2026, 12, 13), "dimanche 13/12/2026"),
    ],
)
def test_format_french_date(day, expected):
    assert format_french_date(day) == expected
