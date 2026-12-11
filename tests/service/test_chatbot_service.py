"""Tests UNITAIRES de ``ChatbotService`` : faux LLM, aucun appel réseau.

Le vrai ``SearchService`` est utilisé, mais avec un faux embedder et une
fausse base vectorielle (voir ``tests/fakes.py``) : on choisit à l'avance les
événements « trouvés », puis on vérifie le prompt envoyé au LLM.
"""

import dataclasses
import json
from datetime import date

import pytest

from puls_events.chunking import RecursiveTextChunker
from puls_events.model import AgendaEvent, AnswerSource, ChatbotAnswer, Chunk, Period, SearchResult
from puls_events.service import ChatbotService, IndexingService, SearchService
from puls_events.service.chatbot_service import NO_EVENT_ANSWER
from puls_events.storage import FaissVectorStore
from tests.fakes import (
    FakeAgendaEventSource,
    FakeEmbedder,
    FakePeriodExtractor,
    FakeRecordingChatModel,
    FakeVectorStore,
)

JAZZ = SearchResult(
    Chunk(
        id="jazz-0",
        event_uid="jazz",
        text="Titre : Soirée jazz manouche\nDates : samedi 13 juin, 20h30\nLieu : Salle des fêtes, Brunoy",
        metadata={"title": "Soirée jazz manouche", "url": "https://openagenda.com/jazz"},
    ),
    score=0.83,
)
BIG_BAND = SearchResult(
    Chunk(
        id="bigband-0",
        event_uid="bigband",
        text="Titre : Big Band de l'Essonne\nDates : dimanche 14 juin, 16h00\nLieu : Théâtre de l'Agora, Évry",
        metadata={"title": "Big Band de l'Essonne"},  # pas d'URL
    ),
    score=0.78,
)


def create_chatbot(
    search_results: list[SearchResult], responses: list[str]
) -> tuple[ChatbotService, FakeVectorStore, FakeRecordingChatModel]:
    """Assemble un chatbot avec des faux ; renvoie aussi les faux pour les vérifications."""
    store = FakeVectorStore(search_results=search_results)
    search_service = SearchService(FakeEmbedder(), store)
    chat_model = FakeRecordingChatModel(responses=responses)
    chatbot = ChatbotService(search_service, chat_model)
    return chatbot, store, chat_model


def test_ask_returns_llm_answer():
    chatbot, _, _ = create_chatbot([JAZZ], responses=["Allez à la soirée jazz de Brunoy !"])

    chatbot_answer = chatbot.ask("Un concert de jazz ?")

    assert chatbot_answer.answer == "Allez à la soirée jazz de Brunoy !"


def test_ask_returns_found_events_as_sources_in_search_order():
    chatbot, _, _ = create_chatbot([JAZZ, BIG_BAND], responses=["..."])

    chatbot_answer = chatbot.ask("Un concert de jazz ?")

    assert chatbot_answer.sources == [
        AnswerSource(
            event_uid="jazz",
            title="Soirée jazz manouche",
            city=None,
            daterange=None,
            url="https://openagenda.com/jazz",
            score=0.83,
        ),
        AnswerSource(
            event_uid="bigband",
            title="Big Band de l'Essonne",
            city=None,
            daterange=None,
            url=None,  # pas d'URL dans les métadonnées
            score=0.78,
        ),
    ]


def test_several_chunks_of_one_event_give_one_source():
    # Deuxième chunk du même événement JAZZ, moins proche de la question.
    jazz_second_chunk = SearchResult(
        Chunk(id="jazz-1", event_uid="jazz", text="Suite de la description", metadata=JAZZ.chunk.metadata),
        score=0.70,
    )
    chatbot, _, _ = create_chatbot([JAZZ, BIG_BAND, jazz_second_chunk], responses=["..."])

    chatbot_answer = chatbot.ask("Un concert de jazz ?")

    event_uids = [source.event_uid for source in chatbot_answer.sources]
    assert event_uids == ["jazz", "bigband"]
    assert chatbot_answer.sources[0].score == 0.83  # le chunk le plus proche est gardé


def test_answer_converts_to_json():
    # Ce que renverrait une API REST : dataclasses.asdict, puis json.dumps.
    chatbot, _, _ = create_chatbot([JAZZ], responses=["Allez à Brunoy !"])

    chatbot_answer = chatbot.ask("Un concert de jazz ?")
    data = json.loads(json.dumps(dataclasses.asdict(chatbot_answer)))

    assert data["answer"] == "Allez à Brunoy !"
    assert data["sources"][0]["url"] == "https://openagenda.com/jazz"


def test_ask_searches_the_question_in_the_vector_store():
    chatbot, store, _ = create_chatbot([JAZZ], responses=["..."])

    chatbot.ask("Un concert de jazz ?")

    assert len(store.search_calls) == 1  # une seule recherche par question


def test_prompt_contains_question_and_found_events():
    chatbot, _, chat_model = create_chatbot([JAZZ, BIG_BAND], responses=["..."])

    chatbot.ask("Un concert de jazz ?")

    # Un seul appel au LLM, avec un prompt « augmenté ».
    assert len(chat_model.prompts) == 1
    prompt = chat_model.prompts[0]
    assert "Un concert de jazz ?" in prompt
    assert "Soirée jazz manouche" in prompt
    assert "Big Band de l'Essonne" in prompt
    assert "N'invente aucun événement" in prompt  # les consignes sont présentes


def test_prompt_numbers_events_in_search_order():
    chatbot, _, chat_model = create_chatbot([JAZZ, BIG_BAND], responses=["..."])

    chatbot.ask("Un concert de jazz ?")

    prompt = chat_model.prompts[0]
    assert "Événement 1 :\nTitre : Soirée jazz manouche" in prompt
    assert "Événement 2 :\nTitre : Big Band de l'Essonne" in prompt


def test_prompt_adds_event_url_when_present():
    chatbot, _, chat_model = create_chatbot([JAZZ, BIG_BAND], responses=["..."])

    chatbot.ask("Un concert de jazz ?")

    prompt = chat_model.prompts[0]
    assert "Lien : https://openagenda.com/jazz" in prompt
    assert prompt.count("Lien :") == 1  # BIG_BAND n'a pas d'URL : pas de ligne « Lien »


def test_no_event_found_returns_fixed_answer_without_calling_llm():
    chatbot, _, chat_model = create_chatbot([], responses=["..."])

    chatbot_answer = chatbot.ask("Un concert de jazz ?")

    assert chatbot_answer == ChatbotAnswer(answer=NO_EVENT_ANSWER, sources=[])
    assert chat_model.prompts == []  # le LLM n'a pas été appelé


def test_each_question_is_answered_without_memory():
    chatbot, store, chat_model = create_chatbot([JAZZ], responses=["réponse 1", "réponse 2"])

    assert chatbot.ask("question 1").answer == "réponse 1"
    assert chatbot.ask("question 2").answer == "réponse 2"

    # Une recherche par question, et le 2e prompt ne contient pas la 1re question.
    assert len(store.search_calls) == 2
    assert "question 1" not in chat_model.prompts[1]


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_is_rejected_without_search_nor_llm(question):
    chatbot, store, chat_model = create_chatbot([JAZZ], responses=["..."])

    with pytest.raises(ValueError, match="vide"):
        chatbot.ask(question)

    assert store.search_calls == []  # aucune recherche
    assert chat_model.prompts == []  # aucun appel au LLM


def test_index_then_ask_end_to_end_with_faiss():
    """Scénario complet sans réseau : vrai découpeur + vraie base FAISS en mémoire.

    Seuls la source, le modèle d'embedding et le LLM sont des faux. On vérifie
    que l'événement le plus proche de la question arrive en tête du prompt.
    """
    events = [
        AgendaEvent.from_record({"uid": "1", "title_fr": "Exposition de peinture", "location_city": "Brunoy"}),
        AgendaEvent.from_record({"uid": "2", "title_fr": "Concert de jazz", "location_city": "Évry"}),
    ]
    embedder = FakeEmbedder(dimension=64)
    store = FaissVectorStore(embedder.dimension())  # en mémoire
    IndexingService(FakeAgendaEventSource(events), RecursiveTextChunker(), embedder, store).index_all()

    chat_model = FakeRecordingChatModel(responses=["Le concert de jazz à Évry."])
    chatbot = ChatbotService(SearchService(embedder, store), chat_model)

    chatbot_answer = chatbot.ask("un concert de jazz ?")

    assert chatbot_answer.answer == "Le concert de jazz à Évry."
    assert chatbot_answer.sources[0].title == "Concert de jazz"
    assert "Événement 1 :\nTitre : Concert de jazz" in chat_model.prompts[0]


FRIDAY = date(2026, 12, 11)
WEEKEND = Period(date(2026, 12, 12), date(2026, 12, 13))
JAZZ_SATURDAY = SearchResult(
    Chunk(
        "jazz-sat-0",
        "jazz-sat",
        "Titre : Jazz du samedi\nDates : samedi 12 décembre",
        metadata={
            "title": "Jazz du samedi",
            "firstdate_begin": "2026-12-12T19:00:00+00:00",
            "lastdate_end": "2026-12-12T21:00:00+00:00",
        },
    ),
    score=0.8,
)


def create_dated_chatbot(search_results, responses, period):
    """Chatbot avec un faux extracteur de période et une date du jour fixe (vendredi 11 décembre 2026)."""
    store = FakeVectorStore(search_results=search_results)
    chat_model = FakeRecordingChatModel(responses=responses)
    extractor = FakePeriodExtractor(period)
    chatbot = ChatbotService(SearchService(FakeEmbedder(), store), chat_model, period_extractor=extractor, today=lambda: FRIDAY)
    return chatbot, chat_model, extractor


def test_extractor_receives_question_and_today():
    chatbot, _, extractor = create_dated_chatbot([JAZZ_SATURDAY], ["..."], WEEKEND)

    chatbot.ask("Du jazz ce week-end ?")

    assert extractor.calls == [("Du jazz ce week-end ?", FRIDAY)]


def test_prompt_contains_today_and_period():
    chatbot, chat_model, _ = create_dated_chatbot([JAZZ_SATURDAY], ["..."], WEEKEND)

    chatbot_answer = chatbot.ask("Du jazz ce week-end ?")

    prompt = chat_model.prompts[0]
    assert "Date du jour : vendredi 11 décembre 2026." in prompt
    assert "Période demandée : du samedi 12 décembre 2026 au dimanche 13 décembre 2026." in prompt
    assert chatbot_answer.period == WEEKEND


def test_prompt_without_period_still_contains_today():
    chatbot, chat_model, _ = create_dated_chatbot([JAZZ], ["..."], None)

    chatbot_answer = chatbot.ask("Un concert de jazz ?")

    assert "Date du jour : vendredi 11 décembre 2026." in chat_model.prompts[0]
    assert "Période demandée" not in chat_model.prompts[0]
    assert chatbot_answer.period is None


def test_no_event_during_the_period_gives_fixed_answer_without_llm():
    # JAZZ n'a pas de dates : écarté par le filtre.
    chatbot, chat_model, _ = create_dated_chatbot([JAZZ], ["ne doit pas servir"], WEEKEND)

    chatbot_answer = chatbot.ask("Du jazz ce week-end ?")

    assert chatbot_answer.answer == (
        "Je n'ai trouvé aucun événement correspondant à votre question pendant la période demandée "
        "(du samedi 12 décembre 2026 au dimanche 13 décembre 2026)."
    )
    assert chatbot_answer.sources == []
    assert chatbot_answer.period == WEEKEND
    assert chat_model.prompts == []  # le LLM n'a pas été appelé
