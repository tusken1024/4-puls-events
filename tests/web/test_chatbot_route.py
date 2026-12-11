"""Tests de l'API REST du chatbot : vraies requêtes HTTP, sans réseau.

``TestClient`` (fourni par FastAPI) envoie les requêtes directement à
l'application, sans démarrer de serveur. Le chatbot est assemblé avec des
faux (embedder, base vectorielle, LLM) : on vérifie le contrat HTTP (codes,
JSON, validation), pas la qualité des réponses.
"""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from puls_events.api import create_app
from puls_events.chunking import RecursiveTextChunker
from puls_events.model import Chunk, Period, SearchResult
from puls_events.service import ChatbotService, IndexingService, SearchService
from puls_events.service.chatbot_service import NO_EVENT_ANSWER
from tests.fakes import (
    FakeAgendaEventSource,
    FakeEmbedder,
    FakePeriodExtractor,
    FakeRecordingChatModel,
    FakeVectorStore,
    make_metadata_service,
)

JAZZ = SearchResult(
    Chunk(
        id="jazz-0",
        event_uid="jazz",
        text="Titre : Soirée jazz manouche\nDates : samedi 13 juin, 20h30\nLieu : Salle des fêtes, Brunoy",
        metadata={
            "title": "Soirée jazz manouche",
            "city": "Brunoy",
            "daterange": "samedi 13 juin, 20h30",
            "url": "https://openagenda.com/jazz",
        },
    ),
    score=0.83,
)


def create_client(
    search_results: list[SearchResult], responses: list[str]
) -> tuple[TestClient, FakeRecordingChatModel]:
    """Application complète, mais avec un chatbot assemblé avec des faux."""
    chat_model = FakeRecordingChatModel(responses=responses)
    embedder = FakeEmbedder()
    store = FakeVectorStore(search_results=search_results)
    search_service = SearchService(embedder, store)
    indexing_service = IndexingService(FakeAgendaEventSource([]), RecursiveTextChunker(), embedder, store)
    app = create_app(ChatbotService(search_service, chat_model), indexing_service, make_metadata_service(store))
    return TestClient(app), chat_model


def test_ask_returns_answer_and_sources_as_json():
    client, _ = create_client([JAZZ], responses=["Allez à la soirée jazz de Brunoy !"])

    response = client.post("/ask", json={"question": "Un concert de jazz ?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Allez à la soirée jazz de Brunoy !",
        "sources": [
            {
                "event_uid": "jazz",
                "title": "Soirée jazz manouche",
                "city": "Brunoy",
                "daterange": "samedi 13 juin, 20h30",
                "url": "https://openagenda.com/jazz",
                "score": 0.83,
            }
        ],
        "period": None,
    }


def test_ask_sends_the_question_to_the_llm():
    client, chat_model = create_client([JAZZ], responses=["..."])

    client.post("/ask", json={"question": "Un concert de jazz ?"})

    assert "Un concert de jazz ?" in chat_model.prompts[0]


def test_ask_without_event_found_returns_fixed_answer():
    client, _ = create_client([], responses=["..."])

    response = client.post("/ask", json={"question": "Un concert de jazz ?"})

    assert response.status_code == 200
    assert response.json() == {"answer": NO_EVENT_ANSWER, "sources": [], "period": None}


@pytest.mark.parametrize(
    "body",
    [
        {},  # champ manquant
        {"question": ""},  # chaîne vide
        {"question": 42},  # mauvais type
    ],
)
def test_invalid_body_is_rejected_with_422(body):
    client, chat_model = create_client([JAZZ], responses=["..."])

    response = client.post("/ask", json=body)

    assert response.status_code == 422  # validation Pydantic, avant la route
    assert chat_model.prompts == []  # le LLM n'a pas été appelé


@pytest.mark.parametrize("blank", ["   ", "\t", " \t \n "])
def test_blank_question_is_rejected_with_422(blank):
    client, chat_model = create_client([JAZZ], responses=["..."])

    blank_response = client.post("/ask", json={"question": blank})

    assert blank_response.status_code == 422
    assert chat_model.prompts == []  # le LLM n'a pas été appelé


def test_health_returns_ok():
    client, _ = create_client([], responses=[])

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_documentation_describes_ask():
    # Le schéma OpenAPI (affiché par /docs) est généré à partir du code.
    client, _ = create_client([], responses=[])

    schema = client.get("/openapi.json").json()

    assert "post" in schema["paths"]["/ask"]
    assert "ChatbotAnswer" in schema["components"]["schemas"]


def test_ask_returns_the_understood_period():
    weekend = Period(date(2026, 12, 12), date(2026, 12, 13))
    store = FakeVectorStore(search_results=[])  # aucun événement ce week-end
    chatbot = ChatbotService(
        SearchService(FakeEmbedder(), store),
        FakeRecordingChatModel(responses=[]),
        period_extractor=FakePeriodExtractor(weekend),
        today=lambda: date(2026, 12, 11),
    )
    indexing_service = IndexingService(FakeAgendaEventSource([]), RecursiveTextChunker(), FakeEmbedder(), store)
    client = TestClient(create_app(chatbot, indexing_service, make_metadata_service(store)))

    response = client.post("/ask", json={"question": "Du jazz ce week-end ?"})

    assert response.status_code == 200
    assert response.json()["period"] == {"start": "2026-12-12", "end": "2026-12-13"}
