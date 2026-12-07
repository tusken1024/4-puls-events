"""Test d'INTÉGRATION de ``ChatbotService`` : vrais modèles Ollama (embedding + chat).

Requiert Ollama démarré avec bge-m3 et qwen2.5:7b (``ollama pull bge-m3``,
``ollama pull qwen2.5:7b``) : sinon le test est ignoré. Exclu par défaut ;
lancement explicite : ``uv run pytest -m integration -v``.

La base est une petite base FAISS en mémoire, avec 3 événements à venir.
Les tests unitaires (sans réseau) sont dans ``test_chatbot_service.py``.
"""

import json
import urllib.request
from datetime import date

import pytest
from langchain_ollama import ChatOllama

from puls_events.chunking import RecursiveTextChunker
from puls_events.embedding import OllamaEmbedder
from puls_events.model import AgendaEvent
from puls_events.service import ChatbotService, IndexingService, SearchService
from puls_events.storage import FaissVectorStore
from tests.fakes import FakeAgendaEventSource

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen2.5:7b"


def ollama_models_available() -> bool:
    """Vrai si le serveur Ollama répond ET que bge-m3 et le modèle de chat sont installés."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as response:
            models = json.load(response)["models"]
    except OSError:  # serveur arrêté, connexion refusée…
        return False

    names = []
    for model in models:
        names.append(model["name"])
    return "bge-m3:latest" in names and CHAT_MODEL in names


def event(uid: str, title: str, city: str, description: str) -> AgendaEvent:
    return AgendaEvent.from_record(
        {
            "uid": uid,
            "title_fr": title,
            "description_fr": description,
            "location_city": city,
            "canonicalurl": f"https://openagenda.com/events/{uid}",
            "daterange_fr": "Samedi 12 décembre 2026, 20h30",
            "firstdate_begin": "2026-12-12T19:30:00+00:00",
            "lastdate_end": "2026-12-12T21:30:00+00:00",
        }
    )


@pytest.mark.integration
@pytest.mark.skipif(not ollama_models_available(), reason=f"Ollama arrêté ou bge-m3 / {CHAT_MODEL} non installés")
def test_real_chatbot_recommends_the_matching_event():
    events = [
        event("1", "Soirée jazz manouche", "Évry", "Un quartet de jazz manouche reprend Django Reinhardt."),
        event("2", "Exposition de peinture", "Brunoy", "Aquarelles et huiles de peintres locaux."),
        event("3", "Atelier de poterie", "Massy", "Initiation au tour de potier pour les enfants."),
    ]
    embedder = OllamaEmbedder()
    store = FaissVectorStore(embedder.dimension())  # en mémoire
    IndexingService(FakeAgendaEventSource(events), RecursiveTextChunker(), embedder, store).index_all()

    chat_model = ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, temperature=0)
    search_service = SearchService(embedder, store)
    chatbot = ChatbotService(search_service, chat_model, today=date(2026, 12, 7))

    answer = chatbot.ask("Où écouter du jazz ?", k=2)

    # La recherche place le concert de jazz en premier…
    assert answer.sources[0].chunk.event_uid == "1"
    # … et le LLM le recommande, avec son lien.
    assert "jazz" in answer.answer.lower()
    assert "https://openagenda.com/events/1" in answer.answer
