"""Test d'INTÉGRATION de ``ChatbotService`` : vrai modèle de chat Ollama.

Requiert Ollama démarré avec qwen2.5:7b (``ollama pull qwen2.5:7b``) : sinon
le test est ignoré. Exclu par défaut ; lancement explicite :
``uv run pytest -m integration -v``.

Les tests unitaires (sans réseau) sont dans ``test_chatbot_service.py``.
"""

import json
import urllib.request

import pytest
from langchain_ollama import ChatOllama

from puls_events.service import ChatbotService

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen2.5:7b"


def chat_model_available() -> bool:
    """Vrai si le serveur Ollama répond ET que le modèle de chat est installé."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as response:
            models = json.load(response)["models"]
    except OSError:  # serveur arrêté, connexion refusée…
        return False

    names = []
    for model in models:
        names.append(model["name"])
    return CHAT_MODEL in names


@pytest.mark.integration
@pytest.mark.skipif(not chat_model_available(), reason=f"Ollama arrêté ou {CHAT_MODEL} non installé")
def test_real_llm_answers_the_question():
    chat_model = ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, temperature=0)
    chatbot = ChatbotService(chat_model)

    answer = chatbot.ask("Quelle est la capitale de la France ? Réponds en un mot.")

    assert "paris" in answer.lower()
