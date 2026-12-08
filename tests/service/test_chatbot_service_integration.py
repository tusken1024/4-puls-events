"""Tests d'INTÉGRATION de ``ChatbotService`` : vrais LLM (Ollama, Thaura).

Chaque test est ignoré si son LLM n'est pas disponible :
  - Ollama : serveur démarré avec qwen2.5:7b (``ollama pull qwen2.5:7b``) ;
  - Thaura : ``THAURA_API_KEY`` renseignée dans le ``.env`` (réseau requis).

Exclus par défaut ; lancement explicite : ``uv run pytest -m integration -v``.
Les tests unitaires (sans réseau) sont dans ``test_chatbot_service.py``.
"""

import json
import os
import urllib.request

import pytest
from dotenv import load_dotenv

from puls_events import config
from puls_events.config import Settings
from puls_events.service import ChatbotService

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen2.5:7b"

# load_dotenv() copie les valeurs du .env dans les variables d'environnement.
load_dotenv()
THAURA_API_KEY = os.getenv("THAURA_API_KEY", "")

QUESTION = "Quelle est la capitale de la France ? Réponds en un mot."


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
def test_real_ollama_answers_the_question():
    chat_model = config.create_chat_model(Settings(llm="ollama", ollama_chat_model=CHAT_MODEL))
    chatbot = ChatbotService(chat_model)

    answer = chatbot.ask(QUESTION)

    assert "paris" in answer.lower()


@pytest.mark.integration
@pytest.mark.skipif(not THAURA_API_KEY, reason="THAURA_API_KEY absente du .env")
def test_real_thaura_answers_the_question():
    chat_model = config.create_chat_model(Settings(llm="thaura", thaura_api_key=THAURA_API_KEY))
    chatbot = ChatbotService(chat_model)

    answer = chatbot.ask(QUESTION)

    assert "paris" in answer.lower()
