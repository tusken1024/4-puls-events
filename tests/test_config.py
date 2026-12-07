"""Tests de la configuration : le bon paramètre → la bonne implémentation.
"""

from datetime import date
from pathlib import Path

import pytest
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama

from puls_events import config
from puls_events.config import Settings
from puls_events.embedding import MistralEmbedder, OllamaEmbedder, SentenceTransformerEmbedder
from puls_events.extraction import ApiAgendaEventSource, FileAgendaEventSource
from puls_events.service import ChatbotService, EvaluationService, IndexingService, SearchService
from puls_events.storage import FaissVectorStore, PostgresVectorStore


def test_event_source_api():
    source = config.create_event_source(Settings(events_source="api"))
    assert isinstance(source, ApiAgendaEventSource)


def test_api_agenda_event_source_uses_department():
    source = config.create_api_agenda_event_source(Settings(department="Paris"))
    assert isinstance(source, ApiAgendaEventSource)
    assert source._department == "Paris"


def test_event_source_file():
    source = config.create_event_source(Settings(events_source="file", events_file_path=Path("x.json")))
    assert isinstance(source, FileAgendaEventSource)


def test_vector_store_faiss(tmp_path):
    store = config.create_vector_store(Settings(vector_store="faiss", faiss_directory=tmp_path), dimension=8)
    assert isinstance(store, FaissVectorStore)


def test_vector_store_postgres_creates_schema(monkeypatch):
    created = []

    def fake_create_schema(self):
        created.append(self)  # note l'appel au lieu de créer la table

    # On remplace create_schema pour ne pas avoir besoin d'une vraie base.
    monkeypatch.setattr(PostgresVectorStore, "create_schema", fake_create_schema)

    store = config.create_vector_store(Settings(vector_store="postgres"), dimension=8)

    assert isinstance(store, PostgresVectorStore)
    assert created == [store]


def create_vector_store_of_dimension_8(settings):
    """create_vector_store attend aussi une dimension : on la fixe à 8."""
    return config.create_vector_store(settings, 8)


# Chaque tuple donne les 3 paramètres d'une exécution du test : la fabrique
# à appeler, les paramètres invalides et le message d'erreur attendu.
@pytest.mark.parametrize(
    ("factory", "settings", "message"),
    [
        (config.create_event_source, Settings(events_source="ftp"), "EVENTS_SOURCE inconnu"),
        (create_vector_store_of_dimension_8, Settings(vector_store="mongo"), "VECTOR_STORE inconnu"),
        (config.create_embedder, Settings(embedder="mistral", mistral_api_key=""), "MISTRAL_API_KEY manquante"),
        (config.create_embedder, Settings(embedder="openai"), "EMBEDDER inconnu"),
    ],
)
def test_invalid_settings_fail_fast(factory, settings, message):
    with pytest.raises(ValueError, match=message):
        factory(settings)


def test_embedder_mistral():
    embedder = config.create_embedder(Settings(embedder="mistral", mistral_api_key="fausse-cle"))
    assert isinstance(embedder, MistralEmbedder)


def test_embedder_ollama_needs_no_key():
    settings = Settings(embedder="ollama", mistral_api_key="", ollama_model="nomic-embed-text", ollama_dimension=768)

    embedder = config.create_embedder(settings)

    assert isinstance(embedder, OllamaEmbedder)
    assert embedder.dimension() == 768


def test_embedder_sentence_transformers_needs_no_key_and_loads_nothing():
    settings = Settings(
        embedder="sentence-transformers",
        sentence_transformer_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        sentence_transformer_dimension=384,
    )

    embedder = config.create_embedder(settings)

    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert embedder.dimension() == 384
    assert embedder._model is None  # rien n'est téléchargé à la construction


def test_vector_store_gets_dimension_of_chosen_embedder(tmp_path):
    settings = Settings(embedder="ollama", ollama_dimension=768, faiss_directory=tmp_path)
    service = config.create_search_service(settings)
    assert service._store._dimension == 768


def test_services_are_assembled(tmp_path):
    settings = Settings(embedder="mistral", mistral_api_key="fausse-cle", faiss_directory=tmp_path)

    indexing = config.create_indexing_service(settings)
    search = config.create_search_service(settings)

    assert isinstance(indexing, IndexingService)
    assert isinstance(search, SearchService)
    assert isinstance(indexing._embedder, MistralEmbedder)  # aucun appel réseau à la construction


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("EVENTS_SOURCE", "file")
    monkeypatch.setenv("EVENTS_FILE_PATH", "/tmp/events.json")
    monkeypatch.setenv("VECTOR_STORE", "postgres")
    monkeypatch.setenv("POSTGRES_DSN", "postgresql://u:p@db:5432/x")
    monkeypatch.setenv("EMBEDDER", "ollama")
    monkeypatch.setenv("OLLAMA_DIMENSION", "768")
    monkeypatch.setenv("SENTENCE_TRANSFORMER_MODEL", "intfloat/multilingual-e5-small")
    monkeypatch.setenv("SENTENCE_TRANSFORMER_DIMENSION", "384")

    settings = Settings.from_env()

    assert settings.events_source == "file"
    assert settings.events_file_path == Path("/tmp/events.json")
    assert settings.vector_store == "postgres"
    assert settings.postgres_dsn == "postgresql://u:p@db:5432/x"
    assert settings.embedder == "ollama"
    assert settings.ollama_dimension == 768  # chaîne "768" convertie en int
    assert settings.sentence_transformer_model == "intfloat/multilingual-e5-small"
    assert settings.sentence_transformer_dimension == 384


def test_default_settings():
    settings = Settings()

    assert settings.events_source == "file"
    assert settings.embedder == "ollama"
    assert settings.vector_store == "faiss"


def test_chat_model_ollama():
    settings = Settings(llm="ollama", ollama_chat_model="qwen2.5:7b")

    chat_model = config.create_chat_model(settings)

    assert isinstance(chat_model, ChatOllama)
    assert chat_model.model == "qwen2.5:7b"
    assert chat_model.temperature == 0


def test_chat_model_mistral():
    settings = Settings(llm="mistral", mistral_api_key="fausse-cle", mistral_chat_model="mistral-small-latest")

    chat_model = config.create_chat_model(settings)

    assert isinstance(chat_model, ChatMistralAI)
    assert chat_model.model == "mistral-small-latest"


def test_chat_model_mistral_needs_key():
    with pytest.raises(ValueError, match="MISTRAL_API_KEY manquante"):
        config.create_chat_model(Settings(llm="mistral", mistral_api_key=""))


def test_chat_model_unknown():
    with pytest.raises(ValueError, match="LLM inconnu"):
        config.create_chat_model(Settings(llm="gpt"))


def test_chatbot_service_is_assembled(tmp_path):
    settings = Settings(embedder="ollama", llm="ollama", faiss_directory=tmp_path)

    chatbot = config.create_chatbot_service(settings)

    assert isinstance(chatbot, ChatbotService)


def test_llm_settings_from_env(monkeypatch):
    monkeypatch.setenv("LLM", "mistral")
    monkeypatch.setenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "llama3.1")

    settings = Settings.from_env()

    assert settings.llm == "mistral"
    assert settings.mistral_chat_model == "mistral-large-latest"
    assert settings.ollama_chat_model == "llama3.1"


def test_evaluation_service_uses_reference_date(tmp_path):
    settings = Settings(embedder="ollama", llm="ollama", faiss_directory=tmp_path)

    service = config.create_evaluation_service(settings, date(2026, 12, 7))

    assert isinstance(service, EvaluationService)
    assert service._chatbot_service._fixed_today == date(2026, 12, 7)
