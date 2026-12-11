"""Tests de la configuration : le bon paramètre → la bonne implémentation."""

from datetime import date
from pathlib import Path

import pytest
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from puls_events import config
from puls_events.config import Settings
from puls_events.embedding import MistralEmbedder, OllamaEmbedder
from puls_events.extraction.api_agenda_event_source import PERIOD_END, PERIOD_START
from puls_events.extraction import ApiAgendaEventSource, FileAgendaEventSource
from puls_events.period import LlmPeriodExtractor, RuleBasedPeriodExtractor
from puls_events.service import ChatbotService, IndexingService, SearchService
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


# Chaque tuple : fabrique à appeler, paramètres invalides, message attendu.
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

    settings = Settings.from_env()

    assert settings.events_source == "file"
    assert settings.events_file_path == Path("/tmp/events.json")
    assert settings.vector_store == "postgres"
    assert settings.postgres_dsn == "postgresql://u:p@db:5432/x"
    assert settings.embedder == "ollama"
    assert settings.ollama_dimension == 768  # chaîne "768" convertie en int


def test_default_settings():
    settings = Settings()

    assert settings.events_source == "file"
    assert settings.embedder == "ollama"
    assert settings.vector_store == "faiss"
    assert settings.period_extractor == "rules"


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


def test_chat_model_thaura_uses_openai_client_with_thaura_url():
    settings = Settings(llm="thaura", thaura_api_key="fausse-cle")

    chat_model = config.create_chat_model(settings)

    assert isinstance(chat_model, ChatOpenAI)
    assert chat_model.model_name == "thaura"
    assert chat_model.openai_api_base == "https://backend.thaura.ai/v1"
    # SecretStr : la clé est masquée à l'affichage, get_secret_value() la révèle
    assert chat_model.openai_api_key.get_secret_value() == "fausse-cle"


def test_chat_model_thaura_needs_key():
    with pytest.raises(ValueError, match="THAURA_API_KEY manquante"):
        config.create_chat_model(Settings(llm="thaura", thaura_api_key=""))


def test_chat_model_unknown():
    with pytest.raises(ValueError, match="LLM inconnu"):
        config.create_chat_model(Settings(llm="gpt"))


def test_chatbot_service_is_assembled(tmp_path):
    # tmp_path : dossier FAISS vide, pour ne pas lire une vraie base sur le disque.
    settings = Settings(llm="ollama", faiss_directory=tmp_path)

    chatbot = config.create_chatbot_service(settings)

    assert isinstance(chatbot, ChatbotService)
    assert isinstance(chatbot._search_service, SearchService)  # le RAG utilise la recherche
    assert isinstance(chatbot._chat_model, ChatOllama)
    assert isinstance(chatbot._period_extractor, RuleBasedPeriodExtractor)  # par défaut


def test_period_extractor_llm_shares_the_chat_model(tmp_path):
    settings = Settings(llm="ollama", faiss_directory=tmp_path, period_extractor="llm")

    chatbot = config.create_chatbot_service(settings)

    assert isinstance(chatbot._period_extractor, LlmPeriodExtractor)
    assert chatbot._period_extractor._chat_model is chatbot._chat_model


def test_period_extractor_unknown():
    with pytest.raises(ValueError, match="PERIOD_EXTRACTOR inconnu"):
        config.create_period_extractor(Settings(period_extractor="regex"), chat_model=None)


def test_period_extractor_from_env(monkeypatch):
    monkeypatch.setenv("PERIOD_EXTRACTOR", "llm")

    assert Settings.from_env().period_extractor == "llm"


def test_chatbot_service_receives_today(tmp_path):
    def fixed_today():
        return date(2026, 12, 10)

    chatbot = config.create_chatbot_service(Settings(llm="ollama", faiss_directory=tmp_path), today=fixed_today)

    assert chatbot._today is fixed_today


def test_llm_settings_from_env(monkeypatch):
    monkeypatch.setenv("LLM", "mistral")
    monkeypatch.setenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "llama3.1")
    monkeypatch.setenv("THAURA_API_KEY", "cle-thaura")
    monkeypatch.setenv("THAURA_BASE_URL", "https://exemple.test/v1")
    monkeypatch.setenv("THAURA_CHAT_MODEL", "thaura-2")

    settings = Settings.from_env()

    assert settings.llm == "mistral"
    assert settings.mistral_chat_model == "mistral-large-latest"
    assert settings.ollama_chat_model == "llama3.1"
    assert settings.thaura_api_key == "cle-thaura"
    assert settings.thaura_base_url == "https://exemple.test/v1"
    assert settings.thaura_chat_model == "thaura-2"


def test_api_services_share_the_same_embedder_and_store(tmp_path):
    # Sinon, avec FAISS en mémoire, /ask ne verrait pas les chunks d'un /rebuild.
    services = config.create_api_services(Settings(llm="ollama", faiss_directory=tmp_path))

    search_service = services.chatbot._search_service
    assert services.indexing._store is search_service._store
    assert services.indexing._embedder is search_service._embedder
    assert services.metadata._store is search_service._store


def test_metadata_service_describes_the_settings(tmp_path):
    settings = Settings(
        llm="ollama",
        ollama_chat_model="qwen2.5:7b",
        embedder="ollama",
        ollama_model="bge-m3",
        vector_store="faiss",
        faiss_directory=tmp_path,
    )

    metadata = config.create_api_services(settings).metadata.get_metadata()

    assert metadata.department == "Essonne"
    assert metadata.period_start == PERIOD_START
    assert metadata.period_end == PERIOD_END
    assert metadata.vector_store == "faiss"
    assert metadata.embedder == "ollama/bge-m3"
    assert metadata.llm == "ollama/qwen2.5:7b"
    assert metadata.chunks == 0


def test_model_names():
    assert config.chat_model_name(Settings(), "thaura") == "thaura/thaura"
    assert config.chat_model_name(Settings(), "gpt") == "gpt/?"
    assert config.embedder_name(Settings(embedder="mistral")) == "mistral/mistral-embed"
