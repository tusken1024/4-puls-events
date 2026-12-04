"""Tests de la configuration : le bon paramètre → la bonne implémentation.

>>> Équivalent Spring : un test qui vérifie qu'avec ``vector-store=postgres``
>>> le contexte contient bien un ``PostgresVectorStore`` (``@SpringBootTest``
>>> avec ``@TestPropertySource``), mais ici sans démarrer quoi que ce soit.
"""

from pathlib import Path

import pytest

from puls_events import config
from puls_events.config import Settings
from puls_events.embedding import MistralEmbedder, OllamaEmbedder, SentenceTransformerEmbedder
from puls_events.extraction import ApiAgendaEventSource, FileAgendaEventSource
from puls_events.service import IndexingService, SearchService
from puls_events.storage import FaissVectorStore, PostgresVectorStore


def test_event_source_api():
    assert isinstance(config.create_event_source(Settings(events_source="api")), ApiAgendaEventSource)


def test_api_agenda_event_source_uses_department():
    client = config.create_api_agenda_event_source(Settings(department="Paris"))
    assert isinstance(client, ApiAgendaEventSource)
    assert client._department == "Paris"


def test_event_source_file():
    source = config.create_event_source(Settings(events_source="file", events_file_path=Path("x.json")))
    assert isinstance(source, FileAgendaEventSource)


def test_vector_store_faiss(tmp_path):
    store = config.create_vector_store(Settings(vector_store="faiss", faiss_directory=tmp_path), dimension=8)
    assert isinstance(store, FaissVectorStore)


# ``monkeypatch`` : fixture pytest qui remplace temporairement un attribut et
# le restaure après le test (≈ Mockito.mockStatic sur une méthode statique).
def test_vector_store_postgres_creates_schema(monkeypatch):
    created = []
    # On remplace create_schema pour ne pas avoir besoin d'une vraie base.
    monkeypatch.setattr(PostgresVectorStore, "create_schema", lambda self: created.append(self))

    store = config.create_vector_store(Settings(vector_store="postgres"), dimension=8)

    assert isinstance(store, PostgresVectorStore)
    assert created == [store]


@pytest.mark.parametrize(
    ("factory", "settings", "message"),
    [
        (config.create_event_source, Settings(events_source="ftp"), "EVENTS_SOURCE inconnu"),
        (lambda s: config.create_vector_store(s, 8), Settings(vector_store="mongo"), "VECTOR_STORE inconnu"),
        (config.create_embedder, Settings(embedder="mistral", mistral_api_key=""), "MISTRAL_API_KEY manquante"),
        (config.create_embedder, Settings(embedder="openai"), "EMBEDDER inconnu"),
    ],
)
def test_invalid_settings_fail_fast(factory, settings, message):
    # ≈ une application Spring qui refuse de démarrer avec une mauvaise config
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
    # La dimension de la base vient de l'embedder choisi : 768 pour ce modèle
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
    # setenv : variable d'environnement le temps du test (load_dotenv ne
    # l'écrase pas, car elle est déjà définie).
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
    assert (settings.events_source, settings.embedder, settings.vector_store) == ("file", "sentence-transformers", "faiss")
