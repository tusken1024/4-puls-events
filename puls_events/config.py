"""CONFIGURATION : lit les paramètres et assemble les objets de l'application.

Les objets sont créés et reliés entre eux par les fonctions ``create_xxx``
(injection des dépendances par le constructeur). C'est le SEUL endroit qui
connaît les classes d'implémentation : partout ailleurs, on ne manipule que
des interfaces.

Changer d'implémentation = changer une variable d'environnement (ou le .env),
sans toucher au code :
    EVENTS_SOURCE=api | file
    EMBEDDER=mistral | ollama
    VECTOR_STORE=faiss | postgres
    LLM=mistral | ollama | thaura
    PERIOD_EXTRACTOR=rules | llm
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from puls_events.chunking import Chunker, RecursiveTextChunker
from puls_events.embedding import Embedder, MistralEmbedder, OllamaEmbedder
from puls_events.extraction import AgendaEventSource, ApiAgendaEventSource, FileAgendaEventSource
from puls_events.extraction.api_agenda_event_source import PERIOD_END, PERIOD_START
from puls_events.period import LlmPeriodExtractor, PeriodExtractor, RuleBasedPeriodExtractor
from puls_events.service import ChatbotService, IndexingService, MetadataService, SearchService
from puls_events.storage import FaissVectorStore, PostgresVectorStore, VectorStore

DEFAULT_POSTGRES_DSN = "postgresql://puls:puls@localhost:5432/puls_events"  # voir docker-compose.yml

# Format des lignes de log :
#   2026-12-09 10:42:01 INFO  [puls_events.service.chatbot_service] Question reçue : …
LOG_FORMAT = "%(asctime)s %(levelname)-5s [%(name)s] %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


@dataclass(frozen=True)
class Settings:
    """Tous les paramètres de l'application, avec leur valeur par défaut."""

    # source
    events_source: str = "file"  # "api" (appel web) ou "file" (fichier JSON local)
    events_file_path: Path = Path("data/events.json")
    department: str = "Essonne"

    # store
    vector_store: str = "faiss"  # "faiss" ou "postgres"
    faiss_directory: Path = Path("data/faiss")
    postgres_dsn: str = DEFAULT_POSTGRES_DSN

    # embedder
    embedder: str = "ollama"  # "mistral" ou "ollama"
    mistral_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "bge-m3"
    ollama_dimension: int = 1024

    # llm
    llm: str = "ollama"  # "mistral", "ollama" ou "thaura"
    mistral_chat_model: str = "mistral-small-latest"
    ollama_chat_model: str = "qwen2.5:7b"
    thaura_api_key: str = ""
    thaura_base_url: str = "https://backend.thaura.ai/v1"  # API compatible OpenAI
    thaura_chat_model: str = "thaura"

    # période des questions datées
    period_extractor: str = "rules"  # "rules" (code seul) ou "llm"

    # log
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        """Lit les paramètres, par ordre de priorité :

          1. variable d'environnement du shell ;
          2. fichier ``.env`` (copié dans l'environnement par ``load_dotenv``) ;
          3. valeur par défaut, si la variable est absente (une valeur vide n'est pas absente).
        """
        load_dotenv()
        default = cls()
        return cls(
            events_source=os.getenv("EVENTS_SOURCE", default.events_source),
            events_file_path=Path(os.getenv("EVENTS_FILE_PATH", str(default.events_file_path))),
            department=os.getenv("DEPARTMENT", default.department),

            vector_store=os.getenv("VECTOR_STORE", default.vector_store),
            faiss_directory=Path(os.getenv("FAISS_DIRECTORY", str(default.faiss_directory))),
            postgres_dsn=os.getenv("POSTGRES_DSN", default.postgres_dsn),

            embedder=os.getenv("EMBEDDER", default.embedder),
            mistral_api_key=os.getenv("MISTRAL_API_KEY", default.mistral_api_key),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", default.ollama_base_url),
            ollama_model=os.getenv("OLLAMA_MODEL", default.ollama_model),
            ollama_dimension=int(os.getenv("OLLAMA_DIMENSION", str(default.ollama_dimension))),

            llm=os.getenv("LLM", default.llm),
            mistral_chat_model=os.getenv("MISTRAL_CHAT_MODEL", default.mistral_chat_model),
            ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", default.ollama_chat_model),
            thaura_api_key=os.getenv("THAURA_API_KEY", default.thaura_api_key),
            thaura_base_url=os.getenv("THAURA_BASE_URL", default.thaura_base_url),
            thaura_chat_model=os.getenv("THAURA_CHAT_MODEL", default.thaura_chat_model),

            period_extractor=os.getenv("PERIOD_EXTRACTOR", default.period_extractor),

            log_level=os.getenv("LOG_LEVEL", default.log_level),
        )


def configure_logging(level: str) -> None:
    """Configure les logs de toute l'application, une fois au démarrage."""
    logging.basicConfig(level=level.upper(), format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # Bibliothèques trop bavardes en INFO (une ligne par requête HTTP…) : on ne
    # garde que leurs avertissements.
    noisy_loggers = ["httpx", "httpcore", "urllib3", "faiss"]
    for name in noisy_loggers:
        logging.getLogger(name).setLevel(logging.WARNING)


def create_api_agenda_event_source(settings: Settings) -> ApiAgendaEventSource:
    """La source API, typée avec sa classe CONCRÈTE (et non l'interface).

    Utilisée directement par la commande ``export``
    """
    return ApiAgendaEventSource(settings.department)


def create_event_source(settings: Settings) -> AgendaEventSource:
    match settings.events_source:
        case "api":
            return create_api_agenda_event_source(settings)
        case "file":
            return FileAgendaEventSource(settings.events_file_path)
        case other:
            raise ValueError(f"EVENTS_SOURCE inconnu : {other!r} (attendu : api, file)")


def create_chunker(settings: Settings) -> Chunker:
    return RecursiveTextChunker()


def create_embedder(settings: Settings) -> Embedder:
    match settings.embedder:
        case "mistral":
            if not settings.mistral_api_key:
                raise ValueError("MISTRAL_API_KEY manquante (fichier .env)")
            return MistralEmbedder(api_key=settings.mistral_api_key)
        case "ollama":
            return OllamaEmbedder(
                model=settings.ollama_model,
                base_url=settings.ollama_base_url,
                dimension=settings.ollama_dimension,
            )
        case other:
            raise ValueError(f"EMBEDDER inconnu : {other!r} (attendu : mistral, ollama)")


def create_vector_store(settings: Settings, dimension: int) -> VectorStore:
    match settings.vector_store:
        case "faiss":
            return FaissVectorStore(dimension, settings.faiss_directory)
        case "postgres":
            store = PostgresVectorStore(lambda: psycopg.connect(settings.postgres_dsn), dimension)
            store.create_schema()
            return store
        case other:
            raise ValueError(f"VECTOR_STORE inconnu : {other!r} (attendu : faiss, postgres)")


def create_indexing_service(settings: Settings) -> IndexingService:
    embedder = create_embedder(settings)
    event_source = create_event_source(settings)
    chunker = create_chunker(settings)
    vector_store = create_vector_store(settings, embedder.dimension())
    return IndexingService(
        source=event_source,
        chunker=chunker,
        embedder=embedder,
        store=vector_store,
    )


def create_search_service(settings: Settings) -> SearchService:
    embedder = create_embedder(settings)
    vector_store = create_vector_store(settings, embedder.dimension())
    return SearchService(embedder=embedder, store=vector_store)


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Le modèle de chat LangChain qui rédige les réponses.
    Aucune de ces constructions ne fait d'appel réseau.
    """
    match settings.llm:
        case "mistral":
            if not settings.mistral_api_key:
                raise ValueError("MISTRAL_API_KEY manquante (fichier .env)")
            return ChatMistralAI(model=settings.mistral_chat_model, api_key=settings.mistral_api_key, temperature=0)
        case "ollama":
            return ChatOllama(model=settings.ollama_chat_model, base_url=settings.ollama_base_url, temperature=0)
        case "thaura":
            if not settings.thaura_api_key:
                raise ValueError("THAURA_API_KEY manquante (fichier .env)")
            # Thaura expose une API compatible OpenAI
            return ChatOpenAI(
                model=settings.thaura_chat_model,
                base_url=settings.thaura_base_url,
                api_key=settings.thaura_api_key,
            )
        case other:
            raise ValueError(f"LLM inconnu : {other!r} (attendu : mistral, ollama, thaura)")


def create_period_extractor(settings: Settings, chat_model: BaseChatModel) -> PeriodExtractor:
    """``chat_model`` : le LLM du chatbot, réutilisé par l'implémentation ``llm``."""
    match settings.period_extractor:
        case "rules":
            return RuleBasedPeriodExtractor()
        case "llm":
            return LlmPeriodExtractor(chat_model)
        case other:
            raise ValueError(f"PERIOD_EXTRACTOR inconnu : {other!r} (attendu : rules, llm)")


def create_chatbot_service(settings: Settings, today: Callable[[], date] = date.today) -> ChatbotService:
    """``today`` : date du jour (fixée par l'évaluation sur la date de son jeu de test)."""
    search_service = create_search_service(settings)
    chat_model = create_chat_model(settings)
    period_extractor = create_period_extractor(settings, chat_model)
    return ChatbotService(
        search_service=search_service,
        chat_model=chat_model,
        period_extractor=period_extractor,
        today=today,
    )


def chat_model_name(settings: Settings, llm: str) -> str:
    """Nom du modèle de chat utilisé pour ``llm`` (ex. ``ollama/qwen2.5:7b``)."""
    models = {
        "ollama": settings.ollama_chat_model,
        "mistral": settings.mistral_chat_model,
        "thaura": settings.thaura_chat_model,
    }
    return f"{llm}/{models.get(llm, '?')}"


def embedder_name(settings: Settings) -> str:
    """Nom du modèle d'embedding (ex. ``ollama/bge-m3``)."""
    if settings.embedder == "ollama":
        return f"ollama/{settings.ollama_model}"
    return f"{settings.embedder}/mistral-embed"


def create_metadata_service(settings: Settings, store: VectorStore) -> MetadataService:
    return MetadataService(
        store,
        department=settings.department,
        period_start=PERIOD_START,
        period_end=PERIOD_END,
        events_source=settings.events_source,
        vector_store=settings.vector_store,
        embedder=embedder_name(settings),
        llm=chat_model_name(settings, settings.llm),
    )


@dataclass(frozen=True)
class ApiServices:
    """Les services exposés par l'API REST."""

    chatbot: ChatbotService
    indexing: IndexingService
    metadata: MetadataService


def create_api_services(settings: Settings) -> ApiServices:
    """Services de l'API, qui partagent le MÊME embedder et la MÊME base.

    Avec FAISS, la base vit en mémoire : si ``/rebuild`` remplissait une autre
    instance que celle interrogée par ``/ask``, le chatbot ne verrait pas les
    nouveaux chunks avant un redémarrage.
    """
    event_source = create_event_source(settings)
    chunker = create_chunker(settings)
    embedder = create_embedder(settings)
    store = create_vector_store(settings, embedder.dimension())
    chat_model = create_chat_model(settings)
    search_service = SearchService(embedder=embedder, store=store)
    period_extractor = create_period_extractor(settings, chat_model)

    metadata_service = create_metadata_service(settings, store)
    chatbot_service = ChatbotService(search_service=search_service, chat_model=chat_model, period_extractor=period_extractor, )
    indexing_service = IndexingService(source=event_source, chunker=chunker, embedder=embedder, store=store, )
    return ApiServices(
        chatbot=chatbot_service,
        indexing=indexing_service,
        metadata=metadata_service,
    )
