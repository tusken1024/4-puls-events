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
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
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
from puls_events.service import ChatbotService, IndexingService, SearchService
from puls_events.storage import FaissVectorStore, PostgresVectorStore, VectorStore

DEFAULT_POSTGRES_DSN = "postgresql://puls:puls@localhost:5432/puls_events"  # voir docker-compose.yml

# Format des lignes de log (≈ <pattern> d'un appender console Logback) :
#   2026-12-09 10:42:01 INFO  [puls_events.service.chatbot_service] Question reçue : …
LOG_FORMAT = "%(asctime)s %(levelname)-5s [%(name)s] %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Bibliothèques trop bavardes en INFO (une ligne par requête HTTP…) : on ne
# garde que leurs avertissements (≈ <logger name="org.hibernate" level="WARN"/>).
NOISY_LOGGERS = ["httpx", "httpcore", "urllib3", "faiss"]


@dataclass(frozen=True)
class Settings:
    """Tous les paramètres de l'application, avec leur valeur par défaut."""

    events_source: str = "file"  # "api" (appel web) ou "file" (fichier JSON local)
    events_file_path: Path = Path("data/events.json")
    department: str = "Essonne"

    vector_store: str = "faiss"  # "faiss" ou "postgres"
    faiss_directory: Path = Path("data/faiss")
    postgres_dsn: str = DEFAULT_POSTGRES_DSN

    embedder: str = "ollama"  # "mistral" ou "ollama"
    mistral_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "bge-m3"
    ollama_dimension: int = 1024  # doit correspondre au modèle Ollama choisi

    # LLM qui rédige les réponses du chatbot (indépendant de l'embedder).
    llm: str = "ollama"  # "mistral", "ollama" ou "thaura"
    mistral_chat_model: str = "mistral-small-latest"  # modèle de la plateforme Mistral
    ollama_chat_model: str = "qwen2.5:7b"  # modèle installé avec `ollama pull`
    thaura_api_key: str = ""
    thaura_base_url: str = "https://backend.thaura.ai/v1"  # API compatible OpenAI
    thaura_chat_model: str = "thaura"  # seul modèle de chat proposé par Thaura

    log_level: str = "INFO"  # DEBUG, INFO, WARNING ou ERROR (≈ logging.level.root)

    @classmethod
    def from_env(cls) -> Settings:
        """Lit le fichier ``.env`` puis les variables d'environnement.

        ``load_dotenv()`` copie le contenu de ``.env`` dans ``os.environ``
        (sans écraser une variable déjà définie dans le shell).
        ``os.getenv(nom, défaut)`` renvoie la variable, ou ``défaut`` si elle est absente.
        """
        load_dotenv()
        default = cls()  # instance avec toutes les valeurs par défaut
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
            # int(...) : les variables d'environnement sont toujours des chaînes
            ollama_dimension=int(os.getenv("OLLAMA_DIMENSION", str(default.ollama_dimension))),
            llm=os.getenv("LLM", default.llm),
            mistral_chat_model=os.getenv("MISTRAL_CHAT_MODEL", default.mistral_chat_model),
            ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", default.ollama_chat_model),
            thaura_api_key=os.getenv("THAURA_API_KEY", default.thaura_api_key),
            thaura_base_url=os.getenv("THAURA_BASE_URL", default.thaura_base_url),
            thaura_chat_model=os.getenv("THAURA_CHAT_MODEL", default.thaura_chat_model),
            log_level=os.getenv("LOG_LEVEL", default.log_level),
        )


def configure_logging(level: str) -> None:
    """Configure les logs de toute l'application (≈ ``logback.xml``), une fois au démarrage.

    ``logging`` est le module de log de la bibliothèque standard : il joue à la
    fois le rôle de SLF4J (``logging.getLogger(__name__)`` dans chaque module)
    et de Logback (niveau, format et sortie, réglés ici).

    ``basicConfig`` règle le logger RACINE : un affichage dans la console
    (sur la sortie d'erreur, pour ne pas se mélanger aux résultats des
    commandes affichés par ``print``), avec le format ``LOG_FORMAT``. Les
    loggers de chaque module héritent de ce réglage, comme dans Logback.
    """
    logging.basicConfig(level=level.upper(), format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


# =============================================================================
# Fabriques
# =============================================================================


def create_api_agenda_event_source(settings: Settings) -> ApiAgendaEventSource:
    """La source API, typée avec sa classe CONCRÈTE (et non l'interface).

    Utilisée directement par la commande ``export``, qui a besoin de
    ``fetch_records()`` : une méthode propre à cette source, hors interface
    ``AgendaEventSource``.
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
            # ``lambda: ...`` = fonction sans argument qui ouvre une nouvelle
            # connexion à chaque appel (pas de pool de connexions).
            store = PostgresVectorStore(lambda: psycopg.connect(settings.postgres_dsn), dimension)
            store.create_schema()  # crée l'extension et la table au démarrage si besoin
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

    ``BaseChatModel`` est l'interface commune de LangChain : ``ChatMistralAI``,
    ``ChatOllama`` et ``ChatOpenAI`` s'utilisent de la même façon dans le chatbot.
    temperature=0 : réponses les plus stables possible (peu de « créativité »),
    ce qu'on veut pour des réponses factuelles.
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
            # Thaura expose une API compatible OpenAI : on réutilise le client
            # OpenAI de LangChain en changeant seulement l'URL (``base_url``).
            # Pas de temperature : Thaura l'accepte mais ne l'applique pas.
            return ChatOpenAI(
                model=settings.thaura_chat_model,
                base_url=settings.thaura_base_url,
                api_key=settings.thaura_api_key,
            )
        case other:
            raise ValueError(f"LLM inconnu : {other!r} (attendu : mistral, ollama, thaura)")


def create_chatbot_service(settings: Settings) -> ChatbotService:
    # Le chatbot réutilise le service de recherche (partie « Retrieval » du RAG).
    return ChatbotService(
        search_service=create_search_service(settings),
        chat_model=create_chat_model(settings),
    )
