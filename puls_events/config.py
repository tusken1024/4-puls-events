"""CONFIGURATION : lit les paramètres et assemble les objets de l'application.

>>> Équivalent Spring : ``application.properties`` + une classe ``@Configuration``
>>> avec des méthodes ``@Bean`` qui choisissent l'implémentation, par exemple :
>>>
>>>     @Bean
>>>     VectorStore vectorStore(Settings s, Embedder e) {
>>>         return switch (s.vectorStore()) {
>>>             case "faiss"    -> new FaissVectorStore(...);
>>>             case "postgres" -> new PostgresVectorStore(...);
>>>             default         -> throw new IllegalArgumentException(...);
>>>         };
>>>     }

Approche Python : il n'y a pas de conteneur IoC standard (pas d'``@Autowired``,
pas de scan de composants). On écrit donc nous-mêmes ces « méthodes @Bean »
sous forme de fonctions ``create_xxx``. C'est le SEUL endroit qui connaît les
classes d'implémentation : partout ailleurs, on ne manipule que des interfaces.

Changer d'implémentation = changer une variable d'environnement (ou le .env),
sans toucher au code :
    EVENTS_SOURCE=api | file
    EMBEDDER=mistral | ollama | sentence-transformers
    VECTOR_STORE=faiss | postgres
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from puls_events.chunking import Chunker, RecursiveTextChunker
from puls_events.embedding import Embedder, MistralEmbedder, OllamaEmbedder, SentenceTransformerEmbedder
from puls_events.extraction import AgendaEventSource, ApiAgendaEventSource, FileAgendaEventSource
from puls_events.service import IndexingService, SearchService
from puls_events.storage import FaissVectorStore, PostgresVectorStore, VectorStore

DEFAULT_POSTGRES_DSN = "postgresql://puls:puls@localhost:5432/puls_events"  # voir docker-compose.yml


# =============================================================================
# Paramètres (≈ une classe @ConfigurationProperties)
# =============================================================================


@dataclass(frozen=True)
class Settings:
    """Tous les paramètres de l'application, avec leur valeur par défaut."""

    events_source: str = "file"  # "api" (appel web) ou "file" (fichier JSON local)
    events_file_path: Path = Path("data/events.json")
    department: str = "Essonne"
    vector_store: str = "faiss"  # "faiss" ou "postgres"
    faiss_directory: Path = Path("data/faiss")
    postgres_dsn: str = DEFAULT_POSTGRES_DSN
    # "mistral" (API, clé payante), "ollama" (serveur local)
    # ou "sentence-transformers" (modèle chargé dans le process Python)
    embedder: str = "sentence-transformers"
    mistral_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "bge-m3"
    ollama_dimension: int = 1024  # doit correspondre au modèle Ollama choisi
    sentence_transformer_model: str = "BAAI/bge-m3"  # nom du modèle sur Hugging Face
    sentence_transformer_dimension: int = 1024  # doit correspondre au modèle choisi

    @classmethod
    def from_env(cls) -> Settings:
        """Lit le fichier ``.env`` puis les variables d'environnement.

        ``load_dotenv()`` copie le contenu de ``.env`` dans ``os.environ``
        (sans écraser une variable déjà définie dans le shell).
        ``os.getenv(nom, défaut)`` ≈ ``System.getenv`` avec une valeur par défaut.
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
            # (≈ Integer.parseInt ; Spring fait cette conversion tout seul).
            ollama_dimension=int(os.getenv("OLLAMA_DIMENSION", str(default.ollama_dimension))),
            sentence_transformer_model=os.getenv("SENTENCE_TRANSFORMER_MODEL", default.sentence_transformer_model),
            sentence_transformer_dimension=int(
                os.getenv("SENTENCE_TRANSFORMER_DIMENSION", str(default.sentence_transformer_dimension))
            ),
        )


# =============================================================================
# Fabriques (≈ méthodes @Bean)
# =============================================================================
# ``match`` (Python 3.10+) ≈ le ``switch`` moderne de Java ; ``case _`` ≈ ``default``.


def create_api_agenda_event_source(settings: Settings) -> ApiAgendaEventSource:
    """La source API, typée avec sa classe CONCRÈTE (et non l'interface).

    Utilisée directement par la commande ``export``, qui a besoin de
    ``fetch_records()`` : une méthode propre à cette source, hors interface
    ``AgendaEventSource`` (≈ ``@Bean ApiAgendaEventSource`` injecté par sa classe).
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
        case "sentence-transformers":
            # Construction instantanée : le modèle n'est chargé qu'au premier embed.
            return SentenceTransformerEmbedder(
                model_name=settings.sentence_transformer_model,
                dimension=settings.sentence_transformer_dimension,
            )
        case other:
            raise ValueError(
                f"EMBEDDER inconnu : {other!r} (attendu : mistral, ollama, sentence-transformers)"
            )


def create_vector_store(settings: Settings, dimension: int) -> VectorStore:
    match settings.vector_store:
        case "faiss":
            return FaissVectorStore(dimension, settings.faiss_directory)
        case "postgres":
            # ``lambda: ...`` = fonction sans argument qui ouvre une nouvelle
            # connexion à chaque appel (≈ un DataSource simple, sans pool).
            store = PostgresVectorStore(lambda: psycopg.connect(settings.postgres_dsn), dimension)
            store.create_schema()  # ≈ initialisation du schéma au démarrage
            return store
        case other:
            raise ValueError(f"VECTOR_STORE inconnu : {other!r} (attendu : faiss, postgres)")


def create_indexing_service(settings: Settings) -> IndexingService:
    embedder = create_embedder(settings)
    return IndexingService(
        source=create_event_source(settings),
        chunker=create_chunker(settings),
        embedder=embedder,
        store=create_vector_store(settings, embedder.dimension()),
    )


def create_search_service(settings: Settings) -> SearchService:
    embedder = create_embedder(settings)
    return SearchService(embedder=embedder, store=create_vector_store(settings, embedder.dimension()))
