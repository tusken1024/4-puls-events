"""Faux objets réutilisés par plusieurs fichiers de test.

Écrits à la main, sans librairie de mock : chaque faux implémente la même
interface que la vraie classe.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Iterator
from datetime import date

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import Field

from puls_events.embedding import Embedder
from puls_events.extraction import AgendaEventSource
from puls_events.model import AgendaEvent, Chunk, Period, SearchResult
from puls_events.period import PeriodExtractor
from puls_events.service import MetadataService
from puls_events.storage import VectorStore


class FakeAgendaEventSource(AgendaEventSource):
    """Source qui renvoie une liste d'événements fixée à l'avance."""

    def __init__(self, events: list[AgendaEvent]) -> None:
        self.events = events

    def fetch_events(self) -> Iterator[AgendaEvent]:
        return iter(self.events)


class FakeEmbedder(Embedder):
    """Embedder déterministe, sans réseau : « sac de mots » haché.

    Chaque mot du texte incrémente une case du vecteur (choisie par un hash
    stable du mot). Deux textes qui partagent des mots ont donc des vecteurs
    proches : la recherche par similarité donne des résultats prévisibles.
    """

    def __init__(self, dimension: int = 16) -> None:
        self._dimension = dimension
        self.document_calls: list[list[str]] = []  # trace de chaque appel, vérifiée par les tests
        self.query_calls: list[str] = []

    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))  # copie de la liste reçue
        vectors = []
        for text in texts:
            vectors.append(self._vector(text))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        vector[-1] = 0.1  # petite composante constante : jamais de vecteur nul
        for word in re.findall(r"\w+", text.lower()):
            # crc32 : hash stable d'une exécution à l'autre (le hash() Python ne l'est pas)
            vector[zlib.crc32(word.encode()) % (self._dimension - 1)] += 1.0
        return vector


class FakeVectorStore(VectorStore):
    """Base vectorielle en mémoire qui enregistre les appels reçus."""

    def __init__(self, search_results: list[SearchResult] | None = None) -> None:
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []
        self.add_calls = 0
        self.clear_calls = 0
        self.search_calls: list[tuple[list[float], int]] = []
        if search_results is None:
            search_results = []
        self._search_results = search_results

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self.add_calls += 1
        self.chunks.extend(chunks)
        self.vectors.extend(vectors)

    def search(self, query_vector: list[float], k: int = 5) -> list[SearchResult]:
        self.search_calls.append((query_vector, k))
        return self._search_results[:k]

    def count(self) -> int:
        return len(self.chunks)

    def clear(self) -> None:
        self.clear_calls += 1
        self.chunks.clear()
        self.vectors.clear()


class FakeRecordingEmbeddings(Embeddings):
    """Faux modèle LANGCHAIN (pas notre interface Embedder) : remplace
    MistralAIEmbeddings ou OllamaEmbeddings dans les tests de nos embedders.

    Il renvoie des vecteurs prévisibles et garde la trace de chaque appel
    dans ``self.calls`` pour que les tests puissent la vérifier.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(("documents", texts))
        # Un vecteur [longueur du texte, 1.0] par texte : facile à vérifier
        vectors = []
        for text in texts:
            vectors.append([float(len(text)), 1.0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(("query", text))
        return [float(len(text)), 0.0]


class FakeRecordingChatModel(FakeListChatModel):
    """Faux modèle de chat LANGCHAIN : remplace ChatMistralAI, ChatOllama ou ChatOpenAI.

    ``FakeListChatModel`` (fourni par LangChain) renvoie, dans l'ordre, les
    réponses de la liste ``responses``. On ajoute la trace des prompts reçus,
    pour vérifier ce que le chatbot envoie au LLM.

    Usage : ``FakeRecordingChatModel(responses=["réponse 1", "réponse 2"])``.
    """

    # Modèle pydantic : ``Field(default_factory=list)`` donne une nouvelle liste par objet.
    prompts: list[str] = Field(default_factory=list)

    def _call(self, messages, *args, **kwargs):
        # On garde le texte des messages reçus, mis bout à bout.
        texts = []
        for message in messages:
            texts.append(message.content)
        self.prompts.append("\n".join(texts))
        return super()._call(messages, *args, **kwargs)


def make_metadata_service(store: VectorStore) -> MetadataService:
    """Service de métadonnées avec une configuration de test fixe."""
    return MetadataService(
        store,
        department="Essonne",
        period_start=date(2026, 6, 1),
        period_end=date(2027, 6, 30),
        events_source="file",
        vector_store="faiss",
        embedder="ollama/bge-m3",
        llm="ollama/qwen2.5:7b",
    )


class FakePeriodExtractor(PeriodExtractor):
    """Faux extracteur : renvoie toujours ``period`` et note les appels (question, date du jour)."""

    def __init__(self, period: Period | None) -> None:
        self.period = period
        self.calls: list[tuple[str, date]] = []

    def extract(self, question: str, today: date) -> Period | None:
        self.calls.append((question, today))
        return self.period
