"""Tests de ``MetadataService``."""

from datetime import date

from puls_events.model import Chunk, SystemMetadata
from puls_events.service.search_service import DEFAULT_TOP_K
from tests.fakes import FakeVectorStore, make_metadata_service


def test_metadata_describes_configuration_and_counts_chunks():
    store = FakeVectorStore()
    store.add([Chunk("a-0", "a", "texte"), Chunk("b-0", "b", "texte")], [[1.0], [1.0]])

    metadata = make_metadata_service(store).get_metadata()

    assert metadata == SystemMetadata(
        department="Essonne",
        period_start=date(2026, 6, 1),
        period_end=date(2027, 6, 30),
        events_source="file",
        vector_store="faiss",
        embedder="ollama/bge-m3",
        llm="ollama/qwen2.5:7b",
        top_k=DEFAULT_TOP_K,
        chunks=2,
    )


def test_chunk_count_is_read_at_each_call():
    store = FakeVectorStore()
    service = make_metadata_service(store)
    assert service.get_metadata().chunks == 0

    store.add([Chunk("a-0", "a", "texte")], [[1.0]])

    assert service.get_metadata().chunks == 1
