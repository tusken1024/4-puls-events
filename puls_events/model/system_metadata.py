"""Modèle : description du système, renvoyée par ``GET /metadata``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class SystemMetadata:
    """Configuration du RAG et contenu actuel de la base vectorielle."""

    department: str
    period_start: date
    period_end: date
    events_source: str  # "api" ou "file"
    vector_store: str  # "faiss" ou "postgres"
    embedder: str  # ex. "ollama/bge-m3"
    llm: str  # ex. "ollama/qwen2.5:7b"
    top_k: int  # nombre de chunks envoyés au LLM pour chaque question
    chunks: int  # nombre de chunks actuellement indexés
