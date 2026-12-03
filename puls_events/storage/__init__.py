"""Couche STOCKAGE : la base vectorielle.

  - ``VectorStore``          : l'interface
  - ``FaissVectorStore``     : implémentation FAISS (fichiers locaux)
  - ``PostgresVectorStore``  : implémentation PostgreSQL + pgvector
"""

from puls_events.storage.faiss_vector_store import FaissVectorStore
from puls_events.storage.postgres_vector_store import PostgresVectorStore
from puls_events.storage.vector_store import VectorStore

__all__ = ["FaissVectorStore", "PostgresVectorStore", "VectorStore"]
