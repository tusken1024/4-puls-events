"""Implémentation PostgreSQL de ``VectorStore`` : une table avec l'extension pgvector.

pgvector ajoute à PostgreSQL :
  - un type de colonne ``vector(1024)`` ;
  - l'opérateur ``<=>`` = distance cosinus (0 = identique, 2 = opposé).
On renvoie ``score = 1 - distance`` = similarité cosinus, comme FAISS.

Driver ``psycopg`` 3 : les valeurs passent par des placeholders ``%s`` ou
``%(nom)s``, jamais concaténées dans le SQL (injection SQL).
"""

from __future__ import annotations

import re
from collections.abc import Callable

import psycopg
from psycopg.types.json import Jsonb

from puls_events.model import Chunk, SearchResult
from puls_events.storage.vector_store import VectorStore, check_add_arguments

DEFAULT_TABLE = "event_chunks"
_TABLE_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")  # nom de table autorisé


class PostgresVectorStore(VectorStore):
    """Base vectorielle PostgreSQL + pgvector."""

    def __init__(
        self,
        # Fonction qui ouvre une nouvelle connexion (fausse dans les tests).
        connect: Callable[[], psycopg.Connection],
        dimension: int,
        table: str = DEFAULT_TABLE,
    ) -> None:
        # Un nom de table ne peut PAS être un paramètre SQL (%s) : il est inséré
        # dans le texte de la requête. On le valide donc strictement pour
        # empêcher toute injection SQL.
        if not _TABLE_NAME.match(table):
            raise ValueError(f"nom de table invalide : {table!r}")
        self._connect = connect
        self._dimension = dimension
        self._table = table

    def create_schema(self) -> None:
        """Crée l'extension et la table si elles n'existent pas encore.

        Pas dans l'interface : FAISS n'a pas de schéma. C'est la configuration
        (``puls_events/config.py``) qui l'appelle au démarrage.
        """
        # ``with`` : COMMIT en sortie normale, ROLLBACK sur exception, puis fermeture.
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            # La dimension (un int) est insérée dans le texte : ce n'est pas
            # une donnée utilisateur, il n'y a pas de risque d'injection.
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    id        TEXT PRIMARY KEY,
                    event_uid TEXT NOT NULL,
                    text      TEXT NOT NULL,
                    metadata  JSONB NOT NULL,
                    embedding vector({int(self._dimension)}) NOT NULL
                )
                """
            )

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        check_add_arguments(chunks, vectors, self._dimension)
        if not chunks:
            return

        rows = []
        for chunk, vector in zip(chunks, vectors):
            rows.append((chunk.id, chunk.event_uid, chunk.text, Jsonb(chunk.metadata), _to_pgvector(vector)))

        sql = (
            f"INSERT INTO {self._table} (id, event_uid, text, metadata, embedding) "
            # ``%s::vector`` : la chaîne '[0.1,0.2,…]' est convertie en type vector.
            "VALUES (%s, %s, %s, %s, %s::vector)"
        )
        try:
            with self._connect() as conn, conn.cursor() as cursor:
                cursor.executemany(sql, rows)  # une seule transaction
        except psycopg.errors.UniqueViolation as error:
            # ROLLBACK déjà fait : rien n'est inséré. Erreur traduite pour le contrat.
            raise ValueError(f"id de chunk déjà présent : {error}") from error

    def search(self, query_vector: list[float], k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []

        # ``ORDER BY embedding <=> q`` : tri par distance cosinus croissante.
        sql = f"""
            SELECT id, event_uid, text, metadata, 1 - (embedding <=> %(q)s::vector) AS score
            FROM {self._table}
            ORDER BY embedding <=> %(q)s::vector
            LIMIT %(k)s
        """
        params = {"q": _to_pgvector(query_vector), "k": k}
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        # psycopg convertit déjà la colonne JSONB en dict.
        results = []
        for row in rows:
            chunk_id, event_uid, text, metadata, score = row
            chunk = Chunk(id=chunk_id, event_uid=event_uid, text=text, metadata=metadata)
            results.append(SearchResult(chunk=chunk, score=float(score)))
        return results

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute(f"SELECT count(*) FROM {self._table}").fetchone()
        return row[0]

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute(f"TRUNCATE {self._table}")


def _to_pgvector(vector: list[float]) -> str:
    """``[0.1, 0.2]`` → ``"[0.1,0.2]"`` : format texte accepté par le type ``vector``."""
    numbers = []
    for x in vector:
        numbers.append(str(float(x)))
    return "[" + ",".join(numbers) + "]"
