"""Implémentation PostgreSQL de ``VectorStore`` : une table avec l'extension pgvector.

>>> Équivalent Spring :
>>>
>>>     @Repository
>>>     public class PostgresVectorStore implements VectorStore {
>>>         private final JdbcTemplate jdbc;   // ici : psycopg + du SQL écrit à la main
>>>     }

pgvector ajoute à PostgreSQL :
  - un type de colonne ``vector(1024)`` ;
  - l'opérateur ``<=>`` = distance cosinus (0 = identique, 2 = opposé).
On renvoie ``score = 1 - distance`` = similarité cosinus, comme FAISS.

``psycopg`` (version 3) est le driver PostgreSQL de référence en Python
(≈ le driver JDBC). Placeholders : ``%s`` ou ``%(nom)s`` (≈ ``?`` ou ``:nom``
d'un PreparedStatement) ; ne jamais concaténer des valeurs dans le SQL.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import psycopg
from psycopg.types.json import Jsonb  # adapte un dict Python en JSONB

from puls_events.model import Chunk, SearchResult
from puls_events.storage.vector_store import VectorStore, check_add_arguments

DEFAULT_TABLE = "event_chunks"
_TABLE_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")  # nom de table autorisé


class PostgresVectorStore(VectorStore):
    """Base vectorielle PostgreSQL + pgvector."""

    def __init__(
        self,
        # ``connect`` : fonction qui ouvre une connexion (≈ ``DataSource::getConnection``).
        # La config passe ``lambda: psycopg.connect(dsn)`` ; les tests unitaires
        # passent une fausse connexion.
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
        """Crée l'extension et la table si besoin (≈ ``schema.sql`` / une migration Flyway).

        Pas dans l'interface : FAISS n'a pas de schéma. C'est la configuration
        (``puls_events/config.py``) qui l'appelle au démarrage.
        """
        # ``with connexion:`` ≈ try-with-resources + transaction :
        #   - sortie normale → COMMIT puis fermeture ;
        #   - exception     → ROLLBACK puis fermeture.
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            # DDL : la dimension (un int) est insérée dans le texte, ce n'est
            # pas une donnée utilisateur.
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
        rows = [
            (c.id, c.event_uid, c.text, Jsonb(c.metadata), _to_pgvector(v))
            for c, v in zip(chunks, vectors)
        ]
        try:
            with self._connect() as conn, conn.cursor() as cursor:
                # executemany ≈ JdbcTemplate.batchUpdate : une requête, plusieurs lignes.
                # ``%s::vector`` : la chaîne '[0.1,0.2,…]' est convertie en type vector.
                cursor.executemany(
                    f"INSERT INTO {self._table} (id, event_uid, text, metadata, embedding) "
                    "VALUES (%s, %s, %s, %s, %s::vector)",
                    rows,
                )
        except psycopg.errors.UniqueViolation as error:
            # Le ROLLBACK a déjà eu lieu (sortie du ``with`` par exception) :
            # rien n'a été inséré. On traduit l'erreur technique en erreur du
            # contrat VectorStore (≈ DuplicateKeyException de Spring).
            # ``raise ... from error`` garde la cause (≈ new X(msg, cause)).
            raise ValueError(f"id de chunk déjà présent : {error}") from error

    def search(self, query_vector: list[float], k: int = 5) -> list[SearchResult]:
        if k <= 0:
            return []
        with self._connect() as conn:
            # ``ORDER BY embedding <=> q`` : tri par distance cosinus croissante.
            rows = conn.execute(
                f"""
                SELECT id, event_uid, text, metadata, 1 - (embedding <=> %(q)s::vector) AS score
                FROM {self._table}
                ORDER BY embedding <=> %(q)s::vector
                LIMIT %(k)s
                """,
                {"q": _to_pgvector(query_vector), "k": k},
            ).fetchall()
        # Chaque ligne est un tuple (≈ ResultSet) ; on le « déballe » en variables
        # (≈ un RowMapper). psycopg convertit déjà JSONB → dict.
        return [
            SearchResult(chunk=Chunk(id=id_, event_uid=event_uid, text=text, metadata=metadata), score=float(score))
            for id_, event_uid, text, metadata, score in rows
        ]

    def count(self) -> int:
        with self._connect() as conn:
            # fetchone() renvoie un tuple d'une colonne : (42,) → on prend [0]
            return conn.execute(f"SELECT count(*) FROM {self._table}").fetchone()[0]

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute(f"TRUNCATE {self._table}")


def _to_pgvector(vector: list[float]) -> str:
    """``[0.1, 0.2]`` → ``"[0.1,0.2]"`` : format texte accepté par le type ``vector``."""
    return "[" + ",".join(str(float(x)) for x in vector) + "]"
