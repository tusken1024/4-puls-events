"""Implémentation PostgreSQL de ``VectorStore`` : une table avec l'extension pgvector.

pgvector ajoute à PostgreSQL :
  - un type de colonne ``vector(1024)`` ;
  - l'opérateur ``<=>`` = distance cosinus (0 = identique, 2 = opposé).
On renvoie ``score = 1 - distance`` = similarité cosinus, comme FAISS.

``psycopg`` (version 3) est le driver PostgreSQL de référence en Python.
Les valeurs sont passées par des placeholders ``%s`` ou ``%(nom)s`` : psycopg
les envoie séparément du SQL. Ne jamais concaténer des valeurs dans le texte
SQL (risque d'injection SQL).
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
        # ``connect`` : fonction sans argument qui ouvre une nouvelle connexion.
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
        """Crée l'extension et la table si elles n'existent pas encore.

        Pas dans l'interface : FAISS n'a pas de schéma. C'est la configuration
        (``puls_events/config.py``) qui l'appelle au démarrage.
        """
        # ``with connexion:`` ouvre une transaction et ferme la connexion à la fin :
        #   - sortie normale du bloc → COMMIT puis fermeture ;
        #   - exception             → ROLLBACK puis fermeture.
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

        # Une ligne (tuple) par chunk, dans l'ordre des colonnes de l'INSERT.
        rows = []
        for chunk, vector in zip(chunks, vectors):
            rows.append((chunk.id, chunk.event_uid, chunk.text, Jsonb(chunk.metadata), _to_pgvector(vector)))

        sql = (
            f"INSERT INTO {self._table} (id, event_uid, text, metadata, embedding) "
            # ``%s::vector`` : la chaîne '[0.1,0.2,…]' est convertie en type vector.
            "VALUES (%s, %s, %s, %s, %s::vector)"
        )
        try:
            # Deux ``with`` sur une seule ligne : on ouvre la connexion, puis un
            # curseur sur cette connexion. Les deux sont fermés à la fin du bloc.
            with self._connect() as conn, conn.cursor() as cursor:
                # executemany : la même requête exécutée pour chaque ligne,
                # dans une seule transaction.
                cursor.executemany(sql, rows)
        except psycopg.errors.UniqueViolation as error:
            # Le ROLLBACK a déjà eu lieu (sortie du ``with`` par exception) :
            # rien n'a été inséré. On traduit l'erreur PostgreSQL en erreur du
            # contrat VectorStore.
            # ``raise ... from error`` garde l'erreur d'origine comme cause.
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

        # Chaque ligne est un tuple (id, event_uid, text, metadata, score).
        # psycopg convertit déjà la colonne JSONB en dict Python.
        results = []
        for row in rows:
            # On « déballe » le tuple : chaque variable reçoit une colonne.
            chunk_id, event_uid, text, metadata, score = row
            chunk = Chunk(id=chunk_id, event_uid=event_uid, text=text, metadata=metadata)
            results.append(SearchResult(chunk=chunk, score=float(score)))
        return results

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute(f"SELECT count(*) FROM {self._table}").fetchone()
        # fetchone() renvoie un tuple d'une seule colonne, ex. (42,) : on prend [0].
        return row[0]

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute(f"TRUNCATE {self._table}")


def _to_pgvector(vector: list[float]) -> str:
    """``[0.1, 0.2]`` → ``"[0.1,0.2]"`` : format texte accepté par le type ``vector``."""
    numbers = []
    for x in vector:
        numbers.append(str(float(x)))
    # ",".join(liste) colle les éléments en les séparant par des virgules.
    return "[" + ",".join(numbers) + "]"
