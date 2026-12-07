"""Tests UNITAIRES de ``PostgresVectorStore``, avec une fausse connexion.

On vérifie le SQL et les paramètres envoyés, sans base de données.
Le comportement réel contre PostgreSQL est vérifié par les tests de contrat
(``test_vector_store_contract.py``, variante ``postgres``, marquée integration).
"""

import psycopg
import pytest

from puls_events.model import Chunk
from puls_events.storage import PostgresVectorStore

# =============================================================================
# Fausse connexion psycopg
# =============================================================================
# Elle imite seulement ce que PostgresVectorStore utilise : ``with conn``,
# ``conn.execute(...)``, ``conn.cursor()`` et ``cursor.executemany(...)``.


class FakeCursor:
    def __init__(self, connection, rows=None):
        if rows is None:
            rows = []
        self._connection = connection
        self._rows = rows

    # __enter__ / __exit__ : rendent l'objet utilisable avec ``with``.
    # __enter__ est appelé à l'entrée du bloc, __exit__ à la sortie.
    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False  # False = ne pas avaler l'exception éventuelle

    def executemany(self, sql, rows):
        if self._connection.error:
            raise self._connection.error
        self._connection.statements.append((sql, list(rows)))

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0]


class FakeConnection:
    def __init__(self, rows=None, error=None):
        if rows is None:
            rows = []
        self.statements = []  # (sql, paramètres) de chaque requête reçue
        self.rows = rows  # lignes renvoyées par execute(...).fetchall()
        self.error = error  # exception à lever lors d'un executemany

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        return FakeCursor(self, self.rows)

    def cursor(self):
        return FakeCursor(self)


def make_store(connection, dimension=3):
    # ``lambda: connection`` : petite fonction sans argument qui renvoie
    # toujours la même fausse connexion.
    return PostgresVectorStore(lambda: connection, dimension)


def executed_sql(connection):
    """Liste des requêtes SQL reçues par la fausse connexion (sans paramètres)."""
    sql_list = []
    for sql, _params in connection.statements:  # _params : valeur ignorée
        sql_list.append(sql)
    return sql_list


# =============================================================================
# Tests
# =============================================================================


def test_create_schema_creates_extension_and_table_with_dimension():
    connection = FakeConnection()
    make_store(connection, dimension=1024).create_schema()

    sql = executed_sql(connection)
    assert sql[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert "CREATE TABLE IF NOT EXISTS event_chunks" in sql[1]
    assert "embedding vector(1024) NOT NULL" in sql[1]


def test_add_inserts_one_row_per_chunk():
    connection = FakeConnection()
    chunks = [Chunk("a-0", "a", "texte a", {"city": "Évry"}), Chunk("b-0", "b", "texte b")]

    make_store(connection).add(chunks, [[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]])

    assert len(connection.statements) == 1  # une seule requête
    sql, rows = connection.statements[0]
    assert sql.startswith("INSERT INTO event_chunks (id, event_uid, text, metadata, embedding)")
    assert "%s::vector" in sql

    # Une ligne par chunk : (id, event_uid, text, metadata, embedding)
    assert len(rows) == 2
    first_id, first_event_uid, first_text, first_metadata, first_embedding = rows[0]
    assert first_id == "a-0"
    assert first_event_uid == "a"
    assert first_text == "texte a"
    assert first_metadata.obj == {"city": "Évry"}  # Jsonb(...) enveloppe le dict dans .obj
    assert first_embedding == "[1.0,0.0,0.0]"
    assert rows[1][0] == "b-0"
    assert rows[1][4] == "[0.0,0.5,0.0]"


def test_add_nothing_does_not_touch_database():
    connection = FakeConnection()
    make_store(connection).add([], [])
    assert connection.statements == []


def test_add_translates_unique_violation_into_value_error():
    connection = FakeConnection(error=psycopg.errors.UniqueViolation("duplicate key"))
    with pytest.raises(ValueError, match="déjà présent"):
        make_store(connection).add([Chunk("a-0", "a", "t")], [[1.0, 0.0, 0.0]])


def test_add_validates_before_querying():
    connection = FakeConnection()
    with pytest.raises(ValueError):
        make_store(connection).add([Chunk("a-0", "a", "t")], [[1.0, 0.0]])  # mauvaise dimension
    assert connection.statements == []


def test_search_maps_rows_to_results():
    connection = FakeConnection(rows=[("a-0", "a", "texte a", {"city": "Évry"}, 0.98)])

    results = make_store(connection).search([1.0, 0.0, 0.0], k=4)

    assert len(connection.statements) == 1
    sql, params = connection.statements[0]
    assert "ORDER BY embedding <=> %(q)s::vector" in sql
    assert params == {"q": "[1.0,0.0,0.0]", "k": 4}
    assert len(results) == 1
    assert results[0].chunk == Chunk("a-0", "a", "texte a", {"city": "Évry"})
    assert results[0].score == 0.98


def test_count_and_clear():
    connection = FakeConnection(rows=[(5,)])
    store = make_store(connection)

    assert store.count() == 5
    store.clear()

    assert executed_sql(connection) == ["SELECT count(*) FROM event_chunks", "TRUNCATE event_chunks"]


def test_custom_table_name():
    connection = FakeConnection(rows=[(0,)])
    PostgresVectorStore(lambda: connection, 3, table="test_chunks").count()
    assert executed_sql(connection) == ["SELECT count(*) FROM test_chunks"]


@pytest.mark.parametrize("bad_name", ["chunks; DROP TABLE x", "Chunks", "1chunks", ""])
def test_rejects_unsafe_table_name(bad_name):
    # Protection contre l'injection SQL : le nom de table est inséré dans le SQL
    with pytest.raises(ValueError, match="nom de table invalide"):
        PostgresVectorStore(lambda: FakeConnection(), 3, table=bad_name)
