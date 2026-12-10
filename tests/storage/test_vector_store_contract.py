"""Tests de CONTRAT de ``VectorStore`` : les mêmes tests pour FAISS et PostgreSQL.

On PARAMÈTRE la fixture ``store`` : pytest exécute chaque test une fois par
implémentation (``[faiss]`` et ``[postgres]`` dans le rapport). Si les deux
passent, elles sont réellement interchangeables (principe de substitution de
Liskov).

La variante PostgreSQL est marquée ``integration`` (base réelle requise) :
    docker compose up -d
    uv run pytest -m integration -v
"""

import os

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from puls_events.config import DEFAULT_POSTGRES_DSN
from puls_events.model import Chunk
from puls_events.storage import FaissVectorStore, PostgresVectorStore, VectorStore

DIMENSION = 3
# Base dédiée : la table event_chunks de la vraie base n'est jamais touchée.
TEST_DATABASE = "puls_events_test"


def create_test_database() -> str:
    """Crée la base de test si besoin et renvoie son DSN."""
    dsn = os.getenv("POSTGRES_DSN", DEFAULT_POSTGRES_DSN)
    # CREATE DATABASE refuse de s'exécuter dans une transaction : autocommit.
    with psycopg.connect(dsn, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DATABASE,)).fetchone()
        if not exists:
            conn.execute(f"CREATE DATABASE {TEST_DATABASE}")
    # Même serveur et mêmes identifiants, seul le nom de la base change.
    return make_conninfo(dsn, dbname=TEST_DATABASE)


# ``params`` : la fixture est instanciée une fois par valeur. ``pytest.param``
# permet d'attacher un mark à une seule valeur (ici : integration pour postgres).
# ``request.param`` contient la valeur courante.
@pytest.fixture(params=["faiss", pytest.param("postgres", marks=pytest.mark.integration)])
def store(request, tmp_path):
    if request.param == "faiss":
        yield FaissVectorStore(DIMENSION, tmp_path / "faiss")
    else:
        test_dsn = create_test_database()
        postgres = PostgresVectorStore(lambda: psycopg.connect(test_dsn), DIMENSION)
        postgres.create_schema()
        postgres.clear()
        # ``yield`` dans une fixture : le test s'exécute à ce moment-là, puis
        # le code après le yield sert de nettoyage.
        yield postgres
        postgres.clear()


def chunk(chunk_id: str) -> Chunk:
    """Chunk de test : "a-0" → Chunk(id="a-0", event_uid="a", text="texte")."""
    event_uid = chunk_id.split("-")[0]  # "a-0".split("-") → ["a", "0"]
    return Chunk(id=chunk_id, event_uid=event_uid, text="texte")


# Trois vecteurs « orthogonaux » faciles à raisonner : x, y, z
X = [1.0, 0.0, 0.0]
Y = [0.0, 1.0, 0.0]
Z = [0.0, 0.0, 1.0]


def test_implements_interface(store):
    assert isinstance(store, VectorStore)


def test_empty_store(store):
    assert store.count() == 0
    assert store.search(X, k=3) == []


def test_add_then_count(store):
    store.add([chunk("a-0"), chunk("b-0")], [X, Y])
    assert store.count() == 2


def test_search_returns_closest_first_with_cosine_score(store):
    store.add([chunk("x-0"), chunk("y-0"), chunk("z-0")], [X, Y, Z])

    # Question proche de x, un peu de y, pas du tout de z
    results = store.search([0.9, 0.1, 0.0], k=3)

    assert len(results) == 3
    assert results[0].chunk.id == "x-0"
    assert results[1].chunk.id == "y-0"
    assert results[2].chunk.id == "z-0"
    # pytest.approx : égalité de nombres à virgule, avec une tolérance (abs)
    assert results[0].score == pytest.approx(0.9939, abs=1e-3)
    assert results[2].score == pytest.approx(0.0, abs=1e-6)


def test_identical_vector_has_score_one_whatever_its_length(store):
    store.add([chunk("x-0")], [[2.0, 0.0, 0.0]])  # même direction que X, longueur 2
    assert store.search(X, k=1)[0].score == pytest.approx(1.0)


def test_search_limits_to_k(store):
    store.add([chunk("x-0"), chunk("y-0"), chunk("z-0")], [X, Y, Z])
    assert len(store.search(X, k=2)) == 2


def test_text_and_metadata_round_trip(store):
    original = Chunk(id="42-0", event_uid="42", text="Concert à Évry", metadata={"city": "Évry", "chunk_index": 0})
    store.add([original], [X])

    assert store.search(X, k=1)[0].chunk == original  # égalité champ par champ


def test_clear(store):
    store.add([chunk("a-0")], [X])
    store.clear()
    assert store.count() == 0
    assert store.search(X) == []


def test_add_rejects_size_mismatch(store):
    with pytest.raises(ValueError):
        store.add([chunk("a-0"), chunk("b-0")], [X])


def test_add_rejects_wrong_dimension(store):
    with pytest.raises(ValueError):
        store.add([chunk("a-0")], [[1.0, 0.0]])


def test_add_rejects_duplicate_ids_in_same_call(store):
    with pytest.raises(ValueError):
        store.add([chunk("a-0"), chunk("a-0")], [X, Y])
    assert store.count() == 0


def test_add_rejects_existing_id_and_adds_nothing(store):
    store.add([chunk("a-0")], [X])

    with pytest.raises(ValueError):
        store.add([chunk("b-0"), chunk("a-0")], [Y, Z])  # b-0 est nouveau, a-0 existe déjà

    # Tout ou rien : b-0 n'a pas été ajouté non plus
    assert store.count() == 1
