"""Tests propres à ``FaissVectorStore`` : la sauvegarde sur disque.

Le comportement commun (recherche, doublons…) est testé dans
``test_vector_store_contract.py``.
"""

import pytest

from puls_events.model import Chunk
from puls_events.storage import FaissVectorStore
from puls_events.storage.faiss_vector_store import CHUNKS_FILE, INDEX_FILE

X = [1.0, 0.0, 0.0]
Y = [0.0, 1.0, 0.0]


def test_data_survives_a_restart(tmp_path):
    first = FaissVectorStore(3, tmp_path)
    first.add([Chunk("x-0", "x", "texte x", {"city": "Évry"}), Chunk("y-0", "y", "texte y")], [X, Y])

    # Nouvelle instance sur le même dossier = redémarrage de l'application
    reloaded = FaissVectorStore(3, tmp_path)

    assert reloaded.count() == 2
    best_for_y = reloaded.search(Y, k=1)[0]
    assert best_for_y.chunk == Chunk("y-0", "y", "texte y")
    best_for_x = reloaded.search(X, k=1)[0]
    assert best_for_x.chunk.metadata == {"city": "Évry"}


def test_files_written_in_directory(tmp_path):
    FaissVectorStore(3, tmp_path / "index").add([Chunk("x-0", "x", "t")], [X])
    # Le dossier est créé s'il n'existe pas
    assert (tmp_path / "index" / INDEX_FILE).exists()
    assert (tmp_path / "index" / CHUNKS_FILE).exists()


def test_clear_is_persisted(tmp_path):
    store = FaissVectorStore(3, tmp_path)
    store.add([Chunk("x-0", "x", "t")], [X])
    store.clear()
    assert FaissVectorStore(3, tmp_path).count() == 0


def test_in_memory_mode_writes_nothing(tmp_path):
    store = FaissVectorStore(3)  # pas de dossier
    store.add([Chunk("x-0", "x", "t")], [X])
    assert store.count() == 1
    # iterdir() parcourt le contenu du dossier : il doit être vide
    assert list(tmp_path.iterdir()) == []


def test_reload_with_other_dimension_fails(tmp_path):
    FaissVectorStore(3, tmp_path).add([Chunk("x-0", "x", "t")], [X])
    with pytest.raises(ValueError, match="dimension 3"):
        FaissVectorStore(1024, tmp_path)
