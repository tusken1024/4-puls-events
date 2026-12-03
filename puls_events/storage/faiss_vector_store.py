"""Implémentation FAISS de ``VectorStore`` : index en mémoire + fichiers sur disque.

>>> Équivalent Spring :
>>>
>>>     @Component
>>>     public class FaissVectorStore implements VectorStore { ... }

FAISS (Facebook AI Similarity Search) est une librairie C++ (utilisée ici via
son binding Python ``faiss-cpu``) qui calcule très vite les vecteurs les plus
proches. Ce n'est PAS une base de données : elle ne stocke que des vecteurs,
sans texte ni métadonnées, et uniquement en mémoire.

On complète donc nous-mêmes :
  - ``self._chunks`` : liste Python des chunks, dans le MÊME ordre que les
    vecteurs de l'index (le vecteur n° i correspond au chunk n° i) ;
  - deux fichiers dans ``directory`` : ``index.faiss`` (les vecteurs) et
    ``chunks.json`` (textes et métadonnées). Ils sont réécrits après chaque
    modification et relus au démarrage.

Similarité cosinus : on utilise un index « produit scalaire » (``IndexFlatIP``)
sur des vecteurs NORMALISÉS (longueur 1). Pour des vecteurs de longueur 1,
produit scalaire = cosinus. ``Flat`` = recherche exacte (on compare à tous les
vecteurs), largement assez rapide pour quelques milliers de chunks.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np  # calcul numérique ; FAISS attend des tableaux numpy float32

from puls_events.model import Chunk, SearchResult
from puls_events.storage.vector_store import VectorStore, check_add_arguments

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"


class FaissVectorStore(VectorStore):
    """Base vectorielle FAISS, persistée dans un dossier (ou seulement en mémoire)."""

    def __init__(self, dimension: int, directory: Path | str | None = None) -> None:
        """``directory=None`` : tout reste en mémoire (pratique pour les tests)."""
        self._dimension = dimension
        self._directory = Path(directory) if directory else None
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[Chunk] = []
        # Recharge la sauvegarde précédente si elle existe.
        if self._directory and (self._directory / INDEX_FILE).exists():
            self._load()

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        check_add_arguments(chunks, vectors, self._dimension)
        # Vérification des doublons AVANT toute modification → tout ou rien.
        existing_ids = {c.id for c in self._chunks}  # compréhension de set ≈ Collectors.toSet()
        duplicates = [c.id for c in chunks if c.id in existing_ids]
        if duplicates:
            raise ValueError(f"ids déjà présents : {duplicates}")
        if not chunks:
            return

        self._index.add(_to_normalized_matrix(vectors))
        self._chunks.extend(chunks)
        self._save()

    def search(self, query_vector: list[float], k: int = 5) -> list[SearchResult]:
        if self._index.ntotal == 0 or k <= 0:  # ntotal = nombre de vecteurs dans l'index
            return []
        # FAISS cherche pour plusieurs questions à la fois : on lui passe une
        # matrice d'1 ligne, et il renvoie deux matrices (scores, positions).
        scores, positions = self._index.search(_to_normalized_matrix([query_vector]), min(k, self._index.ntotal))
        # scores[0] / positions[0] = résultats de notre unique question
        return [
            SearchResult(chunk=self._chunks[position], score=float(score))
            for score, position in zip(scores[0], positions[0])
        ]

    def count(self) -> int:
        return self._index.ntotal

    def clear(self) -> None:
        self._index.reset()  # vide l'index
        self._chunks.clear()
        self._save()

    # --- Persistance (méthodes privées) --------------------------------------

    def _save(self) -> None:
        if self._directory is None:
            return
        # mkdir(parents=True, exist_ok=True) ≈ Files.createDirectories
        self._directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._directory / INDEX_FILE))
        # asdict(chunk) : dataclass → dict, puis json.dumps → texte JSON
        # (≈ objectMapper.writeValueAsString(chunks))
        chunks_json = json.dumps([asdict(c) for c in self._chunks], ensure_ascii=False)
        (self._directory / CHUNKS_FILE).write_text(chunks_json, encoding="utf-8")

    def _load(self) -> None:
        assert self._directory is not None  # garanti par l'appelant ; aide l'analyseur de types
        index = faiss.read_index(str(self._directory / INDEX_FILE))
        if index.d != self._dimension:  # d = dimension des vecteurs de l'index
            raise ValueError(f"index FAISS de dimension {index.d}, attendu {self._dimension}")
        records = json.loads((self._directory / CHUNKS_FILE).read_text(encoding="utf-8"))
        self._index = index
        # ``Chunk(**record)`` : le dict est « déballé » en arguments nommés
        # (Chunk(id=..., event_uid=..., text=..., metadata=...)).
        self._chunks = [Chunk(**record) for record in records]


def _to_normalized_matrix(vectors: list[list[float]]) -> np.ndarray:
    """Liste de vecteurs → matrice numpy float32 dont chaque ligne a une longueur 1."""
    matrix = np.array(vectors, dtype="float32")  # ≈ float[][] ; FAISS exige float32
    faiss.normalize_L2(matrix)  # modifie la matrice sur place
    return matrix
