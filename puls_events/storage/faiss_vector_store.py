"""Implémentation FAISS de ``VectorStore`` : index en mémoire + fichiers sur disque.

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
    """Base vectorielle FAISS, sauvegardée dans un dossier (ou seulement en mémoire)."""

    def __init__(self, dimension: int, directory: Path | str | None = None) -> None:
        """``directory=None`` : tout reste en mémoire (pratique pour les tests)."""
        self._dimension = dimension

        if directory:
            self._directory = Path(directory)
        else:
            self._directory = None

        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[Chunk] = []

        # Recharge la sauvegarde précédente si elle existe.
        if self._directory is not None and (self._directory / INDEX_FILE).exists():
            self._load()

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        check_add_arguments(chunks, vectors, self._dimension)

        # Vérification des doublons AVANT toute modification → tout ou rien.
        existing_ids = set()
        for existing_chunk in self._chunks:
            existing_ids.add(existing_chunk.id)

        duplicates = []
        for chunk in chunks:
            if chunk.id in existing_ids:
                duplicates.append(chunk.id)
        if duplicates:
            raise ValueError(f"ids déjà présents : {duplicates}")

        if not chunks:
            return

        self._index.add(_to_normalized_matrix(vectors))
        self._chunks.extend(chunks)  # extend : ajoute tous les éléments à la fin
        self._save()

    def search(self, query_vector: list[float], k: int = 5) -> list[SearchResult]:
        total = self._index.ntotal  # ntotal = nombre de vecteurs dans l'index
        if total == 0 or k <= 0:
            return []

        # FAISS cherche pour plusieurs questions à la fois : on lui passe une
        # matrice d'UNE seule ligne (notre question).
        query_matrix = _to_normalized_matrix([query_vector])
        # On ne peut pas demander plus de résultats qu'il n'y a de vecteurs.
        k = min(k, total)
        # FAISS renvoie deux matrices : les scores et les positions des
        # vecteurs trouvés, une ligne par question.
        scores, positions = self._index.search(query_matrix, k)

        # Ligne 0 = résultats de notre unique question.
        results = []
        for i in range(k):
            position = positions[0][i]
            score = float(scores[0][i])  # nombre numpy → float Python
            results.append(SearchResult(chunk=self._chunks[position], score=score))
        return results

    def count(self) -> int:
        return self._index.ntotal

    def clear(self) -> None:
        self._index.reset()  # vide l'index
        self._chunks.clear()
        self._save()

    # --- Sauvegarde sur disque (méthodes privées) ----------------------------

    def _save(self) -> None:
        if self._directory is None:
            return  # mode mémoire : rien à écrire

        # Crée le dossier, et ses dossiers parents, s'il n'existe pas encore.
        self._directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(self._directory / INDEX_FILE))

        # asdict(chunk) transforme la dataclass en dict, que json sait écrire.
        chunk_dicts = []
        for chunk in self._chunks:
            chunk_dicts.append(asdict(chunk))
        # ensure_ascii=False : garde les accents lisibles dans le fichier.
        chunks_json = json.dumps(chunk_dicts, ensure_ascii=False)
        (self._directory / CHUNKS_FILE).write_text(chunks_json, encoding="utf-8")

    def _load(self) -> None:
        index = faiss.read_index(str(self._directory / INDEX_FILE))
        if index.d != self._dimension:  # d = dimension des vecteurs de l'index
            raise ValueError(f"index FAISS de dimension {index.d}, attendu {self._dimension}")

        chunk_dicts = json.loads((self._directory / CHUNKS_FILE).read_text(encoding="utf-8"))

        chunks = []
        for chunk_dict in chunk_dicts:
            # ``Chunk(**chunk_dict)`` : les clés du dict deviennent des
            # arguments nommés → Chunk(id=..., event_uid=..., text=..., metadata=...).
            chunks.append(Chunk(**chunk_dict))

        self._index = index
        self._chunks = chunks


def _to_normalized_matrix(vectors: list[list[float]]) -> np.ndarray:
    """Liste de vecteurs → matrice numpy float32 dont chaque ligne a une longueur 1."""
    matrix = np.array(vectors, dtype="float32")  # FAISS exige des float32
    faiss.normalize_L2(matrix)  # modifie la matrice sur place (ne renvoie rien)
    return matrix
