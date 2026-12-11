"""Modèle de l'évaluation : une question annotée et sa lecture depuis ``dataset.json``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "dataset.json"  # à côté de ce fichier


@dataclass(frozen=True)
class EvaluationCase:
    """Une question de test, avec ce qu'un humain attend comme réponse."""

    id: str  # nom court, pour repérer la question dans les résultats
    question: str
    reference_answer: str  # réponse attendue, rédigée à la main
    # uid des événements que la recherche devrait retrouver ; vide si la bonne
    # réponse est « aucun événement » (question hors sujet, événement hors période).
    expected_event_uids: tuple[str, ...]


def load_reference_date(path: Path = DATASET_PATH) -> date:
    """Date du jour du jeu de test : repère des questions datées (« ce week-end »…)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return date.fromisoformat(data["reference_date"])


def load_cases(path: Path = DATASET_PATH) -> list[EvaluationCase]:
    """Lit les questions annotées du fichier JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for item in data["cases"]:
        cases.append(
            EvaluationCase(
                id=item["id"],
                question=item["question"],
                reference_answer=item["reference_answer"],
                expected_event_uids=tuple(item["expected_event_uids"]),
            )
        )
    return cases
