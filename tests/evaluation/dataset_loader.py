"""Lecture du jeu de questions de test (fichier JSON).

Format attendu (voir ``tests/evaluation/dataset.json``) ::

    {
      "reference_date": "2026-12-07",
      "cases": [
        {
          "id": "jazz-massy",
          "question": "Quels concerts de jazz sont prévus à Massy ?",
          "reference_answer": "Au Paul B à Massy : …",
          "expected_event_uids": ["43593603", "72203147"]
        }
      ]
    }
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from tests.evaluation.model import EvaluationCase, EvaluationDataset

# Le jeu de questions du projet, à côté de ce fichier (≈ src/test/resources).
# Chemin calculé depuis ``__file__`` : il ne dépend pas du dossier de lancement.
DATASET_PATH = Path(__file__).parent / "dataset.json"


def load_dataset(path: Path | str) -> EvaluationDataset:
    """Lit le fichier JSON et le convertit en objets du modèle."""
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)

    cases = []
    for item in data["cases"]:
        case = EvaluationCase(
            id=item["id"],
            question=item["question"],
            reference_answer=item["reference_answer"],
            expected_event_uids=item["expected_event_uids"],
        )
        cases.append(case)

    # date.fromisoformat("2026-12-07") → date(2026, 12, 7)
    reference_date = date.fromisoformat(data["reference_date"])
    return EvaluationDataset(reference_date=reference_date, cases=cases)
