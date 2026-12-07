"""Tests UNITAIRES de la lecture du jeu de questions."""

import json
from datetime import date

from tests.evaluation.dataset_loader import DATASET_PATH, load_dataset
from tests.evaluation.model import EvaluationCase


def test_load_dataset(tmp_path):
    path = tmp_path / "dataset.json"
    data = {
        "reference_date": "2026-12-07",
        "cases": [
            {
                "id": "jazz",
                "question": "Du jazz ?",
                "reference_answer": "Un concert de jazz à Massy.",
                "expected_event_uids": ["1", "2"],
            },
            {
                "id": "hors-sujet",
                "question": "La capitale du Japon ?",
                "reference_answer": "Aucun événement.",
                "expected_event_uids": [],
            },
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")

    dataset = load_dataset(path)

    assert dataset.reference_date == date(2026, 12, 7)
    assert dataset.cases == [
        EvaluationCase("jazz", "Du jazz ?", "Un concert de jazz à Massy.", ["1", "2"]),
        EvaluationCase("hors-sujet", "La capitale du Japon ?", "Aucun événement.", []),
    ]


def test_project_dataset_is_valid():
    # Le vrai fichier du projet se lit sans erreur et ses ids sont uniques.
    dataset = load_dataset(DATASET_PATH)

    assert len(dataset.cases) >= 10
    ids = []
    for case in dataset.cases:
        assert case.question
        assert case.reference_answer
        ids.append(case.id)
    assert len(set(ids)) == len(ids)  # un set retire les doublons
