"""Tests de la lecture du jeu de test (``evaluation_case.py``)."""

import json
from datetime import date

from tests.evaluation.evaluation_case import load_cases, load_reference_date


def test_load_reference_date_and_cases(tmp_path):
    path = tmp_path / "dataset.json"
    data = {
        "reference_date": "2026-12-10",
        "cases": [{"id": "a", "question": "Q ?", "reference_answer": "R.", "expected_event_uids": ["1"]}],
    }
    path.write_text(json.dumps(data), encoding="utf-8")

    assert load_reference_date(path) == date(2026, 12, 10)
    assert load_cases(path)[0].expected_event_uids == ("1",)
