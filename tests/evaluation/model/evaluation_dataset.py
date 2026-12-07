"""Modèle : un jeu de questions de test (fichier ``tests/evaluation/dataset.json``)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from tests.evaluation.model.evaluation_case import EvaluationCase


@dataclass(frozen=True)
class EvaluationDataset:
    """Les questions de test et la date à laquelle leurs réponses sont valables."""

    # « Ce week-end », « dimanche prochain »… dépendent du jour : le chatbot est
    # évalué à cette date fixe, pour que les résultats soient reproductibles.
    reference_date: date
    cases: list[EvaluationCase]
