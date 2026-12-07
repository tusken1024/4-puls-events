"""Modèle : une question de test du chatbot, avec sa réponse annotée par un humain."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationCase:
    """Une question et ce qu'on attend du chatbot."""

    id: str  # nom court et unique, ex. "jazz-massy"
    question: str
    reference_answer: str  # réponse rédigée par un humain
    # uid des événements que la recherche devrait retrouver ;
    # liste vide = aucun événement ne doit correspondre (question hors sujet…)
    expected_event_uids: list[str]
