"""Couche MODÈLE : objets de données partagés par toutes les couches.

Un fichier ``__init__.py`` fait d'un dossier un *package* Python. On l'utilise
aussi pour « ré-exporter » les classes, ce qui permet d'écrire ``from puls_events.model import AgendaEvent`` au lieu du chemin complet
``from puls_events.model.agenda_event import AgendaEvent``.
"""

from puls_events.model.agenda_event import AgendaEvent, CodedLabel, GeoPoint, Registration, Timing
from puls_events.model.chunk import Chunk
from puls_events.model.evaluation_case import EvaluationCase
from puls_events.model.evaluation_dataset import EvaluationDataset
from puls_events.model.evaluation_result import EvaluationResult
from puls_events.model.evaluation_summary import EvaluationSummary
from puls_events.model.search_result import SearchResult

# ``__all__`` = liste des noms publics du package (son « API »).
__all__ = [
    "AgendaEvent",
    "Chunk",
    "CodedLabel",
    "EvaluationCase",
    "EvaluationDataset",
    "EvaluationResult",
    "EvaluationSummary",
    "GeoPoint",
    "Registration",
    "SearchResult",
    "Timing",
]
