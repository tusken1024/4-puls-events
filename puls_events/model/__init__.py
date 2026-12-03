"""Couche MODÈLE : objets de données partagés par toutes les couches.

>>> Équivalent Spring : le package ``com.example.pulsevents.model``.

Un fichier ``__init__.py`` fait d'un dossier un *package* Python (≈ un package
Java). On l'utilise aussi pour « ré-exporter » les classes, ce qui permet
d'écrire ``from puls_events.model import AgendaEvent`` au lieu du chemin complet
``from puls_events.model.agenda_event import AgendaEvent``.
"""

from puls_events.model.agenda_event import AgendaEvent, CodedLabel, GeoPoint, Registration, Timing
from puls_events.model.chunk import Chunk, SearchResult

# ``__all__`` = liste des noms publics du package (son « API »).
__all__ = ["AgendaEvent", "Chunk", "CodedLabel", "GeoPoint", "Registration", "SearchResult", "Timing"]
