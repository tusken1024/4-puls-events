"""Couche MODÈLE : objets de données partagés par toutes les couches.

Les classes sont ré-exportées : ``from puls_events.model import AgendaEvent``.
"""

from puls_events.model.agenda_event import AgendaEvent, CodedLabel, GeoPoint, Registration, Timing
from puls_events.model.chatbot_answer import AnswerSource, ChatbotAnswer
from puls_events.model.chunk import Chunk
from puls_events.model.search_result import SearchResult

__all__ = [
    "AgendaEvent",
    "AnswerSource",
    "ChatbotAnswer",
    "Chunk",
    "CodedLabel",
    "GeoPoint",
    "Registration",
    "SearchResult",
    "Timing",
]
