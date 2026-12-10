"""Couche MODÈLE : objets de données partagés par toutes les couches.
"""

from puls_events.model.agenda_event import AgendaEvent, CodedLabel, GeoPoint, Registration, Timing
from puls_events.model.chatbot_answer import AnswerSource, ChatbotAnswer
from puls_events.model.chunk import Chunk
from puls_events.model.search_result import SearchResult
from puls_events.model.system_metadata import SystemMetadata

__all__ = [
    "AgendaEvent",
    "AnswerSource",
    "ChatbotAnswer",
    "Chunk",
    "CodedLabel",
    "GeoPoint",
    "Registration",
    "SearchResult",
    "SystemMetadata",
    "Timing",
]
