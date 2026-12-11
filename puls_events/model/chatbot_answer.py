"""Modèle : la réponse du chatbot, structurée pour un client (CLI ou API REST).

La réponse ne se limite pas au texte rédigé par le LLM : elle contient aussi
la liste des événements fournis au LLM (les « sources »). Un client peut
ainsi afficher des fiches d'événements (titre, dates, lien) sans analyser le
texte libre du LLM.
"""

from __future__ import annotations

from dataclasses import dataclass

from puls_events.model.period import Period
from puls_events.model.search_result import SearchResult


@dataclass(frozen=True)
class AnswerSource:
    """Un événement fourni au LLM pour rédiger la réponse.

    Les champs viennent des métadonnées du chunk ; ils valent ``None`` si
    l'information manque dans l'événement d'origine.
    """

    event_uid: str
    title: str | None
    city: str | None
    daterange: str | None
    url: str | None
    score: float  # similarité avec la question (voir ``SearchResult``)

    @classmethod
    def from_search_result(cls, result: SearchResult) -> AnswerSource:
        """Construit une source à partir d'un résultat de recherche."""
        metadata = result.chunk.metadata
        return cls(
            event_uid=result.chunk.event_uid,
            title=metadata.get("title"),
            city=metadata.get("city"),
            daterange=metadata.get("daterange"),
            url=metadata.get("url"),
            score=result.score,
        )


@dataclass(frozen=True)
class ChatbotAnswer:
    """Réponse du chatbot : le texte du LLM et les événements qu'il a reçus."""

    answer: str  # texte rédigé par le LLM (ou message fixe si rien n'est trouvé)
    sources: list[AnswerSource]  # un élément par événement, trié par similarité
    period: Period | None = None  # période comprise dans la question (« ce week-end »…), sinon None
