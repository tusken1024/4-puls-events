"""Interface de la couche EXTRACTION : sources des événements.

Fournit les événements culturels à indexer, sans que le reste de
l'application sache d'où ils viennent. Le choix de la source se fait par
``EVENTS_SOURCE`` dans la configuration.

Deux implémentations : ``ApiAgendaEventSource`` (appel web) et
``FileAgendaEventSource`` (fichier JSON).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from puls_events.model import AgendaEvent


class AgendaEventSource(ABC):
    """Source d'événements culturels, quelle que soit son origine."""

    @abstractmethod
    def fetch_events(self) -> Iterator[AgendaEvent]:
        """Renvoie les événements un par un (lazy loading).

        Les événements sont produits au fur et à mesure de la consommation :
        on n'a jamais besoin de tous les avoir en mémoire en même temps.
        """