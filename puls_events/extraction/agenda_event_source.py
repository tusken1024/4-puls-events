"""Interface de la couche EXTRACTION : d'où viennent les événements.

>>> Équivalent Spring :
>>>
>>>     public interface AgendaEventSource {
>>>         Stream<AgendaEvent> fetchEvents();
>>>     }
>>>
>>> avec deux implémentations : ``OpenAgendaClient`` (appel web) et
>>> ``JsonFileAgendaEventSource`` (fichier JSON).

Approche Python : il n'y a pas de mot-clé ``interface``. On utilise une classe
abstraite ``ABC`` dont les méthodes sont marquées ``@abstractmethod``. C'est la
convention de ce projet pour TOUTES les interfaces.
  - ``AgendaEventSource()`` lève ``TypeError`` : impossible d'instancier une
    classe abstraite ;
  - une implémentation qui oublie une méthode ne peut pas non plus être
    instanciée → l'erreur apparaît à la construction, pas au premier appel.
Différence avec Java : la vérification a lieu à l'EXÉCUTION, pas à la
compilation.

Pourquoi c'est un choix « à la Java » : en Python pur, on se contente souvent
du *duck typing* (tout objet qui a une méthode ``fetch_events`` convient, sans
déclarer d'interface) ou de ``typing.Protocol``. ABC rend le contrat explicite
et visible dans le code, ce qui est plus lisible quand on vient de Java.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator  # ≈ java.util.Iterator / Stream<T>

from puls_events.model import AgendaEvent


# ``class AgendaEventSource(ABC)`` : les parenthèses indiquent l'héritage.
class AgendaEventSource(ABC):
    """Source d'événements culturels, quelle que soit son origine."""

    @abstractmethod
    def fetch_events(self) -> Iterator[AgendaEvent]:
        """Renvoie les événements un par un (paresseusement, comme un Stream).

        Les événements sont produits au fur et à mesure de la consommation :
        on n'a jamais besoin de tous les avoir en mémoire en même temps.
        """
        # Pas de corps : la docstring suffit (≈ méthode d'interface sans code).
