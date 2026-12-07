"""Implémentation FICHIER de ``AgendaEventSource`` : un fichier JSON local.

Implémentation qui lit les événements depuis un fichier. Le fichier contient
les enregistrements bruts de l'API, sauvegardés une fois avec
``uv run 4-puls-events export <fichier>``.

Formats acceptés :
  - une liste d'enregistrements : ``[{...}, {...}]`` (format de l'export) ;
  - une page de réponse de l'API : ``{"total_count": 3, "results": [{...}]}``
    (les fichiers de ``tests/fixtures/openagenda/`` sont dans ce format).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from puls_events.extraction.agenda_event_source import AgendaEventSource
from puls_events.model import AgendaEvent


class FileAgendaEventSource(AgendaEventSource):
    """Lit les événements depuis un fichier JSON d'enregistrements bruts de l'API."""

    # ``Path | str`` : on accepte un Path ou une simple chaîne ; ``Path(path)``
    # convertit dans les deux cas.
    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def fetch_events(self) -> Iterator[AgendaEvent]:
        """Lit le fichier et produit les événements un par un.

        Cette méthode est un GÉNÉRATEUR, à cause du mot-clé ``yield`` (en bas).
        Un générateur ne s'exécute pas quand on l'appelle :
          - ``source.fetch_events()`` ne fait RIEN, même pas ouvrir le fichier :
            l'appel renvoie seulement un itérateur, prêt à produire ;
          - au premier élément demandé (boucle ``for``, ``next()``, ``list()``),
            le code s'exécute depuis le début jusqu'au premier ``yield``, qui
            renvoie un événement, puis la méthode se met en PAUSE ;
          - à chaque élément suivant, elle reprend là où elle s'était arrêtée.

        Conséquence : le fichier n'est lu qu'au premier élément demandé (un
        fichier absent lève donc l'erreur à ce moment-là). Il est alors lu en
        entier, mais chaque ``AgendaEvent`` n'est créé qu'à la demande.
        """
        # Le fichier est lu en entier : il tient en mémoire (~3 000 événements).
        # ``read_text`` ouvre, lit et ferme le fichier.
        data = json.loads(self._path.read_text(encoding="utf-8"))

        # Deux formats possibles :
        #   - page de l'API : un dict, la liste est sous la clé "results" ;
        #   - format de l'export : directement une liste.
        if isinstance(data, dict):
            records = data["results"]
        else:
            records = data

        for record in records:
            # ``yield`` : renvoie cet événement à l'appelant, puis met la méthode
            # en pause jusqu'à ce que l'élément suivant soit demandé.
            yield AgendaEvent.from_record(record)
