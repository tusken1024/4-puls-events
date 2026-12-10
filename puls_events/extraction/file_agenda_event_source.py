"""Implémentation FICHIER de ``AgendaEventSource`` : un fichier JSON local.

Implémentation qui lit les événements depuis un fichier. Le fichier contient
les enregistrements bruts de l'API, sauvegardés une fois avec
``uv run puls export <fichier>``.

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

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def fetch_events(self) -> Iterator[AgendaEvent]:
        """Lit le fichier et produit les événements un par un.

        Générateur (``yield``) : le fichier n'est lu qu'au premier élément
        demandé, et chaque ``AgendaEvent`` n'est créé qu'à la demande.
        """
        # Le fichier est lu en entier : il tient en mémoire (~2 000 événements).
        data = json.loads(self._path.read_text(encoding="utf-8"))

        # Deux formats possibles :
        #   - page de l'API : un dict, la liste est sous la clé "results" ;
        #   - format de l'export : directement une liste.
        if isinstance(data, dict):
            records = data["results"]
        else:
            records = data

        for record in records:
            yield AgendaEvent.from_record(record)
