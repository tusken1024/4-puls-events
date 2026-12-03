"""Implémentation FICHIER de ``AgendaEventSource`` : un fichier JSON local.

>>> Équivalent Spring :
>>>
>>>     @Component
>>>     public class JsonFileAgendaEventSource implements AgendaEventSource { ... }
>>>
>>> qui lit un fichier avec Jackson (``objectMapper.readValue(file, ...)``).

À quoi ça sert ? À travailler sans réseau et sans rappeler l'API à chaque fois
(développement, démo, tests reproductibles). Le fichier contient les
enregistrements bruts de l'API, sauvegardés une fois avec
``uv run 4-puls-events export <fichier>``.

Formats acceptés :
  - une liste d'enregistrements : ``[{...}, {...}]`` (format de l'export) ;
  - une page de réponse de l'API : ``{"total_count": 3, "results": [{...}]}``
    (les fichiers de ``tests/fixtures/openagenda/`` sont dans ce format).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path  # ≈ java.nio.file.Path

from puls_events.extraction.agenda_event_source import AgendaEventSource
from puls_events.model import AgendaEvent


class JsonFileAgendaEventSource(AgendaEventSource):
    """Lit les événements depuis un fichier JSON d'enregistrements bruts de l'API."""

    # ``Path | str`` : on accepte un Path ou une simple chaîne ; ``Path(path)``
    # convertit dans les deux cas (≈ Path.of(...)).
    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def fetch_events(self) -> Iterator[AgendaEvent]:
        # Le fichier est lu en entier : il tient en mémoire (~3 000 événements).
        # ``read_text`` ouvre, lit et ferme le fichier (≈ Files.readString).
        data = json.loads(self._path.read_text(encoding="utf-8"))

        # isinstance(x, dict) ≈ ``x instanceof Map``
        records = data["results"] if isinstance(data, dict) else data

        # Générateur : même comportement paresseux que OpenAgendaClient.
        for record in records:
            yield AgendaEvent.from_record(record)
