"""Couche EXTRACTION : récupérer les événements culturels.

>>> Équivalent Spring : un package ``extraction`` avec une interface et ses
>>> implémentations.

  - ``AgendaEventSource``          : l'interface
  - ``OpenAgendaClient``           : implémentation appel web (API OpenDataSoft)
  - ``JsonFileAgendaEventSource``  : implémentation fichier JSON local
"""

from puls_events.extraction.agenda_event_source import AgendaEventSource
from puls_events.extraction.json_file_agenda_event_source import JsonFileAgendaEventSource
from puls_events.extraction.open_agenda_client import OpenAgendaClient, OpenAgendaError

__all__ = ["AgendaEventSource", "JsonFileAgendaEventSource", "OpenAgendaClient", "OpenAgendaError"]
