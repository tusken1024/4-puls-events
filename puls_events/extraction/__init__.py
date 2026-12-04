"""Couche EXTRACTION : récupérer les événements culturels.

>>> Équivalent Spring : un package ``extraction`` avec une interface et ses
>>> implémentations.

  - ``AgendaEventSource``     : l'interface
  - ``ApiAgendaEventSource``  : implémentation appel web (API OpenDataSoft)
  - ``FileAgendaEventSource`` : implémentation fichier JSON local
"""

from puls_events.extraction.agenda_event_source import AgendaEventSource
from puls_events.extraction.api_agenda_event_source import ApiAgendaEventSource, OpenAgendaError
from puls_events.extraction.file_agenda_event_source import FileAgendaEventSource

__all__ = ["AgendaEventSource", "ApiAgendaEventSource", "FileAgendaEventSource", "OpenAgendaError"]
