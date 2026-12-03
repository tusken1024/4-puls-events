"""Interface de la couche DÉCOUPAGE (chunking) : événement → morceaux de texte.

>>> Équivalent Spring AI : l'interface ``TextSplitter`` / ``DocumentTransformer``.
>>>
>>>     public interface Chunker {
>>>         List<Chunk> chunk(AgendaEvent event);
>>>     }

Une interface permet de tester d'autres stratégies de découpage (par taille de
caractères, par tokens, par phrase…) sans toucher au service d'indexation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from puls_events.model import AgendaEvent, Chunk


class Chunker(ABC):
    """Transforme un événement en un ou plusieurs chunks prêts à être vectorisés."""

    @abstractmethod
    def chunk(self, event: AgendaEvent) -> list[Chunk]:
        """Renvoie au moins un chunk par événement (``list`` ≈ ``List<Chunk>``)."""
