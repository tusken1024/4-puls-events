"""Interface de la couche PÉRIODE : question → période de dates mentionnée.

Exemples, le vendredi 11 décembre 2026 :
  « un concert de jazz ce week-end ? »   → du 12 au 13 décembre 2026
  « un cirque il y a un mois ? »         → autour du 11 novembre 2026
  « un concert de jazz à Bièvres ? »     → None (aucune période)

Implémentations : ``RuleBasedPeriodExtractor`` (règles, sans LLM, par défaut)
et ``LlmPeriodExtractor`` (le LLM lit la question).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from puls_events.model import Period


class PeriodExtractor(ABC):
    """Trouve la période de dates mentionnée dans une question."""

    @abstractmethod
    def extract(self, question: str, today: date) -> Period | None:
        """La période mentionnée dans ``question``, ou ``None`` si elle n'en mentionne pas.

        ``today`` sert de repère pour « demain », « ce week-end », « il y a un mois »…
        """
