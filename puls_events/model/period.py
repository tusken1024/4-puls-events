"""Modèle : période de dates mentionnée dans une question (« ce week-end », « demain »…)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MONTHS = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]


def french_date(day: date) -> str:
    """``date(2026, 12, 11)`` → ``"vendredi 11 décembre 2026"``."""
    return f"{DAYS[day.weekday()]} {day.day} {MONTHS[day.month - 1]} {day.year}"


@dataclass(frozen=True)
class Period:
    """Période de dates, bornes incluses.

    Une période sans fin (« à partir du 20 décembre ») a pour ``end`` ``date.max``,
    la plus grande date de Python (31 décembre 9999) ; une période sans début
    (« avant le 1er décembre », déjà passé) a pour ``start`` ``date.min`` (1er janvier de l'an 1).
    """

    start: date
    end: date

    def __post_init__(self) -> None:
        # Appelée par la dataclass juste après __init__ : valide les champs.
        if self.start > self.end:
            raise ValueError(f"période invalide : {self.start} est après {self.end}")

    def overlaps(self, first_day: date, last_day: date) -> bool:
        """Vrai si un événement du ``first_day`` au ``last_day`` a lieu, au moins en partie, pendant la période."""
        return first_day <= self.end and last_day >= self.start

    def describe(self) -> str:
        """``"le samedi 12 décembre 2026"``, ``"du samedi 12 décembre 2026 au dimanche 13 décembre 2026"``
        ``"à partir du samedi 12 décembre 2026"`` ou ``"jusqu'au samedi 12 décembre 2026"``."""
        if self.end == date.max:
            return f"à partir du {french_date(self.start)}"
        if self.start == date.min:
            return f"jusqu'au {french_date(self.end)}"
        if self.start == self.end:
            return f"le {french_date(self.start)}"
        return f"du {french_date(self.start)} au {french_date(self.end)}"
