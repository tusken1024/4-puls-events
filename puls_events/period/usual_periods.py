"""Calculs de périodes autour d'aujourd'hui, partagés par les deux extracteurs.

Le LLM les reçoit dans son prompt (il se trompe dans ces calculs) ;
l'extracteur par règles les utilise directement.
"""

from __future__ import annotations

from datetime import date, timedelta

from puls_events.model import Period
from puls_events.model.period import MONTHS


def upcoming_saturday(today: date) -> date:
    """Samedi du week-end qui vient, ou en cours (le dimanche : la veille).

    ``weekday()`` : 0 = lundi … 5 = samedi, 6 = dimanche.
    """
    if today.weekday() == 6:
        return today - timedelta(days=1)
    return today + timedelta(days=5 - today.weekday())


def week_period(day: date) -> Period:
    """La semaine du lundi au dimanche qui contient ``day``."""
    monday = day - timedelta(days=day.weekday())
    return Period(monday, monday + timedelta(days=6))


def month_period(year: int, month: int) -> Period:
    """Tout le mois : du 1er au dernier jour."""
    first_day = date(year, month, 1)
    if month == 12:
        next_month_first_day = date(year + 1, 1, 1)
    else:
        next_month_first_day = date(year, month + 1, 1)
    return Period(first_day, next_month_first_day - timedelta(days=1))


def add_months(year: int, month: int, count: int) -> tuple[int, int]:
    """``(2026, 12)`` + 1 mois → ``(2027, 1)`` ; ``count`` peut être négatif."""
    # divmod(a, b) renvoie le quotient et le reste : (années, mois de 0 à 11).
    years, month_index = divmod(year * 12 + month - 1 + count, 12)
    return years, month_index + 1


def nearest_month(today: date, month: int) -> Period:
    """Le mois cité seul (« en janvier ») le plus proche d'aujourd'hui : passé ou à venir.

    Le 10 décembre 2026, « en janvier » donne janvier 2027 et « en novembre »
    novembre 2026.
    """
    best = None
    best_distance = None
    for year in [today.year - 1, today.year, today.year + 1]:
        period = month_period(year, month)
        if period.end < today:
            distance = (today - period.end).days
        elif period.start > today:
            distance = (period.start - today).days
        else:
            distance = 0  # mois en cours
        if best_distance is None or distance < best_distance:
            best = period
            best_distance = distance
    return best


def reference_periods(today: date) -> dict[str, Period]:
    """Périodes usuelles autour d'aujourd'hui, par expression."""
    saturday = upcoming_saturday(today)
    monday = today - timedelta(days=today.weekday())  # lundi de cette semaine
    this_month = month_period(today.year, today.month)
    previous_month_last_day = this_month.start - timedelta(days=1)
    next_month_first_day = this_month.end + timedelta(days=1)
    periods = {
        "aujourd'hui, ce soir": Period(today, today),
        "demain": Period(today + timedelta(days=1), today + timedelta(days=1)),
        "ce week-end": Period(saturday, saturday + timedelta(days=1)),
        "le week-end dernier": Period(saturday - timedelta(days=7), saturday - timedelta(days=6)),
        "cette semaine": Period(today, monday + timedelta(days=6)),
        "la semaine prochaine": Period(monday + timedelta(days=7), monday + timedelta(days=13)),
        "la semaine dernière": Period(monday - timedelta(days=7), monday - timedelta(days=1)),
        "ce mois-ci": Period(today, this_month.end),
        "le mois prochain": month_period(next_month_first_day.year, next_month_first_day.month),
        "le mois dernier": month_period(previous_month_last_day.year, previous_month_last_day.month),
    }
    for month in range(1, 13):
        periods[f"en {MONTHS[month - 1]}"] = nearest_month(today, month)
    return periods
