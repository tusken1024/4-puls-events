"""Tests des calculs de périodes partagés par les deux extracteurs."""

from datetime import date

import pytest

from puls_events.model import Period
from puls_events.period.usual_periods import (
    add_months,
    month_period,
    nearest_month,
    reference_periods,
    upcoming_saturday,
    week_period,
)

FRIDAY = date(2026, 12, 11)
WEEKEND = Period(date(2026, 12, 12), date(2026, 12, 13))


@pytest.mark.parametrize(
    ("today", "saturday"),
    [
        (date(2026, 12, 7), date(2026, 12, 12)),  # lundi
        (date(2026, 12, 11), date(2026, 12, 12)),  # vendredi
        (date(2026, 12, 12), date(2026, 12, 12)),  # samedi : le week-end en cours
        (date(2026, 12, 13), date(2026, 12, 12)),  # dimanche : le week-end en cours
    ],
)
def test_upcoming_saturday(today, saturday):
    assert upcoming_saturday(today) == saturday


def test_reference_periods_on_a_friday():
    periods = reference_periods(FRIDAY)  # vendredi 11 décembre 2026

    assert periods["demain"] == Period(date(2026, 12, 12), date(2026, 12, 12))
    assert periods["ce week-end"] == WEEKEND
    assert periods["le week-end dernier"] == Period(date(2026, 12, 5), date(2026, 12, 6))
    assert periods["cette semaine"] == Period(date(2026, 12, 11), date(2026, 12, 13))
    assert periods["la semaine prochaine"] == Period(date(2026, 12, 14), date(2026, 12, 20))
    assert periods["la semaine dernière"] == Period(date(2026, 11, 30), date(2026, 12, 6))
    assert periods["ce mois-ci"] == Period(date(2026, 12, 11), date(2026, 12, 31))
    assert periods["le mois prochain"] == Period(date(2027, 1, 1), date(2027, 1, 31))  # change d'année
    assert periods["le mois dernier"] == Period(date(2026, 11, 1), date(2026, 11, 30))


def test_month_period_handles_february_and_december():
    assert month_period(2027, 2) == Period(date(2027, 2, 1), date(2027, 2, 28))
    assert month_period(2026, 12) == Period(date(2026, 12, 1), date(2026, 12, 31))


@pytest.mark.parametrize(
    ("month", "expected"),
    [
        (1, Period(date(2027, 1, 1), date(2027, 1, 31))),  # à venir : l'année suivante
        (11, Period(date(2026, 11, 1), date(2026, 11, 30))),  # passé tout proche
        (12, Period(date(2026, 12, 1), date(2026, 12, 31))),  # mois en cours
        (5, Period(date(2027, 5, 1), date(2027, 5, 31))),  # plus proche à venir qu'en mai 2026
    ],
)
def test_nearest_month_on_december_10(month, expected):
    assert nearest_month(date(2026, 12, 10), month) == expected


def test_week_period_goes_from_monday_to_sunday():
    assert week_period(date(2026, 11, 20)) == Period(date(2026, 11, 16), date(2026, 11, 22))  # vendredi
    assert week_period(date(2026, 11, 16)) == Period(date(2026, 11, 16), date(2026, 11, 22))  # lundi
    assert week_period(date(2026, 11, 22)) == Period(date(2026, 11, 16), date(2026, 11, 22))  # dimanche


@pytest.mark.parametrize(
    ("count", "expected"),
    [(1, (2027, 1)), (-1, (2026, 11)), (-12, (2025, 12)), (13, (2028, 1)), (0, (2026, 12))],
)
def test_add_months(count, expected):
    assert add_months(2026, 12, count) == expected
