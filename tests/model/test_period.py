"""Tests de ``Period`` et ``french_date``."""

from datetime import date

import pytest

from puls_events.model import Period
from puls_events.model.period import french_date

WEEKEND = Period(date(2026, 12, 12), date(2026, 12, 13))


def test_french_date():
    assert french_date(date(2026, 12, 11)) == "vendredi 11 décembre 2026"
    assert french_date(date(2027, 8, 1)) == "dimanche 1 août 2027"


@pytest.mark.parametrize(
    ("first_day", "last_day", "expected"),
    [
        (date(2026, 12, 12), date(2026, 12, 12), True),  # le samedi
        (date(2026, 12, 13), date(2026, 12, 13), True),  # le dimanche
        (date(2026, 10, 1), date(2027, 1, 31), True),  # exposition qui englobe le week-end
        (date(2026, 12, 10), date(2026, 12, 12), True),  # finit le samedi
        (date(2026, 12, 11), date(2026, 12, 11), False),  # la veille
        (date(2026, 12, 14), date(2026, 12, 20), False),  # après
    ],
)
def test_overlaps(first_day, last_day, expected):
    assert WEEKEND.overlaps(first_day, last_day) is expected


@pytest.mark.parametrize(
    ("first_day", "last_day", "expected"),
    [
        (date(2027, 6, 1), date(2027, 6, 1), True),  # bien après le début
        (date(2026, 12, 1), date(2026, 12, 20), True),  # commence avant, finit pendant
        (date(2026, 12, 1), date(2026, 12, 19), False),  # finit la veille
    ],
)
def test_overlaps_without_end(first_day, last_day, expected):
    from_the_20th = Period(date(2026, 12, 20), date.max)

    assert from_the_20th.overlaps(first_day, last_day) is expected


def test_describe():
    assert WEEKEND.describe() == "du samedi 12 décembre 2026 au dimanche 13 décembre 2026"
    assert Period(date(2026, 12, 12), date(2026, 12, 12)).describe() == "le samedi 12 décembre 2026"
    assert Period(date(2026, 12, 20), date.max).describe() == "à partir du dimanche 20 décembre 2026"
    assert Period(date.min, date(2026, 11, 30)).describe() == "jusqu'au lundi 30 novembre 2026"


def test_start_after_end_is_rejected():
    with pytest.raises(ValueError, match="période invalide"):
        Period(date(2026, 12, 13), date(2026, 12, 12))
