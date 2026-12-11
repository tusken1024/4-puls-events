"""Tests de ``RuleBasedPeriodExtractor`` : règles seules, aucun LLM.

Date du jour : vendredi 11 décembre 2026.
"""

from datetime import date

import pytest

from puls_events.model import Period
from puls_events.period import RuleBasedPeriodExtractor
from puls_events.period.rule_based_period_extractor import normalize, strip_accents

FRIDAY = date(2026, 12, 11)


def day(month: int, day_number: int, year: int = 2026) -> Period:
    return Period(date(year, month, day_number), date(year, month, day_number))


def extract(question: str) -> Period | None:
    return RuleBasedPeriodExtractor().extract(question, FRIDAY)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Un spectacle ce soir ?", day(12, 11)),
        ("Quoi faire aujourd'hui ?", day(12, 11)),
        ("Une sortie en famille demain ?", day(12, 12)),
        ("Un concert après-demain ?", day(12, 13)),
        ("Un concert après demain ?", day(12, 13)),  # sans trait d'union
        ("Il y avait quoi hier à Massy ?", day(12, 10)),
        ("Une exposition avant-hier ?", day(12, 9)),
        ("Il y a un concert demain ?", day(12, 12)),  # « il y a » sans durée
    ],
)
def test_days_around_today(question, expected):
    assert extract(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Un concert de jazz ce week-end ?", Period(date(2026, 12, 12), date(2026, 12, 13))),
        ("Une balade ce weekend ?", Period(date(2026, 12, 12), date(2026, 12, 13))),
        ("Un spectacle le week end prochain ?", Period(date(2026, 12, 19), date(2026, 12, 20))),
        ("Un concert le week-end dernier ?", Period(date(2026, 12, 5), date(2026, 12, 6))),
        ("Un atelier cette semaine ?", Period(date(2026, 12, 11), date(2026, 12, 13))),
        ("Une randonnée la semaine prochaine ?", Period(date(2026, 12, 14), date(2026, 12, 20))),
        ("Un spectacle la semaine dernière ?", Period(date(2026, 11, 30), date(2026, 12, 6))),
        ("Un concert ce mois-ci ?", Period(date(2026, 12, 11), date(2026, 12, 31))),
        ("Un festival le mois prochain ?", Period(date(2027, 1, 1), date(2027, 1, 31))),
        ("Une exposition le mois dernier ?", Period(date(2026, 11, 1), date(2026, 11, 30))),
    ],
)
def test_weekends_weeks_and_months(question, expected):
    assert extract(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Un concert dans 5 jours ?", day(12, 16)),
        ("Une sortie il y a trois jours ?", day(12, 8)),
        ("Un spectacle dans 2 semaines ?", Period(date(2026, 12, 21), date(2026, 12, 27))),  # la semaine
        ("Du jazz il y a 3 semaines ?", Period(date(2026, 11, 16), date(2026, 11, 22))),
        ("Il y avait un cirque il y a un mois ?", Period(date(2026, 11, 1), date(2026, 11, 30))),  # le mois
        ("Un festival dans deux mois ?", Period(date(2027, 2, 1), date(2027, 2, 28))),
        ("Des sorties dans les 3 prochains jours ?", Period(date(2026, 12, 11), date(2026, 12, 14))),
    ],
)
def test_relative_durations(question, expected):
    assert extract(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Un concert samedi ?", day(12, 12)),  # le prochain
        ("Un marché vendredi ?", day(12, 11)),  # aujourd'hui
        ("Un marché vendredi prochain ?", day(12, 18)),  # pas aujourd'hui
        ("Un atelier mercredi prochain ?", day(12, 16)),
        ("Un concert samedi dernier ?", day(12, 5)),
        ("Une sortie vendredi dernier ?", day(12, 4)),
    ],
)
def test_weekdays(question, expected):
    assert extract(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Un concert le 20 décembre ?", day(12, 20)),
        ("Un spectacle le 1er janvier ?", day(1, 1, 2027)),  # année la plus proche
        ("Une exposition le 3 novembre ?", day(11, 3)),
        ("Un concert le 5 juin 2027 ?", day(6, 5, 2027)),
        ("Un concert le samedi 12 décembre ?", day(12, 12)),  # la date gagne sur le jour de la semaine
        ("Un concert le 20/12 ?", day(12, 20)),
        ("Un marché du 12 au 14 décembre ?", Period(date(2026, 12, 12), date(2026, 12, 14))),
        ("Des sorties du 28 décembre au 3 janvier ?", Period(date(2026, 12, 28), date(2027, 1, 3))),
        ("Des sorties entre le 28 décembre et le 3 janvier 2027 ?",
         Period(date(2026, 12, 28), date(2027, 1, 3))),
        ("Que faire à Noël ?", day(12, 25)),
        ("Une fête au nouvel an ?", day(1, 1, 2027)),
    ],
)
def test_dates(question, expected):
    assert extract(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Quels concerts au Paul B à Massy en janvier ?", Period(date(2027, 1, 1), date(2027, 1, 31))),
        ("Un concert en novembre ?", Period(date(2026, 11, 1), date(2026, 11, 30))),
        ("Un concert en mai 2027 ?", Period(date(2027, 5, 1), date(2027, 5, 31))),
        ("Un festival au mois d'août ?", Period(date(2026, 8, 1), date(2026, 8, 31))),
        ("Un concert février 2027 ?", Period(date(2027, 2, 1), date(2027, 2, 28))),
    ],
)
def test_months(question, expected):
    assert extract(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Un concert à partir du 20 décembre ?", Period(date(2026, 12, 20), date.max)),
        ("Un spectacle à partir de demain ?", Period(date(2026, 12, 12), date.max)),
        ("Une exposition jusqu'au 20 décembre ?", Period(FRIDAY, date(2026, 12, 20))),
        ("Une exposition jusqu'à Noël ?", Period(FRIDAY, date(2026, 12, 25))),
        ("Un spectacle avant Noël ?", Period(FRIDAY, date(2026, 12, 24))),  # Noël exclu
        ("Un concert avant le 1er décembre ?", Period(date.min, date(2026, 11, 30))),  # passé : sans début
    ],
)
def test_open_periods(question, expected):
    assert extract(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "Un concert de jazz à Bièvres ?",
        "Une soirée pour observer les étoiles ?",
        "Un atelier pour comprendre comment fonctionne un appareil photo ?",
        "Il y a des concerts de Bob Marley ?",
        "Un spectacle à voir avant le dîner ?",  # « avant » sans date
        "Une visite le 31 février ?",  # date impossible
    ],
)
def test_question_without_period_gives_none(question):
    assert extract(question) is None


def test_normalize_removes_accents_and_spelling_variants():
    assert strip_accents("Été à Noël") == "Ete a Noel"
    assert normalize("Un  CONCERT ce Week End, après demain ?") == "un concert ce week-end, apres-demain ?"
    assert normalize("jusqu’à") == "jusqu'a"
