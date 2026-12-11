"""Implémentation de ``PeriodExtractor`` par règles : du code seul, sans LLM.

Expressions reconnues, par exemple le vendredi 11 décembre 2026 :
  « ce soir », « demain », « hier », « après-demain »       → ce jour-là
  « ce week-end », « le week-end prochain / dernier »      → samedi et dimanche
  « cette semaine », « la semaine prochaine / dernière »   → la semaine
  « ce mois-ci », « le mois prochain / dernier »           → le mois
  « dans 5 jours », « il y a 3 semaines », « il y a un mois »
  « les 3 prochains jours »
  « samedi », « mercredi prochain », « samedi dernier »
  « le 20 décembre », « du 12 au 14 décembre », « le 20/12 »
  « en janvier », « en mai 2027 », « à Noël », « au nouvel an »
  « à partir du 20 décembre », « jusqu'au 20 décembre », « avant Noël »

Les règles sont essayées dans l'ordre : la première qui reconnaît une
expression donne la période. Sans expression reconnue : ``None``, la recherche
se fait sans filtre.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from datetime import date, timedelta

from puls_events.model import Period
from puls_events.model.period import DAYS, MONTHS
from puls_events.period.period_extractor import PeriodExtractor
from puls_events.period.usual_periods import (
    add_months,
    month_period,
    nearest_month,
    reference_periods,
    upcoming_saturday,
    week_period,
)

logger = logging.getLogger(__name__)


def strip_accents(text: str) -> str:
    """``"décembre"`` → ``"decembre"``.

    La forme NFD sépare chaque lettre de son accent (« é » → « e » + « ´ ») ;
    les accents ont la catégorie Unicode « Mn », on les retire.
    """
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def normalize(question: str) -> str:
    """Minuscules, sans accents ni variantes d'écriture : les règles n'ont qu'une forme à reconnaître."""
    text = strip_accents(question.lower())
    text = text.replace("’", "'")
    text = re.sub(r"week[ -]?end", "week-end", text)  # « weekend », « week end »
    text = re.sub(r"\b(apres|avant)[ -](demain|hier)\b", r"\1-\2", text)  # « après demain »
    text = re.sub(r"\s+", " ", text)
    return text


NUMBERS = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6,
    "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "quinze": 15,
}
MONTH_NAMES = [strip_accents(month) for month in MONTHS]  # « fevrier », « aout », « decembre »

# Morceaux d'expressions régulières ; chaque groupe entre parenthèses est lu par match.group(n).
NUMBER = r"(\d+|" + "|".join(NUMBERS) + r")"
MONTH = "(" + "|".join(MONTH_NAMES) + ")"
WEEKDAY = "(" + "|".join(DAYS) + ")"
DAY = r"(\d{1,2})(?:er)?"  # « 1er », « 20 » ; (?:…) : groupe non lu
YEAR = r"(?: (\d{4}))?"  # année facultative

# Expressions fixes → clé de reference_periods. Les plus longues d'abord :
# « après-demain » avant « demain », « week-end dernier » avant « week-end ».
FIXED_EXPRESSIONS = [
    (r"\bapres-demain\b", "après-demain"),
    (r"\bavant-hier\b", "avant-hier"),
    (r"\bdemain\b", "demain"),
    (r"\bhier\b", "hier"),
    (r"\b(aujourd'hui|ce soir|ce matin|cet apres-midi|ce midi)\b", "aujourd'hui, ce soir"),
    (r"\b(week-end dernier|dernier week-end|week-end passe)\b", "le week-end dernier"),
    (r"\b(week-end prochain|prochain week-end)\b", "le week-end prochain"),
    (r"\bweek-end\b", "ce week-end"),
    (r"\b(semaine prochaine|prochaine semaine)\b", "la semaine prochaine"),
    (r"\b(semaine derniere|derniere semaine|semaine passee)\b", "la semaine dernière"),
    (r"\bcette semaine\b", "cette semaine"),
    (r"\b(mois prochain|prochain mois)\b", "le mois prochain"),
    (r"\b(mois dernier|dernier mois|mois passe)\b", "le mois dernier"),
    (r"\bce mois\b", "ce mois-ci"),
]

# Fêtes à date fixe : (expression, mois, jour).
HOLIDAYS = [
    (r"\bnoel\b", 12, 25),
    (r"\b(nouvel an|jour de l'an)\b", 1, 1),
]


class RuleBasedPeriodExtractor(PeriodExtractor):
    """Reconnaît les expressions de dates françaises courantes, sans LLM."""

    def extract(self, question: str, today: date) -> Period | None:
        text = normalize(question)
        period = open_period(text, today) or closed_period(text, today)
        if period is None:
            logger.info("Aucune période dans la question")
        else:
            logger.info("Période comprise : %s", period.describe())
        return period


def closed_period(text: str, today: date) -> Period | None:
    """Essaie les règles dans l'ordre ; la plus précise d'abord (« le samedi 12 décembre » est un jour)."""
    rules = [date_range, day_of_month, numeric_date, relative_offset, next_days, holiday,
             fixed_expression, weekday, month_name]
    for rule in rules:
        period = rule(text, today)
        if period is not None:
            return period
    return None


def open_period(text: str, today: date) -> Period | None:
    """« à partir du 20 décembre » : sans fin ; « jusqu'au 20 », « avant Noël » : à partir d'aujourd'hui.

    « avant le 1er décembre », si cette date est passée : sans début (``date.min``).
    """
    match = re.search(r"\ba partir d(?:u|e|')(.*)", text)
    if match:
        period = closed_period(match.group(1), today)
        if period is not None:
            return Period(period.start, date.max)

    match = re.search(r"\b(jusqu'(?:au|a)|avant) (.*)", text)
    if match:
        period = closed_period(match.group(2), today)
        if period is not None:
            if match.group(1) == "avant":
                end = period.start - timedelta(days=1)  # « avant Noël » : jusqu'au 24
            else:
                end = period.end
            if end >= today:
                return Period(today, end)
            return Period(date.min, end)
    return None


def date_range(text: str, today: date) -> Period | None:
    """« du 12 au 14 décembre », « entre le 12 et le 14 décembre 2026 »."""
    pattern = r"\b(?:du|entre le) " + DAY + "(?: " + MONTH + ")? (?:au|et le) " + DAY + " " + MONTH + YEAR
    match = re.search(pattern, text)
    if match is None:
        return None
    first_day, first_month, last_day, last_month, year = match.groups()
    end = make_date(today, int(last_day), MONTH_NAMES.index(last_month) + 1, year)
    start_month = MONTH_NAMES.index(first_month) + 1 if first_month else MONTH_NAMES.index(last_month) + 1
    if end is None:
        return None
    start = make_date(today, int(first_day), start_month, str(end.year))
    if start is not None and start > end:  # « du 28 décembre au 3 janvier » : le début est l'année d'avant
        start = make_date(today, int(first_day), start_month, str(end.year - 1))
    if start is None:
        return None
    return Period(start, end)


def day_of_month(text: str, today: date) -> Period | None:
    """« le 20 décembre », « le 1er janvier 2027 »."""
    match = re.search(r"\b" + DAY + " " + MONTH + YEAR, text)
    if match is None:
        return None
    day = make_date(today, int(match.group(1)), MONTH_NAMES.index(match.group(2)) + 1, match.group(3))
    return Period(day, day) if day else None


def numeric_date(text: str, today: date) -> Period | None:
    """« le 20/12 », « le 20/12/2026 »."""
    match = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b", text)
    if match is None:
        return None
    day = make_date(today, int(match.group(1)), int(match.group(2)), match.group(3))
    return Period(day, day) if day else None


def make_date(today: date, day: int, month: int, year: str | None) -> date | None:
    """La date demandée ; sans année, celle du mois le plus proche. ``None`` si elle n'existe pas (31 février)."""
    if not 1 <= month <= 12:
        return None
    year_number = int(year) if year else nearest_month(today, month).start.year
    try:
        return date(year_number, month, day)
    except ValueError:
        return None


def relative_offset(text: str, today: date) -> Period | None:
    """« dans 5 jours » → ce jour ; « il y a 3 semaines » → cette semaine ; « il y a un mois » → ce mois."""
    match = re.search(r"\b(dans|il y a) " + NUMBER + r" (jours?|semaines?|mois)\b", text)
    if match is None:
        return None
    count = to_number(match.group(2))
    if match.group(1) == "il y a":
        count = -count
    unit = match.group(3)
    if unit.startswith("jour"):
        day = today + timedelta(days=count)
        return Period(day, day)
    if unit.startswith("semaine"):
        return week_period(today + timedelta(weeks=count))
    year, month = add_months(today.year, today.month, count)
    return month_period(year, month)


def next_days(text: str, today: date) -> Period | None:
    """« les 3 prochains jours », « les deux prochaines semaines » : d'aujourd'hui à la fin du délai."""
    match = re.search(r"\b" + NUMBER + r" (prochains jours|prochaines semaines)\b", text)
    if match is None:
        return None
    count = to_number(match.group(1))
    if match.group(2) == "prochains jours":
        return Period(today, today + timedelta(days=count))
    return Period(today, today + timedelta(weeks=count))


def to_number(word: str) -> int:
    """``"3"`` ou ``"trois"`` → 3."""
    if word.isdigit():
        return int(word)
    return NUMBERS[word]


def holiday(text: str, today: date) -> Period | None:
    for pattern, month, day in HOLIDAYS:
        if re.search(pattern, text):
            holiday_date = make_date(today, day, month, None)
            return Period(holiday_date, holiday_date)
    return None


def fixed_expression(text: str, today: date) -> Period | None:
    saturday = upcoming_saturday(today)
    periods = reference_periods(today)  # celles données aussi au LLM, plus quatre autres :
    periods["après-demain"] = Period(today + timedelta(days=2), today + timedelta(days=2))
    periods["hier"] = Period(today - timedelta(days=1), today - timedelta(days=1))
    periods["avant-hier"] = Period(today - timedelta(days=2), today - timedelta(days=2))
    periods["le week-end prochain"] = Period(saturday + timedelta(days=7), saturday + timedelta(days=8))
    for pattern, expression in FIXED_EXPRESSIONS:
        if re.search(pattern, text):
            return periods[expression]
    return None


def weekday(text: str, today: date) -> Period | None:
    """« samedi » : le prochain (aujourd'hui compris) ; « samedi prochain » : après aujourd'hui ;
    « samedi dernier » : avant aujourd'hui."""
    match = re.search(r"\b" + WEEKDAY + r"( prochain| dernier)?\b", text)
    if match is None:
        return None
    wanted = DAYS.index(match.group(1))  # 0 = lundi … 6 = dimanche
    qualifier = match.group(2)
    if qualifier == " dernier":
        days_back = (today.weekday() - wanted) % 7 or 7  # « or 7 » : 0 devient 7 (la semaine d'avant)
        day = today - timedelta(days=days_back)
    else:
        days_ahead = (wanted - today.weekday()) % 7
        if qualifier == " prochain" and days_ahead == 0:
            days_ahead = 7
        day = today + timedelta(days=days_ahead)
    return Period(day, day)


def month_name(text: str, today: date) -> Period | None:
    """« en janvier » (le plus proche), « au mois de mai », « janvier 2027 »."""
    match = re.search(r"\b(?:en|mois de|mois d') ?" + MONTH + YEAR, text)
    if match is None:
        match = re.search(r"\b" + MONTH + r" (\d{4})\b", text)
    if match is None:
        return None
    month = MONTH_NAMES.index(match.group(1)) + 1
    if match.group(2):
        return month_period(int(match.group(2)), month)
    return nearest_month(today, month)
