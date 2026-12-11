"""Compare les deux extracteurs de période (règles et LLM) sur les mêmes questions.

    uv run python tests/period/compare_period_extractors.py

La date du jour est fixée au vendredi 11 décembre 2026 : les résultats sont
reproductibles. Le LLM est celui du ``.env`` (Ollama ``qwen2.5:7b`` par défaut) ;
s'il ne répond pas, seules les règles sont évaluées.

Une réponse est juste si la période est exactement celle attendue ; pour les
durées approximatives (« il y a un mois »), il suffit qu'elle contienne le jour
visé et dure au plus un mois.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from datetime import date

from puls_events.config import Settings, create_chat_model
from puls_events.model import Period
from puls_events.period import LlmPeriodExtractor, PeriodExtractor, RuleBasedPeriodExtractor

TODAY = date(2026, 12, 11)  # vendredi


def day(month: int, day_number: int, year: int = 2026) -> Period:
    return Period(date(year, month, day_number), date(year, month, day_number))


@dataclass(frozen=True)
class Case:
    question: str
    expected: Period | None
    around: date | None = None  # durée approximative : jour que la période doit contenir


CASES = [
    # jours autour d'aujourd'hui
    Case("Un spectacle ce soir ?", day(12, 11)),
    Case("Une sortie en famille demain ?", day(12, 12)),
    Case("Un concert après-demain ?", day(12, 13)),
    Case("Il y avait quoi hier à Massy ?", day(12, 10)),
    Case("Une exposition avant-hier ?", day(12, 9)),
    # week-ends, semaines, mois
    Case("Un concert de jazz ce week-end ?", Period(date(2026, 12, 12), date(2026, 12, 13))),
    Case("Un spectacle le week-end prochain ?", Period(date(2026, 12, 19), date(2026, 12, 20))),
    Case("Un concert le week-end dernier ?", Period(date(2026, 12, 5), date(2026, 12, 6))),
    Case("Un atelier cette semaine ?", Period(date(2026, 12, 11), date(2026, 12, 13))),
    Case("Une randonnée la semaine prochaine ?", Period(date(2026, 12, 14), date(2026, 12, 20))),
    Case("Un spectacle la semaine dernière ?", Period(date(2026, 11, 30), date(2026, 12, 6))),
    Case("Un festival le mois prochain ?", Period(date(2027, 1, 1), date(2027, 1, 31))),
    Case("Une exposition le mois dernier ?", Period(date(2026, 11, 1), date(2026, 11, 30))),
    # durées relatives
    Case("Un concert dans 5 jours ?", day(12, 16)),
    Case("Une sortie il y a trois jours ?", day(12, 8)),
    Case("Un spectacle dans 2 semaines ?", None, around=date(2026, 12, 25)),
    Case("Du jazz il y a 3 semaines ?", None, around=date(2026, 11, 20)),
    Case("Il y avait un cirque il y a un mois ?", None, around=date(2026, 11, 11)),
    Case("Un festival dans deux mois ?", None, around=date(2027, 2, 11)),
    Case("Des sorties dans les 3 prochains jours ?", Period(date(2026, 12, 11), date(2026, 12, 14))),
    # jours de la semaine
    Case("Un concert samedi ?", day(12, 12)),
    Case("Un atelier mercredi prochain ?", day(12, 16)),
    Case("Un concert samedi dernier ?", day(12, 5)),
    # dates et mois
    Case("Un concert le 20 décembre ?", day(12, 20)),
    Case("Un spectacle le 1er janvier ?", day(1, 1, 2027)),
    Case("Un marché du 12 au 14 décembre ?", Period(date(2026, 12, 12), date(2026, 12, 14))),
    Case("Quels concerts au Paul B à Massy en janvier ?", Period(date(2027, 1, 1), date(2027, 1, 31))),
    Case("Un concert en novembre ?", Period(date(2026, 11, 1), date(2026, 11, 30))),
    Case("Un concert en mai 2027 ?", Period(date(2027, 5, 1), date(2027, 5, 31))),
    Case("Que faire à Noël ?", day(12, 25)),
    # périodes ouvertes
    Case("Un concert à partir du 20 décembre ?", Period(date(2026, 12, 20), date.max)),
    Case("Une exposition jusqu'au 20 décembre ?", Period(TODAY, date(2026, 12, 20))),
    Case("Un spectacle avant Noël ?", Period(TODAY, date(2026, 12, 24))),
    # formulations libres, hors des règles
    Case("Un concert le week-end du 19 décembre ?", Period(date(2026, 12, 19), date(2026, 12, 20))),
    Case("Un concert la semaine du 14 décembre ?", Period(date(2026, 12, 14), date(2026, 12, 20))),
    Case("Une sortie pour le réveillon ?", day(12, 31)),
    Case("Un spectacle d'ici la fin du mois ?", Period(TODAY, date(2026, 12, 31))),
    # sans date
    Case("Un concert de jazz à Bièvres ?", None),
    Case("Une soirée pour observer les étoiles ?", None),
    Case("Il y a des concerts de Bob Marley ?", None),
    Case("Un spectacle à voir avant le dîner ?", None),
]


def is_right(case: Case, period: Period | None) -> bool:
    if case.around is None:
        return period == case.expected
    return period is not None and period.start <= case.around <= period.end and (period.end - period.start).days <= 31


def short(period: Period | None) -> str:
    if period is None:
        return "aucune"
    end = "…" if period.end == date.max else period.end.strftime("%d/%m/%y")
    return f"{period.start.strftime('%d/%m/%y')} → {end}"


def run(extractor: PeriodExtractor) -> tuple[list[Period | None], float]:
    """Les périodes trouvées, et la durée moyenne par question en secondes."""
    periods = []
    start = time.perf_counter()
    for case in CASES:
        periods.append(extractor.extract(case.question, TODAY))
    return periods, (time.perf_counter() - start) / len(CASES)


def main() -> int:
    extractors: dict[str, PeriodExtractor] = {"règles": RuleBasedPeriodExtractor()}
    llm = LlmPeriodExtractor(create_chat_model(Settings.from_env()))
    try:
        llm.extract("Un concert demain ?", TODAY)  # vérifie que le LLM répond (et le charge en mémoire)
        extractors["LLM"] = llm
    except Exception as error:  # Ollama arrêté, clé absente… : on compare sans le LLM
        print(f"LLM indisponible ({error}) : règles seules.\n")

    results = {name: run(extractor) for name, extractor in extractors.items()}

    for index, case in enumerate(CASES):
        line = f"« {case.question} »"
        for name, (periods, _) in results.items():
            mark = "✅" if is_right(case, periods[index]) else "❌"
            line += f"\n    {mark} {name:<7} {short(periods[index])}"
        print(line)

    print()
    for name, (periods, seconds) in results.items():
        right = sum(is_right(case, period) for case, period in zip(CASES, periods))
        print(f"{name:<7} : {right}/{len(CASES)} justes, {seconds * 1000:.1f} ms par question")
    return 0


if __name__ == "__main__":
    sys.exit(main())
