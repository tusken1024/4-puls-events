"""Implémentation de ``PeriodExtractor`` avec un LLM (le même que celui du chatbot).

Le LLM reçoit la date du jour, un calendrier des jours qui viennent, les
périodes usuelles déjà calculées (« ce week-end », « la semaine prochaine »…)
et la question ; il répond par un JSON ``{"start": "AAAA-MM-JJ", "end": "AAAA-MM-JJ"}``.
Une borne peut manquer : « avant Noël » commence aujourd'hui, « à partir du
20 décembre » n'a pas de fin (``date.max``).

Les périodes usuelles sont calculées par le code : un LLM de 7 milliards de
paramètres se trompe souvent dans ces calculs (« la semaine prochaine »
comprise du 18 au 24 décembre au lieu du 14 au 20). Le LLM garde le rôle de
comprendre la question et traite seul les autres formulations
(« il y a un mois », « en juillet », « le 20 décembre »…).
Une réponse illisible est traitée comme « aucune période » : la recherche se
fait alors sans filtre, comme avant.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date, timedelta

from langchain_core.language_models import BaseChatModel

from puls_events.model import Period
from puls_events.model.period import french_date
from puls_events.period.period_extractor import PeriodExtractor
from puls_events.period.usual_periods import reference_periods

CALENDAR_DAYS = 14  # jours listés dans le prompt, pour éviter au LLM les calculs de dates

PROMPT_TEMPLATE = """Tu extrais la période de dates mentionnée dans une question sur des événements culturels.

Aujourd'hui : {today}.

Calendrier des prochains jours :
{calendar}

Réponds UNIQUEMENT par un objet JSON, sans aucun autre texte :
- si la question mentionne une période : {{"start": "AAAA-MM-JJ", "end": "AAAA-MM-JJ"}} (bornes incluses) ;
- si la période n'a pas de fin (« à partir du 20 décembre ») : {{"start": "AAAA-MM-JJ", "end": null}} ;
- si la période n'a pas de début (« avant Noël », « jusqu'au 20 décembre ») : {{"start": null, "end": "AAAA-MM-JJ"}} ;
- si la question ne mentionne aucune date : {{"start": null, "end": null}}.

Périodes usuelles, déjà calculées (à reprendre telles quelles) :
{reference_periods}

Autres repères :
- « il y a un mois », « il y a deux semaines » : la période passée correspondante ;
- une date précise (« le 20 décembre ») : ce jour-là.

Question : {question}
"""

logger = logging.getLogger(__name__)


class LlmPeriodExtractor(PeriodExtractor):
    """Demande au LLM la période mentionnée dans la question."""

    def __init__(self, chat_model: BaseChatModel) -> None:
        self._chat_model = chat_model

    def extract(self, question: str, today: date) -> Period | None:
        prompt = build_prompt(question, today)
        response = self._chat_model.invoke(prompt)
        period = parse_period(response.content, today)
        if period is None:
            logger.info("Aucune période dans la question")
        else:
            logger.info("Période comprise : %s", period.describe())
        return period


def build_prompt(question: str, today: date) -> str:
    reference_lines = []
    for expression, period in reference_periods(today).items():
        reference_lines.append(
            f'- « {expression} » : {{"start": "{period.start.isoformat()}", "end": "{period.end.isoformat()}"}}'
        )
    calendar_lines = []
    for offset in range(CALENDAR_DAYS):
        day = today + timedelta(days=offset)
        line = f"- {french_date(day)} = {day.isoformat()}"
        if day.weekday() >= 5:  # 5 = samedi, 6 = dimanche
            line += " (week-end)"
        calendar_lines.append(line)
    return PROMPT_TEMPLATE.format(
        today=f"{french_date(today)} ({today.isoformat()})",
        calendar="\n".join(calendar_lines),
        reference_periods="\n".join(reference_lines),
        question=question,
    )


def parse_period(text: str, today: date) -> Period | None:
    """Lit le JSON de la réponse du LLM ; ``None`` si pas de période ou réponse illisible.

    Début absent : aujourd'hui (on cherche une sortie à venir) ; fin absente : ``date.max``.
    """
    # Le LLM entoure parfois le JSON de texte ou de ```json … ``` : on prend le premier {…}.
    # re.DOTALL : « . » accepte aussi les retours à la ligne.
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match is None:
        logger.warning("Réponse du LLM sans JSON : %r", text)
        return None
    try:
        data = json.loads(match.group())
        start_text = data.get("start")
        end_text = data.get("end")
        if not start_text and not end_text:
            return None
        start = date.fromisoformat(start_text) if start_text else today
        end = date.fromisoformat(end_text) if end_text else date.max
    except (ValueError, TypeError, AttributeError):
        # ValueError : JSON ou date invalide (json.JSONDecodeError en hérite) ;
        # TypeError / AttributeError : JSON qui n'est pas un objet, ou dates qui ne sont pas des textes.
        logger.warning("Réponse du LLM illisible : %r", text)
        return None
    if start > end:
        start, end = end, start
    return Period(start=start, end=end)
