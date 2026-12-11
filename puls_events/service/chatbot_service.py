"""Service CHATBOT : répond à une question avec le RAG.

RAG = Retrieval-Augmented Generation, en trois étapes :

  1. Retrieval  : ``SearchService`` trouve les chunks les plus proches de la question ;
  2. Augmented  : on construit un prompt = consignes + chunks trouvés + question ;
  3. Generation : le LLM lit ce prompt et rédige la réponse finale.

Le LLM ne cherche rien lui-même : il lit les événements qu'on lui fournit,
garde ceux qui répondent vraiment à la question et rédige une réponse en
français.

``ask`` renvoie un ``ChatbotAnswer`` : le texte du LLM et la liste des
événements qu'il a reçus (les « sources »). Ce format structuré convient à la
ligne de commande comme à une API REST (conversion directe en JSON).

Dates : avant la recherche, un ``PeriodExtractor`` trouve la période
mentionnée dans la question (« ce week-end »…) ; la recherche ne garde que les
événements de cette période, et le prompt indique la date du jour.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import date

from langchain_core.language_models import BaseChatModel

from puls_events.model import AnswerSource, ChatbotAnswer, Period, SearchResult
from puls_events.model.period import french_date
from puls_events.period import PeriodExtractor
from puls_events.service.search_service import SearchService

PROMPT_TEMPLATE = """Tu es l'assistant de Puls-Events. Tu recommandes des événements culturels en Essonne.

Consignes :
1. Réponds UNIQUEMENT à partir des ÉVÉNEMENTS ci-dessous. N'invente aucun événement ni aucune information.
2. Ignore les événements qui ne correspondent pas au sujet de la question. N'écarte pas un événement à cause de
   ses dates : la recherche les a déjà choisis selon la période demandée.
3. Si aucun événement ne correspond, dis poliment que tu n'as rien trouvé.
4. Pour chaque événement proposé, indique son titre, ses dates, son lieu et son lien.
5. Réponds en français, de façon courte et claire.

Date du jour : {today}.
{period_line}
ÉVÉNEMENTS :
{context}

QUESTION :
{question}
"""

# Réponse renvoyée quand la recherche ne trouve rien (base vide, ou aucun
# événement pendant la période demandée) : inutile d'appeler le LLM dans ce cas.
NO_EVENT_ANSWER = "Je n'ai trouvé aucun événement correspondant à votre question."

logger = logging.getLogger(__name__)


class ChatbotService:
    """Répond à une question en s'appuyant sur les événements trouvés par la recherche."""

    def __init__(
        self,
        search_service: SearchService,
        chat_model: BaseChatModel,
        period_extractor: PeriodExtractor | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        """``period_extractor=None`` : pas de filtre par période.

        ``today`` est une fonction qui renvoie la date du jour : ``date.today``
        en temps normal, une date fixe dans les tests et l'évaluation.
        """
        self._search_service = search_service
        self._chat_model = chat_model
        self._period_extractor = period_extractor
        self._today = today

    def ask(self, question: str) -> ChatbotAnswer:
        """Cherche les événements liés à la question, puis demande au LLM de rédiger la réponse."""
        if not question.strip():
            raise ValueError("La question ne doit pas être vide")

        logger.info("Question reçue : %r", question)

        # 0. Période mentionnée dans la question (« ce week-end »…), si elle en mentionne une.
        today = self._today()
        period = None
        if self._period_extractor is not None:
            period = self._period_extractor.extract(question, today)

        # 1. Retrieval : les chunks les plus proches.
        search_results = self._search_service.search(question, period=period)
        if not search_results:
            logger.warning("Aucun chunk trouvé : réponse par défaut, sans appel au LLM")
            return ChatbotAnswer(answer=no_event_answer(period), sources=[], period=period)
        logger.info("%s chunks trouvés, envoi du prompt au LLM", len(search_results))

        # 2. Augmented : le prompt contient les consignes, la date, les chunks et la question.
        prompt = build_prompt(question, search_results, today, period)

        # 3. Generation : ``invoke`` renvoie un ``AIMessage`` dont ``content`` est le texte.
        start = time.perf_counter()
        response = self._chat_model.invoke(prompt)
        logger.info("Réponse du LLM reçue en %.1f s", time.perf_counter() - start)
        return ChatbotAnswer(answer=response.content, sources=build_sources(search_results), period=period)


def build_prompt(question: str, search_results: list[SearchResult], today: date, period: Period | None = None) -> str:
    """Remplit ``PROMPT_TEMPLATE`` avec la date du jour, la période, les événements trouvés et la question."""
    period_line = build_period_line(period)
    return PROMPT_TEMPLATE.format(
        today=french_date(today),
        period_line=period_line,
        context=build_context(search_results),
        question=question,
    )


def build_period_line(period: Period | None) -> str:
    period_line = ""
    if period is not None:
        period_line = (
            f"Période demandée : {period.describe()}. "
            "Les événements ci-dessous ont lieu, au moins en partie, pendant cette période.\n"
        )
    return period_line


def no_event_answer(period: Period | None) -> str:
    """Réponse fixe quand rien n'est trouvé ; elle précise la période s'il y en a une."""
    if period is None:
        return NO_EVENT_ANSWER
    return f"Je n'ai trouvé aucun événement correspondant à votre question pendant la période demandée ({period.describe()})."


def build_context(search_results: list[SearchResult]) -> str:
    """Met les chunks trouvés bout à bout, numérotés, séparés par une ligne ``---``.

    Le texte d'un chunk contient déjà le titre, les dates et le lieu (voir
    ``RecursiveTextChunker``). Le lien de l'événement est dans les
    métadonnées : on l'ajoute pour que le LLM puisse le citer.
    """
    blocks = []
    for number, result in enumerate(search_results, start=1):
        block = f"Événement {number} :\n{result.chunk.text}"
        url = result.chunk.metadata.get("url")
        if url:
            block += f"\nLien : {url}"
        blocks.append(block)
    return "\n---\n".join(blocks)


def build_sources(search_results: list[SearchResult]) -> list[AnswerSource]:
    """Une source par événement, dans l'ordre de la recherche.

    Un long événement est découpé en plusieurs chunks : s'il en ressort
    plusieurs, seul le premier (le plus proche de la question) est gardé.
    """
    sources = []
    seen_event_uids = set()
    for result in search_results:
        if result.chunk.event_uid in seen_event_uids:
            continue
        seen_event_uids.add(result.chunk.event_uid)
        sources.append(AnswerSource.from_search_result(result))
    return sources
