"""Service CHATBOT : répond à une question avec le RAG.

RAG = Retrieval-Augmented Generation, en trois étapes :

  1. Retrieval  : ``SearchService`` trouve les chunks les plus proches de la question ;
  2. Augmented  : on construit un prompt = consignes + chunks trouvés + question ;
  3. Generation : le LLM lit ce prompt et rédige la réponse finale.

Le LLM ne cherche rien lui-même : il lit les événements qu'on lui fournit,
garde ceux qui répondent vraiment à la question et rédige une réponse en
français. Les consignes lui interdisent d'inventer des événements.

``ask`` renvoie un ``ChatbotAnswer`` : le texte du LLM et la liste des
événements qu'il a reçus (les « sources »). Ce format structuré convient à la
ligne de commande comme à une future API REST (conversion directe en JSON).

Volontairement simple pour l'instant :
  - pas d'historique de conversation : chaque question est traitée seule ;
  - pas de gestion de date : le LLM ne connaît pas la date du jour.
"""

from __future__ import annotations

import logging
import time

from langchain_core.language_models import BaseChatModel

from puls_events.model import AnswerSource, ChatbotAnswer, SearchResult
from puls_events.service.search_service import SearchService

PROMPT_TEMPLATE = """Tu es l'assistant de Puls-Events. Tu recommandes des événements culturels en Essonne.

Consignes :
1. Réponds UNIQUEMENT à partir des ÉVÉNEMENTS ci-dessous. N'invente aucun événement ni aucune information.
2. Ignore les événements qui ne correspondent pas à la question.
3. Si aucun événement ne correspond, dis poliment que tu n'as rien trouvé.
4. Pour chaque événement proposé, indique son titre, ses dates, son lieu et son lien.
5. Réponds en français, de façon courte et claire.

ÉVÉNEMENTS :
{context}

QUESTION :
{question}
"""

# Réponse renvoyée quand la recherche ne trouve rien (base vide) : inutile
# d'appeler le LLM dans ce cas.
NO_EVENT_ANSWER = "Je n'ai trouvé aucun événement correspondant à votre question."

# Un logger par module, nommé d'après le module (``__name__``), par exemple
# « puls_events.service.chatbot_service » : il apparaît dans chaque ligne de log.
logger = logging.getLogger(__name__)


class ChatbotService:
    """Répond à une question en s'appuyant sur les événements trouvés par la recherche."""

    def __init__(self, search_service: SearchService, chat_model: BaseChatModel) -> None:
        self._search_service = search_service
        self._chat_model = chat_model

    def ask(self, question: str) -> ChatbotAnswer:
        """Cherche les événements liés à la question, puis demande au LLM de rédiger la réponse."""
        if not question.strip():
            raise ValueError("La question ne doit pas être vide")

        # %r affiche la question entre guillemets, pratique pour voir les espaces.
        logger.info("Question reçue : %r", question)

        # 1. Retrieval : les chunks les plus proches de la question.
        search_results = self._search_service.search(question)
        if not search_results:
            logger.warning("Aucun chunk trouvé (base vide ?) : réponse par défaut, sans appel au LLM")
            return ChatbotAnswer(answer=NO_EVENT_ANSWER, sources=[])
        logger.info("%s chunks trouvés, envoi du prompt au LLM", len(search_results))

        # 2. Augmented : le prompt contient les consignes, les chunks et la question.
        prompt = build_prompt(question, search_results)

        # 3. Generation : ``invoke`` accepte un simple texte (LangChain le
        # transforme en message « humain ») et renvoie un ``AIMessage``, dont
        # ``content`` est le texte rédigé par le LLM.
        start = time.perf_counter()
        response = self._chat_model.invoke(prompt)
        logger.info("Réponse du LLM reçue en %.1f s", time.perf_counter() - start)
        return ChatbotAnswer(answer=response.content, sources=build_sources(search_results))


def build_prompt(question: str, search_results: list[SearchResult]) -> str:
    """Remplit ``PROMPT_TEMPLATE`` avec les événements trouvés et la question."""
    context = build_context(search_results)
    return PROMPT_TEMPLATE.format(context=context, question=question)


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
