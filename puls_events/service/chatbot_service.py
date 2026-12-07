"""Service CHATBOT : question → recherche dans la base vectorielle → réponse du LLM.

C'est le RAG complet (Retrieval-Augmented Generation) :
  1. Retrieval  : ``SearchService`` retrouve les chunks d'événements les plus
     proches de la question (FAISS ou PostgreSQL). On écarte ensuite, dans le
     code, les événements déjà terminés et les doublons : un petit LLM compare
     mal les dates, il vaut mieux ne pas lui laisser ce travail ;
  2. Augmented  : ces chunks sont insérés dans le prompt, comme « contexte » ;
  3. Generation : le LLM (Mistral ou Ollama) rédige une réponse en s'appuyant
     UNIQUEMENT sur ce contexte, ce qui limite les inventions (hallucinations).

LangChain orchestre l'étape 2 → 3 avec une *chaîne* :
``prompt | modèle de chat | analyseur de sortie`` (voir ``__init__``).

Pas d'historique de conversation : chaque question est traitée seule.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from puls_events.model import SearchResult
from puls_events.service.search_service import SearchService

DEFAULT_TOP_K = 5  # nombre d'événements donnés au LLM comme contexte
# La plupart des événements indexés sont passés : on demande à la base 10 fois
# plus de chunks que nécessaire, pour en garder k après le filtrage.
CANDIDATES_FACTOR = 10

NO_RESULT_ANSWER = "Je n'ai trouvé aucun événement dans la base. Lancez d'abord l'indexation."
NO_UPCOMING_ANSWER = "Je n'ai trouvé aucun événement à venir qui corresponde à votre demande."

# Message « système » : les consignes permanentes données au LLM.
# Les mots entre accolades ({today}) sont remplacés à chaque question.
SYSTEM_PROMPT = """Tu es l'assistant de Puls Events, qui recommande des événements culturels.

Règles :
- Réponds en français, de façon claire et naturelle.
- Appuie-toi UNIQUEMENT sur les événements fournis dans le contexte. N'invente
  jamais d'événement, de date, de lieu ni de prix.
- Nous sommes le {today}. Utilise la « Période » de chaque événement pour
  répondre aux questions de date (« ce week-end », « en janvier »…).
- Pour chaque événement recommandé, indique son titre, ses dates, son lieu et
  son lien.
- Si aucun événement du contexte ne correspond à la demande, dis-le simplement.
"""

# Message « humain » : la question, précédée des événements trouvés.
HUMAN_PROMPT = """Événements trouvés dans la base :

{context}

Question : {question}"""

# Noms des jours en français (date.weekday() : 0 = lundi … 6 = dimanche).
FRENCH_DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


@dataclass(frozen=True)
class ChatbotAnswer:
    """Réponse du chatbot : le texte rédigé par le LLM et les sources utilisées."""

    answer: str
    sources: list[SearchResult]


class ChatbotService:
    """Répond à une question en recommandant des événements de la base."""

    def __init__(
        self,
        search_service: SearchService,
        chat_model: BaseChatModel,
        # Date fixe (tests, évaluation) ; None = la vraie date du jour.
        today: date | None = None,
    ) -> None:
        self._search_service = search_service
        self._fixed_today = today

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", HUMAN_PROMPT),
            ]
        )

        # Fonctionnalité avancée : une CHAÎNE LangChain (LCEL).
        # L'opérateur ``|`` relie des étapes : la sortie de l'une devient
        # l'entrée de la suivante, comme un « pipe » en ligne de commande.
        #   1. prompt            : dict {today, context, question} → messages
        #   2. chat_model        : messages → message de réponse du LLM
        #   3. StrOutputParser() : message de réponse → simple texte (str)
        # Rien n'est exécuté ici : la chaîne est seulement construite. Elle
        # s'exécute à chaque appel de ``self._chain.invoke(...)`` dans ``ask``.
        self._chain = prompt | chat_model | StrOutputParser()

    def ask(self, question: str, k: int = DEFAULT_TOP_K) -> ChatbotAnswer:
        """Recherche les événements proches de la question, puis fait rédiger la réponse."""
        if self._fixed_today is not None:
            today = self._fixed_today
        else:
            today = date.today()

        # 1. Retrieval (lève ValueError si la question est vide)
        candidates = self._search_service.search(question, k * CANDIDATES_FACTOR)
        if not candidates:
            # Base vide : inutile d'appeler le LLM.
            return ChatbotAnswer(answer=NO_RESULT_ANSWER, sources=[])

        results = keep_upcoming_events(candidates, today, k)
        if not results:
            return ChatbotAnswer(answer=NO_UPCOMING_ANSWER, sources=[])

        # 2 et 3. Augmented + Generation
        answer = self._chain.invoke(
            {
                "today": format_french_date(today),
                "context": build_context(results),
                "question": question,
            }
        )
        return ChatbotAnswer(answer=answer, sources=results)


def keep_upcoming_events(results: list[SearchResult], today: date, k: int) -> list[SearchResult]:
    """Garde au plus ``k`` résultats : événements pas encore terminés, un chunk par événement.

    Les résultats arrivent du plus proche au plus lointain : on garde donc les
    k premiers qui passent les filtres. Un événement sans date est conservé.
    """
    today_iso = today.isoformat()  # "2026-12-07"
    seen_event_uids = set()
    kept = []
    for result in results:
        metadata = result.chunk.metadata

        # Les dates ISO "AAAA-MM-JJ" se comparent correctement comme des textes.
        last_day = _iso_day(metadata.get("lastdate_end"))
        if last_day is not None and last_day < today_iso:
            continue  # événement terminé : on passe au résultat suivant

        if result.chunk.event_uid in seen_event_uids:
            continue  # autre chunk d'un événement déjà retenu
        seen_event_uids.add(result.chunk.event_uid)

        kept.append(result)
        if len(kept) == k:
            break  # on en a assez : on sort de la boucle
    return kept


def build_context(results: list[SearchResult]) -> str:
    """Met les chunks trouvés sous forme de texte numéroté, pour le prompt.

    Le texte d'un chunk contient déjà titre, dates, lieu, public… (voir
    ``RecursiveTextChunker``). On ajoute depuis les métadonnées :
      - les dates complètes (``2026-06-21``) : le texte dit seulement
        « Dimanche 21 juin », sans l'année, et le LLM ne peut alors pas savoir
        si l'événement est passé ;
      - le lien vers la fiche de l'événement.
    """
    blocks = []
    for number, result in enumerate(results, start=1):  # number = 1, 2, 3…
        metadata = result.chunk.metadata
        block = f"[{number}]\n{result.chunk.text}"

        first_day = _iso_day(metadata.get("firstdate_begin"))
        last_day = _iso_day(metadata.get("lastdate_end"))
        if first_day and last_day:
            block += f"\nPériode : du {first_day} au {last_day}"

        url = metadata.get("url")
        if url:
            block += f"\nLien : {url}"
        blocks.append(block)
    # Une ligne vide entre deux événements.
    return "\n\n".join(blocks)


def _iso_day(iso_datetime: str | None) -> str | None:
    """``"2026-06-21T14:00:00+00:00"`` → ``"2026-06-21"`` (les 10 premiers caractères)."""
    if not iso_datetime:
        return None
    return iso_datetime[:10]


def format_french_date(day: date) -> str:
    """``date(2026, 12, 7)`` → ``"lundi 07/12/2026"``.

    Le jour de la semaine aide le LLM à comprendre « ce week-end » ou « demain ».
    """
    day_name = FRENCH_DAYS[day.weekday()]
    return f"{day_name} {day.strftime('%d/%m/%Y')}"
