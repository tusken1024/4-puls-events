"""Service d'ÉVALUATION : pose les questions annotées au chatbot, puis fait noter les réponses par Ragas.

Deux étapes :
  1. collecte : pour chaque question, le chatbot répond comme pour un
     utilisateur, et on garde les passages (chunks) que la recherche lui a
     fournis : les « contextes » ;
  2. notation : Ragas fait juger chaque ensemble (question, contextes,
     réponse, réponse attendue) par un LLM « juge ».

Métriques Ragas, entre 0 et 1 (plus c'est haut, mieux c'est) :
  - faithfulness      : la réponse n'affirme rien qui ne soit dans les
                        contextes (le chatbot n'invente pas) ;
  - answer_relevancy  : la réponse traite bien la question posée ;
  - context_precision : les passages utiles sont en tête des résultats de
                        la recherche ;
  - context_recall    : les passages trouvés contiennent les informations de
                        la réponse attendue.

Métrique calculée ici, sans LLM :
  - retrieval_recall  : part des événements attendus que la recherche a
                        retrouvés (vide quand aucun événement n'est attendu).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import date

import pandas
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

from puls_events import config
from puls_events.embedding import Embedder
from puls_events.service import ChatbotService, SearchService
from tests.evaluation.evaluation_case import EvaluationCase

# Colonnes des métriques dans le tableau de résultats (noms donnés par Ragas,
# plus la métrique maison).
METRIC_COLUMNS = [
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall",
    "retrieval_recall",
]


@dataclass(frozen=True)
class CollectedAnswer:
    """Ce que le chatbot a produit pour une question, prêt à être noté."""

    case: EvaluationCase
    response: str  # texte rédigé par le LLM du chatbot
    contexts: list[str]  # textes des chunks trouvés par la recherche
    retrieved_event_uids: list[str]  # événements sources de la réponse


class EmbedderForRagas(Embeddings):
    """Présente notre ``Embedder`` sous la forme attendue par Ragas.

    Ragas sait utiliser un modèle d'embedding LangChain (classe
    ``Embeddings``) : il suffit de fournir ``embed_documents`` et
    ``embed_query``, qui délèguent ici à notre embedder.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.embed_query(text)


def retrieval_recall(expected_event_uids: tuple[str, ...], retrieved_event_uids: list[str]) -> float | None:
    """Part des événements attendus présents dans les résultats de la recherche.

    ``None`` si aucun événement n'est attendu : la mesure n'a pas de sens.
    """
    if not expected_event_uids:
        return None
    found = 0
    for uid in expected_event_uids:
        if uid in retrieved_event_uids:
            found += 1
    return found / len(expected_event_uids)


class EvaluationService:
    """Évalue le chatbot sur des questions dont la réponse attendue est connue."""

    def __init__(
        self,
        chatbot_service: ChatbotService,
        search_service: SearchService,
        judge_llm: BaseChatModel,
        embedder: Embedder,
    ) -> None:
        self._chatbot_service = chatbot_service
        # Même recherche que celle du chatbot : elle redonne les mêmes chunks,
        # dont on a besoin comme « contextes » (la réponse du chatbot ne
        # contient que les métadonnées des événements, pas le texte).
        self._search_service = search_service
        self._judge_llm = judge_llm  # LLM qui note les réponses
        self._embedder = embedder  # utilisé par answer_relevancy

    def check_judge(self) -> None:
        """Vérifie que le LLM juge répond, AVANT de lancer l'évaluation.

        Ragas remplace chaque erreur du juge (clé absente, compte sans crédit…)
        par une note vide (NaN) sans rien afficher. Un appel de test permet
        d'obtenir tout de suite l'erreur réelle.
        """
        self._judge_llm.invoke("Réponds simplement : OK")

    def collect(self, cases: list[EvaluationCase]) -> list[CollectedAnswer]:
        """Étape 1 : pose chaque question au chatbot."""
        collected = []
        for case in cases:
            chatbot_answer = self._chatbot_service.ask(case.question)
            # Même période que celle comprise par le chatbot : mêmes chunks.
            search_results = self._search_service.search(case.question, period=chatbot_answer.period)

            contexts = []
            for result in search_results:
                contexts.append(result.chunk.text)
            retrieved_event_uids = []
            for source in chatbot_answer.sources:
                retrieved_event_uids.append(source.event_uid)

            collected.append(
                CollectedAnswer(
                    case=case,
                    response=chatbot_answer.answer,
                    contexts=contexts,
                    retrieved_event_uids=retrieved_event_uids,
                )
            )
        return collected

    def evaluate(self, cases: list[EvaluationCase]) -> pandas.DataFrame:
        """Collecte les réponses puis les fait noter : une ligne par question, une colonne par métrique."""
        collected = self.collect(cases)

        # Ragas lance plusieurs appels au LLM juge en parallèle : on limite
        # leur nombre pour rester sous les limites de débit des API (erreurs 429).
        run_config = RunConfig(max_workers=4, max_retries=5, timeout=180)
        ragas_result = evaluate(
            to_ragas_dataset(collected),
            metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
            # answer_relevancy demande plusieurs réponses au juge en une seule
            # requête (paramètre ``n``), ce que certaines API refusent (Thaura).
            # bypass_n=True : Ragas envoie une requête par réponse demandée.
            llm=LangchainLLMWrapper(self._judge_llm, bypass_n=True),
            embeddings=EmbedderForRagas(self._embedder),
            run_config=run_config,
        )

        # to_pandas() : tableau (DataFrame pandas) avec une ligne par question,
        # les données envoyées à Ragas et une colonne par métrique.
        table = ragas_result.to_pandas()
        ids = []
        recalls = []
        for answer in collected:
            ids.append(answer.case.id)
            recalls.append(retrieval_recall(answer.case.expected_event_uids, answer.retrieved_event_uids))
        table.insert(0, "id", ids)  # première colonne
        table["retrieval_recall"] = recalls
        return table


def to_ragas_dataset(collected: list[CollectedAnswer]) -> EvaluationDataset:
    """Convertit les réponses collectées au format d'entrée de Ragas."""
    samples = []
    for answer in collected:
        samples.append(
            SingleTurnSample(
                user_input=answer.case.question,
                retrieved_contexts=answer.contexts,
                response=answer.response,
                reference=answer.case.reference_answer,
            )
        )
    return EvaluationDataset(samples=samples)


def create_judge_llm(settings: config.Settings, judge_name: str) -> BaseChatModel:
    """LLM juge : réutilise la fabrique du chatbot avec un autre nom de LLM.

    ``dataclasses.replace`` crée une COPIE des réglages où seul ``llm`` change
    (``Settings`` est immuable). Les clés et noms de modèles du ``.env``
    restent les mêmes.
    """
    judge_settings = dataclasses.replace(settings, llm=judge_name)
    return config.create_chat_model(judge_settings)


def create_evaluation_service(settings: config.Settings, judge_name: str, today: date) -> EvaluationService:
    """Assemble l'évaluation avec les vrais composants décrits par les réglages.

    ``today`` : date du jour vue par le chatbot (celle du jeu de test), pour que
    « ce week-end » désigne toujours les mêmes jours.
    """
    return EvaluationService(
        chatbot_service=config.create_chatbot_service(settings, today=lambda: today),
        search_service=config.create_search_service(settings),
        judge_llm=create_judge_llm(settings, judge_name),
        embedder=config.create_embedder(settings),
    )
