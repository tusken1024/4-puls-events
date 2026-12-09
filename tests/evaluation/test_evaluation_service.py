"""Tests UNITAIRES de l'évaluation : jeu de questions, collecte, conversion Ragas.

Aucun appel réseau : le chatbot est assemblé avec des faux. La notation par
Ragas (qui appelle un vrai LLM juge) n'est exercée que par
``test_chatbot_evaluation.py``.
"""

import pytest
from langchain_mistralai import ChatMistralAI
from ragas import EvaluationDataset

from puls_events.config import Settings
from puls_events.model import Chunk, SearchResult
from puls_events.service import ChatbotService, SearchService
from tests.evaluation.evaluation_case import EvaluationCase, load_cases
from tests.evaluation.evaluation_service import (
    CollectedAnswer,
    EmbedderForRagas,
    EvaluationService,
    create_judge_llm,
    retrieval_recall,
    to_ragas_dataset,
)
from tests.fakes import FakeEmbedder, FakeRecordingChatModel, FakeVectorStore

JAZZ = SearchResult(
    Chunk(
        id="jazz-0",
        event_uid="jazz",
        text="Titre : Soirée jazz manouche\nLieu : Salle des fêtes, Brunoy",
        metadata={"title": "Soirée jazz manouche"},
    ),
    score=0.83,
)
JAZZ_CASE = EvaluationCase(
    id="jazz",
    question="Un concert de jazz ?",
    reference_answer="La Soirée jazz manouche à Brunoy.",
    expected_event_uids=("jazz", "big-band"),
)


def create_evaluation_service(search_results, responses) -> EvaluationService:
    """Évaluation sur un chatbot assemblé avec des faux (le juge n'est pas appelé ici)."""
    search_service = SearchService(FakeEmbedder(), FakeVectorStore(search_results=search_results))
    chatbot_service = ChatbotService(search_service, FakeRecordingChatModel(responses=responses))
    return EvaluationService(
        chatbot_service=chatbot_service,
        search_service=search_service,
        judge_llm=FakeRecordingChatModel(responses=[]),
        embedder=FakeEmbedder(),
    )


# --- jeu de questions ---


def test_dataset_file_is_loaded():
    cases = load_cases()

    assert len(cases) == 12
    ids = [case.id for case in cases]
    assert len(set(ids)) == len(ids)  # identifiants uniques
    for case in cases:
        assert case.question
        assert case.reference_answer


def test_off_topic_question_expects_no_event():
    cases = {case.id: case for case in load_cases()}

    assert cases["hors-sujet"].expected_event_uids == ()
    assert cases["jazz-bievres"].expected_event_uids == ("7169607",)


# --- rappel de la recherche ---


@pytest.mark.parametrize(
    ("expected", "retrieved", "recall"),
    [
        (("a", "b"), ["a", "b", "c"], 1.0),  # tous retrouvés
        (("a", "b"), ["a", "c"], 0.5),  # un sur deux
        (("a",), ["c"], 0.0),  # aucun
    ],
)
def test_retrieval_recall(expected, retrieved, recall):
    assert retrieval_recall(expected, retrieved) == recall


def test_retrieval_recall_is_none_when_no_event_is_expected():
    assert retrieval_recall((), ["a"]) is None


# --- collecte ---


def test_collect_keeps_answer_contexts_and_retrieved_events():
    evaluation_service = create_evaluation_service([JAZZ], responses=["Allez à Brunoy !"])

    collected = evaluation_service.collect([JAZZ_CASE])

    assert collected == [
        CollectedAnswer(
            case=JAZZ_CASE,
            response="Allez à Brunoy !",
            contexts=["Titre : Soirée jazz manouche\nLieu : Salle des fêtes, Brunoy"],
            retrieved_event_uids=["jazz"],
        )
    ]


def test_collect_without_event_found():
    evaluation_service = create_evaluation_service([], responses=[])

    collected = evaluation_service.collect([JAZZ_CASE])

    assert collected[0].contexts == []
    assert collected[0].retrieved_event_uids == []


# --- conversion au format Ragas ---


def test_to_ragas_dataset_maps_each_field():
    answer = CollectedAnswer(
        case=JAZZ_CASE,
        response="Allez à Brunoy !",
        contexts=["contexte 1", "contexte 2"],
        retrieved_event_uids=["jazz"],
    )

    dataset = to_ragas_dataset([answer])

    assert isinstance(dataset, EvaluationDataset)
    sample = dataset.samples[0]
    assert sample.user_input == "Un concert de jazz ?"
    assert sample.retrieved_contexts == ["contexte 1", "contexte 2"]
    assert sample.response == "Allez à Brunoy !"
    assert sample.reference == "La Soirée jazz manouche à Brunoy."


def test_embedder_for_ragas_delegates_to_our_embedder():
    embedder = FakeEmbedder()
    adapter = EmbedderForRagas(embedder)

    assert adapter.embed_query("jazz") == embedder.embed_query("jazz")
    assert adapter.embed_documents(["a", "b"]) == embedder.embed_documents(["a", "b"])


# --- LLM juge ---


def test_check_judge_calls_the_judge_once():
    judge = FakeRecordingChatModel(responses=["OK"])
    search_service = SearchService(FakeEmbedder(), FakeVectorStore())
    evaluation_service = EvaluationService(
        chatbot_service=ChatbotService(search_service, FakeRecordingChatModel(responses=[])),
        search_service=search_service,
        judge_llm=judge,
        embedder=FakeEmbedder(),
    )

    evaluation_service.check_judge()

    assert len(judge.prompts) == 1



def test_judge_llm_can_differ_from_chatbot_llm():
    settings = Settings(llm="ollama", mistral_api_key="cle-de-test")

    judge = create_judge_llm(settings, "mistral")

    assert isinstance(judge, ChatMistralAI)
    assert settings.llm == "ollama"  # les réglages d'origine ne changent pas


def test_judge_llm_without_key_is_rejected():
    with pytest.raises(ValueError, match="MISTRAL_API_KEY"):
        create_judge_llm(Settings(mistral_api_key=""), "mistral")
