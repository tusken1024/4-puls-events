"""ÉVALUATION RÉELLE du chatbot sur ``dataset.json`` (vrais modèles, vraie base).

Ce n'est pas un test qui réussit ou échoue sur la qualité : c'est une MESURE.
Il pose les questions annotées au vrai chatbot, écrit le détail dans
``data/evaluation/results.csv`` et affiche les moyennes.

Exclu par défaut (marqueur ``evaluation``, comme ``integration``) ;
lancement explicite, ``-s`` pour voir l'affichage :

    uv run pytest -m evaluation -s

≈ un test JUnit avec ``@Tag("evaluation")``, lancé à la demande par un profil
Maven dédié, jamais pendant le build normal.

Prérequis : la base est indexée (``uv run 4-puls-events index``) et les
modèles configurés dans ``.env`` (EMBEDDER, LLM…) sont disponibles.
"""

from pathlib import Path

import pytest

from puls_events import config
from puls_events.service import ChatbotService
from tests.evaluation.dataset_loader import DATASET_PATH, load_dataset
from tests.evaluation.evaluation_service import EvaluationService
from tests.evaluation.report import summarize, write_csv

RESULTS_PATH = Path("data/evaluation/results.csv")
TOP_K = 5  # nombre d'événements donnés au LLM, comme `ask` par défaut


def create_evaluation_service(settings: config.Settings, reference_date) -> EvaluationService:
    """Assemble le vrai chatbot avec les fabriques de ``config`` (≈ @TestConfiguration).

    Le chatbot est créé à la date du jeu de test (``today=reference_date``) :
    « ce week-end » désigne toujours les mêmes jours, les résultats restent
    reproductibles.
    """
    search_service = config.create_search_service(settings)
    chat_model = config.create_chat_model(settings)
    chatbot_service = ChatbotService(search_service=search_service, chat_model=chat_model, today=reference_date)
    embedder = config.create_embedder(settings)
    return EvaluationService(chatbot_service=chatbot_service, embedder=embedder)


@pytest.mark.evaluation
def test_evaluate_chatbot_on_dataset():
    dataset = load_dataset(DATASET_PATH)
    settings = config.Settings.from_env()
    evaluation_service = create_evaluation_service(settings, dataset.reference_date)

    print(f"\nÉvaluation de {len(dataset.cases)} questions (date de référence : {dataset.reference_date})…")
    results = evaluation_service.evaluate(dataset.cases, k=TOP_K)
    write_csv(results, RESULTS_PATH)

    for result in results:
        print(f"  {result.similarity:.3f}  {result.case.id}")

    summary = summarize(results)
    print(f"\nSimilarité moyenne          : {summary.mean_similarity:.3f}")
    print(f"Correspondance exacte       : {summary.exact_match_rate:.0%}")  # :.0% → 0.5 affiché « 50% »
    if summary.retrieval_hit_rate is not None:
        print(f"Événement attendu retrouvé  : {summary.retrieval_hit_rate:.0%}")
    print(f"\nDétail dans {RESULTS_PATH} : remplir la colonne « classement_manuel »")
    print("(correcte / partiellement correcte / incorrecte).")

    # Seule vérification : chaque question a bien reçu une réponse.
    assert len(results) == len(dataset.cases)
