"""ÉVALUATION RÉELLE du chatbot sur ``dataset.json`` (vrais modèles, vraie base).

Ce n'est pas un test qui réussit ou échoue sur la qualité : c'est une MESURE.
Il pose les questions annotées au vrai chatbot, écrit le détail dans
``data/evaluation/results.csv`` et affiche les moyennes.

Exclu par défaut (marqueur ``evaluation``, comme ``integration``) ;
lancement explicite, ``-s`` pour voir l'affichage :

    uv run pytest -m evaluation -s

≈ un test JUnit avec ``@Tag("evaluation")``, lancé à la demande par un profil
Maven dédié, jamais pendant le build normal.

Prérequis : les modèles configurés dans ``.env`` (EMBEDDER pour la
similarité, LLM pour les réponses) sont disponibles.
"""

from pathlib import Path

import pytest

from puls_events import config
from tests.evaluation.dataset_loader import DATASET_PATH, load_dataset
from tests.evaluation.evaluation_service import EvaluationService
from tests.evaluation.report import summarize, write_csv

RESULTS_PATH = Path("data/evaluation/results.csv")


def create_evaluation_service(settings: config.Settings) -> EvaluationService:
    """Assemble le vrai chatbot avec les fabriques de ``config`` (≈ @TestConfiguration)."""
    chatbot_service = config.create_chatbot_service(settings)
    embedder = config.create_embedder(settings)
    return EvaluationService(chatbot_service=chatbot_service, embedder=embedder)


@pytest.mark.evaluation
def test_evaluate_chatbot_on_dataset():
    dataset = load_dataset(DATASET_PATH)
    settings = config.Settings.from_env()
    evaluation_service = create_evaluation_service(settings)

    print(f"\nÉvaluation de {len(dataset.cases)} questions (date de référence : {dataset.reference_date})…")
    results = evaluation_service.evaluate(dataset.cases)
    write_csv(results, RESULTS_PATH)

    for result in results:
        print(f"  {result.similarity:.3f}  {result.case.id}")

    summary = summarize(results)
    print(f"\nSimilarité moyenne          : {summary.mean_similarity:.3f}")
    print(f"Correspondance exacte       : {summary.exact_match_rate:.0%}")  # :.0% → 0.5 affiché « 50% »
    print(f"\nDétail dans {RESULTS_PATH} : remplir la colonne « classement_manuel »")
    print("(correcte / partiellement correcte / incorrecte).")

    # Seule vérification : chaque question a bien reçu une réponse.
    assert len(results) == len(dataset.cases)
