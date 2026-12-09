"""ÉVALUATION RÉELLE du chatbot avec Ragas (vrais modèles, vraie base).

Ce n'est pas un test qui réussit ou échoue selon la qualité : c'est une
MESURE. Il pose les questions de ``dataset.json`` au vrai chatbot, fait noter
les réponses par le LLM juge, écrit le détail dans
``data/evaluation/ragas_results.csv`` et affiche les moyennes.

Exclu par défaut (marqueur ``evaluation``) ; lancement explicite, avec ``-s``
pour voir l'affichage :

    uv run pytest -m evaluation -s

Prérequis :
  - la base est indexée (``uv run 4-puls-events index``) avec l'EMBEDDER du .env ;
  - le LLM du chatbot (``LLM``) et le LLM juge (``RAGAS_LLM``, mistral par
    défaut) sont disponibles.
"""

import os
from pathlib import Path

import pytest

from puls_events import config
from tests.evaluation.evaluation_case import load_cases
from tests.evaluation.evaluation_service import METRIC_COLUMNS, create_evaluation_service

RESULTS_PATH = Path("data/evaluation/ragas_results.csv")


@pytest.mark.evaluation
def test_evaluate_chatbot_with_ragas():
    settings = config.Settings.from_env()  # lit aussi le .env
    judge_name = os.getenv("RAGAS_LLM", "mistral")
    cases = load_cases()
    evaluation_service = create_evaluation_service(settings, judge_name)

    evaluation_service.check_judge()  # échoue tout de suite si le juge est injoignable
    print(f"\n{len(cases)} questions — chatbot : {settings.llm}, juge : {judge_name}, embedder : {settings.embedder}")
    table = evaluation_service.evaluate(cases)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)

    print(table[["id"] + METRIC_COLUMNS].round(2).to_string(index=False))
    print("\nMoyennes (les cases vides sont ignorées) :")
    for column in METRIC_COLUMNS:
        print(f"  {column:<40} {table[column].mean():.2f}")
    print(f"\nDétail (réponses, contextes) : {RESULTS_PATH}")

    # Seule vérification : chaque question a bien été évaluée.
    assert len(table) == len(cases)
