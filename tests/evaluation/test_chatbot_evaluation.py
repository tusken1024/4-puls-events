"""ÉVALUATION RÉELLE du chatbot avec Ragas (vrais modèles, vraie base).

Ce n'est pas un test qui réussit ou échoue selon la qualité : c'est une
MESURE. Il pose les questions de ``dataset.json`` au vrai chatbot, fait noter
les réponses par le LLM juge et affiche les moyennes. Chaque essai est
conservé dans ``data/evaluation/`` (voir ``evaluation_history.py``).

Exclu par défaut (marqueur ``evaluation``) ; lancement explicite, avec ``-s``
pour voir l'affichage :

    uv run pytest -m evaluation -s

Prérequis :
  - la base est indexée (``uv run puls index``) avec l'EMBEDDER du .env ;
  - le LLM du chatbot (``LLM``) et le LLM juge (``RAGAS_LLM``, thaura par
    défaut) sont disponibles.
"""

import os
from datetime import datetime

import pytest

from puls_events import config
from tests.evaluation.evaluation_case import load_cases, load_reference_date
from tests.evaluation.evaluation_history import HISTORY_FILE, RESULTS_DIRECTORY, run_parameters, save_run
from tests.evaluation.evaluation_service import METRIC_COLUMNS, create_evaluation_service


@pytest.mark.evaluation
def test_evaluate_chatbot_with_ragas():
    settings = config.Settings.from_env()  # lit aussi le .env
    judge_name = os.getenv("RAGAS_LLM", "thaura")
    cases = load_cases()
    evaluation_service = create_evaluation_service(settings, judge_name, today=load_reference_date())

    evaluation_service.check_judge()  # échoue tout de suite si le juge est injoignable
    parameters = run_parameters(settings, judge_name, len(cases))
    print(f"\nParamètres : {parameters}")
    started_at = datetime.now()  # date de l'essai, utilisée dans le nom des fichiers
    table = evaluation_service.evaluate(cases)

    details_path = save_run(table, parameters, METRIC_COLUMNS, started_at)

    print(table[["id"] + METRIC_COLUMNS].round(2).to_string(index=False))
    print("\nMoyennes (les cases vides sont ignorées) :")
    for column in METRIC_COLUMNS:
        print(f"  {column:<40} {table[column].mean():.2f}")
    print(f"\nDétail (réponses, contextes) : {details_path}")
    print(f"Historique des essais : {RESULTS_DIRECTORY / HISTORY_FILE}")

    # Seule vérification : chaque question a bien été évaluée.
    assert len(table) == len(cases)
