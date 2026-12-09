"""Tests UNITAIRES de l'historique des évaluations (fichiers écrits dans un dossier temporaire)."""

from datetime import datetime

import pandas

from puls_events.config import Settings
from tests.evaluation.evaluation_history import HISTORY_FILE, run_id, run_parameters, save_run

METRICS = ["faithfulness", "retrieval_recall"]
NOW = datetime(2026, 12, 9, 14, 5)
LATER = datetime(2026, 12, 9, 16, 30)


def make_table(faithfulness: list[float]) -> pandas.DataFrame:
    return pandas.DataFrame(
        {"id": ["q1", "q2"], "faithfulness": faithfulness, "retrieval_recall": [1.0, None]},
    )


def test_run_id_contains_date_hour_and_minute():
    assert run_id(NOW) == "2026-12-09_14h05"


def test_run_parameters_describe_models_and_settings():
    settings = Settings(llm="ollama", ollama_chat_model="qwen2.5:7b", embedder="ollama", ollama_model="bge-m3")

    parameters = run_parameters(settings, judge_name="thaura", question_count=12)

    assert parameters["chatbot"] == "ollama/qwen2.5:7b"
    assert parameters["juge"] == "thaura/thaura"
    assert parameters["embedder"] == "ollama/bge-m3"
    assert parameters["base"] == "faiss"
    assert parameters["questions"] == 12
    assert len(parameters["prompt"]) == 8  # empreinte courte du prompt


def test_save_run_writes_details_with_date_suffix(tmp_path):
    details_path = save_run(make_table([0.5, 1.0]), {"chatbot": "ollama/qwen2.5:7b"}, METRICS, NOW, tmp_path)

    assert details_path.name == "ragas_results_2026-12-09_14h05.csv"
    assert list(pandas.read_csv(details_path)["id"]) == ["q1", "q2"]


def test_save_run_appends_one_line_per_run_to_history(tmp_path):
    save_run(make_table([0.5, 1.0]), {"chatbot": "ollama/qwen2.5:7b"}, METRICS, NOW, tmp_path)
    save_run(make_table([0.2, 0.4]), {"chatbot": "mistral/mistral-small-latest"}, METRICS, LATER, tmp_path)

    history = pandas.read_csv(tmp_path / HISTORY_FILE)

    assert list(history["essai"]) == ["2026-12-09_14h05", "2026-12-09_16h30"]
    assert list(history["chatbot"]) == ["ollama/qwen2.5:7b", "mistral/mistral-small-latest"]
    assert list(history["faithfulness"]) == [0.75, 0.3]  # moyennes
    assert list(history["retrieval_recall"]) == [1.0, 1.0]  # case vide ignorée
    # Les deux fichiers de détail sont conservés.
    assert (tmp_path / "ragas_results_2026-12-09_14h05.csv").exists()
    assert (tmp_path / "ragas_results_2026-12-09_16h30.csv").exists()
