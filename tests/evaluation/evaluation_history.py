"""Historique des évaluations : chaque essai est conservé, avec ses paramètres et ses résultats.

Pour un essai lancé le 9 décembre 2026 à 14h05, dans ``data/evaluation/`` :
  - ``ragas_results_2026-12-09_14h05.csv`` : détail, une ligne par question ;
  - ``ragas_history.csv`` : UNE ligne ajoutée (paramètres + moyennes), pour
    comparer les essais entre eux.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import pandas

from puls_events import config
from puls_events.chunking.recursive_text_chunker import DEFAULT_CHUNK_SIZE
from puls_events.service.chatbot_service import PROMPT_TEMPLATE
from puls_events.service.search_service import DEFAULT_TOP_K

RESULTS_DIRECTORY = Path("data/evaluation")
HISTORY_FILE = "ragas_history.csv"


def run_id(now: datetime) -> str:
    """Identifiant d'un essai : date, heure et minute (ex. ``2026-12-09_14h05``)."""
    return now.strftime("%Y-%m-%d_%Hh%M")


def chat_model_name(settings: config.Settings, llm: str) -> str:
    """Nom du modèle de chat utilisé pour ``llm`` (ex. ``ollama/qwen2.5:7b``)."""
    models = {
        "ollama": settings.ollama_chat_model,
        "mistral": settings.mistral_chat_model,
        "thaura": settings.thaura_chat_model,
    }
    return f"{llm}/{models.get(llm, '?')}"


def embedder_name(settings: config.Settings) -> str:
    """Nom du modèle d'embedding (ex. ``ollama/bge-m3``)."""
    if settings.embedder == "ollama":
        return f"ollama/{settings.ollama_model}"
    return f"{settings.embedder}/mistral-embed"


def run_parameters(settings: config.Settings, judge_name: str, question_count: int) -> dict[str, str | int]:
    """Paramètres qui influencent les résultats d'un essai."""
    return {
        "chatbot": chat_model_name(settings, settings.llm),
        "juge": chat_model_name(settings, judge_name),
        "embedder": embedder_name(settings),
        "base": settings.vector_store,
        "top_k": DEFAULT_TOP_K,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        # Empreinte courte du prompt : change dès que le texte du prompt change.
        "prompt": hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:8],
        "questions": question_count,
    }


def save_run(
    table: pandas.DataFrame,
    parameters: dict[str, str | int],
    metric_columns: list[str],
    now: datetime,
    directory: Path = RESULTS_DIRECTORY,
) -> Path:
    """Écrit le détail de l'essai et ajoute une ligne à l'historique ; renvoie le fichier de détail."""
    directory.mkdir(parents=True, exist_ok=True)
    identifier = run_id(now)

    details_path = directory / f"ragas_results_{identifier}.csv"
    table.to_csv(details_path, index=False)

    # Une ligne : identifiant, paramètres, puis la moyenne de chaque métrique.
    row: dict[str, str | int | float] = {"essai": identifier}
    row.update(parameters)
    for column in metric_columns:
        row[column] = round(float(table[column].mean()), 2)

    history_path = directory / HISTORY_FILE
    history = pandas.DataFrame([row])
    if history_path.exists():
        # concat : ajoute la nouvelle ligne à la suite des anciennes (colonnes alignées par nom).
        history = pandas.concat([pandas.read_csv(history_path), history], ignore_index=True)
    history.to_csv(history_path, index=False)
    return details_path
