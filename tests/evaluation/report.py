"""Bilan d'une évaluation : moyennes chiffrées et fichier CSV à relire.

Le CSV contient une colonne ``classement_manuel`` vide : un humain la remplit
avec « correcte », « partiellement correcte » ou « incorrecte » après avoir lu
la réponse du chatbot et la réponse de référence.
"""

from __future__ import annotations

import csv
from pathlib import Path

from tests.evaluation.model import EvaluationResult, EvaluationSummary

CSV_COLUMNS = [
    "id",
    "question",
    "reponse_reference",
    "reponse_chatbot",
    "similarite",
    "correspondance_exacte",
    "evenement_attendu_trouve",
    "evenements_attendus",
    "evenements_sources",
    "classement_manuel",
]


def summarize(results: list[EvaluationResult]) -> EvaluationSummary:
    """Calcule les moyennes sur toutes les questions."""
    if not results:
        return EvaluationSummary(case_count=0, mean_similarity=0.0, exact_match_rate=0.0, retrieval_hit_rate=None)

    similarity_total = 0.0
    exact_match_count = 0
    retrieval_applicable = 0  # questions qui attendent au moins un événement
    retrieval_hits = 0
    for result in results:
        similarity_total += result.similarity
        if result.exact_match:
            exact_match_count += 1
        if result.expected_event_found is not None:
            retrieval_applicable += 1
            if result.expected_event_found:
                retrieval_hits += 1

    if retrieval_applicable > 0:
        retrieval_hit_rate = retrieval_hits / retrieval_applicable
    else:
        retrieval_hit_rate = None

    return EvaluationSummary(
        case_count=len(results),
        mean_similarity=similarity_total / len(results),
        exact_match_rate=exact_match_count / len(results),
        retrieval_hit_rate=retrieval_hit_rate,
    )


def write_csv(results: list[EvaluationResult], path: Path | str) -> None:
    """Écrit une ligne par question, pour la relecture et le classement manuel."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # newline="" : demandé par le module csv, qui gère lui-même les fins de ligne.
    # encoding "utf-8-sig" : ajoute une marque en début de fichier pour
    # qu'Excel affiche correctement les accents.
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        # DictWriter écrit des dicts : chaque clé correspond à une colonne.
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "id": result.case.id,
                    "question": result.case.question,
                    "reponse_reference": result.case.reference_answer,
                    "reponse_chatbot": result.answer,
                    "similarite": f"{result.similarity:.3f}",
                    "correspondance_exacte": _yes_no(result.exact_match),
                    "evenement_attendu_trouve": _yes_no(result.expected_event_found),
                    "evenements_attendus": " ".join(result.case.expected_event_uids),
                    "evenements_sources": " ".join(result.source_event_uids),
                    "classement_manuel": "",  # à remplir par un humain
                }
            )


def _yes_no(value: bool | None) -> str:
    if value is None:
        return "non applicable"
    if value:
        return "oui"
    return "non"
