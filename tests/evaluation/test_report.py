"""Tests UNITAIRES du bilan d'évaluation (moyennes et CSV)."""

import csv

import pytest

from tests.evaluation.model import EvaluationCase, EvaluationResult, EvaluationSummary
from tests.evaluation.report import summarize, write_csv


def make_result(case_id, similarity, exact, found, expected_uids=None):
    if expected_uids is None:
        expected_uids = ["1"]
    case = EvaluationCase(case_id, f"Question {case_id} ?", f"Référence {case_id}", expected_uids)
    return EvaluationResult(
        case=case,
        answer=f"Réponse {case_id}",
        source_event_uids=["1", "2"],
        similarity=similarity,
        exact_match=exact,
        expected_event_found=found,
    )


def test_summarize_computes_means():
    results = [
        make_result("a", 0.9, True, True),
        make_result("b", 0.7, False, False),
        make_result("c", 0.5, False, None, expected_uids=[]),  # non applicable
    ]

    summary = summarize(results)

    assert summary.case_count == 3
    assert summary.mean_similarity == pytest.approx(0.7)
    assert summary.exact_match_rate == pytest.approx(1 / 3)
    # Calculé sur les 2 questions qui attendent un événement : 1 trouvé sur 2
    assert summary.retrieval_hit_rate == pytest.approx(0.5)


def test_summarize_without_applicable_retrieval():
    summary = summarize([make_result("a", 0.8, False, None, expected_uids=[])])

    assert summary.retrieval_hit_rate is None


def test_summarize_empty_list():
    assert summarize([]) == EvaluationSummary(
        case_count=0, mean_similarity=0.0, exact_match_rate=0.0, retrieval_hit_rate=None
    )


def test_write_csv_one_row_per_result_with_empty_manual_column(tmp_path):
    path = tmp_path / "sous-dossier" / "results.csv"
    results = [make_result("a", 0.91234, True, True), make_result("b", 0.5, False, None, expected_uids=[])]

    write_csv(results, path)

    # utf-8-sig : relit le fichier en ignorant la marque ajoutée pour Excel
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert rows[0]["id"] == "a"
    assert rows[0]["reponse_chatbot"] == "Réponse a"
    assert rows[0]["reponse_reference"] == "Référence a"
    assert rows[0]["similarite"] == "0.912"
    assert rows[0]["correspondance_exacte"] == "oui"
    assert rows[0]["evenement_attendu_trouve"] == "oui"
    assert rows[0]["evenements_sources"] == "1 2"
    assert rows[0]["classement_manuel"] == ""
    assert rows[1]["correspondance_exacte"] == "non"
    assert rows[1]["evenement_attendu_trouve"] == "non applicable"
