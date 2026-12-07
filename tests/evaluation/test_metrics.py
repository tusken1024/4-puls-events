"""Tests UNITAIRES des métriques d'évaluation."""

import pytest

from puls_events.evaluation.metrics import (
    cosine_similarity,
    exact_match,
    expected_event_found,
    normalize_text,
    semantic_similarity,
)
from tests.fakes import FakeEmbedder


def test_cosine_similarity_same_direction_is_one():
    assert cosine_similarity([1.0, 0.0], [3.0, 0.0]) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_is_zero():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_similarity_with_zero_vector_is_zero():
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_semantic_similarity_uses_embedder():
    embedder = FakeEmbedder()

    same = semantic_similarity(embedder, "concert de jazz", "concert de jazz")
    different = semantic_similarity(embedder, "concert de jazz", "atelier poterie")

    assert same == pytest.approx(1.0)
    assert different < same
    # Les deux textes sont vectorisés en un seul appel
    assert embedder.document_calls[0] == ["concert de jazz", "concert de jazz"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Évry, le 13 décembre !", "evry le 13 decembre"),
        ("  Ça   va ?  ", "ca va"),
        ("L'été", "l ete"),
        ("", ""),
    ],
)
def test_normalize_text(text, expected):
    assert normalize_text(text) == expected


def test_exact_match_ignores_case_accents_and_punctuation():
    assert exact_match("Rendez-vous à Évry !", "rendez vous a evry")


def test_exact_match_rejects_different_words():
    assert not exact_match("Concert à Évry", "Concert à Massy")


def test_expected_event_found():
    assert expected_event_found(["1", "2"], ["9", "2"]) is True
    assert expected_event_found(["1"], ["9"]) is False
    assert expected_event_found(["1"], []) is False


def test_expected_event_found_not_applicable_without_expected_events():
    assert expected_event_found([], ["9"]) is None
