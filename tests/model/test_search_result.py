"""Tests UNITAIRES de ``SearchResult``."""

import dataclasses

import pytest

from puls_events.model import Chunk, SearchResult


def make_result() -> SearchResult:
    chunk = Chunk(id="evt-1-0", event_uid="evt-1", text="Concert de jazz à Évry")
    return SearchResult(chunk=chunk, score=0.87)


def test_holds_chunk_and_score():
    result = make_result()

    assert result.chunk.id == "evt-1-0"
    assert result.score == 0.87


def test_equality_compares_fields():
    # @dataclass génère __eq__ : deux résultats aux mêmes champs sont égaux.
    assert make_result() == make_result()


def test_is_immutable():
    result = make_result()

    # frozen=True : toute modification lève FrozenInstanceError.
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.score = 0.1
