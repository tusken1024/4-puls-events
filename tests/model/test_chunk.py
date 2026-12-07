"""Tests UNITAIRES de ``Chunk``."""

import dataclasses

import pytest

from puls_events.model import Chunk


def test_holds_its_fields():
    chunk = Chunk(id="evt-1-0", event_uid="evt-1", text="Concert de jazz", metadata={"city": "Évry"})

    assert chunk.id == "evt-1-0"
    assert chunk.event_uid == "evt-1"
    assert chunk.text == "Concert de jazz"
    assert chunk.metadata == {"city": "Évry"}


def test_metadata_defaults_to_empty_dict():
    chunk = Chunk(id="evt-1-0", event_uid="evt-1", text="Concert de jazz")

    assert chunk.metadata == {}


def test_two_chunks_do_not_share_the_same_metadata_dict():
    # Grâce à field(default_factory=dict), chaque Chunk reçoit son PROPRE dict.
    # Ce test échouerait si la fabrique renvoyait toujours le même dict, par
    # exemple ``default_factory=lambda: SHARED`` : modifier l'un modifierait l'autre.
    first = Chunk(id="a-0", event_uid="a", text="premier")
    second = Chunk(id="b-0", event_uid="b", text="second")

    # frozen=True interdit de réaffecter ``first.metadata``, mais le dict
    # lui-même reste modifiable : on peut y ajouter une clé.
    first.metadata["city"] = "Évry"

    # ``is`` teste si c'est le MÊME objet en mémoire (``==`` compare les valeurs)
    assert first.metadata is not second.metadata
    assert second.metadata == {}


def test_equality_compares_fields():
    # @dataclass génère __eq__ : == compare les champs un par un.
    assert Chunk(id="a-0", event_uid="a", text="x") == Chunk(id="a-0", event_uid="a", text="x")
    assert Chunk(id="a-0", event_uid="a", text="x") != Chunk(id="a-1", event_uid="a", text="x")


def test_is_immutable():
    chunk = Chunk(id="a-0", event_uid="a", text="x")

    # frozen=True : toute réaffectation de champ lève FrozenInstanceError.
    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.text = "autre"
