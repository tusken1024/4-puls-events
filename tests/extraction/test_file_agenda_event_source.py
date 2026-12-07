"""Tests de ``FileAgendaEventSource`` (implémentation fichier de la source).
"""

import json

import pytest

from puls_events.extraction import AgendaEventSource, FileAgendaEventSource
from tests.conftest import FIXTURES_DIR


def test_is_an_agenda_event_source():
    assert issubclass(FileAgendaEventSource, AgendaEventSource)


def test_reads_api_page_format():
    # Réutilise le fichier du faux endpoint : {"total_count": 3, "results": [...]}
    source = FileAgendaEventSource(FIXTURES_DIR / "openagenda" / "page_1.json")

    events = list(source.fetch_events())

    assert len(events) == 2
    assert events[0].uid == "79620918"
    assert events[1].uid == "62161834"
    assert events[0].title_fr == "Les fouilles archéologiques au château de Montlhéry (91)"
    assert events[1].status is not None and events[1].status.fr == "Annulé"


def test_reads_plain_list_format(tmp_path):
    file = tmp_path / "events.json"
    json_content = json.dumps([{"uid": "1", "title_fr": "Concert"}, {"uid": "2"}])
    file.write_text(json_content, encoding="utf-8")

    events = list(FileAgendaEventSource(file).fetch_events())

    assert len(events) == 2
    assert events[0].uid == "1"
    assert events[0].title_fr == "Concert"
    assert events[1].uid == "2"
    assert events[1].title_fr is None  # champ absent du JSON → None


def test_accepts_path_as_string(tmp_path):
    file = tmp_path / "events.json"
    file.write_text("[]", encoding="utf-8")

    # str(path) : on passe une simple chaîne au lieu d'un Path
    assert list(FileAgendaEventSource(str(file)).fetch_events()) == []


def test_missing_file_raises_when_first_event_is_requested(tmp_path):
    source = FileAgendaEventSource(tmp_path / "absent.json")

    # fetch_events est un générateur : l'appel seul ne lit pas le fichier,
    # donc aucune erreur ici.
    events = source.fetch_events()

    # Le fichier n'est ouvert qu'au premier élément demandé : l'erreur arrive là.
    with pytest.raises(FileNotFoundError):
        next(events)
