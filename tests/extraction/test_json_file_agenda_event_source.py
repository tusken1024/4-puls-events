"""Tests de ``JsonFileAgendaEventSource`` (implémentation fichier de la source).

>>> Équivalent Spring : un test JUnit qui lit un fichier de ``src/test/resources``
>>> et un fichier temporaire créé avec ``@TempDir``.
"""

import json

import pytest

from puls_events.extraction import AgendaEventSource, JsonFileAgendaEventSource
from tests.conftest import FIXTURES_DIR


def test_is_an_agenda_event_source():
    # Les deux implémentations sont interchangeables : même interface.
    # issubclass ≈ AgendaEventSource.class.isAssignableFrom(...)
    assert issubclass(JsonFileAgendaEventSource, AgendaEventSource)


def test_reads_api_page_format():
    # Réutilise le fichier du faux endpoint : {"total_count": 3, "results": [...]}
    source = JsonFileAgendaEventSource(FIXTURES_DIR / "openagenda" / "page_1.json")

    events = list(source.fetch_events())

    assert [e.uid for e in events] == ["79620918", "62161834"]
    assert events[0].title_fr == "Les fouilles archéologiques au château de Montlhéry (91)"
    assert events[1].status is not None and events[1].status.fr == "Annulé"


# ``tmp_path`` est une fixture FOURNIE PAR PYTEST (rien à déclarer) : un dossier
# temporaire unique pour ce test, supprimé automatiquement plus tard.
# ≈ ``@TempDir Path tmpDir`` de JUnit 5.
def test_reads_plain_list_format(tmp_path):
    file = tmp_path / "events.json"
    # ``write_text`` ≈ Files.writeString ; json.dumps ≈ objectMapper.writeValueAsString
    file.write_text(json.dumps([{"uid": "1", "title_fr": "Concert"}, {"uid": "2"}]), encoding="utf-8")

    events = list(JsonFileAgendaEventSource(file).fetch_events())

    assert [(e.uid, e.title_fr) for e in events] == [("1", "Concert"), ("2", None)]


def test_accepts_path_as_string(tmp_path):
    file = tmp_path / "events.json"
    file.write_text("[]", encoding="utf-8")

    # str(path) : on passe une simple chaîne au lieu d'un Path
    assert list(JsonFileAgendaEventSource(str(file)).fetch_events()) == []


def test_missing_file_raises(tmp_path):
    source = JsonFileAgendaEventSource(tmp_path / "absent.json")
    # FileNotFoundError ≈ java.nio.file.NoSuchFileException
    with pytest.raises(FileNotFoundError):
        list(source.fetch_events())
