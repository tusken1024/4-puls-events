"""Tests de la ligne de commande (``puls_events/main.py``).

Les fabriques de ``config`` sont remplacées par des faux avec ``monkeypatch`` :
on vérifie seulement que la commande appelle le bon service et affiche le
résultat (≈ tester un ``CommandLineRunner`` avec des ``@MockBean``).
"""

import json

import pytest

from puls_events import config, main
from puls_events.model import Chunk, SearchResult
from puls_events.service import IndexingReport


def test_index_command(monkeypatch, capsys):
    class FakeIndexingService:
        def index_all(self):
            return IndexingReport(events=3, chunks=4)

    monkeypatch.setattr(config, "create_indexing_service", lambda settings: FakeIndexingService())
    monkeypatch.setenv("VECTOR_STORE", "faiss")

    main.main(["index"])

    # capsys : fixture pytest qui capture ce qui est écrit sur la console
    # (≈ rediriger System.out dans un test)
    assert capsys.readouterr().out == "3 événements indexés en 4 chunks (faiss)\n"


def test_search_command(monkeypatch, capsys):
    result = SearchResult(
        Chunk("1-0", "1", "...", {"title": "Concert", "city": "Évry", "daterange": "12 mai", "url": "https://x"}),
        0.87654,
    )

    class FakeSearchService:
        def search(self, question, k):
            assert (question, k) == ("jazz", 2)
            return [result]

    monkeypatch.setattr(config, "create_search_service", lambda settings: FakeSearchService())

    main.main(["search", "jazz", "-k", "2"])

    assert capsys.readouterr().out == "0.877  Concert — Évry — 12 mai\n       https://x\n"


def test_export_command_writes_raw_records(monkeypatch, tmp_path, capsys):
    class FakeApiAgendaEventSource:
        def fetch_records(self):
            return iter([{"uid": "1"}, {"uid": "2"}])

    # Comme pour les autres commandes : on remplace la fabrique, aucun appel réseau
    departments = []
    monkeypatch.setattr(
        config,
        "create_api_agenda_event_source",
        lambda settings: departments.append(settings.department) or FakeApiAgendaEventSource(),
    )
    monkeypatch.setenv("DEPARTMENT", "Paris")
    output = tmp_path / "out" / "events.json"

    main.main(["export", str(output)])

    assert json.loads(output.read_text(encoding="utf-8")) == [{"uid": "1"}, {"uid": "2"}]
    assert "2 événements sauvegardés" in capsys.readouterr().out
    assert departments == ["Paris"]  # la fabrique reçoit bien les paramètres lus


def test_unknown_command_exits():
    # argparse affiche l'aide et quitte (SystemExit ≈ System.exit(2))
    with pytest.raises(SystemExit):
        main.main(["inconnue"])
