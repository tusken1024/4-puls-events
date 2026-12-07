"""Tests de la ligne de commande (``puls_events/main.py``).

Les fabriques de ``config`` sont remplacées par des faux avec ``monkeypatch`` :
on vérifie seulement que la commande appelle le bon service et affiche le
résultat.
"""

import json

import pytest

from puls_events import config, main
from puls_events.model import Chunk, EvaluationResult, SearchResult
from puls_events.service import ChatbotAnswer, IndexingReport


def test_index_command(monkeypatch, capsys):
    class FakeIndexingService:
        def index_all(self):
            return IndexingReport(events=3, chunks=4)

    def fake_create_indexing_service(settings):
        return FakeIndexingService()

    # monkeypatch.setattr : remplace, le temps du test, config.create_indexing_service
    # par notre fausse fabrique.
    monkeypatch.setattr(config, "create_indexing_service", fake_create_indexing_service)
    monkeypatch.setenv("VECTOR_STORE", "faiss")

    main.main(["index"])

    # capsys : fixture pytest qui capture ce qui est écrit sur la console
    assert capsys.readouterr().out == "3 événements indexés en 4 chunks (faiss)\n"


def test_search_command(monkeypatch, capsys):
    result = SearchResult(
        Chunk("1-0", "1", "...", {"title": "Concert", "city": "Évry", "daterange": "12 mai", "url": "https://x"}),
        0.87654,
    )

    class FakeSearchService:
        def search(self, question, k):
            assert question == "jazz"
            assert k == 2
            return [result]

    def fake_create_search_service(settings):
        return FakeSearchService()

    monkeypatch.setattr(config, "create_search_service", fake_create_search_service)

    main.main(["search", "jazz", "-k", "2"])

    assert capsys.readouterr().out == "0.877  Concert — Évry — 12 mai\n       https://x\n"


def test_export_command_writes_raw_records(monkeypatch, tmp_path, capsys):
    class FakeApiAgendaEventSource:
        def fetch_records(self):
            return iter([{"uid": "1"}, {"uid": "2"}])

    # Comme pour les autres commandes : on remplace la fabrique, aucun appel réseau.
    # La fausse fabrique note aussi le département reçu, pour le vérifier à la fin.
    departments = []

    def fake_create_api_agenda_event_source(settings):
        departments.append(settings.department)
        return FakeApiAgendaEventSource()

    monkeypatch.setattr(config, "create_api_agenda_event_source", fake_create_api_agenda_event_source)
    monkeypatch.setenv("DEPARTMENT", "Paris")
    output = tmp_path / "out" / "events.json"

    main.main(["export", str(output)])

    assert json.loads(output.read_text(encoding="utf-8")) == [{"uid": "1"}, {"uid": "2"}]
    assert "2 événements sauvegardés" in capsys.readouterr().out
    assert departments == ["Paris"]  # la fabrique reçoit bien les paramètres lus


class FakeChatbotService:
    """Faux chatbot : renvoie toujours la même réponse et note les questions reçues."""

    def __init__(self):
        self.questions = []

    def ask(self, question, k):
        self.questions.append((question, k))
        source = SearchResult(Chunk("1-0", "1", "...", {"title": "Concert", "url": "https://x"}), 0.81234)
        return ChatbotAnswer(answer=f"Réponse à : {question}", sources=[source])


def test_ask_command(monkeypatch, capsys):
    chatbot = FakeChatbotService()

    def fake_create_chatbot_service(settings):
        return chatbot

    monkeypatch.setattr(config, "create_chatbot_service", fake_create_chatbot_service)

    main.main(["ask", "un concert ?", "-k", "3"])

    assert chatbot.questions == [("un concert ?", 3)]
    output = capsys.readouterr().out
    assert "Puls Events : Réponse à : un concert ?" in output
    assert "0.812  Concert — https://x" in output


def test_evaluate_command(monkeypatch, tmp_path, capsys):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            {
                "reference_date": "2026-12-07",
                "cases": [{"id": "jazz", "question": "Du jazz ?", "reference_answer": "Jazz", "expected_event_uids": ["1"]}],
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "results.csv"
    received_dates = []

    class FakeEvaluationService:
        def evaluate(self, cases, k):
            result = EvaluationResult(
                case=cases[0],
                answer="Du jazz à Massy",
                source_event_uids=["1"],
                similarity=0.8,
                exact_match=False,
                expected_event_found=True,
            )
            return [result]

    def fake_create_evaluation_service(settings, reference_date):
        received_dates.append(reference_date)
        return FakeEvaluationService()

    monkeypatch.setattr(config, "create_evaluation_service", fake_create_evaluation_service)

    main.main(["evaluate", str(dataset_path), "-o", str(output_path)])

    assert [str(d) for d in received_dates] == ["2026-12-07"]  # date du jeu de test
    assert output_path.exists()
    output = capsys.readouterr().out
    assert "Similarité moyenne          : 0.800" in output
    assert "Correspondance exacte       : 0%" in output
    assert "Événement attendu retrouvé  : 100%" in output


def test_unknown_command_exits():
    # argparse affiche l'aide et quitte
    with pytest.raises(SystemExit):
        main.main(["inconnue"])
