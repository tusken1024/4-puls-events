"""Tests de la ligne de commande (``puls_events/main.py``).

Les fabriques de ``config`` sont remplacées par des faux avec ``monkeypatch`` :
on vérifie seulement que la commande appelle le bon service et affiche le
résultat.
"""

import json
from datetime import date

import pytest
import uvicorn
from fastapi import FastAPI

from puls_events import config, main
from puls_events.model import AnswerSource, ChatbotAnswer, Chunk, Period, SearchResult
from puls_events.service import IndexingReport


def test_index_command(monkeypatch, capsys):
    class FakeIndexingService:
        def index_all(self):
            return IndexingReport(events=3, chunks=4)

    def fake_create_indexing_service(settings):
        return FakeIndexingService()

    monkeypatch.setattr(config, "create_indexing_service", fake_create_indexing_service)
    monkeypatch.setenv("VECTOR_STORE", "faiss")

    main.main(["index"])

    # capsys : capture la sortie console.
    assert capsys.readouterr().out == "3 événements indexés en 4 chunks (faiss)\n"


class FakeIndexingService:
    """Faux service d'indexation : base de ``chunks`` chunks, note les indexations."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.index_calls = 0

    def chunk_count(self):
        return self.chunks

    def index_all(self):
        self.index_calls += 1
        return IndexingReport(events=3, chunks=4)


def test_index_if_empty_skips_a_filled_base(monkeypatch, capsys):
    service = FakeIndexingService(chunks=2857)
    monkeypatch.setattr(config, "create_indexing_service", lambda settings: service)

    main.main(["index", "--if-empty"])

    assert service.index_calls == 0
    assert capsys.readouterr().out == "Index déjà présent (2857 chunks) : rien à faire\n"


def test_index_if_empty_indexes_an_empty_base(monkeypatch, capsys):
    service = FakeIndexingService(chunks=0)
    monkeypatch.setattr(config, "create_indexing_service", lambda settings: service)
    monkeypatch.setenv("VECTOR_STORE", "faiss")

    main.main(["index", "--if-empty"])

    assert service.index_calls == 1
    assert "3 événements indexés en 4 chunks" in capsys.readouterr().out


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

    # La fausse fabrique note le département reçu, vérifié à la fin.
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

    def ask(self, question):
        self.questions.append(question)
        source = AnswerSource(
            event_uid="jazz",
            title="Soirée jazz",
            city="Brunoy",
            daterange="samedi 13 juin",
            url="https://openagenda.com/jazz",
            score=0.83,
        )
        return ChatbotAnswer(answer=f"Réponse à : {question}", sources=[source])


def test_ask_command(monkeypatch, capsys):
    chatbot = FakeChatbotService()

    def fake_create_chatbot_service(settings):
        return chatbot

    monkeypatch.setattr(config, "create_chatbot_service", fake_create_chatbot_service)

    main.main(["ask", "un concert ?"])

    assert chatbot.questions == ["un concert ?"]
    out = capsys.readouterr().out
    assert "Puls Events : Réponse à : un concert ?" in out
    assert "- Soirée jazz — samedi 13 juin — https://openagenda.com/jazz" in out


def test_serve_command_starts_uvicorn_with_the_app(monkeypatch):
    def fake_create_api_services(settings):
        # Le test vérifie seulement le démarrage : aucun service n'est appelé.
        return config.ApiServices(chatbot=FakeChatbotService(), indexing=None, metadata=None)

    # Faux uvicorn.run : note ses arguments au lieu de démarrer un serveur.
    calls = []

    def fake_run(app, host, port, log_config):
        calls.append((app, host, port))

    monkeypatch.setattr(config, "create_api_services", fake_create_api_services)
    monkeypatch.setattr(uvicorn, "run", fake_run)

    main.main(["serve", "--port", "9000"])

    assert len(calls) == 1
    app, host, port = calls[0]
    assert isinstance(app, FastAPI)
    assert (host, port) == ("127.0.0.1", 9000)


def test_unknown_command_exits():
    # argparse affiche l'aide et quitte
    with pytest.raises(SystemExit):
        main.main(["inconnue"])


def test_ask_command_prints_the_understood_period(monkeypatch, capsys):
    class DatedChatbotService:
        def ask(self, question):
            return ChatbotAnswer(answer="Rien.", sources=[], period=Period(date(2026, 12, 12), date(2026, 12, 13)))

    monkeypatch.setattr(config, "create_chatbot_service", lambda settings: DatedChatbotService())

    main.main(["ask", "du jazz ce week-end ?"])

    assert "Période comprise : du samedi 12 décembre 2026 au dimanche 13 décembre 2026" in capsys.readouterr().out
