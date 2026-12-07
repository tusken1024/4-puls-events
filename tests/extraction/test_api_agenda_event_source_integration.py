"""Test d'INTÉGRATION de ``ApiAgendaEventSource`` : appelle la vraie API OpenDataSoft.

Réseau requis. Exclu par défaut via ``addopts = "-m 'not integration'"`` dans
pyproject.toml ≈ ``@Tag("integration")`` + ``excludedGroups`` de Surefire.
Lancement explicite : ``uv run pytest -m integration -v``.

Les tests unitaires (sans réseau) sont dans ``test_api_agenda_event_source_mock.py``.
"""

from datetime import date, datetime, timedelta, timezone

import pytest

from puls_events.extraction import ApiAgendaEventSource


# Le « mark » est une étiquette déclarée dans pyproject.toml ([tool.pytest]
# markers) ≈ @Tag("integration") en JUnit 5.
@pytest.mark.integration
def test_real_api_returns_essonne_events_in_window():
    today = date.today()
    events = list(ApiAgendaEventSource("Essonne").fetch_events())

    assert len(events) > 0, "aucun événement renvoyé par l'API"

    # Bornes de la fenêtre en datetime UTC, pour comparer aux lastdate_end.
    since = today - timedelta(days=365)
    lower = datetime(since.year, since.month, since.day, tzinfo=timezone.utc)
    upper = datetime(2028, 1, 1, tzinfo=timezone.utc)

    seen_uids = set()  # ensemble vide (sans doublon) ≈ new HashSet<>()
    previous_end = None
    for event in events:
        assert event.uid not in seen_uids, "doublons dans la pagination"
        seen_uids.add(event.uid)

        assert event.location_department == "Essonne"
        assert event.lastdate_end is not None
        # Comparaison chaînée ≈ !lower.isAfter(x) && !x.isAfter(upper)
        assert lower <= event.lastdate_end <= upper

        # Tri par lastdate_end : chaque date >= la précédente
        if previous_end is not None:
            assert event.lastdate_end >= previous_end, "tri lastdate_end non respecté"
        previous_end = event.lastdate_end

    # print visible seulement avec ``pytest -s`` (sinon pytest capture la sortie)
    print(f"\n{len(events)} événements récupérés")
