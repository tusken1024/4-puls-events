"""Test d'INTÉGRATION de ``ApiAgendaEventSource`` : appelle la vraie API OpenDataSoft.

Réseau requis. Exclu par défaut via ``addopts = "-m 'not integration'"`` dans
pyproject.toml. Lancement explicite : ``uv run pytest -m integration -v``.
"""

import pytest

from puls_events.extraction import ApiAgendaEventSource
from puls_events.extraction.api_agenda_event_source import PERIOD_END, PERIOD_START


@pytest.mark.integration
def test_real_api_returns_essonne_events_of_the_period():
    source = ApiAgendaEventSource("Essonne")
    events = list(source.fetch_events())

    assert len(events) > 0, "aucun événement renvoyé par l'API"

    seen_uids = set()  # ensemble vide : chaque valeur n'y apparaît qu'une fois
    previous_end = None
    for event in events:
        assert event.uid not in seen_uids, "doublons dans la pagination"
        seen_uids.add(event.uid)

        assert event.location_department == "Essonne"
        assert event.lastdate_end is not None
        assert event.firstdate_begin is not None
        assert event.lastdate_end.date() >= PERIOD_START
        assert event.firstdate_begin.date() <= PERIOD_END

        # Tri par lastdate_end : chaque date >= la précédente
        if previous_end is not None:
            assert event.lastdate_end >= previous_end, "tri lastdate_end non respecté"
        previous_end = event.lastdate_end

    # print visible seulement avec ``pytest -s`` (sinon pytest capture la sortie)
    print(f"\n{len(events)} événements récupérés")
