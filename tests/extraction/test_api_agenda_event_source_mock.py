"""Tests du client Open Agenda contre un FAUX endpoint HTTP.

>>> Équivalent Spring : ``MockRestServiceServer`` (ou WireMock) + des réponses
>>> JSON chargées depuis ``src/test/resources``.

Différence avec ``test_api_agenda_event_source.py`` :
  - là-bas, ``FakeSession`` REMPLACE ``requests.Session`` : le code HTTP réel
    (encodage de l'URL, statut, décodage JSON) n'est jamais exécuté ;
  - ici, le client utilise une VRAIE ``requests.Session``. C'est la librairie
    ``responses`` qui intercepte la requête au dernier moment, juste avant
    qu'elle parte sur le réseau, et renvoie le contenu d'un fichier JSON.
    Tout le chemin HTTP du client est donc testé, sans réseau.

Les réponses viennent de ``tests/fixtures/openagenda/page_1.json`` et
``page_2.json`` : extraits d'un vrai appel, simplifiés et anonymisés (voir le
README de ce dossier). Ils simulent 3 événements répartis sur 2 pages de 2.

Ces tests sont des tests UNITAIRES : ils tournent avec ``uv run pytest``.
"""

from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone

import pytest
import requests

# ``responses`` : librairie de mock HTTP pour ``requests`` (dépendance de dev).
# ``matchers`` permet de dire « cette réponse ne correspond qu'à telle requête ».
import responses
from responses import matchers

from puls_events.extraction.api_agenda_event_source import BASE_URL, ORDER_BY, ApiAgendaEventSource, OpenAgendaError
from puls_events.model import CodedLabel, GeoPoint, Registration, Timing

# --- Données attendues -------------------------------------------------------

TODAY = date(2026, 12, 2)  # date du jour figée (≈ Clock.fixed)
PAGE_SIZE = 2  # petite taille de page pour forcer la pagination avec 3 événements

# Le filtre écrit en toutes lettres (et non recalculé avec build_where) : le
# test vérifie ainsi la chaîne ODSQL exacte envoyée à l'API.
EXPECTED_WHERE = (
    'location_department="Essonne"'
    " AND lastdate_end >= date'2025-12-02'"
    " AND lastdate_end <= date'2028-01-01'"
)


# =============================================================================
# Fixtures
# =============================================================================


# Fixture avec ``yield`` : le code avant ``yield`` est le setup (≈ @BeforeEach),
# la valeur produite est injectée dans le test, le code après est le teardown
# (≈ @AfterEach). Ici le ``with`` joue le rôle du teardown.
@pytest.fixture
def mocked_api() -> Iterator[responses.RequestsMock]:
    """Active le faux serveur HTTP pendant la durée d'un test.

    ≈ ``MockRestServiceServer.bindTo(restTemplate).build()``

    ``assert_all_requests_are_fired=True`` ≈ ``server.verify()`` : à la fin du
    test, ça échoue si une réponse enregistrée n'a jamais été demandée.
    Une requête NON prévue lève immédiatement ``requests.ConnectionError``.
    """
    with responses.RequestsMock(assert_all_requests_are_fired=True) as api:
        yield api


@pytest.fixture
def client() -> ApiAgendaEventSource:
    """Client réel (vraie requests.Session), avec date et taille de page figées."""
    return ApiAgendaEventSource("Essonne", page_size=PAGE_SIZE, today=lambda: TODAY)


def register_page(api: responses.RequestsMock, payload: dict, offset: int) -> None:
    """Enregistre la réponse renvoyée pour la page commençant à ``offset``.

    ≈ ``server.expect(requestTo(...)).andExpect(queryParam(...))
    .andRespond(withSuccess(json, APPLICATION_JSON))``

    ``query_param_matcher`` exige que la query string contienne EXACTEMENT ces
    paramètres. Si le client envoyait un mauvais filtre, un mauvais tri ou un
    mauvais offset, aucune réponse ne correspondrait et le test échouerait.
    Les valeurs sont des chaînes car une query string ne contient que du texte.
    """
    api.get(
        BASE_URL,
        json=payload,  # corps de la réponse ; Content-Type: application/json
        match=[
            matchers.query_param_matcher(
                {
                    "where": EXPECTED_WHERE,
                    "order_by": ORDER_BY,
                    "limit": str(PAGE_SIZE),
                    "offset": str(offset),
                }
            )
        ],
    )


# =============================================================================
# Tests
# =============================================================================


def test_fetch_events_reads_all_pages_from_endpoint(mocked_api, client, load_json_fixture):
    # ``load_json_fixture`` vient de conftest.py : injecté par nom de paramètre.
    register_page(mocked_api, load_json_fixture("openagenda/page_1.json"), offset=0)
    register_page(mocked_api, load_json_fixture("openagenda/page_2.json"), offset=2)

    events = list(client.fetch_events())

    # Les 3 événements des 2 fichiers, dans l'ordre des pages.
    assert [e.uid for e in events] == ["79620918", "62161834", "95422411"]
    # Exactement 2 appels HTTP : pas de 3e requête une fois total_count atteint.
    assert len(mocked_api.calls) == 2


def test_fetch_events_maps_fixture_json_to_model(mocked_api, client, load_json_fixture):
    register_page(mocked_api, load_json_fixture("openagenda/page_1.json"), offset=0)
    register_page(mocked_api, load_json_fixture("openagenda/page_2.json"), offset=2)

    # Compréhension de dict : {clé: valeur for ...} ≈ Collectors.toMap(uid, e -> e)
    events = {e.uid: e for e in client.fetch_events()}
    fouilles, rando, atelier = events["79620918"], events["62161834"], events["95422411"]

    # --- Fouilles de Montlhéry : le cas réel du label en chaîne simple ---
    assert fouilles.title_fr == "Les fouilles archéologiques au château de Montlhéry (91)"
    assert fouilles.attendancemode == CodedLabel(id=1, labels={"fr": "Sur place"})
    assert fouilles.keywords_fr == ()  # null dans le JSON → tuple vide
    assert fouilles.registration == (Registration(type="email", value="contact@example.org"),)
    assert fouilles.location_coordinates == GeoPoint(lat=48.633826, lon=2.271087)
    # Le HTML n'est pas nettoyé par le client (rôle du futur Cleaner).
    assert fouilles.longdescription_fr == "<p>Une archéologue vous fait découvrir les fouilles du château.</p>"

    # --- Rando : statut annulé (personnalisé dans la fixture) + liens ---
    assert rando.status is not None and rando.status.id == 6
    assert rando.status.fr == "Annulé"
    assert rando.links == ("http://www.enlargeyourparis.fr",)
    assert rando.keywords_fr == ("Rando-Patrimoine", "Maison Jean Cocteau")

    # --- Atelier : 2 créneaux, accessibilité, âge ---
    paris_ete = timezone(timedelta(hours=2))  # heure d'été +02:00
    assert atelier.timings == (
        Timing(begin=datetime(2026, 7, 2, 17, 30, tzinfo=paris_ete), end=datetime(2026, 7, 2, 19, 30, tzinfo=paris_ete)),
        Timing(begin=datetime(2026, 8, 22, 15, 0, tzinfo=paris_ete), end=datetime(2026, 8, 22, 17, 0, tzinfo=paris_ete)),
    )
    assert atelier.accessibility == ("hi", "mi")
    assert atelier.accessibility_label_fr == ("handicap auditif", "handicap moteur")
    assert (atelier.age_min, atelier.age_max) == (18, 99)  # comparaison de tuples
    assert atelier.lastdate_end == datetime(2026, 8, 22, 15, 0, tzinfo=timezone.utc)


def test_fetch_events_raises_on_http_error(mocked_api, client):
    # Le faux endpoint répond 503 : c'est le vrai ``raise_for_status()`` de
    # requests qui lève l'erreur (chemin non couvert par FakeSession).
    mocked_api.get(BASE_URL, status=503)

    # ≈ assertThrows(HttpServerErrorException.class, ...)
    with pytest.raises(requests.HTTPError, match="503"):
        list(client.fetch_events())


def test_fetch_events_rejects_total_above_limit(mocked_api, client, load_json_fixture):
    # Personnalisation EN MÉMOIRE de la fixture pour un cas limite, sans créer
    # un fichier de plus : on part de la vraie page et on gonfle total_count.
    payload = load_json_fixture("openagenda/page_1.json")
    payload["total_count"] = 10_001
    register_page(mocked_api, payload, offset=0)

    with pytest.raises(OpenAgendaError, match="10001"):
        list(client.fetch_events())
