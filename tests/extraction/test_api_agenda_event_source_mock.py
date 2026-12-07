"""Tests UNITAIRES de ``ApiAgendaEventSource`` contre un FAUX endpoint HTTP.

>>> Équivalent Spring : ``MockRestServiceServer`` (ou WireMock) + des réponses
>>> JSON chargées depuis ``src/test/resources``.

Le client utilise une VRAIE ``requests.Session``. C'est la librairie
``responses`` qui intercepte la requête au dernier moment, juste avant qu'elle
parte sur le réseau, et renvoie la réponse préparée par le test. Tout le chemin
HTTP du client (encodage de l'URL, statut, décodage JSON) est donc testé, sans
réseau.

Deux sortes de réponses :
  - ``tests/fixtures/openagenda/page_1.json`` et ``page_2.json`` : extraits d'un
    vrai appel, simplifiés et anonymisés (voir le README de ce dossier). Ils
    simulent 3 événements répartis sur 2 pages de 2 ;
  - des pages fabriquées par ``make_page`` pour les cas limites de la
    pagination (page vide, total incohérent, total à la limite…).

Ces tests tournent avec ``uv run pytest``. Le test sur la vraie API est dans
``test_api_agenda_event_source_integration.py``.
"""

from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from inspect import isabstract

import pytest
import requests

# ``responses`` : librairie de mock HTTP pour ``requests`` (dépendance de dev).
# ``matchers`` permet de dire « cette réponse ne correspond qu'à telle requête ».
import responses
from responses import matchers

from puls_events.extraction import AgendaEventSource
from puls_events.extraction.api_agenda_event_source import (
    BASE_URL,
    MAX_RESULTS,
    ORDER_BY,
    ApiAgendaEventSource,
    OpenAgendaError,
    build_where,
)
from puls_events.model import CodedLabel, GeoPoint, Registration, Timing

# --- Données attendues -------------------------------------------------------

TODAY = date(2026, 12, 2)  # date du jour figée (≈ Clock.fixed)
PAGE_SIZE = 2  # petite taille de page pour forcer la pagination avec peu d'événements

# Le filtre écrit en toutes lettres (et non recalculé avec build_where) : le
# test vérifie ainsi la chaîne ODSQL exacte envoyée à l'API.
EXPECTED_WHERE = (
    'location_department="Essonne"'
    " AND lastdate_end >= date'2025-12-02'"
    " AND lastdate_end <= date'2028-01-01'"
)


# =============================================================================
# Fixtures et fonctions utilitaires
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
    Une requête NON prévue lève immédiatement ``requests.ConnectionError`` :
    un appel HTTP en trop fait donc échouer le test.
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
    Chaque test qui appelle cette fonction vérifie donc aussi le filtre et le tri.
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


def make_page(total_count: int, uids: list[str]) -> dict:
    """Fabrique une page de réponse minimale, comme celles de l'API.

    ``make_page(5, ["0", "1"])`` → ``{"total_count": 5, "results": [{"uid": "0", …}, {"uid": "1", …}]}``
    """
    results = []
    for uid in uids:
        results.append({"uid": uid, "title_fr": f"Événement {uid}"})
    return {"total_count": total_count, "results": results}


# =============================================================================
# build_where : construction du filtre ODSQL (fonction pure, sans HTTP)
# =============================================================================


def test_build_where_uses_department_and_date_window():
    where = build_where("Essonne", today=date(2026, 12, 2))
    assert where == EXPECTED_WHERE


def test_build_where_handles_leap_year_lookback():
    # 365 jours avant le 1er mars 2024 (année bissextile) = 2 mars 2023
    # ``in`` sur des chaînes ≈ String.contains
    assert "date'2023-03-02'" in build_where("Essonne", today=date(2024, 3, 1))


def test_build_where_escapes_double_quotes():
    # Un guillemet dans la valeur ne doit pas casser la requête ODSQL.
    where = build_where('Côte "d\'Or"', today=date(2026, 12, 2))
    assert where.startswith('location_department="Côte \\"d\'Or\\""')


# =============================================================================
# Respect de l'interface
# =============================================================================


def test_client_implements_interface():
    assert isabstract(AgendaEventSource)  # la « interface » est bien abstraite
    assert issubclass(ApiAgendaEventSource, AgendaEventSource)  # ≈ implements
    # Instancier une ABC est impossible ≈ « cannot instantiate interface »
    with pytest.raises(TypeError):
        AgendaEventSource()  # type: ignore[abstract]


# =============================================================================
# Lecture des fichiers réels (fixtures)
# =============================================================================


def test_fetch_events_reads_all_pages_from_endpoint(mocked_api, client, load_json_fixture):
    # ``load_json_fixture`` vient de conftest.py : injecté par nom de paramètre.
    register_page(mocked_api, load_json_fixture("openagenda/page_1.json"), offset=0)
    register_page(mocked_api, load_json_fixture("openagenda/page_2.json"), offset=2)

    events = list(client.fetch_events())

    # Les 3 événements des 2 fichiers, dans l'ordre des pages.
    assert len(events) == 3
    assert events[0].uid == "79620918"
    assert events[1].uid == "62161834"
    assert events[2].uid == "95422411"
    # Exactement 2 appels HTTP : pas de 3e requête une fois total_count atteint.
    assert len(mocked_api.calls) == 2


def test_fetch_events_maps_fixture_json_to_model(mocked_api, client, load_json_fixture):
    register_page(mocked_api, load_json_fixture("openagenda/page_1.json"), offset=0)
    register_page(mocked_api, load_json_fixture("openagenda/page_2.json"), offset=2)

    # Range les événements par uid (≈ Collectors.toMap(uid, e -> e)).
    events = {}
    for event in client.fetch_events():
        events[event.uid] = event
    fouilles = events["79620918"]
    rando = events["62161834"]
    atelier = events["95422411"]

    # --- Fouilles de Montlhéry : le cas réel du label en chaîne simple ---
    assert fouilles.title_fr == "Les fouilles archéologiques au château de Montlhéry (91)"
    assert fouilles.attendancemode == CodedLabel(id=1, labels={"fr": "Sur place"})
    assert fouilles.keywords_fr == ()  # null dans le JSON → tuple vide
    assert fouilles.registration == (Registration(type="email", value="contact@example.org"),)
    assert fouilles.location_coordinates == GeoPoint(lat=48.633826, lon=2.271087)
    # Le HTML n'est pas nettoyé par le client (rôle de la couche chunking).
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
    assert atelier.age_min == 18
    assert atelier.age_max == 99
    assert atelier.lastdate_end == datetime(2026, 8, 22, 15, 0, tzinfo=timezone.utc)


# =============================================================================
# Pagination : cas limites
# =============================================================================


def test_fetch_events_stops_exactly_on_full_last_page(mocked_api, client):
    # 4 événements, pages de 2 : la 2e page est pleine ET la dernière.
    register_page(mocked_api, make_page(4, ["0", "1"]), offset=0)
    register_page(mocked_api, make_page(4, ["2", "3"]), offset=2)

    events = list(client.fetch_events())

    assert len(events) == 4
    # Pas de 3e requête (qui reviendrait vide) : une requête en trop ferait
    # d'ailleurs échouer le test (requête non prévue → ConnectionError).
    assert len(mocked_api.calls) == 2


def test_fetch_events_with_no_result(mocked_api, client):
    register_page(mocked_api, make_page(0, []), offset=0)

    events = list(client.fetch_events())

    assert events == []
    assert len(mocked_api.calls) == 1


def test_fetch_events_stops_if_api_returns_short_page(mocked_api, client):
    # L'API annonce 300 résultats mais n'en renvoie que 2 : on ne boucle pas
    # indéfiniment, la page vide arrête la lecture.
    register_page(mocked_api, make_page(300, ["0", "1"]), offset=0)
    register_page(mocked_api, make_page(300, []), offset=2)

    events = list(client.fetch_events())

    assert len(events) == 2
    assert len(mocked_api.calls) == 2


def test_fetch_events_accepts_total_at_limit(mocked_api, client):
    # Exactement 10 000 résultats : c'est la limite, encore acceptée.
    register_page(mocked_api, make_page(MAX_RESULTS, ["0", "1"]), offset=0)
    register_page(mocked_api, make_page(MAX_RESULTS, []), offset=2)

    events = list(client.fetch_events())

    assert len(events) == 2


def test_fetch_events_sends_timeout(mocked_api):
    client = ApiAgendaEventSource("Essonne", page_size=PAGE_SIZE, today=lambda: TODAY, timeout=5)
    register_page(mocked_api, make_page(1, ["0"]), offset=0)

    list(client.fetch_events())

    # ``req_kwargs`` : options passées par requests à l'envoi de la requête.
    assert mocked_api.calls[0].request.req_kwargs["timeout"] == 5


def test_fetch_events_is_lazy(mocked_api, client, load_json_fixture):
    # Démontre le comportement « générateur » : aucun appel HTTP tant qu'on
    # ne consomme pas, puis une page de plus seulement quand on en a besoin.
    register_page(mocked_api, load_json_fixture("openagenda/page_1.json"), offset=0)
    register_page(mocked_api, load_json_fixture("openagenda/page_2.json"), offset=2)

    iterator = client.fetch_events()
    assert len(mocked_api.calls) == 0  # l'appel seul n'a rien téléchargé

    next(iterator)  # ≈ iterator.next() : demande le 1er événement
    assert len(mocked_api.calls) == 1  # 1re page téléchargée (2 événements)

    next(iterator)  # 2e événement : il est déjà dans la 1re page
    assert len(mocked_api.calls) == 1

    next(iterator)  # 3e événement : il faut la page suivante
    assert len(mocked_api.calls) == 2


# =============================================================================
# Erreurs
# =============================================================================


def test_fetch_events_raises_on_http_error(mocked_api, client):
    # Le faux endpoint répond 503 : c'est le vrai ``raise_for_status()`` de
    # requests qui lève l'erreur.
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

    # ``match=`` vérifie aussi le message de l'exception (regex)
    with pytest.raises(OpenAgendaError, match="10001"):
        list(client.fetch_events())
