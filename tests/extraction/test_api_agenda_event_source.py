"""Tests du client Open Agenda.

>>> Équivalent Spring : tests unitaires d'un client REST avec un faux
>>> RestTemplate (ou ``MockRestServiceServer``), plus un test d'intégration.

Deux familles de tests :
  1. Unitaires (rapides, sans réseau) : on injecte un ``FakeSession`` à la place
     de ``requests.Session``. Pas besoin de Mockito : grâce au *duck typing*,
     n'importe quel objet qui possède une méthode ``get(url, params, timeout)``
     convient (« si ça marche comme un canard… »).
  2. Intégration (``@pytest.mark.integration``) : appelle la vraie API.
     Exclu par défaut via ``addopts = "-m 'not integration'"`` dans
     pyproject.toml ≈ ``@Tag("integration")`` + ``excludedGroups`` de Surefire.
     Lancement explicite : ``uv run pytest -m integration -v``.
"""

from datetime import date, datetime, timezone
from inspect import isabstract

import pytest

from puls_events.extraction import AgendaEventSource
from puls_events.extraction.api_agenda_event_source import (
    MAX_RESULTS,
    ORDER_BY,
    ApiAgendaEventSource,
    OpenAgendaError,
    build_where,
)
from puls_events.model import AgendaEvent

# =============================================================================
# Doubles de test (stubs écrits à la main)
# =============================================================================
# Pas d'héritage de requests.Session : ces classes imitent seulement les
# méthodes réellement utilisées par le client (get, json, raise_for_status).


class FakeResponse:
    """Imite ``requests.Response`` (≈ ResponseEntity)."""

    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Sert une base d'enregistrements en respectant limit/offset, et trace les appels.

    ≈ un stub + un ArgumentCaptor Mockito : ``self.calls`` garde chaque requête
    pour qu'on puisse vérifier les paramètres envoyés.
    """

    def __init__(self, records, total_count=None, status_code=200):
        self.records = records
        # Par défaut, total_count = nombre réel d'enregistrements ; certains
        # tests le forcent pour simuler une API incohérente ou > 10 000.
        self.total_count = len(records) if total_count is None else total_count
        self.status_code = status_code
        self.calls = []  # liste des appels reçus

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params), "timeout": timeout})
        offset, limit = params["offset"], params["limit"]  # déballage de tuple
        # Slicing : liste[a:b] = sous-liste de l'index a (inclus) à b (exclu)
        # ≈ list.subList(a, min(b, size)) — sans IndexOutOfBounds si b dépasse.
        page = self.records[offset : offset + limit]
        return FakeResponse({"total_count": self.total_count, "results": page}, self.status_code)


def records(n):
    """Génère n enregistrements minimaux (uid "0", "1", …).

    Syntaxe ``[expr for i in range(n)]`` = *list comprehension*
    ≈ IntStream.range(0, n).mapToObj(i -> ...).toList().
    """
    return [{"uid": str(i), "title_fr": f"Événement {i}"} for i in range(n)]


def make_client(session, **kwargs):
    """Client branché sur un FakeSession, avec une date du jour figée.

    ``lambda: date(2026, 12, 2)`` ≈ ``() -> LocalDate.of(2026, 12, 2)`` : une
    fonction anonyme sans paramètre, équivalente à ``Clock.fixed(...)``.
    ``**kwargs`` transmet tels quels les autres arguments nommés (timeout…).
    """
    return ApiAgendaEventSource(session=session, today=lambda: date(2026, 12, 2), **kwargs)


# =============================================================================
# build_where : construction du filtre ODSQL
# =============================================================================


def test_build_where_uses_department_and_date_window():
    where = build_where("Essonne", today=date(2026, 12, 2))
    assert where == (
        'location_department="Essonne"'
        " AND lastdate_end >= date'2025-12-02'"
        " AND lastdate_end <= date'2028-01-01'"
    )


def test_build_where_handles_leap_year_lookback():
    # 365 jours avant le 1er mars 2024 (année bissextile) = 2 mars 2023
    # ``in`` sur des chaînes ≈ String.contains
    assert "date'2023-03-02'" in build_where("Essonne", today=date(2024, 3, 1))


def test_build_where_escapes_double_quotes():
    # Un guillemet dans la valeur ne doit pas casser la requête ODSQL.
    where = build_where('Côte "d\'Or"', today=date(2026, 12, 2))
    assert where.startswith('location_department="Côte \\"d\'Or\\""')


# =============================================================================
# Respect de l'interface + pagination
# =============================================================================


def test_client_implements_interface():
    assert isabstract(AgendaEventSource)  # la « interface » est bien abstraite
    assert issubclass(ApiAgendaEventSource, AgendaEventSource)  # ≈ implements
    # Instancier une ABC est impossible ≈ « cannot instantiate interface »
    with pytest.raises(TypeError):
        AgendaEventSource()  # type: ignore[abstract]


def test_fetch_events_paginates_over_all_pages():
    session = FakeSession(records(250))
    # list(iterateur) consomme tout le générateur ≈ stream.toList()
    events = list(make_client(session).fetch_events())

    assert [e.uid for e in events] == [str(i) for i in range(250)]
    # all(...) ≈ stream.allMatch(...)
    assert all(isinstance(e, AgendaEvent) for e in events)
    # 250 enregistrements → 3 pages : offsets 0, 100, 200
    assert [c["params"]["offset"] for c in session.calls] == [0, 100, 200]
    assert all(c["params"]["limit"] == 100 for c in session.calls)


def test_fetch_events_stops_exactly_on_full_last_page():
    session = FakeSession(records(200))
    assert len(list(make_client(session).fetch_events())) == 200
    assert len(session.calls) == 2  # pas de 3e requête vide


def test_fetch_events_sends_filter_and_order():
    session = FakeSession(records(1))
    list(make_client(session, timeout=5).fetch_events())

    params = session.calls[0]["params"]
    assert params["where"] == build_where("Essonne", today=date(2026, 12, 2))
    # Comparaison chaînée : a == b == c ≈ a.equals(b) && b.equals(c)
    assert params["order_by"] == ORDER_BY == "lastdate_end, uid"
    assert session.calls[0]["timeout"] == 5


def test_fetch_events_with_no_result():
    session = FakeSession([])
    assert list(make_client(session).fetch_events()) == []
    assert len(session.calls) == 1


def test_fetch_events_stops_if_api_returns_short_page():
    # total annoncé > réalité : on ne boucle pas indéfiniment
    session = FakeSession(records(150), total_count=300)
    assert len(list(make_client(session).fetch_events())) == 150


def test_fetch_events_raises_when_total_exceeds_limit():
    session = FakeSession(records(10), total_count=MAX_RESULTS + 1)
    # ``match=`` vérifie aussi le message de l'exception (regex)
    # ≈ assertThat(ex.getMessage()).contains("10001")
    with pytest.raises(OpenAgendaError, match="10001"):
        list(make_client(session).fetch_events())


def test_fetch_events_accepts_total_at_limit():
    session = FakeSession(records(10), total_count=MAX_RESULTS)
    assert len(list(make_client(session).fetch_events())) == 10


def test_fetch_events_propagates_http_errors():
    session = FakeSession(records(10), status_code=500)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        list(make_client(session).fetch_events())


def test_fetch_events_is_lazy():
    # Démontre le comportement « générateur » : aucun appel HTTP tant qu'on
    # ne consomme pas, puis une seule page pour le premier élément.
    session = FakeSession(records(250))
    iterator = make_client(session).fetch_events()
    assert session.calls == []
    next(iterator)  # ≈ iterator.next()
    assert len(session.calls) == 1


# =============================================================================
# Intégration (vraie API, réseau requis)
# =============================================================================


# Le « mark » est une étiquette déclarée dans pyproject.toml ([tool.pytest]
# markers) ≈ @Tag("integration") en JUnit 5.
@pytest.mark.integration
def test_real_api_returns_essonne_events_in_window():
    today = date.today()
    events = list(ApiAgendaEventSource("Essonne").fetch_events())

    assert events, "aucun événement renvoyé par l'API"  # liste vide = faux
    uids = [e.uid for e in events]
    # set(...) supprime les doublons ≈ new HashSet<>(uids)
    assert len(uids) == len(set(uids)), "doublons dans la pagination"

    # Bornes de la fenêtre en datetime UTC, pour comparer aux lastdate_end.
    lower = datetime.combine(date.fromordinal(today.toordinal() - 365), datetime.min.time(), timezone.utc)
    upper = datetime(2028, 1, 1, tzinfo=timezone.utc)
    for event in events:
        assert event.location_department == "Essonne"
        assert event.lastdate_end is not None
        # Comparaison chaînée ≈ !lower.isAfter(x) && !x.isAfter(upper)
        assert lower <= event.lastdate_end <= upper

    ends = [e.lastdate_end for e in events]
    assert ends == sorted(ends), "tri lastdate_end non respecté"
    # print visible seulement avec ``pytest -s`` (sinon pytest capture la sortie)
    print(f"\n{len(events)} événements récupérés")
