"""Tests unitaires du modèle AgendaEvent (sans réseau).

>>> Équivalent Spring : une classe de test JUnit 5 sur ton entité / ton mapper.

Comment pytest trouve les tests (pas d'annotation @Test) :
  - fichiers nommés ``test_*.py`` dans le dossier ``tests/`` (configuré dans
    pyproject.toml : ``testpaths``) ;
  - fonctions nommées ``test_*`` → chacune est un test.
Pas besoin de classe de test : une simple fonction suffit.

Assertions : on utilise le mot-clé ``assert`` de Python. pytest réécrit ces
assert pour afficher un diff détaillé en cas d'échec (≈ AssertJ sans API).
"""

from datetime import datetime, timedelta, timezone

import pytest

from puls_events.model import AgendaEvent, CodedLabel, GeoPoint, Registration, Timing


# ``**overrides`` récupère tous les arguments nommés supplémentaires dans un dict
# (≈ varargs, mais nommés). Appel : make_record(age_min=3, status=None).
# C'est un « Object Mother » / test data builder : un enregistrement valide par
# défaut, dont on surcharge seulement ce qui intéresse le test.
def make_record(**overrides):
    """Enregistrement brut calqué sur une vraie réponse de l'API."""
    record = {
        "uid": "34528679",
        "slug": "challenge-forindustrie-953465",
        "canonicalurl": "https://openagenda.com/semaine-industrie-2025/events/challenge-forindustrie-953465",
        "title_fr": "Challenge Forindustrie",
        "description_fr": "Un outil pédagogique.",
        "longdescription_fr": "<p>Un outil <b>pédagogique</b>.</p>",
        "conditions_fr": "Entrée gratuite",
        "keywords_fr": ["La semaine de l'industrie", "Découverte secteur / métier"],
        "image": "https://cdn.openagenda.com/main/x.base.image.jpg",
        "imagecredits": None,
        "thumbnail": "https://cdn.openagenda.com/main/x.thumb.image.jpg",
        "originalimage": "https://cdn.openagenda.com/main/x.full.image.jpg",
        "updatedat": "2025-10-26T18:03:22+00:00",
        "daterange_fr": "Mardi 2 décembre 2025, 09h30",
        "firstdate_begin": "2025-12-02T08:30:00+00:00",
        "firstdate_end": "2025-12-02T10:30:00+00:00",
        "lastdate_begin": "2025-12-02T08:30:00+00:00",
        "lastdate_end": "2025-12-02T10:30:00+00:00",
        "timings": '[{"begin": "2025-12-02T09:30:00+01:00", "end": "2025-12-02T11:30:00+01:00"}]',
        "accessibility": "pi;hi;mi;vi",
        "accessibility_label_fr": ["handicap psychique", "handicap auditif"],
        "location_uid": "22219947",
        "location_coordinates": {"lon": 2.148494, "lat": 48.429077},
        "location_name": "Étampes - Agence Etampes",
        "location_address": "91150 Étampes",
        "location_district": "Les Hautes Garces",
        "location_insee": None,
        "location_postalcode": "91150",
        "location_city": "Étampes",
        "location_department": "Essonne",
        "location_region": "Ile-de-France",
        "location_countrycode": "fr",
        "location_image": None,
        "location_imagecredits": None,
        "location_phone": None,
        "location_website": None,
        "location_links": "https://facebook.com/x;https://instagram.com/x",
        "location_tags": "Parc;Monument historique",
        "location_description_fr": None,
        "location_access_fr": None,
        "attendancemode": '{"id": 1, "label": {"fr": "Sur place", "en": "In situ"}}',
        "onlineaccesslink": None,
        "status": '{"id": 1, "label": {"fr": "Programm\\u00e9", "en": "Scheduled"}}',
        "age_min": 7,
        "age_max": None,
        "originagenda_title": "Semaine de l'industrie 2025",
        "originagenda_uid": "9464342",
        "contributor_email": None,
        "contributor_contactnumber": None,
        "contributor_contactname": None,
        "contributor_contactposition": None,
        "contributor_organization": None,
        "category": None,
        "country_fr": "France (Métropole)",
        "registration": '[{"type": "link", "value": "https://example.org/inscription"}]',
        "links": '[{"link": "https://youtu.be/abc", "data": {"html": "<iframe></iframe>"}}]',
    }
    record.update(overrides)  # ≈ map.putAll(overrides)
    return record


def test_from_record_maps_plain_fields():
    event = AgendaEvent.from_record(make_record())

    assert event.uid == "34528679"
    assert event.title_fr == "Challenge Forindustrie"
    assert event.location_city == "Étampes"
    assert event.location_department == "Essonne"
    assert event.age_min == 7
    assert event.age_max is None
    assert event.keywords_fr == ("La semaine de l'industrie", "Découverte secteur / métier")


def test_from_record_keeps_html_untouched():
    event = AgendaEvent.from_record(make_record())
    assert event.longdescription_fr == "<p>Un outil <b>pédagogique</b>.</p>"


def test_from_record_parses_dates():
    # Les datetime sont comparés avec leur fuseau : +00:00 → timezone.utc
    event = AgendaEvent.from_record(make_record())
    assert event.lastdate_end == datetime(2025, 12, 2, 10, 30, tzinfo=timezone.utc)
    assert event.updatedat == datetime(2025, 10, 26, 18, 3, 22, tzinfo=timezone.utc)


def test_from_record_parses_json_string_fields():
    event = AgendaEvent.from_record(make_record())

    # Les timings sont en heure de Paris (+01:00 en hiver) ≈ ZoneOffset.ofHours(1)
    paris = timezone(timedelta(hours=1))
    assert event.timings == (
        Timing(begin=datetime(2025, 12, 2, 9, 30, tzinfo=paris), end=datetime(2025, 12, 2, 11, 30, tzinfo=paris)),
    )
    # "Programm\u00e9" (échappement unicode JSON) est bien décodé en "Programmé".
    # Les dataclasses comparent champ par champ (equals généré).
    assert event.status == CodedLabel(id=1, labels={"fr": "Programmé", "en": "Scheduled"})
    assert event.status.fr == "Programmé"
    assert event.attendancemode is not None and event.attendancemode.fr == "Sur place"
    assert event.registration == (Registration(type="link", value="https://example.org/inscription"),)
    assert event.links == ("https://youtu.be/abc",)


def test_from_record_accepts_plain_string_label():
    # Variante rencontrée sur la vraie API : "label" est une chaîne, pas un dict
    event = AgendaEvent.from_record(make_record(attendancemode='{"id": 1, "label": "Sur place"}'))
    assert event.attendancemode == CodedLabel(id=1, labels={"fr": "Sur place"})


def test_from_record_splits_multivalued_fields():
    event = AgendaEvent.from_record(make_record())
    assert event.accessibility == ("pi", "hi", "mi", "vi")
    assert event.accessibility_label_fr == ("handicap psychique", "handicap auditif")
    assert event.location_tags == ("Parc", "Monument historique")
    assert event.location_links == ("https://facebook.com/x", "https://instagram.com/x")


def test_from_record_parses_coordinates():
    event = AgendaEvent.from_record(make_record())
    assert event.location_coordinates == GeoPoint(lat=48.429077, lon=2.148494)


# ``@pytest.mark.parametrize`` ≈ ``@ParameterizedTest @ValueSource`` de JUnit 5 :
# le test est exécuté une fois par valeur (ici None puis ""), et le paramètre
# ``empty`` de la fonction reçoit la valeur. Le rapport affiche
# ``[None]`` et ``[]`` comme deux tests distincts.
@pytest.mark.parametrize("empty", [None, ""])
def test_from_record_handles_empty_optional_fields(empty):
    record = make_record(
        timings=empty,
        status=empty,
        attendancemode=empty,
        registration=empty,
        links=empty,
        keywords_fr=None,
        accessibility=empty,
        location_tags=empty,
        location_coordinates=None,
        lastdate_end=empty,
    )
    event = AgendaEvent.from_record(record)

    assert event.timings == ()
    assert event.status is None
    assert event.attendancemode is None
    assert event.registration == ()
    assert event.links == ()
    assert event.keywords_fr == ()
    assert event.accessibility == ()
    assert event.location_tags == ()
    assert event.location_coordinates is None
    assert event.lastdate_end is None


# Seul "uid" est obligatoire : tout le reste peut être absent du JSON.
def test_from_record_tolerates_missing_keys():
    event = AgendaEvent.from_record({"uid": 42})
    assert event.uid == "42"
    assert event.title_fr is None
    assert event.timings == ()


def test_agenda_event_is_frozen():
    event = AgendaEvent.from_record(make_record())
    # ``with pytest.raises(X):`` ≈ ``assertThrows(X.class, () -> ...)`` :
    # le test échoue si le bloc indenté ne lève PAS l'exception attendue.
    # frozen=True lève FrozenInstanceError (sous-classe d'AttributeError).
    with pytest.raises(AttributeError):
        # « type: ignore » dit à l'analyseur de types d'ignorer l'erreur
        # volontaire sur cette ligne.
        event.title_fr = "autre"  # type: ignore[misc]
