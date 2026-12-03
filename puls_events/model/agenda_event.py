"""Modèle : un événement Open Agenda tel que fourni par OpenDataSoft.

>>> Équivalent Spring : le package ``model`` (tes entités, records ou DTO).

Ce module (= ce fichier .py) ne dépend d'AUCUNE librairie externe : ni requests,
ni LangChain. Il est utilisé par toutes les couches, mais ne connaît aucune
d'elles : il ne sait pas d'où viennent les données ni où elles iront.

Les champs marqués ⭐ sont ceux utiles au RAG (texte à indexer ou métadonnées
à exposer dans les réponses). Les autres sont conservés pour être complets.

Le HTML de ``longdescription_fr`` n'est PAS nettoyé ici : c'est le rôle d'un
composant Cleaner séparé (étape suivante).

Note Python : une chaîne entre triple guillemets placée en tout début de fichier,
de classe ou de fonction s'appelle une *docstring*. C'est l'équivalent de la
Javadoc, mais elle est accessible à l'exécution (``AgendaEvent.__doc__``).
"""

# Rend toutes les annotations de type « paresseuses » (évaluées seulement si on
# les demande). Concrètement : on peut écrire ``-> AgendaEvent`` à l'intérieur de
# la classe AgendaEvent avant qu'elle soit entièrement définie. En Java ce
# problème n'existe pas car le compilateur voit tout le fichier d'un coup.
from __future__ import annotations

# --- Imports -----------------------------------------------------------------
# ``import json`` importe le module entier (on écrit ensuite json.loads(...)).
# ``from X import Y`` importe un nom précis, comme ``import java.util.List``.
# json, dataclasses, datetime et typing font partie de la bibliothèque standard
# (rien à déclarer dans pyproject.toml, comme java.util.*).
import json
from collections.abc import Mapping  # ≈ interface java.util.Map (lecture seule)
from dataclasses import dataclass  # génère constructeur / equals / hashCode / toString
from datetime import datetime  # ≈ OffsetDateTime quand il porte un fuseau (tzinfo)
from typing import Any  # ≈ Object : « n'importe quel type »


# =============================================================================
# Objets-valeurs (Value Objects)
# =============================================================================
#
# ``@dataclass(frozen=True)`` est l'équivalent le plus proche d'un ``record`` Java
# (ou d'une classe Lombok ``@Value``) :
#   - le constructeur ``__init__`` est généré à partir des champs déclarés ;
#   - ``__eq__`` (equals) compare champ par champ ;
#   - ``__repr__`` (toString) est généré ;
#   - ``frozen=True`` interdit toute réaffectation après construction
#     (``event.uid = "x"`` lève une exception) → objet immuable.
#
# Les lignes ``lat: float`` ne sont PAS des variables de classe statiques : dans
# une dataclass, ce sont des déclarations de champs d'instance (comme les
# composants d'un record : ``record GeoPoint(double lat, double lon)``).
#
# Les types (``float``, ``str``…) sont des *type hints* : Python ne les vérifie
# PAS à l'exécution. Ils servent à l'IDE (PyCharm) et aux outils comme mypy,
# un peu comme si javac n'était qu'un linter optionnel.


@dataclass(frozen=True)
class GeoPoint:
    """Coordonnées GPS du lieu. ≈ ``record GeoPoint(double lat, double lon)``."""

    lat: float
    lon: float


@dataclass(frozen=True)
class Timing:
    """Un créneau de l'événement (champ ``timings``).

    Un même événement peut avoir plusieurs créneaux (ex. une expo ouverte
    chaque samedi) : AgendaEvent en contient donc un tuple.
    """

    begin: datetime
    end: datetime


@dataclass(frozen=True)
class CodedLabel:
    """Valeur codée avec libellés traduits (champs ``status``, ``attendancemode``).

    Exemple brut : ``{"id": 1, "label": {"fr": "Programmé", "en": "Scheduled"}}``.
    ≈ une enum Java avec un ``Map<String, String>`` de traductions.
    """

    id: int
    labels: Mapping[str, str]  # ≈ Map<String, String> (code langue → libellé)

    # ``@property`` transforme une méthode en « attribut calculé » : on écrit
    # ``status.fr`` (sans parenthèses) et Python appelle la méthode.
    # ≈ un getter ``getFr()`` que l'on appellerait comme un champ.
    #
    # ``self`` est l'équivalent de ``this``, mais il est EXPLICITE en Python :
    # toute méthode d'instance le reçoit en premier paramètre.
    #
    # ``str | None`` signifie « str ou None » ≈ ``@Nullable String`` /
    # ``Optional<String>``. ``None`` est le ``null`` de Python.
    @property
    def fr(self) -> str | None:
        # dict.get(clé) renvoie None si la clé est absente (≈ Map.get en Java),
        # alors que dict[clé] lèverait KeyError.
        return self.labels.get("fr")


@dataclass(frozen=True)
class Registration:
    """Moyen d'inscription (champ ``registration``) : link, phone, email…"""

    type: str  # "link", "phone", "email"…
    value: str  # l'URL, le numéro ou l'adresse


# =============================================================================
# Entité principale
# =============================================================================


@dataclass(frozen=True)
class AgendaEvent:
    """Un événement public Open Agenda (dataset ``evenements-publics-openagenda``).

    Reprend les 57 champs de l'API, avec des types riches (datetime, tuples,
    objets-valeurs) au lieu des chaînes brutes.

    Choix des types :
      - ``tuple[str, ...]`` = séquence immuable de str de longueur quelconque
        ≈ ``List.copyOf(...)`` en Java. On préfère tuple à list car la
        dataclass est frozen : une list resterait modifiable de l'intérieur.
      - ``X | None`` = champ facultatif (null possible).
    """

    # --- Identité ---
    uid: str  # ⭐ identifiant unique (≈ @Id)
    slug: str | None
    canonicalurl: str | None  # ⭐ lien vers la fiche, à citer dans les réponses

    # --- Contenu textuel ---
    title_fr: str | None  # ⭐
    description_fr: str | None  # ⭐
    longdescription_fr: str | None  # ⭐ HTML brut, nettoyé plus tard par le Cleaner
    conditions_fr: str | None  # ⭐ tarifs / conditions d'accès
    keywords_fr: tuple[str, ...]  # ⭐

    # --- Images ---
    image: str | None
    imagecredits: str | None
    thumbnail: str | None
    originalimage: str | None

    # --- Dates ---
    # Les datetime portent le fuseau (+00:00) : ce sont des « aware datetimes »,
    # ≈ OffsetDateTime. Un datetime sans fuseau ≈ LocalDateTime.
    updatedat: datetime | None
    daterange_fr: str | None  # ⭐ dates lisibles ("Mardi 2 décembre 2025, 09h30")
    firstdate_begin: datetime | None  # ⭐
    firstdate_end: datetime | None
    lastdate_begin: datetime | None
    lastdate_end: datetime | None  # ⭐ sert au filtre et au tri côté API
    timings: tuple[Timing, ...]  # ⭐

    # --- Accessibilité ---
    accessibility: tuple[str, ...]  # codes : pi, hi, mi, vi…
    accessibility_label_fr: tuple[str, ...]  # ⭐

    # --- Lieu ---
    location_uid: str | None
    location_coordinates: GeoPoint | None  # ⭐
    location_name: str | None  # ⭐
    location_address: str | None  # ⭐
    location_district: str | None
    location_insee: str | None
    location_postalcode: str | None  # ⭐
    location_city: str | None  # ⭐
    location_department: str | None  # ⭐
    location_region: str | None
    location_countrycode: str | None
    location_image: str | None
    location_imagecredits: str | None
    location_phone: str | None
    location_website: str | None
    location_links: tuple[str, ...]
    location_tags: tuple[str, ...]  # ⭐ ("Parc", "Monument historique"…)
    location_description_fr: str | None
    location_access_fr: str | None  # ⭐ comment s'y rendre

    # --- Modalités ---
    attendancemode: CodedLabel | None  # ⭐ sur place / en ligne / mixte
    onlineaccesslink: str | None  # ⭐
    status: CodedLabel | None  # ⭐ programmé / annulé / reporté…
    age_min: int | None  # ⭐
    age_max: int | None  # ⭐

    # --- Agenda d'origine & contributeur ---
    originagenda_title: str | None  # ⭐
    originagenda_uid: str | None
    contributor_email: str | None
    contributor_contactnumber: str | None
    contributor_contactname: str | None
    contributor_contactposition: str | None
    contributor_organization: str | None

    # --- Divers ---
    category: str | None
    country_fr: str | None
    registration: tuple[Registration, ...]  # ⭐
    links: tuple[str, ...]

    # -------------------------------------------------------------------------
    # Méthode de fabrique (factory)
    # -------------------------------------------------------------------------
    # ``@classmethod`` ≈ méthode ``static`` Java, à ceci près qu'elle reçoit la
    # classe elle-même en premier paramètre (``cls``, comme ``self`` pour
    # l'instance). ``cls(...)`` appelle donc le constructeur d'AgendaEvent.
    # Usage : ``AgendaEvent.from_record(json_dict)``
    # ≈ ``AgendaEvent.of(JsonNode)`` ou un mapper DTO → entité (MapStruct,
    # Jackson @JsonCreator). Ici pas de DTO intermédiaire : le JSON de l'API est
    # déjà un dict Python, on le mappe directement vers l'objet du modèle.
    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> AgendaEvent:
        """Construit un événement à partir d'un enregistrement brut de l'API.

        Les champs JSON encodés en chaîne (timings, status, attendancemode,
        registration, links) sont décodés ; les champs multivalués séparés
        par ';' sont découpés en tuples.
        """
        r = record  # alias court, pour la lisibilité des 57 lignes qui suivent

        # Appel du constructeur avec des *arguments nommés* (``uid=...``) :
        # l'ordre n'a pas d'importance et chaque valeur est explicitement
        # rattachée à son champ, un peu comme un Builder Lombok.
        #
        # ``r["uid"]``   → obligatoire : lève KeyError si absent.
        # ``r.get("x")`` → facultatif : renvoie None si absent.
        return cls(
            uid=str(r["uid"]),  # str(...) convertit (ex. un int) en chaîne ≈ String.valueOf
            slug=r.get("slug"),
            canonicalurl=r.get("canonicalurl"),
            title_fr=r.get("title_fr"),
            description_fr=r.get("description_fr"),
            longdescription_fr=r.get("longdescription_fr"),
            conditions_fr=r.get("conditions_fr"),
            keywords_fr=_to_tuple(r.get("keywords_fr")),
            image=r.get("image"),
            imagecredits=r.get("imagecredits"),
            thumbnail=r.get("thumbnail"),
            originalimage=r.get("originalimage"),
            updatedat=_to_datetime(r.get("updatedat")),
            daterange_fr=r.get("daterange_fr"),
            firstdate_begin=_to_datetime(r.get("firstdate_begin")),
            firstdate_end=_to_datetime(r.get("firstdate_end")),
            lastdate_begin=_to_datetime(r.get("lastdate_begin")),
            lastdate_end=_to_datetime(r.get("lastdate_end")),
            timings=_parse_timings(r.get("timings")),
            accessibility=_to_tuple(r.get("accessibility")),
            accessibility_label_fr=_to_tuple(r.get("accessibility_label_fr")),
            location_uid=r.get("location_uid"),
            location_coordinates=_parse_geopoint(r.get("location_coordinates")),
            location_name=r.get("location_name"),
            location_address=r.get("location_address"),
            location_district=r.get("location_district"),
            location_insee=r.get("location_insee"),
            location_postalcode=r.get("location_postalcode"),
            location_city=r.get("location_city"),
            location_department=r.get("location_department"),
            location_region=r.get("location_region"),
            location_countrycode=r.get("location_countrycode"),
            location_image=r.get("location_image"),
            location_imagecredits=r.get("location_imagecredits"),
            location_phone=r.get("location_phone"),
            location_website=r.get("location_website"),
            location_links=_to_tuple(r.get("location_links")),
            location_tags=_to_tuple(r.get("location_tags")),
            location_description_fr=r.get("location_description_fr"),
            location_access_fr=r.get("location_access_fr"),
            attendancemode=_parse_coded_label(r.get("attendancemode")),
            onlineaccesslink=r.get("onlineaccesslink"),
            status=_parse_coded_label(r.get("status")),
            age_min=r.get("age_min"),
            age_max=r.get("age_max"),
            originagenda_title=r.get("originagenda_title"),
            originagenda_uid=r.get("originagenda_uid"),
            contributor_email=r.get("contributor_email"),
            contributor_contactnumber=r.get("contributor_contactnumber"),
            contributor_contactname=r.get("contributor_contactname"),
            contributor_contactposition=r.get("contributor_contactposition"),
            contributor_organization=r.get("contributor_organization"),
            category=r.get("category"),
            country_fr=r.get("country_fr"),
            registration=_parse_registration(r.get("registration")),
            links=_parse_links(r.get("links")),
        )


# =============================================================================
# Fonctions de parsing (privées au module)
# =============================================================================
#
# En Python, une fonction peut vivre directement dans un module, hors de toute
# classe (≈ méthodes ``private static`` d'une classe utilitaire).
#
# Le préfixe ``_`` est une CONVENTION signifiant « privé, ne pas utiliser hors
# de ce module ». Python n'a pas de mot-clé private : rien n'empêche
# techniquement l'accès, mais l'IDE et les linters le signalent.


def _load_json(value: Any) -> Any:
    """Décode un champ JSON encodé en chaîne ; ``None``/"" → ``None``.

    Certains champs de l'API (timings, status…) contiennent du JSON *sérialisé
    dans une chaîne* : ``"timings": "[{\\"begin\\": ...}]"``. Il faut donc un
    deuxième décodage (≈ ``objectMapper.readValue(str, ...)``).
    """
    if value is None or value == "":
        return None
    # isinstance(x, str) ≈ ``x instanceof String``
    if isinstance(value, str):
        return json.loads(value)  # json.loads : chaîne → dict / list
    return value  # déjà décodé : on le renvoie tel quel


def _to_datetime(value: str | None) -> datetime | None:
    # Expression conditionnelle Python : ``A if condition else B``
    # ≈ opérateur ternaire Java ``condition ? A : B``.
    # ``if value`` est faux pour None ET pour "" (notion de « truthiness » :
    # None, "", 0, [], {} sont considérés comme faux).
    # fromisoformat ≈ OffsetDateTime.parse(...) pour "2025-12-02T08:30:00+00:00".
    return datetime.fromisoformat(value) if value else None


def _to_tuple(value: Any, sep: str = ";") -> tuple[str, ...]:
    """Liste JSON ou chaîne 'a;b;c' → tuple de chaînes non vides.

    ``sep: str = ";"`` est un paramètre avec valeur par défaut : Python n'a pas
    de surcharge de méthodes, on utilise des valeurs par défaut à la place.
    """
    if not value:
        return ()  # tuple vide ≈ List.of()
    # L'API renvoie soit une vraie liste JSON (keywords_fr), soit une chaîne
    # "a;b;c" (location_tags) : on normalise les deux cas.
    items = value.split(sep) if isinstance(value, str) else value
    # Ce qui suit est une *expression génératrice* (generator expression) :
    #   tuple(f(s) for s in items if cond(s))
    # ≈ items.stream().filter(cond).map(f).toList()
    return tuple(s.strip() for s in items if s and s.strip())


def _parse_geopoint(value: Mapping[str, float] | None) -> GeoPoint | None:
    if not value:
        return None
    return GeoPoint(lat=float(value["lat"]), lon=float(value["lon"]))


def _parse_timings(value: Any) -> tuple[Timing, ...]:
    # ``X or []`` : si X est None (ou vide), on prend [] à la place.
    # ≈ Optional.ofNullable(x).orElse(List.of())
    data = _load_json(value) or []
    return tuple(
        Timing(begin=datetime.fromisoformat(t["begin"]), end=datetime.fromisoformat(t["end"]))
        for t in data
    )


def _parse_coded_label(value: Any) -> CodedLabel | None:
    data = _load_json(value)
    if not data:
        return None
    label = data.get("label") or {}
    # Cas réel découvert par le test d'intégration : certains agendas
    # fournissent ``"label": "Sur place"`` (simple chaîne) au lieu d'un dict de
    # traductions. On le normalise en {"fr": "Sur place"}.
    labels = {"fr": label} if isinstance(label, str) else dict(label)
    return CodedLabel(id=int(data["id"]), labels=labels)


def _parse_registration(value: Any) -> tuple[Registration, ...]:
    data = _load_json(value) or []
    return tuple(Registration(type=str(item["type"]), value=str(item["value"])) for item in data)


def _parse_links(value: Any) -> tuple[str, ...]:
    """``[{"link": "...", "data": {...}}]`` → tuple des URLs.

    ``data`` contient du HTML d'embed (iframe YouTube…) inutile pour le RAG :
    on ne garde que l'URL.
    """
    data = _load_json(value) or []
    return tuple(item["link"] for item in data if item.get("link"))
