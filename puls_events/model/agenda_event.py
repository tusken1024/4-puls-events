"""Modèle : un événement Open Agenda tel que fourni par OpenDataSoft.

Ce module (= ce fichier .py) ne dépend d'AUCUNE librairie externe : ni requests,
ni LangChain. Il est utilisé par toutes les couches, mais ne connaît aucune
d'elles : il ne sait pas d'où viennent les données ni où elles iront.

Les champs marqués ⭐ sont ceux utiles au RAG (texte à indexer ou métadonnées
à exposer dans les réponses). Les autres sont conservés pour être complets.

Le HTML de ``longdescription_fr`` n'est PAS nettoyé ici : c'est le rôle d'un
composant Cleaner séparé (étape suivante).

Note Python : une chaîne entre triple guillemets placée en tout début de fichier,
de classe ou de fonction s'appelle une *docstring* : c'est la documentation de
l'élément, lisible aussi à l'exécution (``AgendaEvent.__doc__``).
"""

# Rend toutes les annotations de type « paresseuses » (évaluées seulement si on
# les demande). Concrètement : on peut écrire ``-> AgendaEvent`` à l'intérieur de
# la classe AgendaEvent avant qu'elle soit entièrement définie.
from __future__ import annotations

# ``import json`` importe le module entier (on écrit ensuite json.loads(...)).
# ``from X import Y`` importe un nom précis (on écrit ensuite Y directement).
# Tous ces modules font partie de la bibliothèque standard de Python : rien à
# déclarer dans pyproject.toml.
import json
from collections.abc import Mapping  # dictionnaire en lecture seule (type d'annotation)
from dataclasses import dataclass  # génère constructeur, comparaison (==) et affichage
from datetime import datetime  # date + heure, avec fuseau horaire si présent
from typing import Any  # « n'importe quel type »

# =============================================================================
# Objets-valeurs (Value Objects)
# =============================================================================
#
# ``@dataclass(frozen=True)`` génère automatiquement le code répétitif d'une
# classe de données :
#   - le constructeur ``__init__`` est généré à partir des champs déclarés ;
#   - ``__eq__`` (opérateur ``==``) compare champ par champ ;
#   - ``__repr__`` (affichage avec print) est généré ;
#   - ``frozen=True`` interdit toute réaffectation après construction
#     (``event.uid = "x"`` lève une exception) → objet immuable.
#
# Les lignes ``lat: float`` déclarent les champs de chaque instance : avec
# ``@dataclass``, ce ne sont PAS des variables partagées par toute la classe.
#
# Les types (``float``, ``str``…) sont des *type hints* : Python ne les vérifie
# PAS à l'exécution. Ils servent à l'éditeur (PyCharm, VS Code) et aux outils
# de vérification comme mypy.


@dataclass(frozen=True)
class GeoPoint:
    """Coordonnées GPS du lieu."""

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
    """

    id: int
    labels: Mapping[str, str]  # code langue → libellé, ex. {"fr": "Programmé"}

    # ``@property`` transforme une méthode en « attribut calculé » : on écrit
    # ``status.fr`` (sans parenthèses) et Python appelle la méthode.
    #
    # ``self`` désigne l'objet courant. Il est EXPLICITE en Python : toute
    # méthode d'instance le reçoit en premier paramètre.
    #
    # ``str | None`` signifie « une str, ou None » (None = absence de valeur).
    @property
    def fr(self) -> str | None:
        # dict.get(clé) renvoie None si la clé est absente,
        # alors que dict[clé] lèverait une erreur KeyError.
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
      - ``tuple[str, ...]`` = séquence immuable de str, de longueur quelconque.
        On préfère tuple à list car la dataclass est frozen : une list
        resterait modifiable de l'intérieur (``event.keywords_fr.append(...)``).
      - ``X | None`` = champ facultatif (peut valoir None).
    """

    # --- Identité ---
    uid: str  # ⭐ identifiant unique de l'événement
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
    # Les datetime portent le fuseau horaire (+00:00) : on parle de datetime
    # « aware ». Sans fuseau, un datetime est dit « naive ».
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
    # ``@classmethod`` : méthode appelée sur la CLASSE, pas sur un objet.
    # Elle reçoit la classe elle-même en premier paramètre (``cls``, comme
    # ``self`` pour l'objet). ``cls(...)`` appelle donc le constructeur
    # d'AgendaEvent.
    # Usage : ``AgendaEvent.from_record(json_dict)``
    # Le JSON de l'API est déjà un dict Python : on le convertit directement
    # en objet du modèle, sans classe intermédiaire.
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
        # rattachée à son champ.
        #
        # ``r["uid"]``   → obligatoire : lève KeyError si absent.
        # ``r.get("x")`` → facultatif : renvoie None si absent.
        return cls(
            uid=str(r["uid"]),  # str(...) convertit en chaîne (ex. l'entier 42 → "42")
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
# En Python, une fonction peut vivre directement dans un module (un fichier),
# hors de toute classe.
#
# Le préfixe ``_`` est une CONVENTION signifiant « privé, ne pas utiliser hors
# de ce module ». Python n'a pas de mot-clé private : rien n'empêche
# techniquement l'accès, mais l'IDE et les linters le signalent.


def _load_json(value: Any) -> Any:
    """Décode un champ JSON encodé en chaîne ; ``None``/"" → ``None``.

    Certains champs de l'API (timings, status…) contiennent du JSON *sérialisé
    dans une chaîne* : ``"timings": "[{\\"begin\\": ...}]"``. Il faut donc un
    deuxième décodage.
    """
    if value is None or value == "":
        return None
    # isinstance(x, str) : vrai si x est une chaîne de caractères
    if isinstance(value, str):
        return json.loads(value)  # json.loads : chaîne → dict / list
    return value  # déjà décodé : on le renvoie tel quel


def _to_datetime(value: str | None) -> datetime | None:
    # ``if not value`` est vrai pour None ET pour "" : en Python, None, "",
    # 0, [] et {} sont considérés comme faux dans un ``if``.
    if not value:
        return None
    # fromisoformat lit une date au format ISO, ex. "2025-12-02T08:30:00+00:00".
    return datetime.fromisoformat(value)


def _to_tuple(value: Any, sep: str = ";") -> tuple[str, ...]:
    """Liste JSON ou chaîne 'a;b;c' → tuple de chaînes non vides.

    ``sep: str = ";"`` est un paramètre avec valeur par défaut : Python n'a pas
    de surcharge de méthodes, on utilise des valeurs par défaut à la place.
    """
    if not value:
        return ()  # tuple vide

    # L'API renvoie soit une vraie liste JSON (keywords_fr), soit une chaîne
    # "a;b;c" (location_tags) : on se ramène dans les deux cas à une liste.
    if isinstance(value, str):
        items = value.split(sep)  # "a;b;c" → ["a", "b", "c"]
    else:
        items = value

    # On garde les éléments non vides, sans les espaces autour.
    result = []
    for item in items:
        if not item:
            continue  # None ou "" : on passe à l'élément suivant
        cleaned = item.strip()
        if cleaned:
            result.append(cleaned)
    return tuple(result)


def _parse_geopoint(value: Mapping[str, float] | None) -> GeoPoint | None:
    if not value:
        return None
    return GeoPoint(lat=float(value["lat"]), lon=float(value["lon"]))


def _parse_timings(value: Any) -> tuple[Timing, ...]:
    data = _load_json(value)
    if not data:
        return ()

    timings = []
    for item in data:
        begin = datetime.fromisoformat(item["begin"])
        end = datetime.fromisoformat(item["end"])
        timings.append(Timing(begin=begin, end=end))
    return tuple(timings)


def _parse_coded_label(value: Any) -> CodedLabel | None:
    data = _load_json(value)
    if not data:
        return None
    label = data.get("label")
    if not label:
        label = {}

    # Cas réel découvert par le test d'intégration : certains agendas
    # fournissent ``"label": "Sur place"`` (simple chaîne) au lieu d'un dict de
    # traductions. On le normalise en {"fr": "Sur place"}.
    if isinstance(label, str):
        labels = {"fr": label}
    else:
        labels = dict(label)  # copie du dict
    return CodedLabel(id=int(data["id"]), labels=labels)


def _parse_registration(value: Any) -> tuple[Registration, ...]:
    data = _load_json(value)
    if not data:
        return ()

    registrations = []
    for item in data:
        registrations.append(Registration(type=str(item["type"]), value=str(item["value"])))
    return tuple(registrations)


def _parse_links(value: Any) -> tuple[str, ...]:
    """``[{"link": "...", "data": {...}}]`` → tuple des URLs.

    ``data`` contient du HTML d'embed (iframe YouTube…) inutile pour le RAG :
    on ne garde que l'URL.
    """
    data = _load_json(value)
    if not data:
        return ()

    links = []
    for item in data:
        link = item.get("link")
        if link:  # on ignore les entrées sans URL
            links.append(link)
    return tuple(links)
