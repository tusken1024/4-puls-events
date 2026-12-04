"""Implémentation WEB de ``AgendaEventSource`` : l'API OpenDataSoft.

Dataset : ``evenements-publics-openagenda`` (API Explore v2.1 d'OpenDataSoft).

Responsabilités :
  - requêtes HTTP GET sur l'endpoint ``/records``, filtrées en ODSQL :
    département + fenêtre de dates sur ``lastdate_end`` (365 jours passés,
    borne haute au 2028-01-01), voir ``build_where`` ;
  - pagination offset/limit (100 enregistrements par page) avec un tri stable
    ``lastdate_end, uid`` : ni trou ni doublon entre les pages ;
  - lecture paresseuse (générateur) : une page n'est demandée que lorsque la
    précédente a été consommée, la mémoire reste bornée à une page ;
  - conversion de chaque enregistrement JSON en ``AgendaEvent``.

Erreurs : statut HTTP 4xx/5xx → ``requests.HTTPError`` ; plus de 10 000
résultats (limite de pagination de l'API) → ``OpenAgendaError``, levée plutôt
que de tronquer silencieusement ; timeout réseau de 30 s par requête.

Hors périmètre : nettoyage du texte (HTML) et découpage, faits par la couche
``chunking``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import date, timedelta
from typing import Any

import requests

from puls_events.extraction.agenda_event_source import AgendaEventSource
from puls_events.model import AgendaEvent

BASE_URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "evenements-publics-openagenda/records"
)
PAGE_SIZE = 100  # maximum autorisé par l'API Explore v2.1 pour ``limit``
ORDER_BY = "lastdate_end, uid"  # tri stable (uid départage) → pagination sans trou ni doublon
MAX_RESULTS = 10_000  # offset + limit ne peut pas dépasser 10 000 ; ``_`` = séparateur de milliers
LOOKBACK_DAYS = 365  # on garde les événements terminés depuis moins d'un an
UPPER_BOUND = date(2028, 1, 1)  # écarte les dates aberrantes (ex. 2099)
DEFAULT_TIMEOUT = 30.0  # secondes ; requests n'a PAS de timeout par défaut (attente infinie !)


class OpenAgendaError(RuntimeError):
    """Erreur fonctionnelle du client Open Agenda (≈ exception métier non vérifiée)."""


def build_where(
    department: str,
    today: date,
    lookback_days: int = LOOKBACK_DAYS,
    upper_bound: date = UPPER_BOUND,
) -> str:
    """Construit le filtre ODSQL (≈ la clause WHERE d'une requête SQL).

    Syntaxe ODSQL :
      - chaînes entre guillemets doubles : ``location_department="Essonne"`` ;
      - dates littérales ``date'YYYY-MM-DD'`` entre guillemets simples.

    Exemple de résultat (today = 2026-12-02) ::

        location_department="Essonne" AND lastdate_end >= date'2025-12-02'
        AND lastdate_end <= date'2028-01-01'
    """
    # date - timedelta ≈ today.minusDays(lookbackDays)
    since = today - timedelta(days=lookback_days)

    # On échappe \ et " pour éviter une « injection ODSQL » si le nom de
    # département contenait un guillemet (≈ requête paramétrée en JDBC).
    escaped = department.replace("\\", "\\\\").replace('"', '\\"')

    return (
        f'location_department="{escaped}"'
        f" AND lastdate_end >= date'{since.isoformat()}'"
        f" AND lastdate_end <= date'{upper_bound.isoformat()}'"
    )


class ApiAgendaEventSource(AgendaEventSource):
    """Récupère les événements d'un département via l'API Explore v2.1 d'OpenDataSoft."""

    # ``__init__`` est le constructeur. Les méthodes entourées de ``__`` (dunder
    # = double underscore) sont des méthodes spéciales appelées par Python.
    #
    # Le ``*`` seul dans la signature : tous les paramètres APRÈS lui doivent
    # être passés par nom (``ApiAgendaEventSource(session=s)``, jamais en position).
    # Ça évite les erreurs d'ordre quand il y a beaucoup d'options.
    def __init__(
        self,
        department: str = "Essonne",
        *,
        session: requests.Session | None = None,
        base_url: str = BASE_URL,
        page_size: int = PAGE_SIZE,
        timeout: float = DEFAULT_TIMEOUT,
        today: Callable[[], date] = date.today,
    ) -> None:
        # ``session or requests.Session()`` : si session est None, on en crée une.
        # Une Session réutilise les connexions TCP (keep-alive), comme un pool.
        self._department = department
        self._session = session or requests.Session()
        self._base_url = base_url
        self._page_size = page_size
        self._timeout = timeout
        self._today = today

    def fetch_events(self) -> Iterator[AgendaEvent]:
        """Implémente l'interface : enregistrements bruts → ``AgendaEvent``.

        Expression génératrice : ``(f(x) for x in xs)`` ≈ ``xs.map(f)`` sur un
        Stream, évaluée paresseusement.
        """
        return (AgendaEvent.from_record(record) for record in self.fetch_records())

    def fetch_records(self) -> Iterator[dict[str, Any]]:
        """Parcourt toutes les pages et produit les enregistrements JSON bruts.

        Méthode propre à cette implémentation (hors interface) : sert à
        sauvegarder les données brutes dans un fichier JSON, relu ensuite par
        ``FileAgendaEventSource``.

        Cette méthode est un **générateur** : la présence de ``yield`` change
        complètement son comportement.
          - L'appel ``client.fetch_records()`` n'exécute RIEN : il renvoie un
            itérateur.
          - Chaque fois que le consommateur demande l'élément suivant (boucle
            ``for``, ``next()``, ``list()``), le code s'exécute jusqu'au
            prochain ``yield``, renvoie la valeur, puis se met en pause.
          - Une nouvelle page HTTP n'est donc demandée que quand la précédente
            a été consommée.
        ≈ un ``Stream`` Java alimenté page par page (comme parcourir des
        ``Slice`` Spring Data).
        """
        # Le filtre est calculé une seule fois pour toute la pagination, pour
        # que toutes les pages utilisent la même fenêtre de dates.
        where = build_where(self._department, self._today())
        offset = 0
        while True:
            payload = self._fetch_page(where, offset)

            # total_count = nombre total de résultats du filtre (pas de la page).
            total = int(payload["total_count"])
            if total > MAX_RESULTS:
                # Échouer bruyamment plutôt que tronquer silencieusement :
                # l'API refuserait de toute façon offset + limit > 10 000.
                raise OpenAgendaError(
                    f"{total} événements correspondent au filtre, au-delà de la limite "
                    f"de pagination de {MAX_RESULTS} : restreindre le filtre."
                )

            results = payload.get("results") or []
            # ``yield from`` produit chaque élément de la liste, un par un
            # (≈ for (r : results) yield r).
            yield from results

            offset += len(results)
            # Conditions d'arrêt :
            #  - page vide (sécurité : évite une boucle infinie si l'API
            #    annonce un total plus grand que la réalité) ;
            #  - on a tout lu.
            if not results or offset >= total:
                return  # dans un générateur, return = fin de l'itération

    def _fetch_page(self, where: str, offset: int) -> dict[str, Any]:
        # Paramètres de query string.
        # requests se charge de l'encodage URL (espaces, guillemets…).
        params = {
            "where": where,
            "order_by": ORDER_BY,
            "limit": self._page_size,
            "offset": offset,
        }
        # ≈ restTemplate.getForEntity(url, Map.class, params)
        response = self._session.get(self._base_url, params=params, timeout=self._timeout)
        # Lève requests.HTTPError si statut 4xx/5xx. Sans cet appel, requests
        # NE lève PAS d'exception sur une erreur HTTP (contrairement à
        # RestTemplate qui lève HttpClientErrorException par défaut).
        response.raise_for_status()
        return response.json()  # corps JSON → dict Python
