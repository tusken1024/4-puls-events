"""Implémentation de ``Chunker`` avec le découpeur récursif de LangChain.

Fonctionnement en 3 temps pour chaque événement :
  1. un EN-TÊTE avec les infos clés (titre, dates, lieu, statut, public…) ;
  2. un CORPS : description courte + description longue nettoyée du HTML ;
  3. le corps est découpé en morceaux de ``chunk_size`` caractères maximum, et
     l'en-tête est répété au début de CHAQUE chunk.

Pourquoi répéter l'en-tête ? Si un chunk ne contenait que la fin d'une longue
description, la recherche ne saurait plus de quel événement, de quelle ville ni
de quelle date il parle. Avec l'en-tête, chaque chunk se suffit à lui-même.

``RecursiveCharacterTextSplitter`` (LangChain) coupe en priorité sur les
séparateurs les plus « naturels » : paragraphes (``\\n\\n``), puis lignes
(``\\n``), puis espaces, et seulement en dernier recours au milieu d'un mot.
``chunk_overlap`` répète la fin d'un chunk au début du suivant, pour ne pas
perdre le contexte d'une phrase coupée.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from puls_events.chunking.chunker import Chunker
from puls_events.chunking.html_cleaner import HtmlCleaner
from puls_events.model import AgendaEvent, Chunk

DEFAULT_CHUNK_SIZE = 800  # caractères (≈ 200 tokens) : la plupart des événements tiennent en 1 chunk
DEFAULT_CHUNK_OVERLAP = 100  # caractères répétés entre deux chunks consécutifs


class RecursiveTextChunker(Chunker):
    """Découpe le texte d'un événement en chunks, avec en-tête répété."""

    def __init__(
        self,
        cleaner: HtmlCleaner | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        # Si aucun nettoyeur n'est fourni, on utilise celui par défaut.
        if cleaner is None:
            cleaner = HtmlCleaner()
        self._cleaner = cleaner
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def chunk(self, event: AgendaEvent) -> list[Chunk]:
        header = self._build_header(event)
        body = self._build_body(event)
        metadata = self._build_metadata(event)

        # split_text renvoie une liste de morceaux de texte, vide si le corps est vide.
        pieces = self._splitter.split_text(body)
        if not pieces:
            # Un événement sans description donne quand même 1 chunk (l'en-tête seul).
            pieces = [""]

        chunks = []
        for index, piece in enumerate(pieces):
            # Copie des métadonnées communes, plus le numéro de ce chunk.
            chunk_metadata = dict(metadata)
            chunk_metadata["chunk_index"] = index

            chunks.append(
                Chunk(
                    id=f"{event.uid}-{index}",
                    event_uid=event.uid,
                    text=f"{header}\n\n{piece}".strip(),
                    metadata=chunk_metadata,
                )
            )
        return chunks

    def _build_header(self, event: AgendaEvent) -> str:
        """Lignes « Clé : valeur », en ignorant les valeurs absentes."""
        status = None
        if event.status:
            status = event.status.fr

        # Liste de couples (libellé, valeur). Les valeurs None ou "" seront ignorées.
        lines = [
            ("Titre", event.title_fr),
            ("Dates", event.daterange_fr),
            ("Lieu", self._build_location(event)),
            ("Statut", status),
            ("Public", _age_range(event.age_min, event.age_max)),
            ("Conditions", event.conditions_fr),
            ("Mots-clés", ", ".join(event.keywords_fr)),
        ]

        header_lines = []
        for label, value in lines:
            if value:  # faux pour None et pour une chaîne vide
                header_lines.append(f"{label} : {value}")
        return "\n".join(header_lines)

    def _build_location(self, event: AgendaEvent) -> str:
        """« Nom du lieu, adresse, code postal ville », sans répétition."""
        address = event.location_address or ""
        city = _join_non_empty(" ", [event.location_postalcode, event.location_city])
        # L'adresse contient souvent déjà « 91800 Brunoy » : on ne le répète pas.
        if city and city in address:
            city = ""
        return _join_non_empty(", ", [event.location_name, address, city])

    def _build_body(self, event: AgendaEvent) -> str:
        long_text = self._cleaner.clean(event.longdescription_fr)
        short_text = (event.description_fr or "").strip()

        # La description courte est souvent le début tronqué ("…") de la longue :
        # on évite de l'écrire deux fois.
        short_without_ellipsis = short_text.rstrip("…").strip()
        if short_text and short_without_ellipsis not in long_text:
            return f"{short_text}\n\n{long_text}".strip()
        return long_text or short_text

    def _build_metadata(self, event: AgendaEvent) -> dict[str, Any]:
        """Infos affichables dans une réponse RAG (valeurs simples, JSON-compatibles)."""
        return {
            "event_uid": event.uid,
            "title": event.title_fr,
            "city": event.location_city,
            "url": event.canonicalurl,
            "daterange": event.daterange_fr,
            "firstdate_begin": _to_iso(event.firstdate_begin),
            "lastdate_end": _to_iso(event.lastdate_end),
        }


def _join_non_empty(separator: str, values: list[str | None]) -> str:
    """Assemble les valeurs non vides : ``(", ", ["a", None, "", "b"])`` → ``"a, b"``."""
    non_empty = []
    for value in values:
        if value:
            non_empty.append(value)
    return separator.join(non_empty)


def _to_iso(value: datetime | None) -> str | None:
    """Date → chaîne ISO 8601 (``"2026-06-13T07:00:00+00:00"``), car JSON ne connaît pas les dates."""
    if value is None:
        return None
    return value.isoformat()


def _age_range(age_min: int | None, age_max: int | None) -> str | None:
    """``(7, None)`` → ``"à partir de 7 ans"`` ; ``(7, 12)`` → ``"7 à 12 ans"``."""
    if age_min is not None and age_max is not None and age_max < 99:
        return f"{age_min} à {age_max} ans"
    if age_min:
        return f"à partir de {age_min} ans"
    return None
