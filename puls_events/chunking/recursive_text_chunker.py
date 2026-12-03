"""Implémentation de ``Chunker`` avec le découpeur récursif de LangChain.

>>> Équivalent Spring AI : ``TokenTextSplitter`` derrière ton interface.
>>>
>>>     @Component
>>>     public class RecursiveTextChunker implements Chunker { ... }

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
        cleaner: HtmlCleaner | None = None,  # ≈ dépendance injectée par constructeur
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self._cleaner = cleaner or HtmlCleaner()
        # Objet LangChain caché à l'intérieur de l'implémentation : le reste
        # de l'application ne voit que l'interface Chunker et la classe Chunk.
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def chunk(self, event: AgendaEvent) -> list[Chunk]:
        header = self._build_header(event)
        body = self._build_body(event)

        # split_text renvoie une liste de chaînes ; [] si le corps est vide.
        # ``or [""]`` : un événement sans description donne quand même 1 chunk
        # (l'en-tête seul).
        pieces = self._splitter.split_text(body) or [""]
        metadata = self._build_metadata(event)

        # ``enumerate(pieces)`` donne des couples (index, élément)
        # ≈ IntStream.range(0, pieces.size()).mapToObj(i -> ...)
        # ``{**metadata, "chunk_index": i}`` = copie du dict + une clé de plus
        # (≈ new HashMap<>(metadata) puis put("chunk_index", i)).
        return [
            Chunk(
                id=f"{event.uid}-{i}",
                event_uid=event.uid,
                text=f"{header}\n\n{piece}".strip(),
                metadata={**metadata, "chunk_index": i},
            )
            for i, piece in enumerate(pieces)
        ]

    # --- Méthodes privées ----------------------------------------------------

    def _build_header(self, event: AgendaEvent) -> str:
        """Lignes « Clé : valeur », en ignorant les valeurs absentes."""
        address = event.location_address or ""
        city = " ".join(p for p in (event.location_postalcode, event.location_city) if p)
        # L'adresse contient souvent déjà « 91800 Brunoy » : on ne le répète pas.
        if city and city in address:
            city = ""
        location = ", ".join(part for part in (event.location_name, address, city) if part)
        # Liste de couples (libellé, valeur). ``None`` ou "" seront ignorés.
        lines = [
            ("Titre", event.title_fr),
            ("Dates", event.daterange_fr),
            ("Lieu", location),
            ("Statut", event.status.fr if event.status else None),
            ("Public", _age_range(event.age_min, event.age_max)),
            ("Conditions", event.conditions_fr),
            ("Mots-clés", ", ".join(event.keywords_fr)),
        ]
        return "\n".join(f"{label} : {value}" for label, value in lines if value)

    def _build_body(self, event: AgendaEvent) -> str:
        long_text = self._cleaner.clean(event.longdescription_fr)
        short_text = (event.description_fr or "").strip()
        # La description courte est souvent le début tronqué ("…") de la longue :
        # on évite de l'écrire deux fois.
        if short_text and short_text.rstrip("…").strip() not in long_text:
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
            # datetime → chaîne ISO 8601 (JSON ne connaît pas les dates)
            "firstdate_begin": event.firstdate_begin.isoformat() if event.firstdate_begin else None,
            "lastdate_end": event.lastdate_end.isoformat() if event.lastdate_end else None,
        }


def _age_range(age_min: int | None, age_max: int | None) -> str | None:
    """``(7, None)`` → ``"à partir de 7 ans"`` ; ``(7, 12)`` → ``"7 à 12 ans"``."""
    if age_min is not None and age_max is not None and age_max < 99:
        return f"{age_min} à {age_max} ans"
    if age_min:
        return f"à partir de {age_min} ans"
    return None
