"""Métriques de comparaison entre la réponse du chatbot et la réponse annotée.

Une réponse est correcte si elle a le même SENS et les mêmes informations que
la réponse annotée par un humain. Trois mesures automatiques, à compléter par
un classement manuel (voir ``report.write_csv``) :

  - **similarité** : cosinus entre les vecteurs (embeddings) des deux réponses.
    Proche de 1 = même sens, même avec des mots différents ;
  - **correspondance exacte** (Exact Match) : mêmes mots, sans tenir compte des
    majuscules, des accents ni de la ponctuation. Très stricte : une réponse
    rédigée librement par un LLM ne correspond presque jamais mot pour mot ;
  - **événement retrouvé** : la recherche a-t-elle fourni au LLM au moins un
    des événements attendus ? Mesure la partie « Retrieval » seule.
"""

from __future__ import annotations

import math
import unicodedata

from puls_events.embedding import Embedder


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Similarité cosinus de deux vecteurs : 1 = même direction, 0 = sans rapport."""
    dot_product = 0.0
    for i in range(len(a)):
        dot_product += a[i] * b[i]
    # math.hypot(*a) = longueur du vecteur a (racine de la somme des carrés).
    # L'étoile « * » passe chaque élément de la liste comme un argument séparé.
    lengths = math.hypot(*a) * math.hypot(*b)
    if lengths == 0:
        return 0.0  # vecteur nul : pas de direction, on évite la division par zéro
    return dot_product / lengths


def semantic_similarity(embedder: Embedder, answer: str, reference: str) -> float:
    """Similarité de sens entre deux textes, avec le même modèle que la recherche."""
    vectors = embedder.embed_documents([answer, reference])
    return cosine_similarity(vectors[0], vectors[1])


def normalize_text(text: str) -> str:
    """Texte comparable : minuscules, sans accents, sans ponctuation, espaces simples.

    ``"Évry, le 13 décembre !"`` → ``"evry le 13 decembre"``
    """
    # NFD sépare chaque lettre accentuée en lettre + accent (« é » → « e » + « ´ »).
    decomposed = unicodedata.normalize("NFD", text.lower())
    kept_characters = []
    for character in decomposed:
        if unicodedata.category(character) == "Mn":  # Mn = accent seul
            continue  # on le supprime : « e » + « ´ » → « e »
        if character.isalnum() or character.isspace():
            kept_characters.append(character)  # lettre, chiffre ou espace : gardé
        else:
            kept_characters.append(" ")  # ponctuation : remplacée par un espace
    # split() découpe sur les espaces (plusieurs d'affilée comptent pour un) ;
    # " ".join(...) recolle les mots avec un seul espace.
    return " ".join("".join(kept_characters).split())


def exact_match(answer: str, reference: str) -> bool:
    """Vrai si les deux textes sont identiques une fois normalisés."""
    return normalize_text(answer) == normalize_text(reference)


def expected_event_found(expected_event_uids: list[str], source_event_uids: list[str]) -> bool | None:
    """Vrai si au moins un événement attendu est parmi les sources.

    None si la question n'attend aucun événement : la mesure ne s'applique pas.
    """
    if not expected_event_uids:
        return None
    for uid in expected_event_uids:
        if uid in source_event_uids:
            return True
    return False
