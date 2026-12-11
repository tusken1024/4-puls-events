"""Test fonctionnel de l'API en cours d'exécution (``uv run puls serve`` ou conteneur Docker).

    uv run python scripts/api_test.py                                  # http://127.0.0.1:8000
    uv run python scripts/api_test.py http://localhost:8000 --rebuild  # réindexe d'abord

Envoie de vraies requêtes HTTP et affiche ✅ ou ❌ pour chaque vérification :
endpoints techniques, puis une douzaine de questions (musique, sortie en famille,
dates, questions sans réponse…). Code de sortie 1 si une vérification échoue.

Les questions avec une date relative (« ce week-end ») dépendent du jour du
lancement : seule la période comprise est vérifiée, pas les événements.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import date

import requests

DEFAULT_URL = "http://127.0.0.1:8000"
TIMEOUT = 300  # secondes : le LLM local et /rebuild peuvent être lents

# Mots qui montrent que le chatbot dit n'avoir rien trouvé.
NO_ANSWER_WORDS = ["aucun", "rien", "pas trouvé", "ne correspond", "désolé"]


@dataclass(frozen=True)
class Scenario:
    """Une question posée à ``/ask`` et ce qu'on attend de la réponse."""

    theme: str
    question: str
    title: str | None = None  # texte attendu dans le titre d'une des sources
    period: str | None = None  # "futur" ou "passé" : une période doit être comprise
    no_answer: bool = False  # le chatbot doit dire qu'il n'a rien trouvé


SCENARIOS = [
    Scenario("musique", "Un concert de jazz à Bièvres ?", title="concert de jazz"),
    Scenario("musique", "Un concert en hommage à Bob Marley ?", title="bob marley"),
    Scenario("famille", "Un ciné-concert pour les tout-petits ?", title="bricolo"),
    Scenario("famille", "Une soirée en famille pour observer les étoiles ?", title="étoiles"),
    Scenario("patrimoine", "Peut-on visiter le château de Courances ?", title="courances"),
    Scenario("exposition", "Une exposition sur Pieter Coecke van Aelst ?", title="coecke"),
    Scenario("atelier", "Un atelier pour comprendre comment fonctionne un appareil photo ?", title="appareil photo"),
    Scenario("date", "Quels concerts au Paul B à Massy en janvier 2027 ?", title="massy", period="futur"),
    Scenario("date", "Un concert ce week-end ?", period="futur"),
    Scenario("date", "Une randonnée la semaine prochaine ?", period="futur"),
    Scenario("date", "Un festival de musique à Bièvres le mois dernier ?", period="passé"),
    Scenario("sans réponse", "Quelle est la capitale du Japon ?", no_answer=True),
    Scenario("sans réponse", "Où voir Dumbo au cinéma avec des enfants ?", no_answer=True),
]

# ``http`` est un ``requests.Session`` ; les tests passent un ``TestClient`` de
# FastAPI, qui a les mêmes méthodes ``get`` / ``post``.


def check_health(http, base_url: str) -> str:
    response = http.get(f"{base_url}/health", timeout=TIMEOUT)
    assert response.status_code == 200, f"code {response.status_code}"
    assert response.json() == {"status": "ok"}, response.text
    return ""


def check_rebuild(http, base_url: str) -> str:
    response = http.post(f"{base_url}/rebuild", timeout=TIMEOUT)
    assert response.status_code == 200, f"code {response.status_code} : {response.text}"
    report = response.json()
    assert report["chunks"] > 0, "aucun chunk indexé"
    return f"{report['events']} événements, {report['chunks']} chunks"


def check_metadata(http, base_url: str) -> str:
    response = http.get(f"{base_url}/metadata", timeout=TIMEOUT)
    assert response.status_code == 200, f"code {response.status_code}"
    metadata = response.json()
    assert metadata["chunks"] > 0, "base vide : lancer scripts/build_index.sh ou --rebuild"
    return f"{metadata['chunks']} chunks, {metadata['embedder']}, {metadata['llm']}, {metadata['vector_store']}"


def check_scenario(http, base_url: str, scenario: Scenario) -> str:
    start = time.perf_counter()
    response = http.post(f"{base_url}/ask", json={"question": scenario.question}, timeout=TIMEOUT)
    duration = time.perf_counter() - start
    assert response.status_code == 200, f"code {response.status_code} : {response.text}"
    body = response.json()
    answer = body["answer"]
    assert answer.strip(), "réponse vide"

    titles = []
    for source in body["sources"]:
        titles.append(source["title"] or "")

    if scenario.title is not None:
        found = False
        for title in titles:
            if scenario.title in title.lower():
                found = True
        assert found, f"aucune source ne contient « {scenario.title} » : {titles}"

    period = body.get("period")
    if scenario.period is not None:
        assert period is not None, "aucune période comprise"
        today = date.today().isoformat()  # les dates ISO se comparent comme du texte
        if scenario.period == "futur":
            assert period["end"] >= today, f"période passée : {period}"
        else:
            assert period["end"] < today, f"période pas dans le passé : {period}"

    if scenario.no_answer:
        said_nothing_found = False
        for word in NO_ANSWER_WORDS:
            if word in answer.lower():
                said_nothing_found = True
        assert said_nothing_found, f"le chatbot propose quelque chose : {answer[:120]!r}"

    detail = f"{len(titles)} sources"
    if titles:
        detail += f", 1re : {titles[0]}"
    if period is not None:
        detail += f", période {period['start']} → {period['end']}"
    return f"{detail} ({duration:.1f} s)"


def check_ask_rejects_blank_question(http, base_url: str) -> str:
    response = http.post(f"{base_url}/ask", json={"question": "   "}, timeout=TIMEOUT)
    assert response.status_code == 422, f"code {response.status_code} au lieu de 422"
    return ""


def run_check(name: str, check, *args) -> bool:
    """Lance ``check(*args)``, affiche ✅ ou ❌, renvoie True si la vérification passe."""
    try:
        detail = check(*args)
    except AssertionError as error:
        print(f"❌ {name} : {error}")
        return False
    except requests.RequestException as error:
        print(f"❌ {name} : API injoignable ({error.__class__.__name__})")
        return False
    print(f"✅ {name}  {detail}".rstrip())
    return True


def run_checks(http, base_url: str, rebuild: bool = False) -> bool:
    """Lance toutes les vérifications, affiche le résultat de chacune, renvoie True si tout passe."""
    results = [run_check("GET  /health", check_health, http, base_url)]
    if rebuild:
        results.append(run_check("POST /rebuild", check_rebuild, http, base_url))
    results.append(run_check("GET  /metadata", check_metadata, http, base_url))
    for scenario in SCENARIOS:
        name = f"POST /ask [{scenario.theme}] « {scenario.question} »"
        results.append(run_check(name, check_scenario, http, base_url, scenario))
    results.append(run_check("POST /ask (question vide → 422)", check_ask_rejects_blank_question, http, base_url))

    passed = results.count(True)
    print(f"\n{passed}/{len(results)} vérifications réussies")
    return passed == len(results)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Test fonctionnel de l'API Puls Events")
    parser.add_argument("url", nargs="?", default=DEFAULT_URL, help=f"adresse de l'API (défaut : {DEFAULT_URL})")
    parser.add_argument("--rebuild", action="store_true", help="réindexe d'abord avec POST /rebuild (~1 minute)")
    args = parser.parse_args(argv)

    base_url = args.url.rstrip("/")
    print(f"Test de l'API {base_url}\n")
    # with : la session (connexions HTTP réutilisées) est fermée à la fin du bloc.
    with requests.Session() as http:
        all_passed = run_checks(http, base_url, rebuild=args.rebuild)

    print("\nTout est OK." if all_passed else "\nAu moins une vérification a échoué.")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
