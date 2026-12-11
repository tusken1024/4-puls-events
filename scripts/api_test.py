"""Test fonctionnel de l'API en cours d'exécution (``uv run puls serve`` ou conteneur Docker).

    uv run python scripts/api_test.py                                  # http://127.0.0.1:8000
    uv run python scripts/api_test.py http://localhost:8000 --rebuild  # réindexe d'abord

Envoie de vraies requêtes HTTP et affiche ✅ ou ❌ pour chaque vérification.
Code de sortie 1 si une vérification échoue (utilisable dans un script).
"""

from __future__ import annotations

import argparse
import sys

import requests

DEFAULT_URL = "http://127.0.0.1:8000"
QUESTION = "Un concert de jazz à Bièvres ?"
TIMEOUT = 300  # secondes : le LLM local et /rebuild peuvent être lents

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


def check_ask(http, base_url: str) -> str:
    response = http.post(f"{base_url}/ask", json={"question": QUESTION}, timeout=TIMEOUT)
    assert response.status_code == 200, f"code {response.status_code} : {response.text}"
    body = response.json()
    assert body["answer"].strip(), "réponse vide"
    assert body["sources"], "aucune source"
    first_source = body["sources"][0]
    return f"« {QUESTION} » → {len(body['sources'])} sources, 1re : {first_source['title']}"


def check_ask_rejects_blank_question(http, base_url: str) -> str:
    response = http.post(f"{base_url}/ask", json={"question": "   "}, timeout=TIMEOUT)
    assert response.status_code == 422, f"code {response.status_code} au lieu de 422"
    return ""


def run_checks(http, base_url: str, rebuild: bool = False) -> bool:
    """Lance toutes les vérifications, affiche le résultat de chacune, renvoie True si tout passe."""
    checks = [("GET  /health", check_health)]
    if rebuild:
        checks.append(("POST /rebuild", check_rebuild))
    checks.append(("GET  /metadata", check_metadata))
    checks.append(("POST /ask", check_ask))
    checks.append(("POST /ask (question vide → 422)", check_ask_rejects_blank_question))

    all_passed = True
    for name, check in checks:
        try:
            detail = check(http, base_url)
            print(f"✅ {name}  {detail}".rstrip())
        except AssertionError as error:
            print(f"❌ {name} : {error}")
            all_passed = False
        except requests.RequestException as error:
            print(f"❌ {name} : API injoignable ({error.__class__.__name__})")
            all_passed = False
    return all_passed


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
