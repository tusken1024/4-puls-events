"""Fixtures pytest partagées par tous les tests.

``conftest.py`` est un nom de fichier spécial : pytest le charge
automatiquement, et les fixtures qu'il définit sont disponibles dans tous les
fichiers de test du dossier, **sans import**.

Une *fixture* pytest est une fonction décorée par ``@pytest.fixture``. Un test
la reçoit en déclarant un paramètre du même nom ; pytest l'appelle et injecte
le résultat : c'est de l'injection de dépendances par nom de paramètre.

Variantes utilisées dans le projet :
  - ``yield`` au lieu de ``return`` : le code avant le ``yield`` prépare, le
    test s'exécute au ``yield``, le code après nettoie (fixture ``store`` de
    ``test_vector_store_contract.py``) ;
  - ``@pytest.fixture(params=[...])`` : la fixture, et donc chaque test qui
    l'utilise, est exécutée une fois par valeur (``[faiss]`` puis
    ``[postgres]``) ;
  - fixtures fournies par pytest, utilisables sans rien déclarer :
      ``tmp_path``    dossier temporaire, propre à chaque test ;
      ``monkeypatch`` remplace un attribut ou une variable d'environnement
                      le temps du test, puis restaure l'original ;
      ``capsys``      capture ce que le code affiche sur la console.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

# Relatif à ce fichier : ne dépend pas du dossier depuis lequel on lance pytest.
FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def load_json_fixture() -> Callable[[str], Any]:
    """Renvoie une fonction qui charge un fichier JSON de ``tests/fixtures/``.

    Usage dans un test :

        def test_x(load_json_fixture):
            payload = load_json_fixture("openagenda/page_1.json")
    """

    # Fonction définie dans la fixture et renvoyée sans être appelée : c'est le
    # test qui l'appelle ensuite avec le nom du fichier à charger.
    def _load(relative_path: str) -> Any:
        path = FIXTURES_DIR / relative_path
        # encoding explicite : sinon Python utilise l'encodage du système.
        text = path.read_text(encoding="utf-8")
        return json.loads(text)

    return _load
