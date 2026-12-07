"""Fixtures pytest partagées par tous les tests.

``conftest.py`` est un nom de fichier spécial : pytest le charge
automatiquement, et les fixtures qu'il définit sont disponibles dans tous les
fichiers de test du dossier, **sans import**.

Une *fixture* pytest est une fonction décorée par ``@pytest.fixture``. Un test
la reçoit en déclarant un paramètre du même nom ; pytest l'appelle et injecte
le résultat : c'est de l'injection de dépendances par nom de paramètre.
"""

import json
from collections.abc import Callable
from pathlib import Path  # chemin de fichier
from typing import Any

import pytest

# ``__file__`` = chemin de ce fichier. ``.parent`` = son dossier (tests/).
# L'opérateur ``/`` sur un Path ajoute un morceau de chemin : tests/fixtures.
# Le chemin ne dépend donc pas du dossier depuis lequel on lance pytest.
FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def load_json_fixture() -> Callable[[str], Any]:
    """Renvoie une fonction qui charge un fichier JSON de ``tests/fixtures/``.

    Usage dans un test :

        def test_x(load_json_fixture):
            payload = load_json_fixture("openagenda/page_1.json")
    """

    # Fonctionnalité avancée : une fonction définie DANS une fonction.
    # La fixture renvoie la fonction ``_load`` elle-même (sans parenthèses,
    # donc sans l'appeler) : c'est le test qui l'appellera ensuite avec le nom
    # du fichier qu'il veut charger.
    def _load(relative_path: str) -> Any:
        path = FIXTURES_DIR / relative_path
        # encoding explicite : sinon Python utilise l'encodage du système.
        text = path.read_text(encoding="utf-8")
        return json.loads(text)

    return _load
