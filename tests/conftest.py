"""Fixtures pytest partagées par tous les tests.

>>> Équivalent Spring : une classe de base de test, ou une ``@TestConfiguration``
>>> qui fournit des beans aux tests.

``conftest.py`` est un nom de fichier spécial : pytest le charge
automatiquement, et les fixtures qu'il définit sont disponibles dans tous les
fichiers de test du dossier, **sans import**.

Une *fixture* pytest est une fonction décorée par ``@pytest.fixture``. Un test
la reçoit en déclarant un paramètre du même nom ; pytest l'appelle et injecte
le résultat. C'est de l'injection de dépendances par nom de paramètre (un peu
comme ``@Autowired`` sur un paramètre de méthode de test JUnit 5).
"""

import json
from collections.abc import Callable
from pathlib import Path  # ≈ java.nio.file.Path
from typing import Any

import pytest

# ``__file__`` = chemin de ce fichier. ``.parent`` = son dossier (tests/).
# L'opérateur ``/`` sur un Path concatène les chemins ≈ path.resolve("fixtures").
# Le chemin ne dépend donc pas du dossier depuis lequel on lance pytest
# (≈ charger depuis le classpath plutôt qu'un chemin relatif fragile).
FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def load_json_fixture() -> Callable[[str], Any]:
    """Renvoie une fonction qui charge un fichier JSON de ``tests/fixtures/``.

    Usage dans un test :

        def test_x(load_json_fixture):
            payload = load_json_fixture("openagenda/page_1.json")

    ≈ ``new ClassPathResource("fixtures/openagenda/page_1.json")`` + Jackson.
    """

    # Fonction définie dans une fonction (closure) : on renvoie la fonction
    # elle-même, pas son résultat, pour que le test choisisse le fichier.
    def _load(relative_path: str) -> Any:
        # encoding explicite : sinon Python utilise l'encodage du système.
        return json.loads((FIXTURES_DIR / relative_path).read_text(encoding="utf-8"))

    return _load
