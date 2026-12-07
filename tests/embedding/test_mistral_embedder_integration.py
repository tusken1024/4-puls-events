"""Test d'INTÉGRATION de ``MistralEmbedder`` : appel réel à l'API Mistral.

Réseau et clé requis : le test est ignoré si ``MISTRAL_API_KEY`` est absente du
``.env``. Exclu par défaut ; lancement explicite : ``uv run pytest -m integration -v``.

Les tests unitaires (sans réseau) sont dans ``test_mistral_embedder_mock.py``.
"""

import os

import pytest
from dotenv import load_dotenv

from puls_events.embedding import MistralEmbedder

# load_dotenv() lit le fichier .env et copie ses valeurs dans les variables
# d'environnement (os.environ), où os.getenv peut ensuite les lire.
load_dotenv()
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")


@pytest.mark.integration
# skipif : le test est ignoré (et non en échec) quand la clé est absente.
@pytest.mark.skipif(not MISTRAL_API_KEY, reason="MISTRAL_API_KEY absente du .env")
def test_real_mistral_api():
    embedder = MistralEmbedder(api_key=MISTRAL_API_KEY)

    vectors = embedder.embed_documents(["Concert de jazz à Évry", "Exposition de peinture à Brunoy"])
    query = embedder.embed_query("musique")

    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == 1024
    assert len(query) == 1024
