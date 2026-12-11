"""Test d'INTÉGRATION de ``LlmPeriodExtractor`` : appel réel au LLM Ollama local.

Requiert Ollama démarré avec qwen2.5:7b : sinon le test est ignoré.
Lancement : ``uv run pytest -m integration -v``.
"""

import json
import urllib.request
from datetime import date

import pytest
from langchain_ollama import ChatOllama

from puls_events.model import Period
from puls_events.period import LlmPeriodExtractor

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5:7b"
FRIDAY = date(2026, 12, 11)


def model_available() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2) as response:
            models = json.load(response)["models"]
    except OSError:
        return False
    return any(model["name"] == MODEL for model in models)


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not model_available(), reason=f"Ollama ou {MODEL} indisponible"),
]


@pytest.fixture(scope="module")
def extractor() -> LlmPeriodExtractor:
    return LlmPeriodExtractor(ChatOllama(model=MODEL, base_url=OLLAMA_URL, temperature=0))


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Un concert de jazz ce week-end ?", Period(date(2026, 12, 12), date(2026, 12, 13))),
        ("Une sortie pour enfants demain ?", Period(date(2026, 12, 12), date(2026, 12, 12))),
        ("Un spectacle ce soir ?", Period(date(2026, 12, 11), date(2026, 12, 11))),
        ("Une randonnée la semaine prochaine ?", Period(date(2026, 12, 14), date(2026, 12, 20))),
        ("Un concert le week-end dernier ?", Period(date(2026, 12, 5), date(2026, 12, 6))),
        ("Une exposition le mois dernier ?", Period(date(2026, 11, 1), date(2026, 11, 30))),
        ("Quels concerts au Paul B à Massy en janvier ?", Period(date(2027, 1, 1), date(2027, 1, 31))),
        ("Un concert à partir du 20 décembre ?", Period(date(2026, 12, 20), date.max)),
        ("Une exposition jusqu'au 20 décembre ?", Period(FRIDAY, date(2026, 12, 20))),
    ],
)
def test_relative_periods(extractor, question, expected):
    assert extractor.extract(question, FRIDAY) == expected


def test_past_period_contains_the_day_one_month_ago(extractor):
    period = extractor.extract("Il y avait un cirque il y a un mois ?", FRIDAY)

    assert period is not None
    assert period.start <= date(2026, 11, 11) <= period.end
    assert period.end < FRIDAY


def test_question_without_period_gives_none(extractor):
    assert extractor.extract("Un concert de jazz à Bièvres ?", FRIDAY) is None
