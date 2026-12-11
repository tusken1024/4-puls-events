"""Tests de ``LlmPeriodExtractor`` : faux LLM, aucun appel réseau."""

from datetime import date

import pytest

from puls_events.model import Period
from puls_events.period import LlmPeriodExtractor
from puls_events.period.llm_period_extractor import parse_period
from tests.fakes import FakeRecordingChatModel

FRIDAY = date(2026, 12, 11)
WEEKEND = Period(date(2026, 12, 12), date(2026, 12, 13))


def test_extract_returns_the_period_read_by_the_llm():
    chat_model = FakeRecordingChatModel(responses=['{"start": "2026-12-12", "end": "2026-12-13"}'])

    period = LlmPeriodExtractor(chat_model).extract("Du jazz ce week-end ?", FRIDAY)

    assert period == WEEKEND


def test_prompt_contains_today_calendar_and_question():
    chat_model = FakeRecordingChatModel(responses=['{"start": null, "end": null}'])

    LlmPeriodExtractor(chat_model).extract("Du jazz ce week-end ?", FRIDAY)

    prompt = chat_model.prompts[0]
    assert "Aujourd'hui : vendredi 11 décembre 2026 (2026-12-11)" in prompt
    assert "- jeudi 17 décembre 2026 = 2026-12-17\n" in prompt  # calendrier des jours suivants
    assert "- samedi 12 décembre 2026 = 2026-12-12 (week-end)" in prompt
    assert "Question : Du jazz ce week-end ?" in prompt
    assert '« ce week-end » : {"start": "2026-12-12", "end": "2026-12-13"}' in prompt
    assert '(« à partir du 20 décembre ») : {"start": "AAAA-MM-JJ", "end": null}' in prompt


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"start": "2026-12-12", "end": "2026-12-13"}', WEEKEND),
        ('Voici : ```json\n{"start": "2026-12-12", "end": "2026-12-13"}\n```', WEEKEND),  # texte autour
        ('{"start": "2026-12-13", "end": "2026-12-12"}', WEEKEND),  # bornes inversées
        ('{"start": "2026-12-12", "end": "2026-12-12"}', Period(date(2026, 12, 12), date(2026, 12, 12))),
        ('{"start": "2026-12-20", "end": null}', Period(date(2026, 12, 20), date.max)),  # « à partir du 20 »
        ('{"start": null, "end": "2026-12-20"}', Period(FRIDAY, date(2026, 12, 20))),  # « jusqu'au 20 »
    ],
)
def test_parse_period(text, expected):
    assert parse_period(text, FRIDAY) == expected


@pytest.mark.parametrize(
    "text",
    [
        '{"start": null, "end": null}',  # pas de période
        "{}",  # aucune borne
        "Aucune période.",  # pas de JSON
        '{"start": "demain", "end": "2026-12-13"}',  # date illisible
        '{"start": 2026, "end": 2027}',  # pas des textes
        "{pas du json}",
    ],
)
def test_unreadable_or_empty_answer_gives_none(text):
    assert parse_period(text, FRIDAY) is None


def test_prompt_lists_the_reference_periods():
    chat_model = FakeRecordingChatModel(responses=['{"start": null, "end": null}'])

    LlmPeriodExtractor(chat_model).extract("Une randonnée la semaine prochaine ?", FRIDAY)

    assert '- « la semaine prochaine » : {"start": "2026-12-14", "end": "2026-12-20"}' in chat_model.prompts[0]


def test_prompt_lists_the_months():
    chat_model = FakeRecordingChatModel(responses=['{"start": null, "end": null}'])

    LlmPeriodExtractor(chat_model).extract("Un concert en janvier ?", FRIDAY)

    assert '- « en janvier » : {"start": "2027-01-01", "end": "2027-01-31"}' in chat_model.prompts[0]
