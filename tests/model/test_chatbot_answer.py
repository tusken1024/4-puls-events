"""Tests UNITAIRES de ``AnswerSource`` et ``ChatbotAnswer``."""

import dataclasses
import json

import pytest

from puls_events.model import AnswerSource, ChatbotAnswer, Chunk, SearchResult


def make_result(metadata: dict) -> SearchResult:
    chunk = Chunk(id="evt-1-0", event_uid="evt-1", text="Concert de jazz à Évry", metadata=metadata)
    return SearchResult(chunk=chunk, score=0.87)


def test_source_is_built_from_chunk_metadata():
    result = make_result(
        {
            "title": "Concert de jazz",
            "city": "Évry",
            "daterange": "samedi 13 juin",
            "url": "https://openagenda.com/jazz",
            "chunk_index": 0,  # métadonnée interne, non reprise dans la source
        }
    )

    source = AnswerSource.from_search_result(result)

    assert source == AnswerSource(
        event_uid="evt-1",
        title="Concert de jazz",
        city="Évry",
        daterange="samedi 13 juin",
        url="https://openagenda.com/jazz",
        score=0.87,
    )


def test_missing_metadata_gives_none():
    source = AnswerSource.from_search_result(make_result({}))

    assert source.title is None
    assert source.url is None
    assert source.event_uid == "evt-1"  # vient du chunk, toujours présent


def test_answer_converts_to_json():
    source = AnswerSource.from_search_result(make_result({"title": "Concert de jazz"}))
    chatbot_answer = ChatbotAnswer(answer="Allez au concert !", sources=[source])

    # asdict convertit aussi les dataclasses imbriquées (la liste de sources).
    text = json.dumps(dataclasses.asdict(chatbot_answer), ensure_ascii=False)

    assert json.loads(text) == {
        "answer": "Allez au concert !",
        "sources": [
            {
                "event_uid": "evt-1",
                "title": "Concert de jazz",
                "city": None,
                "daterange": None,
                "url": None,
                "score": 0.87,
            }
        ],
    }


def test_is_immutable():
    chatbot_answer = ChatbotAnswer(answer="...", sources=[])

    with pytest.raises(dataclasses.FrozenInstanceError):
        chatbot_answer.answer = "autre"
