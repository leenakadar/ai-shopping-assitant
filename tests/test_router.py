#
# # SPDX-License-Identifier: Apache-2.0
# # Copyright (c) 2026 Data Science Academy Pvt. Ltd. (https://www.datascience.one)
# ##
"""
tests/test_router.py
---------------------
Tests for the follow-up router in backend/main.py: the plain rules, the LLM
classifier with its check, retry and cap, and routing through /chat.
"""

# Standard imports
from collections.abc import Callable

# Third-party imports
import pytest
from fastapi.testclient import TestClient

# Project imports
import backend.main as main
from backend.main import (
    CLARIFY_REPLY,
    MAX_ROUTER_ATTEMPTS,
    ROUTE_CLARIFY,
    ROUTE_FOLLOW_UP,
    ROUTE_NEW_SEARCH,
    classify_with_llm,
    route_by_rules,
)

STORED = [{"product_name": "Phone A"}, {"product_name": "Phone B"}]


def make_product(name: str) -> dict:
    """Builds a minimal product dict with every field ProductResult needs."""
    return {
        "product_name": name, "brand": "X", "store": "Store A",
        "price": 10000.0, "mrp": 12000.0, "rating": 4.0, "review_count": 10,
        "key_specs": "8GB", "pros": "", "cons": "", "score": 70.0,
    }


def make_fake_llm(answers: list[str]) -> tuple[list[str], Callable[[str], str]]:
    """Builds a fake LLM that returns the given answers in order and records every prompt."""
    prompts: list[str] = []
    replies = iter(answers)

    def fake_llm(prompt: str) -> str:
        """Records the prompt and returns the next scripted answer."""
        prompts.append(prompt)
        return next(replies)

    return prompts, fake_llm


@pytest.fixture(autouse=True)
def clear_state() -> None:
    """Starts every test with no saved history or stored phones."""
    main._conversation_history.clear()
    main._last_products.clear()


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Replaces search, compare and the recommendation with stand-ins and counts the searches."""
    calls = {"search": 0}

    def fake_search(**kwargs: object) -> list[dict]:
        """Counts the call and returns two products."""
        calls["search"] += 1
        return [make_product("Phone A"), make_product("Phone B")]

    monkeypatch.setattr(main, "search_products", fake_search)
    monkeypatch.setattr(main, "compare_and_rank", lambda results, max_budget=None: results)
    monkeypatch.setattr(main, "get_recommendation", lambda *args, **kwargs: "reply")
    return calls


@pytest.mark.parametrize(
    "message, stored, expected",
    [
        ("best phone under 25000", STORED, ROUTE_NEW_SEARCH),
        ("which one under 15000?", STORED, ROUTE_NEW_SEARCH),
        ("which one has the best battery?", STORED, ROUTE_FOLLOW_UP),
        ("is phone a good?", STORED, ROUTE_FOLLOW_UP),
        ("tell me about the fifth one", STORED, ROUTE_CLARIFY),
        ("hello", STORED, None),
        ("which one", [], ROUTE_NEW_SEARCH),
    ],
)
def test_rules_choose_the_route(message: str, stored: list[dict], expected: str | None) -> None:
    """The plain rules pick the expected route, or None when they cannot decide."""
    assert route_by_rules(message, stored)[0] == expected


def test_classifier_accepts_valid_answer_first_try() -> None:
    """Happy path: a valid answer is used after one attempt."""
    prompts, fake_llm = make_fake_llm(["clarify"])
    assert classify_with_llm("hello", STORED, fake_llm)[0] == ROUTE_CLARIFY
    assert len(prompts) == 1


def test_classifier_recovers_after_bad_answer() -> None:
    """Failure and recovery: the rejected answer is fed back, and the retry succeeds."""
    prompts, fake_llm = make_fake_llm(["maybe", "follow_up"])
    route, _ = classify_with_llm("hello", STORED, fake_llm)
    assert route == ROUTE_FOLLOW_UP
    assert len(prompts) == 2
    assert "maybe" in prompts[1]


def test_classifier_stops_after_three_attempts() -> None:
    """Cap: after three invalid answers it stops and falls back to a new search."""
    prompts, fake_llm = make_fake_llm(["maybe"] * 10)
    route, _ = classify_with_llm("hello", STORED, fake_llm)
    assert route == ROUTE_NEW_SEARCH
    assert len(prompts) == 3
    assert MAX_ROUTER_ATTEMPTS == 3


def test_classifier_rejects_follow_up_when_nothing_was_shown() -> None:
    """Check: follow_up is not accepted when no phones are stored."""
    prompts, fake_llm = make_fake_llm(["follow_up"] * 10)
    route, _ = classify_with_llm("hello", [], fake_llm)
    assert route == ROUTE_NEW_SEARCH
    assert len(prompts) == MAX_ROUTER_ATTEMPTS


def test_classifier_falls_back_when_llm_call_fails() -> None:
    """Stop: an LLM error ends the attempts at once and falls back to a new search."""
    calls: list[str] = []

    def failing_llm(prompt: str) -> str:
        """Records the call, then fails like an unavailable LLM."""
        calls.append(prompt)
        raise RuntimeError("LLM unavailable")

    assert classify_with_llm("hello", STORED, failing_llm)[0] == ROUTE_NEW_SEARCH
    assert len(calls) == 1


def test_chat_follow_up_reuses_stored_phones(pipeline: dict[str, int]) -> None:
    """A follow-up through /chat skips the search and returns the stored phones."""
    client = TestClient(main.app)
    first = client.post("/chat", json={"message": "best phone"})
    session_id = first.json()["session_id"]
    second = client.post(
        "/chat", json={"message": "which one has the best battery?", "session_id": session_id}
    )
    names = [p["product_name"] for p in second.json()["top_products"]]
    assert names == ["Phone A", "Phone B"]
    assert pipeline["search"] == 1


def test_chat_clarifies_for_unknown_phone(pipeline: dict[str, int]) -> None:
    """A message about a phone that was not shown gets a clarifying question, with no search."""
    client = TestClient(main.app)
    first = client.post("/chat", json={"message": "best phone"})
    second = client.post(
        "/chat",
        json={"message": "tell me about the fifth one", "session_id": first.json()["session_id"]},
    )
    assert second.json()["recommendation"] == CLARIFY_REPLY
    assert pipeline["search"] == 1


def test_chat_new_budget_searches_again(pipeline: dict[str, int]) -> None:
    """A message with a new budget runs a new search."""
    client = TestClient(main.app)
    first = client.post("/chat", json={"message": "best phone"})
    client.post(
        "/chat",
        json={"message": "which one under 15000?", "session_id": first.json()["session_id"]},
    )
    assert pipeline["search"] == 2


def test_stored_products_have_no_nan() -> None:
    """Stored products never contain NaN, so a follow-up can build its response."""
    main.save_last_products("s", [{"product_name": "A", "pros": float("nan")}])
    assert main.get_last_products("s")[0]["pros"] == ""
