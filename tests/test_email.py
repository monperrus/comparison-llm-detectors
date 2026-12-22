"""Emails: every text below is invented."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from detbench import _email as E

BODY = "I read your paper on program repair and I have a question about the second experiment."


@pytest.mark.parametrize("greeting", ["Dear Prof. Smith,", "Dear Professor Jane A. Smith,", "Hi Jane,", "Hello!",
                                      "Dear Dr. Smith", "Good morning Jane,", "To whom it may concern:", "Hi."])
def test_greeting_is_removed(greeting: str) -> None:
    assert E.normalize(f"{greeting}\n\n{BODY}") == BODY


def test_a_first_sentence_is_not_a_greeting() -> None:
    t = "Hello from the organising team of the third invented workshop on the repair of programs. We invite you."
    assert E.normalize(t) == t


@pytest.mark.parametrize("end", ["Best regards,\nJane Doe\n+46 1234", "Thanks,\nJ", "Kind regards\n\nJane", "Best, Jane",
                                 "Jane Doe, PhD\nInvented University", "-- \nJane", "Yours sincerely,\nJane"])
def test_signature_is_removed(end: str) -> None:
    assert E.normalize(f"Dear Jane,\n\n{BODY}\n\n{end}") == BODY


def test_quoted_history_is_removed() -> None:
    assert E.normalize(f"{BODY}\n\nOn Mon, 3 Jan 2020, Joe wrote:\n> old text") == BODY


def test_surface_is_the_same_for_word_processor_and_plain_text() -> None:
    a = "Hi Jane,\n\nIt’s a “small” café — really…\n\n- see https://x.org/a?b=c.\n- or mail me (joe@x.org)."
    b = "Hi Jane,\nIt's a \"small\" cafe -- really...\nsee http://y.com/.\nor mail\nme (joe@y.com)."
    assert E.normalize(a) == E.normalize(b)
    assert E.normalize(a) == "It's a small cafe, really. see LINK. or mail me LINK."


def test_normalize_is_idempotent() -> None:
    t = E.normalize(f"Dear Jane,\n\n{BODY} See www.x.org.\n\n1) one\n2) two.\n\nCheers,\nJoe")
    assert E.normalize(t) == t


def test_english() -> None:
    assert E.is_english(BODY)
    assert not E.is_english("Je vous écris pour vous demander si le projet est ouvert à une collaboration avec nous.")
    assert not E.is_english("Jag skriver för att fråga om det är möjligt att göra ett arbete med er i vår och på KTH.")


def test_split_by_time() -> None:
    d = [datetime(y, 6, 1, tzinfo=UTC) for y in (2020, 2021, 2022)]
    assert [E.split_of(x) for x in d] == ["train", "val", "test"]
    with pytest.raises(ValueError):
        E.split_of(datetime(2022, 11, 30, tzinfo=UTC))


def test_template_shared_by_two_senders_is_kept_once() -> None:
    rows = [{"key": k, "split": s, "text": BODY + x} for k, s, x in
            (("a", "train", " Bye."), ("b", "test", " Hi."), ("c", "val", ""))]
    assert [r["key"] for r in E.drop_duplicates(rows)] == ["b"]


def test_typing_habits_are_removed() -> None:
    assert E.normalize("agenda: tests; the KTH demo at 10:30, then \"questions\"...") == \
        "Agenda, tests, the Kth demo at 10.30, then questions."
    assert E.normalize("Shall we meet?") == "Shall we meet?"
