"""Sentence-boundary truncation."""

from __future__ import annotations

from detbench._text import sentences, truncate, words

TEN = "One two three four five six seven eight nine ten."


def test_sentences_split_on_terminal_punctuation() -> None:
    assert sentences('A b. "C d?" E f!') == ["A b.", '"C d?"', "E f!"]


def test_truncate_stops_at_target() -> None:
    text = " ".join([TEN] * 40)
    out = truncate(text, 50)
    assert out is not None and words(out) == 50 and out.endswith(".")


def test_truncate_too_short_is_none() -> None:
    assert truncate(TEN, 50) is None


def test_truncate_long_sentence_out_of_tolerance_is_none() -> None:
    # one 100-word sentence cannot make a 50-word prefix within +-20%
    assert truncate(" ".join(["w"] * 100) + ".", 50) is None


def test_truncate_tolerance_boundary() -> None:
    # 45 + 10 = 55 <= 60: accepted, 55 words
    text = " ".join(["w"] * 44) + " end. " + TEN + " " + TEN
    out = truncate(text, 50)
    assert out is not None and words(out) == 55


def test_normalize_strips_markdown_and_matches_gpu_copy() -> None:
    from detbench._text import normalize
    from detbench.gpu_generate import clean

    raw = "#####\n# Summary\n**Strengths:**\nThe paper is **clear**.\n\n<think>hmm</think>Second  line."
    assert normalize(raw) == "The paper is clear. Second line."
    assert clean(raw) == normalize(raw)
