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


def test_judge_answer_parsing() -> None:
    from detbench._units import parse_probability

    assert parse_probability("0.85") == 0.85
    assert parse_probability("Probability: 1") == 1.0
    assert parse_probability(".3") == 0.3
    assert parse_probability("I cannot tell") is None
    assert parse_probability("12.5") is None


def test_units_buckets_and_full_cap() -> None:
    from detbench._units import units

    text = " ".join(["One two three four five six seven eight nine ten."] * 80)  # 800 words
    us = units([{"id": "d:1", "domain": "d", "text": text}], [])
    lengths = {u["length"]: u["words"] for u in us}
    assert set(lengths) == {"50", "150", "300", "full"}
    assert lengths["300"] == 300 and lengths["full"] <= 600


def test_harmony_final_channel() -> None:
    from detbench._text import normalize
    from detbench.gpu_generate import clean

    assert clean("analysisLet me count words.assistantfinalThe answer.") == "The answer."
    assert normalize("analysisLet me count.assistantfinalThe answer.") == "The answer."
    assert clean("analysisWe need 159 words, count manually") == ""
