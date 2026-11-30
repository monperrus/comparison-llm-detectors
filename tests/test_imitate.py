"""Tests of the imitate-human experiment: feature instruments, rule derivation, final choice, verdicts."""

from __future__ import annotations

import numpy as np
import pytest

from detbench import _imitate as im

F = {f.key: f.fn for f in im.FEATURES}


def test_features_on_known_texts() -> None:
    t = "I don't know. Honestly, I think it's fine — maybe. Moreover, you see 2 cats (and 3 dogs); why?"
    assert F["contractions"](t) == pytest.approx(100 * 2 / 16)  # don't, it's; 16 words (digits are not words)
    assert F["first_person"](t) == pytest.approx(100 * 2 / 16)  # I, I
    assert F["second_person"](t) == pytest.approx(100 * 1 / 16)
    assert F["hedges"](t) == pytest.approx(100 * 3 / 16)  # Honestly, I think, maybe
    assert F["dashes"](t) == pytest.approx(100 * 1 / 16)
    assert F["parentheses"](t) == pytest.approx(100 * 1 / 16)
    assert F["digits"](t) == pytest.approx(100 * 2 / 16)
    assert F["questions"](t) == pytest.approx(100 * 1 / 16)
    assert F["openers"](t) == pytest.approx(100 * 1 / 3)  # "Moreover, ..." is 1 of 3 sentences
    assert F["lower_start"]("ok then. Fine. sure.") == pytest.approx(100 * 2 / 3)
    assert F["sent_len_sd"]("One two three four. Five six three four.") == 0  # boundary: equal lengths
    assert F["ttr"]("the the the the") == 0.25


def test_half_is_fixed_and_balanced() -> None:
    docs = [f"essay:{i}" for i in range(2000)]
    halves = [im.half(d) for d in docs]
    assert halves == [im.half(d) for d in docs]
    assert 900 < halves.count("derive") < 1100


def test_rules_direction_and_render() -> None:
    human = ["I think it's ok. Short. And then a much longer sentence that goes on for quite a while here."] * 5
    model = ["Moreover, the framework demonstrates substantial improvements. Furthermore, it is robust."] * 5
    human[0] += " Yes."
    model[0] += " Indeed."
    rules = im.feature_rules(human, model)
    keys = {r["key"]: r["d"] for r in rules}
    assert keys["contractions"] > 0 and keys["openers"] < 0 and keys["word_len"] < 0
    text = im.render_rules(rules, [{"word": "framework"}])
    do, dont = text.split("Do not:")
    assert "Use contractions" in do and "start sentences with connectives" in dont
    assert "Do not" not in dont and "framework" in dont


def test_overused_words() -> None:
    human = [f"the cat sat on the mat number {i}" for i in range(200)]
    model = [f"the framework delves into the robust mat {i}" for i in range(200)]
    words = [w["word"] for w in im.overused_words(human, model)]
    assert "framework" in words and "the" not in words and "mat" not in words


def test_choose_and_prompts() -> None:
    calls = []

    def valid() -> bool:
        calls.append(1)
        return True

    assert im.choose(None, valid) == "original"
    assert im.choose({"text": None}, valid) == "original" and not calls  # wrong length: no judge call
    assert im.choose({"text": "x"}, valid) == "rewrite" and calls
    assert im.choose({"text": "x"}, lambda: False) == "original"
    p_rules = im.prompt("rules", "TASK", "TEXT", "Do:\n- RULE")
    p_ctrl = im.prompt("control", "TASK", "TEXT", "Do:\n- RULE")
    assert "RULE" in p_rules and "RULE" not in p_ctrl and "TEXT" in p_ctrl and "300 words" in p_ctrl


def test_verdicts() -> None:
    near_chance, high = np.full(100, 0.55), np.full(100, 0.9)
    near_chance[:5] = 0.45
    assert im.verdicts(near_chance, high)["I1"] == "supported"
    assert im.verdicts(near_chance, high)["I2"] == "supported"
    assert im.verdicts(high, high)["I1"] == "refuted"
    assert im.verdicts(high, high)["I2"] == "refuted"


def test_rewrite_retries_an_empty_answer_once(monkeypatch) -> None:
    from detbench import _generate

    calls = []

    def fake(model, p, max_tokens=_generate.MAX_TOKENS, timeout=600):
        calls.append(max_tokens)
        if len(calls) < 3:
            raise _generate.EmptyGeneration("empty content (finish_reason=length)")
        return {"text": "ok", "model": model, "finish_reason": "stop"}

    monkeypatch.setattr(_generate, "complete", fake)
    assert im._rewrite("m", "p")["finish_reason"].startswith("empty twice")
    assert calls == [_generate.MAX_TOKENS, _generate.RETRY_MAX_TOKENS]
    calls.clear()
    calls.append(0)  # next answer: empty once, then text
    assert im._rewrite("m", "p")["text"] == "ok"
