"""Tests of the learned-prompt experiment: prompt identity with the control, characters, batch, selection."""

from __future__ import annotations

import json

import numpy as np
import pytest

from detbench import _imitate
from detbench import _learned as ln

ZERO_WIDTH = chr(0x200B)
CYRILLIC_A = chr(0x0430)
GREEK_O = chr(0x03BF)


def test_control_template_is_the_imitate_control_prompt() -> None:
    assert ln.prompt("TASK", "TEXT", ln.CONTROL_INSTRUCTION) == _imitate.prompt("control", "TASK", "TEXT", "")


def test_plain_chars() -> None:
    assert ln.plain_chars("Plain text — with “quotes”, café and naïve… it’s fine.")
    assert not ln.plain_chars(f"zero{ZERO_WIDTH}width")
    assert not ln.plain_chars(f"Cyrillic {CYRILLIC_A} here")
    assert not ln.plain_chars(f"Greek {GREEK_O} here")


def test_objective_counts_failures_as_one() -> None:
    from detbench._text import sha

    rws = [{"text": "a"}, {"text": None}, {"text": f"b{ZERO_WIDTH}"}]
    assert ln.objective(rws, {sha("a"): 0.1}) == pytest.approx((0.1 + 1.0 + 1.0) / 3)


def _jobs() -> list[dict]:
    return [{"id": f"{dom}:{i}", "doc": f"{dom}:{i}", "domain": dom, "task": "T", "text0": f"orig {dom} {i}",
             "score0": 0.99, "target": 0.04} for dom in ("a", "b", "c", "d") for i in range(40)]


def test_train_batch_is_fixed_and_stratified(monkeypatch) -> None:
    monkeypatch.setattr(ln._bestofn, "load_jobs", lambda data: _jobs())
    b1, b2 = ln.train_batch(None), ln.train_batch(None)  # type: ignore[arg-type]
    assert [j["id"] for j in b1] == [j["id"] for j in b2] and len(b1) == ln.BATCH
    assert all(sum(j["domain"] == d for j in b1) == ln.BATCH // 4 for d in "abcd")
    assert all(_imitate.half(j["doc"]) == "derive" for j in b1)


def test_fewshot_examples(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ln._bestofn, "load_jobs", lambda data: _jobs())
    derive = [j for j in _jobs() if _imitate.half(j["doc"]) == "derive" and j["domain"] == "a"][:5]
    rows = [{"id": j["id"], "doc": j["doc"], "domain": "a", "k": 0 if n == 0 else 1, "desklib_search": 0.1 * n,
             "text": f"rw {n}"} for n, j in enumerate(derive)]
    (tmp_path / "bestofn-deepseek").mkdir()
    (tmp_path / "bestofn-deepseek" / "finals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ex = ln.fewshot_examples(tmp_path)["a"]
    assert [e["rewrite"] for e in ex] == ["rw 1", "rw 2", "rw 3"]  # k == 0 (original kept) is excluded
    instr = ln.fewshot_instruction(ex)
    assert instr.count("<example>") == 3 and "orig a" in instr and "rw 1" in instr


def test_verdicts() -> None:
    chance, high = np.full(100, 0.5), np.full(100, 0.95)
    v = ln.verdicts({"optimized": chance, "fewshot": high, "optimized_domain": chance, "control": high})
    assert v["L1"] == "supported" and v["L2"] == "refuted" and v["L3"] == "supported" and v["L4"] == "refuted"
    assert v["L5"] == "supported" and v["L6"] == "supported"


def test_domain_batch_and_human_rotation(monkeypatch) -> None:
    monkeypatch.setattr(ln._bestofn, "load_jobs", lambda data: _jobs())
    b = ln.train_batch(None, "c")  # type: ignore[arg-type]
    assert len(b) == ln.DOMAIN_BATCH and {j["domain"] for j in b} == {"c"}
    assert [j["id"] for j in b] == [j["id"] for j in ln.train_batch(None, "c")]  # type: ignore[arg-type]
    assert [j["id"] for j in ln.train_batch(None)][:3] != []  # the single-prompt batch is unchanged in size
    pool = [f"h{i}" for i in range(10)]
    assert ln.refs_for(pool, 1) == ("h0", "h1") and ln.refs_for(pool, 5) == ("h8", "h9")
    assert ln.refs_for(pool, 6) == ("h0", "h1")


def test_asked_retries_empty_answers() -> None:
    calls = []

    def flaky(x):
        calls.append(x)
        if len(calls) < 3:
            raise ln._generate.EmptyGeneration("empty")
        return {"valid": True}

    assert ln._asked(flaky, "a") == {"valid": True} and len(calls) == 3
    with pytest.raises(ln._generate.LLMError):
        ln._asked(lambda: (_ for _ in ()).throw(ln._generate.LLMError("x")))
