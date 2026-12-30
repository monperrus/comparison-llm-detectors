"""Tests of the comparison of v2 with the email model: test documents, instrument check."""

from __future__ import annotations

import json

import pytest

from detbench import _imitate
from detbench import _model_compare as mc


def test_units_are_eval_half_300_word_texts_of_the_four_domains(tmp_path) -> None:
    rows = [{"doc": f"d{i}", "domain": dom, "length": n, "label": 1, "sha": f"{i}{dom}{n}"}
            for i in range(20) for dom in ("iclr", "arxiv") for n in ("150", "300")]
    (tmp_path / "units.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = mc.units(tmp_path)
    assert 0 < len(got) < 20
    assert all(u["domain"] == "iclr" and u["length"] == "300" and _imitate.half(u["doc"]) == "eval" for u in got)


def test_score_check_takes_the_shared_texts_and_refuses_too_few() -> None:
    old = {str(i): 0.5 for i in range(120)}
    assert mc._difference({**old, "3": 0.7, "new": 0.0}, old) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        mc._difference({"1": 0.5}, old)
