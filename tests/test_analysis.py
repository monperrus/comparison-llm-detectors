"""Analysis on synthetic data: a perfect, a random and a tied detector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from detbench._analysis import Setting, evaluate, recommended, verdict


def _units(n_docs: int = 300, k_ai: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_docs):
        rows.append({"doc": f"d{i}", "label": 0})
        rows += [{"doc": f"d{i}", "label": 1} for _ in range(k_ai)]
    u = pd.DataFrame(rows)
    u["perfect"] = np.where(u.label == 1, 10.0, 0.0) + rng.normal(0, 1, len(u))
    u["perfect2"] = u["perfect"] + rng.normal(0, 1e-6, len(u))
    u["random"] = rng.normal(0, 1, len(u))
    return u


def test_known_positive_negative_and_tie() -> None:
    s = evaluate(Setting("t", _units(), ["perfect", "perfect2", "random"]), n_boot=200)
    assert s.point["perfect"]["tpr"] == 1.0
    assert s.point["random"]["tpr"] < 0.05
    assert s.point["perfect"]["auroc"] == 1.0
    assert 0.4 < s.point["random"]["auroc"] < 0.6
    assert sorted(recommended(s)) == ["perfect", "perfect2"]  # a tie is kept, never broken


def test_verdict_margins() -> None:
    assert verdict((0.01, 0.2)) == "supported"
    assert verdict((-0.2, -0.01)) == "refuted"
    assert verdict((-0.1, 0.1)) == "inconclusive"
    assert verdict((0.25, 0.4), margin=0.2) == "supported"
    assert verdict((0.1, 0.3), margin=0.2) == "inconclusive"
