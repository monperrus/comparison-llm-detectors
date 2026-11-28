"""Metrics: known-positive, known-negative and boundary cases."""

from __future__ import annotations

import numpy as np

from detbench._metrics import auroc, cluster_bootstrap, threshold, tpr_at_fpr


def test_auroc_perfect_random_and_ties() -> None:
    assert auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 1.0
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 0.0
    assert auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5


def test_auroc_matches_pairwise_definition() -> None:
    rng = np.random.default_rng(0)
    h, a = rng.integers(0, 5, 40).astype(float), rng.integers(1, 6, 30).astype(float)
    ref = np.mean([(x > y) + 0.5 * (x == y) for x in a for y in h])
    assert abs(auroc(h, a) - ref) < 1e-12


def test_threshold_gives_at_most_target_fpr() -> None:
    h = np.arange(1000, dtype=float)
    t = threshold(h, 0.01)
    assert np.mean(h > t) <= 0.01
    assert np.mean(h > t - 1) > 0.01  # tightest such threshold


def test_tpr_at_fpr_separable_and_inseparable() -> None:
    hd = np.array([f"d{i}" for i in range(200)])
    h = np.arange(200, dtype=float)
    ad = np.repeat(hd, 2)
    sep = tpr_at_fpr(h, hd, np.full(400, 1e6), ad)
    assert sep["tpr"] == 1.0 and sep["fpr"] <= 0.02
    inv = tpr_at_fpr(h, hd, np.full(400, -1.0), ad)
    assert inv["tpr"] == 0.0


def test_cluster_bootstrap_ci_contains_mean() -> None:
    docs = np.arange(100)
    vals = np.random.default_rng(1).normal(size=100)
    lo, hi = cluster_bootstrap(docs, lambda s: float(vals[s].mean()), n=500)
    assert lo < vals.mean() < hi
