"""Pre-registered analysis: TPR at 1% FPR (cross-fitted), AUROC, cluster bootstrap, H1-H5 verdicts.

One bootstrap loop per setting evaluates every detector on the same resampled documents, so the
pairwise differences are paired. In a replicate, the k-th drawn document gets fold k % 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._metrics import FPR_TARGET, auroc, threshold

ZERO_SHOT = ("binoculars", "fastdetectgpt")
PRIMARY_DOMAINS = ("iclr", "essay_native", "essay_nonnative", "wikipedia")
N_BOOT = 10_000
SEED = 20261128


@dataclass
class Setting:
    name: str
    units: pd.DataFrame  # one row per unit, columns: doc, label, domain, generator, + one column per detector
    detectors: list[str]
    point: dict[str, dict[str, float]] = field(default_factory=dict)
    boot: dict[str, np.ndarray] = field(default_factory=dict)  # detector -> TPR per replicate


def _tpr_crossfit(scores: np.ndarray, label: np.ndarray, fold: np.ndarray) -> tuple[float, float]:
    tprs, fprs = [], []
    for k in (0, 1):
        h_cal = scores[(label == 0) & (fold != k)]
        t = threshold(h_cal, FPR_TARGET)
        tprs.append(np.mean(scores[(label == 1) & (fold == k)] > t))
        fprs.append(np.mean(scores[(label == 0) & (fold == k)] > t))
    return float(np.mean(tprs)), float(np.mean(fprs))


def evaluate(s: Setting, n_boot: int = N_BOOT, seed: int = SEED) -> Setting:
    u = s.units.reset_index(drop=True)
    docs = np.array(sorted(u.doc.unique()))
    doc_index = {d: i for i, d in enumerate(docs)}
    di = u.doc.map(doc_index).to_numpy()
    rows_of = [np.flatnonzero(di == i) for i in range(len(docs))]
    label = u.label.to_numpy()
    base_fold = di % 2
    for d in s.detectors:
        x = u[d].to_numpy(dtype=float)
        tpr, fpr = _tpr_crossfit(x, label, base_fold)
        s.point[d] = {"tpr": tpr, "fpr": fpr, "auroc": auroc(x[label == 0], x[label == 1]),
                      "n_human": int((label == 0).sum()), "n_ai": int((label == 1).sum())}
    rng = np.random.default_rng(seed)
    out = {d: np.empty(n_boot) for d in s.detectors}
    xs = {d: u[d].to_numpy(dtype=float) for d in s.detectors}
    for b in range(n_boot):
        draw = rng.integers(0, len(docs), len(docs))
        idx = np.concatenate([rows_of[i] for i in draw])
        fold = np.concatenate([np.full(len(rows_of[i]), k % 2) for k, i in enumerate(draw)])
        lab = label[idx]
        for d in s.detectors:
            out[d][b] = _tpr_crossfit(xs[d][idx], lab, fold)[0]
    s.boot = out
    return s


def ci(v: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def beats(s: Setting, a: str, b: str) -> bool:
    return ci(s.boot[a] - s.boot[b])[0] > 0


def recommended(s: Setting) -> list[str]:
    """Detectors that no other detector beats (pre-registered decision rule)."""
    return [d for d in s.detectors if not any(beats(s, o, d) for o in s.detectors if o != d)]


def verdict(diff_ci: tuple[float, float], margin: float = 0.0) -> str:
    """supported: CI entirely above margin; refuted: entirely below; else inconclusive."""
    lo, hi = diff_ci
    if lo > margin:
        return "supported"
    if hi < margin:
        return "refuted"
    return "inconclusive"


def fpr_by_group(units: pd.DataFrame, det: str, group: str, cal_mask: np.ndarray) -> pd.Series:
    """FPR per group value at the threshold calibrated on the human units selected by cal_mask."""
    t = threshold(units.loc[cal_mask & (units.label == 0), det].to_numpy(dtype=float))
    h = units[units.label == 0]
    return h.groupby(group)[det].apply(lambda v: float(np.mean(v.to_numpy(dtype=float) > t)))
