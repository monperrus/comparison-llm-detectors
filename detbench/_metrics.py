"""Pre-registered metrics: cross-fitted TPR at 1% FPR, AUROC, cluster bootstrap."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

FPR_TARGET = 0.01


def auroc(human: np.ndarray, ai: np.ndarray) -> float:
    """P(score_ai > score_human) + 0.5 P(tie) (Mann-Whitney)."""
    allv = np.concatenate([human, ai])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    # average ranks for ties
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_ai = ranks[len(human) :].sum()
    n_h, n_a = len(human), len(ai)
    return float((r_ai - n_a * (n_a + 1) / 2) / (n_h * n_a))


def threshold(human: np.ndarray, fpr: float = FPR_TARGET) -> float:
    """Smallest threshold t with mean(human > t) <= fpr (decision: score > t)."""
    s = np.sort(human)
    k = int(np.ceil(len(s) * (1 - fpr))) - 1
    return float(s[min(max(k, 0), len(s) - 1)])


def tpr_at_fpr(
    h_score: np.ndarray, h_doc: np.ndarray, a_score: np.ndarray, a_doc: np.ndarray, fpr: float = FPR_TARGET
) -> dict[str, float]:
    """2-fold cross-fitting over human documents (prereg).

    Fold k: threshold from human docs of the other fold; TPR on AI texts paired with fold-k
    docs; FPR on fold-k human texts. Fold assignment = parity of a stable document index."""
    docs = np.unique(h_doc)
    fold_of = {d: i % 2 for i, d in enumerate(docs)}
    hf = np.array([fold_of[d] for d in h_doc])
    af = np.array([fold_of.get(d, -1) for d in a_doc])
    tprs, fprs = [], []
    for k in (0, 1):
        t = threshold(h_score[hf != k], fpr)
        tprs.append(float(np.mean(a_score[af == k] > t)))
        fprs.append(float(np.mean(h_score[hf == k] > t)))
    return {"tpr": float(np.mean(tprs)), "fpr": float(np.mean(fprs))}


def cluster_bootstrap(
    docs: np.ndarray, stat: Callable[[np.ndarray], float], n: int = 10_000, seed: int = 20261128
) -> tuple[float, float]:
    """95% percentile CI of stat(resampled doc ids), resampling documents with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(docs)
    vals = np.array([stat(rng.choice(uniq, size=len(uniq), replace=True)) for _ in range(n)])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
