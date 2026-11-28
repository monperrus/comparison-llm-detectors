"""Build results/report.md and results/summary.json from units and scores (prereg + Amendment 3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import _analysis as A
from ._metrics import threshold

JUDGE = "llm_judge"
ALL_GPU = ("binoculars", "fastdetectgpt", "loglik", "logrank", "desklib", "superannotate", "radar", "roberta_openai")
# Pre-registration, "Instrument validation": a detector failing it is excluded and the reason reported.
EXCLUDED = {
    "radar": "scored the known-AI text (claude-sonnet-5-5, 0.0046) below the known-human 1903 text (0.0061); "
             "its wrapper reproduces the authors' own Space examples, so the failure is the detector's",
}
GPU = tuple(d for d in ALL_GPU if d not in EXCLUDED)


def load(data: Path) -> pd.DataFrame:
    units = pd.read_json(data / "units.jsonl", lines=True, dtype={"length": str})
    scores = pd.concat([pd.read_json(data / f, lines=True) for f in ("scores-gpu.jsonl", "scores-judge.jsonl")
                        if (data / f).exists()])
    wide = scores.drop_duplicates(["sha", "detector"]).pivot(index="sha", columns="detector", values="score")
    return units.join(wide, on="sha")


def _fmt(v: float) -> str:
    return f"{100 * v:.1f}"


def _ci(v: np.ndarray) -> str:
    lo, hi = A.ci(v)
    return f"[{_fmt(lo)}, {_fmt(hi)}]"


def _table(s: A.Setting) -> list[str]:
    rows = ["| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |", "|---|---|---|---|---|---|"]
    for d in sorted(s.detectors, key=lambda d: -s.point[d]["tpr"]):
        p = s.point[d]
        rows.append(f"| {d} | {_fmt(p['tpr'])} | {_ci(s.boot[d])} | {_fmt(p['fpr'])} | {p['auroc']:.3f} | "
                    f"{p['n_human']} / {p['n_ai']} |")
    return rows


def build(data: Path, out: Path, n_boot: int = A.N_BOOT) -> dict:
    u = load(data)
    main5 = u[u.domain != "toefl"]
    all_det = [d for d in (*GPU, JUDGE) if d in u.columns]
    gpu_det = [d for d in GPU if d in u.columns]
    summary: dict = {"settings": {}, "hypotheses": {}}
    md = ["# Results", "", ("TPR at 1% FPR in percent (cross-fitted thresholds), 95% cluster-bootstrap CIs "
          f"({n_boot} resamples). Pre-registration: `prereg/2026-11-28-detector-benchmark.md`."), ""]

    def run(name: str, units: pd.DataFrame, dets: list[str]) -> A.Setting:
        units = units.dropna(subset=dets)
        s = A.evaluate(A.Setting(name, units, dets), n_boot=n_boot)
        summary["settings"][name] = {d: {**s.point[d], "ci": A.ci(s.boot[d])} for d in dets}
        return s

    prim_u = main5[(main5.length == "300") & main5.domain.isin(A.PRIMARY_DOMAINS)]
    if JUDGE in all_det and prim_u[JUDGE].isna().any():  # judge still running: report without it
        all_det.remove(JUDGE)
        md += [f"⚠️ LLM judge left out: {int(prim_u[JUDGE].isna().sum())} primary units not judged yet.", ""]
    prim = run("primary", prim_u, all_det)
    rec = A.recommended(prim)
    summary["recommended"] = rec
    md += ["## Primary setting (300 words; iclr, essays, wikipedia)", "", *_table(prim), "",
           f"**Recommended set** (not beaten by any other detector): {', '.join(rec)}", ""]

    # H1
    zs = set(A.ZERO_SHOT)
    h1 = "supported" if set(rec) <= zs else ("refuted" if not set(rec) & zs else "inconclusive")
    summary["hypotheses"]["H1"] = {"verdict": h1, "recommended": rec}

    # Per length (GPU detectors only; arXiv excluded from the paired H2 comparison)
    md += ["## By length (all 5 domains reaching the length)", ""]
    by_len = {}
    for n in ("50", "150", "300", "full"):
        by_len[n] = run(f"length={n}", main5[main5.length == n], gpu_det)
        md += [f"### {n} words", "", *_table(by_len[n]), ""]
    h2 = {}
    s50 = run("H2:50", main5[(main5.length == "50") & main5.domain.isin(A.PRIMARY_DOMAINS)], gpu_det)
    s300 = run("H2:300", prim_u, gpu_det)
    for d in gpu_det:
        diff = s300.boot[d] - s50.boot[d]
        h2[d] = {"delta": s300.point[d]["tpr"] - s50.point[d]["tpr"], "ci": A.ci(diff),
                 "verdict": A.verdict(A.ci(diff), margin=0.20)}
    summary["hypotheses"]["H2"] = {"per_detector": h2,
                                   "verdict": "supported" if all(v["verdict"] == "supported" for v in h2.values())
                                   else "not supported for every detector"}

    # Per domain and per generator
    md += ["## By domain (300 words; arXiv at 150)", ""]
    for dom in sorted(main5.domain.unique()):
        n = "150" if dom == "arxiv" else "300"
        s = run(f"domain={dom}", main5[(main5.domain == dom) & (main5.length == n)], gpu_det)
        md += [f"### {dom}", "", *_table(s), ""]
    md += ["## By generator (primary setting; same human texts)", ""]
    for g in sorted(prim_u[prim_u.label == 1].generator.unique()):
        s = run(f"generator={g}", prim_u[(prim_u.label == 0) | (prim_u.generator == g)], all_det)
        md += [f"### {g}", "", *_table(s), ""]

    # H3: FPR non-native - native at the pooled primary threshold, bootstrap over documents
    rng = np.random.default_rng(A.SEED)
    h_prim = prim_u[prim_u.label == 0].dropna(subset=gpu_det)
    h3 = {}
    for d in ("binoculars", "fastdetectgpt", "loglik"):
        if d not in h_prim:
            continue
        x, dom = h_prim[d].to_numpy(float), h_prim.domain.to_numpy()
        point = _fpr_gap(x, dom)
        boots = np.array([_fpr_gap(x[i], dom[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))])
        h3[d] = {"delta": point, "ci": A.ci(boots), "verdict": A.verdict(A.ci(boots))}
    summary["hypotheses"]["H3"] = h3

    # H4: Binoculars, gemma+llama vs claude-sonnet-5-5
    if "binoculars" in prim_u:
        open_w = ("google/gemma-3-27b-it", "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic")
        a = run("H4:open", prim_u[(prim_u.label == 0) | prim_u.generator.isin(open_w)], ["binoculars"])
        b = run("H4:sonnet", prim_u[(prim_u.label == 0) | (prim_u.generator == "claude-sonnet-5-5")], ["binoculars"])
        diff = a.boot["binoculars"] - b.boot["binoculars"]
        summary["hypotheses"]["H4"] = {"delta": a.point["binoculars"]["tpr"] - b.point["binoculars"]["tpr"],
                                       "ci": A.ci(diff), "verdict": A.verdict(A.ci(diff))}
    # H5: best zero-shot vs judge
    if JUDGE in prim.detectors:  # else H5 is left out of the summary
        best = max(A.ZERO_SHOT, key=lambda d: prim.point[d]["tpr"])
        diff = prim.boot[best] - prim.boot[JUDGE]
        summary["hypotheses"]["H5"] = {"best_zero_shot": best, "delta": prim.point[best]["tpr"] - prim.point[JUDGE]["tpr"],
                                       "ci": A.ci(diff), "verdict": A.verdict(A.ci(diff))}

    # Liang replication: TOEFL at 50 words, threshold from the 5 domains' human units at 50 words
    toefl = u[(u.domain == "toefl") & (u.length == "50")]
    cal = main5[(main5.length == "50") & (main5.label == 0)]
    liang: dict[str, dict] = {}
    for d in gpu_det:
        t = threshold(cal[d].dropna().to_numpy(float))
        x = toefl[d].dropna().to_numpy(float) > t
        boots = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
        liang[d] = {"fpr": float(x.mean()), "ci": A.ci(boots), "n": len(x)}
    summary["liang_toefl_fpr_50w"] = liang

    # Excluded detectors: exploratory table only
    ex = [d for d in EXCLUDED if d in u.columns]
    if ex:
        s_ex = run("exploratory:excluded", prim_u, ex)
        md += ["## Excluded detectors (failed instrument validation; exploratory)", "",
               *[f"- {d}: {EXCLUDED[d]}" for d in ex], "", *_table(s_ex), ""]
    summary["excluded"] = EXCLUDED
    md += ["## Hypotheses", "", "```json", json.dumps(summary["hypotheses"], indent=1), "```", "",
           "## Liang et al. replication: FPR on TOEFL essays (50 words)", "",
           "| detector | FPR | 95% CI | n |", "|---|---|---|---|"]
    md += [f"| {d} | {_fmt(v['fpr'])} | [{_fmt(v['ci'][0])}, {_fmt(v['ci'][1])}] | {v['n']} |"
           for d, v in sorted(liang.items(), key=lambda kv: kv[1]["fpr"])]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _fpr_gap(x: np.ndarray, dom: np.ndarray) -> float:
    t = threshold(x)
    return float(np.mean(x[dom == "essay_nonnative"] > t) - np.mean(x[dom == "essay_native"] > t))
