"""How many detector queries per text an evasion needs, from the existing runs (exploratory, not pre-registered).

A query is one score of one text by the attacked detector (the selector). Feedback loop: one query per round
(round r's rewrite is scored once). Best-of-N: one query per distinct candidate text of a step. A text counts as
evaded at budget B if its final text is valid, at or below the target, and was reached within B queries: for
the loop, its round; for best-of-N, the queries up to the step of its final (walked-back) trajectory text.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from . import _bestofn

BUDGETS = (1, 2, 5, 10, 25, 50, 100, 200, 400, 800)
LOOPS = {"evade": "feedback loop, Llama-3.3-70B", "evade-terra": "feedback loop, gpt-5.6-terra",
         "evade-deepseek": "feedback loop, deepseek-v4-flash",
         "evade-sonnet": "feedback loop, claude-sonnet-5-5", "evade-kimi": "feedback loop, kimi-k3",
         "evade-sonnet-v2": "feedback loop, claude-sonnet-5-5, against desklib v2"}
SEARCHES = {"bestofn-deepseek": "best-of-N, deepseek-v4-flash, desklib selects",
            "bestofn-fdg-deepseek": "best-of-N, deepseek-v4-flash, Fast-DetectGPT selects",
            "bestofn-sa-deepseek": "best-of-N, deepseek-v4-flash, SuperAnnotate selects",
            "bestofn-raid-deepseek": "best-of-N, deepseek-v4-flash, desklib selects, RAID texts",
            "bestofn-qwen38": "best-of-N, Qwen3.8-27B, desklib selects",
            "bestofn-defended": "best-of-N, deepseek-v4-flash, fine-tuned desklib selects",
            "bestofn-defended-logit": "best-of-N, deepseek-v4-flash, fine-tuned desklib's logit selects"}


def _read(p: Path) -> list[dict]:
    return _bestofn._read(p)


def loop_costs(data: Path, exp: str) -> dict:
    """Per text: queries spent, and the queries at which it was evaded (None if it was not)."""
    fin = _read(data / exp / "finals.jsonl")
    return {"n": len(fin), "spent": [r["rounds_run"] for r in fin],
            "evaded_at": [r["round"] if r["evaded"] else None for r in fin]}


def _step_key(step: list[int]) -> tuple[int, int]:
    return (step[0], step[1])


def fpr1_threshold(data: Path, detector: str, dataset: str = "benchmark") -> float:
    """The detector's score at the 99th percentile of the primary human texts: about its 1%-FPR threshold
    (the reports' TPR uses a cross-fitted threshold; this one is for the query curve only)."""
    import numpy as np

    sc = {r["sha"]: r["score"] for r in _read(_bestofn.scores_file(data, dataset)) if r["detector"] == detector}
    return float(np.quantile([sc[u["sha"]] for u in _bestofn.humans(data, dataset)], 0.99))


def search_costs(data: Path, exp: str) -> dict:
    d = data / exp
    per: dict[str, list[tuple[tuple[int, int], int]]] = {}
    for r in _read(d / "cands.jsonl"):
        per.setdefault(r["id"], []).append((_step_key(r["step"]), len({c["sha"] for c in r["cands"]})))
    cfg = _bestofn.config_of(d)
    sel, ds = cfg["selector"], cfg["dataset"]
    st = _bestofn.state(_bestofn.load_jobs(data, sel, ds), d, sel)
    st.pop("_scores")
    fin = {r["id"]: r for r in _read(d / "finals.jsonl")}
    thr = fpr1_threshold(data, sel, ds)
    spent, evaded_at, under_thr_at = [], [], []
    for uid, s in st.items():
        q = per.get(uid, [])
        spent.append(sum(n for _, n in q))
        f = fin[uid]
        if f["evaded"]:
            upto = _step_key(s["traj"][f["k"]]["step"])
            evaded_at.append(sum(n for k, n in q if k <= upto))
        else:
            evaded_at.append(None)
        first = next((t for t in s["traj"] if t["score"] <= thr), None)  # search level, before validity
        under_thr_at.append(None if first is None else
                            sum(n for k, n in q if k <= _step_key(first["step"])))
    return {"n": len(st), "spent": spent, "evaded_at": evaded_at, "selector": sel, "threshold": thr,
            "under_thr_at": under_thr_at}


def curve(c: dict) -> dict[str, float]:
    return {str(b): sum(e is not None and e <= b for e in c["evaded_at"]) / c["n"] for b in BUDGETS}


def summary(c: dict) -> dict:
    ev = sorted(e for e in c["evaded_at"] if e is not None)
    q = statistics.quantiles(ev, n=4) if len(ev) >= 2 else [float("nan")] * 3
    total = sum(c["spent"])
    return {"n": c["n"], "evaded": len(ev), "median_evaded": statistics.median(ev) if ev else None,
            "q1_evaded": q[0], "q3_evaded": q[2], "total_queries": total, "queries_per_text": total / c["n"],
            "queries_per_evasion": total / len(ev) if ev else None, "curve": curve(c)}


def build(data: Path, out: Path) -> dict:
    s: dict[str, dict] = {}
    for exp, label in LOOPS.items():
        if (data / exp / "finals.jsonl").exists():
            s[exp] = {"label": label, **summary(loop_costs(data, exp))}
    for exp, label in SEARCHES.items():
        if (data / exp / "finals.jsonl").exists():
            c = search_costs(data, exp)
            u = sorted(e for e in c["under_thr_at"] if e is not None)
            s[exp] = {"label": label, "selector": c["selector"], **summary(c), "fpr1_threshold": c["threshold"],
                      "under_thr": len(u), "median_under_thr": statistics.median(u) if u else None,
                      "curve_under_thr": curve({"n": c["n"], "evaded_at": c["under_thr_at"]})}
    out.mkdir(parents=True, exist_ok=True)
    (out / "query-cost.json").write_text(json.dumps(s, indent=1) + "\n")
    (out / "query-cost.md").write_text(markdown(s))
    return s


def markdown(s: dict) -> str:
    f = lambda v: "–" if v is None else f"{v:,.0f}"
    pct = lambda v: f"{100 * v:.1f}"
    L = ["# Detector queries per text needed to evade (exploratory)", "",
         ("From the existing runs, not pre-registered. A query is one score of one text by the attacked detector "
          "(desklib, or the selector of a best-of-N arm). Evaded: the final text is valid and at or below the "
          "human median score of the attacked detector. The loops stop after 10 rounds and the searches after 2 "
          "passes, so the curves are bounded by those budgets."), "",
         "## Queries per evaded text", "",
         "| attack | evaded | median [IQR] queries per evaded text | queries spent per text | total queries / evasions |",
         "|---|---|---|---|---|"]
    for v in s.values():
        iqr = "" if v["median_evaded"] is None else f" [{f(v['q1_evaded'])}, {f(v['q3_evaded'])}]"
        L.append(f"| {v['label']} | {v['evaded']}/{v['n']} | {f(v['median_evaded'])}{iqr} | "
                 f"{v['queries_per_text']:,.1f} | {f(v['queries_per_evasion'])} |")
    L += ["", "## Share of texts evaded within a query budget per text (%)", "",
          "| attack | " + " | ".join(str(b) for b in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
    for v in s.values():
        L.append(f"| {v['label']} | " + " | ".join(pct(v["curve"][str(b)]) for b in BUDGETS) + " |")
    srch = [v for v in s.values() if "curve_under_thr" in v]
    if srch:
        L += ["", "## Best-of-N: share of texts whose search score went under the ~1%-FPR threshold (%)", "",
              ("Search level, before the validity judges (an invalid text later walks back): the queries until the "
               "trajectory first scored at or below the attacked detector's 99th percentile of human scores."), "",
              "| attack | threshold | reached | median queries | " + " | ".join(str(b) for b in BUDGETS) + " |",
              "|---|---|---|---|" + "---|" * len(BUDGETS)]
        for v in srch:
            L.append(f"| {v['label']} | {v['fpr1_threshold']:.4f} | {v['under_thr']}/{v['n']} | "
                     f"{f(v['median_under_thr'])} | " + " | ".join(pct(v["curve_under_thr"][str(b)]) for b in BUDGETS)
                     + " |")
    return "\n".join(L) + "\n"
