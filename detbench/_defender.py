"""Can desklib's owner win back the texts best-of-N evaded? (prereg/2026-12-02-defender.md)

Arm a: a new threshold for the released desklib, fit on derive-half human texts at 5% FPR (D1).
Arm b1: desklib fine-tuned on derive-half texts (gpu_defend.py), measured on the eval half (D2).
Arm b2: best-of-N against the fine-tuned desklib (`detbench bestofn run --exp bestofn-defended`), D3, reported
by `_bestofn`.

`prepare` writes data/defender/train.jsonl and eval.jsonl (split by `_imitate.half(doc)`), and the b2 search's
dataset data/defended/ (eval-half benchmark jobs and humans). `gpu_score.py --groups desklib,desklib-defended`
on gpu1 scores defender/texts.jsonl into data/defender/scores.jsonl; `build` reads it.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import _bestofn, _evade, _imitate
from ._metrics import threshold, tpr_at_fpr
from ._text import sha

RELEASED, DEFENDED = "desklib", "desklib-defended"
DETECTORS = [RELEASED, DEFENDED]
SEARCHES = {"benchmark": "bestofn-deepseek", "raid": "bestofn-raid-deepseek"}  # training material (B1, X1)
UNSEEN = ("x2", "benchmark", "bestofn-qwen38")  # eval only: an attack with another rewriter
RECAL_FPR = 0.05
FPRS = (0.01, 0.05, 0.10)


def _read(p: Path) -> list[dict]:
    return _bestofn._read(p)


def _write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def human_texts(data: Path, dataset: str) -> list[dict]:
    """{doc, sha, text} of the dataset's human texts."""
    src = data / "texts.jsonl" if dataset == "benchmark" else data / dataset / "texts.jsonl"
    text = {r["sha"]: r["text"] for r in _read(src)}
    return [{"doc": h["doc"], "sha": h["sha"], "text": text[h["sha"]]} for h in _bestofn.humans(data, dataset)]


def rows_of(data: Path) -> list[dict]:
    """Every text of the experiment: {sha, text, label (1 AI), dataset, kind, doc, half}."""
    out = []

    def add(dataset: str, kind: str, doc: str, text: str, label: int) -> None:
        out.append({"sha": sha(text), "text": text, "label": label, "dataset": dataset, "kind": kind, "doc": doc,
                    "half": _imitate.half(doc)})

    for ds, exp in SEARCHES.items():
        jobs = {j["id"]: j for j in _bestofn.load_jobs(data, _bestofn.DESKLIB, ds)}
        for h in human_texts(data, ds):
            add(ds, "human", h["doc"], h["text"], 0)
        for j in jobs.values():
            add(ds, "start", j["doc"], j["text0"], 1)
        for f in _read(data / exp / "finals.jsonl"):
            if f["k"] > 0:
                add(ds, "attacked", f["doc"], f["text"], 1)
        for a in _read(data / exp / "accepted.jsonl"):
            add(ds, "traj", jobs[a["id"]]["doc"], a["text"], 1)
    kind, ds, exp = UNSEEN
    for f in _read(data / exp / "finals.jsonl"):
        if f["k"] > 0 and _imitate.half(f["doc"]) == "eval":
            add(ds, kind, f["doc"], f["text"], 1)
    return out


def prepare(data: Path) -> dict:
    rows = rows_of(data)
    train = [r for r in rows if r["half"] == "derive" and r["kind"] != UNSEEN[0]]
    ev = [r for r in rows if r["half"] == "eval" and r["kind"] != "traj"]
    assert not {r["doc"] for r in train} & {r["doc"] for r in ev}, "a document is in both halves"
    d = data / "defender"
    _write(d / "train.jsonl", [{"text": r["text"], "label": r["label"], "dataset": r["dataset"], "kind": r["kind"],
                                "doc": r["doc"]} for r in train])
    _write(d / "eval.jsonl", [{k: r[k] for k in ("sha", "dataset", "kind", "doc", "label")} for r in ev])
    scored = {r["sha"]: r["text"] for r in ev + [r for r in train if r["kind"] == "human"]}
    _write(d / "texts.jsonl", [{"sha": k, "text": v} for k, v in sorted(scored.items())])
    _write(d / "train-humans.jsonl", [{k: r[k] for k in ("sha", "dataset", "doc")} for r in train
                                      if r["kind"] == "human"])
    # arm b2: the search's dataset "defended" = eval-half benchmark jobs and humans
    jobs = [j for j in _bestofn.load_jobs(data, _bestofn.DESKLIB, "benchmark") if _imitate.half(j["doc"]) == "eval"]
    _write(data / "defended" / "jobs.jsonl", [{k: j[k] for k in ("id", "doc", "domain", "task", "text0")}
                                              for j in jobs])
    _write(data / "defended" / "humans.jsonl", [{"doc": h["doc"], "sha": h["sha"]} for h in human_texts(data, "benchmark")
                                                if _imitate.half(h["doc"]) == "eval"])
    return {"train": dict(Counter(f"{r['dataset']}/{r['kind']}" for r in train)),
            "eval": dict(Counter(f"{r['dataset']}/{r['kind']}" for r in ev)),
            "texts_to_score": len(scored), "b2_jobs": len(jobs)}


def scores(data: Path) -> dict[tuple[str, str], float]:
    return {(r["sha"], r["detector"]): r["score"] for r in _read(data / "defender" / "scores.jsonl")}


def frame(data: Path, dataset: str, kind: str) -> pd.DataFrame:
    """Eval-half human texts of `dataset` (label 0) + its eval-half texts of `kind` (label 1), both detectors."""
    sc = scores(data)
    ev = [r for r in _read(data / "defender" / "eval.jsonl") if r["dataset"] == dataset and r["kind"] in ("human", kind)]
    return pd.DataFrame([{"doc": r["doc"], "label": r["label"], **{d: sc[(r["sha"], d)] for d in DETECTORS}}
                         for r in ev])


def recalibrate(data: Path) -> dict:
    """Arm a: the released desklib with a threshold at RECAL_FPR on derive-half humans of each dataset."""
    sc = scores(data)
    out = {}
    for ds in SEARCHES:
        h_train = np.array([sc[(r["sha"], RELEASED)] for r in _read(data / "defender" / "train-humans.jsonl")
                            if r["dataset"] == ds])
        t = threshold(h_train, RECAL_FPR)
        df = frame(data, ds, "attacked")
        h, a = df[df.label == 0], df[df.label == 1]
        x = {"threshold": t, "n_train_human": len(h_train), "eval_tpr": float(np.mean(a[RELEASED] > t)),
             "eval_fpr": float(np.mean(h[RELEASED] > t)),
             "crossfit_tpr": {str(f): tpr_at_fpr(h[RELEASED].to_numpy(), h.doc.to_numpy(), a[RELEASED].to_numpy(),
                                                 a.doc.to_numpy(), f)["tpr"] for f in FPRS}}
        x["D1"] = "supported" if x["eval_tpr"] < 0.5 else "refuted"
        out[ds] = x
    return out


def build(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    kinds = {"benchmark": ("attacked", "start", UNSEEN[0]), "raid": ("attacked", "start")}
    res: dict = {"recalibrate": recalibrate(data), "finetuned": {}}
    for ds, ks in kinds.items():
        res["finetuned"][ds] = {}
        for k in ks:
            df = frame(data, ds, k)
            res["finetuned"][ds][k] = {"n_ai": int((df.label == 1).sum()), "n_human": int((df.label == 0).sum()),
                                       **_evade.analyse(df, DETECTORS, n_boot)}
    ft = res["finetuned"]
    ok = all(ft[ds]["attacked"][DEFENDED]["tpr"] >= 0.9 and ft[ds]["start"][DEFENDED]["tpr"] >= 0.99
             for ds in SEARCHES)
    res["D1"] = "supported" if all(v["D1"] == "supported" for v in res["recalibrate"].values()) else "refuted"
    res["D2"] = "supported" if ok else "refuted"
    out.mkdir(parents=True, exist_ok=True)
    (out / "defender.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "defender.md").write_text(markdown(res))
    return res


def logit_scores(data: Path, want: set[str]) -> dict[tuple[str, str], float]:
    """The fine-tuned desklib's logits of the b2 texts (data/defender/scores-logit.jsonl), once they exist
    (prereg/2026-12-29-defended-logit.md): refused unless sigmoid(logit) is the stored probability."""
    f = data / "defender" / "scores-logit.jsonl"
    if not f.exists():
        return {}
    p = scores(data)
    lg = {r["sha"]: r["score"] for r in _read(f) if r["sha"] in want}
    assert set(lg) == want, "a b2 human or starting text lacks a logit"
    worst = max(abs(1 / (1 + math.exp(-v)) - p[(k, DEFENDED)]) for k, v in lg.items())
    assert worst < 1e-6, f"sigmoid(logit) differs from the stored probability by {worst}"
    return {(k, _bestofn.DEFENDED_LOGIT): v for k, v in lg.items()}


def selector_scores(data: Path) -> int:
    """data/defended/scores-gpu.jsonl: the four detectors' scores (data/scores-gpu.jsonl) and the fine-tuned
    desklib's (data/defender/scores.jsonl) of the b2 search's humans and starting texts; returns the rows."""
    d = data / "defended"
    want = {h["sha"] for h in _read(d / "humans.jsonl")} | {sha(j["text0"]) for j in _read(d / "jobs.jsonl")}
    sc = {(r["sha"], r["detector"]): r["score"] for r in _read(data / "scores-gpu.jsonl")
          if r["sha"] in want and r["detector"] in _bestofn.DETECTORS}
    sc |= {(r["sha"], r["detector"]): r["score"] for r in _read(data / "defender" / "scores.jsonl")
           if r["sha"] in want and r["detector"] == DEFENDED}
    assert len(sc) == len(want) * (len(_bestofn.DETECTORS) + 1), "a b2 human or starting text lacks a score"
    sc |= logit_scores(data, want)
    rows = [{"sha": k[0], "detector": k[1], "score": v} for k, v in sorted(sc.items())]
    _write(d / "scores-gpu.jsonl", rows)
    return len(rows)


KIND_NAMES = {"attacked": "best-of-N finals (attacked)", "start": "starting texts (unattacked)",
              "x2": "X2 finals (Qwen3.8 rewriter, not trained on)"}


def markdown(r: dict) -> str:
    pct = lambda v: f"{100 * v:.1f}"
    ci = lambda c: f"[{pct(c[0])}, {pct(c[1])}]"
    L = ["# Defending desklib against best-of-N (prereg/2026-12-02-defender.md)", "",
         ("Training or calibration on the derive half of the documents (B1 benchmark and X1 RAID texts); every "
          "number below is on the eval half, which the defense never saw."), "",
         f"## Arm a: recalibrate the released desklib (D1: {r['D1']})", "",
         "| dataset | threshold (5% FPR on derive humans) | eval TPR / FPR at it | TPR at 1% / 5% / 10% FPR (cross-fitted) |",
         "|---|---|---|---|"]
    for ds, x in r["recalibrate"].items():
        c = x["crossfit_tpr"]
        L.append(f"| {ds} | {x['threshold']:.4f} | {pct(x['eval_tpr'])} / {pct(x['eval_fpr'])} | "
                 f"{pct(c['0.01'])} / {pct(c['0.05'])} / {pct(c['0.1'])} |")
    L += ["", f"## Arm b1: desklib fine-tuned on derive-half texts (D2: {r['D2']})", "",
          "| dataset | texts | n | released AUROC | released TPR@1% [95% CI] | fine-tuned AUROC | fine-tuned TPR@1% [95% CI] |",
          "|---|---|---|---|---|---|---|"]
    for ds, ks in r["finetuned"].items():
        for k, x in ks.items():
            a, b = x[RELEASED], x[DEFENDED]
            L.append(f"| {ds} | {KIND_NAMES[k]} | {x['n_ai']} vs {x['n_human']} | {a['auroc']:.3f} | "
                     f"{pct(a['tpr'])} {ci(a['tpr_ci'])} | {b['auroc']:.3f} | **{pct(b['tpr'])}** {ci(b['tpr_ci'])} |")
    L += ["", "Arm b2 (the attack rerun against the fine-tuned desklib, D3): `results/bestofn-defended.md`."]
    return "\n".join(L) + "\n"
