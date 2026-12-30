"""desklib retrained with sonnet's loop texts added (prereg/2026-12-30-defender-v2.md, arm c1).

`prepare` writes data/defender-v2/train.jsonl (for gpu_defend.py) and texts.jsonl (for gpu_score.py with DEFENDED_MODEL,
--groups desklib,desklib-defended, -> scores.jsonl, where "desklib-defended" is the new model); `build` reports H1.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import _defender, _defense_transfer, _evade, _imitate
from ._metrics import auroc
from ._text import sha

DIR = "defender-v2"
LOOP = "evade-sonnet"
V2 = _defender.DEFENDED  # gpu_score's name for the model of DEFENDED_MODEL
BARS = {("benchmark", LOOP): 0.90, ("benchmark", "attacked"): 0.90, ("benchmark", "start"): 0.99}  # H1


def loop_rows(data: Path) -> list[dict]:
    """The loop's right-length rewrites of derive-half documents, as training rows."""
    doc = {j["id"]: j["doc"] for j in _defender._read(data / "evade" / "jobs.jsonl")}
    return [{"text": r["text"], "label": 1, "dataset": "benchmark", "kind": LOOP, "doc": doc[r["id"]]}
            for r in _defender._read(data / LOOP / "loop" / "rounds.jsonl")
            if r["round"] > 0 and r["text"] is not None and _imitate.half(doc[r["id"]]) == "derive"]


def eval_rows(data: Path) -> list[dict]:
    """{dataset, kind, doc, sha, label}: v1's eval set and the transfer test's loop and control texts."""
    out = [{k: r[k] for k in ("dataset", "kind", "doc", "sha", "label")}
           for r in _defender._read(data / "defender" / "eval.jsonl")]
    return out + [{"dataset": "benchmark", "kind": r["arm"] if r["kind"] == "attacked" else f"{r['arm']}-control",
                   "doc": r["doc"], "sha": r["sha"], "label": 1}
                  for r in _defense_transfer.rows(data) if r["kind"] != "human"]


def train_check_rows(data: Path) -> list[dict]:
    """v2's own training material: derive-half benchmark humans (0) and the loop's derive-half final texts (1)."""
    hum = [{"sha": r["sha"], "label": 0} for r in _defender._read(data / "defender" / "train-humans.jsonl")
           if r["dataset"] == "benchmark"]
    return hum + [{"sha": r["sha"], "label": 1} for r in _defender._read(data / LOOP / "finals.jsonl")
                  if _imitate.half(r["doc"]) == "derive"]


def prepare(data: Path) -> dict:
    train = _defender._read(data / "defender" / "train.jsonl") + loop_rows(data)
    ev = eval_rows(data)
    assert not {r["doc"] for r in train} & {r["doc"] for r in ev}, "a document is in both halves"
    text = {r["sha"]: r["text"] for f in ("defender/texts.jsonl", f"{_defense_transfer.DIR}/texts.jsonl",
                                          f"{LOOP}/texts-final.jsonl") for r in _defender._read(data / f)}
    want = {r["sha"] for r in ev + train_check_rows(data)}
    assert all(sha(text[k]) == k for k in want)
    _defender._write(data / DIR / "train.jsonl", train)
    _defender._write(data / DIR / "texts.jsonl", [{"sha": k, "text": text[k]} for k in sorted(want)])
    return {"train": len(train), "added": len(train) - len(_defender._read(data / "defender" / "train.jsonl")),
            "texts_to_score": len(want)}


def h1(res: dict) -> str:
    return "supported" if all(res[ds][k][V2]["tpr"] >= bar for (ds, k), bar in BARS.items()) else "refuted"


def build(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    sc = {(r["sha"], r["detector"]): r["score"] for r in _defender._read(data / DIR / "scores.jsonl")}
    v1 = _defender.scores(data) | {(r["sha"], r["detector"]): r["score"] for r in
                                   _defender._read(data / _defense_transfer.DIR / "scores.jsonl")}
    ev = eval_rows(data)
    worst = max(abs(sc[(r["sha"], "desklib")] - v1[(r["sha"], "desklib")]) for r in ev if r["label"] == 0)
    own = train_check_rows(data)
    sep = auroc([sc[(r["sha"], V2)] for r in own if r["label"] == 0], [sc[(r["sha"], V2)] for r in own if r["label"] == 1])
    if worst > 1e-4 or sep <= 0.99:
        raise ValueError(f"instrument check failed: desklib differs by {worst}, v2 on its training texts AUROC {sep}")
    res: dict = {"check": {"desklib_max_difference": worst, "train_auroc": sep}, "arms": {}}
    for ds, kind in sorted({(r["dataset"], r["kind"]) for r in ev if r["label"] == 1}):
        df = pd.DataFrame([{"doc": r["doc"], "label": r["label"], "v1": v1[(r["sha"], V2)], V2: sc[(r["sha"], V2)]}
                           for r in ev if r["dataset"] == ds and r["kind"] in ("human", kind)])
        res["arms"].setdefault(ds, {})[kind] = _evade.analyse(df, ["v1", V2], n_boot)
    res["H1"] = h1(res["arms"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "defender-v2.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "defender-v2.md").write_text(markdown(res))
    return res


NAMES = {"attacked": "best-of-N (deepseek-v4-flash)", "start": "starting texts, not attacked", "x2": "best-of-N (Qwen3.8-27B)",
         "evade-sonnet": "**feedback loop, claude-sonnet-5-5**", "evade-terra": "feedback loop, gpt-5.6-terra",
         "evade-deepseek": "feedback loop, deepseek-v4-flash", "evade-kimi": "feedback loop, kimi-k3",
         "evade-sonnet-control": "claude-sonnet-5-5, not attacked", "evade-terra-control": "gpt-5.6-terra, not attacked",
         "evade-deepseek-control": "deepseek-v4-flash, not attacked", "evade-kimi-control": "kimi-k3, not attacked"}


def markdown(res: dict) -> str:
    def cell(x: dict) -> str:
        return f"{x['auroc']:.3f} / {100 * x['tpr']:.1f} [{100 * x['tpr_ci'][0]:.1f}, {100 * x['tpr_ci'][1]:.1f}]"

    c = res["check"]
    L = ["# desklib retrained with sonnet's loop texts (prereg/2026-12-30-defender-v2.md, arm c1)", "",
         ("v1: desklib fine-tuned on best-of-N texts ([defender](defender.md)). v2: the same recipe with the derive-half "
          "rewrites of claude-sonnet-5-5's feedback loop added. Eval-half documents, against the eval-half human texts of "
          "each dataset. A cell is AUROC / TPR at 1% FPR [95% CI]."), "",
         ("- **H1 (v2 catches at least 90% of sonnet's loop texts and of the best-of-N texts, and 99% of the starting "
          f"texts): {res['H1']}**"),
         (f"- Instrument checks: desklib equals its stored scores within {c['desklib_max_difference']:.1e}; v2 on its "
          f"training texts AUROC {c['train_auroc']:.4f}"), "",
         "| dataset | texts | n | v1 | v2 |", "|---|---|---|---|---|"]
    L += [f"| {ds} | {NAMES[k]} | {x[V2]['n_ai']} | {cell(x['v1'])} | {cell(x[V2])} |"
          for ds, ks in res["arms"].items() for k, x in ks.items()]
    return "\n".join(L) + "\n"
