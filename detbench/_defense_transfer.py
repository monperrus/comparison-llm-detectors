"""Does the fine-tuned desklib catch the feedback loops' texts? (prereg/2026-12-30-defense-transfer.md)

`prepare` writes data/defense-transfer/texts.jsonl; `gpu_score.py --groups desklib,desklib-defended` on gpu1 scores it
into scores.jsonl there; `build` checks the scorer on the human texts and reports G1.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import _defender, _evade, _imitate, _report_evade

DIR = "defense-transfer"
JUDGED = "evade-sonnet"
# loop -> the benchmark generator of the same model
LOOPS = {"evade-sonnet": "claude-sonnet-5-5", "evade-terra": "gpt-5.6-terra", "evade-deepseek": "azure/deepseek-flash",
         "evade-kimi": "kimi-k3"}
TOLERANCE = 1e-4


def rows(data: Path) -> list[dict]:
    """{arm, kind (human, attacked, control), doc, sha, text}, eval-half documents only."""
    text = {r["sha"]: r["text"] for r in _defender._read(data / "texts.jsonl")}
    units = _defender._read(data / "units.jsonl")
    out = [{"arm": "human", "kind": "human", **h} for h in _defender.human_texts(data, "benchmark")]
    for exp, gen in LOOPS.items():
        fin = _defender._read(data / exp / "finals.jsonl")
        if not fin:
            continue
        out += [{"arm": exp, "kind": "attacked", "doc": r["doc"], "sha": r["sha"], "text": r["text"]} for r in fin]
        out += [{"arm": exp, "kind": "control", "doc": u["doc"], "sha": u["sha"], "text": text[u["sha"]]}
                for u in _evade.primary_units(units, gen)]
    return [r for r in out if _imitate.half(r["doc"]) == "eval"]


def prepare(data: Path) -> int:
    texts = {r["sha"]: r["text"] for r in rows(data)}
    _defender._write(data / DIR / "texts.jsonl", [{"sha": k, "text": v} for k, v in sorted(texts.items())])
    return len(texts)


def check(rs: list[dict], new: dict, stored: dict) -> float:
    """The largest difference between a human text's score in this run and its stored one; refused above TOLERANCE."""
    worst = max(abs(new[(r["sha"], d)] - stored[(r["sha"], d)]) for r in rs if r["kind"] == "human"
                for d in _defender.DETECTORS)
    if worst > TOLERANCE:
        raise ValueError(f"instrument check failed: a human text's score differs from the stored one by {worst}")
    return worst


def verdict(x: dict) -> tuple[str, str]:
    if x["tpr"] >= 0.9:
        return "supported", "the defense carries over to an attack and a model it was not trained on"
    if x["tpr_ci"][1] >= 0.5:
        return "refuted", "the defense carries over in part"
    return "refuted", "the defense is specific to the attack it was trained on"


def build(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    rs = rows(data)
    sc = {(r["sha"], r["detector"]): r["score"] for r in _defender._read(data / DIR / "scores.jsonl")}
    res: dict = {"check_max_difference": check(rs, sc, _defender.scores(data)), "arms": {}}
    for exp in LOOPS:
        for kind in ("attacked", "control"):
            sel = [r for r in rs if r["kind"] == "human" or (r["arm"] == exp and r["kind"] == kind)]
            df = pd.DataFrame([{"doc": r["doc"], "label": int(r["kind"] != "human"),
                                **{d: sc[(r["sha"], d)] for d in _defender.DETECTORS}} for r in sel])
            if not df.label.any():
                continue
            res["arms"].setdefault(exp, {"model": _report_evade.EXPERIMENTS[exp][1]})[kind] = _evade.analyse(
                df, _defender.DETECTORS, n_boot)
    res["G1"], res["reading"] = verdict(res["arms"][JUDGED]["attacked"][_defender.DEFENDED])
    out.mkdir(parents=True, exist_ok=True)
    (out / "defense-transfer.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "defense-transfer.md").write_text(markdown(res))
    return res


def _exceptions(res: dict) -> list[str]:
    """The other loops, when they contradict the reading of a refuted G1."""
    held = [f"{v['model']} ({100 * v['attacked'][_defender.DEFENDED]['tpr']:.1f}%)" for exp, v in res["arms"].items()
            if exp != JUDGED and v["attacked"][_defender.DEFENDED]["tpr"] >= 0.9]
    if res["G1"] == "supported" or not held:
        return []
    return [(f"- The other loops do not fit that reading: the fine-tuned desklib catches the loop texts of "
             f"{' and '.join(held)}. The miss is specific to the attacker model, not to feedback loops.")]


def markdown(res: dict) -> str:
    def cell(x: dict) -> str:
        return (f"{x['auroc']:.3f} / {100 * x['tpr']:.1f} [{100 * x['tpr_ci'][0]:.1f}, {100 * x['tpr_ci'][1]:.1f}]")

    n_h = res["arms"][JUDGED]["attacked"][_defender.DEFENDED]["n_human"]
    L = ["# Does the fine-tuned desklib catch the feedback loops' texts? (prereg/2026-12-30-defense-transfer.md)", "",
         (f"desklib fine-tuned on best-of-N texts ([defender](defender.md)), on texts of an attack it was not trained on. "
          f"Eval-half documents, {n_h} human texts. A cell is AUROC / TPR at 1% FPR [95% CI]. The loops attacked the "
          "released desklib and never saw the fine-tuned one. Not attacked: the same model's ordinary benchmark "
          "texts."), "",
         (f"- **G1 (the fine-tuned desklib catches at least 90% of sonnet's attacked texts): {res['G1']}**; "
          f"pre-registered reading: {res['reading']}"),
         *_exceptions(res),
         f"- Instrument check: human scores equal the stored ones within {res['check_max_difference']:.1e}", "",
         "| model | texts | n | released desklib | fine-tuned desklib |", "|---|---|---|---|---|"]
    for v in res["arms"].values():
        for kind, name in (("attacked", "feedback loop"), ("control", "not attacked")):
            x = v[kind]
            L.append(f"| {v['model']} | {name} | {x[_defender.DEFENDED]['n_ai']} | {cell(x[_defender.RELEASED])} | "
                     f"{cell(x[_defender.DEFENDED])} |")
    return "\n".join(L) + "\n"
