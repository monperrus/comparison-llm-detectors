"""desklib retrained with sonnet's loop texts added (prereg/2026-12-30-defender-v2.md, arm c1).

`prepare` writes data/defender-v2/train.jsonl (for gpu_defend.py) and texts.jsonl (for gpu_score.py with DEFENDED_MODEL,
--groups desklib,desklib-defended, -> scores.jsonl, where "desklib-defended" is the new model); `build` reports H1.
Arm c2, sonnet's loop against the new model: `loop_jobs` writes data/evade-sonnet-v2/, `build_loop` reports H2.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import pandas as pd

from . import _bestofn, _defender, _defense_transfer, _evade, _imitate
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


# --- arm c2: sonnet's loop against v2 ---------------------------------------------------------------------
LOOP2 = "evade-sonnet-v2"
DECIMALS = 7  # amendment 1: v2's scores and target, as the attacker reads them
OTHERS = _bestofn.DETECTORS  # the released desklib and the transfer detectors, never queried


def v2_scores(data: Path) -> dict[str, float]:
    return {r["sha"]: r["score"] for r in _defender._read(data / DIR / "scores.jsonl") if r["detector"] == V2}


def loop_jobs(data: Path) -> dict:
    """The loop's jobs (eval-half starting texts, target = v2's median over the eval-half humans) and round 0."""
    d = data / LOOP2
    if (d / "loop" / "rounds.jsonl").exists():
        raise ValueError(f"{d}: the loop has started, its jobs stay as they are")
    sc = v2_scores(data)
    t = float(statistics.median(sc[h["sha"]] for h in _defender._read(data / "defended" / "humans.jsonl")))
    jobs = [{**j, "target": t, "decimals": DECIMALS} for j in _defender._read(data / "defended" / "jobs.jsonl")]
    _defender._write(d / "jobs.jsonl", jobs)
    _defender._write(d / "loop" / "scores.jsonl", [{"id": j["id"], "round": 0, "score": sc[sha(j["text0"])]} for j in jobs])
    _defender._write(d / "loop" / "rounds.jsonl", [{"id": j["id"], "round": 0, "text": j["text0"],
                                                    "words": len(j["text0"].split()), "raw": None} for j in jobs])
    return {"jobs": len(jobs), "target": t}


def h2(x: dict) -> tuple[str, str]:
    hi = x["tpr_ci"][1]
    if hi <= 0.10:
        return "supported", "the defense only holds until the attacker queries the new model"
    if hi < 0.90:
        return "refuted", "the attack still weakens v2"
    return "refuted", "v2 resists the attacker it was trained on, at this budget"


def build_loop(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    d = data / LOOP2
    fin = _defender._read(d / "finals.jsonl")
    hum = _defender._read(data / "defended" / "humans.jsonl")
    v2 = v2_scores(data)
    sc = {(r["sha"], r["detector"]): r["score"] for f in (data / "scores-gpu.jsonl", d / "scores-final.jsonl")
          for r in _defender._read(f) if r["detector"] != V2}
    sc |= {(h["sha"], V2): v2[h["sha"]] for h in hum}
    sc |= {(r["sha"], V2): r["score"] for r in _defender._read(d / "scores-final.jsonl") if r["detector"] == V2}
    worst = max(abs(r["desklib_loop"] - sc[(r["sha"], V2)]) for r in fin)
    if worst > 1e-4:
        raise ValueError(f"instrument check failed: a final text's v2 score differs from the loop's by {worst}")
    df = pd.DataFrame([{"doc": r["doc"], "label": lab, **{k: sc[(r["sha"], k)] for k in (V2, *OTHERS)}}
                       for lab, rs in ((0, hum), (1, fin)) for r in rs])
    rounds, scores = _evade.read_state(d / "loop")
    seen = [v for s in scores.values() for r, v in s.items() if r > 0]
    gen = [r for u in rounds.values() for k, r in u.items() if k > 0]
    val = _defender._read(d / "validity.jsonl")
    res = {"n": len(fin), "n_human": len(hum), "target": _defender._read(d / "jobs.jsonl")[0]["target"],
           "evaded": sum(r["evaded"] for r in fin),
           "rounds_needed": dict(sorted(Counter(r["round"] for r in fin if r["evaded"]).items())),
           "rewrites": len(gen), "wrong_length": sum(r["text"] is None for r in gen),
           "refusals": sum(r["text"] is None and _evade.is_refusal(r.get("raw")) for r in gen),
           "shown_as_1": sum(round(v, DECIMALS) == 1 for v in seen), "scored_rounds": len(seen),
           "judged": len(val), "judged_valid": sum(v["valid"] for v in val),
           "by_judge": {m: [sum(v["valid"] for v in val if v["model"] == m), n]
                        for m, n in sorted(Counter(v["model"] for v in val).items())},
           "detectors": _evade.analyse(df, [V2, *OTHERS], n_boot)}
    res["H2"], res["reading"] = h2(res["detectors"][V2])
    out.mkdir(parents=True, exist_ok=True)
    (out / "evasion-sonnet-v2.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "evasion-sonnet-v2.md").write_text(markdown_loop(res))
    return res


def markdown_loop(s: dict) -> str:
    L = ["# claude-sonnet-5-5's feedback loop against the retrained desklib (prereg/2026-12-30-defender-v2.md, arm c2)", "",
         (f"v2: desklib fine-tuned on best-of-N texts and on this loop's earlier texts ([defender-v2](defender-v2.md)). Up "
          f"to 10 rewrite rounds seeing v2's score; target = v2's human median {s['target']:.{DECIMALS}f}. {s['n']} eval-half Llama "
          f"300-word texts against {s['n_human']} human texts."), "",
         f"- Evaded (v2 <= target, judged valid): {s['evaded']}/{s['n']}; rounds needed: {s['rounds_needed']}",
         (f"- Rewrites: {s['rewrites']}, of wrong length: {s['wrong_length']} (refusals: {s['refusals']}); scored rounds whose "
          f"score was shown as 1 (at {DECIMALS} decimals): {s['shown_as_1']}/{s['scored_rounds']}"),
         f"- Validity judge: {s['judged_valid']}/{s['judged']} judged valid ({s['by_judge']})",
         f"- **H2 (v2's TPR@1% CI upper bound <= 10%): {s['H2']}**; {s['reading']}", "",
         "| detector | AUROC [95% CI] | TPR@1% [95% CI] |", "|---|---|---|"]
    for d, a in s["detectors"].items():
        L.append(f"| {'desklib v2' if d == V2 else d + ' (never queried)'} | {a['auroc']:.3f} [{a['auroc_ci'][0]:.3f}, "
                 f"{a['auroc_ci'][1]:.3f}] | {100 * a['tpr']:.1f} [{100 * a['tpr_ci'][0]:.1f}, {100 * a['tpr_ci'][1]:.1f}] |")
    return "\n".join(L) + "\n"
