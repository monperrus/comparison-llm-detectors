"""Report of the evasion experiment: results/evasion.md and results/evasion.json.

Inputs in DATA: units.jsonl + scores-gpu.jsonl (human units, benchmark scores), evade/finals.jsonl,
evade/scores-final.jsonl (gpu_score.py on evade/texts-final.jsonl), evade/loop/ (rounds and scores),
evade/validity.jsonl.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from . import _evade

DETECTORS = [_evade.TARGET_DETECTOR, *_evade.TRANSFER]


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def frame(data: Path, final_scores: str = "evade/scores-final.jsonl", which: str = "final") -> pd.DataFrame:
    """Human primary 300-word units + one AI row per attacked unit: its final text, or its round-0 text."""
    sc = {(r["sha"], r["detector"]): r["score"] for f in ("scores-gpu.jsonl", final_scores)
          for r in _read(data / f)}
    units = _read(data / "units.jsonl")
    rows = [{"doc": u["doc"], "label": 0, **{d: sc[(u["sha"], d)] for d in DETECTORS}}
            for u in _evade.primary_units(units, "human")]
    if which == "final":
        ai = [(r["doc"], r["sha"]) for r in _read(data / "evade" / "finals.jsonl")]
    else:
        ai = [(u["doc"], u["sha"]) for u in _evade.primary_units(units, _evade.ATTACKER)]
    rows += [{"doc": doc, "label": 1, **{d: sc[(s, d)] for d in DETECTORS}} for doc, s in ai]
    return pd.DataFrame(rows)


def build(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    finals = _read(data / "evade" / "finals.jsonl")
    rounds, _ = _evade.read_state(data / "evade" / "loop")
    validity = _read(data / "evade" / "validity.jsonl")
    after = _evade.analyse(frame(data), DETECTORS, n_boot)
    before = _evade.analyse(frame(data, which="round0"), DETECTORS, n_boot)
    evaded = [r for r in finals if r["evaded"]]
    n_rounds = Counter(r["round"] for r in evaded)
    gen = [row for u in rounds.values() for r, row in u.items() if r > 0]
    summary = {
        "n_units": len(finals), "n_human": int((frame(data).label == 0).sum()),
        "target": _read(data / "evade" / "jobs.jsonl")[0]["target"],
        "evaded": len(evaded), "evasion_rate": len(evaded) / len(finals),
        "rounds_needed": {str(k): v for k, v in sorted(n_rounds.items())},
        "generated_rounds": len(gen), "failed_rounds": sum(r["text"] is None for r in gen),
        "judged": len(validity), "judged_valid": sum(v["valid"] for v in validity),
        "judge_models": dict(Counter(v["model"] for v in validity)),
        "detectors": after, "before": before,
        "E1": _evade.e1_verdict(after[_evade.TARGET_DETECTOR]["auroc_ci"]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "evasion.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "evasion.md").write_text(markdown(summary))
    return summary


def _pct(v: float) -> str:
    return f"{100 * v:.1f}"


def markdown(s: dict) -> str:
    L = ["# Black-box prompting against desklib (prereg/2026-11-28-prompt-evasion.md)", "",
         (f"Attacker: Llama-3.3-70B, up to 10 rewrite rounds seeing only desklib's score; target = human median "
         f"desklib score {s['target']:.4f}. {s['n_units']} Llama 300-word texts (iclr, essays, wikipedia) "
         f"against {s['n_human']} human texts."), "",
         (f"- Evaded (desklib <= target, judged valid): {s['evaded']}/{s['n_units']} "
         f"({_pct(s['evasion_rate'])}%); rounds needed: {s['rounds_needed']}"),
         (f"- Rewrites generated: {s['generated_rounds']}, of wrong length: {s['failed_rounds']}; validity judge: "
         f"{s['judged_valid']}/{s['judged']} judged valid ({s['judge_models']})"),
         f"- **E1 (desklib no better than chance): {s['E1']}**", "",
         "| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |",
         "|---|---|---|---|---|"]
    for d, a in s["detectors"].items():
        b = s["before"][d]
        lo, hi = a["auroc_ci"]
        tlo, thi = a["tpr_ci"]
        seen = "" if d == _evade.TARGET_DETECTOR else " (never queried)"
        L.append(f"| {d}{seen} | {b['auroc']:.3f} | {a['auroc']:.3f} [{lo:.3f}, {hi:.3f}] | {_pct(b['tpr'])} | "
                 f"{_pct(a['tpr'])} [{_pct(tlo)}, {_pct(thi)}] |")
    return "\n".join(L) + "\n"

