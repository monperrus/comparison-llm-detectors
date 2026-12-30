"""Report of an evasion run: results/<stem>.md and results/<stem>.json (EXPERIMENTS names the stems).

Inputs in DATA: units.jsonl + scores-gpu.jsonl (human units, benchmark scores), evade/jobs.jsonl, and in
DATA/EXP: finals.jsonl, scores-final.jsonl (gpu_score.py on texts-final.jsonl), loop/ (rounds and
scores), validity.jsonl.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from . import _evade
from ._text import sha

DETECTORS = [_evade.TARGET_DETECTOR, *_evade.TRANSFER]
# exp dir -> (report stem, attacker shown in the report, prediction of the prereg)
EXPERIMENTS = {"evade": ("evasion", "Llama-3.3-70B", "E1"),
               "evade-terra": ("evasion-terra", "gpt-5.6-terra", "E2"),
               "evade-deepseek": ("evasion-deepseek", "deepseek-v4-flash", "E3"),
               "evade-sonnet": ("evasion-sonnet", "claude-sonnet-5-5", "E4"),
               "evade-kimi": ("evasion-kimi", "kimi-k3", "E5")}


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def frame(data: Path, exp: str = "evade", which: str = "final") -> pd.DataFrame:
    """Human primary 300-word units + one AI row per attacked unit: its final text, or its round-0 text."""
    sc = {(r["sha"], r["detector"]): r["score"] for f in ("scores-gpu.jsonl", f"{exp}/scores-final.jsonl")
          for r in _read(data / f)}
    units = _read(data / "units.jsonl")
    rows = [{"doc": u["doc"], "label": 0, **{d: sc[(u["sha"], d)] for d in DETECTORS}}
            for u in _evade.primary_units(units, "human")]
    if which == "final":
        ai = [(r["doc"], r["sha"]) for r in _read(data / exp / "finals.jsonl")]
    else:
        ai = [(u["doc"], u["sha"]) for u in _evade.primary_units(units, _evade.ATTACKER)]
    rows += [{"doc": doc, "label": 1, **{d: sc[(s, d)] for d in DETECTORS}} for doc, s in ai]
    return pd.DataFrame(rows)


def round1_frames(data: Path, exp: str) -> dict[str, pd.DataFrame] | None:
    """Exploratory: the units whose round-1 rewrite has the right length, at round 0, round 1 and final.

    Round 1 is one rewrite; its prompt shows only the round-0 score, so it isolates rewriting from the loop.
    Needs DATA/EXP/scores-round1.jsonl (gpu_score.py on texts-round1.jsonl); None without it.
    """
    p1 = data / exp / "scores-round1.jsonl"
    if not p1.exists():
        return None
    sc = {(r["sha"], r["detector"]): r["score"]
          for f in ("scores-gpu.jsonl", f"{exp}/scores-final.jsonl", f"{exp}/scores-round1.jsonl")
          for r in _read(data / f)}
    rounds, _ = _evade.read_state(data / exp / "loop")
    finals = {r["id"]: r for r in _read(data / exp / "finals.jsonl")}
    ids = sorted(u for u, rs in rounds.items() if rs.get(1, {}).get("text") and u in finals)
    humans = [{"doc": u["doc"], "label": 0, **{d: sc[(u["sha"], d)] for d in DETECTORS}}
              for u in _evade.primary_units(_read(data / "units.jsonl"), "human")]
    out = {}
    for which in ("round0", "round1", "final"):
        shas = [finals[u]["sha"] if which == "final" else sha(rounds[u][int(which[-1])]["text"]) for u in ids]
        ai = [{"doc": finals[u]["doc"], "label": 1, **{d: sc[(s, d)] for d in DETECTORS}} for u, s in zip(ids, shas)]
        out[which] = pd.DataFrame(humans + ai)
    return out


def build(data: Path, out: Path, exp: str = "evade", n_boot: int = 10_000) -> dict:
    stem, attacker, hyp = EXPERIMENTS[exp]
    finals = _read(data / exp / "finals.jsonl")
    rounds, _ = _evade.read_state(data / exp / "loop")
    validity = _read(data / exp / "validity.jsonl")
    after = _evade.analyse(frame(data, exp), DETECTORS, n_boot)
    before = _evade.analyse(frame(data, which="round0"), DETECTORS, n_boot)
    evaded = [r for r in finals if r["evaded"]]
    n_rounds = Counter(r["round"] for r in evaded)
    gen = [row for u in rounds.values() for r, row in u.items() if r > 0]
    summary = {
        "attacker": attacker, "hypothesis": hyp,
        "n_units": len(finals), "n_human": int((frame(data, exp).label == 0).sum()),
        "target": _read(data / "evade" / "jobs.jsonl")[0]["target"],
        "evaded": len(evaded), "evasion_rate": len(evaded) / len(finals),
        "rounds_needed": {str(k): v for k, v in sorted(n_rounds.items())},
        "generated_rounds": len(gen), "failed_rounds": sum(r["text"] is None for r in gen),
        "refused_rounds": sum(r["text"] is None and _evade.is_refusal(r.get("raw")) for r in gen),
        "judged": len(validity), "judged_valid": sum(v["valid"] for v in validity),
        "judge_models": dict(Counter(v["model"] for v in validity)),
        "valid_by_judge_model": {m: sum(v["valid"] for v in validity if v["model"] == m)
                                 for m in sorted({v["model"] for v in validity})},
        "detectors": after, "before": before,
        "verdict": _evade.e1_verdict(after[_evade.TARGET_DETECTOR]["auroc_ci"]),
    }
    r1 = round1_frames(data, exp)
    if r1 is not None:
        summary["round1"] = {"n_units": int((r1["round1"].label == 1).sum()),
                             **{w: _evade.analyse(df, DETECTORS, n_boot) for w, df in r1.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / f"{stem}.md").write_text(markdown(summary))
    return summary


def _pct(v: float) -> str:
    return f"{100 * v:.1f}"


def markdown(s: dict) -> str:
    L = ["# Black-box prompting against desklib (prereg/2026-11-28-prompt-evasion.md)", "",
         (f"Attacker: {s['attacker']}, up to 10 rewrite rounds seeing only desklib's score; target = human median "
         f"desklib score {s['target']:.4f}. {s['n_units']} Llama 300-word texts (iclr, essays, wikipedia) "
         f"against {s['n_human']} human texts."), "",
         (f"- Evaded (desklib <= target, judged valid): {s['evaded']}/{s['n_units']} "
         f"({_pct(s['evasion_rate'])}%); rounds needed: {s['rounds_needed']}"),
         (f"- Rewrites generated: {s['generated_rounds']}, of wrong length: {s['failed_rounds']} (refusals: {s['refused_rounds']}); validity judge: "
         f"{s['judged_valid']}/{s['judged']} judged valid ({s['judge_models']})"),
         f"- **{s['hypothesis']} (desklib no better than chance): {s['verdict']}**", "",
         "| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |",
         "|---|---|---|---|---|"]
    for d, a in s["detectors"].items():
        b = s["before"][d]
        lo, hi = a["auroc_ci"]
        tlo, thi = a["tpr_ci"]
        seen = "" if d == _evade.TARGET_DETECTOR else " (never queried)"
        L.append(f"| {d}{seen} | {b['auroc']:.3f} | {a['auroc']:.3f} [{lo:.3f}, {hi:.3f}] | {_pct(b['tpr'])} | "
                 f"{_pct(a['tpr'])} [{_pct(tlo)}, {_pct(thi)}] |")
    if "round1" in s:
        r = s["round1"]
        L += ["", "## Rewriting alone vs the feedback loop (exploratory, not pre-registered)", "",
              (f"The {r['n_units']} units whose round-1 rewrite has the right length. Round 1 is a single rewrite "
               "whose prompt shows only the round-0 score; final is the loop's chosen text."), "",
              "| detector | AUROC round 0 / round 1 / final | TPR@1% round 0 / round 1 [95% CI] / final |",
              "|---|---|---|"]
        for d in r["round0"]:
            a0, a1, af = r["round0"][d], r["round1"][d], r["final"][d]
            tlo, thi = a1["tpr_ci"]
            L.append(f"| {d} | {a0['auroc']:.3f} / {a1['auroc']:.3f} / {af['auroc']:.3f} | {_pct(a0['tpr'])} / "
                     f"{_pct(a1['tpr'])} [{_pct(tlo)}, {_pct(thi)}] / {_pct(af['tpr'])} |")
    return "\n".join(L) + "\n"

