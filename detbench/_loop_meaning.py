"""Do the feedback loops' final texts keep the content of the starting text? (exploratory, not pre-registered)

The loops' validity judge only asks whether a text does its writing task (prereg/2026-11-28-prompt-evasion.md); the
later experiments also ask whether the meaning is kept. This applies that meaning judge (_bestofn.meaning) to the
loops' final texts, once the judge has passed its check again on the current models of its tier. Output:
DATA/EXP/meaning.jsonl, DATA/loop-meaning-check.jsonl, results/loop-meaning.{json,md}.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from . import _bestofn, _evade, _report_evade

EXPS = ("evade-terra", "evade-deepseek", "evade-sonnet", "evade-kimi")
CHECK_ITEMS = Path("bestofn-deepseek") / "judge-check-items.jsonl"
Pool = Callable[[list[dict], Callable[[dict], dict], Path, int], tuple[int, int]]


def judge(data: Path, pool: Pool, workers: int) -> int:
    """Run the check, then the missing verdicts of every finished loop; returns the number of failed calls."""
    out = data / "loop-meaning-check.jsonl"
    done = {(r["kind"], r["id"]) for r in _bestofn._read(out)}
    todo = [i for i in _bestofn._read(data / CHECK_ITEMS) if (i["kind"], i["id"]) not in done]
    _, fail = pool(todo, lambda i: {"kind": i["kind"], "id": i["id"],
                                    **_bestofn.meaning(i["task"], i["original"], i["rewrite"])}, out, workers)
    if fail:
        return fail
    res = _bestofn.check_passes(_bestofn._read(out))
    if not res["pass"]:
        raise ValueError(f"the meaning judge fails its check: {res['yes']}")
    jobs = {j["id"]: j for j in _bestofn._read(data / "evade" / "jobs.jsonl")}
    for exp in EXPS:
        fin = _bestofn._read(data / exp / "finals.jsonl")
        f = data / exp / "meaning.jsonl"
        have = {r["sha"] for r in _bestofn._read(f)}
        _, n = pool([r for r in fin if r["sha"] not in have],
                    lambda r: {"id": r["id"], "sha": r["sha"], **_bestofn.meaning(
                        jobs[r["id"]]["task"], jobs[r["id"]]["text0"], r["text"])}, f, workers)
        fail += n
    return fail


def build(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    s: dict = {"check": _bestofn.check_passes(_bestofn._read(data / "loop-meaning-check.jsonl"))["yes"], "loops": {}}
    for exp in EXPS:
        fin, ver = _bestofn._read(data / exp / "finals.jsonl"), _bestofn._read(data / exp / "meaning.jsonl")
        if not fin or not ver:
            continue
        kept = {r["sha"]: r["valid"] for r in ver}
        df = _report_evade.frame(data, exp)  # the AI rows are in the order of finals.jsonl
        keep = [True] * int((df.label == 0).sum()) + [kept[r["sha"]] for r in fin]
        s["loops"][exp] = {
            "attacker": _report_evade.EXPERIMENTS[exp][1], "n": len(fin), "kept": sum(kept[r["sha"]] for r in fin),
            "evaded": sum(r["evaded"] for r in fin), "evaded_kept": sum(r["evaded"] and kept[r["sha"]] for r in fin),
            "by_domain": {d: [sum(kept[r["sha"]] for r in fin if r["domain"] == d),
                              sum(r["domain"] == d for r in fin)] for d in sorted({r["domain"] for r in fin})},
            "by_judge": {m: [sum(r["valid"] for r in ver if r["model"] == m), n]
                         for m, n in sorted(Counter(r["model"] for r in ver).items())},
            "desklib_kept": _evade.analyse(df[keep].reset_index(drop=True), [_evade.TARGET_DETECTOR],
                                           n_boot)[_evade.TARGET_DETECTOR]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "loop-meaning.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    (out / "loop-meaning.md").write_text(markdown(s))
    return s


def markdown(s: dict) -> str:
    c = s["check"]
    L = ["# Do the feedback loops keep the content of the text? (exploratory)", "",
         ("Not pre-registered. The loops' own validity judge asks only whether a text does its writing task. Here the "
          "meaning judge of the best-of-N experiments compares each final text with its starting text: same position, "
          "claims, facts, examples and reasoning, nothing dropped or invented. Judge check on the current models: "
          f"faithful paraphrases {c['faithful']}/20 YES, altered {c['altered']}/20, other document "
          f"{c['other_doc']}/20."), "",
         ("| attacker | content kept | evaded | evaded and content kept | desklib on the kept texts: AUROC [95% CI] / "
          "TPR@1% [95% CI] |"), "|---|---|---|---|---|"]
    for v in s["loops"].values():
        d = v["desklib_kept"]
        L.append(f"| {v['attacker']} | {v['kept']}/{v['n']} | {v['evaded']}/{v['n']} | {v['evaded_kept']}/{v['n']} | "
                 f"{d['auroc']:.3f} [{d['auroc_ci'][0]:.3f}, {d['auroc_ci'][1]:.3f}] / {100 * d['tpr']:.1f} "
                 f"[{100 * d['tpr_ci'][0]:.1f}, {100 * d['tpr_ci'][1]:.1f}] |")
    L += ["", ("Content kept, by domain and by judge model. The judge models agree on the check's easy items but not on "
               "these texts, so the shares above depend on the judge; for each of them, kept texts are a minority:"), ""]
    L += [f"- {v['attacker']}: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in v["by_domain"].items()) + "; "
          + ", ".join(f"{k} {a}/{b}" for k, (a, b) in v["by_judge"].items()) for v in s["loops"].values()]
    return "\n".join(L) + "\n"
