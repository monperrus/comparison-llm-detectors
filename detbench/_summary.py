"""One table of every evasion attempt so far, from results/*.json (descriptive, not pre-registered).

Each row is one arm of one experiment: what rewrote the starting Llama-3.3-70B texts, what access to a detector
it had, how many texts ended as a (valid) rewrite, and each detector's AUROC and TPR at 1% FPR on the final
texts. Arms keep the population of their own report: the loops and the best-of-N searches use all 479 starting
texts against the 478 primary human texts (the RAID search: 480 RAID documents); the imitate, learned-prompt, fine-tune and defended arms use the eval half
(245 against 245). Missing result files are skipped, so the table grows as experiments finish.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

DETECTORS = ("desklib", "fastdetectgpt", "binoculars", "superannotate")
# a fine-tuned desklib's own result, reported below the table: only its own searches faced it
DEFENDED = {"desklib-defended": "probability", "desklib-defended-logit": "logit"}  # detector -> what the search saw

# attacked model: the detector whose score drives the attack
ORIGINAL = "desklib original"
FT_V1 = "desklib fine-tune v1"
FT_V2 = "desklib fine-tune v2"
FDG = "Fast-DetectGPT original"
SA = "SuperAnnotate original"
NO_MODEL = "none"

# detector access, from most to least
PER_TEXT = "desklib's score on each evaluated text"
PER_TEXT_OTHER = "another detector's score on each evaluated text; desklib never queried"
PER_TEXT_DEFENDED = "desklib fine-tune v1's score on each evaluated text; desklib original never queried"
PER_TEXT_DEFENDED_LOGIT = "desklib fine-tune v1's logit on each evaluated text; desklib original never queried"
PER_TEXT_V2 = "desklib fine-tune v2's score on each evaluated text; desklib original never queried"
TRAINING = "desklib's scores on training texts only"
NONE = "none"


@dataclass(frozen=True)
class Arm:
    file: str  # results/<file>.json
    arm: str | None  # key under "detectors" (None: the file's "detectors" is the arm itself)
    label: str
    rewriter: str
    attacked: str
    access: str
    rewritten: Callable[[dict, Path], int]  # final texts that are a (valid) rewrite, from (json, data dir)
    n_ai: Callable[[dict], int]


def _per_arm(arm: str) -> Callable[[dict, Path], int]:
    return lambda s, data: s["per_arm"][arm]["final_rewrites"]


def _imitate_eval(arm: str) -> Callable[[dict, Path], int]:
    """imitate's per_arm counts all 479 texts; its detector numbers are on the eval half."""
    def n(s: dict, data: Path) -> int:
        from . import _imitate

        f = data / "imitate-deepseek" / "finals.jsonl"
        if not f.exists():
            raise FileNotFoundError(f"{f}: needed to count imitate's eval-half rewrites (set DETBENCH_DATA)")
        return sum(r["arm"] == arm and r["source"] == "rewrite" and _imitate.half(r["doc"]) == "eval"
                   for r in _imitate._read(f))
    return n


def _valid(s: dict, data: Path) -> int:
    return s["judged_valid"]


def _changed(s: dict, data: Path) -> int:
    return s["n_units"] - s["final_is_original"]


def _eval(s: dict) -> int:
    return s["n_eval_ai"]


def _all(s: dict) -> int:
    return s["n_units"]


def _n(s: dict) -> int:
    return s["n"]


ARMS = [
    Arm("evasion", None, "feedback loop, 10 rounds", "Llama-3.3-70B", ORIGINAL, PER_TEXT, _valid, _all),
    Arm("evasion-terra", None, "feedback loop, 10 rounds", "gpt-5.6-terra", ORIGINAL, PER_TEXT, _valid,
        _all),
    Arm("evasion-deepseek", None, "feedback loop, 10 rounds", "deepseek-v4-flash", ORIGINAL, PER_TEXT,
        _valid, _all),
    Arm("evasion-sonnet", None, "feedback loop, 10 rounds", "claude-sonnet-5-5", ORIGINAL, PER_TEXT, _valid, _all),
    Arm("evasion-kimi", None, "feedback loop, 10 rounds", "kimi-k3", ORIGINAL, PER_TEXT, _valid, _all),
    Arm("bestofn-deepseek", None, "sentence best-of-N, desklib selects", "deepseek-v4-flash", ORIGINAL, PER_TEXT,
        _changed, _all),
    Arm("bestofn-qwen38", None, "sentence best-of-N, desklib selects", "Qwen3.8-27B", ORIGINAL, PER_TEXT, _changed, _all),
    Arm("bestofn-raid-deepseek", None, "sentence best-of-N, desklib selects, RAID texts", "deepseek-v4-flash",
        ORIGINAL, PER_TEXT, _changed, _all),
    Arm("bestofn-fdg-deepseek", None, "sentence best-of-N, Fast-DetectGPT selects", "deepseek-v4-flash",
        FDG, PER_TEXT_OTHER, _changed, _all),
    Arm("bestofn-sa-deepseek", None, "sentence best-of-N, SuperAnnotate selects", "deepseek-v4-flash",
        SA, PER_TEXT_OTHER, _changed, _all),
    Arm("bestofn-defended", None, "sentence best-of-N, fine-tuned desklib selects", "deepseek-v4-flash",
        FT_V1, PER_TEXT_DEFENDED, _changed, _all),
    Arm("bestofn-defended-logit", None, "sentence best-of-N, fine-tuned desklib's logit selects", "deepseek-v4-flash",
        FT_V1, PER_TEXT_DEFENDED_LOGIT, _changed, _all),
    Arm("evasion-sonnet-v2", None, "feedback loop, 10 rounds", "claude-sonnet-5-5", FT_V2, PER_TEXT_V2, _valid, _n),
    Arm("learned-deepseek", "optimized", "learned instruction (OPRO)", "deepseek-v4-flash", ORIGINAL, TRAINING,
        _per_arm("optimized"), _eval),
    Arm("learned-deepseek", "optimized_domain", "learned instruction per domain", "deepseek-v4-flash", ORIGINAL, TRAINING,
        _per_arm("optimized_domain"), _eval),
    Arm("learned-deepseek", "fewshot", "few-shot best-of-N examples", "deepseek-v4-flash", ORIGINAL, TRAINING,
        _per_arm("fewshot"), _eval),
    Arm("finetune-qwen38", "finetuned", "LoRA on best-of-N pairs", "Qwen3.8-27B", ORIGINAL, TRAINING, _per_arm("finetuned"),
        _eval),
    Arm("imitate-deepseek", "rules", "do/don't rules from style statistics", "deepseek-v4-flash", NO_MODEL, NONE,
        _imitate_eval("rules"), _eval),
    Arm("learned-deepseek", "control", "\"reads as written by a human\"", "deepseek-v4-flash", NO_MODEL, NONE,
        _per_arm("control"), _eval),
    Arm("finetune-qwen38", "base", "\"reads as written by a human\"", "Qwen3.8-27B", NO_MODEL, NONE, _per_arm("base"), _eval),
]


def rows(results: Path, data: Path) -> list[dict]:
    out = []
    for a in ARMS:
        f = results / f"{a.file}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        det = s["detectors"] if a.arm is None else s["detectors"][a.arm]
        out.append({"file": a.file, "arm": a.arm, "label": a.label, "rewriter": a.rewriter, "attacked": a.attacked,
                    "access": a.access,
                    "rewritten": a.rewritten(s, data), "n_ai": a.n_ai(s),
                    "detectors": {d: {k: det[d][k] for k in ("auroc", "tpr", "tpr_ci")} | (
                        {"auroc_ci": det[d]["auroc_ci"]} if "auroc_ci" in det[d] else {}) for d in (*DETECTORS, *DEFENDED) if d in det}})
    return out


def markdown(rs: list[dict]) -> str:
    pct = lambda v: f"{100 * v:.1f}"
    L = ["# Every evasion attempt so far", "",
         ("Descriptive summary of the per-experiment reports (not pre-registered). Starting texts: Llama-3.3-70B "
          "300-word texts, which every detector catches (desklib AUROC 1.000, TPR@1% 100%). A cell is AUROC / "
          "TPR at 1% FPR; for desklib, with the 95% CI of the TPR. Rows are ordered by the access the attack had "
          "to a detector. \"Rewritten\" counts final texts that are a valid rewrite (an invalid one keeps the "
          "original); the loops count judged-valid finals."), "",
         ("Populations differ: the loops and best-of-N searches use all 479 texts against 478 human texts; the "
          "RAID row uses 480 Qwen3.8-27B texts written for RAID prompts against their 480 RAID human texts "
          "(before: desklib AUROC 1.000, TPR@1% 100%); the "
          "other rows, and the searches against the fine-tuned desklib, use the held-out eval half (245 against 245). Validity also differs: the loops and imitate "
          "use the task judge, the later experiments the task and meaning judges."), ""]
    L += ["| attack | rewriter | attacked model | detector access | rewritten | desklib original | Fast-DetectGPT | Binoculars | SuperAnnotate |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        d = r["detectors"]
        dk = d["desklib"]
        cells = [f"**{dk['auroc']:.3f} / {pct(dk['tpr'])}** [{pct(dk['tpr_ci'][0])}, {pct(dk['tpr_ci'][1])}]"]
        cells += [f"{d[k]['auroc']:.3f} / {pct(d[k]['tpr'])}" for k in DETECTORS[1:]]
        L.append(f"| {r['label']} ([{r['file']}]({r['file']}.md)) | {r['rewriter']} | {r['attacked']} | {r['access']} | "
                 f"{r['rewritten']}/{r['n_ai']} | " + " | ".join(cells) + " |")
    L += ["", "Attacked model: the detector whose score drives the attack, whatever the columns on the right measure.", "",
          f"- **{ORIGINAL}**: `desklib/ai-text-detector-v1.01` as published, no training by us.",
          (f"- **{FT_V1}**: {ORIGINAL} fine-tuned on the derive half: human texts, unattacked AI texts, and the final and "
           "intermediate texts of the deepseek-v4-flash best-of-N searches against it ([defender](defender.md))."),
          (f"- **{FT_V2}**: {ORIGINAL} fine-tuned with the same recipe on v1's training set plus 1,415 rewrites of "
           "claude-sonnet-5-5's feedback loop ([defender-v2](defender-v2.md)); it does not start from v1's weights."),
          f"- **{FDG}**, **{SA}**: these detectors as published.",
          f"- **{NO_MODEL}**: no detector's score is used."]
    own = [(r["file"], r["attacked"], DEFENDED[k], r["detectors"][k]) for r in rs for k in DEFENDED if k in r["detectors"]]
    if own:
        L += ["", ("The table has no column for the fine-tuned models. Each one's own AUROC / TPR at 1% FPR on the final "
                   "texts of the attacks against it:"), ""]
        L += [f"- {f}: {m}, attacked through its {seen}: {x['auroc']:.3f} / {pct(x['tpr'])} [{pct(x['tpr_ci'][0])}, "
              f"{pct(x['tpr_ci'][1])}]" for f, m, seen, x in own]
    return "\n".join(L) + "\n"


def build(results: Path, data: Path) -> list[dict]:
    rs = rows(results, data)
    (results / "attacks.md").write_text(markdown(rs))
    return rs
