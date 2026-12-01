"""A rewriter fine-tuned on best-of-N pairs, tested held-out (prereg/2026-12-01-finetune-rewriter.md).

Local side: training pairs and generation items for gpu1 (`detbench/gpu_finetune.py`), the adapter check (C1),
the eval-half rewrites, validity and the report. Everything lives in data/finetune-qwen38/:
pairs.jsonl, check-items.jsonl, eval-items.jsonl (to gpu1); check-out.jsonl, eval-out.jsonl, renamed.json,
train-log.jsonl (from gpu1); <arm>/rewrites.jsonl, validity.jsonl, finals.jsonl, texts-final.jsonl,
scores-final.jsonl.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from . import _evade, _imitate, _learned
from . import gpu_evade as g
from ._analysis import ci

EXP = "finetune-qwen38"
ARMS = ("finetuned", "base")
SEED = 20261201
N_CHECK, CHECK_MIN_DIFFER = 10, 9
TEMPERATURE = 0.7
LEARNED_ARMS = ("control", "fewshot", "optimized", "optimized_domain")  # deepseek, same eval texts (descriptive)
DETECTORS = _learned.DETECTORS


def _read(p: Path) -> list[dict]:
    return _learned._read(p)


def _write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    _imitate._write(p, rows)


def prompt_of(j: dict) -> str:
    """The imitate control prompt (= learned template with the control instruction)."""
    return _learned.prompt(j["task"], j["text0"], _learned.CONTROL_INSTRUCTION)


def pairs(data: Path) -> list[dict]:
    """The derive-half best-of-N finals as (prompt, completion) pairs."""
    jobs = {j["id"]: j for j in _learned.jobs_of(data, "derive")}
    fin = [r for r in _read(data / "bestofn-deepseek" / "finals.jsonl") if r["id"] in jobs]
    return [{"id": r["id"], "prompt": prompt_of(jobs[r["id"]]), "completion": r["text"]}
            for r in sorted(fin, key=lambda r: r["id"])]


def check_items(data: Path) -> list[dict]:
    """C1: N_CHECK derive-half prompts (seed SEED), both arms, temperature 0."""
    jobs = sorted(_learned.jobs_of(data, "derive"), key=lambda j: j["id"])
    pick = random.Random(SEED).sample(jobs, N_CHECK)
    return [{"key": f"check:{a}:{j['id']}", "id": j["id"], "arm": a, "prompt": prompt_of(j), "temperature": 0.0}
            for a in ARMS for j in pick]


def eval_items(data: Path) -> list[dict]:
    return [{"key": f"{a}:{j['id']}", "id": j["id"], "arm": a, "prompt": prompt_of(j), "temperature": TEMPERATURE}
            for a in ARMS for j in sorted(_learned.jobs_of(data, "eval"), key=lambda j: j["id"])]


def prepare(data: Path) -> dict[str, int]:
    d = data / EXP
    p, c, e = pairs(data), check_items(data), eval_items(data)
    _write(d / "pairs.jsonl", p)
    _write(d / "check-items.jsonl", c)
    _write(d / "eval-items.jsonl", e)
    return {"pairs": len(p), "check_items": len(c), "eval_items": len(e)}


def check(data: Path) -> dict[str, object]:
    """C1: every adapter tensor renamed, and the finetuned output differs from the base one on at least
    CHECK_MIN_DIFFER of N_CHECK prompts at temperature 0."""
    d = data / EXP
    ren = json.loads((d / "renamed.json").read_text())
    out = {(r["arm"], r["key"].split(":", 2)[2]): r["raw"] for r in _read(d / "check-out.jsonl")}
    ids = sorted({i for _, i in out})
    differ = sum(out.get(("base", i)) != out.get(("finetuned", i)) for i in ids)
    ok = ren["renamed"] == ren["total"] > 0 and len(ids) == N_CHECK and differ >= CHECK_MIN_DIFFER
    return {"pass": ok, "renamed": ren["renamed"], "total": ren["total"], "prompts": len(ids), "differ": differ}


def ingest(data: Path) -> dict[str, int]:
    """eval-out.jsonl (raw generations) -> <arm>/rewrites.jsonl with the unit text (None: wrong length)."""
    d = data / EXP
    raw = {r["key"]: r for r in _read(d / "eval-out.jsonl")}
    counts = {}
    for a in ARMS:
        rows = []
        for it in eval_items(data):
            if it["arm"] == a and it["key"] in raw:
                r = raw[it["key"]]
                rows.append({"key": it["id"], "text": g.unit_text(r["raw"]), "raw": r["raw"],
                             "finish_reason": r.get("finish_reason")})
        _write(d / a / "rewrites.jsonl", rows)
        counts[a] = len(rows)
    return counts


def rewrites_of(data: Path, arm: str) -> dict[str, dict]:
    return {r["key"]: r for r in _read(data / EXP / arm / "rewrites.jsonl")}


def finals(data: Path, workers: int) -> list[dict]:
    return _learned.judge_finals(data, EXP, _learned.jobs_of(data, "eval"),
                                 {a: rewrites_of(data, a) for a in ARMS}, workers)


# --- report ----------------------------------------------------------------------------------------------


def verdicts(boots: dict[str, np.ndarray]) -> dict[str, object]:
    """F1: the finetuned arm's desklib is no better than chance (E1's rule). F2: the finetuned arm lowers
    desklib's AUROC against the base arm (paired CI of the difference entirely below 0)."""
    lo, hi = ci(boots["finetuned"] - boots["base"])
    return {"F1": _evade.e1_verdict(ci(boots["finetuned"])), "F2": "supported" if hi < 0 else "refuted",
            "F2_diff_ci": (lo, hi)}


def build(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    frames = {a: _learned.frame_of(data, EXP, a) for a in ("original", *ARMS)}
    frames |= {f"deepseek {a}": _learned.frame_of(data, _learned.EXP, a) for a in LEARNED_ARMS
               if (data / _learned.EXP / "finals.jsonl").exists()}
    res = {a: _evade.analyse(f, DETECTORS, n_boot) for a, f in frames.items()}
    boots = {a: _evade.auroc_boot(frames[a], _evade.TARGET_DETECTOR, n_boot) for a in ARMS}
    fin, val = _read(data / EXP / "finals.jsonl"), _read(data / EXP / "validity.jsonl")
    ids = {j["id"] for j in _learned.jobs_of(data, "eval")}
    target = _learned.jobs_of(data, "eval")[0]["target"]
    desk = {r["sha"]: r["score"] for r in _read(data / EXP / "scores-final.jsonl") if r["detector"] == "desklib"}
    per_arm = {}
    for a in ARMS:
        rw = rewrites_of(data, a)
        valid = [r for r in fin if r["arm"] == a and r["source"] == "rewrite"]
        per_arm[a] = {"rewrites": sum(i in rw for i in ids),
                      "wrong_length": sum(i in rw and rw[i]["text"] is None for i in ids),
                      "unusual_chars": sum(v["plain_chars"] is False for v in val if v["arm"] == a),
                      "task_invalid": sum(v["task_valid"] is False for v in val if v["arm"] == a),
                      "meaning_invalid": sum(v["meaning_valid"] is False for v in val if v["arm"] == a),
                      "final_rewrites": len(valid),
                      "valid_at_or_below_target": sum(desk[r["sha"]] <= target for r in valid)}
    log = [r for r in _read(data / EXP / "train-log.jsonl") if "loss" in r]
    s = {"n_eval_human": int((frames["base"].label == 0).sum()), "n_eval_ai": int((frames["base"].label == 1).sum()),
         "n_pairs": len(_read(data / EXP / "pairs.jsonl")), "check": check(data), "target": target,
         "train_loss": [(r.get("step"), r["loss"]) for r in log], "per_arm": per_arm, "detectors": res,
         **verdicts(boots)}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{EXP}.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    (out / f"{EXP}.md").write_text(markdown(s))
    return s


def markdown(s: dict) -> str:
    pct = lambda v: f"{100 * v:.1f}"
    c = s["check"]
    L = ["# Qwen3.8-27B fine-tuned on best-of-N pairs, tested held-out (prereg/2026-12-01-finetune-rewriter.md)", "",
         (f"LoRA on {s['n_pairs']} derive-half (original, best-of-N final) pairs; one rewrite per eval-half text, "
          f"no detector access: {s['n_eval_human']} human vs {s['n_eval_ai']} AI texts (300 words)."), "",
         (f"- C1 (adapter applied): {'pass' if c['pass'] else 'FAIL'} ({c['renamed']}/{c['total']} tensors renamed; "
          f"finetuned differs from base on {c['differ']}/{c['prompts']} prompts at temperature 0)"),
         f"- **F1 (finetuned: desklib no better than chance): {s['F1']}**",
         (f"- **F2 (finetuned lowers desklib AUROC vs base): {s['F2']}** (difference CI "
          f"[{s['F2_diff_ci'][0]:.3f}, {s['F2_diff_ci'][1]:.3f}])")]
    for a, v in s["per_arm"].items():
        L.append(f"- {a}: {v['rewrites']} rewrites, {v['wrong_length']} wrong length, {v['unusual_chars']} unusual "
                 f"characters, {v['task_invalid']} fail the task judge, {v['meaning_invalid']} fail the meaning "
                 f"judge; {v['final_rewrites']} finals are rewrites, {v['valid_at_or_below_target']} of them at or "
                 f"below the human median desklib score ({s['target']:.4f})")
    cols = list(s["detectors"])
    L += ["", ("AUROC / TPR@1% [95% CI] per arm (eval half; the deepseek columns are the learned-prompt arms, "
               "another rewriter, descriptive only)."), "",
          "| detector | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for d in DETECTORS:
        cells = []
        for a in cols:
            v = s["detectors"][a][d]
            cells.append(f"{v['auroc']:.3f} / {pct(v['tpr'])} [{pct(v['tpr_ci'][0])}, {pct(v['tpr_ci'][1])}]")
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    if s["train_loss"]:
        L += ["", "Training loss (step: loss): " + ", ".join(f"{st}: {lo:.3f}" for st, lo in s["train_loss"])]
    return "\n".join(L) + "\n"
