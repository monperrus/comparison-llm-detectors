"""desklib v2 against the email model on the same texts (prereg/2026-12-30-v2-vs-email.md).

`prepare` writes data/v2-vs-email/texts.jsonl (no private mail). On the GPU host of the emails, gpu_email_score.py scores it
with each model (-> v2.jsonl, email.jsonl) and the email experiment's texts with v2 (-> v2-emails.jsonl); `build` reports.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import _defender_v2, _email_ai, _email_eval, _evade, _imitate
from ._metrics import auroc, threshold

DIR = "v2-vs-email"
MODELS = {"original": "desklib original", "v2": "desklib fine-tune v2", "email": "email model"}
DOMAINS = ("iclr", "essay_native", "essay_nonnative", "wikipedia")
EMAIL = f"email-{_email_eval.SEEDS[0]}"
CHECK_MAX = 1e-3
read = _email_eval.read
ATTACKS = ("attacked", "x2", "evade-terra", "evade-deepseek", "evade-sonnet")


def units(data: Path) -> list[dict]:
    """The eval-half 300-word units of the benchmark: humans and every generator."""
    return [u for u in read(data / "units.jsonl")
            if u["length"] == "300" and u["domain"] in DOMAINS and _imitate.half(u["doc"]) == "eval"]


def prepare(data: Path) -> int:
    train = {r["doc"] for r in read(data / _defender_v2.DIR / "train.jsonl")}
    assert not train & {u["doc"] for u in units(data)}, "a document of v2's training set is in the test"
    text = {r["sha"]: r["text"] for f in ("texts.jsonl", f"{_defender_v2.DIR}/texts.jsonl") for r in read(data / f)}
    want = sorted({r["sha"] for r in units(data) + _defender_v2.eval_rows(data)})
    (data / DIR).mkdir(exist_ok=True)
    (data / DIR / "texts.jsonl").write_text("".join(json.dumps({"sha": s, "text": text[s]}) + "\n" for s in want))
    return len(want)


def _emails(data: Path, sc: dict[str, dict[str, float]], n_boot: int) -> dict:
    idx = read(data / "emails" / "index.jsonl")
    sets = {"false alarms, human mails of 2022": lambda r: r["set"] == "human-test",
            "three generators unseen by the email model": lambda r: r["set"] == "ai-test" and r["model"] in _email_ai.TEST_ONLY,
            "the same, asked to sound human": lambda r: r["set"] == "ai-test" and r["model"] in _email_ai.TEST_ONLY and r["human"],
            "human-style drafts polished by AI": lambda r: r["set"] == "ai-polish"}
    out: dict = {}
    for m, s in sc.items():
        val, hum = (np.array([s[r["sha"]] for r in idx if r["set"] == k]) for k in ("human-val", "human-test"))
        t = threshold(val)
        for name, f in sets.items():
            rows = [r for r in idx if f(r)]
            x = np.array([s[r["sha"]] for r in rows])
            hit = (x > t).astype(float)
            out.setdefault(name, {"n": len(rows)})[m] = {"share": float(hit.mean()), "ci": _email_eval._boot(rows, hit, n_boot),
                                                        "auroc": None if rows[0]["label"] == 0 else auroc(hum, x)}
    return out


def _difference(new: dict[str, float], old: dict[str, float]) -> float:
    both = new.keys() & old.keys()
    if len(both) < 100:
        raise ValueError(f"only {len(both)} texts to check the scores on")
    return max(abs(new[k] - old[k]) for k in both)


def build(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    d = data / DIR
    new = {m: {r["sha"]: r["score"] for r in read(d / f"{m}.jsonl")} for m in ("v2", "email")}
    v2_mail = {r["sha"]: r["score"] for r in read(d / "v2-emails.jsonl")}
    mail = _email_eval.scores(data / "emails")
    by = {det: {s: v for (s, k), v in mail.items() if k == det} for det in ("desklib", EMAIL)}
    check = {"v2": _difference(new["v2"], _defender_v2.v2_scores(data)), "email": _difference(new["email"], by[EMAIL])}
    if max(check.values()) > CHECK_MAX:
        raise ValueError(f"instrument check failed: {check}")
    orig = {r["sha"]: r["score"] for f in ("scores-gpu.jsonl", f"{_defender_v2.DIR}/scores.jsonl")
            for r in read(data / f) if r["detector"] == "desklib"}
    sc = {"original": orig, **new}

    def compare(hum: list[dict], ai: list[dict]) -> dict:
        df = pd.DataFrame([{"doc": r["doc"], "label": r["label"], **{m: s[r["sha"]] for m, s in sc.items()}} for r in hum + ai])
        return {"n": len(ai), **_evade.analyse(df, list(sc), n_boot)}

    un = units(data)
    hum = [u for u in un if u["label"] == 0]
    ai = [u for u in un if u["label"] == 1]
    ev = _defender_v2.eval_rows(data)
    res = {"check": check, "emails": _emails(data, {"original": by["desklib"], "v2": v2_mail, "email": by[EMAIL]}, n_boot),
           "n_human": len(hum), "plain": {"all generators": compare(hum, ai)} | {
               g: compare(hum, [u for u in ai if u["generator"] == g]) for g in sorted({u["generator"] for u in ai})},
           "attacked": {f"{_defender_v2.NAMES[k].strip('*')}{', RAID texts' if ds == 'raid' else ''}": compare(
               [r for r in ev if r["dataset"] == ds and r["label"] == 0],
               [r for r in ev if r["dataset"] == ds and r["kind"] == k])
               for ds in ("benchmark", "raid") for k in ATTACKS if any(r["dataset"] == ds and r["kind"] == k for r in ev)}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "v2-vs-email.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "v2-vs-email.md").write_text(markdown(res))
    return res


def markdown(s: dict) -> str:
    def cell(x: dict, share: str) -> str:
        a = "" if x["auroc"] is None else f"{x['auroc']:.3f} / "
        lo, hi = x["ci" if share == "share" else "tpr_ci"]
        return f"{a}{100 * x[share]:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    def table(rows: dict, share: str) -> list[str]:
        return ["| texts | n | " + " | ".join(MODELS.values()) + " |", "|---|---|" + "---|" * len(MODELS),
                *(f"| {k} | {v['n']} | " + " | ".join(cell(v[m], share) for m in MODELS) + " |" for k, v in rows.items())]

    return "\n".join([
        "# desklib v2 against the email model (prereg/2026-12-30-v2-vs-email.md)", "",
        ("Both are fine-tuned from the original desklib v1.01, not from each other: v2 on essays, reviews, Wikipedia and RAID "
         "texts, attacked ones included ([defender-v2](defender-v2.md)); the email model on emails only "
         "([email-finetune](email-finetune.md)). No test text was in the training of either."), "",
        f"Instrument check: largest difference from the stored scores {s['check']['v2']:.1e} (v2), {s['check']['email']:.1e} (email model).",
        "", "## Emails", "",
        ("Threshold of each model at 1% on the human mails of 2021. A cell is AUROC / share flagged in % [95% CI]; the first "
         "row counts mistakes, lower is better."), "", *table(s["emails"], "share"),
        "", "## 300-word texts, not attacked", "",
        f"Eval-half documents, against {s['n_human']} human texts. A cell is AUROC / TPR at 1% FPR in % [95% CI].", "",
        *table(s["plain"], "tpr"),
        "", "## Attacked texts", "", "The attacks queried the original desklib, never v2 or the email model. Cells as above.", "",
        *table(s["attacked"], "tpr")]) + "\n"
