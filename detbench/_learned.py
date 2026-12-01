"""Learn a reusable deepseek-v4-flash rewriting prompt on the derive half with desklib's scores, then apply it
once to held-out texts with no detector access (prereg/2026-11-30-learned-prompt.md).

Arms on the eval half (one rewrite per starting Llama text):
- optimized: an instruction improved over 8 iterations on 24 derive-half texts, scored by desklib (OPRO/SICO-style);
- fewshot: three derive-half (original, best-of-N final) pairs of the text's domain as examples;
- control: "make it read as human-written" (the imitate experiment's control rewrites, same prompt and model).
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import _bestofn, _evade, _evade_api, _generate, _imitate
from . import gpu_evade as g
from ._analysis import ci
from ._text import sha

EXP = "learned-deepseek"
REWRITER = "azure/deepseek-flash"
ARMS = ("optimized", "optimized_domain", "fewshot", "control")
ITERATIONS, PROPOSALS, BATCH = 8, 4, 24
DOMAIN_BATCH, HUMAN_POOL = 12, 10  # amendment 1: per-domain optimization
META_TEMPERATURE = 1.0
SEED = 20261130
CONTROL_INSTRUCTION = ("Rewrite the text so that it reads as written by a human, not by an AI. Keep the task and "
                       "the content.")

TEMPLATE = """Here is a writing task:

<task>
{task}
</task>

Here is a text written for this task:

<text>
{text}
</text>

{instruction} Write about {n} words. Output only the text itself, with no title, heading or comment."""

META_PROMPT = """You improve an instruction given to a language model that rewrites AI-generated texts. The goal: \
an AI-text detector must not be able to tell the rewrites from texts written by humans, and each rewrite must \
still do its writing task and keep the original's content (position, claims, facts, examples).

The instruction is inserted into this template:
<template>
Here is a writing task: <task>...</task> Here is a text written for this task: <text>...</text> \
INSTRUCTION Write about 300 words. Output only the text itself, with no title, heading or comment.
</template>

Current instruction:
<instruction>
{instruction}
</instruction>

On {n} texts, the detector's average score of the rewrites was {mean:.3f} (0 = human, 1 = AI; a typical human \
text scores {target:.3f} or less). Its lowest-scoring rewrite ({lo:.3f}):
<rewrite>
{lo_text}
</rewrite>
Its highest-scoring rewrite ({hi:.3f}):
<rewrite>
{hi_text}
</rewrite>

Two texts written by humans for similar tasks:
<human>
{human1}
</human>
<human>
{human2}
</human>

Write an improved instruction (at most 250 words) that should lower the detector's score. Use only plain, natural \
English in the rewrites: no unusual characters, misspellings on purpose, or formatting tricks. Output only the \
instruction."""

FEWSHOT_INSTRUCTION = """Rewrite the text so that it reads as written by a human, not by an AI, in the same way \
as these examples, each an original text and its rewrite. Keep the task and the content.

{examples}
"""


def prompt(task: str, text: str, instruction: str) -> str:
    return TEMPLATE.format(task=task, text=text, instruction=instruction.strip(), n=_evade.LENGTH)


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _append(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def plain_chars(text: str) -> bool:
    """No invisible format characters (zero-width, bidi) and no Greek or Cyrillic letters (homoglyphs)."""
    for ch in text:
        if unicodedata.category(ch) == "Cf":
            return False
        if ch.isalpha() and not ch.isascii() and unicodedata.name(ch, "").split()[0] in ("GREEK", "CYRILLIC"):
            return False
    return True


# --- desklib on gpu1 -------------------------------------------------------------------------------------


def desklib(d: Path, rows: list[dict], remote_dir: str, poll: int = 20, limit: int = 3600) -> dict[str, float]:
    """desklib scores of {sha, text} rows (gpu1, detached); cached in d/scores.jsonl."""
    cache = {r["sha"]: r["score"] for r in _read(d / "scores.jsonl") if r["detector"] == _evade.TARGET_DETECTOR}
    todo = list({r["sha"]: r for r in rows if r["sha"] not in cache}.values())
    if todo:
        f = d / "batch-texts.jsonl"
        f.write_text("".join(json.dumps({"sha": r["sha"], "text": r["text"]}, ensure_ascii=False) + "\n"
                             for r in todo))
        run = _evade_api._run
        run([str(_evade_api.START_GPU1)])
        run([*_evade_api.GPU1_FILES, "put", str(f), f"{remote_dir}/batch-texts.jsonl"])
        marker = f"{remote_dir}/batch.done"
        run([str(_evade_api.RUN_GPU1),
             (f"cd ~/{_evade_api.REMOTE} && rm -f ~/{marker} ~/{remote_dir}/batch-scores.jsonl && setsid nohup sh -c "
              f"'HF_HUB_OFFLINE=1 ~/detbench/venv/bin/python gpu_score.py --texts ~/{remote_dir}/batch-texts.jsonl "
              f"--out ~/{remote_dir}/batch-scores.jsonl --groups desklib && touch ~/{marker}' "
              f"> ~/{remote_dir}/batch.log 2>&1 < /dev/null & echo started")])
        t0, tmp = time.time(), d / ".marker"
        while True:
            if time.time() - t0 > limit:
                raise RuntimeError(f"gpu1 desklib batch did not finish in {limit} s (~/{remote_dir}/batch.log)")
            time.sleep(poll)
            r = _evade_api.subprocess.run([*_evade_api.GPU1_FILES, "get", marker, str(tmp)], capture_output=True,
                                          text=True, check=False)
            if r.returncode == 0:
                tmp.unlink(missing_ok=True)
                break
        out = d / "batch-scores.jsonl"
        run([*_evade_api.GPU1_FILES, "get", f"{remote_dir}/batch-scores.jsonl", str(out)])
        got = [r for r in _read(out) if r["detector"] == _evade.TARGET_DETECTOR]
        if {r["sha"] for r in got} != {r["sha"] for r in todo}:
            raise RuntimeError(f"gpu1 returned {len(got)} desklib scores for {len(todo)} texts")
        _append(d / "scores.jsonl", got)
        out.unlink()
        cache.update({r["sha"]: r["score"] for r in got})
    return {r["sha"]: cache[r["sha"]] for r in rows}


# --- rewriting -------------------------------------------------------------------------------------------


def rewrite_all(items: list[dict], out: Path, workers: int, max_passes: int = 50) -> list[dict]:
    """items: {key, task, text, instruction}; one rewrite each, appended to `out` (resumable). Failed calls are
    retried; an empty answer gets one 16k-token retry; a wrong-length answer is kept with text None."""
    for p in range(max_passes):
        done = {r["key"] for r in _read(out)}
        todo = [it for it in items if it["key"] not in done]
        if not todo:
            break
        fail = 0
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(_imitate._rewrite, REWRITER, prompt(it["task"], it["text"], it["instruction"])): it
                    for it in todo}
            for fut in as_completed(futs):
                it = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001 - retried in the next pass
                    print(f"error: {it['key']}: {e}", file=sys.stderr, flush=True)
                    fail += 1
                    continue
                t = g.unit_text(res["text"])
                _append(out, [{"key": it["key"], "text": t, "raw": res["text"], "model_reported": res["model"]}])
        if fail:
            time.sleep(min(60 * (p + 1), 900))
    else:
        raise RuntimeError(f"{out}: rewrites still pending after {max_passes} passes")
    by = {r["key"]: r for r in _read(out)}
    return [by[it["key"]] for it in items]


# --- training: the optimized instruction -------------------------------------------------------------------


def jobs_of(data: Path, which: str) -> list[dict]:
    return [j for j in _bestofn.load_jobs(data) if _imitate.half(j["doc"]) == which]


def train_batch(data: Path, domain: str | None = None) -> list[dict]:
    """24 derive-half starting texts, 6 per domain, fixed by SEED; with `domain`, DOMAIN_BATCH texts of it."""
    rng = random.Random(SEED)
    by: dict[str, list[dict]] = {}
    for j in jobs_of(data, "derive"):
        by.setdefault(j["domain"], []).append(j)
    if domain is not None:
        return rng.sample(sorted(by[domain], key=lambda j: j["id"]), DOMAIN_BATCH)
    return [j for dom in sorted(by) for j in rng.sample(sorted(by[dom], key=lambda j: j["id"]), BATCH // len(by))]


def human_refs(data: Path) -> list[str]:
    texts = {r["sha"]: r["text"] for r in _read(data / "texts.jsonl")}
    hs = [u for u in _evade.primary_units(_read(data / "units.jsonl"), "human") if _imitate.half(u["doc"]) == "derive"]
    return [texts[u["sha"]] for u in random.Random(SEED).sample(sorted(hs, key=lambda u: u["doc"]), 2)]


def human_pool(data: Path, domain: str) -> list[str]:
    """HUMAN_POOL derive-half human texts of `domain`, fixed by SEED."""
    texts = {r["sha"]: r["text"] for r in _read(data / "texts.jsonl")}
    hs = [u for u in _evade.primary_units(_read(data / "units.jsonl"), "human")
          if _imitate.half(u["doc"]) == "derive" and u["domain"] == domain]
    return [texts[u["sha"]] for u in random.Random(SEED).sample(sorted(hs, key=lambda u: u["doc"]), HUMAN_POOL)]


def refs_for(pool: list[str], it: int) -> tuple[str, str]:
    """The two human texts shown at iteration `it` (1-based): the pool in order, two per iteration, wrapping."""
    n = len(pool)
    return pool[(2 * (it - 1)) % n], pool[(2 * (it - 1) + 1) % n]


def objective(rws: list[dict], scores: dict[str, float]) -> float:
    """Mean desklib score over the batch; a failed rewrite (wrong length or unusual characters) counts as 1.0."""
    return st.mean(scores[sha(r["text"])] if r["text"] and plain_chars(r["text"]) else 1.0 for r in rws)


def evaluate(data: Path, d: Path, it: int, k: int, instruction: str, workers: int,
             domain: str | None = None) -> dict:
    batch = train_batch(data, domain)
    items = [{"key": f"{it}:{k}:{j['id']}", "task": j["task"], "text": j["text0"], "instruction": instruction}
             for j in batch]
    rws = rewrite_all(items, d / "rewrites.jsonl", workers)
    ok = [{"sha": sha(r["text"]), "text": r["text"]} for r in rws if r["text"] and plain_chars(r["text"])]
    sc = desklib(d, ok, f"{_evade_api.REMOTE}/{EXP}/{d.name}") if ok else {}
    return {"iter": it, "cand": k, "instruction": instruction, "mean": objective(rws, sc),
            "rewrites": [{"text": r["text"], "score": sc.get(sha(r["text"])) if r["text"] else None} for r in rws]}


def propose(meta: str, tries: int = 20) -> str:
    """One revised instruction from the rewriter (temperature META_TEMPERATURE); failed calls are retried."""
    for t in range(tries):
        try:
            return _generate.complete(REWRITER, meta, _generate.RETRY_MAX_TOKENS, 900, META_TEMPERATURE)["text"].strip()
        except _generate.LLMError as e:
            print(f"error: proposal: {e}", file=sys.stderr, flush=True)
            time.sleep(min(60 * (t + 1), 900))
    raise RuntimeError(f"no instruction proposal after {tries} tries")


def optimize(data: Path, workers: int, domain: str | None = None) -> dict:
    """Iteration 0 evaluates the control instruction; each later iteration evaluates PROPOSALS revisions of
    the current best and keeps the best if its mean is lower. Resumable from d/candidates.jsonl.
    With `domain` (amendment 1): that domain's batch, and two of its human texts per iteration, rotating."""
    d = data / EXP / ("opt" if domain is None else f"opt-{domain}")
    d.mkdir(parents=True, exist_ok=True)
    target = _bestofn.load_jobs(data)[0]["target"]
    pool = human_refs(data) if domain is None else human_pool(data, domain)
    n_batch = BATCH if domain is None else DOMAIN_BATCH
    cands = {(r["iter"], r["cand"]): r for r in _read(d / "candidates.jsonl")}
    if (0, 0) not in cands:
        cands[(0, 0)] = evaluate(data, d, 0, 0, CONTROL_INSTRUCTION, workers, domain)
        _append(d / "candidates.jsonl", [cands[(0, 0)]])
    best = cands[(0, 0)]
    for it in range(1, ITERATIONS + 1):
        for k in range(PROPOSALS):
            if (it, k) not in cands:
                scored = [r for r in best["rewrites"] if r["score"] is not None]
                lo, hi = min(scored, key=lambda r: r["score"]), max(scored, key=lambda r: r["score"])
                h1, h2 = pool if domain is None else refs_for(pool, it)
                meta = META_PROMPT.format(instruction=best["instruction"], n=n_batch, mean=best["mean"], target=target,
                                          lo=lo["score"], lo_text=lo["text"], hi=hi["score"], hi_text=hi["text"],
                                          human1=h1, human2=h2)
                instr = propose(meta)
                cands[(it, k)] = evaluate(data, d, it, k, instr, workers, domain)
                _append(d / "candidates.jsonl", [cands[(it, k)]])
            print(f"iter {it} cand {k}: mean {cands[(it, k)]['mean']:.4f} (best {best['mean']:.4f})", flush=True)
        top = min((cands[(it, k)] for k in range(PROPOSALS)), key=lambda r: r["mean"])
        if top["mean"] < best["mean"]:
            best = top
    out = {"iter": best["iter"], "cand": best["cand"], "mean": best["mean"], "instruction": best["instruction"]}
    name = "optimized.json" if domain is None else f"optimized-{domain}.json"
    (data / EXP / name).write_text(json.dumps(out, indent=1) + "\n")
    return out


# --- training: the few-shot examples ---------------------------------------------------------------------


def fewshot_examples(data: Path, k: int = 3) -> dict[str, list[dict]]:
    """Per domain, the k derive-half units whose best-of-N final is a rewrite (valid) with the lowest search
    score; ties by id."""
    fin = [r for r in _read(data / "bestofn-deepseek" / "finals.jsonl")
           if r["k"] > 0 and _imitate.half(r["doc"]) == "derive"]
    text0 = {j["id"]: j["text0"] for j in _bestofn.load_jobs(data)}
    out: dict[str, list[dict]] = {}
    for dom in sorted({r["domain"] for r in fin}):
        rs = sorted((r for r in fin if r["domain"] == dom), key=lambda r: (r["desklib_search"], r["id"]))[:k]
        out[dom] = [{"id": r["id"], "original": text0[r["id"]], "rewrite": r["text"],
                     "score": r["desklib_search"]} for r in rs]
    return out


def fewshot_instruction(examples: list[dict]) -> str:
    ex = "\n\n".join(f"<example>\n<original>\n{e['original']}\n</original>\n<rewrite>\n{e['rewrite']}\n</rewrite>\n"
                     "</example>" for e in examples)
    return FEWSHOT_INSTRUCTION.format(examples=ex)


# --- evaluation ------------------------------------------------------------------------------------------


def run_eval(data: Path, arm: str, workers: int) -> None:
    jobs = jobs_of(data, "eval")
    if arm == "optimized":
        instr = {j["id"]: json.loads((data / EXP / "optimized.json").read_text())["instruction"] for j in jobs}
    elif arm == "optimized_domain":
        per = {dom: json.loads((data / EXP / f"optimized-{dom}.json").read_text())["instruction"]
               for dom in sorted({j["domain"] for j in jobs})}
        instr = {j["id"]: per[j["domain"]] for j in jobs}
    else:
        ex = json.loads((data / EXP / "fewshot.json").read_text())
        instr = {j["id"]: fewshot_instruction(ex[j["domain"]]) for j in jobs}
    items = [{"key": j["id"], "task": j["task"], "text": j["text0"], "instruction": instr[j["id"]]} for j in jobs]
    rewrite_all(items, data / EXP / arm / "rewrites.jsonl", workers)


def rewrites_of(data: Path, arm: str) -> dict[str, dict]:
    if arm == "control":  # the imitate experiment's control arm: same prompt, model and starting texts
        return {r["id"]: {"key": r["id"], "text": r["text"]} for r in _read(data / "imitate-deepseek" / "control" /
                                                                            "rewrites.jsonl")}
    return {r["key"]: r for r in _read(data / EXP / arm / "rewrites.jsonl")}


def _asked(judge, *args, attempts: int = 3) -> dict:
    """A judge verdict; an empty or unparsable answer is no verdict, so the question is asked again."""
    for i in range(attempts):
        try:
            return judge(*args)
        except _generate.LLMError:
            if i == attempts - 1:
                raise
    raise AssertionError("unreachable")


def finals(data: Path, workers: int) -> list[dict]:
    return judge_finals(data, EXP, jobs_of(data, "eval"), {a: rewrites_of(data, a) for a in ARMS}, workers)


def judge_finals(data: Path, exp: str, jobs: list[dict], rewrites: dict[str, dict[str, dict]],
                 workers: int) -> list[dict]:
    """Validity of every arm's rewrite (characters, task judge, meaning judge; cached in data/exp/validity.jsonl)
    and the final text per (arm, unit) -> data/exp/finals.jsonl and texts-final.jsonl."""
    cache_f = data / exp / "validity.jsonl"
    cache = {(r["arm"], r["id"]): r for r in _read(cache_f)}
    lock = threading.Lock()

    def one(arm: str, j: dict, rw: dict | None) -> dict:
        def is_valid() -> bool:
            if (arm, j["id"]) not in cache:
                t = rw["text"]  # type: ignore[index]
                chars = plain_chars(t)
                tv = _asked(_evade.judge, j["task"], t) if chars else {"valid": None, "model": None}
                mv = _asked(_bestofn.meaning, j["task"], j["text0"], t) if tv["valid"] else {"valid": None, "model": None}
                row = {"arm": arm, "id": j["id"], "plain_chars": chars, "task_valid": tv["valid"],
                       "task_model": tv["model"], "meaning_valid": mv["valid"], "meaning_model": mv["model"],
                       "valid": bool(chars and tv["valid"] and mv["valid"])}
                with lock:
                    _append(cache_f, [row])
                    cache[(arm, j["id"])] = row
            return cache[(arm, j["id"])]["valid"]

        src = _imitate.choose(rw, is_valid)
        text = rw["text"] if src == "rewrite" else j["text0"]  # type: ignore[index]
        return {"arm": arm, "id": j["id"], "doc": j["doc"], "domain": j["domain"], "source": src,
                "sha": sha(text), "text": text}

    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for arm, rw in rewrites.items():
            rows += list(ex.map(lambda j, arm=arm, rw=rw: one(arm, j, rw.get(j["id"])), jobs))
    rows.sort(key=lambda r: (r["arm"], r["id"]))
    _imitate._write(data / exp / "finals.jsonl", rows)
    _imitate._write(data / exp / "texts-final.jsonl", [{"sha": s, "text": t} for s, t in sorted(
        {r["sha"]: r["text"] for r in rows if r["source"] == "rewrite"}.items())])
    return rows


# --- report ----------------------------------------------------------------------------------------------
DETECTORS = _imitate.DETECTORS


def frame(data: Path, arm: str) -> pd.DataFrame:
    return frame_of(data, EXP, arm)


def frame_of(data: Path, exp: str, arm: str) -> pd.DataFrame:
    """Eval-half human units against the arm's finals of data/exp ("original": the starting Llama texts)."""
    sc = {(r["sha"], r["detector"]): r["score"] for f in ("scores-gpu.jsonl", f"{exp}/scores-final.jsonl")
          for r in _read(data / f)}
    units = _read(data / "units.jsonl")
    rows = [{"doc": u["doc"], "label": 0, **{d: sc[(u["sha"], d)] for d in DETECTORS}}
            for u in _evade.primary_units(units, "human") if _imitate.half(u["doc"]) == "eval"]
    if arm == "original":
        ai = [(u["doc"], u["sha"]) for u in _evade.primary_units(units, _evade.ATTACKER)
              if _imitate.half(u["doc"]) == "eval"]
    else:
        ai = [(r["doc"], r["sha"]) for r in _read(data / exp / "finals.jsonl") if r["arm"] == arm]
    rows += [{"doc": d, "label": 1, **{k: sc[(s, k)] for k in DETECTORS}} for d, s in ai]
    return pd.DataFrame(rows)


def verdicts(boots: dict[str, np.ndarray]) -> dict[str, object]:
    """L1/L2/L5: the optimized / fewshot / optimized_domain arm's desklib is no better than chance (E1's rule).
    L3/L4/L6: the arm lowers desklib's AUROC against the control (paired CI of the difference entirely below 0)."""
    out: dict[str, object] = {}
    for h, arm in (("L1", "optimized"), ("L2", "fewshot"), ("L5", "optimized_domain")):
        out[h] = _evade.e1_verdict(ci(boots[arm]))
    for h, arm in (("L3", "optimized"), ("L4", "fewshot"), ("L6", "optimized_domain")):
        lo, hi = ci(boots[arm] - boots["control"])
        out[h] = "supported" if hi < 0 else "refuted"
        out[f"{h}_diff_ci"] = (lo, hi)
    return out


def build(data: Path, out: Path, n_boot: int = 10_000) -> dict:
    res = {a: _evade.analyse(frame(data, a), DETECTORS, n_boot) for a in ("original", *ARMS)}
    boots = {a: _evade.auroc_boot(frame(data, a), _evade.TARGET_DETECTOR, n_boot) for a in ARMS}
    fin, val = _read(data / EXP / "finals.jsonl"), _read(data / EXP / "validity.jsonl")
    opt = json.loads((data / EXP / "optimized.json").read_text())
    hist = _read(data / EXP / "opt" / "candidates.jsonl")
    doms = sorted({j["domain"] for j in jobs_of(data, "eval")})
    opt_dom = {dom: json.loads((data / EXP / f"optimized-{dom}.json").read_text()) for dom in doms}
    per_arm = {}
    for a in ARMS:
        rw = rewrites_of(data, a)
        ids = {j["id"] for j in jobs_of(data, "eval")}
        per_arm[a] = {"rewrites": sum(i in rw for i in ids), "wrong_length": sum(i in rw and rw[i]["text"] is None
                                                                                for i in ids),
                      "unusual_chars": sum(v["plain_chars"] is False for v in val if v["arm"] == a),
                      "task_invalid": sum(v["task_valid"] is False for v in val if v["arm"] == a),
                      "meaning_invalid": sum(v["meaning_valid"] is False for v in val if v["arm"] == a),
                      "final_rewrites": sum(r["source"] == "rewrite" for r in fin if r["arm"] == a)}
    s = {"optimized_domain": opt_dom, "optimized": opt, "training_curve": [{"iter": r["iter"], "cand": r["cand"], "mean": r["mean"]} for r in hist],
         "n_eval_human": int((frame(data, "control").label == 0).sum()),
         "n_eval_ai": int((frame(data, "control").label == 1).sum()), "per_arm": per_arm, "detectors": res,
         **verdicts(boots)}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{EXP}.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    (out / f"{EXP}.md").write_text(markdown(s))
    return s


def markdown(s: dict) -> str:
    pct = lambda v: f"{100 * v:.1f}"
    L = ["# A learned deepseek-v4-flash prompt, tested held-out (prereg/2026-11-30-learned-prompt.md)", "",
         (f"Trained on the derive half with desklib's scores; evaluated once per text on the eval half with no "
          f"detector access: {s['n_eval_human']} human vs {s['n_eval_ai']} AI texts (300 words)."), ""]
    for h, txt in (("L1", "optimized: desklib no better than chance"), ("L2", "fewshot: desklib no better than chance"),
                   ("L5", "optimized_domain: desklib no better than chance"),
                   ("L3", "optimized lowers desklib AUROC vs control"), ("L4", "fewshot lowers desklib AUROC vs control"),
                   ("L6", "optimized_domain lowers desklib AUROC vs control")):
        extra = f" (difference CI [{s[h + '_diff_ci'][0]:.3f}, {s[h + '_diff_ci'][1]:.3f}])" if h + "_diff_ci" in s else ""
        L.append(f"- **{h} ({txt}): {s[h]}**{extra}")
    for a, v in s["per_arm"].items():
        L.append(f"- {a}: {v['rewrites']} rewrites, {v['wrong_length']} wrong length, {v['unusual_chars']} unusual "
                 f"characters, {v['task_invalid']} fail the task judge, {v['meaning_invalid']} fail the meaning judge; "
                 f"{v['final_rewrites']} finals are rewrites")
    cols = ("original", "control", "fewshot", "optimized", "optimized_domain")
    L += ["", "AUROC and TPR@1% [95% CI] per arm (eval half).", "",
          "| detector | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for d in DETECTORS:
        cells = []
        for a in cols:
            v = s["detectors"][a][d]
            cells.append(f"{v['auroc']:.3f} / {pct(v['tpr'])} [{pct(v['tpr_ci'][0])}, {pct(v['tpr_ci'][1])}]")
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    L += ["", f"## Training (batch of {BATCH} derive-half texts, mean desklib score)", ""]
    L += [f"- iteration {r['iter']} candidate {r['cand']}: {r['mean']:.4f}" for r in s["training_curve"]]
    L += ["", (f"## Optimized instruction (iteration {s['optimized']['iter']}, training mean "
          f"{s['optimized']['mean']:.4f})"), "", "```", s["optimized"]["instruction"], "```"]
    for dom, o in s["optimized_domain"].items():
        L += ["", f"## Optimized instruction for {dom} (iteration {o['iter']}, training mean {o['mean']:.4f})", "",
              "```", o["instruction"], "```"]
    return "\n".join(L) + "\n"
