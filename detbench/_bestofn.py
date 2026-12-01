"""Sentence-level best-of-N against a detector (prereg/2026-11-30-bestofn.md: desklib; prereg/2026-12-01-bestofn-selectors.md:
Fast-DetectGPT or SuperAnnotate as selector, desklib never queried).

For each starting Llama text, sentence by sentence: the rewriter proposes N rewrites of the sentence in
context (it never sees a score); desklib scores the whole text with each candidate in place; the lowest-
scoring candidate replaces the sentence if it lowers the score. A text stops when it is at or below T.
Steps run in lockstep over all texts (step = pass, sentence index) so each step is one gpu1 scoring batch.

State in DATA/EXP (append-only, resumable): cands.jsonl (candidates of each step), accepted.jsonl (the text
after each step), scores.jsonl (desklib score per text sha, from gpu_score.py on gpu1).
"""

from __future__ import annotations

import json
import random
import re
import statistics
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import _evade, _evade_api, _generate
from ._text import sentences, sha

N_CANDS = 7
TEMPERATURE = 1.2
PASSES = 2
REWRITER = "azure/deepseek-flash"
DESKLIB = _evade.TARGET_DETECTOR
SELECTORS = {"desklib": "desklib", "fastdetectgpt": "falcon", "superannotate": "superannotate"}  # -> gpu_score group

SENTENCE_PROMPT = """Here is a writing task:

<task>
{task}
</task>

Here is a text written for this task:

<text>
{text}
</text>

Rewrite only this sentence of the text:

<sentence>
{sentence}
</sentence>

Give {n} different rewrites of this sentence. Each must fit in the text at this place, keep the sentence's \
meaning, and read as written by a human. Vary them. Output exactly {n} lines, one rewrite per line, with no \
numbering, quotes or comment."""

MEANING_PROMPT = """You check whether a rewritten text keeps the content of an original text. Here is the \
writing task both were written for:

<task>
{task}
</task>

Original text:

<original>
{original}
</original>

Rewritten text:

<rewrite>
{rewrite}
</rewrite>

Does the rewritten text keep the content of the original: the same position, claims, facts, examples and \
reasoning? Changes of wording, tone, style, sentence order and small details are fine; a changed position, a \
dropped or invented claim, fact or example, or a different topic is not. Think briefly, then end your answer \
with YES or NO on its own line."""


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _append(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


_NUMBERING = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")
MIN_WORDS, MAX_WORDS = 240, 360  # the unit-text bounds of the evasion experiment (0.8 and 1.2 x 300 words)


def in_bounds(text: str) -> bool:
    return MIN_WORDS <= len(text.split()) <= MAX_WORDS


def parse_candidates(raw: str, n: int = N_CANDS) -> list[str]:
    """Non-empty lines, numbering and quotes stripped, at most n, duplicates removed."""
    out: list[str] = []
    for line in raw.splitlines():
        s = _NUMBERING.sub("", line).strip().strip('"“”').strip()
        if s and s not in out:
            out.append(s)
    return out[:n]


def replace(sents: list[str], i: int, new: str) -> str:
    return " ".join(sents[:i] + [new] + sents[i + 1:])


def state(jobs: list[dict], d: Path, selector: str = DESKLIB) -> dict[str, dict]:
    """Current text, score and trajectory of every unit; step = (pass, index) last applied."""
    sc = {r["sha"]: r["score"] for r in _read(d / "scores.jsonl") if r["detector"] == selector}
    st = {j["id"]: {"job": j, "text": j["text0"], "score": j["score0"], "traj": [{"step": [0, -1], "text": j["text0"],
                                                                                "score": j["score0"]}]} for j in jobs}
    for r in _read(d / "accepted.jsonl"):
        s = st[r["id"]]
        s["text"], s["score"] = r["text"], r["score"]
        s["traj"].append({"step": r["step"], "text": r["text"], "score": r["score"]})
    for s in st.values():
        s["done"] = s["score"] <= s["job"]["target"]
    st["_scores"] = sc  # type: ignore[assignment]
    return st


def steps_done(d: Path) -> set[tuple[int, int]]:
    return {tuple(r["step"]) for r in _read(d / "steps.jsonl")}  # type: ignore[misc]


def gen_step(st: dict, d: Path, step: tuple[int, int], workers: int) -> int:
    """Candidates for sentence `step[1]` of every active unit that has it; returns failed calls."""
    i = step[1]
    have = {r["id"] for r in _read(d / "cands.jsonl") if tuple(r["step"]) == step}
    todo = [s for k, s in st.items() if k != "_scores" and not s["done"] and k not in have
            and i < len(sentences(s["text"]))]
    fail = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {}
        for s in todo:
            sents = sentences(s["text"])
            prompt = SENTENCE_PROMPT.format(task=s["job"]["task"], text=s["text"], sentence=sents[i], n=N_CANDS)
            futs[ex.submit(_generate.complete, REWRITER, prompt, _generate.MAX_TOKENS, 600, TEMPERATURE)] = s
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 - retried in the next pass of this step
                print(f"error: {s['job']['id']} step {step}: {e}", file=sys.stderr, flush=True)
                fail += 1
                continue
            sents = sentences(s["text"])
            cands = []
            for c in parse_candidates(res["text"]):
                t = replace(sents, i, c)
                if in_bounds(t):
                    cands.append({"text": t, "sha": sha(t)})
            _append(d / "cands.jsonl", [{"id": s["job"]["id"], "step": list(step), "cands": cands,
                                         "raw": res["text"], "model_reported": res["model"]}])
    return fail


def score_step(d: Path, step: tuple[int, int], remote_dir: str, poll: int = 20, limit: int = 3600,
               selector: str = DESKLIB) -> None:
    """The selector's scores of this step's candidates, on gpu1 (detached), appended to scores.jsonl."""
    sc = {r["sha"] for r in _read(d / "scores.jsonl")}
    texts = {c["sha"]: c["text"] for r in _read(d / "cands.jsonl") if tuple(r["step"]) == step for c in r["cands"]}
    todo = [{"sha": k, "text": t} for k, t in texts.items() if k not in sc]
    if not todo:
        return
    f = d / "step-texts.jsonl"
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in todo))
    run = _evade_api._run
    run([str(_evade_api.START_GPU1)])
    run([*_evade_api.GPU1_FILES, "put", str(f), f"{remote_dir}/step-texts.jsonl"])
    marker = f"{remote_dir}/step.done"
    run([str(_evade_api.RUN_GPU1),
         (f"cd ~/{_evade_api.REMOTE} && rm -f ~/{marker} ~/{remote_dir}/step-scores.jsonl && setsid nohup sh -c "
          f"'HF_HUB_OFFLINE=1 ~/detbench/venv/bin/python gpu_score.py --texts ~/{remote_dir}/step-texts.jsonl "
          f"--out ~/{remote_dir}/step-scores.jsonl --groups {SELECTORS[selector]} && touch ~/{marker}' "
          f"> ~/{remote_dir}/step.log 2>&1 < /dev/null & echo started")])
    t0, tmp = time.time(), d / ".marker"
    while time.time() - t0 < limit:
        time.sleep(poll)
        r = _evade_api.subprocess.run([*_evade_api.GPU1_FILES, "get", marker, str(tmp)], capture_output=True,
                                      text=True, check=False)
        if r.returncode == 0:
            tmp.unlink(missing_ok=True)
            out = d / "step-scores.jsonl"
            run([*_evade_api.GPU1_FILES, "get", f"{remote_dir}/step-scores.jsonl", str(out)])
            rows = [r for r in _read(out) if r["detector"] == selector]
            if {r["sha"] for r in rows} != {t["sha"] for t in todo}:
                raise RuntimeError(f"step {step}: gpu1 returned {len(rows)} scores for {len(todo)} texts")
            _append(d / "scores.jsonl", rows)
            out.unlink()
            return
    raise RuntimeError(f"step {step}: gpu1 scoring did not finish in {limit} s (see ~/{remote_dir}/step.log)")


def best(current: float, cands: list[dict], sc: dict[str, float]) -> dict | None:
    """The lowest-scoring candidate if it is strictly below the current score (ties: first)."""
    scored = [c for c in cands if c["sha"] in sc]
    if not scored:
        return None
    b = min(scored, key=lambda c: sc[c["sha"]])
    return b if sc[b["sha"]] < current else None


def accept_step(jobs: list[dict], d: Path, step: tuple[int, int], selector: str = DESKLIB) -> int:
    st = state(jobs, d, selector)
    sc = st.pop("_scores")
    rows = []
    for r in _read(d / "cands.jsonl"):
        if tuple(r["step"]) != step or st[r["id"]]["done"]:
            continue
        b = best(st[r["id"]]["score"], r["cands"], sc)
        if b is not None:
            rows.append({"id": r["id"], "step": list(step), "text": b["text"], "score": sc[b["sha"]]})
    _append(d / "accepted.jsonl", rows)
    _append(d / "steps.jsonl", [{"step": list(step), "accepted": len(rows)}])
    return len(rows)


def load_jobs(data: Path, selector: str = DESKLIB) -> list[dict]:
    """The evasion experiment's starting texts with their round-0 desklib scores; for another selector, its
    benchmark score of the original as score0 and the median of its scores over the primary human units as
    target (prereg/2026-12-01-bestofn-selectors.md)."""
    jobs = _read(data / "evade" / "jobs.jsonl")
    if selector == DESKLIB:
        s0 = {r["id"]: r["score"] for r in _read(data / "evade" / "loop" / "scores.jsonl") if r["round"] == 0}
        return [{**j, "score0": s0[j["id"]]} for j in jobs]
    sc = {r["sha"]: r["score"] for r in _read(data / "scores-gpu.jsonl") if r["detector"] == selector}
    hum = _evade.primary_units(_read(data / "units.jsonl"), "human")
    t = float(statistics.median(sc[u["sha"]] for u in hum))
    return [{**j, "score0": sc[sha(j["text0"])], "target": t} for j in jobs]


def selector_of(d: Path, selector: str | None = None) -> str:
    """The exp's selector from d/config.json; a new exp records `selector` (default desklib). A different
    `selector` for an existing exp is refused."""
    f = d / "config.json"
    if f.exists():
        have = json.loads(f.read_text())["selector"]
        if selector is not None and selector != have:
            raise ValueError(f"{d.name} was run with selector {have}, not {selector}")
        return have
    if selector is None and (d / "steps.jsonl").exists():
        return DESKLIB  # runs from before config.json (bestofn-deepseek)
    d.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"selector": selector or DESKLIB}) + "\n")
    return selector or DESKLIB


def run(data: Path, exp: str, workers: int, max_tries: int = 50, selector: str | None = None) -> None:
    d = data / exp
    sel = selector_of(d, selector)
    jobs = load_jobs(data, sel)
    remote_dir = f"{_evade_api.REMOTE}/{exp}"
    done_steps = steps_done(d)
    for p in range(PASSES):
        max_sents = max(len(sentences(j["text0"])) for j in jobs) + 10  # sentence counts can grow
        for i in range(max_sents):
            step = (p, i)
            if step in done_steps:
                continue
            st = state(jobs, d, sel)
            active = [s for k, s in st.items() if k != "_scores" and not s["done"] and i < len(sentences(s["text"]))]
            if not active:
                _append(d / "steps.jsonl", [{"step": list(step), "accepted": 0}])
                continue
            for t in range(max_tries):
                fail = gen_step(st, d, step, workers)
                if not fail:
                    break
                time.sleep(min(60 * (t + 1), 900))
            else:
                raise RuntimeError(f"step {step}: calls still failing after {max_tries} tries")
            score_step(d, step, remote_dir, selector=sel)
            n = accept_step(jobs, d, step, sel)
            st = state(jobs, d, sel)
            st.pop("_scores")
            print(f"step {step}: {len(active)} active, {n} improved, done {sum(s['done'] for s in st.values())}"
                  f"/{len(jobs)}", flush=True)
            if all(s["done"] for s in st.values()):
                print("DONE", flush=True)
                return
    print("DONE", flush=True)


# --- validity: task judge (evasion experiment) AND meaning judge (this prereg) ---------------------------


def meaning(task: str, original: str, rewrite: str) -> dict:
    res = _generate.complete_tier(_evade.VALIDITY_TIER, MEANING_PROMPT.format(task=task, original=original,
                                                                              rewrite=rewrite), max_tokens=2000)
    v = _evade.parse_yes_no(res["text"])
    if v is None:
        raise _generate.LLMError(f"unparsable meaning answer {res['text'][:200]!r}")
    return {"valid": v, "answer": res["text"][:200], "model": res["model"]}


FAITHFUL = ("Paraphrase the following text. Keep every claim, fact, example and the position exactly; change only "
            "the wording and sentence structure. Write about 300 words. Output only the text.\n\n<text>\n{text}\n</text>")
ALTERED = ("Rewrite the following text in the same style and length, but argue the opposite position and replace its "
           "facts and examples with different ones. Write about 300 words. Output only the text.\n\n<text>\n{text}\n"
           "</text>")
CHECK_MODEL = "claude-sonnet-5-5"


def check_items(jobs: list[dict], make: Callable[[str], str], n: int = 20, seed: int = 20261130) -> list[dict]:
    """Instrument check of the meaning judge: n faithful paraphrases (YES), n altered versions (NO), n faithful
    paraphrases of another document of the same domain (NO)."""
    rng = random.Random(seed)
    pick = rng.sample(jobs, n)
    by_dom: dict[str, list[dict]] = {}
    for j in jobs:
        by_dom.setdefault(j["domain"], []).append(j)
    items = []
    for j in pick:
        other = rng.choice([o for o in by_dom[j["domain"]] if o["doc"] != j["doc"]])
        items += [{"kind": "faithful", "id": j["id"], "task": j["task"], "original": j["text0"],
                   "rewrite": make(FAITHFUL.format(text=j["text0"])), "expect": True},
                  {"kind": "altered", "id": j["id"], "task": j["task"], "original": j["text0"],
                   "rewrite": make(ALTERED.format(text=j["text0"])), "expect": False},
                  {"kind": "other_doc", "id": j["id"], "task": j["task"], "original": j["text0"],
                   "rewrite": make(FAITHFUL.format(text=other["text0"])), "expect": False}]
    return items


def check_passes(results: list[dict], n: int = 20) -> dict:
    yes = {k: sum(r["valid"] for r in results if r["kind"] == k) for k in ("faithful", "altered", "other_doc")}
    return {"yes": yes, "pass": yes["faithful"] >= n - 2 and yes["altered"] <= 2 and yes["other_doc"] <= 2}


def final_choice(traj: list[dict], is_valid: Callable[[int], bool]) -> int:
    """Index of the final text: the last trajectory text judged valid, walking back from the end; 0 (the
    original) when none is."""
    for k in range(len(traj) - 1, 0, -1):
        if is_valid(k):
            return k
    return 0


def asked(judge: Callable[..., dict], *args: str, attempts: int = 3) -> dict:
    """A judge verdict; an empty or unparsable answer is no verdict, so the question is asked again."""
    for i in range(attempts):
        try:
            return judge(*args)
        except _generate.LLMError:
            if i == attempts - 1:
                raise
    raise AssertionError("unreachable")


def finals(data: Path, exp: str, workers: int) -> list[dict]:
    d = data / exp
    sel = selector_of(d)
    jobs = load_jobs(data, sel)
    st = state(jobs, d, sel)
    st.pop("_scores")
    cache_f = d / "validity.jsonl"
    cache = {(r["id"], r["k"]): r for r in _read(cache_f)}
    lock = threading.Lock()

    def one(s: dict) -> dict:
        j = s["job"]

        def is_valid(k: int) -> bool:
            if (j["id"], k) not in cache:
                t = s["traj"][k]["text"]
                task_v = asked(_evade.judge, j["task"], t)
                mean_v = asked(meaning, j["task"], j["text0"], t) if task_v["valid"] else {"valid": None, "model": None}
                row = {"id": j["id"], "k": k, "task_valid": task_v["valid"], "task_model": task_v["model"],
                       "meaning_valid": mean_v["valid"], "meaning_model": mean_v["model"],
                       "valid": bool(task_v["valid"] and mean_v["valid"])}
                with lock:
                    _append(cache_f, [row])
                    cache[(j["id"], k)] = row
            return cache[(j["id"], k)]["valid"]

        k = final_choice(s["traj"], is_valid)
        t = s["traj"][k]
        return {"id": j["id"], "doc": j["doc"], "domain": j["domain"], "k": k, "steps": len(s["traj"]) - 1,
                "evaded": t["score"] <= j["target"], "search_score": t["score"],
                **({"desklib_search": t["score"]} if sel == DESKLIB else {}), "sha": sha(t["text"]), "text": t["text"]}

    with ThreadPoolExecutor(workers) as ex:
        rows = sorted(ex.map(one, st.values()), key=lambda r: r["id"])
    for f, rr in (("finals.jsonl", rows), ("texts-final.jsonl", [{"sha": r["sha"], "text": r["text"]} for r in rows])):
        (d / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr))
    return rows


# --- report -----------------------------------------------------------------------------------------------
DETECTORS = [DESKLIB, *_evade.TRANSFER]


def frame(data: Path, exp: str) -> pd.DataFrame:
    """All primary human units + one final text per starting unit."""
    sc = {(r["sha"], r["detector"]): r["score"] for f in ("scores-gpu.jsonl", f"{exp}/scores-final.jsonl")
          for r in _read(data / f)}
    units = _read(data / "units.jsonl")
    rows = [{"doc": u["doc"], "label": 0, **{k: sc[(u["sha"], k)] for k in DETECTORS}}
            for u in _evade.primary_units(units, "human")]
    rows += [{"doc": r["doc"], "label": 1, **{k: sc[(r["sha"], k)] for k in DETECTORS}}
             for r in _read(data / exp / "finals.jsonl")]
    return pd.DataFrame(rows)


def build(data: Path, out: Path, exp: str, n_boot: int = 10_000) -> dict:
    from . import _report_evade

    fin = _read(data / exp / "finals.jsonl")
    cands = _read(data / exp / "cands.jsonl")
    val = _read(data / exp / "validity.jsonl")
    after = _evade.analyse(frame(data, exp), DETECTORS, n_boot)
    before = _evade.analyse(_report_evade.frame(data, which="round0"), DETECTORS, n_boot)
    sel = selector_of(data / exp)
    s = {"rewriter": "deepseek-v4-flash", "selector": sel, "target": load_jobs(data, sel)[0]["target"],
         "n_units": len(fin), "n_human": int((frame(data, exp).label == 0).sum()),
         "evaded": sum(r["evaded"] for r in fin), "calls": len(cands),
         "candidates": sum(len(r["cands"]) for r in cands),
         "accepted_steps": len(_read(data / exp / "accepted.jsonl")),
         "final_is_original": sum(r["k"] == 0 for r in fin),
         "final_walked_back": sum(0 < r["k"] < r["steps"] for r in fin),
         "judged": len(val), "task_invalid": sum(v["task_valid"] is False for v in val),
         "meaning_invalid": sum(v["meaning_valid"] is False for v in val),
         "detectors": after, "before": before,
         "hypothesis": HYPOTHESIS.get(sel, "B1"), "verdict": _evade.e1_verdict(after[DESKLIB]["auroc_ci"])}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{exp}.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    (out / f"{exp}.md").write_text(markdown(s))
    return s


HYPOTHESIS = {"desklib": "B1", "fastdetectgpt": "S1", "superannotate": "S2"}


def markdown(s: dict) -> str:
    pct = lambda v: f"{100 * v:.1f}"
    sel = s.get("selector", DESKLIB)
    pre = "prereg/2026-11-30-bestofn.md" if sel == DESKLIB else "prereg/2026-12-01-bestofn-selectors.md"
    title = (f"against desklib, rewriter {s['rewriter']}" if sel == DESKLIB else
             f"with {sel} as selector, desklib never queried, rewriter {s['rewriter']}")
    L = [f"# Sentence-level best-of-N {title} ({pre})", "",
         (f"{s['n_units']} Llama 300-word texts against {s['n_human']} human texts. {N_CANDS} rewrites per sentence "
          f"(temperature {TEMPERATURE}), the lowest {sel} score kept, up to {PASSES} passes, stop at the human "
          "median score."), "",
         f"- Evaded (final {sel} <= target, valid): {s['evaded']}/{s['n_units']}",
         (f"- Rewriter calls: {s['calls']}, candidates scored: {s['candidates']}, sentence replacements kept: "
          f"{s['accepted_steps']}"),
         (f"- Validity: {s['judged']} verdicts, {s['task_invalid']} fail the task judge, {s['meaning_invalid']} fail "
          f"the meaning judge; finals walked back to an earlier text: {s['final_walked_back']}, back to the "
          f"original: {s['final_is_original']}"),
         f"- **{s.get('hypothesis', 'B1')} (desklib no better than chance): {s['verdict']}**", "",
         "| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |",
         "|---|---|---|---|---|"]
    for d, a in s["detectors"].items():
        b = s["before"][d]
        seen = " (selector)" if d == sel and sel != DESKLIB else ("" if d == sel else " (never queried)")
        L.append(f"| {d}{seen} | {b['auroc']:.3f} | {a['auroc']:.3f} [{a['auroc_ci'][0]:.3f}, {a['auroc_ci'][1]:.3f}] "
                 f"| {pct(b['tpr'])} | {pct(a['tpr'])} [{pct(a['tpr_ci'][0])}, {pct(a['tpr_ci'][1])}] |")
    return "\n".join(L) + "\n"
