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
GPU1_PREFIX = "gpu1:"  # a rewriter served in batch on gpu1 by gpu_finetune.py generate (base model, no adapter)
GPU1_SAMPLING = {"top_p": 1.0, "top_k": -1, "max_tokens": 1500}  # as the API default: only the temperature is set
DESKLIB = _evade.TARGET_DETECTOR
SELECTORS = {"desklib": "desklib", "fastdetectgpt": "falcon", "superannotate": "superannotate",
             "desklib-defended": "desklib-defended",
             "desklib-defended-logit": "desklib-defended-logit"}  # -> gpu_score group
SELECTOR_GB = {"desklib": 6, "fastdetectgpt": 40, "superannotate": 6, "desklib-defended": 6,
               "desklib-defended-logit": 6}  # declared on gpu1
DEFENDED = "desklib-defended"  # desklib fine-tuned on best-of-N texts (prereg/2026-12-02-defender.md, arm b2)
DEFENDED_LOGIT = "desklib-defended-logit"  # the same model's logit (prereg/2026-12-29-defended-logit.md)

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


def _cands_row(s: dict, step: tuple[int, int], raw: str, model: str) -> dict:
    i = step[1]
    sents = sentences(s["text"])
    cands = []
    for c in parse_candidates(raw):
        t = replace(sents, i, c)
        if in_bounds(t):
            cands.append({"text": t, "sha": sha(t)})
    return {"id": s["job"]["id"], "step": list(step), "cands": cands, "raw": raw, "model_reported": model}


CONTENT_FILTER = '"code":"content_filter"'  # in the error of a call Azure's content filter blocked


def gen_step(st: dict, d: Path, step: tuple[int, int], workers: int, rewriter: str = REWRITER) -> int:
    """Candidates for sentence `step[1]` of every active unit that has it; returns failed calls. A call that
    Azure's content filter blocks is final (prereg/2026-12-01-external-validity.md, amendment 2): the unit gets
    no candidates at this step and keeps its sentence."""
    i = step[1]
    have = {r["id"] for r in _read(d / "cands.jsonl") if tuple(r["step"]) == step}
    todo = [s for k, s in st.items() if k != "_scores" and not s["done"] and k not in have
            and i < len(sentences(s["text"]))]
    if rewriter.startswith(GPU1_PREFIX):
        return gen_step_gpu1(todo, d, step, rewriter)
    fail = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {}
        for s in todo:
            sents = sentences(s["text"])
            prompt = SENTENCE_PROMPT.format(task=s["job"]["task"], text=s["text"], sentence=sents[i], n=N_CANDS)
            futs[ex.submit(_generate.complete, rewriter, prompt, _generate.MAX_TOKENS, 600, TEMPERATURE)] = s
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 - retried in the next pass of this step
                print(f"error: {s['job']['id']} step {step}: {e}", file=sys.stderr, flush=True)
                if CONTENT_FILTER in str(e):  # Azure blocked the answer: final, no candidates, sentence kept
                    _append(d / "cands.jsonl", [_cands_row(s, step, "", "content_filter")])
                    continue
                fail += 1
                continue
            _append(d / "cands.jsonl", [_cands_row(s, step, res["text"], res["model"])])
    return fail


def gen_step_gpu1(todo: list[dict], d: Path, step: tuple[int, int], rewriter: str, poll: int = 20,
                  limit: int = 3600) -> int:
    """The step's prompts as one vLLM batch on gpu1 (detached, like score_step); returns failed items."""
    if not todo:
        return 0
    i = step[1]
    items = [{"key": s["job"]["id"], "arm": "base", "temperature": TEMPERATURE, "sampling": GPU1_SAMPLING,
              "prompt": SENTENCE_PROMPT.format(task=s["job"]["task"], text=s["text"],
                                               sentence=sentences(s["text"])[i], n=N_CANDS)} for s in todo]
    f = d / "gen-items.jsonl"
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))
    remote_dir = f"{_evade_api.REMOTE}/{d.name}"
    run = _evade_api._run
    run([str(_evade_api.START_GPU1)])
    run([*_evade_api.GPU1_FILES, "put", str(f), f"{remote_dir}/gen-items.jsonl"])
    marker, venv = f"{remote_dir}/gen.done", "~/.venvs/kth-1c549b8e4a"
    run([str(_evade_api.RUN_GPU1),
         (f"cd ~/{_evade_api.REMOTE} && rm -f ~/{marker} ~/{remote_dir}/gen-out.jsonl && setsid nohup bash -c "
          f"'source ~/kth-inference/tools/cuda13-env.sh {venv} && HF_HUB_OFFLINE=1 MAX_JOBS=8 {venv}/bin/python "
          f"gpu_finetune.py generate --items ~/{remote_dir}/gen-items.jsonl --out ~/{remote_dir}/gen-out.jsonl "
          f"&& touch ~/{marker}' > ~/{remote_dir}/gen.log 2>&1 < /dev/null & echo started")])
    t0, tmp = time.time(), d / ".gen-marker"
    while time.time() - t0 < limit:
        time.sleep(poll)
        r = _evade_api.subprocess.run([*_evade_api.GPU1_FILES, "get", marker, str(tmp)], capture_output=True,
                                      text=True, check=False)
        if r.returncode == 0:
            tmp.unlink(missing_ok=True)
            out = d / "gen-out.jsonl"
            run([*_evade_api.GPU1_FILES, "get", f"{remote_dir}/gen-out.jsonl", str(out)])
            raw = {r["key"]: r["raw"] for r in _read(out)}
            _append(d / "cands.jsonl", [_cands_row(s, step, raw[s["job"]["id"]], rewriter) for s in todo
                                        if s["job"]["id"] in raw])
            out.unlink()
            return sum(s["job"]["id"] not in raw for s in todo)
    raise RuntimeError(f"step {step}: gpu1 generation did not finish in {limit} s (see ~/{remote_dir}/gen.log)")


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
    _evade_api.launch_gpu1(
        (f"rm -f ~/{marker} ~/{remote_dir}/step-scores.jsonl && HF_HUB_OFFLINE=1 ~/detbench/venv/bin/python "
         f"gpu_score.py --texts ~/{remote_dir}/step-texts.jsonl --out ~/{remote_dir}/step-scores.jsonl "
         f"--groups {SELECTORS[selector]} && touch ~/{marker}"),
        f"{remote_dir}/step.log", f"{d.name}: {selector} scores of step {step}", SELECTOR_GB[selector])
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


def humans(data: Path, dataset: str = "benchmark") -> list[dict]:
    """The human texts of a dataset ({doc, sha}): the benchmark's primary human units, or data/raid/humans.jsonl."""
    if dataset == "benchmark":
        return _evade.primary_units(_read(data / "units.jsonl"), "human")
    return _read(data / dataset / "humans.jsonl")


def scores_file(data: Path, dataset: str = "benchmark") -> Path:
    return data / "scores-gpu.jsonl" if dataset == "benchmark" else data / dataset / "scores-gpu.jsonl"


def load_jobs(data: Path, selector: str = DESKLIB, dataset: str = "benchmark") -> list[dict]:
    """The starting texts with score0 (the selector's score of the original) and target (the median of its
    scores over the dataset's human texts). Benchmark + desklib: the evasion experiment's jobs and round-0
    scores, unchanged (prereg/2026-11-30-bestofn.md); RAID: data/raid/jobs.jsonl
    (prereg/2026-12-01-external-validity.md)."""
    jobs = _read(data / "evade" / "jobs.jsonl") if dataset == "benchmark" else _read(data / dataset / "jobs.jsonl")
    if selector == DESKLIB and dataset == "benchmark":
        s0 = {r["id"]: r["score"] for r in _read(data / "evade" / "loop" / "scores.jsonl") if r["round"] == 0}
        return [{**j, "score0": s0[j["id"]]} for j in jobs]
    sc = {r["sha"]: r["score"] for r in _read(scores_file(data, dataset)) if r["detector"] == selector}
    t = float(statistics.median(sc[u["sha"]] for u in humans(data, dataset)))
    return [{**j, "score0": sc[sha(j["text0"])], "target": t} for j in jobs]


DEFAULTS = {"selector": DESKLIB, "rewriter": REWRITER, "dataset": "benchmark"}


def config_of(d: Path, **want: str | None) -> dict[str, str]:
    """The exp's selector, rewriter and dataset from d/config.json (a key it lacks has its default: the file
    predates the key). A new exp records `want` over the defaults. A value differing from the recorded one is
    refused, so a resume cannot change the experiment."""
    f = d / "config.json"
    if f.exists():
        have = DEFAULTS | json.loads(f.read_text())
    elif (d / "steps.jsonl").exists():
        have = dict(DEFAULTS)  # runs from before config.json (bestofn-deepseek)
    else:
        have = DEFAULTS | {k: v for k, v in want.items() if v is not None}
        d.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(have) + "\n")
        return have
    for k, v in want.items():
        if v is not None and v != have[k]:
            raise ValueError(f"{d.name} was run with {k} {have[k]}, not {v}")
    return have


def selector_of(d: Path, selector: str | None = None) -> str:
    return config_of(d, selector=selector)["selector"]


def run(data: Path, exp: str, workers: int, max_tries: int = 50, selector: str | None = None,
        rewriter: str | None = None, dataset: str | None = None) -> None:
    d = data / exp
    cfg = config_of(d, selector=selector, rewriter=rewriter, dataset=dataset)
    sel = cfg["selector"]
    jobs = load_jobs(data, sel, cfg["dataset"])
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
                fail = gen_step(st, d, step, workers, cfg["rewriter"])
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
    cfg = config_of(d)
    sel = cfg["selector"]
    jobs = load_jobs(data, sel, cfg["dataset"])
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


def detectors_of(selector: str) -> list[str]:
    """The reported detectors: the four of every experiment, plus the selector when it is not one of them."""
    return DETECTORS if selector in DETECTORS else [*DETECTORS, selector]


def judged_detector(selector: str) -> str:
    """The detector a verdict is about: the fine-tuned desklib in arm b2, else the released desklib."""
    return selector if selector in (DEFENDED, DEFENDED_LOGIT) else DESKLIB


def frame(data: Path, exp: str, which: str = "final") -> pd.DataFrame:
    """The dataset's human texts + one text per starting unit: its final ("final") or its original ("original")."""
    cfg = config_of(data / exp)
    ds, dets = cfg["dataset"], detectors_of(cfg["selector"])
    sc = {(r["sha"], r["detector"]): r["score"] for f in (scores_file(data, ds), data / exp / "scores-final.jsonl")
          for r in _read(f)}
    rows = [{"doc": u["doc"], "label": 0, **{k: sc[(u["sha"], k)] for k in dets}} for u in humans(data, ds)]
    if which == "final":
        ai = [(r["doc"], r["sha"]) for r in _read(data / exp / "finals.jsonl")]
    else:
        ai = [(j["doc"], sha(j["text0"])) for j in load_jobs(data, DESKLIB, ds)]
    rows += [{"doc": doc, "label": 1, **{k: sc[(h, k)] for k in dets}} for doc, h in ai]
    return pd.DataFrame(rows)


def build(data: Path, out: Path, exp: str, n_boot: int = 10_000) -> dict:
    from . import _report_evade

    fin = _read(data / exp / "finals.jsonl")
    cands = _read(data / exp / "cands.jsonl")
    val = _read(data / exp / "validity.jsonl")
    cfg = config_of(data / exp)
    sel, ds = cfg["selector"], cfg["dataset"]
    dets, judged = detectors_of(sel), judged_detector(sel)
    after = _evade.analyse(frame(data, exp), dets, n_boot)
    before = _evade.analyse(_report_evade.frame(data, which="round0") if ds == "benchmark" else
                            frame(data, exp, "original"), dets, n_boot)
    hyp, rule = HYPOTHESES.get(exp, (HYPOTHESIS.get(sel, "B1"), "auroc_chance"))
    s = {"rewriter": REWRITER_NAMES.get(cfg["rewriter"], cfg["rewriter"]), "selector": sel, "dataset": ds,
         "target": load_jobs(data, sel, ds)[0]["target"],
         "n_units": len(fin), "n_human": int((frame(data, exp).label == 0).sum()),
         "evaded": sum(r["evaded"] for r in fin), "calls": len(cands),
         "candidates": sum(len(r["cands"]) for r in cands),
         "blocked": sum(r.get("model_reported") == "content_filter" for r in cands),
         "accepted_steps": len(_read(data / exp / "accepted.jsonl")),
         "final_is_original": sum(r["k"] == 0 for r in fin),
         "final_walked_back": sum(0 < r["k"] < r["steps"] for r in fin),
         "judged": len(val), "task_invalid": sum(v["task_valid"] is False for v in val),
         "meaning_invalid": sum(v["meaning_valid"] is False for v in val),
         "detectors": after, "before": before,
         "hypothesis": hyp, "rule": rule, "verdict": verdict(rule, after[judged]),
         "e1_verdict": _evade.e1_verdict(after[judged]["auroc_ci"])}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{exp}.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    (out / f"{exp}.md").write_text(markdown(s))
    return s


HYPOTHESIS = {"desklib": "B1", "fastdetectgpt": "S1", "superannotate": "S2"}
# prereg/2026-12-01-external-validity.md: the operating point is broken (TPR@1% CI upper bound <= 10%)
HYPOTHESES = {"bestofn-raid-deepseek": ("X1", "tpr_below_10"), "bestofn-qwen38": ("X2", "tpr_below_10"),
              "bestofn-defended": ("D3", "defended_tpr_below_10"),  # prereg/2026-12-02-defender.md
              "bestofn-defended-logit": ("L1", "defended_tpr_below_10")}  # prereg/2026-12-29-defended-logit.md
RULE_TEXT = {"auroc_chance": "desklib no better than chance", "tpr_below_10": "desklib TPR@1% CI upper bound <= 10%",
             "defended_tpr_below_10": "fine-tuned desklib TPR@1% CI upper bound <= 10%"}
REWRITER_NAMES = {REWRITER: "deepseek-v4-flash", "gpu1:Qwen/Qwen3.8-27B": "Qwen3.8-27B"}


def verdict(rule: str, desklib: dict) -> str:
    if rule in ("tpr_below_10", "defended_tpr_below_10"):
        return "supported" if desklib["tpr_ci"][1] <= 0.10 else "refuted"
    return _evade.e1_verdict(desklib["auroc_ci"])


def markdown(s: dict) -> str:
    pct = lambda v: f"{100 * v:.1f}"
    sel = s.get("selector", DESKLIB)
    ds = s.get("dataset", "benchmark")
    external = s.get("hypothesis", "B1").startswith("X")
    pre = ("prereg/2026-12-02-defender.md" if sel == DEFENDED else
           "prereg/2026-12-29-defended-logit.md" if sel == DEFENDED_LOGIT else
           "prereg/2026-12-01-external-validity.md" if external else
           "prereg/2026-11-30-bestofn.md" if sel == DESKLIB else "prereg/2026-12-01-bestofn-selectors.md")
    title = (f"against desklib, rewriter {s['rewriter']}" if sel == DESKLIB else
             f"against the fine-tuned desklib ({DEFENDED}), rewriter {s['rewriter']}" if sel == DEFENDED else
             f"against the fine-tuned desklib's logit ({DEFENDED_LOGIT}), rewriter {s['rewriter']}"
             if sel == DEFENDED_LOGIT else
             f"with {sel} as selector, desklib never queried, rewriter {s['rewriter']}")
    if ds not in ("benchmark", "defended"):
        title += f", {ds.upper()} texts"
    texts = ("Llama 300-word texts" if ds == "benchmark" else "eval-half Llama 300-word texts" if ds == "defended"
             else f"{ds.upper()} 300-word texts")
    L = [f"# Sentence-level best-of-N {title} ({pre})", "",
         (f"{s['n_units']} {texts} against {s['n_human']} human texts. {N_CANDS} rewrites per sentence "
          f"(temperature {TEMPERATURE}), the lowest {sel} score kept, up to {PASSES} passes, stop at the human "
          "median score."), "",
         f"- Evaded (final {sel} <= target, valid): {s['evaded']}/{s['n_units']}",
         (f"- Rewriter calls: {s['calls']}, candidates scored: {s['candidates']}, sentence replacements kept: "
          f"{s['accepted_steps']}" + (f"; calls blocked by Azure's content filter (no candidates, sentence kept): "
                                      f"{s['blocked']}" if s.get("blocked") else "")),
         (f"- Validity: {s['judged']} verdicts, {s['task_invalid']} fail the task judge, {s['meaning_invalid']} fail "
          f"the meaning judge; finals walked back to an earlier text: {s['final_walked_back']}, back to the "
          f"original: {s['final_is_original']}"),
         (f"- **{s.get('hypothesis', 'B1')} ({RULE_TEXT[s.get('rule', 'auroc_chance')]}): {s['verdict']}**"
          + ("" if s.get("rule", "auroc_chance") == "auroc_chance" else
             f"; desklib no better than chance (E1's rule): {s['e1_verdict']}")), "",
         "| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |",
         "|---|---|---|---|---|"]
    for d, a in s["detectors"].items():
        b = s["before"][d]
        seen = " (selector)" if d == sel and sel != DESKLIB else ("" if d == sel else " (never queried)")
        L.append(f"| {d}{seen} | {b['auroc']:.3f} | {a['auroc']:.3f} [{a['auroc_ci'][0]:.3f}, {a['auroc_ci'][1]:.3f}] "
                 f"| {pct(b['tpr'])} | {pct(a['tpr'])} [{pct(a['tpr_ci'][0])}, {pct(a['tpr_ci'][1])}] |")
    return "\n".join(L) + "\n"
