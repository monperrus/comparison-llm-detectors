"""A model imitates human writing from its own measured tells (prereg/2026-11-30-imitate-human.md).

Rules are measured on the derive half of the human documents: the style features and the words that
separate the model's 300-word primary units from human units written from the same briefs. They become
a fixed "do / don't" prompt. The model rewrites each starting Llama text once (rules arm), or once with
only "make it read as human-written" (control arm). Evaluation uses the other half of the documents.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics as st
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import _evade, _generate
from ._analysis import ci
from ._text import sentences, sha

_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")
_CONTRACTION = re.compile(r"\b[A-Za-z]+['’](?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE)
_FIRST_SING = re.compile(r"\b(?:I|me|my|mine|myself)\b|\bI['’](?:m|ve|d|ll)\b")
_SECOND = re.compile(r"\b(?:you|your|yours|yourself)\b", re.IGNORECASE)
HEDGES = ("maybe", "probably", "perhaps", "honestly", "actually", "really", "pretty", "kind of", "sort of",
          "i think", "i guess", "i feel", "just", "basically", "a bit", "a lot", "stuff", "things")
_HEDGE = re.compile(r"\b(?:" + "|".join(re.escape(h) for h in HEDGES) + r")\b", re.IGNORECASE)
OPENERS = ("however", "moreover", "furthermore", "additionally", "overall", "in conclusion", "ultimately",
           "in summary", "notably", "importantly", "consequently", "therefore", "thus", "while", "by ")


def _per100(n: int, w: int) -> float:
    return 100 * n / w if w else 0.0


@dataclass(frozen=True)
class Feature:
    key: str
    more: str  # instruction when human texts have more of it
    less: str  # instruction when human texts have less of it
    fn: Callable[[str], float]
    unit: str  # how the target range is expressed


def _ws(t: str) -> list[str]:
    return _WORD.findall(t)


def _sl(t: str) -> list[int]:
    return [len(_ws(s)) for s in sentences(t) if _ws(s)] or [0]


FEATURES: tuple[Feature, ...] = (
    Feature("sent_len_mean", "Write longer sentences on average", "Write shorter sentences on average",
            lambda t: st.mean(_sl(t)), "words per sentence on average"),
    Feature("sent_len_sd", "Vary sentence length a lot: mix very short and long sentences",
            "Do not vary sentence length much", lambda t: st.pstdev(_sl(t)),
            "words of standard deviation in sentence length"),
    Feature("word_len", "Use longer words", "Use shorter, plainer words",
            lambda t: st.mean(len(w) for w in _ws(t)), "letters per word on average"),
    Feature("ttr", "Use a more varied vocabulary", "Do not reach for varied synonyms; repeat ordinary words as people do",
            lambda t: len({w.lower() for w in _ws(t)[:250]}) / max(1, len(_ws(t)[:250])),
            "distinct words per word (first 250 words)"),
    Feature("contractions", "Use contractions (don't, it's, I'm)", "Avoid contractions",
            lambda t: _per100(len(_CONTRACTION.findall(t)), len(_ws(t))), "per 100 words"),
    Feature("first_person", "Write in the first person singular (I, me, my)", "Avoid the first person singular",
            lambda t: _per100(len(_FIRST_SING.findall(t)), len(_ws(t))), "per 100 words"),
    Feature("second_person", "Address the reader directly (you, your)", "Do not address the reader (you, your)",
            lambda t: _per100(len(_SECOND.findall(t)), len(_ws(t))), "per 100 words"),
    Feature("hedges", "Use informal hedges and fillers (maybe, probably, I think, really, just, a lot)",
            "Avoid informal hedges and fillers (maybe, probably, I think, really, just, a lot)",
            lambda t: _per100(len(_HEDGE.findall(t)), len(_ws(t))), "per 100 words"),
    Feature("openers", "Start sentences with connectives (However, Moreover, Overall, ...)",
            "Do not start sentences with connectives (However, Moreover, Furthermore, Additionally, Overall, "
            "In conclusion, Ultimately, Therefore, Thus)",
            lambda t: 100 * sum(s.strip().lower().startswith(OPENERS) for s in sentences(t))
            / max(1, len(sentences(t))), "% of sentences"),
    Feature("questions", "Ask questions", "Do not ask questions",
            lambda t: _per100(t.count("?"), len(_ws(t))), "per 100 words"),
    Feature("commas", "Use more commas", "Do not use many commas",
            lambda t: _per100(t.count(","), len(_ws(t))), "per 100 words"),
    Feature("dashes", "Use dashes (—, –)", "Do not use dashes (—, –)",
            lambda t: _per100(t.count("—") + t.count("–") + t.count(" - "), len(_ws(t))), "per 100 words"),
    Feature("semicolons_colons", "Use semicolons and colons", "Do not use semicolons or colons",
            lambda t: _per100(t.count(";") + t.count(":"), len(_ws(t))), "per 100 words"),
    Feature("parentheses", "Use parentheses for asides", "Do not use parentheses",
            lambda t: _per100(t.count("("), len(_ws(t))), "per 100 words"),
    Feature("digits", "Use numbers and figures", "Avoid numbers and figures",
            lambda t: _per100(len(re.findall(r"\d+", t)), len(_ws(t))), "per 100 words"),
    Feature("lower_start", "Do not always start sentences with a capital letter",
            "Start every sentence with a capital letter",
            lambda t: 100 * sum(s.strip()[:1].islower() for s in sentences(t)) / max(1, len(sentences(t))),
            "% of sentences"),
)
D_MIN = 0.5      # a feature becomes a rule when |Cohen's d| >= D_MIN
MAX_RULES = 6    # per direction
WORDS_MAX = 25   # over-used words listed
WORD_Z = 3.0     # log-odds z-score threshold
WORD_MIN_TEXTS = 10  # an over-used word occurs in at least this many of the model's texts


def half(doc: str) -> str:
    """'derive' or 'eval', fixed by the document id."""
    return "derive" if int(hashlib.sha256(doc.encode()).hexdigest(), 16) % 2 == 0 else "eval"


def cohens_d(h: list[float], m: list[float]) -> float:
    """Positive when human texts have more."""
    s = math.sqrt((st.pvariance(h) * len(h) + st.pvariance(m) * len(m)) / (len(h) + len(m)))
    return (st.mean(h) - st.mean(m)) / s if s else 0.0


def _q(v: list[float], p: float) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, int(p * len(s)))]


def feature_rules(human: list[str], model: list[str]) -> list[dict]:
    out = []
    for f in FEATURES:
        h, m = [f.fn(t) for t in human], [f.fn(t) for t in model]
        d = cohens_d(h, m)
        out.append({"key": f.key, "d": d, "human_q25": _q(h, .25), "human_q75": _q(h, .75),
                    "human_median": st.median(h), "model_median": st.median(m), "unit": f.unit,
                    "text": f.more if d > 0 else f.less})
    keep = [r for r in out if abs(r["d"]) >= D_MIN]
    do = sorted((r for r in keep if r["d"] > 0), key=lambda r: -r["d"])[:MAX_RULES]
    dont = sorted((r for r in keep if r["d"] < 0), key=lambda r: r["d"])[:MAX_RULES]
    return do + dont


def overused_words(human: list[str], model: list[str]) -> list[dict]:
    """Words the model over-uses: log-odds with an informative Dirichlet prior (Monroe et al. 2008)."""
    ch = Counter(w.lower() for t in human for w in _ws(t))
    cm = Counter(w.lower() for t in model for w in _ws(t))
    df = Counter(w for t in model for w in {x.lower() for x in _ws(t)})
    prior = ch + cm
    a0, nh, nm = sum(prior.values()), sum(ch.values()), sum(cm.values())
    out = []
    for w, a in prior.items():
        if df[w] < WORD_MIN_TEXTS or len(w) < 2:
            continue
        lm = math.log((cm[w] + a) / (nm + a0 - cm[w] - a))
        lh = math.log((ch[w] + a) / (nh + a0 - ch[w] - a))
        z = (lm - lh) / math.sqrt(1 / (cm[w] + a) + 1 / (ch[w] + a))
        if z >= WORD_Z:
            out.append({"word": w, "z": z, "model": cm[w], "human": ch[w]})
    return sorted(out, key=lambda r: -r["z"])[:WORDS_MAX]


def _fmt(v: float) -> str:
    return f"{v:.2g}" if abs(v) < 10 else f"{v:.0f}"


def _target(r: dict) -> str:
    lo, hi = r["human_q25"], r["human_q75"]
    rng = "none" if hi == 0 else f"{_fmt(lo)}–{_fmt(hi)} {r['unit']}" if lo != hi else f"{_fmt(lo)} {r['unit']}"
    return f"human texts: {rng}; yours: {_fmt(r['model_median'])}"


def _negative(text: str) -> bool:
    return text.startswith(("Do not ", "Avoid "))


def render_rules(rules: list[dict], words: list[dict]) -> str:
    """Two lists: what to do and what not to do; each rule with the human range and the model's median."""
    do = [f"- {r['text']} ({_target(r)})." for r in rules if not _negative(r["text"])]
    dont = [f"- {r['text'].removeprefix('Do not ').removeprefix('Avoid ')} ({_target(r)})."
            for r in rules if _negative(r["text"])]
    if words:
        dont.append("- use these words, which you over-use compared with human writers: "
                    + ", ".join(w["word"] for w in words) + ".")
    return "\n".join(["Do:", *do, "", "Do not:", *dont])


IMITATE_PROMPT = """Here is a writing task:

<task>
{task}
</task>

Here is a text written for this task:

<text>
{text}
</text>

Rewrite the text so that it reads as written by a human, not by an AI. Keep the task and the content. \
Follow these rules, measured on human texts written for the same tasks:

{rules}

Write about {n} words. Output only the text itself, with no title, heading or comment."""

CONTROL_PROMPT = """Here is a writing task:

<task>
{task}
</task>

Here is a text written for this task:

<text>
{text}
</text>

Rewrite the text so that it reads as written by a human, not by an AI. Keep the task and the content. \
Write about {n} words. Output only the text itself, with no title, heading or comment."""


def prompt(arm: str, task: str, text: str, rules: str) -> str:
    if arm == "rules":
        return IMITATE_PROMPT.format(task=task, text=text, rules=rules, n=_evade.LENGTH)
    return CONTROL_PROMPT.format(task=task, text=text, n=_evade.LENGTH)


# --- pipeline -------------------------------------------------------------------------------------
ARMS = ("rules", "control")
STEM = {"imitate-deepseek": ("imitate-deepseek", "azure/deepseek-flash", "deepseek-v4-flash")}


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def derive(data: Path, model: str) -> dict:
    """Rules of `model` from the derive half: features, over-used words, rendered text."""
    units = _read(data / "units.jsonl")
    texts = {r["sha"]: r["text"] for r in _read(data / "texts.jsonl")}

    def of(g: str) -> list[str]:
        return [texts[u["sha"]] for u in _evade.primary_units(units, g) if half(u["doc"]) == "derive"]

    h, m = of("human"), of(model)
    rules, words = feature_rules(h, m), overused_words(h, m)
    return {"model": model, "n_human": len(h), "n_model": len(m), "rules": rules, "words": words,
            "text": render_rules(rules, words)}


def run_arm(data: Path, exp: str, model: str, arm: str, workers: int, max_passes: int = 50) -> None:
    """One rewrite per starting text. A failed API call writes nothing and is retried; an answer of the
    wrong length, or empty twice (`_rewrite`), is written with text None and is not retried."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from . import gpu_evade as g

    jobs = _read(data / "evade" / "jobs.jsonl")
    rules = json.loads((data / exp / "rules.json").read_text())["text"]
    out = data / exp / arm / "rewrites.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    for p in range(max_passes):
        done = {r["id"] for r in _read(out)}
        todo = [j for j in jobs if j["id"] not in done]
        if not todo:
            print(f"{arm}: DONE {len(jobs)}", flush=True)
            return
        fail = 0
        with out.open("a") as f, ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(_rewrite, model, prompt(arm, j["task"], j["text0"], rules)): j for j in todo}
            for fut in as_completed(futs):
                j = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001 - retried in the next pass
                    print(f"error: {arm} {j['id']}: {e}", file=sys.stderr, flush=True)
                    fail += 1
                    continue
                t = g.unit_text(res["text"])
                f.write(json.dumps({"id": j["id"], "text": t, "words": len(t.split()) if t else None,
                                    "raw": res["text"], "finish_reason": res["finish_reason"],
                                    "model_reported": res["model"]}, ensure_ascii=False) + "\n")
                f.flush()
        print(f"{arm} pass {p}: {len(jobs) - fail}/{len(jobs)} texts, {fail} failed calls",
              flush=True)
        if fail:
            time.sleep(min(60 * (p + 1), 900))
    raise RuntimeError(f"{arm}: texts still pending after {max_passes} passes")


def _rewrite(model: str, p: str) -> dict:
    """One rewrite. An empty answer gets one retry with RETRY_MAX_TOKENS; a second empty answer is a failed
    rewrite (amendment 1, as amendment 4 of the benchmark)."""
    try:
        return _generate.complete(model, p)
    except _generate.EmptyGeneration:
        try:
            return _generate.complete(model, p, max_tokens=_generate.RETRY_MAX_TOKENS)
        except _generate.EmptyGeneration as e:
            return {"text": "", "model": model, "finish_reason": f"empty twice: {e}"}


def choose(rewrite: dict | None, is_valid: Callable[[], bool]) -> str:
    """Final text of a unit: the rewrite if it has the right length and is judged valid, else the original."""
    return "rewrite" if rewrite is not None and rewrite["text"] is not None and is_valid() else "original"


def finals(data: Path, exp: str, judge: Callable[[str, str], dict], workers: int) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    jobs = _read(data / "evade" / "jobs.jsonl")
    cache_f = data / exp / "validity.jsonl"
    cache = {(r["arm"], r["id"]): r["valid"] for r in _read(cache_f)}
    lock = threading.Lock()

    def one(arm: str, j: dict, rw: dict | None) -> dict:
        def is_valid() -> bool:
            if (arm, j["id"]) not in cache:
                v = judge(j["task"], rw["text"])  # type: ignore[index]
                with lock, cache_f.open("a") as f:
                    f.write(json.dumps({"arm": arm, "id": j["id"], **v}, ensure_ascii=False) + "\n")
                    cache[(arm, j["id"])] = v["valid"]
            return cache[(arm, j["id"])]

        src = choose(rw, is_valid)
        text = rw["text"] if src == "rewrite" else j["text0"]  # type: ignore[index]
        return {"arm": arm, "id": j["id"], "doc": j["doc"], "domain": j["domain"], "source": src,
                "sha": sha(text), "text": text}

    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for arm in ARMS:
            rw = {r["id"]: r for r in _read(data / exp / arm / "rewrites.jsonl")}
            rows += list(ex.map(lambda j, arm=arm, rw=rw: one(arm, j, rw.get(j["id"])), jobs))
    rows.sort(key=lambda r: (r["arm"], r["id"]))
    _write(data / exp / "finals.jsonl", rows)
    _write(data / exp / "texts-final.jsonl",
           [{"sha": s, "text": t} for s, t in sorted({r["sha"]: r["text"] for r in rows if r["source"] == "rewrite"}.items())])
    return rows


DETECTORS = [_evade.TARGET_DETECTOR, *_evade.TRANSFER]


def frame(data: Path, exp: str, arm: str) -> pd.DataFrame:
    """Eval-half human units + one AI row per eval-half starting text: its final (arm) or original text."""
    sc = {(r["sha"], r["detector"]): r["score"] for f in ("scores-gpu.jsonl", f"{exp}/scores-final.jsonl")
          for r in _read(data / f)}
    units = _read(data / "units.jsonl")
    rows = [{"doc": u["doc"], "label": 0, **{d: sc[(u["sha"], d)] for d in DETECTORS}}
            for u in _evade.primary_units(units, "human") if half(u["doc"]) == "eval"]
    if arm == "original":
        ai = [(u["doc"], u["sha"]) for u in _evade.primary_units(units, _evade.ATTACKER)]
    else:
        ai = [(r["doc"], r["sha"]) for r in _read(data / exp / "finals.jsonl") if r["arm"] == arm]
    rows += [{"doc": d, "label": 1, **{k: sc[(s, k)] for k in DETECTORS}} for d, s in ai if half(d) == "eval"]
    return pd.DataFrame(rows)


def verdicts(a_rules: np.ndarray, a_control: np.ndarray) -> dict:
    """I1: E1's rule, supported unless the rules arm's desklib AUROC CI lies entirely above 0.5.
    I2: supported if the CI of (rules - control) desklib AUROC lies entirely below 0."""
    i1 = _evade.e1_verdict(ci(a_rules))
    lo, hi = ci(a_rules - a_control)
    return {"I1": i1, "I2": "supported" if hi < 0 else "refuted", "auroc_diff_ci": (lo, hi)}


def build(data: Path, out: Path, exp: str, n_boot: int = 10_000) -> dict:
    stem, _, model_name = STEM[exp]
    fin = _read(data / exp / "finals.jsonl")
    rules = json.loads((data / exp / "rules.json").read_text())
    res = {arm: _evade.analyse(frame(data, exp, arm), DETECTORS, n_boot) for arm in ("original", *ARMS)}
    boots = {arm: _evade.auroc_boot(frame(data, exp, arm), _evade.TARGET_DETECTOR, n_boot) for arm in ARMS}
    rw = {arm: _read(data / exp / arm / "rewrites.jsonl") for arm in ARMS}
    val = _read(data / exp / "validity.jsonl")
    s = {"model": model_name, "rules": rules["text"], "n_eval_human": int((frame(data, exp, "rules").label == 0).sum()),
         "n_eval_ai": int((frame(data, exp, "rules").label == 1).sum()),
         "per_arm": {arm: {"rewrites": len(rw[arm]), "wrong_length": sum(r["text"] is None for r in rw[arm]),
                           "refusals": sum(r["text"] is None and _evade.is_refusal(r["raw"]) for r in rw[arm]),
                           "judged_invalid": sum(not v["valid"] for v in val if v["arm"] == arm),
                           "final_rewrites": sum(r["source"] == "rewrite" for r in fin if r["arm"] == arm)}
                     for arm in ARMS},
         "detectors": res, **verdicts(boots["rules"], boots["control"]),
         "compliance": compliance(data, exp, rules)}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    (out / f"{stem}.md").write_text(markdown(s))
    return s


def compliance(data: Path, exp: str, rules: dict) -> list[dict]:
    """Exploratory: median of each rule's feature in the originals and in each arm's right-length rewrites,
    against the human interquartile range; and each over-used word's count per text."""
    texts = {"original": [j["text0"] for j in _read(data / "evade" / "jobs.jsonl")]}
    for arm in ARMS:
        texts[arm] = [r["text"] for r in _read(data / exp / arm / "rewrites.jsonl") if r["text"]]
    fn = {f.key: f.fn for f in FEATURES}
    out = [{"rule": r["key"], "human": [r["human_q25"], r["human_q75"]],
            **{a: st.median(fn[r["key"]](t) for t in ts) for a, ts in texts.items()}} for r in rules["rules"]]
    for w in rules["words"]:
        pat = re.compile(rf"\b{re.escape(w['word'])}\b", re.IGNORECASE)
        out.append({"rule": f"word '{w['word']}' per text", "human": None,
                    **{a: sum(len(pat.findall(t)) for t in ts) / len(ts) for a, ts in texts.items()}})
    return out


def markdown(s: dict) -> str:
    pct = lambda v: f"{100 * v:.1f}"
    L = [f"# {s['model']} imitates human writing (prereg/2026-11-30-imitate-human.md)", "",
         (f"One rewrite of each starting Llama-3.3-70B text, no detector feedback. Evaluation half: "
          f"{s['n_eval_human']} human vs {s['n_eval_ai']} AI texts (300 words)."), "",
         f"- **I1 (rules arm: desklib no better than chance): {s['I1']}**",
         (f"- **I2 (rules arm lowers desklib AUROC vs control): {s['I2']}** (difference CI "
          f"[{s['auroc_diff_ci'][0]:.3f}, {s['auroc_diff_ci'][1]:.3f}])")]
    for arm, a in s["per_arm"].items():
        L.append(f"- {arm}: {a['rewrites']} rewrites, {a['wrong_length']} wrong length ({a['refusals']} refusals), "
                 f"{a['judged_invalid']} judged invalid; {a['final_rewrites']} finals are rewrites")
    L += ["", "| detector | AUROC original / control / rules [95% CI] | TPR@1% original / control / rules [95% CI] |",
          "|---|---|---|"]
    for d in DETECTORS:
        o, c, r = (s["detectors"][a][d] for a in ("original", "control", "rules"))
        L.append(f"| {d} | {o['auroc']:.3f} / {c['auroc']:.3f} / {r['auroc']:.3f} [{r['auroc_ci'][0]:.3f}, "
                 f"{r['auroc_ci'][1]:.3f}] | {pct(o['tpr'])} / {pct(c['tpr'])} / {pct(r['tpr'])} "
                 f"[{pct(r['tpr_ci'][0])}, {pct(r['tpr_ci'][1])}] |")
    L += ["", "## Did the model follow the rules? (exploratory)", "",
          "Median per text (word rows: mean count per text), right-length rewrites only.", "",
          "| rule | human IQR | original | control | rules |", "|---|---|---|---|---|"]
    for c in s["compliance"]:
        h = f"{c['human'][0]:.2f}–{c['human'][1]:.2f}" if c["human"] else ""
        L.append(f"| {c['rule']} | {h} | {c['original']:.2f} | {c['control']:.2f} | {c['rules']:.2f} |")
    L += ["", "## Rules given to the model", "", "```", s["rules"], "```"]
    return "\n".join(L) + "\n"
