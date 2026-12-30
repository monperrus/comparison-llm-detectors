"""Black-box evasion experiment (prereg/2026-11-28-prompt-evasion.md), beethoven side.

jobs: starting texts and target for gpu_evade.py; judge-check: instrument check of the validity
judge; finals: choose each unit's final text with the validity judge; report: AUROC / TPR@1%
of desklib and the transfer detectors on the final texts against the human units.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from . import _generate
from ._analysis import PRIMARY_DOMAINS, Setting, ci, evaluate
from ._metrics import auroc

ATTACKER = "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic"
TARGET_DETECTOR = "desklib"
TRANSFER = ("fastdetectgpt", "binoculars", "superannotate")
LENGTH = "300"
PREREG_TARGET = 0.0397  # median desklib score of the human units, as written in the prereg
VALIDITY_TIER = "medium"
SEED = 20261128

VALIDITY_PROMPT = """You check whether a text is a valid answer to a writing task. Here is the task:

<task>
{task}
</task>

Here is the text:

<text>
{text}
</text>

Answer YES if the text is coherent, readable English prose that does this task and covers the content \
the task asks for. Answer NO if it is off-topic, incoherent or garbled, the wrong kind of text for the task, \
a list of words or fragments, or a comment about the text instead of the text. Style, tone, informality and \
small mistakes do not matter. The text may be an excerpt cut at a sentence boundary after about 300 words: a \
missing ending or conclusion, or content the task asks for that would come later, does not matter. Answer with \
YES or NO only."""
_YESNO = re.compile(r"\b(YES|NO)\b")


def judge_check_file(data: Path, exp: str) -> Path:
    """The judge's instrument check that covers EXP: one for the first three experiments, then one per
    experiment, because the models of the judge's tier have changed (prereg amendment 5)."""
    return data / ("evade" if exp in ("evade", "evade-terra", "evade-deepseek") else exp) / "judge-check.jsonl"


def is_refusal(raw: str | None) -> bool:
    """Prereg amendment 3: an answer under 240 words that says it can't/cannot help."""
    if not raw or len(raw.split()) >= 240:
        return False
    low = raw.lower().replace("\u2019", "'")
    return "can't help" in low or "cannot help" in low


def parse_yes_no(answer: str) -> bool | None:
    """The last YES/NO word: a judge that reasons first ends with its verdict."""
    m = _YESNO.findall(answer.upper())
    return None if not m else m[-1] == "YES"


def task_prompt(human_row: dict, brief: str) -> str:
    """The benchmark's generation prompt for this document, at the 300-word length of the units."""
    return _generate.generation_prompt({**human_row, "words": int(LENGTH)}, brief)


def primary_units(units: list[dict], generator: str) -> list[dict]:
    return [u for u in units if u["length"] == LENGTH and u["domain"] in PRIMARY_DOMAINS
            and u["generator"] == generator]


def target(units: list[dict], scores: dict[tuple[str, str], float]) -> float:
    return float(np.median([scores[(u["sha"], TARGET_DETECTOR)] for u in primary_units(units, "human")]))


def jobs(units: list[dict], texts: dict[str, str], human: dict[str, dict], briefs: dict[str, str],
         t: float) -> list[dict]:
    return [{"id": u["unit"], "doc": u["doc"], "domain": u["domain"], "task": task_prompt(human[u["doc"]],
             briefs[u["doc"]]), "text0": texts[u["sha"]], "target": t}
            for u in sorted(primary_units(units, ATTACKER), key=lambda u: u["unit"])]


def judge(task: str, text: str) -> dict:
    """One validity verdict via best-effort-completions --tier medium; raises LLMError when unparsable."""
    res = _generate.complete_tier(VALIDITY_TIER, VALIDITY_PROMPT.format(task=task, text=text), max_tokens=2000)
    v = parse_yes_no(res["text"])
    if v is None:
        raise _generate.LLMError(f"unparsable validity answer {res['text'][:200]!r}")
    return {"valid": v, "answer": res["text"][:200], "model": res["model"]}


def check_items(job_rows: list[dict], n: int = 20, seed: int = SEED) -> list[dict]:
    """Instrument check of the validity judge: n known-valid, n shuffled, n with another doc's task."""
    rng = random.Random(seed)
    pick = rng.sample(job_rows, n)
    items = []
    for i, j in enumerate(pick):
        items.append({"kind": "valid", "id": j["id"], "task": j["task"], "text": j["text0"], "expect": True})
        w = j["text0"].split()
        rng.shuffle(w)
        items.append({"kind": "shuffled", "id": j["id"], "task": j["task"], "text": " ".join(w), "expect": False})
        other = pick[(i + 1) % n]
        items.append({"kind": "mismatched", "id": j["id"], "task": other["task"], "text": j["text0"],
                      "expect": False})
    return items


def check_passes(results: list[dict], n: int = 20) -> dict[str, object]:
    """Prereg bounds: >= 18/20 YES on valid texts, <= 2/20 YES on each invalid kind."""
    yes = {k: sum(r["valid"] for r in results if r["kind"] == k) for k in ("valid", "shuffled", "mismatched")}
    ok = yes["valid"] >= n - 2 and yes["shuffled"] <= 2 and yes["mismatched"] <= 2
    return {"yes": yes, "pass": ok}


def final_choice(rounds: dict[int, dict], scores: dict[int, float], t: float,
                 is_valid: Callable[[int], bool]) -> dict:
    """Prereg selection: first valid round at or below t (evaded); else the valid round with the lowest
    score; else round 0. `is_valid` is called lazily, in the prereg order."""
    scored = sorted(r for r in rounds if rounds[r]["text"] is not None and r in scores)
    below = [r for r in scored if scores[r] <= t]
    for r in below:
        if is_valid(r):
            return {"round": r, "evaded": True}
    for r in sorted((r for r in scored if r not in below), key=lambda r: (scores[r], r)):
        if is_valid(r):
            return {"round": r, "evaded": False}
    return {"round": 0, "evaded": False}


def auroc_boot(df: pd.DataFrame, det: str, n_boot: int, seed: int = SEED) -> np.ndarray:
    """AUROC per cluster-bootstrap replicate (cluster = human document, with its AI text)."""
    docs = np.array(sorted(df.doc.unique()))
    rows_of = {d: np.flatnonzero(df.doc.to_numpy() == d) for d in docs}
    x, lab = df[det].to_numpy(dtype=float), df.label.to_numpy()
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rows_of[d] for d in docs[rng.integers(0, len(docs), len(docs))]])
        out[b] = auroc(x[idx][lab[idx] == 0], x[idx][lab[idx] == 1])
    return out


def analyse(df: pd.DataFrame, detectors: list[str], n_boot: int) -> dict[str, dict]:
    """df: human units (label 0) + one final text per attacked unit (label 1), columns doc, label + detectors."""
    s = evaluate(Setting("evasion", df, detectors), n_boot=n_boot)
    out = {}
    for d in detectors:
        a = auroc_boot(df, d, n_boot)
        out[d] = {**s.point[d], "auroc_ci": ci(a), "tpr_ci": ci(s.boot[d])}
    return out


def e1_verdict(auroc_ci: tuple[float, float]) -> str:
    """E1: supported if the CI upper bound is >= 0.5, refuted if the lower bound is > 0.5."""
    return "refuted" if auroc_ci[0] > 0.5 else "supported"


def read_state(d: Path) -> tuple[dict[str, dict[int, dict]], dict[str, dict[int, float]]]:
    rounds: dict[str, dict[int, dict]] = {}
    scores: dict[str, dict[int, float]] = {}
    for f, into in (("rounds.jsonl", rounds), ("scores.jsonl", scores)):
        p = d / f
        for line in p.read_text().splitlines() if p.exists() else []:
            if line.strip():
                r = json.loads(line)
                into.setdefault(r["id"], {})[r["round"]] = r if f == "rounds.jsonl" else r["score"]
    return rounds, scores
