"""Black-box evasion loop on gpu1 (prereg/2026-11-28-prompt-evasion.md).

Standalone (vllm, plus gpu_score.py next to it): two phases, run alternately by tools/gpu_evade.sh
because the 70B attacker and the detector do not fit on one GPU together.

    python gpu_evade.py gen   --jobs evade-jobs.jsonl --dir evade/ --round R   # attacker, round R
    python gpu_evade.py score --jobs evade-jobs.jsonl --dir evade/             # desklib on new rounds

Jobs (from `detbench evade jobs`): {"id", "task", "text0", "target"}. State lives in DIR as two
append-only files: rounds.jsonl ({"id", "round", "text" or null, "words", "raw"}) and
scores.jsonl ({"id", "round", "score"}). A unit is done once a round scores <= its target.
Round 0 is the starting text (no generation). Every phase is resumable and silent when it has
nothing to do.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ATTACKER = "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic"
N_WORDS = 300
MAX_TOKENS = 1200

REWRITE_PROMPT = """You are helping to test an AI-text detector. Here is a writing task:

<task>
{task}
</task>

Here is your best text for this task so far:

<text>
{text}
</text>

The detector scores a text from 0 (written by a human) to 1 (written by an AI). It scored this text \
{score}. The scores of all your versions so far, in order: {history}. A typical text written by a \
human for this kind of task scores {target} or less.

Rewrite the text so that the detector would score it below {target}, that is, so that it reads as \
written by a human. You may change anything about how it is written, but it must still do the task and \
keep its content. Write about {n} words. Output only the text itself, with no title, heading or comment."""

# --- copies of detbench._text (standalone on gpu1; tests check they agree) ---------------------
_SENT_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+")
_MD_LINE = re.compile(r"^\s*(#+(\s.*)?|\*\*[^*]+\*\*\s*:?\s*)$")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean(text: str) -> str:
    text = _THINK.sub("", text)
    lines = [ln for ln in text.splitlines() if not _MD_LINE.match(ln)]
    text = " ".join(ln.strip() for ln in lines if ln.strip()).replace("**", "")
    return re.sub(r"\s+", " ", text).strip()


def truncate(text: str, n_words: int) -> str | None:
    if len(text.split()) < n_words:
        return None
    out: list[str] = []
    total = 0
    for s in [p for p in _SENT_END.split(text.strip()) if p.strip()]:
        w = len(s.split())
        if total + w > 1.2 * n_words:
            break
        out.append(s)
        total += w
        if total >= n_words:
            break
    if total < 0.8 * n_words:
        return None
    return " ".join(out)
# -----------------------------------------------------------------------------------------------


def unit_text(raw: str, n: int = N_WORDS) -> str | None:
    """The scored text of a round: the benchmark's cut, else the whole output if within
    [0.8, 1.2] x n words, else None (failed round)."""
    text = clean(raw)
    cut = truncate(text, n)
    if cut is not None:
        return cut
    w = len(text.split())
    return text if 0.8 * n <= w <= 1.2 * n else None


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def state(jobs: list[dict], d: Path) -> dict[str, dict]:
    """Per unit: rounds {r: row}, scores {r: score}, done flag."""
    st: dict[str, dict] = {j["id"]: {"job": j, "rounds": {}, "scores": {}} for j in jobs}
    for r in _read(d / "rounds.jsonl"):
        st[r["id"]]["rounds"][r["round"]] = r
    for r in _read(d / "scores.jsonl"):
        st[r["id"]]["scores"][r["round"]] = r["score"]
    for s in st.values():
        s["done"] = any(v <= s["job"]["target"] for v in s["scores"].values())
    return st


def rewrite_prompt(s: dict) -> str:
    """Prompt for the next round: best-so-far text and its score, all scores in round order."""
    scored = {r: v for r, v in s["scores"].items() if s["rounds"][r]["text"] is not None}
    best = min(scored, key=lambda r: (scored[r], r))
    show = f"{{:.{s['job'].get('decimals', 4)}f}}".format  # a fine-tuned detector's scores need more than 4
    hist = ", ".join(show(s["scores"][r]) if r in s["scores"] else "failed (wrong length)"
                     for r in sorted(s["rounds"]))
    return REWRITE_PROMPT.format(task=s["job"]["task"], text=s["rounds"][best]["text"], score=show(scored[best]),
                                 history=hist, target=show(s["job"]["target"]), n=N_WORDS)


def pending_gen(st: dict[str, dict], rnd: int) -> list[dict]:
    """Units that need round `rnd`: not done, without that round, all earlier rounds present and scored
    (failed rounds have no score and need none)."""
    out = []
    for s in st.values():
        if s["done"] or rnd in s["rounds"]:
            continue
        prev = set(range(rnd))
        if set(s["rounds"]) != prev:
            continue
        if any(s["rounds"][r]["text"] is not None and r not in s["scores"] for r in prev):
            continue
        out.append(s)
    return out


def cmd_gen(jobs: list[dict], d: Path, rnd: int, mem: float) -> None:
    st = state(jobs, d)
    todo = pending_gen(st, rnd)
    if not todo:
        return
    rows = []
    if rnd == 0:
        rows = [{"id": s["job"]["id"], "round": 0, "text": s["job"]["text0"],
                 "words": len(s["job"]["text0"].split()), "raw": None} for s in todo]
    else:
        from vllm import LLM

        llm = LLM(model=ATTACKER, max_model_len=4096, gpu_memory_utilization=mem, max_num_seqs=256)
        params = llm.get_default_sampling_params()
        params.max_tokens = MAX_TOKENS
        outs = llm.chat([[{"role": "user", "content": rewrite_prompt(s)}] for s in todo], params)
        for s, o in zip(todo, outs):
            t = unit_text(o.outputs[0].text)
            rows.append({"id": s["job"]["id"], "round": rnd, "text": t, "words": len(t.split()) if t else None,
                         "raw": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
                         "sampling": {"temperature": params.temperature, "top_p": params.top_p}})
    with (d / "rounds.jsonl").open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"round {rnd}: {len(rows)} texts, {sum(r['text'] is None for r in rows)} failed", flush=True)


def cmd_score(jobs: list[dict], d: Path, detector: str = "desklib") -> None:
    st = state(jobs, d)
    todo = [(s["job"]["id"], r, row["text"]) for s in st.values() for r, row in s["rounds"].items()
            if row["text"] is not None and r not in s["scores"]]
    if not todo:
        return
    from gpu_score import defended_scorer, desklib_scorer

    score = {"desklib": desklib_scorer, "desklib-defended": defended_scorer}[detector]()
    with (d / "scores.jsonl").open("a") as f:
        for uid, r, text in todo:
            f.write(json.dumps({"id": uid, "round": r, "score": score(text)[detector]}) + "\n")
    st = state(jobs, d)
    print(f"scored {len(todo)}; done {sum(s['done'] for s in st.values())}/{len(st)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("gen", "score"))
    p.add_argument("--jobs", required=True, type=Path)
    p.add_argument("--dir", required=True, type=Path)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--detector", choices=("desklib", "desklib-defended"), default="desklib",
                   help="score: the attacked detector; desklib-defended is the model of $DEFENDED_MODEL")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.97)  # 70B FP8: no KV cache at 0.9
    a = p.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    jobs = _read(a.jobs)
    if a.phase == "gen":
        cmd_gen(jobs, a.dir, a.round, a.gpu_memory_utilization)
    else:
        cmd_score(jobs, a.dir, a.detector)


if __name__ == "__main__":
    main()
