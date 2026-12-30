"""Evasion loop with an API attacker (prereg amendment 2): rewrites on beethoven via
best-effort-completions, desklib scoring on gpu1 with gpu_evade.py.

State: the same two append-only files as gpu_evade.py (rounds.jsonl, scores.jsonl) in DATA/EXP/loop.
Round 0 is copied from the Llama run (same starting texts, same scores). A failed API call writes no
row and is retried in the same round (quota and network failures are not attempts); a round is scored
on gpu1 once every pending unit has its text.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from . import _generate
from . import gpu_evade as g

REPO = Path(__file__).resolve().parent.parent
GPU1_FILES = [sys.executable, str(REPO / "tools" / "gpu1_files.py")]
START_GPU1 = Path.home() / "bin" / "start-gpu1.py"
RUN_GPU1 = Path.home() / "bin" / "tmux_jupyterlab_gpu1.py"
LEDGER = Path.home() / "bin" / "gpu1_run.py"  # the ledger every job on the shared gpu1 goes through
OWNER = "comparison-llm-detectors"
REMOTE = "detbench"  # gpu1 working directory (relative to the Jupyter root = home)


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def seed_round0(src: Path, dst: Path) -> None:
    """Copy round 0 (rows and scores) of the Llama run into a new loop directory."""
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "rounds.jsonl").exists():
        return
    for f in ("rounds.jsonl", "scores.jsonl"):
        rows = [r for r in _read(src / f) if r["round"] == 0]
        (dst / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def generate_round(jobs: list[dict], d: Path, rnd: int, attacker: str, workers: int) -> int:
    """One API rewrite per pending unit of round `rnd`; returns how many calls failed."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    todo = g.pending_gen(g.state(jobs, d), rnd)
    fail = 0
    with (d / "rounds.jsonl").open("a") as f, ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_generate.complete, attacker, g.rewrite_prompt(s)): s for s in todo}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 - retried in the next pass
                print(f"error: {s['job']['id']} round {rnd}: {e}", file=sys.stderr, flush=True)
                fail += 1
                continue
            t = g.unit_text(res["text"])
            f.write(json.dumps({"id": s["job"]["id"], "round": rnd, "text": t, "words": len(t.split()) if t else None,
                                "raw": res["text"], "finish_reason": res["finish_reason"],
                                "model_reported": res["model"]}, ensure_ascii=False) + "\n")
            f.flush()
    return fail


def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[:3]}: exit {r.returncode}: {(r.stdout + r.stderr)[-500:]}")
    return r.stdout


def launch_gpu1(cmd: str, log: str, purpose: str, gpu_mem: int, wait: int = 300, tries: int = 144) -> None:
    """Start `cmd` detached on gpu1 in ~/REMOTE, through the ledger; while its GPU memory does not fit next to
    the other agents' runs (the ledger refuses it), ask again every `wait` s."""
    for t in range(tries):
        try:
            _run([str(LEDGER), "launch", "--owner", OWNER, "--purpose", purpose, "--gpu-mem", str(gpu_mem),
                  "--expected", "1h", "--dir", f"/home/jovyan/{REMOTE}", "--log", f"/home/jovyan/{log}", cmd])
            return
        except RuntimeError as e:
            if "refused:" not in str(e) or t == tries - 1:
                raise
            print(f"gpu1 is busy, next try in {wait} s: {e}", file=sys.stderr, flush=True)
            time.sleep(wait)


def score_on_gpu1(jobs_remote: str, d: Path, remote_dir: str, rnd: int, poll: int = 30, limit: int = 3600,
                  defended_model: str | None = None) -> None:
    """Upload the loop files, score the new rounds with desklib on gpu1 (detached), fetch scores back."""
    _run([str(START_GPU1)])  # ~/bin scripts run with their own interpreter
    for f in ("rounds.jsonl", "scores.jsonl"):
        _run([*GPU1_FILES, "put", str(d / f), f"{remote_dir}/{f}"])
    marker = f"{remote_dir}/scored-{rnd}.done"
    env, det = (f"DEFENDED_MODEL=$HOME/{defended_model} ", " --detector desklib-defended") if defended_model else ("", "")
    launch_gpu1((f"rm -f ~/{marker} && {env}HF_HUB_OFFLINE=1 ~/detbench/venv/bin/python gpu_evade.py score "
                 f"--jobs {jobs_remote} --dir ~/{remote_dir}{det} && touch ~/{marker}"),
                f"{remote_dir}/score-{rnd}.log", f"{d.parent.name}: desklib scores of round {rnd}", 6)
    t0 = time.time()
    tmp = d / ".marker"
    while time.time() - t0 < limit:
        time.sleep(poll)
        r = subprocess.run([*GPU1_FILES, "get", marker, str(tmp)], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            tmp.unlink(missing_ok=True)
            _run([*GPU1_FILES, "get", f"{remote_dir}/scores.jsonl", str(d / "scores.jsonl")])
            return
    raise RuntimeError(f"gpu1 scoring of round {rnd} did not finish in {limit} s (see ~/{remote_dir}/score-{rnd}.log)")


def jobs_file(data: Path, exp: str) -> Path:
    """The experiment's own starting texts and target (an attack on another detector), else those of `evade`."""
    own = data / exp / "jobs.jsonl"
    return own if own.exists() else data / "evade" / "jobs.jsonl"


def run(data: Path, exp: str, attacker: str, rounds: int, workers: int, max_passes: int = 50,
        defended_model: str | None = None) -> None:
    jobs = _read(jobs_file(data, exp))
    own = jobs_file(data, exp).parent.name == exp
    if (defended_model is not None) != (own and exp != "evade"):
        raise ValueError(f"{exp}: a loop with its own jobs attacks a fine-tuned desklib, and only such a loop does")
    d = data / exp / "loop"
    if not own:
        seed_round0(data / "evade" / "loop", d)
    remote_dir = f"{REMOTE}/{exp}"
    jobs_remote = f"{remote_dir}/jobs.jsonl" if own else f"{REMOTE}/evade-jobs.jsonl"
    _run([*GPU1_FILES, "put", str(jobs_file(data, exp)), jobs_remote])
    for rnd in range(1, rounds + 1):
        for p in range(max_passes):
            if not g.pending_gen(g.state(jobs, d), rnd):
                break
            fail = generate_round(jobs, d, rnd, attacker, workers)
            st = g.state(jobs, d)
            print(f"round {rnd} pass {p}: {sum(rnd in s['rounds'] for s in st.values())} texts, {fail} failed calls",
                  flush=True)
            if fail:
                time.sleep(min(60 * (p + 1), 900))  # quota or network: wait, then retry the same round
        else:
            raise RuntimeError(f"round {rnd}: units still pending after {max_passes} passes")
        st = g.state(jobs, d)
        if any(rnd in s["rounds"] and s["rounds"][rnd]["text"] is not None and rnd not in s["scores"]
               for s in st.values()):
            score_on_gpu1(f"~/{jobs_remote}", d, remote_dir, rnd, defended_model=defended_model)
        st = g.state(jobs, d)
        print(f"round {rnd} scored; done {sum(s['done'] for s in st.values())}/{len(st)}", flush=True)
        if all(s["done"] for s in st.values()):
            break
    print("DONE", flush=True)
