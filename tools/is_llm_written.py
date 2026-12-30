#!/usr/bin/env python3
"""Was this text written by an LLM? Score texts with our best detector: desklib fine-tuned on emails.

usage examples:
  is-llm-written.py mail.txt                 one line per text: verdict, score, words, name
  is-llm-written.py a.txt b.md c.txt         one model load for all the files: faster than one call per file
  wl-paste | is-llm-written.py               read standard input (also: -)
  is-llm-written.py --json *.txt             one JSON object per line, for scripts and agents

output:
  LLM    score above the threshold
  human  score at or below the threshold: not flagged, which does not prove that a person wrote it
  short  fewer than 50 words once cleaned: not scored, the model was never tested on such texts
  A trailing "cut" (JSON: "maybe_cut") marks texts over 500 words: the model reads the first 768 tokens only.

how good it is (results/email-finetune.md, docs/email-finetuning.md):
  emails by 3 LLMs absent from training   99.7% caught (released desklib: 22.3%)
  human emails of 2022, before ChatGPT     0.6% flagged by mistake
  300-word reviews, essays, Wikipedia     93.0% caught at 1% false alarms, with a threshold set on those texts
  The score is not a probability: the threshold is 0.9987, so 0.95 means "not flagged".

limits:
  - Tested on English prose. It is best on first emails, less sure on other texts, untested on other languages.
  - It also flags human drafts polished by an LLM. A flag is not proof about a person.
  - Rewriters evade it: it catches 5% of the 300-word texts rewritten sentence by sentence against the original desklib
    (results/v2-vs-email.md).

how it works:
  The text is cleaned as in training (greeting, sign-off, signature, quoted history, links and markdown go), then
  sent over ssh to the GPU host, scored there and deleted. It goes to no third party. The trained model is private and
  stays on that host, in ~/detbench-emails. Host: --gpu-host, else $DETBENCH_GPU_HOST, else the first line of
  data/gpu-host in the repository (not in git).

exit status: 0 scored (whatever the verdict), 2 bad usage or unreadable file, 3 the GPU host failed
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detbench._email import normalize  # standard library only: no virtual environment needed

MODEL = "model-20261222"
THRESHOLD = 0.9987269043922424  # of MODEL only (results/email-finetune.json); never reuse it with another model
MIN_WORDS = 50
LONG = 500  # words; about 768 tokens
CONFIG = Path(__file__).resolve().parent.parent / "data" / "gpu-host"
REMOTE = f"""set -e; umask 077; cd ~/detbench-emails; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
cat > "$t/in"; .venv/bin/python gpu_email_score.py "$t/in" {MODEL} "$t/out" >&2; cat "$t/out" """


def verdict(score: float | None) -> str:
    return "short" if score is None else "LLM" if score > THRESHOLD else "human"


def score(texts: list[str], host: str) -> list[float]:
    """Scores of cleaned texts, in order."""
    rows = "".join(json.dumps({"sha": i, "text": t}) + "\n" for i, t in enumerate(texts))
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "--", host, REMOTE],
                       input=rows, capture_output=True, text=True, check=False)
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[-1500:] or f"ssh exit {p.returncode}")
    got = {r["sha"]: r["score"] for r in map(json.loads, p.stdout.splitlines())}
    return [got[i] for i in range(len(texts))]


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("files", nargs="*", metavar="FILE", help="plain text or markdown, UTF-8; - or none: standard input")
    a.add_argument("--json", action="store_true", help="JSON lines: name, verdict, score, threshold, words, maybe_cut")
    a.add_argument("--gpu-host", metavar="HOST", help="ssh name of the host that holds the model")
    args = a.parse_args()
    host = args.gpu_host or os.environ.get("DETBENCH_GPU_HOST")
    if not host and CONFIG.exists():
        host = CONFIG.read_text().strip().split("\n")[0]
    if not host:
        a.error(f"no GPU host: give --gpu-host, set DETBENCH_GPU_HOST or write it to {CONFIG}")
    names = args.files or ["-"]
    try:
        texts = [normalize(sys.stdin.read() if n == "-" else Path(n).read_text()) for n in names]
    except (OSError, UnicodeDecodeError) as e:
        a.error(str(e))
    sizes = [len(t.split()) for t in texts]
    todo = [i for i, w in enumerate(sizes) if w >= MIN_WORDS]
    try:
        scores = dict(zip(todo, score([texts[i] for i in todo], host), strict=True)) if todo else {}
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        print(f"error: scoring on {host} failed: {e}", file=sys.stderr)
        return 3
    for i, n in enumerate(names):
        s, w = scores.get(i), sizes[i]
        if args.json:
            print(json.dumps({"name": n, "verdict": verdict(s), "score": s, "threshold": THRESHOLD, "words": w,
                              "maybe_cut": w > LONG}))
        else:
            print(f"{verdict(s):5}  {'-' if s is None else format(s, '.4f'):6}  {w:5}w  {n}{'  cut' if w > LONG else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
