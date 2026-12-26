"""Emails, use of the fine-tuned model: score every mail received in a mailbox over a period.

Private like `_email.py`: reads and writes under `data/emails/inbox/`, prints aggregates only. A mail is scored when it is
in English and has 50+ words once normalised; it is of one kind: `first` (a person's first message, what the model was
trained and tested on), `reply` (a person's reply or forward) or `machine` (bulk or automatic). The mails of 2022, before
ChatGPT, are scored in the same way: the share flagged there is the false-alarm rate of each kind.
"""

from __future__ import annotations

import email
import email.policy
import email.utils
import hashlib
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import _email
from ._email_eval import threshold

BASELINE = ("2022-01-01", "2022-11-29")
KINDS = ("first", "reply", "machine")
MAX_RAW = 60_000  # characters of a body that are normalised; the model reads 768 tokens
WORKERS = 4
_MAILBOX = re.compile(r"/(?:evolution-flatpak/folders|Archives)/")
_NOT_RECEIVED = re.compile(r"/folders/(?:Sent Items|Drafts|Outbox|Templates)/")


def kind_of(m: email.message.Message, addr: str) -> str:
    """The rules of the training data (`_email._head`), which kept the kind `first` only."""
    if (_email._ROBOT.search(addr) or any(m.get(h) for h in _email._BULK_HEADERS)
            or str(m.get("Precedence", "")).lower() in ("bulk", "list", "junk")
            or str(m.get("Auto-Submitted", "no")).lower() != "no"):
        return "machine"
    if m.get("In-Reply-To") or m.get("References") or _email._REPLY.match(str(m.get("Subject", ""))):
        return "reply"
    return "first"


def read_mail(path: str) -> dict:
    """One mail: its status, and when it can be scored its kind, date, sender and normalised text."""
    try:
        with open(path, "rb") as f:
            m = email.message_from_bytes(f.read(1 << 18), policy=email.policy.compat32)
        addr = email.utils.parseaddr(str(m.get("From", "")))[1].lower()
        date = email.utils.parsedate_to_datetime(str(m.get("Date", "")))
        date = date if date.tzinfo else date.replace(tzinfo=UTC)
        kind = kind_of(m, addr)
    except Exception:  # noqa: BLE001 - counted, not scored
        return {"path": path, "status": "unreadable"}
    if "monperrus" in addr or addr.startswith("monp@"):
        return {"path": path, "status": "own"}
    row = {"path": path, "kind": kind, "addr": addr, "date": date.astimezone(UTC).isoformat()}
    raw = _email._decode(path)["raw"][:MAX_RAW]
    text = _email.normalize(raw) if raw else ""
    if _email.words(text) < _email.MIN_WORDS:
        return {**row, "status": "short"}
    if sum(c.isascii() for c in raw) / len(raw) < 0.9 or not _email.is_english(text):
        return {**row, "status": "not_english"}
    return {**row, "status": "scored", "text": text, "words": _email.words(text),
            "sha": hashlib.sha256(text.encode()).hexdigest()}


def files(since: str, until: str) -> list[str]:
    """The files of the received mails of a period, one per Message-ID."""
    out = subprocess.run(["notmuch", "search", "--output=files", f"date:{since}..{until}"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    out = [p for p in out if _MAILBOX.search(p) and not _NOT_RECEIVED.search(p)]
    ids: dict[str, str] = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for p, i in zip(out, ex.map(_message_id, out, chunksize=200), strict=True):
            ids.setdefault(i or p, p)
    return list(ids.values())


def _message_id(path: str) -> str:
    try:
        with open(path, "rb") as f:
            head = f.read(65536)
    except OSError:
        return ""
    m = re.search(rb"^message-id:\s*(\S+)", head, re.IGNORECASE | re.MULTILINE)
    return m[1].decode("ascii", "replace") if m else ""


def prepare(d: Path, since: str, until: str) -> dict:
    """Write `mails.jsonl` (private) and `texts.jsonl` (sha, text: what the GPU host needs). Returns counts."""
    rows = []
    for period, (a, b) in (("period", (since, until)), ("2022", BASELINE)):
        fs = files(a, b)
        with ProcessPoolExecutor(WORKERS) as ex:
            rows += [{**r, "set": period} for r in ex.map(read_mail, fs, chunksize=50)]
    _email.write_private(d / "mails.jsonl", rows)
    texts = {r["sha"]: r["text"] for r in rows if r["status"] == "scored"}
    _email.write_private(d / "texts.jsonl", [{"sha": s, "text": t} for s, t in sorted(texts.items())])
    return {"texts": len(texts), **{f"{p} {k}": n for (p, k), n in
                                    sorted(Counter((r["set"], f"{r.get('kind', '-')} {r['status']}") for r in rows).items())}}


def share(rows: list[dict], flag: np.ndarray, n_boot: int = 2000, seed: int = 20261226) -> dict:
    """Share flagged, 95% bootstrap by sender (one sender's mails are not independent)."""
    if not rows:
        return {"n": 0}
    who = {a: i for i, a in enumerate(sorted({r["addr"] for r in rows}))}
    c = np.array([who[r["addr"]] for r in rows])
    k = len(who)
    pos, tot = np.bincount(c, flag.astype(float), k), np.bincount(c, minlength=k)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, k, k)
        boot.append(pos[i].sum() / tot[i].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(rows), "senders": k, "flagged": float(flag.mean()), "ci": [float(lo), float(hi)],
            "senders_flagged": int((pos > 0).sum())}


def quarter(iso: str) -> str:
    t = datetime.fromisoformat(iso)
    return f"{t.year} Q{(t.month + 2) // 3}"


def fitted_threshold(d: Path, seed: int) -> float:
    """The threshold of the experiment: 1% false alarms on the human mails of 2021."""
    s = _scores(d / f"scores-{seed}.jsonl")
    val = [json.loads(x) for x in (d / "index.jsonl").open()]
    return threshold(np.array([s[r["sha"]] for r in val if r["set"] == "human-val"]), 0.01)


def _scores(p: Path) -> dict[str, float]:
    return {r["sha"]: r["score"] for r in map(json.loads, p.open())}


def report(d: Path, seed: int) -> dict:
    """Aggregates of `d/inbox`, for the model of one training seed."""
    t, scores = fitted_threshold(d, seed), _scores(d / "inbox" / f"scores-{seed}.jsonl")
    rows = [r for r in map(json.loads, (d / "inbox" / "mails.jsonl").open()) if r["status"] == "scored"]
    f = np.array([scores[r["sha"]] > t for r in rows])

    def pick(**kv: str) -> dict:
        m = np.array([all((quarter(r["date"]) if k == "quarter" else r[k]) == v for k, v in kv.items()) for r in rows])
        return share([r for r, x in zip(rows, m, strict=True) if x], f[m])

    qs = sorted({quarter(r["date"]) for r in rows if r["set"] == "period"})
    return {"seed": seed, "threshold": t,
            "period": {k: pick(set="period", kind=k) for k in KINDS},
            "baseline_2022": {k: pick(set="2022", kind=k) for k in KINDS},
            "by_quarter": {q: {k: pick(set="period", kind=k, quarter=q) for k in KINDS} for q in qs}}
