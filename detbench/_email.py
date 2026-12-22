"""Emails, human side (plan: fine-tune desklib on emails): extraction, normalisation, split.

The human mails are private. Everything here reads and writes under `data/emails/` (gitignored, mode 700) and
prints aggregate counts only: never a text, an address, a subject or a per-mail value.

A mail is kept when it was sent before ChatGPT (2022-11-30), is a first message (no reply, no forward), is not from
the operator, not bulk or automatic, is in English and has 50+ words once quotes, greeting and signature are removed.
Each sender gives at most one mail, in one split: test (2022) if they wrote one then, else validation (2021), else
train (up to 2020).
"""

from __future__ import annotations

import email
import email.policy
import email.utils
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

SEED = 20261222
CUTOFF = datetime(2022, 11, 30, tzinfo=UTC)
MIN_WORDS = 50
MAX_TRIED = 8  # mails tried per sender and split
WORKERS = 6
QUERY = "date:..2022-11-29 and not from:monperrus"
SPLITS = ("test", "val", "train")  # the order in which a sender's split is chosen
MAILAUTO = Path(os.environ.get("MAILAUTO_REPO", Path.home() / "workspace" / "prototypes" / "email-automation"))

_REPLY = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?(?:re|fwd?|tr|aw|wg|sv|vs|vb|rv|r[ée]f|antw)\s*(?:\[\d+\])?\s*:", re.I)
_ROBOT = re.compile(r"no[-_.]?reply|do[-_.]?not[-_.]?reply|notif|mailer|daemon|bounce|newsletter|automat|listserv|"
                    r"majordomo|postmaster|robot|alert|subscri|news@|digest", re.I)
_BULK_HEADERS = ("list-id", "list-unsubscribe", "list-post", "feedback-id", "x-auto-response-suppress",
                 "x-campaign", "x-campaignid", "x-mailgun-sid", "x-sg-eid", "x-mc-user", "x-csa-complaints")


# --- normalisation: the same function for human and AI emails ------------------------------------------------------

_CUT = re.compile(  # what follows is not the sender's new text
    r"^\s*(?:On .{0,200}\bwrote:|Le .{0,200}\ba écrit\s*:|Den .{0,200}\bskrev\b.*:|Am .{0,200}\bschrieb\b.*:|"
    r"-{2,}\s*(?:Original|Forwarded) Message.*|Begin forwarded message:?|_{10,}|From:\s.+|-- ?|"
    r"Sent from my .+|Get Outlook for .+)\s*$", re.I | re.M)
_SIGNOFF = re.compile(
    r"^\s*(?:(?:with\s+)?(?:my\s+)?(?:best|kind|kindest|warm|warmest|many|sincere|all\s+the)\s+"
    r"(?:regards|wishes|thanks|best)|(?:with\s+)?(?:best|kind|warm)\s+and\s+(?:kind|warm|best)\s+regards|regards|best|"
    r"(?:yours\s+)?(?:very\s+)?(?:sincerely|faithfully|truly|respectfully)(?:\s+yours)?|cordially|"
    r"thanks|many\s+thanks|thank\s+you|thanks\s+(?:again|a\s+lot|in\s+advance)|"
    r"thank\s+you\s+(?:again|very\s+much|so\s+much|in\s+advance)|cheers|bests|br|rgds|(?:bien\s+)?cordialement|"
    r"respectfully\s+yours|looking\s+forward(?:\s+to\s+(?:hearing\s+from\s+you|your\s+(?:reply|response|answer)))?)"
    r"\s*(?:[.!,;:–—-]*\s*$|,\s*\S.{0,60}$)", re.I)
_GREETING = re.compile(
    r"^\s*(?:dear|hi|hello|hey|good\s+(?:morning|afternoon|evening|day)|greetings|respected|esteemed|bonjour|hej|"
    r"to\s+whom\s+it\s+may\s+concern)\b(?:\s+[^\s,:!;]+){0,6}?\s*(?:[,:!;]+|(?<!prof)(?<!dr)(?<!mr)(?<!mrs)(?<!ms)"
    r"(?<!\b\w)\.(?=\s|$)|$)", re.I)
_BULLET = re.compile(r"^\s*(?:[-*•·▪◦‣+–—]|\(?\d{1,2}[.)])\s+")
_HEADING = re.compile(r"^\s*(?:#+\s.*|subject\s*:.*)$", re.I)
_URL = re.compile(r"<?(?:mailto:|https?://|www\.)\S+", re.I)
_BARE = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|org|net|edu|io|eu|se|fr|de|uk|ch|ai|gov)(?:/\S*)?\b(?!@)", re.I)
_ADDR = re.compile(r"<?[\w.+-]+@[\w-]+(?:\.[\w-]+)+>?")
_CHARS = str.maketrans({"“": '"', "”": '"', "„": '"', "«": '"', "»": '"', "‘": "'", "’": "'", "‚": "'", "´": "'",
                        "`": "'", "…": "...", "\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u200b": "",
                        "\ufeff": "", "\u00ad": "", "‑": "-", "‐": "-"})


def unquoted(text: str) -> str:
    """The sender's own text as typed, without quoted history."""
    text = text.replace("\r\n", "\n")
    m = _CUT.search(text)
    return "\n".join(ln for ln in (text[: m.start()] if m else text).splitlines()
                     if not ln.lstrip().startswith(">")).strip()


def normalize(text: str) -> str:
    """One line of running prose: no quoted history, greeting, sign-off or signature, bullets, markdown or line
    wrapping; ASCII quotes; dashes used as punctuation and brackets become commas, other symbols go (and `_plain`); URLs and addresses become 'LINK'."""
    text = unquoted(text.translate(_CHARS))
    lines = [ln.strip() for ln in text.splitlines() if not _HEADING.match(ln)]
    lines = [ln for ln in lines if ln]
    if lines and (g := _GREETING.match(lines[0])):
        lines[0] = lines[0][g.end():].strip()
    for i, ln in enumerate(lines):  # the first sign-off line after the opening ends the text
        if i > 0 and _SIGNOFF.match(ln):
            lines = lines[:i]
            break
    out = " ".join(_BULLET.sub("", ln) for ln in lines if ln)
    out = _ADDR.sub(" LINK ", _URL.sub(lambda m: " LINK" + re.sub(r"^.*?([)\].,;:!?>]*)$", r"\1", m[0]) + " ", out))
    out = _BARE.sub(" LINK ", out)
    out = re.sub(r"\*{1,3}|_{2,}|={2,}|~{2,}|#{2,}", " ", out)
    out = re.sub(r"\s*[—–]\s*|\s+-{1,3}\s+|\s*-{2,}\s*", ", ", out)
    out = re.sub(r"[(\[<]\s*LINK\s*[)\]>]+", "LINK", out)
    out = re.sub(r"\s*[()\[\]{}<>|]+\s*(?=[.,;:!?]|$)", "", out)  # brackets become commas, other symbols go
    out = re.sub(r"\s*[()\[\]{}<>|]+\s*", ", ", out)
    out = re.sub(r"\s*[/\\]\s*|\s*&\s*", " ", out)
    out = re.sub(r"[#*_=~^@%$+]+", " ", out)
    out = re.sub(r"\s+", " ", out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"([.;:!?])\s*,", r"\1", out)
    out = re.sub(r",(?:\s*,)+", ",", out)
    out = re.sub(r"([a-z)])([.,;:!?])(?=[A-Z])", r"\1\2 ", out)  # a missing space after punctuation
    out = unicodedata.normalize("NFKD", out).encode("ascii", "ignore").decode()  # accents, emoji, odd symbols
    out = _untail(re.sub(r"\s+", " ", out).strip(" ,"))
    return _plain(out)


def _plain(t: str) -> str:
    """The last marks of typing habits: colons, semicolons, quotes, ellipses, acronym capitals, first and last
    characters."""
    t = re.sub(r"(\d):(\d)", r"\1.\2", re.sub(r"\.{2,}", ".", t)).replace('"', "")
    t = re.sub(r"\s*[;:]", ",", t)
    t = re.sub(r"\b[A-Z]{2,}\b", lambda m: m[0] if m[0] == "LINK" else m[0].capitalize(), t)
    t = re.sub(r",(?:\s*,)+", ",", re.sub(r"\s+", " ", t)).strip(" ,")
    t = t.rstrip(" .!?,") + (t[-1:] if t[-1:] in "!?" else ".") if t else ""
    return t[:1].upper() + t[1:]


def _untail(text: str) -> str:
    """Drop up to 25 words after the last full sentence: a name, title or phone number no sign-off announced."""
    ends = [m.end() for m in re.finditer(r"[.!?][\"')\]]?(?=\s|$)", text)]
    return text[: ends[-1]] if ends and len(text[ends[-1]:].split()) <= 25 else text


_EN = frozenset("the of and to a in is that for it with as was on are be this have from at by not or an we you i your "
                "would will my our about if can which has".split())
_OTHER = frozenset("le la les des et est une dans pour que qui sur avec nous vous je och att det som en är för på av "
                   "inte der die das und ist nicht mit ein eine den el los para con una por il di che per".split())


def is_english(text: str) -> bool:
    w = re.findall(r"[^\W\d_]+", text.lower())
    if not w:
        return False
    en, other = sum(x in _EN for x in w) / len(w), sum(x in _OTHER for x in w) / len(w)
    return en >= 0.18 and other < en / 3


def words(text: str) -> int:
    return len(text.split())


def split_of(date: datetime) -> str:
    if date >= CUTOFF:
        raise ValueError("a mail sent after the cut-off")
    return "test" if date.year == 2022 else "val" if date.year == 2021 else "train"


# --- extraction ----------------------------------------------------------------------------------------------------

def _head(path: str) -> dict:
    """Envelope of a mail file when it can be kept, from its headers only; just its path otherwise."""
    try:
        with open(path, "rb") as f:
            raw = b""
            while b"\n\n" not in raw and b"\r\n\r\n" not in raw and len(raw) < 1 << 18:
                chunk = f.read(16384)
                if not chunk:
                    break
                raw += chunk
        m = email.message_from_bytes(raw, policy=email.policy.compat32)
        addr = email.utils.parseaddr(str(m.get("From", "")))[1].lower()
        date = email.utils.parsedate_to_datetime(str(m.get("Date", "")))
        date = date if date.tzinfo else date.replace(tzinfo=UTC)
    except Exception:  # noqa: BLE001 - an unreadable mail is not kept
        return {"path": path}
    subject = str(m.get("Subject", ""))
    if (not addr or "@" not in addr or "monperrus" in addr or addr.startswith("monp@") or _ROBOT.search(addr)
            or m.get("In-Reply-To") or m.get("References") or _REPLY.match(subject)
            or any(m.get(h) for h in _BULK_HEADERS) or str(m.get("Precedence", "")).lower() in ("bulk", "list", "junk")
            or str(m.get("Auto-Submitted", "no")).lower() != "no"
            or not datetime(2005, 1, 1, tzinfo=UTC) <= date < CUTOFF):
        return {"path": path}
    return {"path": path, "addr": addr, "date": date.isoformat(), "id": str(m.get("Message-ID", "")).strip()}


def _decode(path: str) -> dict:
    """The mail's body, subject and From header (the slow part: whole files, attachments included)."""
    sys.path.insert(0, str(MAILAUTO))
    from mailauto import _message  # the operator's mail parser

    try:
        m = _message.parse(Path(path).read_bytes())
    except Exception:  # noqa: BLE001 - an unreadable mail is empty, so it is not kept
        return {"path": path, "raw": "", "subject": "", "from": ""}
    return {"path": path, "raw": m.body, "subject": m.subject, "from": m.from_header}


def _candidates(rows: list[dict]) -> list[dict]:
    """A sender's mails in the order they are tried: test, validation, train; seeded random order, 8 at most, in each."""
    rng = random.Random(f"{SEED}:{rows[0]['addr']}")
    out = []
    for s in SPLITS:
        cand = sorted((r for r in rows if r["split"] == s), key=lambda r: r["path"])
        rng.shuffle(cand)
        out += cand[:MAX_TRIED]
    return out


def _accept(row: dict, body: dict) -> dict | None:
    """The row with its normalised text, or None when it is too short or not in English."""
    raw = body["raw"]
    if not raw or sum(c.isascii() for c in raw) / len(raw) < 0.9:
        return None
    text = normalize(raw)
    if words(text) < MIN_WORDS or not is_english(text):
        return None
    return {**row, **body, "text": text, "words": words(text)}


def _cached(cache: Path, paths: list[str], fn: Callable[[str], dict], ex: ProcessPoolExecutor) -> dict[str, dict]:
    """fn(path) for every path, run once per path; results kept in the private file `cache`."""
    known = {r["path"]: r for r in map(json.loads, cache.open())} if cache.exists() else {}
    if new := [p for p in paths if p not in known]:
        known |= {r["path"]: r for r in ex.map(fn, new, chunksize=50)}
        write_private(cache, list(known.values()))
    return known


def shingles(text: str, n: int = 8) -> set[int]:
    w = re.findall(r"\w+", text.lower())
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest(), "big")
            for i in range(len(w) - n + 1)}


def drop_duplicates(rows: list[dict], share: float = 0.2) -> list[dict]:
    """Drop a mail that has `share` of its 8-word sequences in an earlier one (test first, so templates that
    several senders use are never on both sides of a split)."""
    seen: set[int] = set()
    out = []
    for r in sorted(rows, key=lambda r: (SPLITS.index(r["split"]), r["key"])):
        sh = shingles(r["text"])
        if sh and len(sh & seen) / len(sh) >= share:
            continue
        seen |= sh
        out.append(r)
    return out


def write_private(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = p.with_suffix(".tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp.replace(p)


def extract(out: Path) -> dict:
    """Write the human mails to `out`; returns aggregate counts."""
    files = subprocess.run(["notmuch", "search", "--output=files", "--duplicate=1", QUERY], capture_output=True,
                           text=True, check=True).stdout.splitlines()
    with ProcessPoolExecutor(WORKERS) as ex:
        known = _cached(out.with_name("heads.jsonl"), files, _head, ex)
        heads = [known[f] for f in files if "addr" in known[f]]
        by: dict[str, list[dict]] = defaultdict(list)
        for h in heads:
            by[h["addr"]].append({**h, "split": split_of(datetime.fromisoformat(h["date"]))})
        tried = {a: _candidates(rows) for a, rows in by.items()}
        bodies = _cached(out.with_name("bodies.jsonl"), [r["path"] for c in tried.values() for r in c], _decode, ex)
    kept = [a for c in tried.values() if (a := next(filter(None, (_accept(r, bodies[r["path"]]) for r in c)), None))]
    for r in kept:
        r["key"] = hashlib.sha256(f"{SEED}:{r['addr']}".encode()).hexdigest()[:16]
    rows = drop_duplicates(kept)
    write_private(out, rows)
    return {"files": len(files), "first_messages": len(heads), "senders": len(by), "senders_with_a_mail": len(kept),
            "after_duplicates": len(rows)}


def check(rows: list[dict]) -> list[str]:
    """What is wrong with the extracted mails; describes rows by their hashed key only."""
    errs = [] if rows else ["no mail"]
    for r in rows:
        d = datetime.fromisoformat(r["date"])
        if d >= CUTOFF:
            errs.append(f"{r['key']}: sent after the cut-off")
        elif split_of(d) != r["split"]:
            errs.append(f"{r['key']}: wrong split")
        if r["words"] < MIN_WORDS or words(r["text"]) != r["words"]:
            errs.append(f"{r['key']}: word count")
        if normalize(r["raw"]) != r["text"]:
            errs.append(f"{r['key']}: not normalised by the current rules")
    if len({r["addr"] for r in rows}) != len(rows):
        errs.append("a sender has two mails")
    return errs
