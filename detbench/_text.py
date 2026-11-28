"""Text utilities: word counting and sentence-boundary truncation."""

from __future__ import annotations

import hashlib
import re

_SENT_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+")
LENGTHS = (50, 150, 300, 600)


def words(text: str) -> int:
    return len(text.split())


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sentences(text: str) -> list[str]:
    parts = [p for p in _SENT_END.split(text.strip()) if p.strip()]
    return parts


def truncate(text: str, n_words: int) -> str | None:
    """First whole sentences of `text` totalling about `n_words` words.

    Keeps adding sentences while the total stays <= 1.2 * n_words and stops once it
    reaches n_words. Returns None when the text has fewer than n_words words (too short
    for this bucket) or no sentence prefix lands in [0.8, 1.2] * n_words."""
    if words(text) < n_words:
        return None
    out: list[str] = []
    total = 0
    for s in sentences(text):
        w = words(s)
        if total + w > 1.2 * n_words:
            break
        out.append(s)
        total += w
        if total >= n_words:
            break
    if total < 0.8 * n_words:
        return None
    return " ".join(out)
