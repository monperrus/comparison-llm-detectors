"""Pre-registered instrument validation, on scores produced by gpu_score.py on gpu1.

Inputs (`data/instrument.jsonl`, scored into `data/instrument-scores.jsonl`): a known-human text
(300 words of a 1903 novel from PG-19), a known-AI text (claude-sonnet-5-5 output), and the same
40-word text twice. Skipped when the scores file is absent (no gpu1 run yet).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

SCORES = Path(os.environ.get("DETBENCH_DATA", "data")) / "instrument-scores.jsonl"
DETECTORS = ("binoculars", "fastdetectgpt", "loglik", "logrank", "desklib", "superannotate", "radar",
             "roberta_openai")


def _scores() -> dict[tuple[str, str], float]:
    if not SCORES.exists():
        pytest.skip(f"{SCORES} not produced yet")
    rows = [json.loads(x) for x in SCORES.read_text().splitlines() if x.strip()]
    return {(r["sha"], r["detector"]): r["score"] for r in rows}


@pytest.mark.parametrize("det", DETECTORS)
def test_known_ai_scores_above_known_human(det: str) -> None:
    """A detector failing this must be in _report.EXCLUDED, and only failing ones are."""
    from detbench._report import EXCLUDED

    s = _scores()
    assert (s[("known_ai", det)] > s[("known_human", det)]) == (det not in EXCLUDED)


@pytest.mark.parametrize("det", DETECTORS)
def test_deterministic_on_short_text(det: str) -> None:
    s = _scores()
    assert s[("short_a", det)] == pytest.approx(s[("short_b", det)], abs=1e-6)
