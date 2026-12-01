"""Tests of the query-cost analysis: loop and search accounting, budget curve."""

from __future__ import annotations

import json

from detbench import _querycost as qc


def _write(p, rows) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_loop_costs_and_curve(tmp_path) -> None:
    _write(tmp_path / "evade-x" / "finals.jsonl", [{"rounds_run": 3, "round": 3, "evaded": True},
                                                   {"rounds_run": 10, "round": 10, "evaded": False}])
    c = qc.loop_costs(tmp_path, "evade-x")
    s = qc.summary(c)
    assert c["evaded_at"] == [3, None] and s["evaded"] == 1 and s["queries_per_evasion"] == 13
    assert s["curve"]["2"] == 0 and s["curve"]["5"] == 0.5


def test_search_costs_count_up_to_the_final_step(tmp_path, monkeypatch) -> None:
    jobs = [{"id": "u", "doc": "d", "domain": "x", "task": "T", "text0": "t0", "score0": 0.99, "target": 0.04}]
    monkeypatch.setattr(qc._bestofn, "load_jobs", lambda data, sel="desklib", ds="benchmark": jobs)
    monkeypatch.setattr(qc, "fpr1_threshold", lambda data, det, ds="benchmark": 0.5)
    d = tmp_path / "bn"
    _write(d / "cands.jsonl", [{"id": "u", "step": [0, 0], "cands": [{"sha": "a"}, {"sha": "b"}, {"sha": "b"}]},
                               {"id": "u", "step": [0, 1], "cands": [{"sha": "c"}, {"sha": "e"}]},
                               {"id": "u", "step": [1, 0], "cands": [{"sha": "f"}]}])
    _write(d / "accepted.jsonl", [{"id": "u", "step": [0, 0], "text": "t1", "score": 0.4},
                                  {"id": "u", "step": [1, 0], "text": "t2", "score": 0.01}])
    _write(d / "steps.jsonl", [{"step": [0, 0], "accepted": 1}])
    _write(d / "finals.jsonl", [{"id": "u", "k": 2, "evaded": True}])
    c = qc.search_costs(tmp_path, "bn")
    assert c["spent"] == [5]  # distinct shas: 2 + 2 + 1
    assert c["evaded_at"] == [5]  # final text at step (1, 0): all queries
    assert c["under_thr_at"] == [2]  # first under 0.5 at step (0, 0)
