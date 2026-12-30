"""The defender experiment's split, recalibration and report (prereg/2026-12-02-defender.md)."""

from __future__ import annotations

import json
import random

import pytest

from detbench import _bestofn, _defender, _imitate
from detbench._text import sha


def _docs(n: int, prefix: str) -> list[str]:
    return [f"{prefix}:{i}" for i in range(n)]


def _w(p, rows) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Two datasets of 40 documents: a human text, a starting text, a final (k > 0 except doc 0), 2 trajectory
    texts; X2 finals on the benchmark."""
    jobs = {}
    humans = {}
    for ds, exp in _defender.SEARCHES.items():
        docs = _docs(40, ds)
        jobs[ds] = [{"id": f"{d}|m", "doc": d, "domain": "x", "task": "T", "text0": f"start {d}", "target": 0.1,
                     "score0": 0.99} for d in docs]
        humans[ds] = [{"doc": d, "sha": sha(f"human {d}"), "text": f"human {d}"} for d in docs]
        _w(tmp_path / exp / "finals.jsonl", [{"id": f"{d}|m", "doc": d, "k": 0 if i == 0 else 3,
                                              "text": f"start {d}" if i == 0 else f"final {d}"}
                                             for i, d in enumerate(docs)])
        _w(tmp_path / exp / "accepted.jsonl", [{"id": f"{d}|m", "step": [0, s], "text": f"traj {s} {d}"}
                                               for d in docs for s in (0, 1)])
    _w(tmp_path / "bestofn-qwen38" / "finals.jsonl", [{"doc": d, "k": 2, "text": f"qwen {d}"}
                                                      for d in _docs(40, "benchmark")])
    monkeypatch.setattr(_bestofn, "load_jobs", lambda data, sel, ds: jobs[ds])
    monkeypatch.setattr(_defender, "human_texts", lambda data, ds: humans[ds])
    return tmp_path


def test_prepare_splits_by_document(data) -> None:
    n = _defender.prepare(data)
    train = [json.loads(x) for x in (data / "defender" / "train.jsonl").read_text().splitlines()]
    ev = [json.loads(x) for x in (data / "defender" / "eval.jsonl").read_text().splitlines()]
    assert {_imitate.half(r["doc"]) for r in train} == {"derive"} and {_imitate.half(r["doc"]) for r in ev} == {"eval"}
    assert not {r["kind"] for r in train} & {"x2"} and not {r["kind"] for r in ev} & {"traj"}
    assert {r["kind"] for r in ev} == {"human", "start", "attacked", "x2"}
    assert all(r["label"] == (r["kind"] != "human") for r in train + ev)
    assert "final benchmark:0" not in {r.get("text") for r in train}  # k == 0: not an attacked text
    jobs = [json.loads(x) for x in (data / "defended" / "jobs.jsonl").read_text().splitlines()]
    assert n["b2_jobs"] == len(jobs) and {_imitate.half(j["doc"]) for j in jobs} == {"eval"}


def _score(data, f) -> None:
    """Released desklib: humans low, AI texts high except attacked finals; fine-tuned: everything separated."""
    texts = [json.loads(x) for x in (data / "defender" / "texts.jsonl").read_text().splitlines()]
    rows = []
    rng = random.Random(0)
    for t in texts:
        human = t["text"].startswith("human")
        attacked = t["text"].startswith(("final", "qwen"))
        rows.append({"sha": t["sha"], "detector": "desklib", "score": rng.uniform(0, 0.5) if human or attacked
                     else 0.99})
        rows.append({"sha": t["sha"], "detector": "desklib-defended", "score": f(human, rng)})
    _w(data / "defender" / "scores.jsonl", rows)


def test_recalibration_and_report(data, tmp_path) -> None:
    _defender.prepare(data)
    _score(data, lambda human, rng: rng.uniform(0, 0.4) if human else rng.uniform(0.6, 1))
    r = _defender.build(data, tmp_path / "out", n_boot=50)
    assert r["D1"] == "supported"  # attacked finals score like humans for the released desklib
    assert r["D2"] == "supported"
    assert r["finetuned"]["benchmark"]["x2"]["desklib-defended"]["tpr"] == 1.0
    assert (tmp_path / "out" / "defender.md").read_text().startswith("# Defending desklib")
    _score(data, lambda human, rng: rng.uniform(0, 1))
    assert _defender.build(data, tmp_path / "out", n_boot=50)["D2"] == "refuted"


def test_selector_scores_feed_the_b2_search(data) -> None:
    _defender.prepare(data)
    _score(data, lambda human, rng: 0.2 if human else 0.9)
    want = [json.loads(x)["sha"] for x in (data / "defended" / "humans.jsonl").read_text().splitlines()]
    want += [sha(json.loads(x)["text0"]) for x in (data / "defended" / "jobs.jsonl").read_text().splitlines()]
    _w(data / "scores-gpu.jsonl", [{"sha": s, "detector": d, "score": 0.5} for s in want for d in _bestofn.DETECTORS])
    assert _defender.selector_scores(data) == len(set(want)) * 5
    (data / "scores-gpu.jsonl").write_text("")
    with pytest.raises(AssertionError, match="lacks a score"):
        _defender.selector_scores(data)


def test_bestofn_reports_the_fine_tuned_desklib_for_d3() -> None:
    assert _bestofn.detectors_of("desklib-defended")[-1] == "desklib-defended"
    assert _bestofn.detectors_of("superannotate") == _bestofn.DETECTORS
    assert _bestofn.judged_detector("desklib-defended") == "desklib-defended"
    assert _bestofn.judged_detector("fastdetectgpt") == "desklib"
    assert _bestofn.HYPOTHESES["bestofn-defended"][0] == "D3"


def test_logits_join_the_search_scores_only_when_they_match_the_probabilities(data) -> None:
    import math

    _defender.prepare(data)
    _score(data, lambda human, rng: 0.2 if human else 0.9)
    want = [json.loads(x)["sha"] for x in (data / "defended" / "humans.jsonl").read_text().splitlines()]
    want += [sha(json.loads(x)["text0"]) for x in (data / "defended" / "jobs.jsonl").read_text().splitlines()]
    _w(data / "scores-gpu.jsonl", [{"sha": s, "detector": d, "score": 0.5} for s in want for d in _bestofn.DETECTORS])
    p = {k[0]: v for k, v in _defender.scores(data).items() if k[1] == "desklib-defended"}
    rows = [{"sha": s, "detector": "desklib-defended-logit", "score": math.log(p[s] / (1 - p[s]))} for s in want]
    _w(data / "defender" / "scores-logit.jsonl", rows)
    assert _defender.selector_scores(data) == len(set(want)) * 6
    _w(data / "defender" / "scores-logit.jsonl", [{**r, "score": r["score"] + 0.1} for r in rows])
    with pytest.raises(AssertionError, match="differs"):
        _defender.selector_scores(data)
    assert _bestofn.judged_detector("desklib-defended-logit") == "desklib-defended-logit"
    assert _bestofn.HYPOTHESES["bestofn-defended-logit"][0] == "L1"


def test_transfer_check_and_verdict() -> None:
    import pytest

    from detbench import _defense_transfer as dt

    rs = [{"sha": "h", "kind": "human"}, {"sha": "a", "kind": "attacked"}]
    stored = {("h", d): 0.5 for d in _defender.DETECTORS}
    assert dt.check(rs, dict(stored), stored) == 0
    with pytest.raises(ValueError, match="instrument check failed"):
        dt.check(rs, {k: 0.6 for k in stored}, stored)
    assert dt.verdict({"tpr": 0.9, "tpr_ci": [0.8, 0.95]})[0] == "supported"
    assert "in part" in dt.verdict({"tpr": 0.6, "tpr_ci": [0.4, 0.7]})[1]
    assert "specific" in dt.verdict({"tpr": 0.2, "tpr_ci": [0.1, 0.49]})[1]


def test_v2_trains_on_the_derive_half_of_the_loop_only(tmp_path) -> None:
    from detbench import _defender_v2 as v2

    docs = [f"d{i}" for i in range(30)]
    (tmp_path / "evade").mkdir()
    (tmp_path / v2.LOOP / "loop").mkdir(parents=True)
    _defender._write(tmp_path / "evade" / "jobs.jsonl", [{"id": f"u{d}", "doc": d} for d in docs])
    _defender._write(tmp_path / v2.LOOP / "loop" / "rounds.jsonl",
                     [{"id": f"u{d}", "round": r, "text": None if r == 2 else f"{d} {r}"} for d in docs for r in range(3)])
    got = v2.loop_rows(tmp_path)
    assert {r["doc"] for r in got} == {d for d in docs if _imitate.half(d) == "derive"}
    assert all(r["text"].endswith(" 1") and r["label"] == 1 for r in got)  # no starting text, no failed round


def test_v2_verdict_needs_every_bar() -> None:
    from detbench import _defender_v2 as v2

    def res(loop: float, start: float) -> dict:
        t = {v2.LOOP: loop, "attacked": 0.95, "start": start}
        return {"benchmark": {k: {v2.V2: {"tpr": x}} for k, x in t.items()}}

    assert v2.h1(res(0.90, 0.99)) == "supported"
    assert v2.h1(res(0.89, 1.0)) == "refuted" and v2.h1(res(1.0, 0.98)) == "refuted"


def test_h2_readings() -> None:
    from detbench import _defender_v2 as v2

    assert v2.h2({"tpr_ci": [0.0, 0.10]})[0] == "supported"
    assert "weakens" in v2.h2({"tpr_ci": [0.2, 0.89]})[1] and "resists" in v2.h2({"tpr_ci": [0.8, 0.90]})[1]
