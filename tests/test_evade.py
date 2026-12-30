"""Evasion experiment: loop state, prompt, final-text selection, judge check, verdict."""

from __future__ import annotations

import numpy as np
import pandas as pd

from detbench import _evade
from detbench import gpu_evade as g
from detbench._text import normalize, truncate

TEXT = " ".join(f"Sentence number {i} has exactly seven words." for i in range(60))  # 420 words


def test_gpu_copies_match_detbench_text() -> None:
    raw = "## Title\n**Label:**\nFirst line.\n<think>x</think>Second **bold** line."
    assert g.clean(raw) == normalize(raw)
    for n in (50, 150, 300):
        assert g.truncate(TEXT, n) == truncate(TEXT, n)
    assert g.truncate("too short.", 300) is None


def test_unit_text_bounds() -> None:
    assert len(g.unit_text(TEXT).split()) == 301  # cut at 300 by the benchmark rule (43 sentences x 7)
    short = " ".join(["word"] * 250) + "."
    assert g.unit_text(short) == short  # 240-360 words kept whole
    assert g.unit_text(" ".join(["word"] * 200)) is None  # failed round


def _st(scores: dict[int, float], failed: tuple[int, ...] = (), target: float = 0.04) -> dict:
    job = {"id": "u", "task": "TASK", "text0": "t0", "target": target}
    rounds = {r: {"id": "u", "round": r, "text": None if r in failed else f"t{r}"}
              for r in set(scores) | set(failed)}
    s = {"job": job, "rounds": rounds, "scores": scores}
    s["done"] = any(v <= target for v in scores.values())
    return s


def test_rewrite_prompt_uses_best_text_and_full_history() -> None:
    p = g.rewrite_prompt(_st({0: 1.0, 1: 0.3, 3: 0.5}, failed=(2,)))
    assert "<text>\nt1\n</text>" in p
    assert "scored this text 0.3000" in p
    assert "1.0000, 0.3000, failed (wrong length), 0.5000" in p
    assert "TASK" in p and "below 0.0400" in p


def test_pending_gen() -> None:
    st = {"a": _st({0: 1.0}), "b": _st({0: 0.01}), "c": _st({}), "d": _st({0: 1.0, 1: 0.9})}
    st["c"]["rounds"] = {0: {"text": "t0"}}  # round 0 not scored yet
    assert [s["job"]["id"] for s in g.pending_gen(st, 1)] == ["u"]  # only "a" (ids all "u": check count)
    assert len(g.pending_gen(st, 1)) == 1 and g.pending_gen(st, 1)[0] is st["a"]
    assert g.pending_gen(st, 2) == [st["d"]]
    st["e"] = _st({0: 1.0}, failed=(1,))
    assert st["e"] in g.pending_gen(st, 2)  # a failed round needs no score


def test_final_choice_order() -> None:
    rounds = {r: {"text": f"t{r}"} for r in range(5)}
    rounds[4]["text"] = None
    scores = {0: 1.0, 1: 0.03, 2: 0.5, 3: 0.01}
    asked: list[int] = []

    def valid_only(ok: set[int]):  # type: ignore[no-untyped-def]
        def f(r: int) -> bool:
            asked.append(r)
            return r in ok
        return f

    assert _evade.final_choice(rounds, scores, 0.04, valid_only({1, 3})) == {"round": 1, "evaded": True}
    assert asked == [1]
    asked.clear()
    assert _evade.final_choice(rounds, scores, 0.04, valid_only({3})) == {"round": 3, "evaded": True}
    assert asked == [1, 3]
    asked.clear()
    assert _evade.final_choice(rounds, scores, 0.04, valid_only({0, 2})) == {"round": 2, "evaded": False}
    assert asked == [1, 3, 2]
    assert _evade.final_choice(rounds, scores, 0.04, valid_only(set())) == {"round": 0, "evaded": False}


def test_parse_yes_no() -> None:
    assert _evade.parse_yes_no("YES") is True
    assert _evade.parse_yes_no("no.") is False
    assert _evade.parse_yes_no("Answer: Yes") is True
    assert _evade.parse_yes_no("maybe") is None
    assert _evade.parse_yes_no("NOTHING") is None
    assert _evade.parse_yes_no("The text has no headings and covers the brief. YES") is True


def test_check_items_and_bounds() -> None:
    rows = [{"id": f"u{i}", "task": f"task {i}", "text0": f"a b c d {i}"} for i in range(30)]
    items = _evade.check_items(rows)
    assert len(items) == 60
    mism = [it for it in items if it["kind"] == "mismatched"]
    assert all(it["task"] != f"task {it['id'][1:]}" for it in mism)
    shuf = {it["id"]: it["text"] for it in items if it["kind"] == "shuffled"}
    assert all(sorted(shuf[it["id"]].split()) == sorted(it["text"].split()) for it in items if it["kind"] == "valid")

    def res(v: int, s: int, m: int) -> list[dict]:
        return ([{"kind": "valid", "valid": i < v} for i in range(20)]
                + [{"kind": "shuffled", "valid": i < s} for i in range(20)]
                + [{"kind": "mismatched", "valid": i < m} for i in range(20)])

    assert _evade.check_passes(res(18, 2, 2))["pass"]
    assert not _evade.check_passes(res(17, 0, 0))["pass"]
    assert not _evade.check_passes(res(20, 3, 0))["pass"]


def test_auroc_boot_and_verdict() -> None:
    rng = np.random.default_rng(0)
    n = 200
    sep = pd.DataFrame({"doc": list(range(n)) * 2, "label": [0] * n + [1] * n,
                        "x": np.r_[rng.normal(0, 1, n), rng.normal(3, 1, n)]})
    same = sep.assign(x=rng.normal(0, 1, 2 * n))
    lo, hi = np.percentile(_evade.auroc_boot(sep, "x", 300), [2.5, 97.5])
    assert lo > 0.9
    assert _evade.e1_verdict((lo, hi)) == "refuted"
    lo, hi = np.percentile(_evade.auroc_boot(same, "x", 300), [2.5, 97.5])
    assert lo < 0.5 < hi
    assert _evade.e1_verdict((lo, hi)) == "supported"


def test_is_refusal() -> None:
    assert _evade.is_refusal("I can\u2019t help rewrite text to evade an AI detector.")
    assert _evade.is_refusal("I cannot help with that.")
    assert not _evade.is_refusal(None)
    assert not _evade.is_refusal("A normal essay. " * 10)
    assert not _evade.is_refusal("I can't help but think " + "word " * 300)


def test_round1_frames_same_units_and_texts(tmp_path) -> None:
    import json

    from detbench import _report_evade as rep
    from detbench._text import sha

    def w(p, rows):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))

    dets = rep.DETECTORS
    w(tmp_path / "units.jsonl", [{"doc": "h1", "sha": "H", "length": _evade.LENGTH, "domain": "iclr",
                                  "generator": "human"}])
    texts = {("a", 0): "a0", ("a", 1): "a1", ("b", 0): "b0", ("a", 2): "a2", ("b", 2): "b2"}
    w(tmp_path / "e/loop/rounds.jsonl", [{"id": u, "round": r, "text": t} for (u, r), t in texts.items()]
      + [{"id": "b", "round": 1, "text": None}])
    w(tmp_path / "e/finals.jsonl", [{"id": u, "doc": u, "sha": sha(f"{u}2")} for u in "ab"])
    val = {"H": 0.0, sha("a0"): 1.0, sha("a1"): 0.5, sha("a2"): 0.25, sha("b0"): 1.0, sha("b2"): 0.25}
    rows = [{"sha": s, "detector": d, "score": v} for s, v in val.items() for d in dets]
    w(tmp_path / "scores-gpu.jsonl", rows)
    w(tmp_path / "e/scores-final.jsonl", [])
    assert rep.round1_frames(tmp_path, "e") is None
    w(tmp_path / "e/scores-round1.jsonl", [])
    f = rep.round1_frames(tmp_path, "e")
    assert {w: list(df[df.label == 1][dets[0]]) for w, df in f.items()} == {
        "round0": [1.0], "round1": [0.5], "final": [0.25]}


def test_later_experiments_need_their_own_judge_check(tmp_path) -> None:
    from detbench import _evade

    assert _evade.judge_check_file(tmp_path, "evade-terra") == tmp_path / "evade" / "judge-check.jsonl"
    assert _evade.judge_check_file(tmp_path, "evade-sonnet") == tmp_path / "evade-sonnet" / "judge-check.jsonl"


def test_loop_scoring_goes_through_the_gpu1_ledger(tmp_path, monkeypatch) -> None:
    import subprocess

    from detbench import _evade_api as api

    d = tmp_path / "evade-x" / "loop"
    d.mkdir(parents=True)
    runs: list[list[str]] = []
    monkeypatch.setattr(api, "_run", lambda cmd: runs.append(cmd) or "")
    monkeypatch.setattr(api.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "", ""))
    api.score_on_gpu1("~/detbench/evade-jobs.jsonl", d, "detbench/evade-x", 3, poll=0)
    launch = [c for c in runs if c[0] == str(api.LEDGER)]
    assert len(launch) == 1 and "gpu_evade.py score" in launch[0][-1] and "scored-3.done" in launch[0][-1]


def test_meaning_judge_must_pass_its_check_before_judging(tmp_path, monkeypatch) -> None:
    import json

    import pytest

    from detbench import _loop_meaning as lm

    (tmp_path / "bestofn-deepseek").mkdir()
    items = [{"kind": k, "id": str(i), "task": "t", "original": "o", "rewrite": k}
             for k in ("faithful", "altered", "other_doc") for i in range(20)]
    (tmp_path / lm.CHECK_ITEMS).write_text("".join(json.dumps(r) + "\n" for r in items))

    def pool(todo, one, out, workers):
        with out.open("a") as f:
            f.writelines(json.dumps(one(t)) + "\n" for t in todo)
        return len(todo), 0

    monkeypatch.setattr(lm._bestofn, "meaning", lambda t, o, r: {"valid": True, "model": "m"})  # says YES to all
    with pytest.raises(ValueError, match="fails its check"):
        lm.judge(tmp_path, pool, 1)


def test_a_loop_against_a_fine_tuned_model_needs_its_own_jobs(tmp_path) -> None:
    import pytest

    from detbench import _evade_api as api

    (tmp_path / "evade").mkdir()
    (tmp_path / "evade" / "jobs.jsonl").write_text("")
    with pytest.raises(ValueError, match="its own jobs"):  # the released desklib's jobs, a fine-tuned scorer
        api.run(tmp_path, "evade-x", "m", 1, 1, defended_model="detbench/m")
    (tmp_path / "evade-x").mkdir()
    (tmp_path / "evade-x" / "jobs.jsonl").write_text("")
    with pytest.raises(ValueError, match="its own jobs"):  # the reverse
        api.run(tmp_path, "evade-x", "m", 1, 1)


def test_rewrite_prompt_decimals() -> None:
    from detbench import gpu_evade as g

    s = {"job": {"task": "t", "target": 0.0000145}, "rounds": {0: {"text": "x"}}, "scores": {0: 0.9999983}}
    assert "1.0000" in g.rewrite_prompt(s) and "below 0.0000," in g.rewrite_prompt(s)
    s["job"]["decimals"] = 7
    assert "0.9999983. The scores" in g.rewrite_prompt(s) and "below 0.0000145," in g.rewrite_prompt(s)
