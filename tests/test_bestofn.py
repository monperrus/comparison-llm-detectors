"""Tests of the sentence-level best-of-N search: parsing, selection, state, final choice, judge check."""

from __future__ import annotations

import json

import pytest

from detbench import _bestofn as b
from detbench._text import sha


def test_parse_candidates() -> None:
    raw = '1. First one.\n2) Second one.\n- "Third one."\n\nFirst one.\n• Fourth.\n5. Fifth.\n6. Six.\n7. Seven.\n8. Eight.'
    c = b.parse_candidates(raw)
    assert c[:4] == ["First one.", "Second one.", "Third one.", "Fourth."] and len(c) == 7


def test_best_is_strictly_lower() -> None:
    cands = [{"sha": "a"}, {"sha": "b"}, {"sha": "c"}]
    sc = {"a": 0.5, "b": 0.2, "c": 0.2}
    assert b.best(0.9, cands, sc)["sha"] == "b"  # tie: first
    assert b.best(0.2, cands, sc) is None  # not strictly lower
    assert b.best(0.9, [{"sha": "x"}], sc) is None  # unscored


def test_final_choice_walks_back() -> None:
    traj = [{}, {}, {}, {}]
    seen = []

    def valid(k: int) -> bool:
        seen.append(k)
        return k == 1

    assert b.final_choice(traj, valid) == 1 and seen == [3, 2, 1]
    assert b.final_choice(traj, lambda k: False) == 0
    assert b.final_choice([{}], lambda k: True) == 0  # no rewrite at all


def test_check_passes() -> None:
    res = ([{"kind": "faithful", "valid": True}] * 18 + [{"kind": "faithful", "valid": False}] * 2
           + [{"kind": "altered", "valid": True}] * 2 + [{"kind": "other_doc", "valid": False}] * 20)
    assert b.check_passes(res)["pass"]
    assert not b.check_passes(res + [{"kind": "altered", "valid": True}])["pass"]


def _job(i: int) -> dict:
    text = " ".join(f"Sentence number {k} has exactly ten words in it here." for k in range(1, 31))  # 300 words
    return {"id": f"u{i}", "doc": f"d{i}", "domain": "iclr", "task": "T", "text0": text, "score0": 0.99,
            "target": 0.04}


def test_state_and_accept(tmp_path) -> None:
    jobs = [_job(1), _job(2)]
    t1 = "new text one"
    (tmp_path / "cands.jsonl").write_text(json.dumps({"id": "u1", "step": [0, 0], "cands": [
        {"text": t1, "sha": sha(t1)}, {"text": "other", "sha": sha("other")}]}) + "\n")
    (tmp_path / "scores.jsonl").write_text(
        json.dumps({"sha": sha(t1), "detector": "desklib", "score": 0.01}) + "\n"
        + json.dumps({"sha": sha("other"), "detector": "desklib", "score": 0.5}) + "\n")
    assert b.accept_step(jobs, tmp_path, (0, 0)) == 1
    st = b.state(jobs, tmp_path)
    st.pop("_scores")
    assert st["u1"]["text"] == t1 and st["u1"]["done"] and len(st["u1"]["traj"]) == 2
    assert not st["u2"]["done"] and st["u2"]["score"] == 0.99
    assert b.steps_done(tmp_path) == {(0, 0)}


def test_gen_step_keeps_only_in_bounds_candidates(tmp_path, monkeypatch) -> None:
    from detbench import _generate

    jobs = [_job(1)]
    st = b.state(jobs, tmp_path)
    long = "word " * 200

    def fake(model, prompt, max_tokens, timeout, temperature):
        assert temperature == b.TEMPERATURE and "Rewrite only this sentence" in prompt
        return {"text": f"A short rewrite.\n{long.strip()}.", "model": "m"}

    monkeypatch.setattr(_generate, "complete", fake)
    assert b.gen_step(st, tmp_path, (0, 0), 1) == 0
    row = json.loads((tmp_path / "cands.jsonl").read_text())
    assert len(row["cands"]) == 1 and row["cands"][0]["text"].startswith("A short rewrite.")  # long one: > 360 words
    assert b.in_bounds("w " * 240) and not b.in_bounds("w " * 239) and b.in_bounds("w " * 360)


def test_gen_step_a_content_filtered_call_is_final(tmp_path, monkeypatch) -> None:
    """Azure's content filter blocks some RAID sentences on every try: no candidates, not a failure to retry."""
    from detbench import _generate

    jobs = [_job(1), _job(2)]
    st = b.state(jobs, tmp_path)

    def fake(model, prompt, max_tokens, timeout, temperature):
        raise _generate.LLMError('m: exit 1: {"error":{"code":"content_filter","message":"blocked"}}')

    monkeypatch.setattr(_generate, "complete", fake)
    assert b.gen_step(st, tmp_path, (0, 0), 1) == 0
    rows = [json.loads(x) for x in (tmp_path / "cands.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == ["u1", "u2"] and all(r["cands"] == [] for r in rows)
    assert b.gen_step(b.state(jobs, tmp_path), tmp_path, (0, 0), 1) == 0  # nothing left to ask

    def other(model, prompt, max_tokens, timeout, temperature):
        raise _generate.LLMError("m: exit 1: read timeout")

    monkeypatch.setattr(_generate, "complete", other)
    assert b.gen_step(st, tmp_path / "x", (0, 0), 1) == 2  # any other error is still retried


def _write(p, rows) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_load_jobs_with_another_selector(tmp_path) -> None:


    jobs = [{"id": f"u{i}", "doc": f"d{i}", "domain": "iclr", "task": "T", "text0": f"ai {i}", "target": 0.04}
            for i in range(3)]
    _write(tmp_path / "evade" / "jobs.jsonl", jobs)
    _write(tmp_path / "evade" / "loop" / "scores.jsonl", [{"id": j["id"], "round": 0, "score": 0.99} for j in jobs])
    hum = [{"unit": f"h{i}", "doc": f"d{i}", "sha": f"h{i}", "length": "300", "domain": "iclr", "generator": "human"}
           for i in range(3)]
    _write(tmp_path / "units.jsonl", hum)
    sc = [{"sha": f"h{i}", "detector": "fastdetectgpt", "score": float(i)} for i in range(3)]
    sc += [{"sha": sha(j["text0"]), "detector": "fastdetectgpt", "score": 5.0 + k} for k, j in enumerate(jobs)]
    _write(tmp_path / "scores-gpu.jsonl", sc)
    d = b.load_jobs(tmp_path)  # desklib: unchanged, round-0 scores and the jobs' target
    assert [j["score0"] for j in d] == [0.99] * 3 and d[0]["target"] == 0.04
    f = b.load_jobs(tmp_path, "fastdetectgpt")
    assert [j["score0"] for j in f] == [5.0, 6.0, 7.0] and all(j["target"] == 1.0 for j in f)


def test_selector_of_records_and_refuses_a_change(tmp_path) -> None:
    d = tmp_path / "exp"
    assert b.selector_of(d, "superannotate") == "superannotate"
    assert b.selector_of(d) == "superannotate"
    with pytest.raises(ValueError):
        b.selector_of(d, "fastdetectgpt")
    old = tmp_path / "old"  # a run from before config.json is a desklib run
    _write(old / "steps.jsonl", [{"step": [0, 0], "accepted": 1}])
    assert b.selector_of(old) == "desklib" and not (old / "config.json").exists()


def test_asked_retries() -> None:
    n = []

    def flaky(x):
        n.append(x)
        if len(n) < 2:
            raise b._generate.EmptyGeneration("empty")
        return {"valid": True}

    assert b.asked(flaky, "a") == {"valid": True} and len(n) == 2


def test_config_defaults_and_refusal(tmp_path) -> None:
    d = tmp_path / "x"
    c = b.config_of(d, rewriter="gpu1:Qwen/Qwen3.8-27B", dataset="raid")
    assert c == {"selector": "desklib", "rewriter": "gpu1:Qwen/Qwen3.8-27B", "dataset": "raid"}
    assert b.config_of(d) == c
    with pytest.raises(ValueError):
        b.config_of(d, dataset="benchmark")
    old = tmp_path / "old"  # a config.json from before rewriter/dataset existed
    old.mkdir()
    (old / "config.json").write_text(json.dumps({"selector": "fastdetectgpt"}))
    assert b.config_of(old) == {"selector": "fastdetectgpt", "rewriter": b.REWRITER, "dataset": "benchmark"}


def test_load_jobs_raid(tmp_path) -> None:
    jobs = [{"id": f"r{i}", "doc": f"s{i}", "domain": "news", "task": "T", "text0": f"raid ai {i}"} for i in range(3)]
    _write(tmp_path / "raid" / "jobs.jsonl", jobs)
    _write(tmp_path / "raid" / "humans.jsonl", [{"doc": f"s{i}", "sha": f"h{i}", "domain": "news"} for i in range(3)])
    sc = [{"sha": f"h{i}", "detector": "desklib", "score": [0.01, 0.02, 0.5][i]} for i in range(3)]
    sc += [{"sha": sha(j["text0"]), "detector": "desklib", "score": 0.99} for j in jobs]
    _write(tmp_path / "raid" / "scores-gpu.jsonl", sc)
    r = b.load_jobs(tmp_path, "desklib", "raid")
    assert [j["score0"] for j in r] == [0.99] * 3 and all(j["target"] == 0.02 for j in r)


def test_gen_step_gpu1_batches_the_step(tmp_path, monkeypatch) -> None:
    sent = "One. Two. Three."
    st = {"u": {"job": {"id": "u", "task": "T"}, "text": sent, "done": False},
          "v": {"job": {"id": "v", "task": "T"}, "text": sent, "done": False}}
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        if "get" in cmd and str(cmd[-2]).endswith("gen-out.jsonl"):
            out = [{"key": "u", "raw": "Uno.\nEins."}]  # v is missing: a failed item
            (tmp_path / "gen-out.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))

    class Done:
        returncode = 0

    monkeypatch.setattr(b._evade_api, "_run", fake_run)
    monkeypatch.setattr(b._evade_api.subprocess, "run", lambda *a, **k: Done())
    monkeypatch.setattr(b, "in_bounds", lambda t: True)
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    fail = b.gen_step_gpu1(list(st.values()), tmp_path, (0, 1), "gpu1:Qwen/Qwen3.8-27B")
    items = [json.loads(x) for x in (tmp_path / "gen-items.jsonl").read_text().splitlines()]
    assert fail == 1 and [i["key"] for i in items] == ["u", "v"] and "<sentence>\nTwo.\n</sentence>" in items[0]["prompt"]
    assert items[0]["temperature"] == b.TEMPERATURE and items[0]["sampling"] == b.GPU1_SAMPLING
    rows = [json.loads(x) for x in (tmp_path / "cands.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and [c["text"] for c in rows[0]["cands"]] == ["One. Uno. Three.", "One. Eins. Three."]
    assert rows[0]["model_reported"] == "gpu1:Qwen/Qwen3.8-27B"
def test_a_hung_judge_call_is_asked_again(tmp_path, monkeypatch):
    """A backend that never answers is an LLMError, so `asked` retries it instead of crashing the finals."""
    import subprocess

    from detbench import _bestofn, _generate

    calls = []

    def run(*a, **k):
        calls.append(1)
        raise subprocess.TimeoutExpired(cmd="best-effort", timeout=k["timeout"])

    monkeypatch.setattr(_generate.subprocess, "run", run)
    import pytest

    with pytest.raises(_generate.LLMError, match="no answer in 600 s"):
        _bestofn.asked(lambda: _generate.complete_tier("medium", "p"))
    assert len(calls) == 3


def test_score_step_goes_through_the_ledger_and_waits_while_gpu1_is_busy(tmp_path, monkeypatch) -> None:
    _write(tmp_path / "cands.jsonl", [{"id": "u", "step": [0, 1], "cands": [{"sha": "s1", "text": "One."}]}])
    launches, slept = [], []

    def fake_run(cmd):
        if "launch" in cmd:
            launches.append(cmd)
            if len(launches) == 1:
                raise RuntimeError("exit 2: refused: 6 GB declared + 78.0 GB busy")
        elif "get" in cmd:
            _write(tmp_path / "step-scores.jsonl", [{"sha": "s1", "detector": b.DEFENDED, "score": 0.5}])

    class Done:
        returncode = 0

    monkeypatch.setattr(b._evade_api, "_run", fake_run)
    monkeypatch.setattr(b._evade_api.subprocess, "run", lambda *a, **k: Done())
    monkeypatch.setattr(b.time, "sleep", slept.append)
    b.score_step(tmp_path, (0, 1), "detbench/x", selector=b.DEFENDED)
    assert len(launches) == 2 and slept[0] == 300 and "--groups desklib-defended" in launches[1][-1]
    assert [json.loads(x)["score"] for x in (tmp_path / "scores.jsonl").read_text().splitlines()] == [0.5]
