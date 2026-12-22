"""Emails, AI side and evaluation: every text below is invented."""

from __future__ import annotations

import json
import random
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from detbench import _email_ai as A
from detbench import _email_eval as V

SECRET = "the invented blue heron walks slowly over nine frozen lakes tonight"


def test_jobs_are_balanced_and_disjoint() -> None:
    j = A.jobs()
    n = Counter((x["arm"], x["model"]) for x in j)
    assert all(n["train", m] == A.N_TRAIN for m in A.TRAIN_GENERATORS)
    assert not any(n["train", m] for m in A.TEST_ONLY)
    assert all(n["test", m] == A.N_TEST for m in A.TRAIN_GENERATORS + A.TEST_ONLY)
    human = Counter(x["model"] for x in j if x["arm"] == "train" and x["human"])
    assert set(human.values()) == {A.N_TRAIN // 2}
    assert len({x["id"] for x in j}) == len(j)
    for _, train, test in A.SCENARIOS.values():
        assert not set(train) & set(test)
    assert not set(A.TOPICS["train"]) & set(A.TOPICS["test"])
    assert not any(y in x["prompt"] for x in j for y in ("LLM", "ChatGPT", "language model", "2023", "2024"))


def test_shortcut_check_finds_a_planted_shortcut_and_no_other() -> None:
    rng = random.Random(0)
    words = [w for w in "we talked about it and then went on with that other thing for some more time".split()]

    def text(extra: str) -> str:
        return " ".join(rng.choices(words, k=60) + [extra]) + "."

    same = [(text("(a) 12:30"), i % 2) for i in range(400)]
    planted = [(text("(a) 12:30" if i % 2 else "blockchain"), i % 2) for i in range(400)]
    for f in (V.format_features, V.topic_features):
        assert abs(V.shortcut_auroc(same[:200], same[200:], f) - 0.5) < 0.12
        assert V.shortcut_auroc(planted[:200], planted[200:], f) > 0.95


@pytest.mark.parametrize(("tpr", "low", "fpr", "a1", "want"), [
    (0.80, 0.70, 0.03, 0.1, "GO"), (0.79, 0.75, 0.0, 0.1, "STOP"), (0.9, 0.69, 0.0, 0.1, "STOP"),
    (0.9, 0.8, 0.031, 0.1, "STOP"), (0.9, 0.8, 0.101, 0.1, "DISASTER"), (0.2, 0.1, 0.0, 0.3, "DISASTER")])
def test_verdict(tpr: float, low: float, fpr: float, a1: float, want: str) -> None:
    arms = {"A1": {"test_only": {"flagged": a1}},
            "A2": {"test_only": {"flagged": tpr, "ci": [low, 1.0]}, "fpr_2022": {"flagged": fpr}}}
    assert V.verdict(arms) == want


def test_bootstrap_by_cluster_is_wider_than_by_text() -> None:
    rows = [{"cluster": str(i // 10)} for i in range(400)]
    alone = [{"cluster": str(i)} for i in range(400)]
    f = np.array([(i // 10) % 2 for i in range(400)], float)
    lo, hi = V._boot(rows, f, 2000)
    lo1, hi1 = V._boot(alone, f, 2000)
    assert lo < 0.5 < hi and hi - lo > 2 * (hi1 - lo1)


def _git(repo: Path, *a: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                   capture_output=True)


@pytest.mark.parametrize(("added", "kind"), [
    ("nothing private here", None), (f"x {SECRET} y", "8-word"), ("mail joe.doe@invented.example now", "address"),
    ("by Joe Q. Doe", "sender name"), ("On frozen lakes and herons", "subject"), ("ref abc123456@mail", "Message-ID")])
def test_leak_check(tmp_path: Path, added: str, kind: str | None) -> None:
    d = tmp_path / "emails"
    d.mkdir()
    (d / "human.jsonl").write_text(json.dumps({
        "addr": "joe.doe@invented.example", "id": "<abc123456@mail>", "from": "Joe Q. Doe <joe.doe@invented.example>",
        "subject": "On frozen lakes and herons", "raw": SECRET, "text": SECRET}) + "\n")
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "f").write_text("a\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "one")
    (repo / "f").write_text(f"a\n{added}\n")
    _git(repo, "commit", "-am", "two")
    found = V.leaks(d, repo, "HEAD~1..HEAD")
    assert (found == []) if kind is None else any(kind in x for x in found)
    assert not any(SECRET in x or "joe" in x.lower() for x in found)


def test_report_end_to_end(tmp_path: Path) -> None:
    """A perfect fine-tuned model and a useless released one, on invented scores."""
    d = tmp_path / "emails"
    d.mkdir()
    rng = np.random.default_rng(0)
    idx, text = [], []

    def add(name: str, label: int, cluster: str, **kw: object) -> None:
        idx.append({"set": name, "label": label, "cluster": cluster, "words": int(rng.integers(50, 400)),
                    "sha": f"s{len(idx)}", **kw})

    for sp, n in (("train", 60), ("val", 200), ("test", 300)):
        for i in range(n):
            add(f"human-{sp}", 0, f"{sp}{i}")
            text.append({"split": sp, "text": f"We met {i} times about it."})
    ai = []
    for j in A.jobs():
        if j["arm"] == "train" and int(j["brief"][-4:]) >= 60:
            continue
        add(f"ai-{j['arm']}", 1, j["brief"], model=j["model"], genre=j["genre"], human=j["human"])
        ai.append({"arm": j["arm"], "raw": "We met 3 times about it. " * 10})
    add("pilot-ai", 1, "p", model="x")
    add("recent-applications", -1, "r")
    for i in range(100):
        add("bench", i % 2, f"doc{i // 2}")
    (d / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in idx))
    (d / "human.jsonl").write_text("".join(json.dumps(r) + "\n" for r in text))
    (d / "ai.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ai))
    noise = rng.random((4, len(idx)))
    for k, (name, det) in enumerate((("released", "desklib"), *((s, "desklib-defended") for s in V.SEEDS))):
        rows = [{"sha": r["sha"], "detector": det, "score": 0.5 * noise[k, i] + 0.5 * (k > 0 and r["label"] == 1)}
                for i, r in enumerate(idx)]
        (d / f"scores-{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = V.build(tmp_path, n_boot=500)
    assert s["verdict"] == "GO"
    assert s["predictions"] == {"E1": True, "E2": True, "E3": False}
    assert s["arms"]["A2"]["test_only"]["flagged"] == 1.0 and s["arms"]["A2"]["test_only"]["n"] == 300
    assert s["arms"]["A1"]["test_only"]["flagged"] < 0.10  # the 1% threshold rests on 2 of 200 mails
    assert s["arms"]["A2"]["bench"]["tpr"] == 1.0
    assert "**GO**" in V.markdown(s)


def test_topic_balance_removes_a_topic_difference_only() -> None:
    rng = random.Random(0)
    rows = [("blockchain " * (rng.random() < (0.7 if i % 2 else 0.2)) + f"we met {i} times.", i % 2) for i in range(2000)]
    kept = V.topic_balanced(rows)
    share = [np.mean(["blockchain" in t for t, v in kept if v == k]) for k in (0, 1)]
    assert abs(share[0] - share[1]) < 0.05
    n = [sum(v == k for _, v in kept) for k in (0, 1)]
    assert abs(n[0] - n[1]) <= 10 and sum(n) > 800
