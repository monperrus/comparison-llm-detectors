"""Tests of the fine-tuned rewriter experiment: split discipline, the adapter check, ingestion, verdicts."""

from __future__ import annotations

import json

import numpy as np

from detbench import _finetune as ft
from detbench import _imitate
from detbench import gpu_finetune as gf


def _jobs() -> list[dict]:
    return [{"id": f"{dom}:{i}", "doc": f"{dom}:{i}", "domain": dom, "task": "T", "text0": f"orig {dom} {i}",
             "score0": 0.99, "target": 0.04} for dom in ("a", "b") for i in range(40)]


def _setup(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ft._learned._bestofn, "load_jobs", lambda data: _jobs())
    fin = [{"id": j["id"], "doc": j["doc"], "text": f"best {j['id']}"} for j in _jobs()]
    (tmp_path / "bestofn-deepseek").mkdir()
    (tmp_path / "bestofn-deepseek" / "finals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fin))


def test_pairs_and_items_respect_the_split(tmp_path, monkeypatch) -> None:
    _setup(tmp_path, monkeypatch)
    p = ft.pairs(tmp_path)
    assert p and all(_imitate.half(r["id"]) == "derive" for r in p)
    assert all(r["completion"] == f"best {r['id']}" and "orig" in r["prompt"] for r in p)
    c = ft.check_items(tmp_path)
    assert len(c) == 2 * ft.N_CHECK and all(it["temperature"] == 0.0 for it in c)
    assert all(_imitate.half(it["id"]) == "derive" for it in c)
    assert [it["id"] for it in c if it["arm"] == "base"] == [it["id"] for it in c if it["arm"] == "finetuned"]
    e = ft.eval_items(tmp_path)
    assert all(_imitate.half(it["id"]) == "eval" for it in e) and {it["arm"] for it in e} == set(ft.ARMS)
    assert all(it["prompt"] == ft._learned.prompt("T", it["prompt"].split("<text>\n")[1].split("\n</text>")[0],
                                                  ft._learned.CONTROL_INSTRUCTION) for it in e[:3])


def test_check(tmp_path, monkeypatch) -> None:
    _setup(tmp_path, monkeypatch)
    d = tmp_path / ft.EXP
    d.mkdir()
    (d / "renamed.json").write_text(json.dumps({"renamed": 992, "total": 992}))
    items = ft.check_items(tmp_path)

    def out(n_same: int) -> None:
        rows = []
        for k, it in enumerate(i for i in items if i["arm"] == "base"):
            rows.append({"key": it["key"], "arm": "base", "raw": f"x{k}"})
            ft_key = it["key"].replace("check:base:", "check:finetuned:")
            rows.append({"key": ft_key, "arm": "finetuned", "raw": f"x{k}" if k < n_same else f"y{k}"})
        (d / "check-out.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    out(1)
    assert ft.check(tmp_path)["pass"] and ft.check(tmp_path)["differ"] == 9
    out(2)
    assert not ft.check(tmp_path)["pass"]
    out(0)
    (d / "renamed.json").write_text(json.dumps({"renamed": 0, "total": 992}))
    assert not ft.check(tmp_path)["pass"]


def test_ingest_cuts_to_unit_text(tmp_path, monkeypatch) -> None:
    _setup(tmp_path, monkeypatch)
    d = tmp_path / ft.EXP
    d.mkdir()
    e = ft.eval_items(tmp_path)
    long_text = " ".join(["word."] * 320)
    rows = [{"key": e[0]["key"], "arm": e[0]["arm"], "raw": long_text},
            {"key": e[1]["key"], "arm": e[1]["arm"], "raw": "too short"}]
    (d / "eval-out.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ft.ingest(tmp_path)
    rw = ft.rewrites_of(tmp_path, e[0]["arm"])
    assert rw[e[0]["id"]]["text"] is not None and rw[e[1]["id"]]["text"] is None


def test_verdicts() -> None:
    chance, high = np.full(100, 0.5), np.full(100, 0.95)
    assert ft.verdicts({"finetuned": chance, "base": high})["F1"] == "supported"
    assert ft.verdicts({"finetuned": chance, "base": high})["F2"] == "supported"
    v = ft.verdicts({"finetuned": high, "base": high})
    assert v["F1"] == "refuted" and v["F2"] == "refuted"


def test_strip_think() -> None:
    assert gf.strip_think("<think>\n\n</think>\n\nHello") == "Hello"
    assert gf.strip_think("  Hello ") == "Hello"
